"""/webui namespace - WebUI clients connect here to receive events.

Features:
- Authenticated via management API key
- Receives all host events (forwarded from /hosts namespace)
- Receives routing events (emitted by gateway)
- Can set filters for gateway_request events
- Receives initial status on connect
"""

import asyncio
import logging
from typing import Any

from app.config import settings
from app.database.hosts import host_db
from app.models.socketio import InstancesUpdatePayload
from app.redis_state import redis_client
from app.services.host_status import build_host_status_payload
from app.services.routing_snapshot_builder import build_routing_snapshot
from app.socketio_app.host_handlers import (
    get_connected_host_ids,
    get_host_instances,
    get_pending_hosts,
    is_host_connected,
)

from .server import sio

logger = logging.getLogger(__name__)

# One replica per interval re-broadcasts the snapshot; the Redis-backed Socket.IO
# manager fans it out, so every replica emitting would duplicate the work.
_SNAPSHOT_LOCK_KEY = "solar:routing_snapshot:lock"
_snapshot_task: asyncio.Task | None = None


def _extract_key_from_environ(environ: dict[str, Any]) -> str | None:
    """Extract API key from ASGI scope headers (set by reverse proxy)."""
    for name, value in environ.get("headers", []):
        header = (
            name.decode("latin-1").lower() if isinstance(name, bytes) else name.lower()
        )
        val = value.decode("latin-1") if isinstance(value, bytes) else value
        if header == "x-api-key":
            return val
        if header == "authorization" and val.startswith("Bearer "):
            return val[7:]
    return None


async def _emit_snapshot(*, to: str | None = None) -> dict[str, Any]:
    """Build and emit one authoritative routing snapshot.

    ``to`` sends it to a single client (connect, watchdog reply); without it the
    snapshot is broadcast to every WebUI client (periodic reconciliation).
    """
    snapshot = await build_routing_snapshot()
    payload = snapshot.model_dump()
    if to is None:
        await sio.emit("routing_snapshot", payload, namespace="/webui")
    else:
        await sio.emit("routing_snapshot", payload, to=to, namespace="/webui")
    return payload


async def _snapshot_tick() -> None:
    """One reconciliation attempt: the elected replica pushes the snapshot.

    A connected client lives in room ``None`` — ``BaseManager.pre_connect`` puts
    it there and in its own sid room, and nothing enters a namespace-named room
    — so that is the room to count for "is anyone watching". Counting the wrong
    room makes this a no-op that no test would notice.
    """
    if not any(True for _ in sio.manager.get_participants("/webui", None)):
        # Nothing is watching: skip the whole build (hosts, per-host instance
        # reads, registry scan, endpoints, pending hosts).
        return
    interval = settings.routing_snapshot_interval_s
    # One emitter per interval. The lock deliberately expires with the interval:
    # releasing it after the emit would let a second replica acquire it in the
    # same tick, and overlapping sends only duplicate an idempotent payload.
    acquired = await redis_client().set(
        _SNAPSHOT_LOCK_KEY, "1", nx=True, px=int(interval * 1000)
    )
    if not acquired:
        return
    await _emit_snapshot()


async def _snapshot_broadcast_loop() -> None:
    """Push the authoritative snapshot on an interval, one replica at a time.

    A connected client applies deltas on top of its snapshot, so a lost delta
    otherwise survives until reconnect. This is the bounded reconciliation: an
    entry absent from the server snapshot disappears from every client within
    one interval.
    """
    interval = settings.routing_snapshot_interval_s
    while True:
        await asyncio.sleep(interval)
        try:
            await _snapshot_tick()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Periodic routing snapshot failed: %s", exc)


async def start_snapshot_broadcaster() -> None:
    """Start the periodic snapshot push (no-op when the interval is disabled)."""
    global _snapshot_task
    if settings.routing_snapshot_interval_s <= 0:
        logger.info("Periodic routing snapshot disabled")
        return
    if _snapshot_task is not None and not _snapshot_task.done():
        return
    _snapshot_task = asyncio.create_task(
        _snapshot_broadcast_loop(), name="routing_snapshot_broadcast"
    )
    logger.info(
        "Routing snapshot broadcaster started (interval=%.1fs)",
        settings.routing_snapshot_interval_s,
    )


async def stop_snapshot_broadcaster() -> None:
    global _snapshot_task
    if _snapshot_task is None:
        return
    _snapshot_task.cancel()
    try:
        await _snapshot_task
    except asyncio.CancelledError:
        pass
    _snapshot_task = None


@sio.on("connect", namespace="/webui")
async def webui_connect(
    sid: str, environ: dict[str, Any], auth: dict[str, Any] | None = None
):
    """Authenticate WebUI client and send initial state."""
    api_key = (auth or {}).get("api_key") or _extract_key_from_environ(environ)
    if api_key != settings.management_api_key:
        logger.warning("WebUI client %s rejected: bad auth", sid)
        raise ConnectionRefusedError("Invalid management API key")

    logger.info("WebUI client connected [sid=%s]", sid)

    hosts = await host_db.get_all_hosts()
    initial: list[dict[str, Any]] = []
    for h in hosts:
        payload = await build_host_status_payload(
            h, connected=await is_host_connected(h.id)
        )
        initial.append(payload.model_dump())
    await sio.emit("initial_status", initial, to=sid, namespace="/webui")

    # Authoritative snapshot first, before any request_*/instance_state deltas,
    # so a late-joining or reconnecting client resets to fleet state and then
    # applies deltas on top. Connection-filtered emit keeps other clients
    # unaffected.
    await _emit_snapshot(to=sid)

    for hid in await get_connected_host_ids():
        instances = await get_host_instances(hid)
        if instances:
            payload = InstancesUpdatePayload(host_id=hid, instances=instances)
            await sio.emit(
                "instances_update", payload.model_dump(), to=sid, namespace="/webui"
            )

    pending = await get_pending_hosts()
    for p in pending:
        await sio.emit("host_pending", p, to=sid, namespace="/webui")


@sio.on("disconnect", namespace="/webui")
async def webui_disconnect(sid: str):
    logger.info("WebUI client disconnected [sid=%s]", sid)


@sio.on("request_snapshot", namespace="/webui")
async def webui_request_snapshot(sid: str):
    """Re-send the authoritative snapshot to one client on demand.

    The client's watchdog asks for this when the connect-time snapshot never
    lands (or a delta gate outlives its window), so a lost snapshot cannot leave
    the page stuck on a stale base.
    """
    try:
        await _emit_snapshot(to=sid)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to answer request_snapshot for %s: %s", sid, exc)


@sio.on("set_filter", namespace="/webui")
async def webui_set_filter(sid: str, filter_config: dict[str, Any]):
    """Update the client's event filter.

    Supported filter keys:
    - ``event_types``: list[str] — only emit events of these types
    - ``host_ids``: list[str] — only emit events for these hosts
    - ``job_ids``: list[str] — only emit job_log/job_lifecycle for these jobs
    """
    async with sio.session(sid, namespace="/webui") as session:
        session["filter"] = filter_config

    await sio.emit(
        "filter_status",
        {"filter": filter_config},
        to=sid,
        namespace="/webui",
    )


async def _should_emit_to_client(
    session_filter: dict[str, Any] | None,
    event: str,
    data: dict[str, Any],
) -> bool:
    """Check whether an event should be emitted to a client based on its filter.

    If no filter is set, all events pass through.
    """
    if not session_filter:
        return True

    # Filter by event type
    event_types = session_filter.get("event_types")
    if event_types is not None and event not in event_types:
        return False

    # Filter by host_id
    host_ids = session_filter.get("host_ids")
    if host_ids is not None and data.get("host_id") not in host_ids:
        return False

    # Filter by job_id (for job_log / job_lifecycle events)
    job_ids = session_filter.get("job_ids")
    return job_ids is None or data.get("job_id") in job_ids


async def broadcast_to_webui(event: str, data: dict[str, Any]) -> None:
    """Helper to emit events to all WebUI clients."""
    await sio.emit(event, data, namespace="/webui")


async def broadcast_gateway_request(summary_data: dict[str, Any]) -> None:
    """Broadcast a completed gateway request summary to WebUI clients."""
    await sio.emit("gateway_request", summary_data, namespace="/webui")


async def broadcast_routing_concurrency(payload: dict[str, Any]) -> None:
    """Broadcast per-model/per-user in-flight counts.

    ``payload`` is absolute state (``{generated_at, by_model_user}``), not a
    delta, so clients can apply it idempotently and a duplicate emission from
    another replica is harmless.
    """
    await sio.emit("routing_concurrency", payload, namespace="/webui")


async def _emit_to_matching_clients(
    event: str, data: dict[str, Any], namespace: str = "/webui"
) -> None:
    """Emit *event* with *data* only to clients whose filter allows it."""
    participants = sio.manager.get_participants(namespace, namespace)
    for sid, _ in participants:
        async with sio.session(sid, namespace=namespace) as session:
            session_filter = session.get("filter")
        if await _should_emit_to_client(session_filter, event, data):
            await sio.emit(event, data, to=sid, namespace=namespace)


async def broadcast_job_log(payload: dict[str, Any]) -> None:
    """Broadcast a job step log event to WebUI clients (S-025).

    Applies per-client filters so only clients whose filter matches
    the event's host_id / job_id receive it.
    """
    await _emit_to_matching_clients("job_log", payload)


async def broadcast_job_lifecycle(payload: dict[str, Any]) -> None:
    """Broadcast a job lifecycle event to WebUI clients (S-026).

    Applies per-client filters so only clients whose filter matches
    the event's host_id / job_id receive it.
    """
    await _emit_to_matching_clients("job_lifecycle", payload)
