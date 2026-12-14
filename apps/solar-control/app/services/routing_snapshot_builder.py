"""Snapshot builder for the Routing view.

Composes hosts (status + drain + health), instances per host, instance states,
active requests with server-computed tallies, endpoints, and pending hosts into
one authoritative :class:`RoutingSnapshot`. The same payload is emitted on
WebUI connect and mirrored over REST.

The aggregate arithmetic (inFlight per instance/host/model/endpoint and the
queued/processing/errored totals) previously lived client-side in
``apps/solar-webui/src/components/routing/workload.ts`` / ``graph.ts``; it now
runs here so the Routing page reconciles correctly after a reconnect.
"""

import logging
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from app.config import settings
from app.database.endpoints import endpoint_db
from app.database.hosts import host_db
from app.models.host import Host
from app.models.routing_snapshot import (
    ActiveRequestEntry,
    InstanceStateEntry,
    ModelUserCount,
    RequestAggregates,
    RoutingHost,
    RoutingSnapshot,
)
from app.redis_state import (
    host_store,
    instance_states_store,
    routing_store,
)

logger = logging.getLogger(__name__)

# request registry entries carry no status; an entry with routing details
# (host/instance) is in flight, one without is still queued for placement.
_ACTIVE_HINT_STATUS = "processing"
_QUEUED_HINT_STATUS = "queued"


def _host_connected(h: Host, connected_ids: set[str]) -> bool:
    return h.id in connected_ids


async def _build_hosts() -> list[RoutingHost]:
    """Compose one :class:`RoutingHost` per DB host, with its instance cache."""
    hosts = await host_db.get_all_hosts()
    if not hosts:
        return []
    connected = set(await host_store.get_connected_host_ids())
    built: list[RoutingHost] = []
    for h in hosts:
        instances = await host_store.get_host_instances(h.id)
        built.append(
            RoutingHost(
                host_id=h.id,
                name=h.name,
                status=h.status.value,
                drain_state=h.drain_state.value if h.drain_state else None,
                connected=_host_connected(h, connected),
                url=h.url,
                last_seen=h.last_seen.isoformat() if h.last_seen else None,
                gpu_type=h.gpu_type,
                roles=h.roles,
                memory=h.memory.model_dump() if h.memory else None,
                disk_total_gb=h.disk_total_gb,
                disk_used_gb=h.disk_used_gb,
                disk_available_gb=h.disk_available_gb,
                memory_available_gb=h.memory_available_gb,
                version=h.version,
                instances=instances,
            )
        )
    return built


def _is_current(e: dict[str, Any], now: datetime) -> bool:
    """Whether a store entry was reported recently enough to count as current.

    Hosts push state changes only, so a mid-generation state whose drain
    transition was lost (control replica restart, socket drop) would otherwise
    be served as current until the Redis TTL expires. A live reporter refreshes
    busy states every ~10 s; beyond the freshness window the state is not
    refreshed by anyone and must not be served.
    """
    raw = e.get("timestamp")
    if not raw:
        return True
    try:
        reported = datetime.fromisoformat(raw)
    except (ValueError, TypeError):
        return True
    if reported.tzinfo is None:
        reported = reported.replace(tzinfo=timezone.utc)
    age = (now - reported).total_seconds()
    return age <= settings.instance_state_stale_after_s


async def _build_instance_states() -> list[InstanceStateEntry]:
    """Compose the latest per-instance runtime state as a list of entries."""
    result: list[InstanceStateEntry] = []
    now = datetime.now(timezone.utc)
    for e in await instance_states_store.get_all():
        if not _is_current(e, now):
            continue
        result.append(
            InstanceStateEntry(
                host_id=e.get("host_id", ""),
                instance_id=e.get("instance_id", ""),
                timestamp=e.get("timestamp"),
                data=e.get("data", {}),
            )
        )
    return result


def _status_for(entry: dict[str, Any]) -> str:
    """Derive the WebUI-active-state hint for a registry entry.

    A request that has been routed (carries host/instance) is ``processing``;
    anything still awaiting placement is ``queued``. Terminal requests are not
    in the registry (deleted on success/error), so ``errored`` never derives
    from here and stays 0 in the snapshot.
    """
    if entry.get("host_id") or entry.get("instance_id"):
        return _ACTIVE_HINT_STATUS
    return _QUEUED_HINT_STATUS


def _is_live(entry: dict[str, Any], now: datetime, stale_after_s: float) -> bool:
    """Whether a registry entry's heartbeat is recent enough to publish.

    The per-request heartbeat is the liveness signal: a replica that dies stops
    beating, so its entries fall out of the live view within one stale window
    instead of waiting for the Redis TTL. An entry without ``last_seen_at``
    predates the heartbeat (mixed-version rollout, or seeded fixtures); the TTL
    is then the only bound, so it counts as live.

    ``deadline`` is the ceiling that does not depend on anyone remembering to
    stop: an entry whose terminal event was lost keeps its heartbeat fresh, and
    without this it would be published forever. Entries written before the field
    existed have no deadline and keep the old behaviour.
    """
    raw_deadline = entry.get("deadline")
    if raw_deadline:
        try:
            deadline = datetime.fromisoformat(raw_deadline)
        except (ValueError, TypeError):
            deadline = None
        if deadline is not None:
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            if now > deadline:
                return False
    raw = entry.get("last_seen_at")
    if not raw:
        return True
    try:
        seen = datetime.fromisoformat(raw)
    except (ValueError, TypeError):
        return True
    if seen.tzinfo is None:
        seen = seen.replace(tzinfo=timezone.utc)
    return (now - seen).total_seconds() <= stale_after_s


def live_entries(
    entries: list[dict[str, Any]], *, now: datetime | None = None
) -> list[dict[str, Any]]:
    """The registry entries whose heartbeat is recent enough to publish.

    Shared by the snapshot builder and the live concurrency event so both apply
    exactly the same liveness rule. Filtering only: the key's TTL is the reaper.

    Nothing here deletes, on purpose. ``now`` comes from whichever replica
    happens to be building, while ``last_seen_at`` was stamped by the replica
    serving the request, so a clock step on either side makes a live entry look
    stale. Deleting on that judgement is irreversible — the owner's next
    heartbeat gets 0 back, stops, and the request is invisible for the rest of
    its life — and it buys nothing, because the key's TTL lives at least this
    long (three heartbeats or this window, whichever is longer).
    """
    moment = now or datetime.now(timezone.utc)
    stale_after = settings.active_request_stale_after_s
    return [entry for entry in entries if _is_live(entry, moment, stale_after)]


def _entry_moment(entry: dict[str, Any]) -> datetime | None:
    """When a registry entry last spoke, for ordering two entries of one key.

    ``last_seen_at`` is the request's heartbeat and the field that says which
    copy of a renamed key is the current one; ``timestamp`` (the start) is the
    fallback for entries written before the heartbeat existed.
    """
    raw = entry.get("last_seen_at") or entry.get("timestamp")
    if not raw:
        return None
    try:
        moment = datetime.fromisoformat(raw)
    except (ValueError, TypeError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment


def build_model_user_counts(
    entries: list[dict[str, Any]],
) -> dict[str, list[ModelUserCount]]:
    """Per-model, per-API-key in-flight counts, biggest first.

    Keyed by ``resolved_model || model`` so a request routed through a virtual
    model lands under the model actually served, exactly like ``by_model``.
    Management traffic (no api_key_id) is a real bucket with a null identity;
    the WebUI labels it rather than the server inventing a display name.

    The bucket is the key's id alone. Keying on ``(api_key_id, api_key_name)``
    split a key renamed while requests were in flight into two rows carrying the
    same id: the model node rendered that key twice (``name x1`` each, and
    duplicate React keys in ``nodes.tsx``) instead of one ``name xN``. The name
    is display only, so the entry with the latest heartbeat wins it; entries
    with no stamp at all (mixed-version rollout) keep the first name seen
    instead of inventing an order.
    """
    tallies: dict[str, Counter[str | None]] = {}
    names: dict[tuple[str, str | None], tuple[datetime | None, str | None]] = {}
    for entry in entries:
        model = entry.get("resolved_model") or entry.get("model")
        if not model:
            continue
        api_key_id = entry.get("api_key_id")
        tallies.setdefault(model, Counter())[api_key_id] += 1
        moment = _entry_moment(entry)
        current = names.get((model, api_key_id))
        if current is None or (
            moment is not None and (current[0] is None or moment > current[0])
        ):
            names[(model, api_key_id)] = (moment, entry.get("api_key_name"))

    result: dict[str, list[ModelUserCount]] = {}
    for model, counts in tallies.items():
        latest = {api_key_id: names[(model, api_key_id)][1] for api_key_id in counts}
        # Count desc, then named keys before the anonymous management bucket,
        # then name/id so equal counts keep a stable order.
        ordered = sorted(
            counts.items(),
            key=lambda item: (
                -item[1],
                latest[item[0]] is None,
                latest[item[0]] or "",
                item[0] or "",
            ),
        )
        result[model] = [
            ModelUserCount(
                api_key_id=api_key_id, api_key_name=latest[api_key_id], count=count
            )
            for api_key_id, count in ordered
        ]
    return result


async def _build_active_requests_and_aggregates() -> (
    tuple[list[ActiveRequestEntry], RequestAggregates]
):
    """Compose active requests and the server-side tallies over them.

    Aggregate keys mirror the WebUI's expectations:
    ``by_instance`` uses ``host:instance`` cell keys, ``by_host``/``by_model``/
    ``by_endpoint`` use their respective identifiers (endpoint *record id*, not
    the API path, because that is what the graph's endpoint nodes are keyed by).
    """
    entries = await routing_store.list_requests()
    live = live_entries(entries)

    by_instance: dict[str, int] = {}
    by_host: dict[str, int] = {}
    by_model: dict[str, int] = {}
    by_endpoint: dict[str, int] = {}
    queued = 0
    processing = 0

    requests: list[ActiveRequestEntry] = []
    for e in live:
        status = _status_for(e)
        if status == _ACTIVE_HINT_STATUS:
            processing += 1
        else:
            queued += 1

        host_id = e.get("host_id")
        instance_id = e.get("instance_id")
        if host_id and instance_id:
            key = f"{host_id}:{instance_id}"
            by_instance[key] = by_instance.get(key, 0) + 1
        if host_id:
            by_host[host_id] = by_host.get(host_id, 0) + 1

        model = e.get("resolved_model") or e.get("model")
        if model:
            by_model[model] = by_model.get(model, 0) + 1

        endpoint_id = e.get("endpoint_id")
        if endpoint_id:
            by_endpoint[endpoint_id] = by_endpoint.get(endpoint_id, 0) + 1

        requests.append(
            ActiveRequestEntry(
                request_id=e.get("request_id", ""),
                model=e.get("model"),
                resolved_model=e.get("resolved_model"),
                endpoint=e.get("endpoint"),
                endpoint_id=endpoint_id,
                host_id=host_id,
                host_name=e.get("host_name"),
                instance_id=instance_id,
                attempt=e.get("attempt"),
                timestamp=e.get("timestamp"),
                api_key_id=e.get("api_key_id"),
                api_key_name=e.get("api_key_name"),
                status=status,
            )
        )

    aggregates = RequestAggregates(
        by_instance=by_instance,
        by_host=by_host,
        by_model=by_model,
        by_endpoint=by_endpoint,
        by_model_user=build_model_user_counts(live),
        queued=queued,
        processing=processing,
        errored=0,
    )
    return requests, aggregates


async def _build_endpoints() -> list[dict[str, Any]] | None:
    """Compose endpoint records in the ``endpoints_update`` shape.

    Returns ``None`` when the endpoint table cannot be read, which the snapshot
    publishes as ``null`` so a client keeps its endpoint list instead of
    replacing it with an empty one on a transient database error.
    """
    try:
        endpoints = await endpoint_db.get_all_endpoints()
        # JSON mode: ApiEndpoint carries datetime fields and the snapshot is
        # emitted over Socket.IO, whose encoder is plain json.dumps.
        return [ep.model_dump(mode="json") for ep in endpoints]
    except Exception:
        logger.warning("Failed to load endpoints for snapshot", exc_info=True)
        return None


async def build_routing_snapshot() -> RoutingSnapshot:
    """Build a fresh, versioned snapshot of fleet runtime state.

    Never raises for a failing data source where it can degrade gracefully
    (endpoints); Redis/DB reads that fail upstream propagate so the caller can
    decide how to surface the outage.

    ``generated_at`` is stamped before the reads, not after: the WebUI applies a
    routing delta that lands while this build runs, and a stamp taken at the end
    would claim coverage of a registry read it never saw, so the older payload
    would wipe the delta. Stamped first, a request whose own timestamp is newer
    than it is known not to be covered and the client keeps it.
    """
    generated_at = datetime.now(timezone.utc)
    hosts = await _build_hosts()
    instance_states = await _build_instance_states()
    active_requests, aggregates = await _build_active_requests_and_aggregates()
    endpoints = await _build_endpoints()
    pending_hosts = await host_store.get_all_pending()

    return RoutingSnapshot(
        generated_at=generated_at.isoformat(),
        instance_state_stale_after_s=settings.instance_state_stale_after_s,
        hosts=hosts,
        instance_states=instance_states,
        active_requests=active_requests,
        aggregates=aggregates,
        endpoints=endpoints,
        pending_hosts=pending_hosts,
    )
