"""OpenAI-compatible API gateway with routing and load balancing.

All routing state is stored in Redis for multi-replica consistency.
"""

import asyncio
import json
import logging
import re
import socket
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, BinaryIO

import aiohttp

from app.config import settings
from app.database.hosts import host_db
from app.models import HostStatus, RegistryEntry, WSMessageType
from app.models.virtual_model import VirtualModelContract
from app.redis_state import health_store, host_store, registry_store, routing_store
from app.redis_state.routing import request_ttl_s
from app.services.concurrency_limit import (
    LEASE_UNSET,
    ConcurrencyLease,
    LeaseUnset,
    acquire_lease,
)
from app.services.host_resolver import (
    HostnameResolver,
    HostResolverBusyError,
    ResolvedAddress,
    invalidate_host,
    probe_lane_capacity,
    resolve_host,
)
from app.services.model_access import filter_aliases_for_patterns
from app.services.model_list_cache import model_list_cache
from app.services.virtual_model_cache import virtual_model_cache
from app.services.virtual_model_contract import contract_violation

logger = logging.getLogger(__name__)

# Cap on the persisted and broadcast error_message record (IT Sec #97): the
# upstream body can carry prompt fragments echoed by the model into
# gateway_requests and the WebUI broadcast. Applied in _emit_error so every
# terminal path is covered — including str(e) and Failed to connect ... —
# while the raised error keeps the full upstream text.
_MAX_UPSTREAM_ERROR_CHARS = 200

# Registry refreshes poll every disconnected host over HTTP and ask hosts past
# the disconnect grace period to reconnect; the request path fills missing
# usage from the instance's last-generation endpoint. Bound all of them: the
# resolver's HTTP lane (host_resolver._HTTP_EXECUTOR_WORKERS = 32) is sized for
# this poll bound plus the clamped /v1/models fan-out concurrency plus the
# reconnect bound plus the last-generation probe bound, so registry polls,
# model fan-out probes, reconnect posts and usage-fill probes cannot push each
# other onto the resolver's fail-fast busy path.
_HOST_POLL_CONCURRENCY = 8
_HOST_RECONNECT_CONCURRENCY = 8
_HOST_METRICS_CONCURRENCY = 8
# Share of the HTTP DNS lane reserved for the /v1/models fan-out. A configured
# models_fanout_concurrency above it is clamped at use in _fanout_semaphore
# instead of being rejected at settings validation, so an existing deployment
# that sets a wider value still starts.
_MODELS_FANOUT_CONCURRENCY_CAP = 8


def _dns_lane_busy(exc: BaseException) -> bool:
    """True when *exc* is a poll skipped because the HTTP DNS lane was full.

    The resolver fails a lookup fast as busy when its lane is saturated; aiohttp
    wraps that resolver error in ``ClientConnectorDNSError`` and keeps it on
    ``os_error``. A skipped lookup says nothing about the host: nothing was
    resolved and nothing was cached.
    """
    return isinstance(exc, aiohttp.ClientConnectorDNSError) and isinstance(
        exc.os_error, HostResolverBusyError
    )


def _abandon_reason(exc: BaseException | None) -> str:
    """Message for a request that left without a terminal event.

    A cancellation is the client going away, not a server fault, so it gets the
    same wording the streaming path uses; anything else names itself.
    """
    if isinstance(exc, (asyncio.CancelledError, GeneratorExit)):
        return "Client disconnected"
    if exc is None:
        return "Request ended without a terminal event"
    return f"{type(exc).__name__}: {exc}"


_WARNED_ADMIT_ALIAS_FAILURE = False


def _warn_admit_alias_failure(exc: Exception) -> None:
    """Log the alias-resolution fail-open path once per process, not per request."""
    global _WARNED_ADMIT_ALIAS_FAILURE
    if _WARNED_ADMIT_ALIAS_FAILURE:
        return
    _WARNED_ADMIT_ALIAS_FAILURE = True
    logger.warning("Concurrency admission skipped; alias resolution failed: %s", exc)


class SystemOneAssetConflictError(ValueError):
    """A System One asset cannot be translated for a llama.cpp target.

    Raised when the request mixes ``assets`` with native llama.cpp media
    fields or carries an asset that cannot be converted.
    """


def _loop_time() -> float:
    return asyncio.get_running_loop().time()


def _remaining(deadline: float) -> float:
    return deadline - _loop_time()


def _has_ipv6_scope(address: ResolvedAddress) -> bool:
    return (
        address.family == socket.AF_INET6
        and len(address.sockaddr) >= 4
        and bool(address.sockaddr[3])
    )


async def _connect_scoped_address(address: ResolvedAddress, timeout: float) -> bool:
    """Connect directly to a scoped IPv6 sockaddr without host re-parsing.

    Passing a ``fe80::1%1`` string to ``asyncio.open_connection`` makes
    CPython's and uvloop's numeric fast path fall back to loop getaddrinfo,
    and uvloop's ``loop.sock_connect`` re-resolves only ``address[:2]``
    through that lookup: the scope id is dropped and, because the numeric
    fast path needs an explicit socket type, the lookup lands on libuv's
    shared DNS worker pool. Connecting the nonblocking socket itself keeps
    the scope id and the probe off that pool; writability is awaited with
    ``add_writer`` and the outcome read from ``SO_ERROR``.
    """
    try:
        sock = socket.socket(address.family, address.socktype, address.proto)
    except OSError:
        return False
    try:
        sock.setblocking(False)
        try:
            sock.connect(address.sockaddr)
        except BlockingIOError:
            pass
        else:
            return True
        loop = asyncio.get_running_loop()
        writable = asyncio.Event()
        loop.add_writer(sock.fileno(), writable.set)
        try:
            await asyncio.wait_for(writable.wait(), timeout=timeout)
        finally:
            loop.remove_writer(sock.fileno())
        return sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR) == 0
    except (asyncio.TimeoutError, OSError, RuntimeError):
        return False
    finally:
        sock.close()


class VirtualModelUnavailableError(ValueError):
    """A virtual model's targets cannot serve the request (all dead/violating).

    Subclasses ValueError so existing ``except ValueError`` funnels (OpenAI
    route handlers, streaming relay) keep working; the OpenAI routes catch it
    explicitly to answer 503 with per-target reasons instead of a 404.
    """

    def __init__(self, name: str, reasons: dict[str, str]) -> None:
        self.name = name
        self.reasons = reasons
        detail = "; ".join(f"{t}: {r}" for t, r in reasons.items()) or "no targets"
        super().__init__(f"Virtual model '{name}' has no available target ({detail})")


class UpstreamServiceError(ValueError):
    """An instance answered, but with a retryable upstream failure.

    Subclasses ValueError so every existing ``except ValueError`` funnel keeps its
    behaviour. The transcription route catches it first and relays the upstream
    status and body, so a 504 from a slow or overloaded runtime is not reported
    as ``model_not_found`` (a 404 that blames the model). A request that never
    reached an instance stays a plain ValueError, which is still a 404.
    """

    def __init__(
        self,
        status_code: int,
        body: str,
        content_type: str = "application/json",
    ) -> None:
        self.status_code = status_code
        self.body = body
        self.content_type = content_type
        super().__init__(f"Upstream {status_code}: {body}")


class _ErrorAlreadyReported(ValueError):
    """This request's terminal ``request_error`` has already been emitted.

    Raised by an attempt branch that reported the failure inline, so the
    attempt loop's catch-all re-raises instead of reporting it again: a second
    terminal event queues a second /gateway row for one request. Subclasses
    ValueError so the request funnels keep answering exactly as before.
    """


@dataclass
class MultipartUpload:
    """A multipart upload relayed to the host as a raw body.

    ``path`` is a disk temporary file rather than an open handle: aiohttp keeps
    a user-supplied ``BufferedReader`` open after a successful post but CLOSES it
    after a connection error, so a retry must open a fresh handle of its own.
    """

    fields: list[tuple[str, str]]
    path: str
    filename: str
    content_type: str


@dataclass
class UpstreamResponse:
    """A non-JSON upstream answer relayed verbatim.

    A transcription answer may be JSON, plain text, SRT or WebVTT, so the gateway
    cannot decode it into a dict; the route returns this as the HTTP response.
    """

    status_code: int
    body: bytes
    content_type: str


def _task_done_callback(task: asyncio.Task) -> None:
    """Log exceptions from fire-and-forget tasks."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc:
        logger.error("Background task %s failed: %s", task.get_name(), exc)


_RETRYABLE_STATUSES = frozenset({502, 503, 504})

# How long the backoff may keep a cache-aware backend skipped after it
# answered usage without a cached split. Old llama.cpp/SGLang builds do not
# emit prompt_tokens_details; without the backoff, every chat request pays
# an extra host round-trip that can never fill the gap. The skip window
# ESCALATES with consecutive split-less misses (doubled each time, capped
# here), so a one-off concurrency race costs a single re-probe instead of a
# 60s suppression of fills. (#100)
_NEGATIVE_CACHE_TTL_S = 60
_NEGATIVE_BACKOFF_BASE_S = 4

# How old a host last-generation record may be when only the cached split is
# missing. The strict 5s attribution window exists so a STALE generation's
# token COUNTS cannot be billed to a fresher request; the cached split is a
# cache-state property, not a per-request count, so a record up to two
# minutes old is still a fair fill. Verified against production 2026-08-17:
# the SGLang host record lags the 2s /metrics poll, so on a quiet instance
# the 5s fetch 404s and the row stays NULL with real data available.
_CACHED_FILL_WINDOW_S = 120

# Budget for a response-path usage fill: the wait for a semaphore slot and the
# last-generation request share it, so a burst for distinct instances queued
# behind the metrics share cannot add unbounded latency to the client request.
_USAGE_FILL_TIMEOUT_S = 3

# Endpoints whose streaming form accepts ``stream_options.include_usage`` and
# answers with a terminal usage chunk. Both are relayed by stream_request, and
# without the option their token counts would fall back to the host's
# last-generation endpoint, which cannot attribute a request under concurrency.
_STREAM_USAGE_ENDPOINTS = frozenset({"/v1/chat/completions", "/v1/completions"})


class OpenAIGateway:

    def __init__(self) -> None:
        self.session: aiohttp.ClientSession | None = None
        # Host and instance probes (registry polling, /v1/models fan-out,
        # context-size and last-generation reads) get their own session: its
        # connector resolves through the isolated probe resolver and its cache.
        # The data-plane session above keeps aiohttp's default resolver, so a
        # negative lookup cached for a probe or poll cannot fail routing to
        # that host for its TTL.
        self._poll_session: aiohttp.ClientSession | None = None
        # Fingerprint of the last stored registry; the models payload cache is
        # dropped only when the registry actually changed.
        self._registry_fp: frozenset[tuple[Any, ...]] = frozenset()
        self._session_lock = asyncio.Lock()
        # One fan-out semaphore per event loop: it must bound the whole
        # process, not one build, so concurrent scoped builds share it.
        self._fanout_semaphores: dict[int, asyncio.Semaphore] = {}
        # Same per-loop bound for registry HTTP polls: host-event handlers and
        # the routing retry can refresh the registry concurrently, and they
        # must share one semaphore so together they cannot put more polls on
        # the probe HTTP DNS lane than its share. See _poll_semaphore.
        self._poll_semaphores: dict[int, asyncio.Semaphore] = {}
        # Same per-loop bound for reconnect posts: a fleet that disconnects at
        # once must not put more lookups on the probe HTTP DNS lane than it has
        # room for. See _reconnect_semaphore.
        self._reconnect_semaphores: dict[int, asyncio.Semaphore] = {}
        # Same per-loop bound for last-generation usage-fill probes: a burst
        # of requests for distinct instance hostnames must not put more
        # lookups on the probe HTTP DNS lane than the share carved out for it.
        # See _metrics_semaphore.
        self._metrics_semaphores: dict[int, asyncio.Semaphore] = {}
        self._bg_tasks: list[asyncio.Task[None]] = []
        self._pending_tasks: set[asyncio.Task] = set()
        self._stop_event: asyncio.Event | None = None
        # request_id -> heartbeat task. Keeps a long generation in the live
        # registry past the point where a fixed TTL would have dropped it; a
        # crashed replica simply stops beating and its entries go stale.
        self._request_heartbeats: dict[str, asyncio.Task] = {}
        # request_id -> the reason its abandoned-request cleanup was scheduled
        # with. The first schedule owns the terminal report; the entry is
        # dropped when the cleanup task finishes.
        self._abandon_scheduled: dict[str, str | None] = {}
        # Coalesced routing_concurrency broadcast, so a burst of starts costs
        # one registry scan instead of one per request.
        self._concurrency_task: asyncio.Task | None = None
        # A registry change that arrived after the running scan read the
        # registry; the completion callback runs one more emit for it.
        self._concurrency_dirty = False
        # instance_key -> split-less miss count; the effective skip window is
        # _NEGATIVE_BACKOFF_BASE_S doubled per miss, capped at
        # _NEGATIVE_CACHE_TTL_S. See _fill_usage_gaps.
        self._no_cached_misses: dict[str, int] = {}
        # instance_key -> monotonic deadline at which the backoff window ends.
        self._no_cached_until: dict[str, float] = {}
        # Per-instance attribution counters (#100): the three mechanisms that
        # produce NULL cached_tokens rows, countable on the relay.
        self._attribution: dict[str, dict[str, int]] = {}
        # Serializes the miss-check -> fetch -> arm sequence per instance key
        # so concurrent coroutines cannot double-arm the backoff window.
        self._arm_locks: dict[str, asyncio.Lock] = {}

    def attribution(self) -> dict[str, dict[str, int]]:
        """Snapshot of the per-instance negative-cache attribution counters.

        Keys are ``{host_id}/{instance_id}``. Returns a copy so callers
        cannot mutate the live counters; counters reset on gateway restart.
        """
        return {key: dict(counters) for key, counters in self._attribution.items()}

    async def _ensure_session(self) -> None:
        if self.session is not None and not self.session.closed:
            return
        async with self._session_lock:
            if self.session is None or self.session.closed:
                # Forwarding traffic keeps aiohttp's default resolver: it
                # caches successes only, so a lookup that fails once does not
                # take routing to that host down for a negative-cache TTL.
                self.session = aiohttp.ClientSession()

    async def _ensure_poll_session(self) -> None:
        if self._poll_session is not None and not self._poll_session.closed:
            return
        async with self._session_lock:
            if self._poll_session is None or self._poll_session.closed:
                # use_dns_cache=False delegates positive/negative caching and
                # TTL handling to the shared host probe resolver.
                self._poll_session = aiohttp.ClientSession(
                    connector=aiohttp.TCPConnector(
                        resolver=HostnameResolver(),
                        use_dns_cache=False,
                    )
                )

    async def close(self) -> None:
        if self.session and not self.session.closed:
            await self.session.close()
        if self._poll_session and not self._poll_session.closed:
            await self._poll_session.close()
        for t in self._pending_tasks:
            t.cancel()
        self._pending_tasks.clear()

    def _spawn_task(self, coro, *, name: str | None = None) -> asyncio.Task:
        """Create a tracked fire-and-forget task with error logging."""
        task = asyncio.create_task(coro, name=name)
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        task.add_done_callback(_task_done_callback)
        return task

    # ── Model registry ────────────────────────────────────────

    @staticmethod
    def _ws_cache_from_http_instances(
        instances: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Convert solar-host REST instance payloads to the WS cache shape."""
        cached: list[dict[str, Any]] = []
        for instance in instances:
            config = instance.get("config") or {}
            context_size = RegistryEntry._extract_context_size(instance)
            item = {
                "id": instance.get("id"),
                "alias": config.get("alias", instance.get("alias", "unknown")),
                "status": instance.get("status"),
                "port": instance.get("port"),
                "supported_endpoints": instance.get(
                    "supported_endpoints",
                    RegistryEntry.DEFAULT_ENDPOINTS,
                ),
                # Without it a cache re-seeded from HTTP would forward the alias
                # to a backend serving a translated name (SGLang and its colon).
                "served_model_name": instance.get("served_model_name"),
                "capabilities": instance.get("capabilities"),
                "backend_type": config.get(
                    "backend_type",
                    instance.get("backend_type", "llamacpp"),
                ),
                "api_key": config.get("api_key"),
                # Ownership/identity fields the reconciler relies on —
                # without them a re-seeded cache entry looks unmanaged and
                # the reconciler re-creates duplicates (one-per-host
                # violated, surplus cleanup races in-flight starts).
                "managed_by": instance.get("managed_by"),
                "intent_id": instance.get("intent_id"),
                "model_source": config.get("model_source")
                or instance.get("model_source"),
                "priority": instance.get("priority"),
            }
            if context_size is not None:
                item["ctx_size"] = context_size
            cached.append(item)
        return cached

    def _poll_semaphore(self) -> asyncio.Semaphore:
        """One HTTP-poll semaphore per event loop (one loop per process).

        Host-event handlers and the routing retry can run
        refresh_model_registry() concurrently; a per-refresh semaphore would
        let each call admit _HOST_POLL_CONCURRENCY polls and together exceed
        the probe HTTP DNS lane's share. Keyed by loop like the fan-out
        semaphore for the test suite's loop-per-test.
        """
        loop_id = id(asyncio.get_running_loop())
        semaphore = self._poll_semaphores.get(loop_id)
        if semaphore is None:
            semaphore = asyncio.Semaphore(_HOST_POLL_CONCURRENCY)
            self._poll_semaphores[loop_id] = semaphore
        return semaphore

    async def refresh_model_registry(self) -> None:
        """Refresh the model registry from all hosts and store in Redis."""
        await self._ensure_poll_session()
        if not self._poll_session:
            return

        from app.socketio_app.host_handlers import (
            get_host_instances,
            is_host_connected,
        )

        new_model_map: dict[str, list[RegistryEntry]] = defaultdict(list)
        hosts = await host_db.get_all_hosts()
        # Tracked per host, not as one boolean: a single unreachable host must
        # not stop healthy hosts from de-registering aliases whose instances
        # genuinely went away (see the carry-forward below).
        failed_host_ids: set[str] = set()

        ws_hosts = []
        http_hosts = []
        missing_cache_hosts = []
        for host in hosts:
            if await is_host_connected(host.id):
                ws_hosts.append(host)
            else:
                http_hosts.append(host)

        for host in ws_hosts:
            ws_instances = await get_host_instances(host.id)
            await host_db.update_host_status(host.id, HostStatus.ONLINE)
            if not ws_instances:
                logger.warning(
                    "Host %s is connected but has no cached instances; polling HTTP",
                    host.id,
                )
                missing_cache_hosts.append(host)
                continue

            for instance in ws_instances:
                if instance.get("status") == "running":
                    entry = RegistryEntry.from_ws_instance(
                        host.id, host.url, host.api_key, instance
                    )
                    if entry:
                        new_model_map[entry.model_alias].append(entry)

        if http_hosts or missing_cache_hosts:
            now = time.time()
            grace = settings.disconnect_grace_period_s
            reconnect_interval = settings.reconnect_request_interval_s

            grace_hosts = []
            poll_hosts = list(missing_cache_hosts)

            for host in http_hosts:
                dc_ts = await host_store.get_disconnect_time(host.id)
                if dc_ts is not None and (now - dc_ts) < grace:
                    grace_hosts.append(host)
                else:
                    if dc_ts is not None:
                        last_req = await host_store.get_reconnect_request_time(host.id)
                        if last_req is None or (now - last_req) >= reconnect_interval:
                            self._spawn_task(
                                self._request_host_reconnect(host),
                                name=f"reconnect-{host.id[:8]}",
                            )
                    poll_hosts.append(host)

            for host in grace_hosts:
                cached = await get_host_instances(host.id)
                for instance in cached:
                    if instance.get("status") == "running":
                        entry = RegistryEntry.from_ws_instance(
                            host.id, host.url, host.api_key, instance
                        )
                        if entry:
                            new_model_map[entry.model_alias].append(entry)

            if poll_hosts:
                # One HTTP poll per disconnected host. Bound the fan-out so a
                # large disconnected fleet cannot occupy more of the shared
                # HTTP DNS lane than it has room for: the lane is sized above
                # this bound plus the clamped /v1/models fan-out concurrency
                # plus the reconnect-post bound plus the last-generation probe
                # bound. The per-loop semaphore makes the bound process-wide,
                # shared across concurrent refresh calls.
                poll_semaphore = self._poll_semaphore()

                async def poll_host(host):
                    result_entries: list[RegistryEntry] = []
                    try:
                        url = f"{host.url}/instances"
                        headers = {"X-API-Key": host.api_key}
                        async with (
                            poll_semaphore,
                            self._poll_session.get(
                                url,
                                headers=headers,
                                timeout=aiohttp.ClientTimeout(total=5),
                            ) as response,
                        ):
                            if response.status == 200:
                                instances = await response.json()
                                await host_store.set_host_instances(
                                    host.id,
                                    self._ws_cache_from_http_instances(instances),
                                )
                                prev_status = host.status
                                await host_db.update_host_status(
                                    host.id, HostStatus.ONLINE
                                )
                                if prev_status != HostStatus.ONLINE:
                                    await self._notify_host_online(host)
                                for instance in instances:
                                    if instance.get("status") == "running":
                                        entry = RegistryEntry.from_http_instance(
                                            host.id,
                                            host.url,
                                            host.api_key,
                                            instance,
                                        )
                                        if entry:
                                            result_entries.append(entry)
                            else:
                                failed_host_ids.add(host.id)
                                await host_db.update_host_status(
                                    host.id, HostStatus.ERROR
                                )
                    except Exception as exc:  # noqa: BLE001
                        failed_host_ids.add(host.id)
                        # A busy HTTP DNS lane is a skipped poll, not a DNS
                        # failure: nothing was resolved or cached, so keep the
                        # host's last known status instead of marking a
                        # resolvable host OFFLINE. failed_host_ids still
                        # carries its registry entries forward until a poll
                        # succeeds.
                        skipped = _dns_lane_busy(exc)
                        cached = await get_host_instances(host.id)
                        if cached:
                            for instance in cached:
                                if instance.get("status") == "running":
                                    entry = RegistryEntry.from_ws_instance(
                                        host.id, host.url, host.api_key, instance
                                    )
                                    if entry:
                                        result_entries.append(entry)
                        elif skipped:
                            logger.debug(
                                "Skipped HTTP poll for host %s: DNS lane busy",
                                host.id,
                            )
                        else:
                            await host_db.update_host_status(
                                host.id, HostStatus.OFFLINE
                            )
                    return result_entries

                results = await asyncio.gather(
                    *[poll_host(h) for h in poll_hosts], return_exceptions=True
                )
                for result in results:
                    if isinstance(result, Exception):
                        continue
                    for entry in result:
                        new_model_map[entry.model_alias].append(entry)

        if failed_host_ids:
            await self._carry_forward_failed_hosts(new_model_map, failed_host_ids)

        new_registry = dict(new_model_map)
        fingerprint = self._registry_fingerprint(new_registry)
        await registry_store.set_registry(new_registry)
        # Invalidate after the write: a build that starts in the window
        # between the invalidation and the write would read the old registry
        # but capture the new generation, and cache the stale payload.
        if fingerprint != self._registry_fp:
            self._registry_fp = fingerprint
            model_list_cache.invalidate()

    @staticmethod
    def _registry_fingerprint(
        registry: dict[str, list[RegistryEntry]],
    ) -> frozenset[tuple[Any, ...]]:
        """Stable identity of the registry's routable entries.

        Order and list churn must not count as a change; only a different set
        of aliases, instances or advertised metadata invalidates the cached
        models payload.
        """
        return frozenset(
            (
                alias,
                index,
                entry.host_id,
                entry.instance_id,
                entry.url,
                entry.context_size,
                entry.served_model_name,
                entry.backend_type,
                tuple(entry.capabilities or ()),
            )
            for alias, entries in registry.items()
            for index, entry in enumerate(entries)
        )

    @staticmethod
    async def _carry_forward_failed_hosts(
        new_model_map: dict[str, list[RegistryEntry]],
        failed_host_ids: set[str],
    ) -> None:
        """Re-add previous registry entries owned by hosts we could not reach.

        Evidence from a host we did reach is authoritative for that host's own
        aliases, so an alias whose instances disappeared on a healthy host is
        allowed to de-register. Only entries belonging to ``failed_host_ids``
        are carried forward — the alternative (keeping the whole previous
        registry whenever any host failed) leaves ``/v1/models`` advertising
        models that no longer exist and routes requests at dead upstreams.
        """
        previous_registry = await registry_store.get_registry()
        if not previous_registry:
            return

        present = {
            (entry.host_id, entry.instance_id)
            for entries in new_model_map.values()
            for entry in entries
        }
        carried = 0
        for alias, entries in previous_registry.items():
            for entry in entries:
                if entry.host_id not in failed_host_ids:
                    continue
                key = (entry.host_id, entry.instance_id)
                if key in present:
                    continue
                present.add(key)
                new_model_map.setdefault(alias, []).append(entry)
                carried += 1

        if carried:
            logger.warning(
                "Carried forward %d registry entries from %d unreachable host(s); "
                "aliases on reachable hosts were refreshed normally",
                carried,
                len(failed_host_ids),
            )

    async def _notify_host_online(self, host) -> None:
        """Emit host_status to WebUI when HTTP polling discovers a host is online."""
        from app.services.host_status import build_host_status_payload
        from app.socketio_app.server import sio

        try:
            refreshed = await host_db.get_host(host.id)
            h = refreshed or host
            payload = await build_host_status_payload(h, connected=False)
            await sio.emit("host_status", payload.model_dump(), namespace="/webui")
        except Exception as e:  # noqa: BLE001
            logger.debug("Failed to notify WebUI of host online: %s", e)

    def _reconnect_semaphore(self) -> asyncio.Semaphore:
        """One reconnect-post semaphore per event loop (one loop per process).

        A disconnect burst spawns one post per host; this bound keeps the
        burst from putting more lookups on the probe HTTP DNS lane than the
        lane has room for. Keyed by loop like the fan-out semaphore for the
        test suite's loop-per-test.
        """
        loop_id = id(asyncio.get_running_loop())
        semaphore = self._reconnect_semaphores.get(loop_id)
        if semaphore is None:
            semaphore = asyncio.Semaphore(_HOST_RECONNECT_CONCURRENCY)
            self._reconnect_semaphores[loop_id] = semaphore
        return semaphore

    async def _request_host_reconnect(self, host) -> None:
        """Ask a disconnected host to re-establish its Socket.IO connection.

        Posts are bounded to _HOST_RECONNECT_CONCURRENCY at a time so a fleet
        that disconnects at once cannot fill the probe HTTP DNS lane.
        """
        # The host is disconnected and its name may be slow or unresolvable:
        # post through the poll session so this probe shares the cached,
        # isolated probe resolver instead of the loop's shared DNS pool.
        await self._ensure_poll_session()
        if not self._poll_session:
            return
        try:
            # Stamp the request time before waiting for a slot: a post queued
            # behind the semaphore must still suppress a duplicate spawn on the
            # next registry refresh tick.
            await host_store.set_reconnect_request_time(host.id)
            url = f"{host.url}/reconnect"
            headers = {"X-API-Key": host.api_key}
            async with (
                self._reconnect_semaphore(),
                self._poll_session.post(
                    url, headers=headers, timeout=aiohttp.ClientTimeout(total=5)
                ) as resp,
            ):
                if resp.status == 200:
                    data = await resp.json()
                    logger.info(
                        "Reconnect request to '%s' (%s): %s",
                        host.name,
                        host.id,
                        data.get("status"),
                    )
                else:
                    logger.debug(
                        "Reconnect request to '%s' failed: HTTP %s",
                        host.name,
                        resp.status,
                    )
        except Exception as e:  # noqa: BLE001
            logger.debug("Reconnect request to '%s' error: %s", host.name, e)

    # ── Background tasks ──────────────────────────────────────

    async def start_background_tasks(self) -> None:
        if self._stop_event is not None:
            return
        self._stop_event = asyncio.Event()
        await self.refresh_model_registry()
        self._bg_tasks = [
            asyncio.create_task(self._registry_refresh_loop(), name="registry_refresh"),
            asyncio.create_task(self._health_probe_loop(), name="health_probe"),
        ]

    async def stop_background_tasks(self) -> None:
        if self._stop_event is None:
            return
        self._stop_event.set()
        for task in list(self._request_heartbeats.values()):
            task.cancel()
        self._request_heartbeats.clear()
        if self._concurrency_task is not None:
            self._concurrency_task.cancel()
            self._concurrency_task = None
        for t in self._bg_tasks:
            t.cancel()
        for t in self._bg_tasks:
            try:
                await t
            except asyncio.CancelledError:
                pass
        self._bg_tasks = []
        self._stop_event = None

    async def _registry_refresh_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await self.refresh_model_registry()
            except Exception:
                logger.exception("Registry refresh failed")
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=settings.registry_refresh_interval_s,
                )
            except asyncio.TimeoutError:
                pass

    async def _health_probe_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await self._probe_all_instances_once()
            except Exception:
                logger.exception("Health probe failed")
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=settings.health_check_interval_s,
                )
            except asyncio.TimeoutError:
                pass

    async def _probe_all_instances_once(self) -> None:
        registry = await registry_store.get_registry()
        instances: list[tuple[str, str, str]] = []
        for inst_list in registry.values():
            for inst in inst_list:
                instances.append((inst.host_id, inst.instance_id, inst.url))

        # The probe-pass semaphore bounds concurrent probe awaits to the
        # lookups both probe lanes admit together. It does not reserve lane
        # slots: a wait_for timeout releases the pass slot while the shielded
        # lookup keeps its lane slot for the full resolver timeout, so a pass
        # over more than probe_lane_capacity() distinct slow hostnames can
        # still hit the fail-fast busy path.
        sem = asyncio.Semaphore(probe_lane_capacity())

        async def _probe_one(host_id: str, instance_id: str, url: str) -> None:
            async with sem:
                ok = await self._tcp_connect_ok(url)
                if ok:
                    await health_store.mark_healthy(
                        host_id, instance_id, ttl_s=settings.health_ttl_s + 2
                    )

        await asyncio.gather(
            *[_probe_one(h, i, u) for h, i, u in instances],
            return_exceptions=True,
        )

    async def _tcp_connect_ok(self, url: str) -> bool:
        try:
            from urllib.parse import urlparse

            parsed = urlparse(url)
            hostname = parsed.hostname
            port = parsed.port
            if not hostname or not port:
                return False

            deadline = _loop_time() + settings.health_check_interval_s / 2
            resolve_timeout = _remaining(deadline)
            if resolve_timeout <= 0:
                return False
            try:
                addresses = await asyncio.wait_for(
                    resolve_host(hostname, port), timeout=resolve_timeout
                )
            except Exception:  # noqa: BLE001 - timeout or resolver failure
                return False
            if not addresses:
                return False

            attempted_all = True
            for address in addresses:
                connect_timeout = _remaining(deadline)
                if connect_timeout <= 0:
                    attempted_all = False
                    break
                try:
                    if _has_ipv6_scope(address):
                        if await _connect_scoped_address(address, connect_timeout):
                            return True
                        continue
                    _, writer = await asyncio.wait_for(
                        asyncio.open_connection(address.connect_host, address.port),
                        timeout=connect_timeout,
                    )
                except (asyncio.TimeoutError, OSError, RuntimeError):
                    continue
                writer.close()
                close_timeout = _remaining(deadline)
                if close_timeout > 0:
                    with suppress(Exception):
                        await asyncio.wait_for(
                            writer.wait_closed(), timeout=close_timeout
                        )
                return True
            if attempted_all:
                # Every resolved address failed to connect (refused, timed out
                # or another connect error): the name may now point at a
                # different address (container or pod restart), so drop the
                # cached success instead of dialling the stale one until its
                # 30 s TTL ends. invalidate_host acts on at most one drop per
                # success TTL, so a blackholed host or one closed instance
                # port on a shared hostname keeps its cached address instead
                # of forcing a fresh lookup on every probe tick.
                invalidate_host(hostname)
            return False
        except Exception:  # noqa: BLE001
            return False

    # ── Helpers ────────────────────────────────────────────────

    def _extract_usage_from_result(self, result: dict[str, Any]) -> dict[str, Any]:
        usage = result.get("usage") if isinstance(result, dict) else None
        if not isinstance(usage, dict):
            return {}
        out: dict[str, Any] = {}
        if isinstance(usage.get("prompt_tokens"), (int, float)):
            out["prompt_tokens"] = int(usage["prompt_tokens"])
        if isinstance(usage.get("completion_tokens"), (int, float)):
            out["completion_tokens"] = int(usage["completion_tokens"])
        if isinstance(usage.get("total_tokens"), (int, float)):
            out["total_tokens"] = int(usage["total_tokens"])
        # System One decision runtimes report input_tokens / output_tokens.
        if "prompt_tokens" not in out and isinstance(
            usage.get("input_tokens"), (int, float)
        ):
            out["prompt_tokens"] = int(usage["input_tokens"])
        if "completion_tokens" not in out and isinstance(
            usage.get("output_tokens"), (int, float)
        ):
            out["completion_tokens"] = int(usage["output_tokens"])
        if (
            "total_tokens" not in out
            and "prompt_tokens" in out
            and "completion_tokens" in out
        ):
            out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
        # prompt_tokens_details.cached_tokens (OpenAI shape, emitted by
        # llama.cpp and SGLang) is the prompt-cache hit portion.
        details = (
            usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
        )
        if isinstance(details, dict) and isinstance(
            details.get("cached_tokens"), (int, float)
        ):
            out["cached_tokens"] = int(details["cached_tokens"])
        return out

    @staticmethod
    def _usage_need_host_fallback(
        usage_fields: dict[str, Any], instance: RegistryEntry
    ) -> bool:
        """Whether the host's last-generation metrics should fill usage gaps.

        Only cache-aware backends (llama.cpp, SGLang, vLLM) can supply a
        cached split, so a HuggingFace instance never warrants the round-trip.
        The upstream ``usage`` block stays authoritative; the host only fills
        holes (``cached_tokens`` above all, but also a missing prompt or
        completion count).
        """
        if instance.backend_type not in {"llamacpp", "sglang", "vllm"}:
            return False
        return (
            "prompt_tokens" not in usage_fields
            or "completion_tokens" not in usage_fields
            or "cached_tokens" not in usage_fields
        )

    @staticmethod
    def _clamp_cached_tokens(usage_fields: dict[str, Any]) -> dict[str, Any]:
        """Drop ``cached_tokens`` when it cannot be a real cache hit.

        A negative value or one exceeding ``prompt_tokens`` is a backend
        artifact; without a valid cached portion the row stays NULL rather
        than polluting the cache-hit rate with nonsense.
        """
        cached = usage_fields.get("cached_tokens")
        if cached is None:
            return usage_fields
        prompt = usage_fields.get("prompt_tokens")
        if (
            prompt is None
            or not isinstance(cached, int)
            or cached < 0
            or cached > prompt
        ):
            out = dict(usage_fields)
            out.pop("cached_tokens", None)
            return out
        return usage_fields

    async def _fill_usage_gaps(
        self,
        usage_fields: dict[str, Any],
        instance: RegistryEntry,
        *,
        within_s: int | None = None,
    ) -> dict[str, Any]:
        """Fill missing tokens from the host's last-generation metrics.

        The upstream usage block stays authoritative: the host only fills
        holes (``cached_tokens`` above all, but also a missing prompt or
        completion count). Only cache-aware backends (llama.cpp, SGLang,
        vLLM) can supply a cached split, so HuggingFace never warrants the
        round-trip.

        When the only gap is the cached split and a recent host answer also
        lacked one, the instance's backoff escalates and the round-trip is
        skipped until the backoff window elapses -- old backends that never
        emit ``prompt_tokens_details`` would otherwise cost an HTTP call on
        every request, while a one-off concurrency race costs a single
        re-probe instead of a 60s suppression. A failed fetch (``None``)
        never arms that cache: a transient blip or an out-of-window record is
        not proof that the backend lacks a split, so the next request gets a
        fresh chance to fill. A successful fill resets the backoff to the
        base window.
        """
        if not self._usage_need_host_fallback(usage_fields, instance):
            return usage_fields
        key = f"{instance.host_id}/{instance.instance_id}"
        only_cached_missing = (
            "prompt_tokens" in usage_fields
            and "completion_tokens" in usage_fields
            and "cached_tokens" not in usage_fields
        )
        self._attribution.setdefault(
            key, {"upstream_split": 0, "host_fill_success": 0, "skip": 0}
        )
        if "cached_tokens" in usage_fields:
            self._attribution[key]["upstream_split"] += 1
        # The miss-check read and the arm below are separated by the fetch
        # await, so two concurrent coroutines for the same key can both pass
        # the check with misses==0 and both arm the window (8s instead of
        # 4s). The per-key lock serializes check -> fetch -> arm, so the
        # second coroutine sees the armed window and skips instead.
        lock = self._arm_locks.setdefault(key, asyncio.Lock())
        async with lock:
            if only_cached_missing:
                misses = self._no_cached_misses.get(key, 0)
                if misses and time.monotonic() < self._no_cached_until.get(key, 0.0):
                    self._attribution[key]["skip"] += 1
                    return usage_fields
            if only_cached_missing and (
                within_s is None or within_s < _CACHED_FILL_WINDOW_S
            ):
                # Counts are already attributed upstream; only the split is
                # borrowed, so the strict concurrency window does not apply.
                within_s = _CACHED_FILL_WINDOW_S
            host_metrics = await self._fetch_last_generation_metrics(
                instance.host_id, instance.instance_id, within_s=within_s
            )
            if host_metrics is None:
                return usage_fields
            if "cached_tokens" not in host_metrics:
                self._no_cached_misses[key] = self._no_cached_misses.get(key, 0) + 1
                self._no_cached_until[key] = time.monotonic() + min(
                    _NEGATIVE_BACKOFF_BASE_S * 2 ** (self._no_cached_misses[key] - 1),
                    _NEGATIVE_CACHE_TTL_S,
                )
            else:
                self._no_cached_misses[key] = 0
                self._attribution[key]["host_fill_success"] += 1
        return {**host_metrics, **usage_fields}

    def _metrics_semaphore(self) -> asyncio.Semaphore:
        """One last-generation probe semaphore per event loop.

        Usage-fill probes run per request, so without a bound a burst of
        requests for distinct instance hostnames would put more lookups on the
        probe HTTP DNS lane than the share reserved for it. Keyed by loop like
        the fan-out semaphore for the test suite's loop-per-test.
        """
        loop_id = id(asyncio.get_running_loop())
        semaphore = self._metrics_semaphores.get(loop_id)
        if semaphore is None:
            semaphore = asyncio.Semaphore(_HOST_METRICS_CONCURRENCY)
            self._metrics_semaphores[loop_id] = semaphore
        return semaphore

    async def _fetch_last_generation_metrics(
        self, host_id: str, instance_id: str, within_s: int | None = None
    ) -> dict[str, Any] | None:
        """Fetch the host's last-generation metrics.

        ``None`` means the call failed (timeout, non-200, no host/session) and
        is distinct from a successful answer that simply lacks a cached split.
        Callers use the distinction: a transient failure must not be taken as
        proof that the backend cannot supply ``cached_tokens``.

        Probes are bounded to _HOST_METRICS_CONCURRENCY at a time so a burst
        of per-request fills cannot fill the probe HTTP DNS lane.
        """
        try:
            # Best-effort host probe: use the poll session so an unresolvable
            # host name resolves on the isolated lane, not the shared pool.
            await self._ensure_poll_session()
            if not self._poll_session:
                return None
            host = await host_db.get_host(host_id)
            if not host:
                return None
            url = f"{host.url}/instances/{instance_id}/last-generation"
            if within_s is not None and within_s >= 0:
                url += f"?within_s={int(within_s)}"
            headers = {"X-API-Key": host.api_key}
            timeout = aiohttp.ClientTimeout(total=_USAGE_FILL_TIMEOUT_S)
            # Bound the semaphore queue wait and the request together: a burst
            # of fills for distinct instances queues behind the metrics share,
            # and that wait must not add unbounded latency to the response
            # path.
            async with asyncio.timeout(_USAGE_FILL_TIMEOUT_S):
                async with (
                    self._metrics_semaphore(),
                    self._poll_session.get(
                        url, headers=headers, timeout=timeout
                    ) as resp,
                ):
                    if resp.status != 200:
                        return None
                    data = await resp.json()
                    out: dict[str, Any] = {}
                    if isinstance(data.get("prompt_tokens"), (int, float)):
                        out["prompt_tokens"] = int(data["prompt_tokens"])
                    if isinstance(data.get("generated_tokens"), (int, float)):
                        out["completion_tokens"] = int(data["generated_tokens"])
                    if isinstance(data.get("cached_tokens"), (int, float)):
                        out["cached_tokens"] = int(data["cached_tokens"])
                    if isinstance(data.get("prompt_eval_tokens"), (int, float)):
                        out["prompt_eval_tokens"] = int(data["prompt_eval_tokens"])
                    if isinstance(data.get("total_tokens"), (int, float)):
                        out["total_tokens"] = int(data["total_tokens"])
                    elif "prompt_tokens" in out and "completion_tokens" in out:
                        out["total_tokens"] = (
                            out["prompt_tokens"] + out["completion_tokens"]
                        )
                    if data.get("source"):
                        out["source"] = str(data["source"])
                    if isinstance(data.get("decode_tps"), (int, float)):
                        out["decode_tps"] = float(data["decode_tps"])
                    if isinstance(data.get("decode_ms_per_token"), (int, float)):
                        out["decode_ms_per_token"] = float(data["decode_ms_per_token"])
                    return out
        except Exception:  # noqa: BLE001
            return None

    async def _fetch_instance_context_size(self, instance: RegistryEntry) -> int | None:
        """Fetch ctx_size from solar-host when the cached registry entry lacks it."""
        if instance.backend_type != "llamacpp":
            return None
        try:
            # Best-effort host probe: use the poll session so an unresolvable
            # host name resolves on the isolated lane, not the shared pool.
            await self._ensure_poll_session()
            if not self._poll_session:
                return None
            host = await host_db.get_host(instance.host_id)
            if not host:
                return None
            url = f"{host.url}/instances/{instance.instance_id}"
            headers = {"X-API-Key": host.api_key}
            timeout = aiohttp.ClientTimeout(total=settings.models_fanout_timeout_s)
            async with self._poll_session.get(
                url, headers=headers, timeout=timeout
            ) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
                return RegistryEntry._extract_context_size(data)
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _upstream_body(
        instance: RegistryEntry,
        data: dict[str, Any],
        *,
        stream: bool = False,
        virtual: bool = False,
        endpoint: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Translate the request's ``model`` to the name the backend serves.

        Solar routes on the alias, but a backend cannot always be launched
        under it: SGLang reads ``a:b`` as base model ``a`` plus LoRA adapter
        ``b`` and answers "LoRA adapter b is not loaded", so the host serves a
        colon-free name and reports it. Forwarding the alias verbatim would
        turn every request to such an instance into a 400.

        A virtual-model request is the second case: the client named ``core``,
        the router resolved it to this instance's alias, but the backend only
        answers the name it reports. When that equals the alias (vLLM serves
        the alias verbatim), the ``served != alias`` gate alone would forward
        ``core`` and the instance would 404 — *virtual* marks such requests
        and forces the rewrite. When the host is too old to report a served
        name, the rewrite targets the alias instead: it is the only name that
        ever existed on the host side.

        Backends that do serve the alias (llama.cpp, HuggingFace) keep the
        ``model`` field as the client sent it — rewriting it would change
        long-standing behaviour for them. vLLM also serves the alias, but its
        lookup is exact-match: a partial (prefix-resolved) name is unanswerable
        there, a pre-existing gap for direct requests.

        When *endpoint* is ``/v1/systemone`` on a llama.cpp instance, the System
        One ``assets`` map is translated to llama.cpp's media data URLs and the
        reference placeholders are rewritten; HuggingFace targets and all other
        endpoints keep the original assets form untouched.

        With *stream* the caller is the streaming relay, which can read the
        terminal ``usage`` block only when the upstream is asked to include
        it: ``stream_options.include_usage`` is merged into the body when the
        client did not already set it. The second return value reports
        whether this call injected it — the relay strips the usage chunk in
        that case, because the client never asked for it.

        Returns:
            Tuple of ``(body, injected_usage)``.
        """
        served = instance.served_model_name
        body = data
        if "model" in data:
            if served and (served != instance.model_alias or virtual):
                body = {**data, "model": served}
            elif virtual:
                # No reported served name (an older host): the alias is the
                # only name that ever existed on the host side.
                body = {**data, "model": instance.model_alias}

        injected = False
        if (
            endpoint == "/v1/systemone"
            and instance.backend_type == "llamacpp"
            and isinstance(body, dict)
            and isinstance(body.get("assets"), dict)
        ):
            body = OpenAIGateway._systemone_body_for_llamacpp(body)
        if stream:
            existing = body.get("stream_options") if isinstance(body, dict) else None
            if not isinstance(existing, dict) or not existing.get("include_usage"):
                body = {
                    **body,
                    "stream_options": {
                        **(existing if isinstance(existing, dict) else {}),
                        "include_usage": True,
                    },
                }
                injected = True

        return body, injected

    @staticmethod
    def _systemone_body_for_llamacpp(data: dict[str, Any]) -> dict[str, Any]:
        """Translate System One ``assets`` into llama.cpp's media extension.

        llama.cpp accepts media as data URLs in ``files``/``images``/``audio``
        and places them before the state without supporting asset-reference
        placeholders. Build the data URLs in request order and replace each
        reference inside the supported string fields with a positional
        ``[image N]`` marker. Mixing ``assets`` with any llama.cpp-native
        media field is rejected: native media is placed before the converted
        assets, so the positional markers would address the wrong image. A
        malformed or unsupported asset is rejected too instead of being
        forwarded untranslated, which would let a llama.cpp target answer
        text-only to an image question.
        """
        assets = data.get("assets")
        if not isinstance(assets, dict):
            return data
        images: list[str] = []
        markers: dict[str, str] = {}
        for ref, asset in assets.items():
            if not isinstance(ref, str) or not ref or not isinstance(asset, dict):
                raise SystemOneAssetConflictError(
                    "asset map keys must be non-empty strings and assets must "
                    "be objects"
                )
            asset_type = asset.get("type", "image")
            if asset_type not in (None, "", "image"):
                raise SystemOneAssetConflictError(
                    f"unsupported asset type {asset_type!r} for asset {ref!r}"
                )
            fmt = asset.get("format")
            data_base64 = asset.get("data_base64")
            if not isinstance(fmt, str) or not fmt:
                raise SystemOneAssetConflictError(f"asset {ref!r} is missing a format")
            image_format = fmt.strip().lower()
            if image_format not in ("png", "jpeg", "jpg"):
                raise SystemOneAssetConflictError(
                    f"unsupported asset format {fmt!r} for asset {ref!r}"
                )
            if image_format == "jpg":
                # Emit the canonical subtype in the data URL; ``image/jpg`` is
                # not a registered MIME type.
                image_format = "jpeg"
            if not isinstance(data_base64, str) or not data_base64:
                raise SystemOneAssetConflictError(
                    f"asset {ref!r} is missing data_base64"
                )
            markers[ref] = f"[image {len(images) + 1}]"
            images.append(f"data:image/{image_format};base64,{data_base64}")

        updated = {key: value for key, value in data.items() if key != "assets"}
        if images:
            if any(updated.get(key) for key in ("images", "files", "audio")):
                raise SystemOneAssetConflictError(
                    "cannot combine 'assets' with native 'images', 'files' or "
                    "'audio' fields"
                )
            updated["images"] = images

        if markers:
            ordered_refs = sorted(markers, key=len, reverse=True)
            pattern = re.compile("|".join(re.escape(ref) for ref in ordered_refs))
            if "state" in updated:
                updated["state"] = OpenAIGateway._replace_systemone_refs(
                    updated["state"], pattern, markers
                )
            questions = updated.get("questions")
            if isinstance(questions, dict):
                rewritten: dict[Any, Any] = {}
                for question_id, question in questions.items():
                    if not isinstance(question, dict):
                        rewritten[question_id] = question
                        continue
                    updated_question = dict(question)
                    if "instructions" in updated_question:
                        updated_question["instructions"] = (
                            OpenAIGateway._replace_systemone_refs(
                                updated_question["instructions"], pattern, markers
                            )
                        )
                    if "criteria" in updated_question:
                        updated_question["criteria"] = (
                            OpenAIGateway._replace_systemone_refs(
                                updated_question["criteria"], pattern, markers
                            )
                        )
                    rewritten[question_id] = updated_question
                updated["questions"] = rewritten
        return updated

    @staticmethod
    def _replace_systemone_refs(
        value: Any,
        pattern: re.Pattern[str],
        markers: dict[str, str],
    ) -> Any:
        """Replace asset references in string values, never in object keys."""

        def replace_text(text: str) -> str:
            return pattern.sub(lambda match: markers[match.group(0)], text)

        if isinstance(value, str):
            return replace_text(value)
        if not isinstance(value, (dict, list)):
            return value
        root: Any = {} if isinstance(value, dict) else []
        stack: list[tuple[Any, Any]] = [(value, root)]
        while stack:
            source, target = stack.pop()
            if isinstance(source, dict):
                for key, item in source.items():
                    if isinstance(item, str):
                        target[key] = replace_text(item)
                    elif isinstance(item, list):
                        child_list: list[Any] = []
                        target[key] = child_list
                        stack.append((item, child_list))
                    elif isinstance(item, dict):
                        child_dict: dict[Any, Any] = {}
                        target[key] = child_dict
                        stack.append((item, child_dict))
                    else:
                        target[key] = item
            else:
                for item in source:
                    if isinstance(item, str):
                        target.append(replace_text(item))
                    elif isinstance(item, list):
                        child_list = []
                        target.append(child_list)
                        stack.append((item, child_list))
                    elif isinstance(item, dict):
                        child_dict = {}
                        target.append(child_dict)
                        stack.append((item, child_dict))
                    else:
                        target.append(item)
        return root

    @staticmethod
    def _upstream_fields(
        instance: RegistryEntry,
        fields: list[tuple[str, str]],
        *,
        virtual: bool = False,
    ) -> list[tuple[str, str]]:
        """The multipart twin of :meth:`_upstream_body`.

        ``model`` is rewritten to the name the backend serves. The three audio
        backends always serve the alias, so the rewrite also covers a partial
        name control resolved (whisper, whisper-tiny): the shim matches the alias
        exactly, so forwarding the partial name would 404 there.
        """
        served = instance.served_model_name
        rewrite = bool(
            instance.backend_type in ("whispercpp", "nemospeech", "huggingface_audio")
        )
        if served and (served != instance.model_alias or virtual):
            rewrite = True
        if rewrite:
            target = served or instance.model_alias
            return [
                ("model", target) if name == "model" else (name, value)
                for name, value in fields
            ]
        return list(fields)

    async def _multipart_form(
        self,
        instance: RegistryEntry,
        upload: MultipartUpload,
        *,
        virtual: bool = False,
    ) -> tuple[aiohttp.FormData, BinaryIO]:
        """Build the multipart body and the handle that streams it.

        A fresh handle is opened per attempt (the caller closes it): aiohttp does
        not close a user-supplied file after a successful post but DOES close it
        after a connection error, so a retry needs its own handle.
        """
        form = aiohttp.FormData()
        for name, value in self._upstream_fields(
            instance, upload.fields, virtual=virtual
        ):
            form.add_field(name, value)
        # The caller owns the handle's lifetime: it must stay open across the
        # post and be closed per attempt, so it is deliberately not a context
        # manager. The open is a filesystem call, so it runs in a worker thread
        # and never blocks the event loop.
        handle = await asyncio.to_thread(open, upload.path, "rb")
        form.add_field(
            "file",
            handle,
            filename=upload.filename,
            content_type=upload.content_type,
        )
        return form, handle

    def _sse_usage(self, payload: bytes) -> tuple[dict[str, Any], bool] | None:
        """Extract the OpenAI usage block from one SSE *data:* event.

        Returns None for events without a JSON payload carrying a ``usage``
        object (content chunks, ``[DONE]``, ping lines). The second tuple
        element reports whether the chunk is a *usage-only* terminal chunk
        (``choices`` is an empty list, per the OpenAI contract): a backend
        that attaches usage to a content-carrying or finish chunk is not
        usage-only, and its content must reach the client.
        """
        text = payload.decode("utf-8", "replace")
        data_value: str | None = None
        for raw in text.splitlines():
            if raw.startswith("data:"):
                data_value = raw[5:].lstrip()
                break
        if data_value is None or data_value == "[DONE]":
            return None
        try:
            parsed = json.loads(data_value)
        except (ValueError, TypeError):
            return None
        if not isinstance(parsed, dict):
            return None
        usage = parsed.get("usage")
        if not isinstance(usage, dict) or not usage:
            return None
        fields = self._extract_usage_from_result(parsed)
        if not fields:
            return None
        choices = parsed.get("choices")
        usage_only = isinstance(choices, list) and len(choices) == 0
        return fields, usage_only

    @staticmethod
    def _restore_alias_in_models(
        payload: dict[str, Any], instance: RegistryEntry
    ) -> dict[str, Any]:
        """Advertise the alias for an instance serving under a different name.

        The upstream reports what it was launched with, and that name does not
        route: :meth:`_resolve_model_name` only matches registry keys, which are
        aliases. Left alone, ``/v1/models`` would advertise a name whose next
        request 404s.
        """
        served = instance.served_model_name
        alias = instance.model_alias
        if not served or served == alias:
            return payload

        patched = dict(payload)
        # Ollama-style entries name the model twice; OpenAI-style entries once.
        for key, name_fields in (("models", ("name", "model")), ("data", ("id",))):
            entries = patched.get(key)
            if not isinstance(entries, list):
                continue
            patched[key] = [
                (
                    {**e, **{f: alias for f in name_fields if e.get(f) == served}}
                    if isinstance(e, dict)
                    else e
                )
                for e in entries
            ]
        return patched

    @staticmethod
    def _override_context_metadata(
        model: dict[str, Any], context_size: int | None
    ) -> dict[str, Any]:
        if not context_size:
            return model

        updated = dict(model)
        meta = dict(updated.get("meta") or {})
        if meta:
            meta["n_ctx_train"] = context_size
            meta["ctx_size"] = context_size
            updated["meta"] = meta

        details = updated.get("details")
        if isinstance(details, dict):
            updated["details"] = {
                **details,
                "context_length": context_size,
            }

        return updated

    async def get_available_models(
        self, model_patterns: list[str] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        """Cached aggregate /v1/models for the key's model scope.

        The cache is keyed by the sorted ``model_patterns`` (``None`` when the
        key is unscoped), and a per-scope lock makes a burst of misses trigger
        one build instead of one fan-out per request.
        """
        scope = tuple(sorted(model_patterns)) if model_patterns is not None else None
        cached = model_list_cache.get(scope)
        if cached is not None:
            return cached
        async with model_list_cache.lock(scope):
            cached = model_list_cache.get(scope)
            if cached is not None:
                return cached
            generation = model_list_cache.generation
            result = await self._build_available_models(model_patterns)
            model_list_cache.set(scope, result, generation=generation)
            return result

    def _fanout_semaphore(self) -> asyncio.Semaphore:
        """One fan-out semaphore per event loop (one loop per process).

        A per-build semaphore would let two scoped builds run their probes at
        the same time and multiply the backend load; this one bounds the whole
        process while staying safe for a test suite that runs a loop per test.
        The configured concurrency is clamped to
        _MODELS_FANOUT_CONCURRENCY_CAP, the share of the probe HTTP DNS lane
        reserved for the fan-out.
        """
        loop_id = id(asyncio.get_running_loop())
        semaphore = self._fanout_semaphores.get(loop_id)
        if semaphore is None:
            semaphore = asyncio.Semaphore(
                min(
                    max(1, settings.models_fanout_concurrency),
                    _MODELS_FANOUT_CONCURRENCY_CAP,
                )
            )
            self._fanout_semaphores[loop_id] = semaphore
        return semaphore

    async def _build_available_models(
        self, model_patterns: list[str] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        """Aggregate /v1/models from all registered upstream instances.

        Returns a dict with both an Ollama-style ``models`` array and an
        OpenAI-style ``data`` array (matching llama.cpp's exact response shape).
        Both arrays carry a ``capabilities`` field on each entry, which is what
        downstream apps (Orchestrator, etc.) use to differentiate text-only
        from multimodal models. For llama.cpp upstreams the ``data[*]`` entry
        has no ``capabilities``, so we copy it over from the parallel
        ``models[*]`` entry (matched by ``name == id``).

        ``model_patterns`` (model scope) restricts which registry aliases are
        advertised; ``None`` keeps the response unrestricted.

        The per-alias probes run in parallel under a semaphore and a bounded
        timeout: one slow backend cannot stall the list, and a failed alias
        falls back to its alias entry.
        """
        await self._ensure_poll_session()
        if not self._poll_session:
            return {"models": [], "data": []}

        registry = await registry_store.get_registry()
        if model_patterns is not None:
            allowed = set(filter_aliases_for_patterns(model_patterns, registry))
            registry = {
                alias: insts for alias, insts in registry.items() if alias in allowed
            }

        semaphore = self._fanout_semaphore()
        timeout = aiohttp.ClientTimeout(total=settings.models_fanout_timeout_s)
        aliases = list(registry)
        outcomes = await asyncio.gather(
            *(
                self._models_for_alias(
                    self._poll_session, alias, instances, semaphore, timeout
                )
                for alias, instances in registry.items()
            ),
            return_exceptions=True,
        )

        data_dict: dict[str, dict[str, Any]] = {}
        ollama_dict: dict[str, dict[str, Any]] = {}
        for alias, outcome in zip(aliases, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                instances = registry.get(alias) or []
                instance = instances[0] if instances else None
                data, ollama = self._alias_fallback(
                    alias,
                    instance,
                    instance.context_size if instance else None,
                )
            else:
                _alias, data, ollama = outcome
            for key, value in data.items():
                data_dict.setdefault(key, value)
            for key, value in ollama.items():
                ollama_dict.setdefault(key, value)

        result = {
            "models": list(ollama_dict.values()),
            "data": list(data_dict.values()),
        }
        await self._append_virtual_entries(result, model_patterns)
        return result

    async def _models_for_alias(
        self,
        session: aiohttp.ClientSession,
        alias: str,
        instances: list[RegistryEntry],
        semaphore: asyncio.Semaphore,
        timeout: aiohttp.ClientTimeout,
    ) -> tuple[str, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Probe one alias's backend; fall back to the alias on failure."""
        data: dict[str, dict[str, Any]] = {}
        ollama: dict[str, dict[str, Any]] = {}
        if not instances:
            return alias, data, ollama
        instance = instances[0]
        async with semaphore:
            context_size = instance.context_size
            if context_size is None:
                context_size = await self._fetch_instance_context_size(instance)
            try:
                url = f"{instance.url}/v1/models"
                headers = {"Authorization": f"Bearer {instance.api_key}"}
                async with session.get(
                    url, headers=headers, timeout=timeout
                ) as response:
                    if response.status == 200:
                        payload = self._restore_alias_in_models(
                            await response.json(), instance
                        )
                        fallback_caps = (
                            list(instance.capabilities)
                            if instance.capabilities
                            else (
                                self._fallback_capabilities(instance.backend_type)
                                if instance.backend_type == "huggingface_decision"
                                else []
                            )
                        )

                        ollama_models = payload.get("models") or []
                        caps_by_name: dict[str, list[str]] = {}
                        for m in ollama_models:
                            if not isinstance(m, dict):
                                continue
                            raw_name = m.get("name")
                            if not isinstance(raw_name, str) or not raw_name:
                                raw_name = m.get("model")
                            if not isinstance(raw_name, str) or not raw_name:
                                continue
                            name = raw_name
                            raw_caps = m.get("capabilities")
                            upstream_caps = (
                                list(raw_caps)
                                if isinstance(raw_caps, list) and raw_caps
                                else None
                            )
                            if name not in ollama:
                                entry = self._stamp_model_metadata(
                                    self._override_context_metadata(m, context_size),
                                    name,
                                )
                                resolved_caps = self._effective_model_capabilities(
                                    instance, upstream_caps, fallback_caps
                                )
                                if resolved_caps is not None:
                                    entry = {
                                        **entry,
                                        "capabilities": resolved_caps,
                                    }
                                ollama[name] = entry
                            if upstream_caps is not None:
                                caps_by_name[name] = upstream_caps

                        oai_data = payload.get("data") or []
                        for model in oai_data:
                            if not isinstance(model, dict):
                                continue
                            model_id = model.get("id", alias)
                            current_caps = model.get("capabilities")
                            upstream_caps = (
                                list(current_caps)
                                if isinstance(current_caps, list) and current_caps
                                else caps_by_name.get(model_id)
                            )
                            resolved_caps = self._effective_model_capabilities(
                                instance, upstream_caps, fallback_caps
                            )
                            if resolved_caps is not None:
                                model = {
                                    **model,
                                    "capabilities": resolved_caps,
                                }
                            model = self._override_context_metadata(model, context_size)
                            if model_id not in data:
                                data[model_id] = model
            except Exception:  # noqa: BLE001
                data, ollama = self._alias_fallback(alias, instance, context_size)
        return alias, data, ollama

    def _alias_fallback(
        self,
        alias: str,
        instance: RegistryEntry | None,
        context_size: int | None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Alias-only entry for an alias whose probe failed."""
        fallback_caps = (
            list(
                instance.capabilities
                or self._fallback_capabilities(instance.backend_type)
            )
            if instance is not None
            else []
        )
        created = int(datetime.now(timezone.utc).timestamp())
        data = {
            "id": alias,
            "object": "model",
            "created": created,
            "owned_by": "solar",
            "capabilities": fallback_caps,
        }
        data = self._override_context_metadata(data, context_size)
        ollama = {
            "name": alias,
            "model": alias,
            "modified_at": "",
            "size": "",
            "digest": "",
            "type": "model",
            "tags": [""],
            "capabilities": fallback_caps,
            "parameters": "",
            "details": {
                "parent_model": "",
                "format": "",
                "family": "",
                "families": [""],
                "parameter_size": "",
                "quantization_level": "",
            },
        }
        ollama = self._stamp_model_metadata(
            self._override_context_metadata(ollama, context_size), alias
        )
        return {alias: data}, {alias: ollama}

    @staticmethod
    def _stamp_model_metadata(
        model: dict[str, Any], fallback_name: str
    ) -> dict[str, Any]:
        """Ensure Ollama-style entries carry TypeSafe ``ModelMetadata`` fields.

        Decision clients (the TypeSafe SDK's ``models.list()``) require
        ``name``, ``description`` and ``release_date`` on every entry; upstream
        llama.cpp and hf_server payloads may omit the latter two, so unknown
        values become empty strings.
        """
        updated = dict(model)
        name = updated.get("name")
        if not isinstance(name, str) or not name:
            model_name = updated.get("model")
            if isinstance(model_name, str) and model_name:
                updated["name"] = model_name
            elif isinstance(fallback_name, str) and fallback_name:
                updated["name"] = fallback_name
            else:
                updated["name"] = ""
        for field in ("description", "release_date"):
            if not isinstance(updated.get(field), str):
                updated[field] = ""
        return updated

    @staticmethod
    def _effective_model_capabilities(
        instance: RegistryEntry,
        upstream_caps: list[str] | None,
        fallback_caps: list[str],
    ) -> list[str] | None:
        """Resolve the capabilities advertised for one probed model entry.

        llama.cpp serves decision models through its ordinary chat server and
        advertises the generic ``["completion", "multimodal"]`` capabilities,
        not ``"decision"``. For decision instances the host-derived
        capabilities (``"decision"`` plus ``"multimodal"`` when an mmproj is
        configured) are authoritative. Every other backend keeps upstream
        truth: hf_server itself reports whether a decision model's processor
        handles images.

        Host-reported capabilities are a precondition for the override: a
        llama.cpp registry entry without them reaches this method with an
        empty ``fallback_caps`` and keeps the upstream advertisement, since
        ``RegistryEntry`` carries no model-type marker to identify a decision
        GGUF. When upstream provides no capabilities either, that empty
        fallback resolves to ``None`` so the key stays absent instead of
        inventing ``completion``.
        """
        if instance.backend_type == "llamacpp" and "decision" in fallback_caps:
            return list(fallback_caps)
        if upstream_caps is not None:
            return list(upstream_caps)
        if fallback_caps:
            return list(fallback_caps)
        return None

    @staticmethod
    def _fallback_capabilities(backend_type: str) -> list[str]:
        """Best-effort capabilities when upstream /v1/models is unreachable."""
        if backend_type == "huggingface_classification":
            return ["classification"]
        if backend_type == "huggingface_embedding":
            return ["embedding"]
        if backend_type == "huggingface_decision":
            return ["decision"]
        if backend_type in ("whispercpp", "nemospeech", "huggingface_audio"):
            return ["transcription"]
        return ["completion"]

    async def _get_virtuals(self):
        """Cached virtual model list, loading from the DB on a miss."""
        virtuals = virtual_model_cache.get_all()
        if virtuals is None:
            from app.database.virtual_models import virtual_model_db

            virtuals = await virtual_model_db.list_all()
            virtual_model_cache.set_all(virtuals)
        return virtuals

    async def _resolve_virtual(
        self,
        model: str,
        model_patterns: list[str] | None,
        *,
        cheap_registry: bool = False,
    ) -> tuple[str | None, dict[str, str], VirtualModelContract | None]:
        """Pre-resolution for virtual models (S-060).

        If ``model`` names a virtual model, walk its targets in order and
        return the first target that has a healthy, contract-satisfying
        instance. Per-target reasons (``unavailable`` /
        ``contract_violation: ...``) are collected for the failure path.

        The returned contract is also threaded into instance selection
        (``contract_filter``) so the load balancer can never hand the request
        an instance that violates the guarantee — with a heterogeneous alias
        (rolling upgrade), pre-resolution alone would be insufficient.

        Virtuals honor endpoint model scoping: when patterns are set and the
        virtual name does not match, it is treated as unknown so a scoped
        endpoint cannot reach it by any spelling.

        With ``cheap_registry`` (admission path) target instances and aliases
        are fetched with targeted HKEYS/HGET lookups instead of loading the
        whole registry; resolution semantics are unchanged.

        Returns ``(target_alias, reasons, contract)``; ``target_alias`` is
        None when the name is not a virtual model (normal registry flow) or
        when every target failed (reasons then say why).
        """
        virtuals = await self._get_virtuals()
        vm = next((v for v in virtuals if v.name == model), None)
        if vm is None:
            return None, {}, None

        if model_patterns is not None and not filter_aliases_for_patterns(
            model_patterns, [model]
        ):
            return None, {}, None

        if not vm.targets:
            return None, {"<none>": "no targets configured"}, vm.contract

        registry = {} if cheap_registry else await registry_store.get_registry()
        reasons: dict[str, str] = {}
        for target in vm.targets:
            if cheap_registry:
                instances = await registry_store.get_instances_for_model(target)
            else:
                instances = registry.get(target)
            if not instances:
                reasons[target] = "unavailable"
                continue
            satisfying = [
                inst
                for inst in instances
                if contract_violation(inst.context_size, inst.capabilities, vm.contract)
                is None
            ]
            if not satisfying:
                sample = instances[0]
                reason = contract_violation(
                    sample.context_size, sample.capabilities, vm.contract
                )
                reasons[target] = f"contract_violation: {reason}"
                continue
            # Hand the real alias to the normal routing loop: it re-resolves
            # health/load-balancing for us and translates served_model_name.
            # Targets are resolved WITHOUT the endpoint's model_patterns: the
            # virtual name is the scope boundary, so endpoints may bind to a
            # virtual whose targets rotate outside their glob scope. The
            # contract rides along as a per-instance candidate filter.
            resolved = await (
                self._resolve_model_name_for_admission(target, None)
                if cheap_registry
                else self._resolve_model_name(target, None)
            )
            if resolved is None:
                reasons[target] = "unavailable"
                continue
            return resolved, reasons, vm.contract
        return None, reasons, vm.contract

    @staticmethod
    def _virtual_entry(vm) -> dict[str, Any]:
        """Common synthetic /v1/models fields for a virtual model.

        ``created`` is the row's real creation timestamp when available
        (the cursor-alias constant otherwise); ``root``/``parent`` are
        deliberately omitted — after failover there is no single upstream
        the name can be attributed to.
        """
        ctx = vm.contract.context_size
        if vm.created_at:
            try:
                created = int(datetime.fromisoformat(vm.created_at).timestamp())
            except ValueError:
                created = 1_787_143_953
        else:
            created = 1_787_143_953
        return {
            "created": created,
            "owned_by": "solar-virtual",
            **({"max_model_len": ctx} if ctx is not None else {}),
            **(
                {"capabilities": list(vm.contract.capabilities)}
                if vm.contract.capabilities
                else {}
            ),
        }

    async def _append_virtual_entries(
        self,
        result: dict[str, list[dict[str, Any]]],
        model_patterns: list[str] | None,
    ) -> None:
        """Advertise virtual models in /v1/models (S-060).

        Appends one synthetic entry per virtual model into both the Ollama-
        style and OpenAI-style arrays, filtered by the endpoint's model
        patterns like any real alias. Declared contract fields are exposed
        (max_model_len, capabilities) so clients can validate locally; the
        upstream fetch above cannot see virtuals because virtual names are
        absent from the registry.
        """
        virtuals = await self._get_virtuals()
        if not virtuals:
            return
        if model_patterns is not None:
            allowed = set(
                filter_aliases_for_patterns(
                    model_patterns, [vm.name for vm in virtuals]
                )
            )
            virtuals = [vm for vm in virtuals if vm.name in allowed]
        for vm in virtuals:
            result["data"].append({"id": vm.name, **OpenAIGateway._virtual_entry(vm)})
            ollama_entry = {
                "name": vm.name,
                "model": vm.name,
                **OpenAIGateway._virtual_entry(vm),
            }
            result["models"].append(
                OpenAIGateway._stamp_model_metadata(ollama_entry, vm.name)
            )

    async def _resolve_model_name(
        self, model: str, model_patterns: list[str] | None = None
    ) -> str | None:
        registry = await registry_store.get_registry()
        if model_patterns is not None:
            allowed = set(filter_aliases_for_patterns(model_patterns, registry))
            registry = {
                alias: insts for alias, insts in registry.items() if alias in allowed
            }
        if registry.get(model):
            return model
        matching = [m for m in registry if m.startswith(model) and registry[m]]
        if matching:
            return min(matching)
        return None

    async def _resolve_model_name_for_admission(
        self, model: str, model_patterns: list[str] | None = None
    ) -> str | None:
        """Resolve an alias for admission with targeted registry lookups.

        Same exact-then-prefix semantics as ``_resolve_model_name`` — a name
        matches only when it has at least one instance, and prefix matches
        pick the lexicographically smallest non-empty alias — without the
        full HGETALL plus validation of every registry entry on the hot path.
        """
        names = await registry_store.get_all_model_names()
        if model_patterns is not None:
            names = filter_aliases_for_patterns(model_patterns, names)
        if model in names and await registry_store.get_instances_for_model(model):
            return model
        matching = sorted(
            name for name in names if name.startswith(model) and name != model
        )
        for candidate in matching:
            if await registry_store.get_instances_for_model(candidate):
                return candidate
        return None

    def _parse_model_size(self, alias: str) -> float | None:
        try:
            size_token = alias.rsplit(":", 1)[-1] if ":" in alias else alias
            match = re.fullmatch(
                r"(?:(\d+)\s*x\s*)?(\d+(?:\.\d+)?)\s*([bBmM])", size_token
            )
            if not match:
                return None
            multiplier_str, value_str, unit = match.groups()
            multiplier = int(multiplier_str) if multiplier_str else 1
            value = float(value_str)
            if unit.lower() == "b":
                return multiplier * value
            if unit.lower() == "m":
                return multiplier * (value / 1000.0)
            return None
        except Exception:  # noqa: BLE001
            return None

    async def _get_next_instance(
        self,
        model: str,
        *,
        exclude_keys: set[str] | None = None,
        required_endpoint: str | None = None,
        model_patterns: list[str] | None = None,
        contract_filter: VirtualModelContract | None = None,
    ) -> RegistryEntry | None:
        """Select the best instance for a model using host-aware load balancing."""
        resolved_model = await self._resolve_model_name(model, model_patterns)
        if not resolved_model:
            return None

        registry = await registry_store.get_registry()
        available = registry.get(resolved_model, [])
        if not available:
            return None

        if contract_filter is not None:
            available = [
                inst
                for inst in available
                if contract_violation(
                    inst.context_size, inst.capabilities, contract_filter
                )
                is None
            ]
            if not available:
                return None

        if required_endpoint:
            available = [
                inst
                for inst in available
                if required_endpoint in inst.supported_endpoints
            ]
            if not available:
                return None

        healthy: list[RegistryEntry] = []
        fallback: list[RegistryEntry] = []
        for inst in available:
            ikey = f"{inst.host_id}-{inst.instance_id}"
            if exclude_keys and ikey in exclude_keys:
                continue
            is_h = await health_store.is_healthy(
                inst.host_id, inst.instance_id, health_ttl_s=settings.health_ttl_s
            )
            if is_h:
                healthy.append(inst)
            else:
                fallback.append(inst)

        candidates = healthy if healthy else fallback
        if not candidates:
            return None

        host_to_instances: dict[str, list[RegistryEntry]] = defaultdict(list)
        for inst in candidates:
            host_to_instances[inst.host_id].append(inst)

        candidate_host_ids = list(host_to_instances.keys())

        free_hosts: list[str] = []
        for hid in candidate_host_ids:
            count = await routing_store.get_host_active(hid)
            if count == 0:
                free_hosts.append(hid)

        if free_hosts:
            host_names = dict(
                zip(
                    free_hosts,
                    await asyncio.gather(
                        *[self._get_host_name(hid) for hid in free_hosts]
                    ),
                )
            )
            chosen_host = min(free_hosts, key=lambda h: host_names.get(h, h))
        else:
            host_weights: dict[str, float] = {}
            for hid in candidate_host_ids:
                host_weights[hid] = await routing_store.get_weight(hid)

            min_weight = min(host_weights.values()) if host_weights else 0.0
            min_hosts = [hid for hid, w in host_weights.items() if w == min_weight]

            host_names = dict(
                zip(
                    min_hosts,
                    await asyncio.gather(
                        *[self._get_host_name(hid) for hid in min_hosts]
                    ),
                )
            )
            chosen_host = min(min_hosts, key=lambda h: host_names.get(h, h))

        host_insts = host_to_instances[chosen_host]
        if len(host_insts) == 1:
            return host_insts[0]

        min_active = float("inf")
        best: list[RegistryEntry] = []
        for inst in host_insts:
            count = await routing_store.get_active(inst.host_id, inst.instance_id)
            if count < min_active:
                min_active = count
                best = [inst]
            elif count == min_active:
                best.append(inst)

        if len(best) == 1:
            return best[0]

        rr_idx = await routing_store.next_rr_index(resolved_model)
        return best[rr_idx % len(best)]

    async def _get_host_name(self, host_id: str) -> str:
        h = await host_db.get_host(host_id)
        return h.name if h and h.name else host_id

    # ── Routing infrastructure ────────────────────────────────

    async def _broadcast_routing_event(
        self,
        event_data: dict[str, Any],
        *,
        endpoint_id: str | None = None,
        api_key_id: str | None = None,
        api_key_name: str | None = None,
    ) -> None:
        """Broadcast a routing event to WebUI via Socket.IO and log to database.

        Also maintains the server-authoritative per-request registry at this
        single choke point: ``request_start`` creates an entry,
        ``request_routed``/``request_reroute`` update host/instance/model/attempt,
        and ``request_success``/``request_error`` delete it (a terminal event on
        any replica removes the entry regardless of which replica created it).
        """
        from dataclasses import asdict

        from app.database.logs import gateway_logger
        from app.socketio_app.webui_handlers import (
            broadcast_gateway_request,
            broadcast_to_webui,
        )

        event_type = event_data.get("type", "unknown")
        data = dict(event_data.get("data", {}))

        request_id = data.get("request_id")
        if request_id:
            try:
                await self._update_active_registry(
                    event_type,
                    data,
                    endpoint_id=endpoint_id,
                    api_key_id=api_key_id,
                    api_key_name=api_key_name,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning("Failed to update active request registry: %s", e)

        if event_type == WSMessageType.REQUEST_START:
            # Identity on the start payload lets a connected client label the
            # request immediately instead of waiting for the next snapshot.
            # Written unconditionally, null included: the client distinguishes
            # "management traffic" (null) from "this control plane did not
            # report an identity" (field absent), and those must not render the
            # same.
            data["api_key_id"] = api_key_id
            data["api_key_name"] = api_key_name

        try:
            summary = await gateway_logger.log_event(
                event_data,
                endpoint_id=endpoint_id,
                api_key_id=api_key_id,
                api_key_name=api_key_name,
            )
            if summary:
                await broadcast_gateway_request(asdict(summary))
        except Exception as e:  # noqa: BLE001
            logger.error("Logging error: %s", e)

        try:
            if endpoint_id is not None:
                data["endpoint_id"] = endpoint_id
            await broadcast_to_webui(event_type, data)
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to broadcast routing event to WebUI: %s", e)

    async def _update_active_registry(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        endpoint_id: str | None = None,
        api_key_id: str | None = None,
        api_key_name: str | None = None,
    ) -> None:
        """Apply an incoming routing event to the per-request active registry.

        This is also where request liveness is maintained: a start arms the
        heartbeat that keeps a long generation visible, every routed/reroute
        re-stamps the entry's no-progress ceiling and restarts that heartbeat
        (a request can outlive one segment by taking another attempt or moving
        to the next virtual target), and a terminal event disarms it before
        deleting the entry.
        """
        request_id = data.get("request_id")
        if not request_id:
            return
        ttl = self._request_ttl_s()
        if event_type == WSMessageType.REQUEST_START:
            await routing_store.create_request(
                request_id,
                model=data.get("model", ""),
                endpoint=data.get("endpoint", ""),
                endpoint_id=endpoint_id,
                client_ip=data.get("client_ip", ""),
                timestamp=data.get("timestamp", ""),
                api_key_id=api_key_id,
                api_key_name=api_key_name,
                deadline=(
                    datetime.now(timezone.utc)
                    + timedelta(seconds=settings.active_request_max_age_s)
                ).isoformat(),
                ttl=ttl,
            )
            self._start_request_heartbeat(request_id)
        elif event_type in (
            WSMessageType.REQUEST_ROUTED,
            WSMessageType.REQUEST_REROUTE,
        ):
            await routing_store.update_request(
                request_id,
                host_id=data.get("host_id"),
                host_name=data.get("host_name"),
                instance_id=data.get("instance_id"),
                resolved_model=data.get("resolved_model"),
                attempt=data.get("attempt"),
                endpoint_id=endpoint_id,
                deadline=(
                    datetime.now(timezone.utc)
                    + timedelta(seconds=settings.active_request_max_age_s)
                ).isoformat(),
                ttl=ttl,
            )
            self._refresh_request_heartbeat(request_id)
        elif event_type in (
            WSMessageType.REQUEST_SUCCESS,
            WSMessageType.REQUEST_ERROR,
        ):
            self._stop_request_heartbeat(request_id)
            await routing_store.delete_request(request_id)

        # Any registry change moves the per-model/per-user counts; the emit is
        # coalesced so a burst costs one scan.
        self._schedule_concurrency_emit()

    # ── Request liveness & concurrency ────────────────────────

    def _request_ttl_s(self) -> int:
        """Registry TTL: three heartbeats of slack or the snapshot's stale
        window, whichever is longer, never below 30 s.

        Delegates to the store's own fallback so an entry created with an
        explicit ``ttl`` and one that omits it live exactly as long.
        """
        return request_ttl_s()

    def _start_request_heartbeat(self, request_id: str) -> None:
        existing = self._request_heartbeats.get(request_id)
        if existing is not None and not existing.done():
            return
        task = self._spawn_task(
            self._request_heartbeat_loop(request_id),
            name=f"req-heartbeat:{request_id}",
        )
        self._request_heartbeats[request_id] = task

        def _forget(done: asyncio.Task, rid: str = request_id) -> None:
            if self._request_heartbeats.get(rid) is done:
                self._request_heartbeats.pop(rid, None)

        task.add_done_callback(_forget)

    def _refresh_request_heartbeat(self, request_id: str) -> None:
        """Restart a live request's heartbeat window at a new ceiling.

        Every ``request_routed`` / ``request_reroute`` re-stamps the Redis
        deadline, so this task's monotonic ceiling has to restart with it:
        otherwise a request that keeps routing (a new attempt, a new virtual
        target) is still dropped by the original deadline even though the entry
        is live. Popping before cancelling is what keeps the old task's
        done-callback from removing the replacement — its identity check
        compares against whatever is registered now.
        """
        previous = self._request_heartbeats.pop(request_id, None)
        if previous is not None and not previous.done():
            previous.cancel()
        self._start_request_heartbeat(request_id)

    def _stop_request_heartbeat(self, request_id: str) -> None:
        task = self._request_heartbeats.pop(request_id, None)
        if task is not None and not task.done():
            task.cancel()

    async def _request_heartbeat_loop(self, request_id: str) -> None:
        """Keep one live request's registry entry fresh until it ends.

        ``touch_request`` only writes to a key that still exists, so a terminal
        event handled on another replica ends this loop instead of resurrecting
        a ghost. A transient Redis error skips a beat rather than dropping the
        request from the live view.

        The loop also stops at the entry's no-progress ceiling. That is the case
        the heartbeat cannot detect by itself: if the terminal event was never
        emitted, every touch succeeds and the entry — plus this task — would live
        for as long as the replica does. A request that keeps routing restarts
        this window instead (``_refresh_request_heartbeat`` replaces the task on
        every routed/reroute), so the ceiling only reaps an entry that has gone
        silent.
        """
        interval = max(0.1, settings.active_request_heartbeat_s)
        ttl = self._request_ttl_s()
        deadline = time.monotonic() + max(0.05, settings.active_request_max_age_s)
        while True:
            await asyncio.sleep(interval)
            if time.monotonic() >= deadline:
                logger.warning(
                    "Request %s outlived the maximum registry age (%.0fs) without "
                    "a terminal event; dropping the entry",
                    request_id,
                    settings.active_request_max_age_s,
                )
                try:
                    await routing_store.delete_request(request_id)
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        "Failed to drop expired request %s: %s", request_id, exc
                    )
                return
            try:
                alive = await routing_store.touch_request(request_id, ttl=ttl)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Heartbeat failed for request %s: %s", request_id, exc)
                continue
            if not alive:
                return

    def _schedule_abandoned_request(
        self,
        request_id: str,
        model: str,
        endpoint_id: str | None,
        *,
        reason: str | None,
        instance: RegistryEntry | None = None,
        client_ip: str | None = None,
        api_key_id: str | None = None,
        api_key_name: str | None = None,
    ) -> None:
        """Terminal handling for a request that ended without a terminal event.

        Runs in its own task on purpose: when the client disconnects, the request
        coroutine sits inside an anyio cancel scope, so every inline ``await`` in
        its cleanup path re-raises ``CancelledError`` and nothing gets written.
        The registry entry then survives, and the heartbeat keeps refreshing it
        forever because touching an existing key always succeeds.

        One cleanup per request per replica: the first schedule claims the
        request in ``_abandon_scheduled`` and every later call returns without
        spawning a task. That matters on the streaming path, which schedules a
        silent cleanup (``reason=None``) when the body finished and then reaches
        the enclosing ``finally`` while the heartbeat is still registered
        (the spawned task has not run yet) — without the claim the ``finally``
        would schedule a second, loud cleanup, and whichever task won the
        registry delete would decide whether a completed request got an error
        row. First reason wins, so the silent one does.

        The atomic delete stays the guard across replicas: a cleanup on another
        replica deletes the key first and this one reads 0 and stays silent.
        """
        if request_id in self._abandon_scheduled:
            return
        self._abandon_scheduled[request_id] = reason
        task = self._spawn_task(
            self._finish_abandoned_request(
                request_id,
                model,
                endpoint_id,
                reason=reason,
                instance=instance,
                client_ip=client_ip,
                api_key_id=api_key_id,
                api_key_name=api_key_name,
            ),
            name=f"abandoned:{request_id}",
        )

        def _forget(done: asyncio.Task, rid: str = request_id) -> None:
            self._abandon_scheduled.pop(rid, None)

        task.add_done_callback(_forget)

    async def _finish_abandoned_request(
        self,
        request_id: str,
        model: str,
        endpoint_id: str | None,
        *,
        reason: str | None,
        instance: RegistryEntry | None = None,
        client_ip: str | None = None,
        api_key_id: str | None = None,
        api_key_name: str | None = None,
    ) -> None:
        self._stop_request_heartbeat(request_id)
        try:
            entry = await routing_store.get_request(request_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Abandoned-request lookup failed for %s: %s", request_id, exc
            )
            entry = None
        if entry is None:
            # A terminal event got there first; nothing to clean up and no
            # second error to report.
            return
        try:
            claimed = await routing_store.delete_request(request_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Abandoned-request delete failed for %s: %s", request_id, exc
            )
            return
        if not claimed:
            # Another cleanup (or a terminal event on this or another replica)
            # removed the entry between the read and the delete. That caller
            # owns the report; emitting here would duplicate the row.
            return
        if reason is None:
            return
        started = entry.get("timestamp")
        try:
            started_at = datetime.fromisoformat(started) if started else None
        except (TypeError, ValueError):
            started_at = None
        if started_at is not None and started_at.tzinfo is None:
            # The registry stores the start stamp as an opaque string, so an
            # entry written without an offset (seeded fixture, mixed-version
            # write) parses naive. Subtracting it from an aware ``now`` raises
            # TypeError — after the delete, inside a spawned task — which would
            # kill the cleanup and lose the /gateway row. Same normalisation the
            # snapshot's ``_is_live`` applies.
            started_at = started_at.replace(tzinfo=timezone.utc)
        duration = (
            (datetime.now(timezone.utc) - started_at).total_seconds()
            if started_at is not None
            else 0.0
        )
        logger.info("Request %s ended without a terminal event: %s", request_id, reason)
        try:
            await self._emit_error(
                request_id,
                model,
                reason,
                duration,
                endpoint_id,
                instance=instance,
                client_ip=client_ip,
                api_key_id=api_key_id,
                api_key_name=api_key_name,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to report abandoned request %s: %s", request_id, exc)

    def _schedule_concurrency_emit(self) -> None:
        current = self._concurrency_task
        if current is not None and not current.done():
            # The running task may already be past its registry scan, so its
            # payload cannot include this change. Dropping it here would leave
            # the last terminal event's `name xN` badge stale until the next
            # request event or the 15 s snapshot; remember it and let the
            # completion callback run one more scan.
            self._concurrency_dirty = True
            return
        self._concurrency_dirty = False
        task = self._spawn_task(
            self._emit_concurrency_soon(), name="routing_concurrency"
        )
        self._concurrency_task = task
        task.add_done_callback(self._concurrency_emit_done)

    def _concurrency_emit_done(self, task: asyncio.Task) -> None:
        """Run one follow-up emit for a change that arrived mid-scan.

        Scheduled from the done callback rather than from inside the running
        coroutine so the follow-up starts only after the previous scan and its
        broadcast finished — never re-entering itself. ``_schedule_concurrency_emit``
        clears the flag as it spawns, so a change that lands during the follow-up
        arms another one; the payload is absolute registry state, so repeats are
        idempotent on the client.
        """
        if task.cancelled():
            self._concurrency_dirty = False
            return
        if self._concurrency_dirty:
            self._schedule_concurrency_emit()

    async def _emit_concurrency_soon(self) -> None:
        """Emit the per-model/per-user counts after the debounce window.

        The payload is absolute state recomputed from the registry, so a
        duplicate emission from two replicas is idempotent on the client.

        No local-participant gate here, deliberately. ``get_participants`` only
        reports the clients connected to the replica it is called on, while the
        Redis manager fans the emit out to every replica: API traffic and the
        browser can land on different pods, so a local-only check would starve
        the viewers attached elsewhere until the next 15 s snapshot. Unlike
        ``_snapshot_tick`` — which every replica runs on its own timer — this
        emit is triggered only on the replica that handled the request, so it
        must go out unconditionally.
        """
        from app.services.routing_snapshot_builder import (
            build_model_user_counts,
            live_entries,
        )
        from app.socketio_app.webui_handlers import broadcast_routing_concurrency

        delay = max(0.0, settings.routing_concurrency_debounce_ms) / 1000.0
        await asyncio.sleep(delay)
        try:
            entries = live_entries(await routing_store.list_requests())
            counts = build_model_user_counts(entries)
            await broadcast_routing_concurrency(
                {
                    "generated_at": self._ts(),
                    "by_model_user": {
                        model: [entry.model_dump() for entry in model_counts]
                        for model, model_counts in counts.items()
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to broadcast routing concurrency: %s", exc)

    def _ts(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    async def _emit_success(
        self,
        request_id: str,
        model: str,
        instance: RegistryEntry,
        duration: float,
        usage_fields: dict[str, Any],
        endpoint_id: str | None,
        api_key_id: str | None = None,
        api_key_name: str | None = None,
    ) -> None:
        base_data: dict[str, Any] = {
            "request_id": request_id,
            "model": model,
            "host_id": instance.host_id,
            "instance_id": instance.instance_id,
            "duration": duration,
            "timestamp": self._ts(),
        }
        base_data.update(self._clamp_cached_tokens(usage_fields))
        await self._broadcast_routing_event(
            {"type": WSMessageType.REQUEST_SUCCESS, "data": base_data},
            endpoint_id=endpoint_id,
            api_key_id=api_key_id,
            api_key_name=api_key_name,
        )

    async def _emit_error(
        self,
        request_id: str,
        model: str,
        error_message: str,
        duration: float,
        endpoint_id: str | None,
        instance: RegistryEntry | None = None,
        client_ip: str | None = None,
        api_key_id: str | None = None,
        api_key_name: str | None = None,
    ) -> None:
        data: dict[str, Any] = {
            "request_id": request_id,
            "model": model,
            "error_message": error_message[:_MAX_UPSTREAM_ERROR_CHARS],
            "duration": duration,
            "timestamp": self._ts(),
        }
        if instance:
            data["host_id"] = instance.host_id
            data["instance_id"] = instance.instance_id
        if client_ip:
            data["client_ip"] = client_ip
        await self._broadcast_routing_event(
            {"type": WSMessageType.REQUEST_ERROR, "data": data},
            endpoint_id=endpoint_id,
            api_key_id=api_key_id,
            api_key_name=api_key_name,
        )

    async def _emit_reroute(
        self,
        request_id: str,
        model: str,
        instance: RegistryEntry,
        attempt: int,
        endpoint_id: str | None,
    ) -> None:
        await self._broadcast_routing_event(
            {
                "type": WSMessageType.REQUEST_REROUTE,
                "data": {
                    "request_id": request_id,
                    "model": model,
                    "host_id": instance.host_id,
                    "instance_id": instance.instance_id,
                    "reason": "connect_error",
                    "attempt": attempt,
                    "timestamp": self._ts(),
                },
            },
            endpoint_id=endpoint_id,
        )

    @asynccontextmanager
    async def _routing_context(
        self, instance: RegistryEntry, weight: float | None
    ) -> AsyncIterator[None]:
        """Track active routing state in Redis, cleaning up on exit."""
        await routing_store.increment_active(instance.host_id, instance.instance_id)
        await routing_store.increment_host_active(instance.host_id)
        if weight is not None:
            await routing_store.add_weight(instance.host_id, weight)
        try:
            yield
        finally:
            try:
                await routing_store.decrement_active(
                    instance.host_id, instance.instance_id
                )
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Failed to decrement instance active for %s/%s",
                    instance.host_id,
                    instance.instance_id,
                )
            try:
                await routing_store.decrement_host_active(instance.host_id)
            except Exception:  # noqa: BLE001
                logger.warning(
                    "Failed to decrement host active for %s",
                    instance.host_id,
                )
            if weight is not None:
                try:
                    await routing_store.remove_weight(instance.host_id, weight)
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "Failed to remove weight for %s",
                        instance.host_id,
                    )

    async def _find_instance_or_retry(
        self,
        model: str,
        filter_endpoint: str,
        attempted: set[str],
        retried_once_flag: list[bool],
        model_patterns: list[str] | None = None,
        contract_filter: VirtualModelContract | None = None,
    ) -> RegistryEntry | None:
        """Try to find an instance, with one registry-refresh retry."""
        instance = await self._get_next_instance(
            model,
            exclude_keys=attempted,
            required_endpoint=filter_endpoint,
            model_patterns=model_patterns,
            contract_filter=contract_filter,
        )
        if instance:
            return instance

        if not retried_once_flag[0]:
            retried_once_flag[0] = True
            attempted.clear()
            try:
                await self.refresh_model_registry()
            except Exception:  # noqa: BLE001, S110
                pass
            delay = max(0.0, float(settings.route_retry_delay_s))
            if delay > 0:
                await asyncio.sleep(delay)
            return await self._get_next_instance(
                model,
                exclude_keys=attempted,
                required_endpoint=filter_endpoint,
                model_patterns=model_patterns,
                contract_filter=contract_filter,
            )
        return None

    def _make_route_timeout(self, total: float | None = None) -> aiohttp.ClientTimeout:
        return aiohttp.ClientTimeout(
            total=settings.route_total_timeout_s if total is None else total,
            connect=settings.route_connect_timeout_s,
        )

    # ── Public routing API ────────────────────────────────────

    async def admit(
        self,
        model: str,
        *,
        model_patterns: list[str] | None,
        api_key_id: str | None,
        api_key_name: str | None = None,
    ) -> ConcurrencyLease | None:
        """Resolve the served alias and reserve a concurrency slot.

        Virtual models are admitted under the first available target alias;
        regular names use the same exact/prefix registry resolution as the
        placement path. ``None`` means admission was skipped (unknown model,
        unavailable virtual, or a transient resolution failure) so the existing
        routing error path takes over without touching a counter.
        """
        try:
            virtuals = await self._get_virtuals()
            if any(vm.name == model for vm in virtuals):
                virtual_target, virtual_reasons, _ = await self._resolve_virtual(
                    model, model_patterns, cheap_registry=True
                )
                if virtual_target is not None:
                    alias = virtual_target
                elif virtual_reasons:
                    return None
                else:
                    alias = await self._resolve_model_name_for_admission(
                        model, model_patterns
                    )
            else:
                alias = await self._resolve_model_name_for_admission(
                    model, model_patterns
                )
        except Exception as exc:  # noqa: BLE001 - lookup failure skips admission
            _warn_admit_alias_failure(exc)
            return None
        if alias is None:
            return None
        return await acquire_lease(
            alias,
            api_key_id=api_key_id,
            api_key_name=api_key_name,
        )

    async def route_request(
        self,
        model: str,
        endpoint: str,
        data: dict[str, Any],
        client_ip: str = "unknown",
        required_endpoint: str | None = None,
        endpoint_id: str | None = None,
        model_patterns: list[str] | None = None,
        api_key_id: str | None = None,
        api_key_name: str | None = None,
        multipart: MultipartUpload | None = None,
        timeout_s: float | None = None,
        relay_statuses: frozenset[int] | None = None,
        lease: ConcurrencyLease | None | LeaseUnset = LEASE_UNSET,
    ) -> dict[str, Any] | UpstreamResponse:
        request_id = str(uuid.uuid4())
        start_time = time.time()
        original_model = model

        try:
            if isinstance(lease, LeaseUnset):
                lease = await self.admit(
                    original_model,
                    model_patterns=model_patterns,
                    api_key_id=api_key_id,
                    api_key_name=api_key_name,
                )
            # The start event is what creates the registry entry and arms its
            # heartbeat (see _update_active_registry), so it belongs inside this
            # lifecycle: a cancellation or error while it is being fanned out
            # must reach the finally below, or the entry outlives the request
            # and only ACTIVE_REQUEST_MAX_AGE_S reaps it.
            await self._broadcast_routing_event(
                {
                    "type": WSMessageType.REQUEST_START,
                    "data": {
                        "request_id": request_id,
                        "model": model,
                        "endpoint": endpoint,
                        "client_ip": client_ip,
                        "timestamp": self._ts(),
                    },
                },
                endpoint_id=endpoint_id,
                api_key_id=api_key_id,
                api_key_name=api_key_name,
            )

            await self._ensure_session()
            if not self.session:
                self._schedule_abandoned_request(
                    request_id,
                    model,
                    endpoint_id,
                    reason="Failed to create aiohttp session",
                    client_ip=client_ip,
                    api_key_id=api_key_id,
                    api_key_name=api_key_name,
                )
                raise RuntimeError("Failed to create aiohttp session")

            attempted: set[str] = set()
            last_error: Exception | None = None
            # The last retryable upstream answer, kept apart from a later
            # connection error so a 504 still reaches the client with its body.
            last_upstream_error: UpstreamServiceError | None = None
            retried_once = [False]
            filter_endpoint = required_endpoint or endpoint

            try:
                virtual_target, virtual_reasons, virtual_contract = (
                    await self._resolve_virtual(model, model_patterns)
                )
            except BaseException as exc:
                self._schedule_abandoned_request(
                    request_id,
                    model,
                    endpoint_id,
                    reason=_abandon_reason(exc),
                    client_ip=client_ip,
                    api_key_id=api_key_id,
                    api_key_name=api_key_name,
                )
                raise
            if virtual_target is None and virtual_reasons:
                await self._emit_error(
                    request_id,
                    model,
                    f"Virtual model '{model}' has no available target",
                    time.time() - start_time,
                    endpoint_id,
                    client_ip=client_ip,
                    api_key_id=api_key_id,
                    api_key_name=api_key_name,
                )
                raise VirtualModelUnavailableError(model, virtual_reasons)

            # Virtual failover: the chosen target may still lose its instances to
            # a registry refresh mid-flight, and the attempt loop below only
            # retries *within* one alias. Walk the virtual's target list instead,
            # mirroring _resolve_virtual's ordering and contract semantics. A
            # non-virtual model is a single-element list — same loop, no special
            # casing.
            virtual_targets: list[str] = []
            if virtual_target:
                virtuals = await self._get_virtuals()
                vm = next((v for v in virtuals if v.name == original_model), None)
                virtual_targets = vm.targets if vm else []
                # The virtual name is the scope boundary (checked in
                # _resolve_virtual): the target lookup must bypass the endpoint's
                # patterns, or a scoped endpoint holding only the virtual name
                # could never reach the target it resolves to.
                model_patterns = None
                model = virtual_target

            # Build the target itinerary: for a virtual, ALL targets in declared
            # order (the pre-resolved target was merely the first candidate — if
            # its instances vanish before selection, the next target must get its
            # chance); for a normal model, just the model itself.
            if virtual_targets:
                itinerary = virtual_targets
            else:
                itinerary = [model]

            for target_alias in itinerary:
                if target_alias != model:
                    # Advance to the next target: reset attempt bookkeeping so
                    # this target gets a fresh shot. A retryable answer from the
                    # target just abandoned must not outlive it — the next target's
                    # connection failure would otherwise relay that stale 504.
                    attempted.clear()
                    retried_once[0] = False
                    last_upstream_error = None
                    model = target_alias
                    virtual_target = target_alias

                for attempt in range(max(1, int(settings.route_max_attempts))):
                    try:
                        instance = await self._find_instance_or_retry(
                            model,
                            filter_endpoint,
                            attempted,
                            retried_once,
                            model_patterns,
                            contract_filter=virtual_contract,
                        )
                        if not instance:
                            break

                        instance_key = f"{instance.host_id}-{instance.instance_id}"
                        attempted.add(instance_key)
                        weight = self._parse_model_size(instance.model_alias)

                        host = await host_db.get_host(instance.host_id)
                        host_name = host.name if host else "unknown"
                    except BaseException as exc:
                        # Placement failed before the per-attempt handler that would
                        # emit a terminal event, so clean the registry entry up here.
                        self._schedule_abandoned_request(
                            request_id,
                            model,
                            endpoint_id,
                            reason=_abandon_reason(exc),
                            client_ip=client_ip,
                            api_key_id=api_key_id,
                            api_key_name=api_key_name,
                        )
                        raise

                    async with self._routing_context(instance, weight):
                        # Declared outside the try so the cleanup never sees an
                        # unbound name when an earlier step raises.
                        handle: BinaryIO | None = None
                        timeout = self._make_route_timeout(timeout_s)
                        try:
                            await self._broadcast_routing_event(
                                {
                                    "type": WSMessageType.REQUEST_ROUTED,
                                    "data": {
                                        "request_id": request_id,
                                        "model": model,
                                        "resolved_model": instance.model_alias,
                                        "host_id": instance.host_id,
                                        "host_name": host_name,
                                        "instance_id": instance.instance_id,
                                        "instance_url": instance.url,
                                        "client_ip": client_ip,
                                        "timestamp": self._ts(),
                                        "attempt": attempt + 1,
                                    },
                                },
                                endpoint_id=endpoint_id,
                            )

                            url = f"{instance.url}{endpoint}"
                            headers = {"Authorization": f"Bearer {instance.api_key}"}
                            if multipart is not None:
                                # The upload is streamed from a disk temp file, so
                                # the request never holds it whole in memory.
                                form, handle = await self._multipart_form(
                                    instance,
                                    multipart,
                                    virtual=virtual_target is not None,
                                )
                                post_kwargs: dict[str, Any] = {"data": form}
                            else:
                                headers["Content-Type"] = "application/json"
                                post_kwargs = {
                                    "json": self._upstream_body(
                                        instance,
                                        data,
                                        virtual=virtual_target is not None,
                                        endpoint=endpoint,
                                    )[0]
                                }

                            async with self.session.post(
                                url,
                                headers=headers,
                                timeout=timeout,
                                **post_kwargs,
                            ) as response:
                                if response.status == 200:
                                    await health_store.mark_healthy(
                                        instance.host_id,
                                        instance.instance_id,
                                        ttl_s=settings.health_ttl_s + 2,
                                    )
                                    if multipart is not None:
                                        # A transcription answer may be JSON, plain
                                        # text, SRT or VTT, and no runtime reports
                                        # token usage for audio.
                                        body = await response.read()
                                        content_type = response.headers.get(
                                            "Content-Type", "application/octet-stream"
                                        )
                                        duration = time.time() - start_time
                                        await self._emit_success(
                                            request_id,
                                            model,
                                            instance,
                                            duration,
                                            {},
                                            endpoint_id,
                                            api_key_id=api_key_id,
                                            api_key_name=api_key_name,
                                        )
                                        return UpstreamResponse(200, body, content_type)

                                    result = await response.json()
                                    duration = time.time() - start_time

                                    usage_fields = self._extract_usage_from_result(
                                        result
                                    )
                                    if endpoint != "/v1/systemone":
                                        # System One's usage block is
                                        # self-contained; decision runtimes
                                        # expose no cached-token split, so a
                                        # host probe is only a round-trip.
                                        usage_fields = await self._fill_usage_gaps(
                                            usage_fields, instance
                                        )

                                    await self._emit_success(
                                        request_id,
                                        model,
                                        instance,
                                        duration,
                                        usage_fields,
                                        endpoint_id,
                                        api_key_id=api_key_id,
                                        api_key_name=api_key_name,
                                    )
                                    return result
                                elif response.status in _RETRYABLE_STATUSES:
                                    error_text = await response.text()
                                    logger.warning(
                                        "Retryable %d from %s: %s",
                                        response.status,
                                        instance.url,
                                        error_text[:200],
                                    )
                                    await health_store.mark_failed(
                                        instance.host_id,
                                        instance.instance_id,
                                        cooldown_s=settings.health_cooldown_s,
                                    )
                                    # Keep the upstream status and body: a 504
                                    # must reach the client as a 504, not as the
                                    # generic ValueError a 404 funnel blames the
                                    # model for.
                                    last_error = UpstreamServiceError(
                                        response.status,
                                        error_text,
                                        response.headers.get(
                                            "Content-Type", "application/json"
                                        ),
                                    )
                                    last_upstream_error = last_error
                                    await self._emit_reroute(
                                        request_id,
                                        model,
                                        instance,
                                        attempt + 1,
                                        endpoint_id,
                                    )
                                    continue
                                else:
                                    error_text = await response.text()
                                    duration = time.time() - start_time
                                    msg = f"Request failed: {response.status} - {error_text}"
                                    await self._emit_error(
                                        request_id,
                                        model,
                                        msg,
                                        duration,
                                        endpoint_id,
                                        instance=instance,
                                        api_key_id=api_key_id,
                                        api_key_name=api_key_name,
                                    )
                                    if multipart is not None or (
                                        relay_statuses is not None
                                        and response.status in relay_statuses
                                    ):
                                        # The host's 400/404/422/501 body is
                                        # already contract-shaped; relaying it
                                        # keeps the runtime's validation detail.
                                        return UpstreamResponse(
                                            response.status,
                                            error_text.encode(),
                                            response.headers.get(
                                                "Content-Type", "application/json"
                                            ),
                                        )
                                    raise _ErrorAlreadyReported(msg)

                        except _ErrorAlreadyReported:
                            # The branch above already emitted this request's
                            # terminal error; report it once, not twice.
                            raise
                        except asyncio.TimeoutError as timeout_error:
                            # A gateway-side timeout means the instance never
                            # answered within the route's budget. Record a 504
                            # envelope so the route relays a timeout instead of
                            # answering the generic 404 model_not_found.
                            await health_store.mark_failed(
                                instance.host_id,
                                instance.instance_id,
                                cooldown_s=settings.health_cooldown_s,
                            )
                            if isinstance(
                                timeout_error, aiohttp.ConnectionTimeoutError
                            ):
                                # aiohttp raises this when the connect budget
                                # expires; naming the total would blame the
                                # answer budget that never started.
                                connect = timeout.connect
                                message = (
                                    f"upstream did not accept a connection within {connect:g}s"
                                    if connect is not None
                                    else "upstream did not accept a connection in time"
                                )
                            else:
                                total = timeout.total
                                message = (
                                    f"upstream did not answer within {total:g}s"
                                    if total is not None
                                    else "upstream did not answer in time"
                                )
                            body = json.dumps(
                                {
                                    "error": {
                                        "message": message,
                                        "type": "server_error",
                                        "code": "timeout",
                                    }
                                }
                            )
                            last_error = UpstreamServiceError(
                                504, body, "application/json"
                            )
                            last_upstream_error = last_error
                            await self._emit_reroute(
                                request_id, model, instance, attempt + 1, endpoint_id
                            )
                        except aiohttp.ClientConnectionError as e:
                            await health_store.mark_failed(
                                instance.host_id,
                                instance.instance_id,
                                cooldown_s=settings.health_cooldown_s,
                            )
                            last_error = e
                            await self._emit_reroute(
                                request_id, model, instance, attempt + 1, endpoint_id
                            )
                        except Exception as e:
                            duration = time.time() - start_time
                            await self._emit_error(
                                request_id,
                                model,
                                str(e),
                                duration,
                                endpoint_id,
                                instance=instance,
                                api_key_id=api_key_id,
                                api_key_name=api_key_name,
                            )
                            raise
                        finally:
                            if handle is not None:
                                handle.close()

            error_msg = (
                f"Model '{model}' not found or no instances available"
                if not attempted
                else f"Failed to connect to model '{model}' after {len(attempted)} attempts: {last_error}"
            )
            await self._emit_error(
                request_id,
                model,
                error_msg,
                time.time() - start_time,
                endpoint_id,
                client_ip=client_ip,
                api_key_id=api_key_id,
                api_key_name=api_key_name,
            )
            if virtual_contract is not None and not attempted:
                raise VirtualModelUnavailableError(
                    original_model, {model: "no satisfying instance"}
                )
            if last_upstream_error is not None:
                # A reachable instance answered with a retryable failure; relay its
                # status and body instead of the 404 "model does not exist".
                raise last_upstream_error
            if attempted:
                raise ValueError(error_msg)
            raise ValueError(error_msg)
        finally:
            abandon_reason = _abandon_reason(sys.exc_info()[1])
            try:
                if isinstance(lease, ConcurrencyLease):
                    await lease.release()
            finally:
                # Every exit that never reached a terminal event leaves a registry
                # entry whose heartbeat keeps refreshing it, so only the ceiling
                # would reap it. The heartbeat registry is the cheap test (a
                # terminal emit pops it synchronously); the schedule itself is
                # idempotent per request, so a path that already cleaned up here
                # keeps its own (first) reason and this call is a no-op.
                if request_id in self._request_heartbeats:
                    self._schedule_abandoned_request(
                        request_id,
                        model,
                        endpoint_id,
                        reason=abandon_reason,
                        client_ip=client_ip,
                        api_key_id=api_key_id,
                        api_key_name=api_key_name,
                    )

    async def stream_request(
        self,
        model: str,
        endpoint: str,
        data: dict[str, Any],
        client_ip: str = "unknown",
        required_endpoint: str | None = None,
        endpoint_id: str | None = None,
        model_patterns: list[str] | None = None,
        api_key_id: str | None = None,
        api_key_name: str | None = None,
        lease: ConcurrencyLease | None | LeaseUnset = LEASE_UNSET,
    ):
        request_id = str(uuid.uuid4())
        start_time = time.time()
        completed = False
        original_model = model

        try:
            if isinstance(lease, LeaseUnset):
                lease = await self.admit(
                    original_model,
                    model_patterns=model_patterns,
                    api_key_id=api_key_id,
                    api_key_name=api_key_name,
                )
            # Same lifecycle rule as route_request: the start event creates the
            # registry entry and arms its heartbeat, so a cancellation while it
            # is being fanned out has to reach the finally below.
            await self._broadcast_routing_event(
                {
                    "type": WSMessageType.REQUEST_START,
                    "data": {
                        "request_id": request_id,
                        "model": model,
                        "endpoint": endpoint,
                        "stream": True,
                        "client_ip": client_ip,
                        "timestamp": self._ts(),
                    },
                },
                endpoint_id=endpoint_id,
                api_key_id=api_key_id,
                api_key_name=api_key_name,
            )

            await self._ensure_session()
            if not self.session:
                self._schedule_abandoned_request(
                    request_id,
                    model,
                    endpoint_id,
                    reason="Failed to create aiohttp session",
                    client_ip=client_ip,
                    api_key_id=api_key_id,
                    api_key_name=api_key_name,
                )
                raise RuntimeError("Failed to create aiohttp session")

            filter_endpoint = required_endpoint or endpoint
            attempted: set[str] = set()
            last_error: Exception | None = None
            retried_once = [False]

            try:
                virtual_target, virtual_reasons, virtual_contract = (
                    await self._resolve_virtual(model, model_patterns)
                )
            except BaseException as exc:
                self._schedule_abandoned_request(
                    request_id,
                    model,
                    endpoint_id,
                    reason=_abandon_reason(exc),
                    client_ip=client_ip,
                    api_key_id=api_key_id,
                    api_key_name=api_key_name,
                )
                raise
            if virtual_target is None and virtual_reasons:
                # Nothing can serve the virtual model, so no attempt is ever made
                # and the loop below never reaches its own error path.
                self._schedule_abandoned_request(
                    request_id,
                    model,
                    endpoint_id,
                    reason=f"Virtual model '{original_model}' has no available target",
                    client_ip=client_ip,
                    api_key_id=api_key_id,
                    api_key_name=api_key_name,
                )
                raise VirtualModelUnavailableError(model, virtual_reasons)
            if virtual_target:
                # Same scope-boundary rule as route_request: targets bypass the
                # endpoint's patterns.
                model_patterns = None
                model = virtual_target

            for attempt in range(max(1, int(settings.route_max_attempts))):
                try:
                    instance = await self._find_instance_or_retry(
                        model,
                        filter_endpoint,
                        attempted,
                        retried_once,
                        model_patterns,
                        contract_filter=virtual_contract,
                    )
                    if not instance:
                        break

                    instance_key = f"{instance.host_id}-{instance.instance_id}"
                    attempted.add(instance_key)
                    weight = self._parse_model_size(instance.model_alias)

                    host = await host_db.get_host(instance.host_id)
                    host_name = host.name if host else "unknown"
                except BaseException as exc:
                    # Placement itself failed (registry/host lookup), before the
                    # per-attempt handler that would emit a terminal event.
                    self._schedule_abandoned_request(
                        request_id,
                        model,
                        endpoint_id,
                        reason=_abandon_reason(exc),
                        client_ip=client_ip,
                        api_key_id=api_key_id,
                        api_key_name=api_key_name,
                    )
                    raise

                async with self._routing_context(instance, weight):
                    try:
                        await self._broadcast_routing_event(
                            {
                                "type": WSMessageType.REQUEST_ROUTED,
                                "data": {
                                    "request_id": request_id,
                                    "model": model,
                                    "resolved_model": instance.model_alias,
                                    "host_id": instance.host_id,
                                    "host_name": host_name,
                                    "instance_id": instance.instance_id,
                                    "instance_url": instance.url,
                                    "client_ip": client_ip,
                                    "timestamp": self._ts(),
                                    "attempt": attempt + 1,
                                },
                            },
                            endpoint_id=endpoint_id,
                        )

                        url = f"{instance.url}{endpoint}"
                        headers = {
                            "Authorization": f"Bearer {instance.api_key}",
                            "Content-Type": "application/json",
                        }
                        timeout = self._make_route_timeout()

                        # Streaming usage is exact only when the upstream is asked
                        # to include it; the relay below captures the terminal
                        # chunk's usage and strips it when we injected the option
                        # ourselves (the client never asked for it).
                        body, injected_usage = self._upstream_body(
                            instance,
                            data,
                            stream=(endpoint in _STREAM_USAGE_ENDPOINTS),
                            virtual=virtual_target is not None,
                            endpoint=endpoint,
                        )

                        async with self.session.post(
                            url,
                            json=body,
                            headers=headers,
                            timeout=timeout,
                        ) as response:
                            if response.status == 200:
                                await health_store.mark_healthy(
                                    instance.host_id,
                                    instance.instance_id,
                                    ttl_s=settings.health_ttl_s + 2,
                                )
                                captured_usage: dict[str, Any] = {}
                                event_lines: list[bytes] = []
                                async for raw in response.content:
                                    event_lines.append(raw)
                                    if raw.strip() == b"":
                                        payload = b"".join(event_lines)
                                        usage_info = self._sse_usage(payload)
                                        if usage_info:
                                            usage, usage_only = usage_info
                                            captured_usage = usage
                                            if injected_usage and usage_only:
                                                # The client did not ask for
                                                # usage; drop the injected
                                                # usage-only terminal chunk.
                                                event_lines = []
                                                continue
                                        yield payload
                                        event_lines = []
                                if event_lines:
                                    # Upstream ended without the trailing blank
                                    # line; flush what was buffered.
                                    yield b"".join(event_lines)

                                completed = True
                                duration = time.time() - start_time
                                if captured_usage:
                                    # The terminal chunk can carry the counts but
                                    # omit the cached split (older backends); ask
                                    # the host for it, bounded to this window.
                                    usage_fields = await self._fill_usage_gaps(
                                        captured_usage, instance, within_s=5
                                    )
                                else:
                                    # Fallback for backends that ignore
                                    # stream_options: bound the attribution window
                                    # so a stale generation from another request
                                    # cannot be billed to this one. Routing the
                                    # fetch through _fill_usage_gaps also arms
                                    # the negative-cache backoff and counts the
                                    # attempt, so a split-less backend is not
                                    # re-probed on every streamed request.
                                    usage_fields = await self._fill_usage_gaps(
                                        captured_usage, instance, within_s=5
                                    )
                                await self._emit_success(
                                    request_id,
                                    model,
                                    instance,
                                    duration,
                                    usage_fields,
                                    endpoint_id,
                                    api_key_id=api_key_id,
                                    api_key_name=api_key_name,
                                )
                                return
                            elif response.status in _RETRYABLE_STATUSES:
                                error_text = await response.text()
                                logger.warning(
                                    "Retryable %d from %s: %s",
                                    response.status,
                                    instance.url,
                                    error_text[:200],
                                )
                                await health_store.mark_failed(
                                    instance.host_id,
                                    instance.instance_id,
                                    cooldown_s=settings.health_cooldown_s,
                                )
                                last_error = Exception(f"Upstream {response.status}")
                                await self._emit_reroute(
                                    request_id,
                                    model,
                                    instance,
                                    attempt + 1,
                                    endpoint_id,
                                )
                                continue
                            else:
                                error_text = await response.text()
                                duration = time.time() - start_time
                                msg = (
                                    f"Request failed: {response.status} - {error_text}"
                                )
                                await self._emit_error(
                                    request_id,
                                    model,
                                    msg,
                                    duration,
                                    endpoint_id,
                                    instance=instance,
                                    api_key_id=api_key_id,
                                    api_key_name=api_key_name,
                                )
                                raise _ErrorAlreadyReported(msg)

                    except _ErrorAlreadyReported:
                        # Already emitted as this request's terminal row by the
                        # non-200 branch above; do not report it a second time.
                        raise
                    except (aiohttp.ClientConnectionError, asyncio.TimeoutError) as e:
                        await health_store.mark_failed(
                            instance.host_id,
                            instance.instance_id,
                            cooldown_s=settings.health_cooldown_s,
                        )
                        last_error = e
                        await self._emit_reroute(
                            request_id, model, instance, attempt + 1, endpoint_id
                        )
                    except (GeneratorExit, asyncio.CancelledError) as exc:
                        # A client that goes away mid-stream surfaces as GeneratorExit
                        # on ASGI 2.4+ and as a cancelled task on 2.3. Neither path
                        # can emit the terminal event inline: the cancellation scope
                        # re-raises on every await, so the cleanup is spawned.
                        self._schedule_abandoned_request(
                            request_id,
                            model,
                            endpoint_id,
                            # The stream itself finished but the success event never
                            # landed: drop the entry without inventing an error.
                            reason=None if completed else "Client disconnected",
                            instance=instance,
                            client_ip=client_ip,
                            api_key_id=api_key_id,
                            api_key_name=api_key_name,
                        )
                        if isinstance(exc, asyncio.CancelledError):
                            raise
                        return
                    except Exception as e:
                        duration = time.time() - start_time
                        await self._emit_error(
                            request_id,
                            model,
                            str(e),
                            duration,
                            endpoint_id,
                            instance=instance,
                            api_key_id=api_key_id,
                            api_key_name=api_key_name,
                        )
                        raise

            error_msg = (
                f"Model '{model}' not found or no instances available"
                if not attempted
                else f"Failed to connect to model '{model}' after {len(attempted)} attempts: {last_error}"
            )
            await self._emit_error(
                request_id,
                model,
                error_msg,
                time.time() - start_time,
                endpoint_id,
                client_ip=client_ip,
                api_key_id=api_key_id,
                api_key_name=api_key_name,
            )
            if virtual_contract is not None and not attempted:
                raise VirtualModelUnavailableError(
                    original_model, {model: "no satisfying instance"}
                )
            if attempted:
                raise ValueError(error_msg)
            raise ValueError(error_msg)
        finally:
            abandon_reason = _abandon_reason(sys.exc_info()[1])
            try:
                if isinstance(lease, ConcurrencyLease):
                    await lease.release()
            finally:
                # Every exit that never reached a terminal event leaves a registry
                # entry whose heartbeat keeps refreshing it, so only the ceiling
                # would reap it. The heartbeat registry is the cheap test (a
                # terminal emit pops it synchronously); the schedule itself is
                # idempotent per request, so the silent cleanup the streaming path
                # already scheduled above keeps its reason and this call is a no-op.
                if request_id in self._request_heartbeats:
                    self._schedule_abandoned_request(
                        request_id,
                        model,
                        endpoint_id,
                        reason=abandon_reason,
                        client_ip=client_ip,
                        api_key_id=api_key_id,
                        api_key_name=api_key_name,
                    )


gateway = OpenAIGateway()
