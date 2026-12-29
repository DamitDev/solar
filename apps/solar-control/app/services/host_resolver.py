"""Dedicated DNS resolution for host and instance health probes.

uvloop performs ``loop.getaddrinfo`` work on libuv's small shared worker pool.
A hostname that takes seconds to resolve keeps a worker occupied for the full
resolver timeout even when the caller cancels its await with ``wait_for``. The
health probe loop runs every second, so a handful of unreachable hosts can keep
that pool saturated and starve asyncpg or Redis connection setup.

Host probe names are resolved here on a separate bounded executor so probe DNS
cannot occupy the loop's shared pool. Numeric IP literals are returned directly
without a thread hop, matching uvloop's static lookup fast path.
"""

from __future__ import annotations

import asyncio
import atexit
import ipaddress
import logging
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any

from aiohttp.abc import AbstractResolver, ResolveResult

logger = logging.getLogger(__name__)

# Large enough for a fleet's distinct probe hostnames, small enough that a DNS
# outage cannot create unbounded threads. Probe lookups overflow into the
# reserved probe lane once the base executor is occupied; together the two
# probe lanes admit probe_lane_capacity() concurrent lookups. A gateway probe
# pass sizes its semaphore from that capacity, bounding concurrent probe awaits
# to the same width, but that semaphore is not a lane-lookup reservation: a
# wait_for timeout releases the pass slot while the shielded lookup keeps its
# lane slot for the full resolver timeout, so a pass over more than
# probe_lane_capacity() distinct slow hostnames can still hit the fail-fast
# busy path below.
# Gateway HTTP polling uses its own lane so probe DNS saturation cannot delay
# registry refreshes. Every lane is bounded: when a lookup's lane is full (both
# probe lanes, or the HTTP lane) it fails fast as busy instead of queueing
# behind multi-second getaddrinfo calls.
# The HTTP lane serves four bounded workloads at once: registry polls for
# disconnected hosts (gateway._HOST_POLL_CONCURRENCY, 8), the /v1/models alias
# fan-out (settings.models_fanout_concurrency, clamped to 8 to fit this lane),
# reconnect posts (gateway._HOST_RECONNECT_CONCURRENCY, 8) and last-generation
# usage-fill probes (gateway._HOST_METRICS_CONCURRENCY, 8). It admits their
# sum (32), so no workload can push another onto the fail-fast busy path.
_EXECUTOR_WORKERS = 8
_RESERVED_PROBE_WORKERS = 12
_HTTP_EXECUTOR_WORKERS = 32


def probe_lane_capacity() -> int:
    """Concurrent probe lookups the two probe lanes admit together."""
    return _EXECUTOR_WORKERS + _RESERVED_PROBE_WORKERS


class HostResolverBusyError(OSError):
    """A lookup was skipped because its DNS lane was saturated.

    Not a DNS failure: the name was never looked up and nothing was cached, so
    an HTTP caller can treat the poll as skipped instead of as an unresolvable
    host.
    """

    def __init__(self, hostname: str) -> None:
        message = f"Host DNS lane saturated; lookup skipped: {hostname}"
        super().__init__(message)
        self.strerror = message


# Repeated health probes and registry polls reuse results for the success TTL;
# failures get a shorter TTL so a recovered host is re-tried promptly.
_SUCCESS_TTL_S = 30.0
_FAILURE_TTL_S = 15.0
_MAX_CACHE_ENTRIES = 4096
# Sweeping the whole cache for expired entries is O(entries) on the event loop,
# so stores only pay for it on a budget: at most once per interval, plus one
# sweep when the cache grows past its bound (expired entries are pruned before
# the oldest live entry is evicted). Stores at the bound then evict in O(1)
# until the cache drops below its bound again. Reads check their own entry's
# expiry independently, so a stale entry is never served in between.
_PRUNE_INTERVAL_S = 1.0
_now = time.monotonic


@dataclass(frozen=True, slots=True)
class ResolvedAddress:
    """One address returned by the dedicated host-probe resolver."""

    family: int
    socktype: int
    proto: int
    sockaddr: tuple[Any, ...]

    @property
    def host(self) -> str:
        return str(self.sockaddr[0])

    @property
    def connect_host(self) -> str:
        """Host string suitable for connections, preserving IPv6 scope ids."""
        if (
            self.family == socket.AF_INET6
            and len(self.sockaddr) >= 4
            and self.sockaddr[3]
        ):
            return f"{self.host}%{self.sockaddr[3]}"
        return self.host

    @property
    def port(self) -> int:
        return int(self.sockaddr[1])


_LookupResult = tuple[ResolvedAddress, ...] | None
_CacheEntry = tuple[float, _LookupResult]

_cache: dict[tuple[str, int], _CacheEntry] = {}
# When each (hostname, family) was last invalidated; see invalidate_host().
_invalidated_at: dict[tuple[str, int], float] = {}
# Generation bumped whenever invalidate_host() drops a cached entry. A lookup
# captures it at start and skips _store_cache if the key moved meanwhile, so
# an in-flight lookup cannot re-publish the address an invalidation dropped.
_invalidation_generation: dict[tuple[str, int], int] = {}
_inflight: dict[tuple[str, int, str], asyncio.Task[_LookupResult]] = {}
_executor: ThreadPoolExecutor | None = None
_reserve_executor: ThreadPoolExecutor | None = None
_http_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()
_probe_primary_active = 0
_probe_primary_lock = threading.Lock()
# Slot charges belong to the executors they were reserved on. Each shutdown
# resets the counters and bumps the lane generation, so a late done-callback
# from a lookup on a discarded executor cannot decrement the fresh counters.
_probe_primary_generation = 0
_probe_reserve_active = 0
_probe_reserve_lock = threading.Lock()
_probe_reserve_generation = 0
_http_active = 0
_http_lock = threading.Lock()
_http_generation = 0
_next_prune_at = 0.0
# True once the cache overflowed its bound and paid for a sweep; steady-state
# stores at the bound evict in O(1) until the cache drops below the bound.
_bound_swept = False


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        with _executor_lock:
            if _executor is None:
                _executor = ThreadPoolExecutor(
                    max_workers=_EXECUTOR_WORKERS,
                    thread_name_prefix="solar-host-dns",
                )
    return _executor


def _get_reserve_executor() -> ThreadPoolExecutor:
    global _reserve_executor
    if _reserve_executor is None:
        with _executor_lock:
            if _reserve_executor is None:
                _reserve_executor = ThreadPoolExecutor(
                    max_workers=_RESERVED_PROBE_WORKERS,
                    thread_name_prefix="solar-host-dns-reserve",
                )
    return _reserve_executor


def _get_http_executor() -> ThreadPoolExecutor:
    global _http_executor
    if _http_executor is None:
        with _executor_lock:
            if _http_executor is None:
                _http_executor = ThreadPoolExecutor(
                    max_workers=_HTTP_EXECUTOR_WORKERS,
                    thread_name_prefix="solar-host-dns-http",
                )
    return _http_executor


def _reserve_probe_primary_slot() -> int | None:
    """Reserve a base probe worker, returning the lane generation charged.

    ``None`` means the lane is full.
    """
    global _probe_primary_active
    with _probe_primary_lock:
        if _probe_primary_active < _EXECUTOR_WORKERS:
            _probe_primary_active += 1
            return _probe_primary_generation
    return None


def _release_probe_primary_slot(generation: int) -> None:
    global _probe_primary_active
    with _probe_primary_lock:
        if generation != _probe_primary_generation:
            return
        if _probe_primary_active > 0:
            _probe_primary_active -= 1


def _reserve_probe_reserve_slot() -> int | None:
    """Reserve a reserved probe worker, returning the lane generation charged.

    ``None`` means the lane is full.
    """
    global _probe_reserve_active
    with _probe_reserve_lock:
        if _probe_reserve_active < _RESERVED_PROBE_WORKERS:
            _probe_reserve_active += 1
            return _probe_reserve_generation
    return None


def _release_probe_reserve_slot(generation: int) -> None:
    global _probe_reserve_active
    with _probe_reserve_lock:
        if generation != _probe_reserve_generation:
            return
        if _probe_reserve_active > 0:
            _probe_reserve_active -= 1


def _reserve_http_slot() -> int | None:
    """Reserve an HTTP lane worker, returning the lane generation charged.

    ``None`` means the lane is full.
    """
    global _http_active
    with _http_lock:
        if _http_active < _HTTP_EXECUTOR_WORKERS:
            _http_active += 1
            return _http_generation
    return None


def _release_http_slot(generation: int) -> None:
    global _http_active
    with _http_lock:
        if generation != _http_generation:
            return
        if _http_active > 0:
            _http_active -= 1


def _submit_lookup(
    lane: str,
    hostname: str,
    family: int,
):
    release = None
    if lane == "http":
        # Acquire the HTTP lane's executor before reserving its slot: an
        # exception from executor acquisition must not leave a reserved slot
        # behind, as that would permanently shrink the lane.
        executor = _get_http_executor()
        if (http_generation := _reserve_http_slot()) is not None:
            release = partial(_release_http_slot, http_generation)
        else:
            # The HTTP lane is saturated: fail fast so a poll for a healthy
            # host cannot queue behind slow lookups and time out.
            logger.debug(
                "Host HTTP DNS lane saturated; failing lookup for %s fast as busy",
                hostname,
            )
            return None
    else:
        # Acquire each lane's executor before reserving its slot: an exception
        # from executor acquisition must not leave a reserved slot behind, as
        # that would permanently shrink the lane.
        executor = _get_executor()
        if (primary_generation := _reserve_probe_primary_slot()) is not None:
            release = partial(_release_probe_primary_slot, primary_generation)
        else:
            executor = _get_reserve_executor()
            if (reserve_generation := _reserve_probe_reserve_slot()) is not None:
                release = partial(_release_probe_reserve_slot, reserve_generation)
            else:
                # Both probe lanes are saturated: fail fast and let the caller
                # report busy instead of queueing unbounded behind slow lookups.
                logger.debug(
                    "Host probe DNS lanes saturated; failing lookup for %s fast as busy",
                    hostname,
                )
                return None
    try:
        future = executor.submit(_lookup_sync, hostname, family)
    except RuntimeError:
        if release is not None:
            release()
        raise
    if release is not None:
        future.add_done_callback(lambda _future: release())
    return future


def shutdown_host_resolver() -> None:
    """Release the shared resolver executors, cancelling queued lookups."""
    global _executor, _reserve_executor, _http_executor
    global _probe_primary_active, _probe_primary_generation
    global _probe_reserve_active, _probe_reserve_generation
    global _http_active, _http_generation
    with _executor_lock:
        executors = [_executor, _reserve_executor, _http_executor]
        _executor = None
        _reserve_executor = None
        _http_executor = None
        # Slot charges belong to the executors they were reserved on: drop
        # them with the executors so a lookup right after shutdown does not
        # fail fast as busy against fresh lanes, and bump the lane generation
        # so late done-callbacks from the discarded executors cannot decrement
        # the fresh counters.
        with _probe_primary_lock:
            _probe_primary_active = 0
            _probe_primary_generation += 1
        with _probe_reserve_lock:
            _probe_reserve_active = 0
            _probe_reserve_generation += 1
        with _http_lock:
            _http_active = 0
            _http_generation += 1
    for executor in executors:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


atexit.register(shutdown_host_resolver)


def reset_host_resolver_cache() -> None:
    """Clear cached hostname results and completed in-flight entries."""
    global _next_prune_at, _bound_swept
    _cache.clear()
    _invalidated_at.clear()
    _invalidation_generation.clear()
    # The expiry-sweep budget is measured on the same clock as the entries; a
    # cleared cache starts over instead of inheriting a foreign clock's budget.
    _next_prune_at = 0.0
    _bound_swept = False
    for key, task in list(_inflight.items()):
        if task.done() and _inflight.get(key) is task:
            _inflight.pop(key, None)


def _has_inflight_lookup(cache_key: tuple[str, int]) -> bool:
    """Whether any lane has a lookup in flight for *(hostname, family)*."""
    hostname, family = cache_key
    return any(
        inflight_key[0] == hostname and inflight_key[1] == family
        for inflight_key in _inflight
    )


def invalidate_host(hostname: str, *, family: int = 0) -> None:
    """Drop a cached result so the next probe resolves *hostname* afresh.

    Reachable hosts keep the success cache and its TTL, but when no address of
    a cached resolution accepts a connection (refused, timed out or another
    connect error) the name may have moved (container or pod restart):
    dropping the entry stops the probe from dialling the stale address until
    the TTL ends.

    At most one invalidation per success TTL per (hostname, family) is acted
    on: a host that blackholes SYNs, or one closed instance port on a shared
    hostname, fails every 1 s probe tick, and dropping the cached success each
    time would force a fresh lookup per tick - the slow-DNS load pattern the
    cache exists to remove. Later invalidations inside the window are ignored;
    the entry then simply expires with its own TTL. An invalidation that finds
    no cached entry drops nothing and does not start the throttle window. An
    in-flight lookup started before the drop will not store its result, so it
    cannot re-publish the dropped address.
    """
    key = (hostname, family)
    now = _now()
    last = _invalidated_at.get(key)
    if last is not None and now - last < _SUCCESS_TTL_S:
        return
    # Only an actual drop starts the throttle window: recording the timestamp
    # when there was no cached entry (already expired or never stored) would
    # suppress the next genuine invalidation for a full success TTL.
    if _cache.pop(key, None) is None:
        return
    _invalidated_at[key] = now
    _invalidation_generation[key] = _invalidation_generation.get(key, 0) + 1
    # Records older than the throttle window block nothing anymore. A key
    # with a lookup still in flight keeps both records: dropping its
    # generation would let that lookup match the absent default (0) again
    # and re-publish the address the invalidation dropped.
    expired = [
        old
        for old, when in _invalidated_at.items()
        if now - when >= _SUCCESS_TTL_S and not _has_inflight_lookup(old)
    ]
    for old in expired:
        _invalidated_at.pop(old, None)
        _invalidation_generation.pop(old, None)


def _drop_inflight(
    key: tuple[str, int, str],
    task: asyncio.Task[_LookupResult],
) -> None:
    if _inflight.get(key) is task:
        _inflight.pop(key, None)
    if task.done() and not task.cancelled():
        # A busy lookup raises inside its task; when the awaiting caller was
        # cancelled or timed out first nobody else retrieves the exception and
        # the loop would report it as never retrieved.
        task.exception()


def _prune_cache(now: float) -> None:
    global _next_prune_at, _bound_swept
    size = len(_cache)
    if size < _MAX_CACHE_ENTRIES:
        _bound_swept = False
    over_bound = size > _MAX_CACHE_ENTRIES
    if now >= _next_prune_at or (over_bound and not _bound_swept):
        _next_prune_at = now + _PRUNE_INTERVAL_S
        if over_bound:
            _bound_swept = True
        expired = [
            key for key, (expires_at, _addresses) in _cache.items() if expires_at <= now
        ]
        for key in expired:
            _cache.pop(key, None)
    while len(_cache) > _MAX_CACHE_ENTRIES:
        oldest = next(iter(_cache), None)
        if oldest is None:
            return
        _cache.pop(oldest)


def _store_cache(
    key: tuple[str, int],
    addresses: _LookupResult,
    now: float,
) -> None:
    existing = _cache.get(key)
    if existing is not None:
        expires_at, existing_addresses = existing
        # In-flight lookups dedupe per lane, so a probe lookup and an HTTP poll
        # for the same name can finish out of order. Keep a still-valid success
        # rather than let a late lookup overwrite it with a negative entry.
        if existing_addresses and now < expires_at:
            return
    ttl = _SUCCESS_TTL_S if addresses else _FAILURE_TTL_S
    _cache.pop(key, None)
    _cache[key] = (now + ttl, addresses)
    _prune_cache(now)


def _lookup_sync(hostname: str, family: int) -> _LookupResult:
    """Resolve a hostname on a worker thread, returning port-less addresses.

    Sockaddrs keep port 0; callers fill in the port they need so instances on
    the same hostname can share one lookup result.
    """
    try:
        infos = socket.getaddrinfo(
            hostname,
            0,
            family=family,
            type=socket.SOCK_STREAM,
        )
    except OSError:
        return None

    addresses: list[ResolvedAddress] = []
    seen: set[tuple[int, tuple[Any, ...]]] = set()
    for addr_family, socktype, proto, _canonname, sockaddr in infos:
        identity = (addr_family, tuple(sockaddr))
        if identity in seen:
            continue
        seen.add(identity)
        addresses.append(
            ResolvedAddress(
                family=addr_family,
                socktype=socktype,
                proto=proto,
                sockaddr=tuple(sockaddr),
            )
        )
    return tuple(addresses) or None


def _with_port(addresses: _LookupResult, port: int) -> list[ResolvedAddress]:
    if not addresses:
        return []
    resolved: list[ResolvedAddress] = []
    for address in addresses:
        sockaddr = address.sockaddr
        if len(sockaddr) >= 2:
            sockaddr = (sockaddr[0], port, *sockaddr[2:])
        resolved.append(
            ResolvedAddress(
                family=address.family,
                socktype=address.socktype,
                proto=address.proto,
                sockaddr=sockaddr,
            )
        )
    return resolved


async def _run_lookup(
    key: tuple[str, int, str],
    hostname: str,
    family: int,
    *,
    lane: str = "probe",
) -> _LookupResult:
    cache_key = (hostname, family)
    # Capture the key's invalidation generation before awaiting the lookup:
    # an invalidation that drops the cached entry while this lookup is in
    # flight must keep its stale result from being stored for another TTL.
    invalidation_generation = _invalidation_generation.get(cache_key, 0)
    try:
        loop = asyncio.get_running_loop()
        try:
            future = _submit_lookup(lane, hostname, family)
        except RuntimeError:
            # Executor shutdown during graceful exit is not a DNS failure; do
            # not poison the negative cache with a lifecycle error.
            return None
        if future is None:
            # The lookup's lane is saturated: report busy without queueing
            # behind slow lookups and without caching a negative answer.
            raise HostResolverBusyError(hostname)
        try:
            addresses = await asyncio.wrap_future(future, loop=loop)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if future.cancelled() and (current is None or not current.cancelling()):
                # Executor shutdown cancelled the queued future, not our task;
                # treat it like the submit RuntimeError path above.
                return None
            raise
    except HostResolverBusyError:
        # Busy is not a resolution failure: let the caller decide whether to
        # skip the probe or report an empty result.
        raise
    except Exception:  # noqa: BLE001 - resolver failure means unreachable probe
        addresses = None
    # A task replaced by another loop must not overwrite the newer owner's
    # cache entry when the old task eventually finishes. Nor may a lookup
    # started before invalidate_host() dropped the entry re-publish its stale
    # address once the key's invalidation generation has moved.
    if (
        _inflight.get(key) is asyncio.current_task()
        and _invalidation_generation.get(cache_key, 0) == invalidation_generation
    ):
        _store_cache(cache_key, addresses, _now())
    return addresses


async def resolve_host(
    hostname: str,
    port: int,
    *,
    family: int = 0,
    lane: str = "probe",
    raise_on_busy: bool = False,
) -> list[ResolvedAddress]:
    """Resolve *hostname* for a probe without using the loop's DNS pool.

    A lookup skipped because its lane was saturated returns an empty list,
    unless *raise_on_busy* is set: then it raises :class:`HostResolverBusyError`
    so the caller can tell the skipped lookup from a name that did not resolve.

    In-flight lookups are joined per lane, not per hostname: a concurrent
    probe lookup and HTTP poll for the same name each start their own
    ``getaddrinfo`` (an HTTP poll must not queue behind a slow probe lookup).
    Their shared result cache limits that to at most one duplicate lookup per
    name and family per TTL.
    """
    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        literal = None

    # Zoned IPv6 literals need getaddrinfo to turn the zone into sockaddr[3];
    # fall through for those instead of returning the zone in the host string.
    if literal is not None and getattr(literal, "scope_id", None) is None:
        addr_family = (
            socket.AF_INET
            if isinstance(literal, ipaddress.IPv4Address)
            else socket.AF_INET6
        )
        if family not in (0, addr_family):
            return []
        sockaddr: tuple[Any, ...] = (
            (str(literal), port)
            if addr_family == socket.AF_INET
            else (str(literal), port, 0, 0)
        )
        return [
            ResolvedAddress(
                family=addr_family,
                socktype=socket.SOCK_STREAM,
                proto=socket.IPPROTO_TCP,
                sockaddr=sockaddr,
            )
        ]

    # A zoned IPv6 literal is the only literal that reaches here, and it is
    # cached like any other name: without the cache every 1 s probe tick would
    # re-enter getaddrinfo on a worker thread for the same value.
    key = (hostname, family)
    now = _now()
    cached = _cache.get(key)
    if cached is not None:
        expires_at, cached_addresses = cached
        if now < expires_at:
            return _with_port(cached_addresses, port)
        _cache.pop(key, None)

    # In-flight lookups are joined per lane: an HTTP poll must not wait on a
    # queued probe lookup for the same name. The result cache stays shared, so
    # the two lanes start at most one duplicate lookup per name and family per
    # TTL.
    inflight_key = (hostname, family, lane)
    task = _inflight.get(inflight_key)
    if task is not None and task.get_loop() is not asyncio.get_running_loop():
        _inflight.pop(inflight_key, None)
        task = None
    if task is None:
        task = asyncio.create_task(
            _run_lookup(
                inflight_key,
                hostname,
                family,
                lane=lane,
            )
        )
        _inflight[inflight_key] = task
        task.add_done_callback(lambda done, key=inflight_key: _drop_inflight(key, done))
    try:
        addresses = await asyncio.shield(task)
    except HostResolverBusyError:
        if raise_on_busy:
            raise
        return []
    except Exception:  # noqa: BLE001 - keep probe path failure-safe
        return []
    return _with_port(addresses, port)


class HostnameResolver(AbstractResolver):
    """aiohttp resolver backed by the shared host probe resolver and cache.

    Scoped IPv6 addresses are never handed to aiohttp: its connector rebuilds
    every record as a ``(host, port, 0, 0)`` sockaddr, dropping the scope id,
    and uvloop's ``uv_ip6_addr`` rejects the ``fe80::1%1`` host form, so the
    connection attempt would re-resolve through ``loop.getaddrinfo`` on the
    shared libuv pool. The probe path connects those addresses directly via
    ``gateway._connect_scoped_address`` instead.

    A lookup skipped because the HTTP DNS lane is saturated raises
    :class:`HostResolverBusyError`, not a name-resolution error: the name was
    never looked up, so the caller can skip the poll instead of treating a
    resolvable host as unreachable.
    """

    async def resolve(
        self,
        host: str,
        port: int = 0,
        family: int = socket.AF_INET,
    ) -> list[ResolveResult]:
        addresses = await resolve_host(
            host,
            port,
            family=int(family),
            lane="http",
            raise_on_busy=True,
        )
        # aiohttp's _convert_hosts_to_addr_infos drops sockaddr[3] and puts the
        # %-suffixed host into a (host, port, 0, 0) tuple; uvloop's uv_ip6_addr
        # rejects that host form, so the connect would fall back to
        # loop.getaddrinfo on the shared libuv pool this resolver exists to
        # keep free. Drop scoped addresses from the records aiohttp sees - the
        # shared cache keeps them for the probe path, which connects them
        # directly - and report the name unresolvable if nothing else is left.
        records = [
            ResolveResult(
                hostname=host,
                host=address.connect_host,
                port=address.port,
                family=address.family,
                proto=address.proto,
                flags=0,
            )
            for address in addresses
            if "%" not in address.connect_host
        ]
        if not records:
            if addresses:
                message = f"Scoped IPv6 address cannot be polled over HTTP: {host}"
            else:
                message = f"Name or service not known: {host}"
            error = OSError(message)
            error.strerror = message
            raise error
        return records

    async def close(self) -> None:
        # The executor and cache are module-level and shared with the health
        # probe path, so this resolver owns nothing to release.
        pass
