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
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from aiohttp.abc import AbstractResolver, ResolveResult

# Large enough for a fleet's distinct probe hostnames, small enough that a DNS
# outage cannot create unbounded threads.
_EXECUTOR_WORKERS = 8

# Repeated health probes and registry polls reuse results for the success TTL;
# failures get a shorter TTL so a recovered host is re-tried promptly.
_SUCCESS_TTL_S = 30.0
_FAILURE_TTL_S = 15.0
_MAX_CACHE_ENTRIES = 4096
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
_inflight: dict[tuple[str, int], asyncio.Task[_LookupResult]] = {}
_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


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


def shutdown_host_resolver() -> None:
    """Release the shared probe DNS executor, cancelling queued lookups."""
    global _executor
    with _executor_lock:
        executor = _executor
        _executor = None
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)


atexit.register(shutdown_host_resolver)


def reset_host_resolver_cache() -> None:
    """Clear cached hostname results and completed in-flight entries."""
    _cache.clear()
    for key, task in list(_inflight.items()):
        if task.done() and _inflight.get(key) is task:
            _inflight.pop(key, None)


def _drop_inflight(
    key: tuple[str, int],
    task: asyncio.Task[_LookupResult],
) -> None:
    if _inflight.get(key) is task:
        _inflight.pop(key, None)


def _prune_cache(now: float) -> None:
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
    seen: set[tuple[int, str]] = set()
    for addr_family, socktype, proto, _canonname, sockaddr in infos:
        identity = (addr_family, str(sockaddr[0]))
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
    key: tuple[str, int],
    hostname: str,
    family: int,
    *,
    cache_result: bool = True,
) -> _LookupResult:
    try:
        loop = asyncio.get_running_loop()
        try:
            executor = _get_executor()
            future = executor.submit(_lookup_sync, hostname, family)
        except RuntimeError:
            # Executor shutdown during graceful exit is not a DNS failure; do
            # not poison the negative cache with a lifecycle error.
            return None
        try:
            addresses = await asyncio.wrap_future(future, loop=loop)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if future.cancelled() and (current is None or not current.cancelling()):
                # Executor shutdown cancelled the queued future, not our task;
                # treat it like the submit RuntimeError path above.
                return None
            raise
    except Exception:  # noqa: BLE001 - resolver failure means unreachable probe
        addresses = None
    if cache_result:
        _store_cache(key, addresses, _now())
    return addresses


async def resolve_host(
    hostname: str,
    port: int,
    *,
    family: int = 0,
) -> list[ResolvedAddress]:
    """Resolve *hostname* for a probe without using the loop's DNS pool."""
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

    is_literal = literal is not None
    key = (hostname, family)
    if not is_literal:
        now = _now()
        cached = _cache.get(key)
        if cached is not None:
            expires_at, cached_addresses = cached
            if now < expires_at:
                return _with_port(cached_addresses, port)
            _cache.pop(key, None)

    task = _inflight.get(key)
    if task is not None and task.get_loop() is not asyncio.get_running_loop():
        _inflight.pop(key, None)
        task = None
    if task is None:
        task = asyncio.create_task(
            _run_lookup(key, hostname, family, cache_result=not is_literal)
        )
        _inflight[key] = task
        task.add_done_callback(lambda done, key=key: _drop_inflight(key, done))
    try:
        addresses = await asyncio.shield(task)
    except Exception:  # noqa: BLE001 - keep probe path failure-safe
        return []
    return _with_port(addresses, port)


class HostnameResolver(AbstractResolver):
    """aiohttp resolver backed by the shared host probe resolver and cache."""

    async def resolve(
        self,
        host: str,
        port: int = 0,
        family: int = socket.AF_INET,
    ) -> list[ResolveResult]:
        addresses = await resolve_host(host, port, family=int(family))
        if not addresses:
            error = OSError(f"Name or service not known: {host}")
            error.strerror = error.args[0]
            raise error
        return [
            ResolveResult(
                hostname=host,
                host=address.connect_host,
                port=address.port,
                family=address.family,
                proto=address.proto,
                flags=0,
            )
            for address in addresses
        ]

    async def close(self) -> None:
        # The executor and cache are module-level and shared with the health
        # probe path, so this resolver owns nothing to release.
        pass
