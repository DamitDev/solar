import asyncio
import concurrent.futures
import logging
import socket
import threading

import pytest
from aiohttp.abc import AbstractResolver

from app.services import host_resolver
from app.services.host_resolver import (
    HostnameResolver,
    HostResolverBusyError,
    ResolvedAddress,
    resolve_host,
)


def _address(ip: str, port: int = 0) -> ResolvedAddress:
    return ResolvedAddress(
        family=socket.AF_INET,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=(ip, port),
    )


async def _wait_for_inflight_cleanup() -> None:
    for attempt in range(200):
        if not host_resolver._inflight:
            return
        await asyncio.sleep(0 if attempt < 20 else 0.01)


async def _finish_test_tasks(*tasks) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await _wait_for_inflight_cleanup()


@pytest.fixture(autouse=True)
def _reset_host_resolver_state():
    host_resolver.reset_host_resolver_cache()
    assert host_resolver._inflight == {}
    yield
    host_resolver.reset_host_resolver_cache()
    assert host_resolver._inflight == {}


@pytest.mark.anyio
async def test_resolve_host_ipv4_literal_skips_executor(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("literal resolution must not use the executor")

    monkeypatch.setattr(host_resolver, "_get_executor", fail)
    monkeypatch.setattr(host_resolver, "_lookup_sync", fail)
    monkeypatch.setattr(host_resolver.socket, "getaddrinfo", fail)

    result = await resolve_host("10.0.0.7", 8001)

    assert result == [
        ResolvedAddress(
            family=socket.AF_INET,
            socktype=socket.SOCK_STREAM,
            proto=socket.IPPROTO_TCP,
            sockaddr=("10.0.0.7", 8001),
        )
    ]
    assert result[0].host == "10.0.0.7"
    assert result[0].port == 8001


@pytest.mark.anyio
async def test_resolve_host_ipv6_literal_skips_executor(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("literal resolution must not use the executor")

    monkeypatch.setattr(host_resolver, "_get_executor", fail)
    monkeypatch.setattr(host_resolver, "_lookup_sync", fail)
    monkeypatch.setattr(host_resolver.socket, "getaddrinfo", fail)

    result = await resolve_host("2001:0db8::1", 9000)

    assert result == [
        ResolvedAddress(
            family=socket.AF_INET6,
            socktype=socket.SOCK_STREAM,
            proto=socket.IPPROTO_TCP,
            sockaddr=("2001:db8::1", 9000, 0, 0),
        )
    ]
    assert result[0].host == "2001:db8::1"
    assert result[0].port == 9000


@pytest.mark.anyio
async def test_resolve_host_literal_with_matching_family_returns_literal(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("literal resolution must not use the executor")

    monkeypatch.setattr(host_resolver, "_get_executor", fail)
    monkeypatch.setattr(host_resolver, "_lookup_sync", fail)
    monkeypatch.setattr(host_resolver.socket, "getaddrinfo", fail)

    ipv4 = await resolve_host("10.0.0.7", 8001, family=socket.AF_INET)
    ipv6 = await resolve_host("::1", 8001, family=socket.AF_INET6)

    assert ipv4[0].sockaddr == ("10.0.0.7", 8001)
    assert ipv6[0].sockaddr == ("::1", 8001, 0, 0)


@pytest.mark.anyio
async def test_resolve_host_literal_with_mismatched_family_returns_empty(monkeypatch):
    lookup_calls = []

    def record_lookup(*args, **kwargs):
        lookup_calls.append((args, kwargs))

    def record_getaddrinfo(*args, **kwargs):
        lookup_calls.append((args, kwargs))
        return []

    monkeypatch.setattr(host_resolver, "_lookup_sync", record_lookup)
    monkeypatch.setattr(host_resolver.socket, "getaddrinfo", record_getaddrinfo)

    assert await resolve_host("10.0.0.7", 8001, family=socket.AF_INET6) == []
    assert await resolve_host("::1", 8001, family=socket.AF_INET) == []
    assert lookup_calls == []


@pytest.mark.anyio
async def test_resolve_host_scoped_ipv6_literal_uses_lookup(monkeypatch):
    """The zone has to come from getaddrinfo, so a scoped literal falls through
    to the lookup path instead of the static fast path -- but its result is
    cached like any other name: the next 1 s probe tick must not re-enter
    getaddrinfo on a worker thread for the same value."""
    lookup_calls = []

    def lookup(hostname, family):
        lookup_calls.append((hostname, family))
        return (
            ResolvedAddress(
                family=socket.AF_INET6,
                socktype=socket.SOCK_STREAM,
                proto=socket.IPPROTO_TCP,
                sockaddr=("fe80::1", 0, 0, 1),
            ),
        )

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    result = await resolve_host("fe80::1%eth0", 8001)
    second = await resolve_host("fe80::1%eth0", 8002)

    assert lookup_calls == [("fe80::1%eth0", 0)]
    assert result[0].sockaddr == ("fe80::1", 8001, 0, 1)
    assert second[0].sockaddr == ("fe80::1", 8002, 0, 1)
    assert result[0].connect_host == "fe80::1%1"
    assert second[0].connect_host == "fe80::1%1"
    assert ("fe80::1%eth0", 0) in host_resolver._cache


@pytest.mark.anyio
async def test_resolve_host_runs_lookup_on_dedicated_executor(monkeypatch):
    thread_names = []

    def lookup(hostname, family):
        thread_names.append(threading.current_thread().name)
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    result = await resolve_host("gpu.dc1.local", 8001)

    assert len(thread_names) == 1
    assert thread_names[0].startswith("solar-host-dns")
    assert thread_names[0] != threading.current_thread().name
    assert [(address.host, address.port) for address in result] == [("10.0.0.7", 8001)]


@pytest.mark.anyio
async def test_resolve_host_forwards_family_to_lookup(monkeypatch):
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    result = await resolve_host("gpu.dc1.local", 8001, family=socket.AF_INET6)

    assert calls == [("gpu.dc1.local", socket.AF_INET6)]
    assert result[0].sockaddr == ("10.0.0.7", 8001)


@pytest.mark.anyio
async def test_literal_resolution_does_not_create_executor(monkeypatch):
    monkeypatch.setattr(host_resolver, "_executor", None)

    await resolve_host("10.0.0.7", 8001)

    assert host_resolver._executor is None


def test_get_executor_is_singleton_and_bounded(monkeypatch):
    monkeypatch.setattr(host_resolver, "_executor", None)

    executor = host_resolver._get_executor()
    try:
        assert host_resolver._get_executor() is executor
        assert host_resolver._EXECUTOR_WORKERS == 8
        assert executor._max_workers == 8
    finally:
        host_resolver.shutdown_host_resolver()


def test_shutdown_host_resolver_releases_executor(monkeypatch):
    monkeypatch.setattr(host_resolver, "_executor", None)
    executor = host_resolver._get_executor()

    host_resolver.shutdown_host_resolver()

    assert host_resolver._executor is None
    with pytest.raises(RuntimeError):
        executor.submit(lambda: None)
    host_resolver.shutdown_host_resolver()


@pytest.mark.anyio
async def test_resolve_host_fills_requested_port_without_mutating_lookup_result(
    monkeypatch,
):
    source = ResolvedAddress(
        family=socket.AF_INET6,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=("fe80::1", 0, 0, 1),
    )
    monkeypatch.setattr(
        host_resolver, "_lookup_sync", lambda hostname, family: (source,)
    )

    result = await resolve_host("gpu.dc1.local", 8001)

    assert source.port == 0
    assert result[0] is not source
    assert result[0] == ResolvedAddress(
        family=socket.AF_INET6,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=("fe80::1", 8001, 0, 1),
    )


@pytest.mark.anyio
async def test_resolve_host_returns_empty_list_for_unresolved_host(monkeypatch):
    monkeypatch.setattr(host_resolver, "_lookup_sync", lambda hostname, family: None)

    assert await resolve_host("missing.dc1.local", 8001) == []


@pytest.mark.anyio
async def test_resolve_host_returns_empty_list_on_lookup_exception(monkeypatch):
    def lookup(hostname, family):
        raise RuntimeError("resolver exploded")

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    assert await resolve_host("gpu.dc1.local", 8001) == []


@pytest.mark.anyio
async def test_resolve_host_caches_success_across_instance_ports(monkeypatch):
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    first = await resolve_host("gpu.dc1.local", 8001)
    assert host_resolver._cache[("gpu.dc1.local", 0)][1] == (_address("10.0.0.7"),)
    second = await resolve_host("gpu.dc1.local", 9000)

    assert calls == [("gpu.dc1.local", 0)]
    assert host_resolver._cache[("gpu.dc1.local", 0)][1] == (_address("10.0.0.7"),)
    assert first[0].sockaddr == ("10.0.0.7", 8001)
    assert second[0].sockaddr == ("10.0.0.7", 9000)


@pytest.mark.anyio
async def test_invalidate_host_drops_cached_entry(monkeypatch):
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        return (_address(f"10.0.0.{len(calls)}"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    first = await resolve_host("gpu.dc1.local", 8001)
    assert first[0].host == "10.0.0.1"
    assert ("gpu.dc1.local", 0) in host_resolver._cache

    host_resolver.invalidate_host("gpu.dc1.local")

    assert ("gpu.dc1.local", 0) not in host_resolver._cache
    second = await resolve_host("gpu.dc1.local", 8001)
    assert second[0].host == "10.0.0.2"
    assert calls == [("gpu.dc1.local", 0), ("gpu.dc1.local", 0)]


@pytest.mark.anyio
async def test_invalidation_prevents_inflight_lookup_from_republishing(monkeypatch):
    """A lookup started before an invalidation must not re-store its result.

    The probe drops a stale cached success after every address refuses the
    connect. A lookup already in flight for the same (hostname, family) -
    started before the drop - would otherwise store the address it resolved
    after the invalidation and republish it for another success TTL.
    """
    started = threading.Event()
    release = threading.Event()
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        if len(calls) == 1:
            started.set()
            assert release.wait(timeout=5)
            return (_address("10.0.0.7"),)
        return (_address("10.0.0.9"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    key = ("gpu.dc1.local", 0)
    probe = asyncio.create_task(resolve_host("gpu.dc1.local", 8001))
    try:
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()

        # A concurrent HTTP-lane lookup finishes while the probe lookup is
        # still blocked and publishes a cached success for the key.
        cached = await resolve_host("gpu.dc1.local", 8002, lane="http")
        assert cached[0].host == "10.0.0.9"
        assert key in host_resolver._cache

        host_resolver.invalidate_host("gpu.dc1.local")
        assert key not in host_resolver._cache

        release.set()
        result = await probe
        await _wait_for_inflight_cleanup()

        assert result[0].host == "10.0.0.7"
        assert key not in host_resolver._cache
    finally:
        release.set()
        await _finish_test_tasks(probe)


def test_invalidate_host_only_drops_the_requested_family():
    host_resolver._cache[("gpu.dc1.local", 0)] = (999.0, ())
    host_resolver._cache[("gpu.dc1.local", socket.AF_INET6)] = (999.0, ())

    host_resolver.invalidate_host("gpu.dc1.local", family=socket.AF_INET6)

    assert ("gpu.dc1.local", 0) in host_resolver._cache
    assert ("gpu.dc1.local", socket.AF_INET6) not in host_resolver._cache


def test_invalidate_host_acts_at_most_once_per_success_ttl(monkeypatch):
    """Repeat invalidations inside the success TTL must not drop the entry.

    A host that blackholes connects, or one closed instance port on a shared
    hostname, fails every probe tick; without the throttle each tick would
    drop the cached success and force a fresh DNS lookup per tick.
    """
    now = [1000.0]
    monkeypatch.setattr(host_resolver, "_now", lambda: now[0])
    key = ("gpu.dc1.local", 0)
    host_resolver._cache[key] = (now[0] + 10.0, (_address("10.0.0.7"),))

    host_resolver.invalidate_host("gpu.dc1.local")
    assert key not in host_resolver._cache

    host_resolver._cache[key] = (
        now[0] + host_resolver._SUCCESS_TTL_S,
        (_address("10.0.0.9"),),
    )
    now[0] += host_resolver._SUCCESS_TTL_S - 0.1
    host_resolver.invalidate_host("gpu.dc1.local")
    assert key in host_resolver._cache

    now[0] += 0.1
    host_resolver.invalidate_host("gpu.dc1.local")
    assert key not in host_resolver._cache


def test_invalidate_host_without_cached_entry_does_not_start_throttle(monkeypatch):
    """An invalidation with nothing cached must not suppress a later real one.

    The probe can call invalidate_host after the entry already expired (or
    was never stored, e.g. for an IP literal); recording the throttle
    timestamp for that no-op would leave the next genuine invalidation
    ignored for a full success TTL.
    """
    now = [1000.0]
    monkeypatch.setattr(host_resolver, "_now", lambda: now[0])
    key = ("gpu.dc1.local", 0)

    host_resolver.invalidate_host("gpu.dc1.local")
    assert key not in host_resolver._invalidated_at

    host_resolver._cache[key] = (now[0] + 10.0, (_address("10.0.0.7"),))
    now[0] += 1.0
    host_resolver.invalidate_host("gpu.dc1.local")

    assert key not in host_resolver._cache


def test_invalidation_sweep_prunes_stale_invalidation_generations(monkeypatch):
    """The expiry sweep must drop _invalidation_generation with _invalidated_at.

    A long-lived process would otherwise keep one generation entry per
    hostname ever invalidated, even after the throttle record was swept.
    """
    now = [1000.0]
    monkeypatch.setattr(host_resolver, "_now", lambda: now[0])
    stale = ("stale.dc1.local", 0)
    host_resolver._invalidated_at[stale] = now[0] - host_resolver._SUCCESS_TTL_S - 1.0
    host_resolver._invalidation_generation[stale] = 3

    fresh = ("gpu.dc1.local", 0)
    host_resolver._cache[fresh] = (now[0] + 10.0, (_address("10.0.0.7"),))
    host_resolver.invalidate_host("gpu.dc1.local")

    assert stale not in host_resolver._invalidated_at
    assert stale not in host_resolver._invalidation_generation


@pytest.mark.anyio
async def test_invalidation_generation_prune_never_unblocks_inflight_republish(
    monkeypatch,
):
    """Pruning old records must not let a pre-invalidation lookup store its result.

    The sweep prunes an expired key, and a later invalidation then re-creates
    its generation at the value a still in-flight lookup captured; clearing
    the record while that lookup was in flight would let it match the absent
    default (0) again and re-publish the address an invalidation dropped.
    """
    now = [1000.0]
    monkeypatch.setattr(host_resolver, "_now", lambda: now[0])
    key = ("gpu.dc1.local", 0)
    # An earlier invalidation left an expired throttle record and generation.
    host_resolver._invalidated_at[key] = now[0] - host_resolver._SUCCESS_TTL_S - 1.0
    host_resolver._invalidation_generation[key] = 1
    started = threading.Event()
    release = threading.Event()
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        if len(calls) == 1:
            started.set()
            assert release.wait(timeout=5)
            return (_address("10.0.0.7"),)
        return (_address("10.0.0.9"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    probe = asyncio.create_task(resolve_host("gpu.dc1.local", 8001))
    try:
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()

        # Another host's invalidation triggers the expiry sweep while the
        # probe lookup (which captured generation 1) is still in flight.
        host_resolver._cache[("other.dc1.local", 0)] = (
            now[0] + 10.0,
            (_address("10.0.0.8"),),
        )
        host_resolver.invalidate_host("other.dc1.local")

        # A new invalidation for the key pops a fresh entry and, were the
        # generation pruned, would re-create it at the captured value 1.
        host_resolver._cache[key] = (now[0] + 10.0, (_address("10.0.0.5"),))
        host_resolver.invalidate_host("gpu.dc1.local")

        release.set()
        result = await probe
        await _wait_for_inflight_cleanup()

        assert result[0].host == "10.0.0.7"
        assert key not in host_resolver._cache
    finally:
        release.set()
        await _finish_test_tasks(probe)


@pytest.mark.anyio
async def test_resolve_host_caches_negative_result_until_failure_ttl(monkeypatch):
    now = [1000.0]
    calls = []
    monkeypatch.setattr(host_resolver, "_now", lambda: now[0])

    def lookup(hostname, family):
        calls.append((hostname, family))
        if len(calls) == 1:
            return None
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    assert await resolve_host("gpu.dc1.local", 8001) == []
    assert calls == [("gpu.dc1.local", 0)]

    now[0] += host_resolver._FAILURE_TTL_S - 0.1
    assert await resolve_host("gpu.dc1.local", 8001) == []
    assert len(calls) == 1

    now[0] += 0.2
    result = await resolve_host("gpu.dc1.local", 8001)
    assert result[0].sockaddr == ("10.0.0.7", 8001)
    assert len(calls) == 2


@pytest.mark.anyio
async def test_resolve_host_refreshes_success_after_success_ttl(monkeypatch):
    now = [1000.0]
    calls = []
    monkeypatch.setattr(host_resolver, "_now", lambda: now[0])

    def lookup(hostname, family):
        calls.append((hostname, family))
        return (_address(f"10.0.0.{len(calls)}"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    first = await resolve_host("gpu.dc1.local", 8001)
    assert first[0].host == "10.0.0.1"
    now[0] += host_resolver._SUCCESS_TTL_S - 0.1
    cached = await resolve_host("gpu.dc1.local", 8001)
    assert cached[0].host == "10.0.0.1"
    assert len(calls) == 1

    now[0] += 0.2
    refreshed = await resolve_host("gpu.dc1.local", 8001)
    assert refreshed[0].host == "10.0.0.2"
    assert len(calls) == 2


@pytest.mark.anyio
async def test_late_lookup_failure_does_not_replace_fresher_success(monkeypatch):
    probe_release = threading.Event()
    calls: list[str] = []

    def lookup(hostname, family):
        thread = threading.current_thread().name
        calls.append(thread)
        if thread.startswith("solar-host-dns-http"):
            return (_address("10.0.0.8"),)
        assert probe_release.wait(timeout=5)
        return None

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    probe = asyncio.create_task(resolve_host("gpu.dc1.local", 8001))
    try:
        for _ in range(200):
            if calls:
                break
            await asyncio.sleep(0.01)
        assert len(calls) == 1

        http_result = await asyncio.wait_for(
            resolve_host("gpu.dc1.local", 8002, lane="http"), timeout=2.0
        )
        assert http_result[0].sockaddr == ("10.0.0.8", 8002)
        assert host_resolver._cache[("gpu.dc1.local", 0)][1] == (_address("10.0.0.8"),)

        probe_release.set()
        assert await probe == []
        await _wait_for_inflight_cleanup()

        assert host_resolver._cache[("gpu.dc1.local", 0)][1] == (_address("10.0.0.8"),)
    finally:
        probe_release.set()
        await _finish_test_tasks(probe)


@pytest.mark.anyio
async def test_resolve_host_cache_is_keyed_by_family(monkeypatch):
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    await resolve_host("gpu.dc1.local", 8001)
    await resolve_host("gpu.dc1.local", 8002, family=socket.AF_INET6)
    cached = await resolve_host("gpu.dc1.local", 8003, family=socket.AF_INET6)

    assert calls == [
        ("gpu.dc1.local", 0),
        ("gpu.dc1.local", socket.AF_INET6),
    ]
    assert cached[0].sockaddr == ("10.0.0.7", 8003)


@pytest.mark.anyio
async def test_resolve_host_cache_prunes_expired_entries_on_write(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(host_resolver, "_now", lambda: now[0])
    monkeypatch.setattr(
        host_resolver, "_lookup_sync", lambda hostname, family: (_address("10.0.0.7"),)
    )

    await resolve_host("old.example", 8001)
    now[0] += host_resolver._SUCCESS_TTL_S + 1.0
    await resolve_host("new.example", 8001)

    assert ("old.example", 0) not in host_resolver._cache
    assert ("new.example", 0) in host_resolver._cache


@pytest.mark.anyio
async def test_resolve_host_expiry_sweep_is_budgeted_between_stores(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(host_resolver, "_now", lambda: now[0])
    monkeypatch.setattr(
        host_resolver, "_lookup_sync", lambda hostname, family: (_address("10.0.0.7"),)
    )

    await resolve_host("first.example", 8001)
    # An already-expired entry: only a full sweep removes it, and the sweep has
    # just run for the store above, so this store is inside the budget window.
    host_resolver._cache[("stale.example", 0)] = (
        now[0] - 1.0,
        (_address("10.0.0.9"),),
    )

    await resolve_host("second.example", 8001)

    assert ("stale.example", 0) in host_resolver._cache

    now[0] += host_resolver._PRUNE_INTERVAL_S
    await resolve_host("third.example", 8001)

    assert ("stale.example", 0) not in host_resolver._cache


@pytest.mark.anyio
async def test_resolve_host_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(host_resolver, "_MAX_CACHE_ENTRIES", 2)
    monkeypatch.setattr(
        host_resolver, "_lookup_sync", lambda hostname, family: (_address("10.0.0.7"),)
    )

    for hostname in ("one.example", "two.example", "three.example"):
        await resolve_host(hostname, 8001)

    assert len(host_resolver._cache) == 2
    assert ("one.example", 0) not in host_resolver._cache
    assert ("two.example", 0) in host_resolver._cache
    assert ("three.example", 0) in host_resolver._cache


@pytest.mark.anyio
async def test_resolve_host_cache_prunes_expired_before_evicting_oldest(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(host_resolver, "_now", lambda: now[0])
    monkeypatch.setattr(host_resolver, "_MAX_CACHE_ENTRIES", 2)

    def lookup(hostname, family):
        if hostname == "failure.example":
            return None
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    await resolve_host("old.example", 8001)
    now[0] += 1.0
    await resolve_host("failure.example", 8001)
    now[0] += 19.0
    await resolve_host("new.example", 8001)

    assert ("failure.example", 0) not in host_resolver._cache
    assert ("old.example", 0) in host_resolver._cache
    assert ("new.example", 0) in host_resolver._cache
    assert len(host_resolver._cache) == 2


@pytest.mark.anyio
async def test_resolve_host_bound_overflow_sweeps_only_once_per_crossing(monkeypatch):
    """Stores at the cache bound evict in O(1), not with a full expiry sweep.

    Once the bound is crossed the cache stays at its bound and every further
    store evicts one entry; the O(entries) expiry sweep must not run again
    until the cache drops below the bound or the interval budget elapses.
    """

    class CountingCache(dict):
        def __init__(self):
            super().__init__()
            self.items_calls = 0

        def items(self):
            self.items_calls += 1
            return super().items()

    now = [1000.0]
    monkeypatch.setattr(host_resolver, "_now", lambda: now[0])
    monkeypatch.setattr(host_resolver, "_MAX_CACHE_ENTRIES", 2)
    monkeypatch.setattr(
        host_resolver, "_lookup_sync", lambda hostname, family: (_address("10.0.0.7"),)
    )
    cache = CountingCache()
    monkeypatch.setattr(host_resolver, "_cache", cache)

    await resolve_host("one.example", 8001)
    await resolve_host("two.example", 8001)
    # The cache is at its bound and the initial interval sweep has run.
    cache.items_calls = 0

    for hostname in ("three.example", "four.example", "five.example"):
        await resolve_host(hostname, 8001)

    assert cache.items_calls == 1
    assert len(cache) == 2


@pytest.mark.anyio
async def test_reset_host_resolver_cache_clears_entries(monkeypatch):
    monkeypatch.setattr(
        host_resolver, "_lookup_sync", lambda hostname, family: (_address("10.0.0.7"),)
    )

    await resolve_host("gpu.dc1.local", 8001)
    assert host_resolver._cache

    host_resolver.reset_host_resolver_cache()

    assert host_resolver._cache == {}


def test_cache_ttl_and_bound_constants_are_pinned():
    assert host_resolver._SUCCESS_TTL_S == 30.0
    assert host_resolver._FAILURE_TTL_S == 15.0
    assert host_resolver._MAX_CACHE_ENTRIES == 4096


@pytest.mark.anyio
async def test_resolve_host_deduplicates_concurrent_lookups(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        started.set()
        assert release.wait(timeout=5)
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    tasks = [
        asyncio.create_task(resolve_host("gpu.dc1.local", 8000 + index))
        for index in range(10)
    ]
    try:
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        assert list(host_resolver._inflight) == [("gpu.dc1.local", 0, "probe")]
        release.set()
        results = await asyncio.gather(*tasks)
        await _wait_for_inflight_cleanup()

        assert calls == [("gpu.dc1.local", 0)]
        assert [result[0].port for result in results] == [
            8000 + index for index in range(10)
        ]
        assert host_resolver._inflight == {}
    finally:
        release.set()
        await _finish_test_tasks(*tasks)


@pytest.mark.anyio
async def test_resolve_host_first_caller_cancellation_keeps_shared_lookup(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        started.set()
        assert release.wait(timeout=5)
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    first = asyncio.create_task(resolve_host("gpu.dc1.local", 8001))
    second = None
    key = ("gpu.dc1.local", 0, "probe")
    try:
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        shared = host_resolver._inflight[key]

        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        assert not shared.done()
        assert host_resolver._inflight[key] is shared
        second = asyncio.create_task(resolve_host("gpu.dc1.local", 9000))
        await asyncio.sleep(0)
        release.set()
        result = await second
        await _wait_for_inflight_cleanup()

        assert calls == [("gpu.dc1.local", 0)]
        assert result[0].sockaddr == ("10.0.0.7", 9000)
        assert host_resolver._inflight == {}
    finally:
        release.set()
        await _finish_test_tasks(first, *([second] if second is not None else []))


@pytest.mark.anyio
async def test_resolve_host_wait_for_timeout_keeps_shared_lookup(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        started.set()
        assert release.wait(timeout=5)
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    caller = asyncio.create_task(resolve_host("gpu.dc1.local", 8001))
    second = None
    key = ("gpu.dc1.local", 0, "probe")
    try:
        for _ in range(500):
            if started.is_set():
                break
            await asyncio.sleep(0.01)
        assert started.is_set()
        shared = host_resolver._inflight[key]

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(caller, timeout=0.01)

        assert not shared.done()
        assert host_resolver._inflight[key] is shared
        second = asyncio.create_task(resolve_host("gpu.dc1.local", 9000))
        await asyncio.sleep(0)
        release.set()
        result = await second
        await _wait_for_inflight_cleanup()

        assert calls == [("gpu.dc1.local", 0)]
        assert result[0].sockaddr == ("10.0.0.7", 9000)
        assert host_resolver._inflight == {}
    finally:
        release.set()
        await _finish_test_tasks(caller, *([second] if second is not None else []))


@pytest.mark.anyio
async def test_resolve_host_deduplicates_by_family(monkeypatch):
    release = threading.Event()
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        assert release.wait(timeout=5)
        if family == socket.AF_INET6:
            return (
                ResolvedAddress(
                    family=socket.AF_INET6,
                    socktype=socket.SOCK_STREAM,
                    proto=socket.IPPROTO_TCP,
                    sockaddr=("2001:db8::1", 0, 0, 0),
                ),
            )
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    ipv4 = asyncio.create_task(
        resolve_host("gpu.dc1.local", 8001, family=socket.AF_INET)
    )
    ipv6 = asyncio.create_task(
        resolve_host("gpu.dc1.local", 8002, family=socket.AF_INET6)
    )
    try:
        for _ in range(500):
            if len(calls) == 2:
                break
            await asyncio.sleep(0.01)
        assert set(calls) == {
            ("gpu.dc1.local", socket.AF_INET),
            ("gpu.dc1.local", socket.AF_INET6),
        }
        assert set(host_resolver._inflight) == {
            ("gpu.dc1.local", socket.AF_INET, "probe"),
            ("gpu.dc1.local", socket.AF_INET6, "probe"),
        }
        release.set()
        result_v4, result_v6 = await asyncio.gather(ipv4, ipv6)
        await _wait_for_inflight_cleanup()

        assert len(calls) == 2
        assert result_v4[0].sockaddr == ("10.0.0.7", 8001)
        assert result_v6[0].family == socket.AF_INET6
        assert result_v6[0].sockaddr == ("2001:db8::1", 8002, 0, 0)
        assert host_resolver._inflight == {}
    finally:
        release.set()
        await _finish_test_tasks(ipv4, ipv6)


def test_resolve_host_replaces_foreign_loop_inflight_task(monkeypatch):
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    foreign_loop = asyncio.new_event_loop()
    try:
        stale = foreign_loop.create_task(asyncio.sleep(0))
        foreign_loop.run_until_complete(stale)
    finally:
        foreign_loop.close()
    key = ("gpu.dc1.local", 0, "probe")
    host_resolver._inflight[key] = stale

    async def run_resolve():
        result = await resolve_host("gpu.dc1.local", 8001)
        await _wait_for_inflight_cleanup()
        return result

    result = asyncio.run(run_resolve())

    assert calls == [("gpu.dc1.local", 0)]
    assert result[0].sockaddr == ("10.0.0.7", 8001)
    assert host_resolver._inflight == {}


@pytest.mark.anyio
async def test_resolve_host_caches_lookup_exception_as_negative_result(monkeypatch):
    now = [1000.0]
    calls = []
    monkeypatch.setattr(host_resolver, "_now", lambda: now[0])

    def lookup(hostname, family):
        calls.append((hostname, family))
        if len(calls) == 1:
            raise RuntimeError("resolver exploded")
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)

    assert await resolve_host("gpu.dc1.local", 8001) == []
    await _wait_for_inflight_cleanup()
    key = ("gpu.dc1.local", 0)
    assert host_resolver._inflight == {}
    assert host_resolver._cache[key][1] is None

    assert await resolve_host("gpu.dc1.local", 8002) == []
    assert len(calls) == 1

    now[0] += host_resolver._FAILURE_TTL_S + 0.1
    result = await resolve_host("gpu.dc1.local", 8003)
    assert result[0].sockaddr == ("10.0.0.7", 8003)
    assert len(calls) == 2


@pytest.mark.anyio
async def test_reset_host_resolver_cache_only_clears_finished_inflight():
    key = ("gpu.dc1.local", 0, "probe")
    gate = asyncio.Event()

    async def pending():
        await gate.wait()

    task = asyncio.create_task(pending())
    host_resolver._inflight[key] = task
    try:
        host_resolver.reset_host_resolver_cache()
        assert host_resolver._inflight[key] is task

        gate.set()
        await task
        host_resolver.reset_host_resolver_cache()
        assert host_resolver._inflight == {}
    finally:
        host_resolver._inflight.pop(key, None)
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.anyio
async def test_drop_inflight_only_removes_matching_task():
    key = ("gpu.dc1.local", 0, "probe")
    first = asyncio.create_task(asyncio.sleep(0))
    second = asyncio.create_task(asyncio.sleep(0))
    await asyncio.gather(first, second)
    host_resolver._inflight[key] = second

    host_resolver._drop_inflight(key, first)
    assert host_resolver._inflight[key] is second

    host_resolver._drop_inflight(key, second)
    assert host_resolver._inflight == {}


class _ShutdownExecutor:
    def submit(self, *args, **kwargs):
        raise RuntimeError("cannot schedule new futures after shutdown")


@pytest.mark.anyio
async def test_resolve_host_does_not_cache_executor_shutdown(monkeypatch):
    monkeypatch.setattr(host_resolver, "_get_executor", lambda: _ShutdownExecutor())

    assert await resolve_host("gpu.dc1.local", 8001) == []
    assert host_resolver._cache == {}


class _QueuedExecutor:
    def __init__(self):
        self.future = concurrent.futures.Future()
        self.submit_called = False

    def submit(self, *args, **kwargs):
        self.submit_called = True
        return self.future


@pytest.mark.anyio
async def test_resolve_host_does_not_cache_executor_shutdown_cancellation(monkeypatch):
    executor = _QueuedExecutor()
    monkeypatch.setattr(host_resolver, "_get_executor", lambda: executor)
    caller = asyncio.create_task(resolve_host("gpu.dc1.local", 8001))
    try:
        for _ in range(100):
            if executor.submit_called:
                break
            await asyncio.sleep(0)
        assert executor.submit_called
        await asyncio.sleep(0)
        executor.future.cancel()
        assert await caller == []
        await _wait_for_inflight_cleanup()

        assert host_resolver._inflight == {}
        assert host_resolver._cache == {}
    finally:
        if not executor.future.done():
            executor.future.cancel()
        await _finish_test_tasks(caller)


@pytest.mark.anyio
async def test_run_lookup_propagates_task_cancellation(monkeypatch):
    executor = _QueuedExecutor()
    monkeypatch.setattr(host_resolver, "_get_executor", lambda: executor)
    task = asyncio.create_task(
        host_resolver._run_lookup(("gpu.dc1.local", 0, "probe"), "gpu.dc1.local", 0)
    )
    try:
        for _ in range(100):
            if executor.submit_called:
                break
            await asyncio.sleep(0)
        assert executor.submit_called
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert host_resolver._cache == {}
    finally:
        if not executor.future.done():
            executor.future.cancel()
        await _finish_test_tasks(task)


@pytest.mark.anyio
async def test_hostname_resolver_returns_aiohttp_records(monkeypatch):
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    resolver = HostnameResolver()

    assert isinstance(resolver, AbstractResolver)
    records = await resolver.resolve("gpu.dc1.local", 8001)

    assert calls == [("gpu.dc1.local", socket.AF_INET)]
    assert records == [
        {
            "hostname": "gpu.dc1.local",
            "host": "10.0.0.7",
            "port": 8001,
            "family": socket.AF_INET,
            "proto": socket.IPPROTO_TCP,
            "flags": 0,
        }
    ]


@pytest.mark.anyio
async def test_hostname_resolver_returns_record_per_address(monkeypatch):
    addresses = (
        _address("10.0.0.7"),
        ResolvedAddress(
            family=socket.AF_INET6,
            socktype=socket.SOCK_STREAM,
            proto=socket.IPPROTO_TCP,
            sockaddr=("2001:db8::1", 0, 0, 0),
        ),
    )
    monkeypatch.setattr(
        host_resolver, "_lookup_sync", lambda hostname, family: addresses
    )
    resolver = HostnameResolver()

    records = await resolver.resolve("multi.dc1.local", 8001, family=0)

    assert records == [
        {
            "hostname": "multi.dc1.local",
            "host": "10.0.0.7",
            "port": 8001,
            "family": socket.AF_INET,
            "proto": socket.IPPROTO_TCP,
            "flags": 0,
        },
        {
            "hostname": "multi.dc1.local",
            "host": "2001:db8::1",
            "port": 8001,
            "family": socket.AF_INET6,
            "proto": socket.IPPROTO_TCP,
            "flags": 0,
        },
    ]


@pytest.mark.anyio
async def test_hostname_resolver_refuses_scoped_ipv6_address(monkeypatch):
    """A %-suffixed host must not reach aiohttp's connector.

    aiohttp rebuilds every record as a ``(host, port, 0, 0)`` sockaddr,
    dropping the scope id, and uvloop's ``uv_ip6_addr`` rejects the
    ``fe80::1%1`` host form, so the connect would re-resolve through
    ``loop.getaddrinfo`` on the shared libuv pool.
    """
    scoped = ResolvedAddress(
        family=socket.AF_INET6,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=("fe80::1", 0, 0, 1),
    )
    monkeypatch.setattr(
        host_resolver, "_lookup_sync", lambda hostname, family: (scoped,)
    )
    resolver = HostnameResolver()

    with pytest.raises(OSError) as exc_info:
        await resolver.resolve("scoped.dc1.local", 8001, family=socket.AF_INET6)

    assert str(exc_info.value) == (
        "Scoped IPv6 address cannot be polled over HTTP: scoped.dc1.local"
    )
    assert exc_info.value.strerror == str(exc_info.value)
    assert exc_info.value.errno is None


@pytest.mark.anyio
async def test_hostname_resolver_drops_scoped_address_but_keeps_global_ones(
    monkeypatch,
):
    scoped = ResolvedAddress(
        family=socket.AF_INET6,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=("fe80::1", 0, 0, 1),
    )
    global_address = ResolvedAddress(
        family=socket.AF_INET6,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=("2001:db8::1", 0, 0, 0),
    )
    monkeypatch.setattr(
        host_resolver,
        "_lookup_sync",
        lambda hostname, family: (scoped, global_address),
    )
    resolver = HostnameResolver()

    records = await resolver.resolve("multi6.dc1.local", 8001, family=socket.AF_INET6)

    assert records == [
        {
            "hostname": "multi6.dc1.local",
            "host": "2001:db8::1",
            "port": 8001,
            "family": socket.AF_INET6,
            "proto": socket.IPPROTO_TCP,
            "flags": 0,
        }
    ]
    # The shared cache keeps the scoped address for the probe path.
    assert host_resolver._cache[("multi6.dc1.local", socket.AF_INET6)][1] == (
        scoped,
        global_address,
    )
    direct = await resolve_host("multi6.dc1.local", 8002, family=socket.AF_INET6)
    assert [address.sockaddr for address in direct] == [
        ("fe80::1", 8002, 0, 1),
        ("2001:db8::1", 8002, 0, 0),
    ]


@pytest.mark.anyio
async def test_hostname_resolver_raises_oserror_for_failed_lookup(monkeypatch):
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        if hostname == "missing.dc1.local":
            return
        raise RuntimeError("resolver exploded")

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    resolver = HostnameResolver()

    with pytest.raises(OSError) as exc_info:
        await resolver.resolve("missing.dc1.local", 8001)
    assert str(exc_info.value) == "Name or service not known: missing.dc1.local"
    assert exc_info.value.strerror == "Name or service not known: missing.dc1.local"
    assert exc_info.value.errno is None

    with pytest.raises(OSError) as exc_info:
        await resolver.resolve("boom.dc1.local", 8001)
    assert str(exc_info.value) == "Name or service not known: boom.dc1.local"
    assert exc_info.value.strerror == "Name or service not known: boom.dc1.local"
    assert exc_info.value.errno is None

    assert calls == [
        ("missing.dc1.local", socket.AF_INET),
        ("boom.dc1.local", socket.AF_INET),
    ]


@pytest.mark.anyio
async def test_hostname_resolver_forwards_family_and_shares_cache(monkeypatch):
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        if family == socket.AF_INET6:
            return (
                ResolvedAddress(
                    family=socket.AF_INET6,
                    socktype=socket.SOCK_STREAM,
                    proto=socket.IPPROTO_TCP,
                    sockaddr=("2001:db8::1", 0, 0, 0),
                ),
            )
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    resolver = HostnameResolver()

    records = await resolver.resolve("gpu.dc1.local", 8001, family=socket.AF_INET6)
    direct = await resolve_host("gpu.dc1.local", 8002, family=socket.AF_INET6)

    assert calls == [("gpu.dc1.local", socket.AF_INET6)]
    assert type(calls[0][1]) is int
    assert records == [
        {
            "hostname": "gpu.dc1.local",
            "host": "2001:db8::1",
            "port": 8001,
            "family": socket.AF_INET6,
            "proto": socket.IPPROTO_TCP,
            "flags": 0,
        }
    ]
    assert direct[0].sockaddr == ("2001:db8::1", 8002, 0, 0)
    assert host_resolver._cache[("gpu.dc1.local", socket.AF_INET6)][1] == (
        ResolvedAddress(
            family=socket.AF_INET6,
            socktype=socket.SOCK_STREAM,
            proto=socket.IPPROTO_TCP,
            sockaddr=("2001:db8::1", 0, 0, 0),
        ),
    )

    default_records = await resolver.resolve("gpu.dc1.local", 8003, family=0)
    direct_default = await resolve_host("gpu.dc1.local", 8004)

    assert calls == [("gpu.dc1.local", socket.AF_INET6), ("gpu.dc1.local", 0)]
    assert default_records[0]["host"] == "10.0.0.7"
    assert default_records[0]["port"] == 8003
    assert direct_default[0].sockaddr == ("10.0.0.7", 8004)


@pytest.mark.anyio
async def test_hostname_resolver_close_is_noop(monkeypatch):
    calls = []

    def lookup(hostname, family):
        calls.append((hostname, family))
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    resolver = HostnameResolver()
    executor = host_resolver._get_executor()

    records = await resolver.resolve("gpu.dc1.local", 8001)
    key = ("gpu.dc1.local", socket.AF_INET)
    cached = host_resolver._cache[key]

    assert await resolver.close() is None
    assert host_resolver._get_executor() is executor
    assert host_resolver._cache[key] is cached

    again = await resolver.resolve("gpu.dc1.local", 8002)
    assert await resolver.close() is None
    assert host_resolver._get_executor() is executor
    assert host_resolver._cache[key] is cached

    assert calls == [("gpu.dc1.local", socket.AF_INET)]
    assert records[0]["host"] == "10.0.0.7"
    assert records[0]["port"] == 8001
    assert again[0]["port"] == 8002


def test_lookup_sync_calls_getaddrinfo_and_dedupes_preserving_order(monkeypatch):
    calls = []

    def fake_getaddrinfo(host, port, *, family=0, type=0):
        calls.append((host, port, family, type))
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("10.0.0.7", 0),
            ),
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("10.0.0.7", 0),
            ),
            (
                socket.AF_INET6,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("fe80::1", 0, 0, 1),
            ),
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("10.0.0.8", 0),
            ),
        ]

    monkeypatch.setattr(host_resolver.socket, "getaddrinfo", fake_getaddrinfo)

    addresses = host_resolver._lookup_sync("gpu.dc1.local", 0)

    assert addresses is not None
    assert isinstance(addresses, tuple)
    assert calls == [("gpu.dc1.local", 0, 0, socket.SOCK_STREAM)]
    assert [(address.family, address.host) for address in addresses] == [
        (socket.AF_INET, "10.0.0.7"),
        (socket.AF_INET6, "fe80::1"),
        (socket.AF_INET, "10.0.0.8"),
    ]
    assert [address.sockaddr for address in addresses] == [
        ("10.0.0.7", 0),
        ("fe80::1", 0, 0, 1),
        ("10.0.0.8", 0),
    ]
    assert all(address.socktype == socket.SOCK_STREAM for address in addresses)
    assert all(address.proto == socket.IPPROTO_TCP for address in addresses)


@pytest.mark.parametrize(
    "error",
    [
        socket.gaierror(-2, "Name or service not known"),
        OSError("resolver failure"),
    ],
)
def test_lookup_sync_returns_none_on_os_error(monkeypatch, error):
    def fake_getaddrinfo(*args, **kwargs):
        raise error

    monkeypatch.setattr(host_resolver.socket, "getaddrinfo", fake_getaddrinfo)

    assert host_resolver._lookup_sync("missing.dc1.local", 0) is None


def test_lookup_sync_returns_none_for_empty_getaddrinfo_result(monkeypatch):
    monkeypatch.setattr(host_resolver.socket, "getaddrinfo", lambda *a, **k: [])

    assert host_resolver._lookup_sync("gpu.dc1.local", 0) is None


def test_lookup_sync_forwards_family_to_getaddrinfo(monkeypatch):
    calls = []

    def fake_getaddrinfo(host, port, *, family=0, type=0):
        calls.append((host, port, family, type))
        return []

    monkeypatch.setattr(host_resolver.socket, "getaddrinfo", fake_getaddrinfo)

    assert host_resolver._lookup_sync("gpu.dc1.local", socket.AF_INET6) is None
    assert calls == [("gpu.dc1.local", 0, socket.AF_INET6, socket.SOCK_STREAM)]


def test_lookup_sync_preserves_same_address_with_different_scope_ids(monkeypatch):
    infos = [
        (
            socket.AF_INET6,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
            "",
            ("fe80::1", 0, 0, 1),
        ),
        (
            socket.AF_INET6,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
            "",
            ("fe80::1", 0, 0, 2),
        ),
    ]
    monkeypatch.setattr(
        host_resolver.socket, "getaddrinfo", lambda *args, **kwargs: infos
    )

    addresses = host_resolver._lookup_sync("scoped.dc1.local", 0)

    assert addresses is not None
    assert [address.sockaddr for address in addresses] == [
        ("fe80::1", 0, 0, 1),
        ("fe80::1", 0, 0, 2),
    ]


def test_get_lane_executors_are_separate_and_bounded(monkeypatch):
    monkeypatch.setattr(host_resolver, "_executor", None)
    monkeypatch.setattr(host_resolver, "_reserve_executor", None)
    monkeypatch.setattr(host_resolver, "_http_executor", None)

    primary = host_resolver._get_executor()
    reserve = host_resolver._get_reserve_executor()
    http = host_resolver._get_http_executor()
    try:
        assert primary is not reserve
        assert primary is not http
        assert reserve is not http
        assert primary._max_workers == host_resolver._EXECUTOR_WORKERS
        assert reserve._max_workers == host_resolver._RESERVED_PROBE_WORKERS
        assert http._max_workers == host_resolver._HTTP_EXECUTOR_WORKERS
        assert primary._thread_name_prefix == "solar-host-dns"
        assert reserve._thread_name_prefix == "solar-host-dns-reserve"
        assert http._thread_name_prefix == "solar-host-dns-http"
    finally:
        host_resolver.shutdown_host_resolver()


@pytest.mark.anyio
async def test_healthy_lookup_completes_when_base_probe_workers_are_blocked(
    monkeypatch,
):
    release = threading.Event()
    started: list[str] = []
    started_lock = threading.Lock()
    healthy_threads: list[str] = []
    slow_count = host_resolver._EXECUTOR_WORKERS + 1

    def lookup(hostname, family):
        if hostname.startswith("slow-"):
            with started_lock:
                started.append(hostname)
            release.wait(timeout=10.0)
            return None
        healthy_threads.append(threading.current_thread().name)
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    tasks = [
        asyncio.create_task(resolve_host(f"slow-{i}.dc1.local", 8001))
        for i in range(slow_count)
    ]
    try:
        for _ in range(500):
            with started_lock:
                if len(started) == slow_count:
                    break
            await asyncio.sleep(0.01)
        with started_lock:
            assert len(started) == slow_count

        result = await asyncio.wait_for(
            resolve_host("healthy.dc1.local", 8001), timeout=2.0
        )

        assert result[0].sockaddr == ("10.0.0.7", 8001)
        assert healthy_threads
        assert healthy_threads[0].startswith("solar-host-dns")
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        for _ in range(200):
            if host_resolver._probe_primary_active == 0:
                break
            await asyncio.sleep(0.01)
        assert host_resolver._probe_primary_active == 0
        await _wait_for_inflight_cleanup()


@pytest.mark.anyio
async def test_hostname_resolver_raises_busy_instead_of_dns_failure_when_lane_full(
    monkeypatch,
):
    monkeypatch.setattr(
        host_resolver, "_http_active", host_resolver._HTTP_EXECUTOR_WORKERS
    )
    resolver = HostnameResolver()

    with pytest.raises(HostResolverBusyError) as exc_info:
        await resolver.resolve("gpu.dc1.local", 8001)

    assert isinstance(exc_info.value, OSError)
    assert exc_info.value.errno is None
    assert exc_info.value.strerror == str(exc_info.value)
    assert "gpu.dc1.local" in str(exc_info.value)
    assert "Name or service not known" not in str(exc_info.value)
    assert ("gpu.dc1.local", socket.AF_INET) not in host_resolver._cache


@pytest.mark.anyio
async def test_resolve_host_raises_busy_only_when_asked(monkeypatch):
    monkeypatch.setattr(
        host_resolver, "_http_active", host_resolver._HTTP_EXECUTOR_WORKERS
    )

    # The probe/default contract is unchanged: a skipped lookup is an empty
    # result and never a cached negative answer.
    assert await resolve_host("gpu.dc1.local", 8001, lane="http") == []
    assert ("gpu.dc1.local", 0) not in host_resolver._cache

    with pytest.raises(HostResolverBusyError):
        await resolve_host("gpu.dc1.local", 8001, lane="http", raise_on_busy=True)
    assert ("gpu.dc1.local", 0) not in host_resolver._cache


@pytest.mark.anyio
async def test_hostname_resolver_uses_http_lane(monkeypatch):
    calls = []

    async def spy_resolve(
        hostname, port, *, family=0, lane="probe", raise_on_busy=False
    ):
        calls.append((hostname, port, family, lane, raise_on_busy))
        return [_address("10.0.0.7", port)]

    monkeypatch.setattr(host_resolver, "resolve_host", spy_resolve)
    resolver = HostnameResolver()

    records = await resolver.resolve("gpu.dc1.local", 8001, family=socket.AF_INET6)

    assert calls == [("gpu.dc1.local", 8001, socket.AF_INET6, "http", True)]
    assert records[0]["host"] == "10.0.0.7"


@pytest.mark.anyio
async def test_http_lane_uses_http_executor(monkeypatch):
    calls = []

    class FakeExecutor:
        def submit(self, fn, *args):
            calls.append((fn, args))
            future = concurrent.futures.Future()
            future.set_result(fn(*args))
            return future

    def fail_probe_executor():
        raise AssertionError("HTTP lane must not use the probe executor")

    monkeypatch.setattr(host_resolver, "_get_executor", fail_probe_executor)
    monkeypatch.setattr(host_resolver, "_get_http_executor", lambda: FakeExecutor())
    monkeypatch.setattr(
        host_resolver,
        "_lookup_sync",
        lambda hostname, family: (_address("10.0.0.7"),),
    )

    result = await resolve_host("gpu.dc1.local", 8001, lane="http")

    assert result[0].sockaddr == ("10.0.0.7", 8001)
    assert calls and calls[0][1] == ("gpu.dc1.local", 0)


@pytest.mark.anyio
async def test_run_lookup_skips_cache_when_not_inflight_owner(monkeypatch):
    monkeypatch.setattr(
        host_resolver,
        "_lookup_sync",
        lambda hostname, family: (_address("10.0.0.7"),),
    )
    key = ("gpu.dc1.local", 0, "probe")
    other = asyncio.create_task(asyncio.sleep(10))
    host_resolver._inflight[key] = other
    try:
        result = await asyncio.wait_for(
            host_resolver._run_lookup(key, "gpu.dc1.local", 0),
            timeout=2.0,
        )
        assert result is not None
        assert key not in host_resolver._cache
    finally:
        other.cancel()
        await asyncio.gather(other, return_exceptions=True)
        host_resolver._inflight.pop(key, None)


@pytest.mark.anyio
async def test_http_lane_does_not_join_inflight_probe_lookup(monkeypatch):
    probe_release = threading.Event()
    calls: list[tuple[str, int, str]] = []

    def lookup(hostname, family):
        thread_name = threading.current_thread().name
        calls.append((hostname, family, thread_name))
        if thread_name.startswith("solar-host-dns-http"):
            return (_address("10.0.0.8"),)
        assert probe_release.wait(timeout=5)
        return (_address("10.0.0.7"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    probe = asyncio.create_task(resolve_host("gpu.dc1.local", 8001))
    try:
        for _ in range(500):
            if calls:
                break
            await asyncio.sleep(0.01)
        assert len(calls) == 1

        http_result = await asyncio.wait_for(
            resolve_host("gpu.dc1.local", 8002, lane="http"), timeout=2.0
        )

        assert http_result[0].sockaddr == ("10.0.0.8", 8002)
        assert len(calls) == 2
        assert calls[1][2].startswith("solar-host-dns-http")
        probe_release.set()
        probe_result = await probe
        await _wait_for_inflight_cleanup()

        assert probe_result[0].sockaddr == ("10.0.0.7", 8001)
        assert host_resolver._inflight == {}
    finally:
        probe_release.set()
        await _finish_test_tasks(probe)


@pytest.mark.anyio
async def test_resolve_host_fails_fast_when_probe_lanes_are_saturated(monkeypatch):
    release = threading.Event()
    started: list[str] = []
    started_lock = threading.Lock()
    capacity = host_resolver._EXECUTOR_WORKERS + host_resolver._RESERVED_PROBE_WORKERS

    def lookup(hostname, family):
        with started_lock:
            started.append(hostname)
        release.wait(timeout=10.0)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    tasks = [
        asyncio.create_task(resolve_host(f"slow-{index}.dc1.local", 8001))
        for index in range(capacity)
    ]
    try:
        for _ in range(500):
            with started_lock:
                if len(started) == capacity:
                    break
            await asyncio.sleep(0.01)
        with started_lock:
            assert len(started) == capacity

        result = await asyncio.wait_for(
            resolve_host("healthy.dc1.local", 8001), timeout=1.0
        )

        assert result == []
        assert "healthy.dc1.local" not in started
        assert ("healthy.dc1.local", 0) not in host_resolver._cache
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        for _ in range(200):
            if (
                host_resolver._probe_primary_active == 0
                and getattr(host_resolver, "_probe_reserve_active", 0) == 0
            ):
                break
            await asyncio.sleep(0.01)
        assert host_resolver._probe_primary_active == 0
        assert getattr(host_resolver, "_probe_reserve_active", 0) == 0
        await _wait_for_inflight_cleanup()

    after = await resolve_host("healthy.dc1.local", 8001)
    assert after == []
    assert "healthy.dc1.local" in started


@pytest.mark.anyio
async def test_resolve_host_fails_fast_when_http_lane_is_saturated(monkeypatch):
    release = threading.Event()
    started: list[str] = []
    started_lock = threading.Lock()
    capacity = host_resolver._HTTP_EXECUTOR_WORKERS

    def lookup(hostname, family):
        with started_lock:
            started.append(hostname)
        release.wait(timeout=10.0)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    tasks = [
        asyncio.create_task(resolve_host(f"slow-{index}.dc1.local", 8001, lane="http"))
        for index in range(capacity)
    ]
    try:
        for _ in range(500):
            with started_lock:
                if len(started) == capacity:
                    break
            await asyncio.sleep(0.01)
        with started_lock:
            assert len(started) == capacity

        result = await asyncio.wait_for(
            resolve_host("healthy.dc1.local", 8001, lane="http"), timeout=1.0
        )

        assert result == []
        assert "healthy.dc1.local" not in started
        assert ("healthy.dc1.local", 0) not in host_resolver._cache
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        for _ in range(200):
            if getattr(host_resolver, "_http_active", 0) == 0:
                break
            await asyncio.sleep(0.01)
        assert getattr(host_resolver, "_http_active", 0) == 0
        await _wait_for_inflight_cleanup()

    after = await resolve_host("healthy.dc1.local", 8001, lane="http")
    assert after == []
    assert "healthy.dc1.local" in started


def test_submit_lookup_logs_debug_when_probe_lanes_are_saturated(monkeypatch, caplog):
    monkeypatch.setattr(
        host_resolver, "_probe_primary_active", host_resolver._EXECUTOR_WORKERS
    )
    monkeypatch.setattr(
        host_resolver, "_probe_reserve_active", host_resolver._RESERVED_PROBE_WORKERS
    )

    with caplog.at_level(logging.DEBUG, logger="app.services.host_resolver"):
        assert host_resolver._submit_lookup("probe", "gpu.dc1.local", 0) is None

    records = [
        record
        for record in caplog.records
        if record.name == "app.services.host_resolver"
        and record.levelno == logging.DEBUG
    ]
    assert len(records) == 1
    message = records[0].getMessage()
    assert "saturated" in message
    assert "gpu.dc1.local" in message


def test_submit_lookup_logs_debug_when_http_lane_is_saturated(monkeypatch, caplog):
    monkeypatch.setattr(
        host_resolver, "_http_active", host_resolver._HTTP_EXECUTOR_WORKERS
    )

    with caplog.at_level(logging.DEBUG, logger="app.services.host_resolver"):
        assert host_resolver._submit_lookup("http", "gpu.dc1.local", 0) is None

    records = [
        record
        for record in caplog.records
        if record.name == "app.services.host_resolver"
        and record.levelno == logging.DEBUG
    ]
    assert len(records) == 1
    message = records[0].getMessage()
    assert "saturated" in message
    assert "gpu.dc1.local" in message


def test_submit_lookup_leaves_no_primary_slot_charge_when_executor_acquisition_fails(
    monkeypatch,
):
    def fail_executor():
        raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr(host_resolver, "_get_executor", fail_executor)
    monkeypatch.setattr(host_resolver, "_probe_primary_active", 0)

    with pytest.raises(RuntimeError):
        host_resolver._submit_lookup("probe", "gpu.dc1.local", 0)

    assert host_resolver._probe_primary_active == 0


def test_submit_lookup_leaves_no_reserve_slot_charge_when_executor_acquisition_fails(
    monkeypatch,
):
    def fail_reserve_executor():
        raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr(host_resolver, "_get_executor", lambda: object())
    monkeypatch.setattr(host_resolver, "_get_reserve_executor", fail_reserve_executor)
    monkeypatch.setattr(
        host_resolver, "_probe_primary_active", host_resolver._EXECUTOR_WORKERS
    )
    monkeypatch.setattr(host_resolver, "_probe_reserve_active", 0)

    with pytest.raises(RuntimeError):
        host_resolver._submit_lookup("probe", "gpu.dc1.local", 0)

    assert host_resolver._probe_primary_active == host_resolver._EXECUTOR_WORKERS
    assert host_resolver._probe_reserve_active == 0


def test_submit_lookup_leaves_no_http_slot_charge_when_executor_acquisition_fails(
    monkeypatch,
):
    def fail_http_executor():
        raise RuntimeError("cannot schedule new futures after shutdown")

    monkeypatch.setattr(host_resolver, "_get_http_executor", fail_http_executor)
    monkeypatch.setattr(host_resolver, "_http_active", 0)

    with pytest.raises(RuntimeError):
        host_resolver._submit_lookup("http", "gpu.dc1.local", 0)

    assert host_resolver._http_active == 0


@pytest.mark.anyio
async def test_probe_lanes_admit_concurrent_lookups_up_to_capacity(monkeypatch):
    # _probe_all_instances_once sizes its probe-pass semaphore from
    # host_resolver.probe_lane_capacity(), which bounds concurrent probe awaits
    # to that width, and both probe lanes together admit the same number of
    # simultaneous lookups. Timed-out shielded lookups keep holding their lane
    # slots, so a pass over more than probe_lane_capacity() distinct slow
    # hostnames can still reach the fail-fast busy path.
    probe_pass_width = host_resolver.probe_lane_capacity()
    release = threading.Event()
    started: list[str] = []
    started_lock = threading.Lock()

    def lookup(hostname, family):
        with started_lock:
            started.append(hostname)
        release.wait(timeout=10.0)

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    tasks = [
        asyncio.create_task(resolve_host(f"slow-{index}.dc1.local", 8001))
        for index in range(probe_pass_width)
    ]
    try:
        for _ in range(200):
            with started_lock:
                if len(started) == probe_pass_width:
                    break
            await asyncio.sleep(0.01)
        with started_lock:
            assert len(started) == probe_pass_width
        assert (
            host_resolver._probe_primary_active + host_resolver._probe_reserve_active
            == probe_pass_width
        )
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        for _ in range(200):
            if (
                host_resolver._probe_primary_active == 0
                and host_resolver._probe_reserve_active == 0
            ):
                break
            await asyncio.sleep(0.01)
        assert host_resolver._probe_primary_active == 0
        assert host_resolver._probe_reserve_active == 0
        await _wait_for_inflight_cleanup()


@pytest.mark.anyio
async def test_shutdown_host_resolver_drops_probe_lane_slot_charges(monkeypatch):
    capacity = host_resolver._EXECUTOR_WORKERS + host_resolver._RESERVED_PROBE_WORKERS
    old_release = threading.Event()
    fresh_release = threading.Event()
    started: list[str] = []
    started_lock = threading.Lock()

    def lookup(hostname, family):
        if hostname.startswith("fresh."):
            fresh_release.wait(timeout=10.0)
            return (_address("10.0.0.7"),)
        with started_lock:
            started.append(hostname)
        old_release.wait(timeout=10.0)
        return None

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    old_tasks = [
        asyncio.create_task(resolve_host(f"slow-{index}.dc1.local", 8001))
        for index in range(capacity)
    ]
    fresh_task: asyncio.Task | None = None
    try:
        for _ in range(500):
            with started_lock:
                if len(started) == capacity:
                    break
            await asyncio.sleep(0.01)
        with started_lock:
            assert len(started) == capacity
        assert host_resolver._probe_primary_active == host_resolver._EXECUTOR_WORKERS
        assert (
            host_resolver._probe_reserve_active == host_resolver._RESERVED_PROBE_WORKERS
        )

        host_resolver.shutdown_host_resolver()

        assert host_resolver._probe_primary_active == 0
        assert host_resolver._probe_reserve_active == 0

        # A lookup arriving right after shutdown must run on the fresh lanes
        # instead of failing fast as busy against the discarded executors'
        # charges.
        fresh_task = asyncio.create_task(resolve_host("fresh.dc1.local", 8001))
        for _ in range(500):
            if host_resolver._probe_primary_active == 1:
                break
            await asyncio.sleep(0.01)
        assert host_resolver._probe_primary_active == 1

        # Late done-callbacks from the lookups on the discarded executors must
        # not decrement the fresh lane's charge.
        old_release.set()
        await asyncio.gather(*old_tasks)
        assert host_resolver._probe_primary_active == 1
        assert host_resolver._probe_reserve_active == 0

        fresh_release.set()
        fresh_result = await asyncio.wait_for(fresh_task, timeout=2.0)
        assert fresh_result[0].sockaddr == ("10.0.0.7", 8001)
        assert host_resolver._probe_primary_active == 0
    finally:
        old_release.set()
        fresh_release.set()
        if fresh_task is not None:
            await _finish_test_tasks(fresh_task)
        await _finish_test_tasks(*old_tasks)


@pytest.mark.anyio
async def test_shutdown_host_resolver_drops_http_lane_slot_charges(monkeypatch):
    capacity = host_resolver._HTTP_EXECUTOR_WORKERS
    old_release = threading.Event()
    fresh_release = threading.Event()
    started: list[str] = []
    started_lock = threading.Lock()

    def lookup(hostname, family):
        if hostname.startswith("fresh."):
            fresh_release.wait(timeout=10.0)
            return (_address("10.0.0.7"),)
        with started_lock:
            started.append(hostname)
        old_release.wait(timeout=10.0)
        return None

    monkeypatch.setattr(host_resolver, "_lookup_sync", lookup)
    old_tasks = [
        asyncio.create_task(resolve_host(f"slow-{index}.dc1.local", 8001, lane="http"))
        for index in range(capacity)
    ]
    fresh_task: asyncio.Task | None = None
    try:
        for _ in range(500):
            with started_lock:
                if len(started) == capacity:
                    break
            await asyncio.sleep(0.01)
        with started_lock:
            assert len(started) == capacity
        assert host_resolver._http_active == capacity

        host_resolver.shutdown_host_resolver()

        assert host_resolver._http_active == 0

        # A lookup arriving right after shutdown must run on the fresh lane
        # instead of failing fast as busy against the discarded executor's
        # charges.
        fresh_task = asyncio.create_task(
            resolve_host("fresh.dc1.local", 8001, lane="http")
        )
        for _ in range(500):
            if host_resolver._http_active == 1:
                break
            await asyncio.sleep(0.01)
        assert host_resolver._http_active == 1

        # Late done-callbacks from the lookups on the discarded executor must
        # not decrement the fresh lane's charge.
        old_release.set()
        await asyncio.gather(*old_tasks)
        assert host_resolver._http_active == 1

        fresh_release.set()
        fresh_result = await asyncio.wait_for(fresh_task, timeout=2.0)
        assert fresh_result[0].sockaddr == ("10.0.0.7", 8001)
        assert host_resolver._http_active == 0
    finally:
        old_release.set()
        fresh_release.set()
        if fresh_task is not None:
            await _finish_test_tasks(fresh_task)
        await _finish_test_tasks(*old_tasks)
