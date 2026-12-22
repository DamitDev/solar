import socket
import threading

import pytest

from app.services import host_resolver
from app.services.host_resolver import ResolvedAddress, resolve_host


def _address(ip: str, port: int = 0) -> ResolvedAddress:
    return ResolvedAddress(
        family=socket.AF_INET,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=(ip, port),
    )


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

    assert lookup_calls == [("fe80::1%eth0", 0)]
    assert result[0].sockaddr == ("fe80::1", 8001, 0, 1)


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
