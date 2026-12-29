import asyncio
import errno
import socket
import time
from contextlib import asynccontextmanager, suppress
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from app import gateway
from app.config import Settings, settings
from app.models import Host, HostStatus, RegistryEntry
from app.services import host_resolver
from app.services.host_resolver import HostnameResolver, ResolvedAddress


def _address(ip: str, port: int = 0) -> ResolvedAddress:
    return ResolvedAddress(
        family=socket.AF_INET,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=(ip, port),
    )


@pytest.fixture(autouse=True)
def _reset_host_resolver_cache():
    host_resolver.reset_host_resolver_cache()
    yield
    host_resolver.reset_host_resolver_cache()


@asynccontextmanager
async def _instances_server(instances):
    async def handle_instances(request):
        return web.json_response(instances)

    app = web.Application()
    app.router.add_get("/instances", handle_instances)
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        yield server.port
    finally:
        await server.close()


@asynccontextmanager
async def _reconnect_server():
    async def handle_reconnect(request):
        return web.json_response({"status": "ok"})

    app = web.Application()
    app.router.add_post("/reconnect", handle_reconnect)
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        yield server.port
    finally:
        await server.close()


@asynccontextmanager
async def _fanout_server():
    async def handle_models(request):
        return web.json_response(
            {
                "models": [
                    {
                        "name": "model-fanout",
                        "model": "model-fanout",
                        "details": {"format": "gguf"},
                    }
                ],
                "data": [
                    {
                        "id": "model-fanout",
                        "object": "model",
                        "meta": {"n_ctx_train": 262144},
                        "details": {"format": "gguf"},
                    }
                ],
            }
        )

    async def handle_instance(request):
        return web.json_response(
            {
                "id": "inst-fanout",
                "config": {"backend_type": "llamacpp", "ctx_size": 40960},
            }
        )

    app = web.Application()
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/instances/{instance_id}", handle_instance)
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        yield server.port
    finally:
        await server.close()


@asynccontextmanager
async def _last_generation_server():
    async def handle_last_generation(request):
        return web.json_response(
            {
                "prompt_tokens": 12,
                "generated_tokens": 7,
                "cached_tokens": 5,
            }
        )

    app = web.Application()
    app.router.add_get(
        "/instances/{instance_id}/last-generation", handle_last_generation
    )
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        yield server.port
    finally:
        await server.close()


def _patch_refresh(monkeypatch, host, *, cached_instances=None, previous_registry=None):
    from app.socketio_app import host_handlers

    get_host_instances = AsyncMock(return_value=cached_instances or [])
    set_host_instances = AsyncMock()
    update_host_status = AsyncMock()
    set_registry = AsyncMock()
    monkeypatch.setattr(
        gateway.host_db, "get_all_hosts", AsyncMock(return_value=[host])
    )
    monkeypatch.setattr(gateway.host_db, "update_host_status", update_host_status)
    monkeypatch.setattr(
        gateway.host_store, "get_disconnect_time", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(gateway.host_store, "set_host_instances", set_host_instances)
    monkeypatch.setattr(
        gateway.registry_store,
        "get_registry",
        AsyncMock(return_value=previous_registry),
    )
    monkeypatch.setattr(gateway.registry_store, "set_registry", set_registry)
    monkeypatch.setattr(
        host_handlers, "is_host_connected", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(host_handlers, "get_host_instances", get_host_instances)
    return {
        "get_host_instances": get_host_instances,
        "set_host_instances": set_host_instances,
        "update_host_status": update_host_status,
        "set_registry": set_registry,
    }


class _Writer:
    def __init__(self, *, wait_error=None, wait_forever=False):
        self.closed = False
        self.waited = False
        self._wait_error = wait_error
        self._wait_forever = wait_forever

    def close(self):
        self.closed = True

    async def wait_closed(self):
        self.waited = True
        if self._wait_forever:
            await asyncio.Event().wait()
        if self._wait_error is not None:
            raise self._wait_error


@pytest.mark.anyio
async def test_tcp_connect_ok_connects_to_resolved_numeric_address(monkeypatch):
    resolve_calls = []

    async def fake_resolve(hostname, port):
        resolve_calls.append((hostname, port))
        return [_address("10.0.0.7", port)]

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    writer = _Writer()
    open_calls = []

    async def fake_open(host, port):
        open_calls.append((host, port))
        return None, writer

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)

    assert await gateway.OpenAIGateway()._tcp_connect_ok("http://gpu.dc1.local:8001")

    assert resolve_calls == [("gpu.dc1.local", 8001)]
    assert open_calls == [("10.0.0.7", 8001)]
    assert writer.closed is True
    assert writer.waited is True


@pytest.mark.anyio
async def test_tcp_connect_ok_preserves_scoped_ipv6_zone(monkeypatch):
    scoped_addresses = []

    async def fake_resolve(hostname, port):
        return [
            ResolvedAddress(
                family=socket.AF_INET6,
                socktype=socket.SOCK_STREAM,
                proto=socket.IPPROTO_TCP,
                sockaddr=("fe80::1", port, 0, 1),
            )
        ]

    async def fake_scoped_connect(address, timeout):
        scoped_addresses.append((address.sockaddr, timeout))
        return True

    async def fail_open(*args, **kwargs):
        raise AssertionError("scoped IPv6 must not go through open_connection")

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    monkeypatch.setattr(gateway, "_connect_scoped_address", fake_scoped_connect)
    monkeypatch.setattr(gateway.asyncio, "open_connection", fail_open)

    assert await gateway.OpenAIGateway()._tcp_connect_ok("http://[fe80::1%lo]:8001")

    assert len(scoped_addresses) == 1
    assert scoped_addresses[0][0] == ("fe80::1", 8001, 0, 1)
    assert scoped_addresses[0][1] > 0


@pytest.mark.anyio
async def test_connect_scoped_address_uses_resolved_sockaddr(monkeypatch):
    connect_calls = []
    closed = []
    blocking = []
    writers = []

    class FakeSocket:
        def setblocking(self, flag):
            blocking.append(flag)

        def connect(self, sockaddr):
            connect_calls.append(sockaddr)
            raise BlockingIOError(errno.EINPROGRESS, "connect in progress")

        def getsockopt(self, level, optname):
            assert (level, optname) == (socket.SOL_SOCKET, socket.SO_ERROR)
            return 0

        def fileno(self):
            return 7

        def close(self):
            closed.append(True)

    class FakeLoop:
        async def sock_connect(self, sock, sockaddr):
            raise AssertionError(
                "scoped connect must not use loop.sock_connect: uvloop "
                "re-resolves address[:2] and drops the scope id"
            )

        def add_writer(self, fd, callback):
            writers.append(("add", fd))
            callback()

        def remove_writer(self, fd):
            writers.append(("remove", fd))

    fake_socket = FakeSocket()
    monkeypatch.setattr(
        gateway.socket, "socket", lambda family, socktype, proto: fake_socket
    )
    monkeypatch.setattr(gateway.asyncio, "get_running_loop", lambda: FakeLoop())
    address = ResolvedAddress(
        family=socket.AF_INET6,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=("fe80::1", 8001, 0, 1),
    )

    assert await gateway._connect_scoped_address(address, 0.5) is True

    assert connect_calls == [("fe80::1", 8001, 0, 1)]
    assert blocking == [False]
    assert writers == [("add", 7), ("remove", 7)]
    assert closed == [True]


@pytest.mark.anyio
async def test_connect_scoped_address_returns_false_when_socket_error_is_set(
    monkeypatch,
):
    closed = []

    class FakeSocket:
        def setblocking(self, flag):
            pass

        def connect(self, sockaddr):
            raise BlockingIOError(errno.EINPROGRESS, "connect in progress")

        def getsockopt(self, level, optname):
            assert (level, optname) == (socket.SOL_SOCKET, socket.SO_ERROR)
            return errno.ECONNREFUSED

        def fileno(self):
            return 7

        def close(self):
            closed.append(True)

    class FakeLoop:
        def add_writer(self, fd, callback):
            callback()

        def remove_writer(self, fd):
            pass

    fake_socket = FakeSocket()
    monkeypatch.setattr(
        gateway.socket, "socket", lambda family, socktype, proto: fake_socket
    )
    monkeypatch.setattr(gateway.asyncio, "get_running_loop", lambda: FakeLoop())
    address = ResolvedAddress(
        family=socket.AF_INET6,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=("fe80::1", 8001, 0, 1),
    )

    assert await gateway._connect_scoped_address(address, 0.5) is False
    assert closed == [True]


@pytest.mark.anyio
async def test_connect_scoped_address_returns_false_on_timeout(monkeypatch):
    closed = []
    removed = []

    class FakeSocket:
        def setblocking(self, flag):
            pass

        def connect(self, sockaddr):
            raise BlockingIOError(errno.EINPROGRESS, "connect in progress")

        def getsockopt(self, level, optname):
            raise AssertionError("timed-out connect must not read SO_ERROR")

        def fileno(self):
            return 7

        def close(self):
            closed.append(True)

    class FakeLoop:
        def add_writer(self, fd, callback):
            pass

        def remove_writer(self, fd):
            removed.append(fd)

    fake_socket = FakeSocket()
    monkeypatch.setattr(
        gateway.socket, "socket", lambda family, socktype, proto: fake_socket
    )
    monkeypatch.setattr(gateway.asyncio, "get_running_loop", lambda: FakeLoop())
    address = ResolvedAddress(
        family=socket.AF_INET6,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=("fe80::1", 8001, 0, 1),
    )

    assert await gateway._connect_scoped_address(address, 0.01) is False
    assert removed == [7]
    assert closed == [True]


@pytest.mark.anyio
async def test_connect_scoped_address_returns_false_on_error(monkeypatch):
    closed = []

    class FakeSocket:
        def setblocking(self, flag):
            pass

        def connect(self, sockaddr):
            raise ConnectionRefusedError("connection refused")

        def close(self):
            closed.append(True)

    fake_socket = FakeSocket()
    monkeypatch.setattr(
        gateway.socket, "socket", lambda family, socktype, proto: fake_socket
    )
    address = ResolvedAddress(
        family=socket.AF_INET6,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=("fe80::1", 8001, 0, 1),
    )

    assert await gateway._connect_scoped_address(address, 0.5) is False
    assert closed == [True]


@pytest.mark.anyio
async def test_tcp_connect_ok_returns_false_without_connecting_on_dns_failure(
    monkeypatch,
):
    resolve_calls = []

    async def fake_resolve(hostname, port):
        resolve_calls.append((hostname, port))
        if hostname == "empty.dc1.local":
            return []
        raise OSError("resolver failed")

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    open_calls = []

    async def fake_open(host, port):
        open_calls.append((host, port))
        return None, _Writer()

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)
    gw = gateway.OpenAIGateway()

    assert await gw._tcp_connect_ok("http://empty.dc1.local:8001") is False
    assert await gw._tcp_connect_ok("http://boom.dc1.local:8002") is False

    assert resolve_calls == [
        ("empty.dc1.local", 8001),
        ("boom.dc1.local", 8002),
    ]
    assert open_calls == []


@pytest.mark.anyio
async def test_tcp_connect_ok_returns_false_on_resolver_timeout(monkeypatch):
    monkeypatch.setattr(settings, "health_check_interval_s", 0.05)

    async def slow_resolve(hostname, port):
        await asyncio.Event().wait()

    monkeypatch.setattr(gateway, "resolve_host", slow_resolve)
    open_calls = []

    async def fake_open(host, port):
        open_calls.append((host, port))
        return None, _Writer()

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)

    assert (
        await gateway.OpenAIGateway()._tcp_connect_ok("http://slow.dc1.local:8001")
        is False
    )
    assert open_calls == []


@pytest.mark.anyio
async def test_tcp_connect_ok_tries_next_address_after_connect_failure(monkeypatch):
    async def fake_resolve(hostname, port):
        return [_address("10.0.0.7", port), _address("10.0.0.8", port)]

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    open_calls = []
    writers = []

    async def fake_open(host, port):
        open_calls.append((host, port))
        if host == "10.0.0.7":
            raise asyncio.TimeoutError
        writer = _Writer()
        writers.append(writer)
        return None, writer

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)

    assert await gateway.OpenAIGateway()._tcp_connect_ok("http://gpu.dc1.local:8001")

    assert open_calls == [("10.0.0.7", 8001), ("10.0.0.8", 8001)]
    assert len(writers) == 1
    assert writers[0].closed is True
    assert writers[0].waited is True


@pytest.mark.anyio
async def test_tcp_connect_ok_returns_false_when_all_addresses_fail(monkeypatch):
    async def fake_resolve(hostname, port):
        return [_address("10.0.0.7", port), _address("10.0.0.8", port)]

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    open_calls = []

    async def fake_open(host, port):
        open_calls.append((host, port))
        if host == "10.0.0.7":
            raise OSError("connection refused")
        raise asyncio.TimeoutError

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)

    assert (
        await gateway.OpenAIGateway()._tcp_connect_ok("http://gpu.dc1.local:8001")
        is False
    )
    assert open_calls == [("10.0.0.7", 8001), ("10.0.0.8", 8001)]


@pytest.mark.anyio
async def test_tcp_connect_ok_invalidates_cached_address_when_all_connects_fail(
    monkeypatch,
):
    lookups = []

    def fake_lookup(hostname, family):
        lookups.append((hostname, family))
        if len(lookups) == 1:
            return (_address("10.0.0.7"), _address("10.0.0.8"))
        return (_address("10.0.0.9"),)

    open_calls = []

    async def fake_open(host, port):
        open_calls.append((host, port))
        if host in {"10.0.0.7", "10.0.0.8"}:
            raise OSError("connection refused")
        return None, _Writer()

    monkeypatch.setattr(host_resolver, "_lookup_sync", fake_lookup)
    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)
    gw = gateway.OpenAIGateway()

    assert await gw._tcp_connect_ok("http://gpu.dc1.local:8001") is False
    assert ("gpu.dc1.local", 0) not in host_resolver._cache

    assert await gw._tcp_connect_ok("http://gpu.dc1.local:8001") is True
    assert lookups == [("gpu.dc1.local", 0), ("gpu.dc1.local", 0)]
    assert open_calls == [
        ("10.0.0.7", 8001),
        ("10.0.0.8", 8001),
        ("10.0.0.9", 8001),
    ]
    assert host_resolver._cache[("gpu.dc1.local", 0)][1] == (_address("10.0.0.9"),)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "connect_error",
    [asyncio.TimeoutError(), ConnectionRefusedError(111, "Connection refused")],
    ids=["timeout", "refused"],
)
async def test_tcp_connect_ok_keeps_cached_address_across_failing_probe_ticks(
    monkeypatch, connect_error
):
    """A host failing every tick must not lose its cached address per tick.

    A blackholed address (connect timeout) or one closed instance port on a
    shared hostname fails every 1 s probe tick; invalidation is throttled to
    once per success TTL, so after the first tick the cached success is
    reused instead of sending every tick back to DNS.
    """
    lookups = []

    def fake_lookup(hostname, family):
        lookups.append((hostname, family))
        return (_address("10.0.0.7"),)

    open_calls = []

    async def fake_open(host, port):
        open_calls.append((host, port))
        raise connect_error

    monkeypatch.setattr(host_resolver, "_lookup_sync", fake_lookup)
    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)
    gw = gateway.OpenAIGateway()

    for _ in range(3):
        assert await gw._tcp_connect_ok("http://blackhole.dc1.local:8001") is False

    assert lookups == [("blackhole.dc1.local", 0), ("blackhole.dc1.local", 0)]
    assert ("blackhole.dc1.local", 0) in host_resolver._cache
    assert open_calls == [("10.0.0.7", 8001)] * 3


@pytest.mark.anyio
async def test_tcp_connect_ok_tries_next_address_after_runtime_error(monkeypatch):
    async def fake_resolve(hostname, port):
        return [_address("10.0.0.7", port), _address("10.0.0.8", port)]

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    open_calls = []
    writers = []

    async def fake_open(host, port):
        open_calls.append((host, port))
        if host == "10.0.0.7":
            raise RuntimeError("uvloop connection runtime error")
        writer = _Writer()
        writers.append(writer)
        return None, writer

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)

    assert await gateway.OpenAIGateway()._tcp_connect_ok("http://gpu.dc1.local:8001")

    assert open_calls == [("10.0.0.7", 8001), ("10.0.0.8", 8001)]
    assert len(writers) == 1
    assert writers[0].closed is True


@pytest.mark.anyio
async def test_tcp_connect_ok_invalid_url_skips_resolution(monkeypatch):
    resolve_calls = []
    open_calls = []

    async def fail_resolve(*args, **kwargs):
        resolve_calls.append(args)
        raise AssertionError("resolve_host must not be called for invalid URL")

    async def fail_open(*args, **kwargs):
        open_calls.append(args)
        raise AssertionError("open_connection must not be called for invalid URL")

    monkeypatch.setattr(gateway, "resolve_host", fail_resolve)
    monkeypatch.setattr(gateway.asyncio, "open_connection", fail_open)
    gw = gateway.OpenAIGateway()

    for url in (
        "not-a-url",
        "http://gpu.dc1.local",
        "http://gpu.dc1.local:notaport",
        "http://gpu.dc1.local:99999",
        "",
    ):
        assert await gw._tcp_connect_ok(url) is False

    assert resolve_calls == []
    assert open_calls == []


@pytest.mark.anyio
async def test_tcp_connect_ok_returns_false_on_unexpected_connect_error(monkeypatch):
    async def fake_resolve(hostname, port):
        return [_address("10.0.0.7", port)]

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    open_calls = []

    async def fake_open(host, port):
        open_calls.append((host, port))
        raise ValueError("unexpected connect failure")

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)

    assert (
        await gateway.OpenAIGateway()._tcp_connect_ok("http://gpu.dc1.local:8001")
        is False
    )
    assert open_calls == [("10.0.0.7", 8001)]


@pytest.mark.anyio
async def test_tcp_connect_ok_ignores_writer_close_error(monkeypatch):
    async def fake_resolve(hostname, port):
        return [_address("10.0.0.7", port)]

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    writer = _Writer(wait_error=OSError("close failed"))

    async def fake_open(host, port):
        return None, writer

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)

    assert await gateway.OpenAIGateway()._tcp_connect_ok("http://gpu.dc1.local:8001")
    assert writer.closed is True
    assert writer.waited is True


@pytest.mark.anyio
async def test_tcp_connect_ok_bounds_writer_close_wait(monkeypatch):
    # Wide probe budget: the hung writer must exercise the bounded close wait
    # without a 25 ms wall-clock race against scheduler stalls.
    monkeypatch.setattr(settings, "health_check_interval_s", 0.5)

    async def fake_resolve(hostname, port):
        return [_address("10.0.0.7", port)]

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    writer = _Writer(wait_forever=True)

    async def fake_open(host, port):
        return None, writer

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)

    result = await asyncio.wait_for(
        gateway.OpenAIGateway()._tcp_connect_ok("http://gpu.dc1.local:8001"),
        timeout=2.0,
    )

    assert result is True
    assert writer.closed is True
    assert writer.waited is True


@pytest.mark.anyio
async def test_tcp_connect_ok_shares_one_deadline_across_dns_and_connects(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(gateway, "_loop_time", lambda: now[0])
    monkeypatch.setattr(settings, "health_check_interval_s", 0.1)
    addresses = [
        _address("10.0.0.7", 8001),
        _address("10.0.0.8", 8001),
        _address("10.0.0.9", 8001),
    ]

    async def fake_resolve(hostname, port):
        now[0] += 0.01
        return addresses

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    open_calls = []

    async def fake_open(host, port):
        open_calls.append((host, port))
        now[0] += 0.03
        raise OSError("connection refused")

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)
    timeouts = []

    async def fake_wait_for(coro, *, timeout=None):
        timeouts.append(timeout)
        return await coro

    monkeypatch.setattr(gateway.asyncio, "wait_for", fake_wait_for)

    assert (
        await gateway.OpenAIGateway()._tcp_connect_ok("http://gpu.dc1.local:8001")
        is False
    )

    assert open_calls == [("10.0.0.7", 8001), ("10.0.0.8", 8001)]
    assert timeouts == pytest.approx([0.05, 0.04, 0.01])


@pytest.mark.anyio
async def test_probe_all_instances_marks_healthy_while_slow_probe_in_flight(
    monkeypatch,
):
    monkeypatch.setattr(settings, "health_check_interval_s", 5.0)
    slow_started = asyncio.Event()
    slow_release = asyncio.Event()
    healthy_marked = asyncio.Event()
    resolve_calls = []

    async def fake_resolve(hostname, port):
        resolve_calls.append((hostname, port))
        if hostname == "slow.dc1.local":
            slow_started.set()
            await slow_release.wait()
            return []
        await slow_started.wait()
        return [_address("10.0.0.7", port)]

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    open_calls = []
    writer = _Writer()

    async def fake_open(host, port):
        open_calls.append((host, port))
        return None, writer

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)
    entries = {
        "model-a": [
            RegistryEntry(
                host_id="host-healthy",
                instance_id="inst-healthy",
                url="http://healthy.dc1.local:8001",
                api_key="key",
                model_alias="model-a",
            )
        ],
        "model-b": [
            RegistryEntry(
                host_id="host-slow",
                instance_id="inst-slow",
                url="http://slow.dc1.local:8002",
                api_key="key",
                model_alias="model-b",
            )
        ],
    }
    monkeypatch.setattr(
        gateway.registry_store, "get_registry", AsyncMock(return_value=entries)
    )
    healthy_calls = []

    async def mark_healthy(host_id, instance_id, *, ttl_s):
        healthy_calls.append((host_id, instance_id, ttl_s))
        if host_id == "host-healthy":
            healthy_marked.set()

    monkeypatch.setattr(
        gateway.health_store,
        "mark_healthy",
        AsyncMock(side_effect=mark_healthy),
    )

    probe = asyncio.create_task(gateway.OpenAIGateway()._probe_all_instances_once())
    try:
        await asyncio.wait_for(slow_started.wait(), timeout=1)
        await asyncio.wait_for(healthy_marked.wait(), timeout=1)
        assert not probe.done()
        assert ("slow.dc1.local", 8002) in resolve_calls
        assert open_calls == [("10.0.0.7", 8001)]
    finally:
        slow_release.set()
        await probe

    assert healthy_calls == [
        ("host-healthy", "inst-healthy", settings.health_ttl_s + 2)
    ]
    assert writer.closed is True
    assert writer.waited is True


@pytest.mark.anyio
async def test_probe_pass_semaphore_is_sized_from_resolver_probe_lane_capacity(
    monkeypatch,
):
    """The pass semaphore bounds concurrent probe awaits to the lane capacity.

    Timed-out shielded lookups keep their lane slots after the pass semaphore
    has been released, so the bound is on concurrent awaits, not on the
    lookups a whole pass launches.
    """
    monkeypatch.setattr(host_resolver, "_EXECUTOR_WORKERS", 1)
    monkeypatch.setattr(host_resolver, "_RESERVED_PROBE_WORKERS", 1)
    entries = {
        f"model-{index}": [
            RegistryEntry(
                host_id=f"host-{index}",
                instance_id=f"inst-{index}",
                url=f"http://probe-{index}.dc1.local:8001",
                api_key="key",
                model_alias=f"model-{index}",
            )
        ]
        for index in range(3)
    }
    monkeypatch.setattr(
        gateway.registry_store, "get_registry", AsyncMock(return_value=entries)
    )
    running = 0
    peak = 0

    async def fake_connect_ok(self, url):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return False

    monkeypatch.setattr(gateway.OpenAIGateway, "_tcp_connect_ok", fake_connect_ok)

    await gateway.OpenAIGateway()._probe_all_instances_once()

    # The two probe lanes hold one lookup each under the patched workers.
    assert peak == 2


@pytest.mark.anyio
async def test_poll_session_uses_isolated_hostname_resolver():
    gw = gateway.OpenAIGateway()
    try:
        await gw._ensure_poll_session()
        session = gw._poll_session
        assert isinstance(session, aiohttp.ClientSession)
        connector = session.connector
        assert isinstance(connector, aiohttp.TCPConnector)
        assert isinstance(getattr(connector, "_resolver", None), HostnameResolver)
        assert connector.use_dns_cache is False

        await gw._ensure_poll_session()
        assert gw._poll_session is session
    finally:
        await gw.close()


@pytest.mark.anyio
async def test_data_plane_session_keeps_aiohttp_default_resolver():
    """Routing must not resolve through the probe cache's negative entries."""
    gw = gateway.OpenAIGateway()
    try:
        await gw._ensure_session()
        session = gw.session
        assert isinstance(session, aiohttp.ClientSession)
        connector = session.connector
        assert isinstance(connector, aiohttp.TCPConnector)
        assert not isinstance(getattr(connector, "_resolver", None), HostnameResolver)

        await gw._ensure_session()
        assert gw.session is session
    finally:
        await gw.close()


@pytest.mark.anyio
async def test_host_reconnect_resolves_through_isolated_poll_lane(monkeypatch):
    """Reconnect probes share the cached poll DNS lane, not the default pool."""
    lookup_calls = []

    def fake_lookup(hostname, family):
        lookup_calls.append((hostname, family))
        return (_address("127.0.0.1"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", fake_lookup)
    set_reconnect = AsyncMock()
    monkeypatch.setattr(gateway.host_store, "set_reconnect_request_time", set_reconnect)
    async with _reconnect_server() as port:
        host = Host(
            id="host-reconnect",
            name="Reconnect Host",
            url=f"http://reconnect-probe.dc1.local:{port}",
            api_key="host-key",
            status=HostStatus.OFFLINE,
        )
        gw = gateway.OpenAIGateway()
        try:
            await gw._request_host_reconnect(host)
        finally:
            await gw.close()

    assert [call[0] for call in lookup_calls] == ["reconnect-probe.dc1.local"]
    assert gw.session is None
    set_reconnect.assert_awaited_once_with("host-reconnect")


@pytest.mark.anyio
async def test_refresh_model_registry_polls_through_isolated_resolver(monkeypatch):
    instances = [
        {
            "id": "inst-resolved",
            "status": "running",
            "port": 3500,
            "supported_endpoints": ["/v1/chat/completions", "/v1/models"],
            "config": {
                "alias": "model-resolved",
                "api_key": "instance-key",
                "backend_type": "llamacpp",
            },
        }
    ]
    async with _instances_server(instances) as port:
        host = Host(
            id="host-resolved",
            name="Resolved Host",
            url=f"http://probe-host.dc1.local:{port}",
            api_key="host-key",
            status=HostStatus.ONLINE,
        )
        lookup_calls = []

        def fake_lookup(hostname, family):
            lookup_calls.append((hostname, family))
            return (_address("127.0.0.1"),)

        monkeypatch.setattr(host_resolver, "_lookup_sync", fake_lookup)
        mocks = _patch_refresh(monkeypatch, host, cached_instances=[])
        gw = gateway.OpenAIGateway()
        try:
            await gw.refresh_model_registry()
        finally:
            await gw.close()

        assert [call[0] for call in lookup_calls] == ["probe-host.dc1.local"]
        mocks["set_host_instances"].assert_awaited_once()
        mocks["update_host_status"].assert_awaited_once_with(
            "host-resolved", HostStatus.ONLINE
        )
        mocks["set_registry"].assert_awaited_once()
        registry = mocks["set_registry"].await_args.args[0]
        assert list(registry) == ["model-resolved"]
        assert registry["model-resolved"][0].instance_id == "inst-resolved"


@pytest.mark.anyio
async def test_refresh_negative_resolution_marks_offline_and_carries_forward(
    monkeypatch,
):
    host = Host(
        id="host-missing",
        name="Missing Host",
        url="http://missing.dc1.local:8001",
        api_key="host-key",
        status=HostStatus.ONLINE,
    )
    previous = {
        "model-old": [
            RegistryEntry(
                host_id="host-missing",
                instance_id="inst-old",
                url="http://missing.dc1.local:3500",
                api_key="key",
                model_alias="model-old",
            )
        ]
    }
    lookup_calls = []

    def fake_lookup(hostname, family):
        lookup_calls.append(hostname)

    monkeypatch.setattr(host_resolver, "_lookup_sync", fake_lookup)
    mocks = _patch_refresh(
        monkeypatch,
        host,
        cached_instances=[],
        previous_registry=previous,
    )
    gw = gateway.OpenAIGateway()
    try:
        await gw.refresh_model_registry()
    finally:
        await gw.close()

    assert lookup_calls == ["missing.dc1.local"]
    mocks["set_host_instances"].assert_not_awaited()
    mocks["update_host_status"].assert_awaited_once_with(
        "host-missing", HostStatus.OFFLINE
    )
    mocks["set_registry"].assert_awaited_once()
    registry = mocks["set_registry"].await_args.args[0]
    assert [entry.instance_id for entry in registry["model-old"]] == ["inst-old"]


@pytest.mark.anyio
async def test_refresh_negative_resolution_uses_cached_instances_fallback(
    monkeypatch,
):
    host = Host(
        id="host-cached",
        name="Cached Host",
        url="http://missing.dc1.local:8001",
        api_key="host-key",
        status=HostStatus.ONLINE,
    )
    cached_instances = [
        {
            "id": "inst-cached",
            "alias": "model-cached",
            "status": "running",
            "port": 3500,
            "backend_type": "llamacpp",
        }
    ]
    lookup_calls = []

    def fake_lookup(hostname, family):
        lookup_calls.append(hostname)

    monkeypatch.setattr(host_resolver, "_lookup_sync", fake_lookup)
    mocks = _patch_refresh(
        monkeypatch,
        host,
        cached_instances=cached_instances,
        previous_registry={},
    )
    gw = gateway.OpenAIGateway()
    try:
        await gw.refresh_model_registry()
    finally:
        await gw.close()

    assert lookup_calls == ["missing.dc1.local"]
    mocks["set_host_instances"].assert_not_awaited()
    mocks["update_host_status"].assert_not_awaited()
    mocks["set_registry"].assert_awaited_once()
    registry = mocks["set_registry"].await_args.args[0]
    assert list(registry) == ["model-cached"]
    assert registry["model-cached"][0].instance_id == "inst-cached"


@pytest.mark.anyio
async def test_refresh_model_registry_ip_literal_skips_custom_resolver(monkeypatch):
    instances = [
        {
            "id": "inst-literal",
            "status": "running",
            "port": 3500,
            "config": {
                "alias": "model-literal",
                "api_key": "instance-key",
                "backend_type": "llamacpp",
            },
        }
    ]
    async with _instances_server(instances) as port:
        host = Host(
            id="host-literal",
            name="Literal Host",
            url=f"http://127.0.0.1:{port}",
            api_key="host-key",
            status=HostStatus.ONLINE,
        )
        resolver_calls = []
        original_resolve = HostnameResolver.resolve

        async def spy_resolve(self, host, port=0, family=socket.AF_INET):
            resolver_calls.append((host, port, family))
            return await original_resolve(self, host, port, family)

        lookup_calls = []

        def fail_lookup(hostname, family):
            lookup_calls.append((hostname, family))
            raise AssertionError("IP literal must not trigger a resolver lookup")

        monkeypatch.setattr(HostnameResolver, "resolve", spy_resolve)
        monkeypatch.setattr(host_resolver, "_lookup_sync", fail_lookup)
        mocks = _patch_refresh(monkeypatch, host, cached_instances=[])
        gw = gateway.OpenAIGateway()
        try:
            await gw.refresh_model_registry()
        finally:
            await gw.close()

        assert resolver_calls == []
        assert lookup_calls == []
        mocks["set_host_instances"].assert_awaited_once()
        mocks["set_registry"].assert_awaited_once()
        registry = mocks["set_registry"].await_args.args[0]
        assert list(registry) == ["model-literal"]
        assert registry["model-literal"][0].instance_id == "inst-literal"


@pytest.mark.anyio
async def test_models_fanout_probes_through_isolated_poll_lane(monkeypatch):
    lookup_calls = []

    def fake_lookup(hostname, family):
        lookup_calls.append((hostname, family))
        return (_address("127.0.0.1"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", fake_lookup)
    async with _fanout_server() as port:
        entry = RegistryEntry(
            host_id="host-fanout",
            instance_id="inst-fanout",
            url=f"http://fanout-probe.dc1.local:{port}",
            api_key="instance-key",
            model_alias="model-fanout",
            backend_type="llamacpp",
        )
        host = Host(
            id="host-fanout",
            name="Fanout Host",
            url=f"http://fanout-probe.dc1.local:{port}",
            api_key="host-key",
            status=HostStatus.ONLINE,
        )
        monkeypatch.setattr(
            gateway.registry_store,
            "get_registry",
            AsyncMock(return_value={"model-fanout": [entry]}),
        )
        monkeypatch.setattr(gateway.host_db, "get_host", AsyncMock(return_value=host))
        gw = gateway.OpenAIGateway()
        try:
            result = await gw.get_available_models()
        finally:
            await gw.close()

    assert gw.session is None
    assert result["data"][0]["meta"]["n_ctx_train"] == 40960
    assert result["models"][0]["details"]["context_length"] == 40960
    assert lookup_calls
    assert {call[0] for call in lookup_calls} == {"fanout-probe.dc1.local"}


@pytest.mark.anyio
async def test_last_generation_probe_uses_isolated_poll_lane(monkeypatch):
    lookup_calls = []

    def fake_lookup(hostname, family):
        lookup_calls.append((hostname, family))
        return (_address("127.0.0.1"),)

    monkeypatch.setattr(host_resolver, "_lookup_sync", fake_lookup)
    async with _last_generation_server() as port:
        host = Host(
            id="host-telemetry",
            name="Telemetry Host",
            url=f"http://telemetry-probe.dc1.local:{port}",
            api_key="host-key",
            status=HostStatus.ONLINE,
        )
        monkeypatch.setattr(gateway.host_db, "get_host", AsyncMock(return_value=host))
        gw = gateway.OpenAIGateway()
        try:
            metrics = await gw._fetch_last_generation_metrics(
                "host-telemetry", "inst-telemetry"
            )
        finally:
            await gw.close()

    assert gw.session is None
    assert metrics is not None
    assert metrics["cached_tokens"] == 5
    assert [call[0] for call in lookup_calls] == ["telemetry-probe.dc1.local"]


@pytest.mark.anyio
async def test_refresh_model_registry_skips_a_busy_dns_lookup(monkeypatch):
    host = Host(
        id="host-busy",
        name="Busy Host",
        url="http://busy.dc1.local:8001",
        api_key="host-key",
        status=HostStatus.ONLINE,
    )
    previous = {
        "model-old": [
            RegistryEntry(
                host_id="host-busy",
                instance_id="inst-old",
                url="http://busy.dc1.local:3500",
                api_key="key",
                model_alias="model-old",
            )
        ]
    }
    # Saturate the HTTP DNS lane: the poll lookup fails fast as busy.
    monkeypatch.setattr(
        host_resolver, "_http_active", host_resolver._HTTP_EXECUTOR_WORKERS
    )
    mocks = _patch_refresh(
        monkeypatch, host, cached_instances=[], previous_registry=previous
    )
    gw = gateway.OpenAIGateway()
    try:
        await gw.refresh_model_registry()
    finally:
        await gw.close()

    mocks["set_host_instances"].assert_not_awaited()
    # A skipped poll says nothing about the host: it must not be marked
    # OFFLINE just because the lane was busy.
    mocks["update_host_status"].assert_not_awaited()
    mocks["set_registry"].assert_awaited_once()
    registry = mocks["set_registry"].await_args.args[0]
    assert [entry.instance_id for entry in registry["model-old"]] == ["inst-old"]


@pytest.mark.anyio
async def test_refresh_model_registry_bounds_concurrent_host_polls(monkeypatch):
    from app.socketio_app import host_handlers

    limit = gateway._HOST_POLL_CONCURRENCY
    host_count = limit + 4
    in_flight = 0
    max_in_flight = 0
    all_arrived = asyncio.Event()

    async def handle_instances(request):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        if in_flight >= host_count:
            all_arrived.set()
        try:
            # Hold the handlers open long enough for an unbounded fan-out to
            # overlap completely; a bounded fan-out hits the timeout instead.
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(all_arrived.wait(), timeout=0.2)
        finally:
            in_flight -= 1
        return web.json_response([])

    app = web.Application()
    app.router.add_get("/instances", handle_instances)
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        hosts = [
            Host(
                id=f"host-{index}",
                name=f"Host {index}",
                url=f"http://127.0.0.1:{server.port}",
                api_key="host-key",
                status=HostStatus.ONLINE,
            )
            for index in range(host_count)
        ]
        monkeypatch.setattr(
            gateway.host_db, "get_all_hosts", AsyncMock(return_value=hosts)
        )
        monkeypatch.setattr(gateway.host_db, "update_host_status", AsyncMock())
        monkeypatch.setattr(
            host_handlers, "is_host_connected", AsyncMock(return_value=False)
        )
        monkeypatch.setattr(
            gateway.host_store, "get_disconnect_time", AsyncMock(return_value=None)
        )
        monkeypatch.setattr(gateway.host_store, "set_host_instances", AsyncMock())
        monkeypatch.setattr(
            gateway.registry_store, "get_registry", AsyncMock(return_value={})
        )
        monkeypatch.setattr(gateway.registry_store, "set_registry", AsyncMock())
        gw = gateway.OpenAIGateway()
        try:
            await gw.refresh_model_registry()
        finally:
            await gw.close()
    finally:
        await server.close()

    assert max_in_flight == limit


@pytest.mark.anyio
async def test_concurrent_registry_refreshes_share_the_poll_bound(monkeypatch):
    """Overlapping refreshes must share one poll semaphore, not multiply it.

    Host-event handlers spawn refresh_model_registry() concurrently, so a
    per-invocation semaphore would let each refresh admit its own
    _HOST_POLL_CONCURRENCY polls and together exceed the HTTP DNS lane's
    share.
    """
    from app.socketio_app import host_handlers

    limit = gateway._HOST_POLL_CONCURRENCY
    host_count = limit
    expected_requests = 2 * host_count
    in_flight = 0
    max_in_flight = 0
    all_arrived = asyncio.Event()

    async def handle_instances(request):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        if in_flight >= expected_requests:
            all_arrived.set()
        try:
            # Hold the handlers open long enough for an unbounded fan-out to
            # overlap completely; a bounded fan-out hits the timeout instead.
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(all_arrived.wait(), timeout=0.2)
        finally:
            in_flight -= 1
        return web.json_response([])

    app = web.Application()
    app.router.add_get("/instances", handle_instances)
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        host_key = "host-key"
        hosts = [
            Host(
                id=f"host-{index}",
                name=f"Host {index}",
                url=f"http://127.0.0.1:{server.port}",
                api_key=host_key,
                status=HostStatus.ONLINE,
            )
            for index in range(host_count)
        ]
        monkeypatch.setattr(
            gateway.host_db, "get_all_hosts", AsyncMock(return_value=hosts)
        )
        monkeypatch.setattr(gateway.host_db, "update_host_status", AsyncMock())
        monkeypatch.setattr(
            host_handlers, "is_host_connected", AsyncMock(return_value=False)
        )
        monkeypatch.setattr(
            gateway.host_store, "get_disconnect_time", AsyncMock(return_value=None)
        )
        monkeypatch.setattr(gateway.host_store, "set_host_instances", AsyncMock())
        monkeypatch.setattr(
            gateway.registry_store, "get_registry", AsyncMock(return_value={})
        )
        monkeypatch.setattr(gateway.registry_store, "set_registry", AsyncMock())
        gw = gateway.OpenAIGateway()
        try:
            await asyncio.gather(
                gw.refresh_model_registry(),
                gw.refresh_model_registry(),
            )
        finally:
            await gw.close()
    finally:
        await server.close()

    assert max_in_flight == limit


@pytest.mark.anyio
async def test_refresh_model_registry_bounds_concurrent_reconnect_posts(monkeypatch):
    from app.socketio_app import host_handlers

    limit = gateway._HOST_RECONNECT_CONCURRENCY
    host_count = limit + 4
    in_flight = 0
    max_in_flight = 0
    handled = 0
    all_arrived = asyncio.Event()
    all_handled = asyncio.Event()

    async def handle_reconnect(request):
        nonlocal in_flight, max_in_flight, handled
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        if in_flight >= host_count:
            all_arrived.set()
        try:
            # Hold the handlers open long enough for an unbounded burst to
            # overlap completely; a bounded burst hits the timeout instead.
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(all_arrived.wait(), timeout=0.2)
        finally:
            in_flight -= 1
            handled += 1
            if handled >= host_count:
                all_handled.set()
        return web.json_response({"status": "ok"})

    async def handle_instances(request):
        return web.json_response([])

    app = web.Application()
    app.router.add_post("/reconnect", handle_reconnect)
    app.router.add_get("/instances", handle_instances)
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        hosts = [
            Host(
                id=f"host-{index}",
                name=f"Host {index}",
                url=f"http://127.0.0.1:{server.port}",
                api_key="host-key",
                status=HostStatus.ONLINE,
            )
            for index in range(host_count)
        ]
        monkeypatch.setattr(
            gateway.host_db, "get_all_hosts", AsyncMock(return_value=hosts)
        )
        monkeypatch.setattr(gateway.host_db, "update_host_status", AsyncMock())
        monkeypatch.setattr(
            host_handlers, "is_host_connected", AsyncMock(return_value=False)
        )
        monkeypatch.setattr(
            gateway.host_store,
            "get_disconnect_time",
            AsyncMock(return_value=time.time() - 3600),
        )
        monkeypatch.setattr(
            gateway.host_store,
            "get_reconnect_request_time",
            AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            gateway.host_store, "set_reconnect_request_time", AsyncMock()
        )
        monkeypatch.setattr(gateway.host_store, "set_host_instances", AsyncMock())
        monkeypatch.setattr(
            gateway.registry_store, "get_registry", AsyncMock(return_value={})
        )
        monkeypatch.setattr(gateway.registry_store, "set_registry", AsyncMock())
        gw = gateway.OpenAIGateway()
        try:
            await gw.refresh_model_registry()
            await asyncio.wait_for(all_handled.wait(), timeout=5.0)
            for _ in range(200):
                if not gw._pending_tasks:
                    break
                await asyncio.sleep(0.01)
        finally:
            await gw.close()
    finally:
        await server.close()

    assert max_in_flight == limit


@pytest.mark.anyio
async def test_models_fanout_concurrency_above_its_lane_share_is_clamped(monkeypatch):
    """A wider configured fan-out is clamped to the HTTP DNS lane's share.

    The lane admits the registry poll bound, the /v1/models fan-out, the
    reconnect-post bound and the last-generation probe bound together. A
    configured value above the fan-out's share must keep starting (clamped at
    use) instead of failing settings validation at import.
    """
    configured = Settings(models_fanout_concurrency=64)
    assert configured.models_fanout_concurrency == 64

    fanout_share = (
        host_resolver._HTTP_EXECUTOR_WORKERS
        - gateway._HOST_POLL_CONCURRENCY
        - gateway._HOST_RECONNECT_CONCURRENCY
        - gateway._HOST_METRICS_CONCURRENCY
    )
    assert gateway._MODELS_FANOUT_CONCURRENCY_CAP == fanout_share

    monkeypatch.setattr(settings, "models_fanout_concurrency", 64)
    semaphore = gateway.OpenAIGateway()._fanout_semaphore()
    assert semaphore._value == fanout_share


@pytest.mark.anyio
async def test_last_generation_probes_are_bounded_to_their_lane_share(monkeypatch):
    """Concurrent usage-fill probes are bounded to the last-generation share.

    They run per request, so without a bound a burst for distinct instance
    hostnames would occupy more of the probe HTTP DNS lane than the share
    carved out for it.
    """
    limit = gateway._HOST_METRICS_CONCURRENCY
    probe_count = limit + 4
    in_flight = 0
    max_in_flight = 0
    all_arrived = asyncio.Event()

    async def handle_last_generation(request):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        if in_flight >= probe_count:
            all_arrived.set()
        try:
            # Hold the handlers open long enough for an unbounded burst to
            # overlap completely; a bounded burst hits the timeout instead.
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(all_arrived.wait(), timeout=0.2)
        finally:
            in_flight -= 1
        return web.json_response({"prompt_tokens": 1})

    app = web.Application()
    app.router.add_get(
        "/instances/{instance_id}/last-generation", handle_last_generation
    )
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        hosts = {
            f"host-{index}": Host(
                id=f"host-{index}",
                name=f"Host {index}",
                url=f"http://metrics-probe-{index}.dc1.local:{server.port}",
                api_key="host-key",
                status=HostStatus.ONLINE,
            )
            for index in range(probe_count)
        }
        lookup_calls = []

        def fake_lookup(hostname, family):
            lookup_calls.append(hostname)
            return (_address("127.0.0.1"),)

        async def get_host(host_id):
            return hosts[host_id]

        monkeypatch.setattr(host_resolver, "_lookup_sync", fake_lookup)
        monkeypatch.setattr(gateway.host_db, "get_host", get_host)
        gw = gateway.OpenAIGateway()
        try:
            results = await asyncio.gather(
                *(
                    gw._fetch_last_generation_metrics(host_id, f"inst-{index}")
                    for index, host_id in enumerate(hosts)
                )
            )
        finally:
            await gw.close()
    finally:
        await server.close()

    assert len(lookup_calls) == probe_count
    assert max_in_flight == limit
    assert all(result == {"prompt_tokens": 1} for result in results)


@pytest.mark.anyio
async def test_last_generation_fill_wait_is_bounded_without_a_free_slot(monkeypatch):
    """A fill queued behind a full metrics semaphore must not wait unbounded.

    The usage fill runs on the response path, so waiting for a slot has to
    share the request deadline instead of queueing indefinitely.
    """
    monkeypatch.setattr(gateway, "_USAGE_FILL_TIMEOUT_S", 0.05, raising=False)
    host_key = "host-key"
    host = Host(
        id="host-telemetry",
        name="Telemetry Host",
        url="http://telemetry-probe.dc1.local:8001",
        api_key=host_key,
        status=HostStatus.ONLINE,
    )
    monkeypatch.setattr(gateway.host_db, "get_host", AsyncMock(return_value=host))
    gw = gateway.OpenAIGateway()
    semaphore = gw._metrics_semaphore()
    for _ in range(gateway._HOST_METRICS_CONCURRENCY):
        await semaphore.acquire()
    try:
        result = await asyncio.wait_for(
            gw._fetch_last_generation_metrics("host-telemetry", "inst-telemetry"),
            timeout=1.0,
        )
        assert result is None
    finally:
        for _ in range(gateway._HOST_METRICS_CONCURRENCY):
            semaphore.release()
        await gw.close()
