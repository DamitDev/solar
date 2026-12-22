import asyncio
import socket
from unittest.mock import AsyncMock

import pytest

from app import gateway
from app.config import settings
from app.models import RegistryEntry
from app.services.host_resolver import ResolvedAddress


def _address(ip: str, port: int = 0) -> ResolvedAddress:
    return ResolvedAddress(
        family=socket.AF_INET,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=(ip, port),
    )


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
    async def fake_resolve(hostname, port):
        return [
            ResolvedAddress(
                family=socket.AF_INET6,
                socktype=socket.SOCK_STREAM,
                proto=socket.IPPROTO_TCP,
                sockaddr=("fe80::1", port, 0, 1),
            )
        ]

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    open_calls = []

    async def fake_open(host, port):
        open_calls.append((host, port))
        return None, _Writer()

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)

    assert await gateway.OpenAIGateway()._tcp_connect_ok("http://[fe80::1%lo]:8001")

    assert open_calls == [("fe80::1%1", 8001)]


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
        raise RuntimeError("unexpected connect failure")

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
    monkeypatch.setattr(settings, "health_check_interval_s", 0.05)

    async def fake_resolve(hostname, port):
        return [_address("10.0.0.7", port)]

    monkeypatch.setattr(gateway, "resolve_host", fake_resolve)
    writer = _Writer(wait_forever=True)

    async def fake_open(host, port):
        return None, writer

    monkeypatch.setattr(gateway.asyncio, "open_connection", fake_open)

    result = await asyncio.wait_for(
        gateway.OpenAIGateway()._tcp_connect_ok("http://gpu.dc1.local:8001"),
        timeout=0.2,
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
