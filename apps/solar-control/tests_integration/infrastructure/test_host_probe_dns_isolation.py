"""Regression coverage for Issue #160 DB responsiveness under probe DNS load.

This module is self-contained: it starts its own Postgres and Redis
testcontainers, migrates a dedicated database, and runs a real in-process
uvicorn app with the production auth middleware and management router. That
keeps the intentional ``pg_terminate_backend`` calls away from the shared
integration stack's ``solar_gateway`` database.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from app.auth import auth_middleware
from app.config import settings
from app.database.connection import close_db, init_db
from app.database.hosts import host_db
from app.gateway import gateway
from app.models import Host, HostStatus, RegistryEntry
from app.redis_state import health_store, registry_store
from app.redis_state.connection import close_redis, init_redis
from app.services import host_resolver
from app.services.host_resolver import ResolvedAddress

pytestmark = pytest.mark.infrastructure

_DB_NAME = "solar_probe_dns"
_POOL_SIZE = 2
_MAX_OVERFLOW = 0
_POOL_TIMEOUT = 2
_RESPONSE_BOUND_S = float(_POOL_TIMEOUT) + 1.0
_RESPONSE_CLIENT_TIMEOUT_S = _RESPONSE_BOUND_S + 2.0
_MANAGEMENT_HOST_ID = "host-mgmt-probe"
# More distinct slow hostnames than the base probe executor can hold, proving
# the reserved probe lane keeps a healthy lookup from being starved.
_SLOW_HOSTNAMES = [f"slow-probe-{i}.dc1.local" for i in range(9)]
_HEALTHY_HOSTNAME = "healthy-probe.dc1.local"
_HEALTHY_HOST_ID = "host-healthy-probe"
_HEALTHY_INSTANCE_ID = "inst-healthy-probe"


def _solar_control_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _clean_env() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME")
    }


def _run_alembic(db_url: str) -> None:
    env = _clean_env()
    env["DATABASE_URL"] = db_url
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(_solar_control_root()),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, (
        "alembic upgrade failed for the isolated probe DNS database\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )


@pytest.fixture(scope="module")
def integration_services():
    from testcontainers.community.postgres import PostgresContainer
    from testcontainers.community.redis import RedisContainer

    postgres = PostgresContainer("postgres:15-alpine")
    redis = RedisContainer("redis:7-alpine")
    postgres_started = False
    redis_started = False
    try:
        postgres.start()
        postgres_started = True
        redis.start()
        redis_started = True
        pg_host = postgres.get_container_host_ip()
        pg_port = postgres.get_exposed_port(5432)
        pg_user = "test"
        pg_password = "test"
        import psycopg2

        conn = psycopg2.connect(
            host=pg_host,
            port=pg_port,
            user=pg_user,
            password=pg_password,
            dbname="test",
        )
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute(f"CREATE DATABASE {_DB_NAME}")
        conn.close()

        db_url = f"postgresql://{pg_user}:{pg_password}@{pg_host}:{pg_port}/{_DB_NAME}"
        redis_host = redis.get_container_host_ip()
        redis_port = redis.get_exposed_port(6379)
        redis_url = f"redis://{redis_host}:{redis_port}/0"
        _run_alembic(db_url)
        yield {"db_url": db_url, "redis_url": redis_url}
    finally:
        if redis_started:
            redis.stop()
        if postgres_started:
            postgres.stop()


def _make_management_app():
    from fastapi import FastAPI

    from app.routes.management import router as management_router

    app = FastAPI()
    app.middleware("http")(auth_middleware)
    app.include_router(management_router)

    @app.get("/health")
    async def health():
        return {"ok": True}

    return app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def _start_management_server():
    import uvicorn

    port = _free_port()
    config = uvicorn.Config(
        app=_make_management_app(),
        host="127.0.0.1",
        port=port,
        log_level="error",
        lifespan="off",
    )
    server = uvicorn.Server(config)
    serve_task = asyncio.create_task(server.serve())
    for _ in range(200):
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.close()
            await writer.wait_closed()
            break
        except OSError:
            await asyncio.sleep(0.05)
    else:
        await _stop_management_server(server, serve_task)
        raise AssertionError("management server did not start")
    return server, serve_task, port


async def _stop_management_server(server, serve_task) -> None:
    server.should_exit = True
    try:
        await asyncio.wait_for(serve_task, timeout=10.0)
    except Exception:  # noqa: BLE001
        serve_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await serve_task


async def _terminate_all_backends(db_url: str) -> int:
    import asyncpg

    conn = await asyncpg.connect(db_url)
    try:
        rows = await conn.fetch(
            "SELECT pg_terminate_backend(pid) AS terminated "
            "FROM pg_stat_activity "
            "WHERE datname = current_database() AND pid <> pg_backend_pid()"
        )
        return sum(1 for row in rows if row["terminated"])
    finally:
        await conn.close()


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = self.format(record)
        except Exception:  # noqa: BLE001
            message = f"{record.name}: {record.getMessage()}"
        self.messages.append(message)

    def matching(self, needle: str) -> list[str]:
        return [message for message in self.messages if needle in message]


def _address(ip: str) -> ResolvedAddress:
    return ResolvedAddress(
        family=socket.AF_INET,
        socktype=socket.SOCK_STREAM,
        proto=socket.IPPROTO_TCP,
        sockaddr=(ip, 0),
    )


async def _close_accepted_connection(reader, writer) -> None:
    writer.close()
    with contextlib.suppress(Exception):
        await writer.wait_closed()


async def _wait_for_condition(condition, *, timeout: float, description: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = condition()
        if asyncio.iscoroutine(result):
            result = await result
        if result:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {description}")


async def test_db_reconnect_responsive_while_probe_dns_blocked(
    integration_services, monkeypatch
):
    """Unresolved probe DNS on the isolated executor must not wedge DB
    reconnects or management requests.

    The fake ``_lookup_sync`` blocks several distinct probe hostnames on
    ``solar-host-dns`` executor threads, while a healthy hostname resolves to
    a local TCP listener. The probe task stays in flight while Postgres
    backends are terminated twice from an out-of-band asyncpg connection;
    DB-backed management requests must still return 200 quickly and the
    captured logs must stay free of pool/DNS/Redis failure signatures.
    """
    db_url = integration_services["db_url"]
    redis_url = integration_services["redis_url"]
    monkeypatch.setattr(settings, "health_check_interval_s", 120.0)
    host_resolver.reset_host_resolver_cache()

    log_capture = _LogCapture()
    captured_loggers = [
        logging.getLogger(),
        logging.getLogger("sqlalchemy"),
        logging.getLogger("sqlalchemy.pool"),
        logging.getLogger("sqlalchemy.engine"),
        logging.getLogger("asyncpg"),
        logging.getLogger("app.gateway"),
        logging.getLogger("socketio"),
        logging.getLogger("engineio"),
        logging.getLogger("uvicorn.error"),
    ]
    for logger in captured_loggers:
        logger.addHandler(log_capture)

    probe_task: asyncio.Task | None = None
    tcp_server: asyncio.AbstractServer | None = None
    management_server = None
    management_task = None
    client: httpx.AsyncClient | None = None
    slow_release = threading.Event()
    slow_lock = threading.Lock()
    slow_threads: list[str] = []
    slow_hostnames_seen: list[str] = []
    all_slow_started = threading.Event()

    def fake_lookup(hostname: str, family: int):
        if hostname in _SLOW_HOSTNAMES:
            with slow_lock:
                slow_threads.append(threading.current_thread().name)
                slow_hostnames_seen.append(hostname)
                if len(slow_hostnames_seen) == len(_SLOW_HOSTNAMES):
                    all_slow_started.set()
            slow_release.wait(timeout=30.0)
            return None
        if hostname == _HEALTHY_HOSTNAME:
            if not all_slow_started.wait(timeout=10.0):
                return None
            return (_address("127.0.0.1"),)
        return None

    try:
        engine = await init_db(
            db_url,
            pool_size=_POOL_SIZE,
            max_overflow=_MAX_OVERFLOW,
            pool_timeout=_POOL_TIMEOUT,
        )
        assert engine.sync_engine.pool._pre_ping is True
        await init_redis(redis_url)

        await host_db.add_host(
            Host(
                id=_MANAGEMENT_HOST_ID,
                name="Management Probe Host",
                url="http://management-probe.dc1.local:8000",
                api_key="management-host-key",
                status=HostStatus.OFFLINE,
            )
        )

        tcp_server = await asyncio.start_server(
            _close_accepted_connection, "127.0.0.1", 0
        )
        healthy_port = tcp_server.sockets[0].getsockname()[1]

        entries: dict[str, list[RegistryEntry]] = {
            "model-healthy": [
                RegistryEntry(
                    host_id=_HEALTHY_HOST_ID,
                    instance_id=_HEALTHY_INSTANCE_ID,
                    url=f"http://{_HEALTHY_HOSTNAME}:{healthy_port}",
                    api_key="healthy-host-key",
                    model_alias="model-healthy",
                )
            ]
        }
        for index, hostname in enumerate(_SLOW_HOSTNAMES):
            entries[f"model-slow-{index}"] = [
                RegistryEntry(
                    host_id=f"host-slow-{index}",
                    instance_id=f"inst-slow-{index}",
                    url=f"http://{hostname}:{8001 + index}",
                    api_key="slow-host-key",
                    model_alias=f"model-slow-{index}",
                )
            ]
        await registry_store.set_registry(entries)
        monkeypatch.setattr(host_resolver, "_lookup_sync", fake_lookup)

        management_server, management_task, management_port = (
            await _start_management_server()
        )
        client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{management_port}",
            timeout=_RESPONSE_CLIENT_TIMEOUT_S,
        )
        headers = {"X-API-Key": settings.management_api_key}

        warm = await client.get("/api/hosts", headers=headers)
        assert warm.status_code == 200, warm.text
        assert _MANAGEMENT_HOST_ID in {row["id"] for row in warm.json()}

        probe_task = asyncio.create_task(gateway._probe_all_instances_once())

        async def _healthy_marked() -> bool:
            return await health_store.is_healthy(
                _HEALTHY_HOST_ID, _HEALTHY_INSTANCE_ID, health_ttl_s=60.0
            )

        await _wait_for_condition(
            all_slow_started.is_set,
            timeout=10.0,
            description="all slow probe lookups to start",
        )
        await _wait_for_condition(
            _healthy_marked,
            timeout=10.0,
            description="healthy probe to mark its instance healthy",
        )
        assert not slow_release.is_set()
        assert not probe_task.done(), "probe task completed before DB failover"
        assert len(slow_threads) == len(_SLOW_HOSTNAMES)
        assert all(name.startswith("solar-host-dns") for name in slow_threads)
        assert len(set(slow_threads)) <= (
            host_resolver._EXECUTOR_WORKERS + host_resolver._RESERVED_PROBE_WORKERS
        )

        for attempt in range(2):
            terminated = await _terminate_all_backends(db_url)
            assert (
                terminated >= 1
            ), f"attempt {attempt}: no app backends were available to terminate"
            started = time.monotonic()
            response = await client.get("/api/hosts", headers=headers)
            elapsed = time.monotonic() - started
            assert response.status_code == 200, response.text
            assert elapsed < _RESPONSE_BOUND_S, (
                f"attempt {attempt}: /api/hosts took {elapsed:.3f}s after "
                "terminating Postgres backends"
            )
            assert _MANAGEMENT_HOST_ID in {row["id"] for row in response.json()}
            assert (
                not probe_task.done()
            ), "probe task ended while unresolved lookups were still active"

        for index in range(len(_SLOW_HOSTNAMES)):
            assert not await health_store.is_healthy(
                f"host-slow-{index}", f"inst-slow-{index}", health_ttl_s=60.0
            )

        slow_release.set()
        await asyncio.wait_for(probe_task, timeout=5.0)
        await _wait_for_condition(
            lambda: not host_resolver._inflight,
            timeout=5.0,
            description="resolver in-flight cleanup",
        )
        assert all_slow_started.is_set()
        assert all(name.startswith("solar-host-dns") for name in slow_threads)
        assert len(set(slow_threads)) <= (
            host_resolver._EXECUTOR_WORKERS + host_resolver._RESERVED_PROBE_WORKERS
        )

        forbidden = (
            "TimeoutError",
            "QueuePool",
            "socket.gaierror",
            "Registry refresh failed",
            "Socket.IO Redis",
            "AsyncRedisManager",
        )
        for signature in forbidden:
            hits = log_capture.matching(signature)
            assert not hits, f"unexpected log signature {signature!r}: {hits[:3]}"
    finally:
        slow_release.set()
        if probe_task is not None:
            if not probe_task.done():
                with contextlib.suppress(asyncio.TimeoutError, Exception):
                    await asyncio.wait_for(probe_task, timeout=5.0)
            if not probe_task.done():
                probe_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await probe_task
        remaining = [
            task for task in host_resolver._inflight.values() if not task.done()
        ]
        for task in remaining:
            task.cancel()
        if remaining:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    asyncio.gather(*remaining, return_exceptions=True),
                    timeout=2.0,
                )
        if client is not None:
            await client.aclose()
        if tcp_server is not None:
            tcp_server.close()
            await tcp_server.wait_closed()
        if management_server is not None:
            await _stop_management_server(management_server, management_task)
        await gateway.close()
        await close_redis()
        await close_db()
        host_resolver.reset_host_resolver_cache()
        for logger in captured_loggers:
            logger.removeHandler(log_capture)
