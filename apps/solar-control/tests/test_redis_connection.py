"""Shared Redis client configuration tests."""

from unittest.mock import patch

import pytest


class _FakeRedisClient:
    def __init__(self) -> None:
        self.pinged = False

    async def ping(self) -> bool:
        self.pinged = True
        return True

    async def aclose(self) -> None:
        pass


@pytest.mark.anyio
async def test_init_redis_leaves_shared_socket_timeout_unbounded_by_default(
    monkeypatch,
):
    """A slow-but-successful shared command must not be cut off by default."""
    from app.redis_state import connection

    monkeypatch.setattr(connection, "_client", None)
    fake = _FakeRedisClient()
    with patch.object(connection.aioredis, "from_url", return_value=fake) as from_url:
        client = await connection.init_redis("redis://localhost:6379/0")
        try:
            assert client is fake
            assert fake.pinged
            assert from_url.call_args.kwargs["socket_timeout"] is None
        finally:
            await connection.close_redis()


@pytest.mark.anyio
async def test_init_redis_forwards_a_configured_socket_timeout(monkeypatch):
    from app.redis_state import connection

    monkeypatch.setattr(connection, "_client", None)
    fake = _FakeRedisClient()
    with patch.object(connection.aioredis, "from_url", return_value=fake) as from_url:
        await connection.init_redis("redis://localhost:6379/0", socket_timeout=5.0)
        try:
            assert from_url.call_args.kwargs["socket_timeout"] == 5.0
        finally:
            await connection.close_redis()
