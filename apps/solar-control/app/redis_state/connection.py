"""Redis connection pool for shared state."""

import redis.asyncio as aioredis

_client: aioredis.Redis | None = None


def redis_client() -> aioredis.Redis:
    if _client is None:
        raise RuntimeError("Redis not initialized. Call init_redis() first.")
    return _client


async def init_redis(
    redis_url: str,
    *,
    socket_timeout: float | None = None,
) -> aioredis.Redis:
    """Initialize the shared Redis client.

    *socket_timeout* caps every Redis command on the shared client when set;
    it defaults to ``None`` (redis-py's unbounded wait). The reconcile leases
    already bound their own round trips with ``asyncio.wait_for``, and a
    shared socket timeout aborts slow-but-successful unrelated commands
    (instance map, registry, drain stalls, rate limiter) with
    ``redis.exceptions.TimeoutError``.
    """
    global _client
    _client = aioredis.from_url(
        redis_url,
        decode_responses=True,
        socket_timeout=socket_timeout,
        socket_connect_timeout=5.0,
    )
    await _client.ping()
    return _client


async def close_redis() -> None:
    global _client
    if _client:
        await _client.aclose()
        _client = None
