"""infrastructure: volatile Redis cleanup clears all reconcile coordination keys."""

from __future__ import annotations

import pytest
from conftest import _flush_volatile_redis

pytestmark = pytest.mark.infrastructure

_RECONCILE_PREFIXES = (
    "solar:reconcile:lock:",
    "solar:reconcile:settle:",
    "solar:reconcile:displace-cooldown:",
    "solar:reconcile:instance:",
)


async def test_flush_volatile_redis_removes_reconcile_keys(stack):
    """No reconcile lease, settle, cooldown or claim key leaks across tests."""
    import redis.asyncio as aioredis

    keys = [f"{prefix}cleanup-test" for prefix in _RECONCILE_PREFIXES]
    r = aioredis.from_url(stack.db_env["redis"], decode_responses=True)
    try:
        for key in keys:
            await r.set(key, "holder-token", px=30000)
        assert await r.exists(*keys) == len(keys)

        await _flush_volatile_redis(stack.db_env["redis"])

        assert await r.exists(*keys) == 0
    finally:
        await r.delete(*keys)
        await r.aclose()
