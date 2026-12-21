"""infrastructure: real Redis checks the settle-extend Lua guard."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.infrastructure


async def test_settle_extend_script_preserves_a_longer_window(stack):
    """The real Lua script never shortens a longer settle TTL."""
    import redis.asyncio as aioredis

    from app.services.reconciliation import _SETTLE_EXTEND_SCRIPT, _SETTLE_PREFIX

    key = f"{_SETTLE_PREFIX}real-settle-test"
    r = aioredis.from_url(stack.db_env["redis"], decode_responses=True)
    try:
        await r.set(key, "1", px=60000)
        returned = await r.eval(_SETTLE_EXTEND_SCRIPT, 1, key, "1", 3000)
        assert int(returned) > 50000
        ttl_ms = await r.pttl(key)
        assert ttl_ms > 50000

        await r.pexpire(key, 1000)
        returned = await r.eval(_SETTLE_EXTEND_SCRIPT, 1, key, "1", 10000)
        assert int(returned) == 10000
        ttl_ms = await r.pttl(key)
        assert ttl_ms > 9000
    finally:
        await r.delete(key)
        await r.aclose()
