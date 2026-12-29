"""infrastructure: concurrency admission counters against real Redis.

The admission and release Lua scripts are exercised against the live session
Redis, not a Python fake: the issue walk-through, release edge cases, Lua check
precedence, per-actor isolation, user limits, anonymous traffic and concurrent
admission races must hold with the real atomic scripts.
"""

from __future__ import annotations

import asyncio

import pytest

pytestmark = pytest.mark.infrastructure


async def _clear_concurrency_keys() -> None:
    from app.redis_state import redis_client

    r = redis_client()
    async for key in r.scan_iter(match="solar:concurrency:*"):
        await r.delete(key)


async def test_admission_walkthrough_and_release_against_real_redis(stack):
    from app.redis_state import close_redis, init_redis, redis_client
    from app.redis_state.concurrency import (
        COUNTER_TTL_S,
        REASON_IDEAL,
        ConcurrencyStore,
    )

    await init_redis(stack.db_env["redis"])
    store = ConcurrencyStore()
    try:
        await _clear_concurrency_keys()

        for actor in ("u1", "u2", "u3", "u4"):
            result = await store.try_admit("core", actor, ideal=8)
            assert result.allowed is True
            assert result.reason is None
        assert await store.get_model_active("core") == 4

        for index in range(3):
            result = await store.try_admit("core", "u5", ideal=8)
            assert result.allowed is True
            assert result.model_active == 4 + index
        assert await store.get_model_active("core") == 7
        assert await store.get_user_active("core", "u5") == 3

        first = await store.try_admit("core", "u6", ideal=8)
        second = await store.try_admit("core", "u6", ideal=8)
        assert first.allowed is True
        assert first.model_active == 7
        assert first.user_active == 0
        assert second.allowed is False
        assert second.reason == REASON_IDEAL
        assert second.model_active == 8
        assert second.user_active == 1

        seventh = await store.try_admit("core", "u7", ideal=8)
        assert seventh.allowed is True
        assert seventh.model_active == 8
        assert seventh.user_active == 0
        assert await store.get_model_active("core") == 9

        zero_active = await store.try_admit("core", "u8", ideal=8)
        assert zero_active.allowed is True
        assert zero_active.model_active == 9
        assert zero_active.user_active == 0
        denied_active = await store.try_admit("core", "u7", ideal=8)
        assert denied_active.allowed is False
        assert denied_active.reason == REASON_IDEAL
        assert await store.get_model_active("core") == 10

        r = redis_client()
        for key in (
            "solar:concurrency:model:core",
            "solar:concurrency:user:core:u8",
        ):
            ttl = await r.ttl(key)
            assert COUNTER_TTL_S - 60 <= ttl <= COUNTER_TTL_S

        await store.release("core", "u5")
        assert await store.get_model_active("core") == 9
        assert await store.get_user_active("core", "u5") == 2
        await store.release("core", "u5")
        assert await store.get_model_active("core") == 8
        assert await store.get_user_active("core", "u5") == 1
        await store.release("core", "u5")
        assert await store.get_model_active("core") == 7
        assert await store.get_user_active("core", "u5") == 0
        assert await r.exists("solar:concurrency:user:core:u5") == 0
    finally:
        await _clear_concurrency_keys()
        await close_redis()


async def test_release_deletes_zero_and_ignores_missing_keys(stack):
    from app.redis_state import close_redis, init_redis, redis_client
    from app.redis_state.concurrency import COUNTER_TTL_S, ConcurrencyStore

    await init_redis(stack.db_env["redis"])
    store = ConcurrencyStore()
    try:
        await _clear_concurrency_keys()
        r = redis_client()
        model_key = "solar:concurrency:model:core"
        actor_key = "solar:concurrency:user:core:key-a"
        never_key = "solar:concurrency:user:core:never"
        ghost_key = "solar:concurrency:user:core:ghost"

        await store.try_admit("core", "key-a")
        await store.release("core", "key-a")
        assert await r.exists(model_key) == 0
        assert await r.exists(actor_key) == 0
        assert await store.get_model_active("core") == 0
        assert await store.get_user_active("core", "key-a") == 0

        # Releasing a never-admitted actor, and over-releasing, are no-ops.
        await store.release("core", "never")
        await store.release("core", "key-a")
        assert await r.exists(model_key) == 0
        assert await r.exists(never_key) == 0
        assert await r.exists(actor_key) == 0

        # A missing actor key is not recreated while a live model key decrements.
        await r.set(model_key, 2, ex=COUNTER_TTL_S)
        await store.release("core", "ghost")
        assert await r.get(model_key) == "1"
        assert await r.exists(ghost_key) == 0
        await store.release("core", "ghost")
        assert await r.exists(model_key) == 0
        assert await r.exists(ghost_key) == 0
    finally:
        await _clear_concurrency_keys()
        await close_redis()


async def test_ttl_is_armed_at_key_creation_and_not_rearmed(stack):
    from app.redis_state import close_redis, init_redis, redis_client
    from app.redis_state.concurrency import (
        COUNTER_TTL_S,
        REASON_IDEAL,
        ConcurrencyStore,
    )

    await init_redis(stack.db_env["redis"])
    store = ConcurrencyStore()
    try:
        await _clear_concurrency_keys()
        r = redis_client()
        model_key = "solar:concurrency:model:core"
        actor_key = "solar:concurrency:user:core:key-a"

        first = await store.try_admit("core", "key-a")
        assert first.allowed is True
        for key in (model_key, actor_key):
            ttl = await r.ttl(key)
            assert COUNTER_TTL_S - 60 <= ttl <= COUNTER_TTL_S

        await r.expire(model_key, 30)
        await r.expire(actor_key, 30)

        # A later admission increments the existing keys without re-arming
        # their TTLs, so a leaked counter is reaped within one TTL of creation.
        second = await store.try_admit("core", "key-a")
        assert second.allowed is True
        for key in (model_key, actor_key):
            ttl = await r.ttl(key)
            assert 0 < ttl <= 30

        await r.expire(model_key, 30)
        await r.expire(actor_key, 30)
        denied = await store.try_admit("core", "key-a", ideal=1)
        assert denied.allowed is False
        assert denied.reason == REASON_IDEAL
        for key in (model_key, actor_key):
            ttl = await r.ttl(key)
            assert 0 < ttl <= 30
    finally:
        await _clear_concurrency_keys()
        await close_redis()


async def test_lua_precedence_denies_user_limit_before_ideal(stack):
    from app.redis_state import close_redis, init_redis
    from app.redis_state.concurrency import (
        REASON_USER_LIMIT,
        ConcurrencyStore,
    )

    await init_redis(stack.db_env["redis"])
    store = ConcurrencyStore()
    try:
        await _clear_concurrency_keys()
        admitted = await store.try_admit("core", "dual", ideal=1, user_limit=1)
        denied = await store.try_admit("core", "dual", ideal=1, user_limit=1)
        assert admitted.allowed is True
        assert denied.allowed is False
        assert denied.reason == REASON_USER_LIMIT
        assert denied.model_active == 1
        assert denied.user_active == 1
    finally:
        await _clear_concurrency_keys()
        await close_redis()


async def test_user_limits_and_anonymous_actor_against_real_redis(stack):
    from app.redis_state import close_redis, init_redis
    from app.redis_state.concurrency import (
        ANONYMOUS_ACTOR,
        REASON_USER_LIMIT,
        ConcurrencyStore,
    )

    await init_redis(stack.db_env["redis"])
    store = ConcurrencyStore()
    try:
        await _clear_concurrency_keys()

        first = await store.try_admit("wind", "key-a", user_limit=1)
        second = await store.try_admit("wind", "key-a", user_limit=1)
        other = await store.try_admit("wind", "key-b", user_limit=1)
        assert first.allowed is True
        assert second.allowed is False
        assert second.reason == REASON_USER_LIMIT
        assert other.allowed is True
        assert await store.get_model_active("wind") == 2
        assert await store.get_user_active("wind", "key-a") == 1
        assert await store.get_user_active("wind", "key-b") == 1

        anon_first = await store.try_admit("wind", ANONYMOUS_ACTOR, user_limit=1)
        anon_second = await store.try_admit("wind", ANONYMOUS_ACTOR, user_limit=1)
        assert anon_first.allowed is True
        assert anon_second.allowed is False
        assert anon_second.reason == REASON_USER_LIMIT
        assert await store.get_user_active("wind", ANONYMOUS_ACTOR) == 1
    finally:
        await _clear_concurrency_keys()
        await close_redis()


async def test_concurrent_admissions_have_exactly_one_winner(stack):
    from app.redis_state import close_redis, init_redis
    from app.redis_state.concurrency import (
        REASON_IDEAL,
        REASON_USER_LIMIT,
        ConcurrencyStore,
    )

    await init_redis(stack.db_env["redis"])
    store = ConcurrencyStore()
    try:
        await _clear_concurrency_keys()

        results = await asyncio.gather(
            *(store.try_admit("core", "same-actor", ideal=1) for _ in range(25))
        )
        assert sum(1 for result in results if result.allowed) == 1
        assert sum(1 for result in results if result.reason == REASON_IDEAL) == 24
        assert await store.get_model_active("core") == 1
        assert await store.get_user_active("core", "same-actor") == 1

        await _clear_concurrency_keys()
        limited_results = await asyncio.gather(
            *(store.try_admit("wind", "same-actor", user_limit=2) for _ in range(20))
        )
        assert sum(1 for result in limited_results if result.allowed) == 2
        assert (
            sum(1 for result in limited_results if result.reason == REASON_USER_LIMIT)
            == 18
        )
        assert await store.get_model_active("wind") == 2
        assert await store.get_user_active("wind", "same-actor") == 2
    finally:
        await _clear_concurrency_keys()
        await close_redis()
