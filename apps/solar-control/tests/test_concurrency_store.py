"""Tests for the Redis concurrency admission store.

Store tests run against a dict-based fake Redis that records the exact Lua
script, keys and arguments and mirrors the script's counter semantics; the
walk-through and boundary tests drive ``ConcurrencyStore.try_admit`` through
that fake. The real Lua scripts are exercised against Redis in
``tests_integration/infrastructure/test_concurrency_admission.py``.
"""

from fnmatch import fnmatchcase
from unittest.mock import patch

import pytest

from app.redis_state.concurrency import (
    _ADMIT_SCRIPT,
    _RELEASE_SCRIPT,
    ANONYMOUS_ACTOR,
    COUNTER_TTL_S,
    MODEL_PREFIX,
    REASON_IDEAL,
    REASON_USER_LIMIT,
    USER_PREFIX,
    AdmissionResult,
    ConcurrencyStore,
)


class _FakeRedis:
    """Dict-backed Redis implementing the two concurrency Lua scripts."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.eval_calls: list[tuple[str, int, tuple[str, ...]]] = []
        self.ghost_scan_keys: list[str] = []
        self.mget_calls: list[tuple[str, ...]] = []

    async def eval(self, script: str, numkeys: int, *args: str) -> list[object]:
        self.eval_calls.append((script, numkeys, args))
        if script == _ADMIT_SCRIPT:
            return self._admit(numkeys, args)
        if script == _RELEASE_SCRIPT:
            return self._release(numkeys, args)
        raise AssertionError("unexpected Lua script")

    def _admit(self, numkeys: int, args: tuple[str, ...]) -> list[object]:
        assert numkeys == 2
        model_key, user_key, ideal_raw, user_limit_raw, ttl_raw = args
        model_active = int(self.values.get(model_key, "0") or 0)
        user_active = int(self.values.get(user_key, "0") or 0)
        if user_limit_raw != "" and user_active >= int(user_limit_raw):
            return [0, "user_limit", model_active, user_active]
        if ideal_raw != "" and model_active >= int(ideal_raw) and user_active > 0:
            return [0, "ideal", model_active, user_active]
        self.values[model_key] = str(model_active + 1)
        self.values[user_key] = str(user_active + 1)
        # Every allowed admission arms both TTLs, matching the Lua script.
        self.ttls[model_key] = int(ttl_raw)
        self.ttls[user_key] = int(ttl_raw)
        return [1, "", model_active, user_active]

    def _release(self, numkeys: int, args: tuple[str, ...]) -> list[object]:
        assert numkeys == 2
        remaining: list[object] = []
        for key in args:
            current = int(self.values.get(key, "0") or 0)
            if current <= 0:
                remaining.append(0)
            elif current == 1:
                self.values.pop(key, None)
                self.ttls.pop(key, None)
                remaining.append(0)
            else:
                self.values[key] = str(current - 1)
                remaining.append(current - 1)
        return remaining

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def mget(self, keys: list[str]) -> list[str | None]:
        self.mget_calls.append(tuple(keys))
        return [self.values.get(key) for key in keys]

    async def scan_iter(self, match: str):
        for key in [*self.values, *self.ghost_scan_keys]:
            if fnmatchcase(key, match):
                yield key


@pytest.fixture
def fake_redis():
    return _FakeRedis()


def _patched(fake: _FakeRedis):
    return patch("app.redis_state.concurrency.redis_client", return_value=fake)


async def _admit_with_counters(
    fake_redis: _FakeRedis,
    *,
    model_active: int,
    user_active: int,
    ideal: int | None = None,
    user_limit: int | None = None,
) -> AdmissionResult:
    """Seed the counters and drive one admission through the fake Lua script."""
    fake_redis.values = {
        f"{MODEL_PREFIX}core": str(model_active),
        f"{USER_PREFIX}core:key-1": str(user_active),
    }
    store = ConcurrencyStore()
    with _patched(fake_redis):
        return await store.try_admit(
            "core", "key-1", ideal=ideal, user_limit=user_limit
        )


@pytest.mark.asyncio
async def test_issue_walkthrough_ideal_eight(fake_redis):
    """Issue example: 4 users x 1, a 3-request key, then boundary traffic."""
    store = ConcurrencyStore()
    with _patched(fake_redis):
        for actor in ("u1", "u2", "u3", "u4"):
            result = await store.try_admit("core", actor, ideal=8)
            assert result.allowed is True
            assert result.reason is None
        assert await store.get_model_active("core") == 4

        for _ in range(3):
            result = await store.try_admit("core", "u5", ideal=8)
            assert result.allowed is True
            assert result.reason is None
        assert await store.get_model_active("core") == 7
        assert await store.get_user_active("core", "u5") == 3

        first = await store.try_admit("core", "u6", ideal=8)
        second = await store.try_admit("core", "u6", ideal=8)
        assert first.allowed is True
        assert first.reason is None
        assert second == AdmissionResult(
            allowed=False, reason=REASON_IDEAL, model_active=8, user_active=1
        )
        assert await store.get_model_active("core") == 8
        assert await store.get_user_active("core", "u6") == 1

        seventh = await store.try_admit("core", "u7", ideal=8)
        assert seventh.allowed is True
        assert await store.get_model_active("core") == 9

        # At 9 active, a zero-active key still gets its first request admitted.
        eighth = await store.try_admit("core", "u8", ideal=8)
        assert eighth.allowed is True
        assert await store.get_model_active("core") == 10
        # Keys with active calls are denied at or above the ideal.
        denied_u7 = await store.try_admit("core", "u7", ideal=8)
        denied_u8 = await store.try_admit("core", "u8", ideal=8)
        assert denied_u7 == AdmissionResult(
            allowed=False, reason=REASON_IDEAL, model_active=10, user_active=1
        )
        assert denied_u8 == AdmissionResult(
            allowed=False, reason=REASON_IDEAL, model_active=10, user_active=1
        )


@pytest.mark.asyncio
async def test_try_admit_user_limit_boundaries_and_precedence(fake_redis):
    cases = [
        # (model_active, user_active, ideal, user_limit, allowed, reason)
        (0, 0, None, 1, True, None),
        (0, 1, None, 1, False, REASON_USER_LIMIT),
        # User check runs first when both checks would deny.
        (8, 1, 8, 1, False, REASON_USER_LIMIT),
        # At the ideal with no active calls, the first-request rule still admits.
        (8, 0, 8, 1, True, None),
        # Below the user limit, the model ideal check applies.
        (8, 1, 8, 5, False, REASON_IDEAL),
        (0, 2, 8, 2, False, REASON_USER_LIMIT),
    ]
    for model_active, user_active, ideal, user_limit, allowed, reason in cases:
        result = await _admit_with_counters(
            fake_redis,
            model_active=model_active,
            user_active=user_active,
            ideal=ideal,
            user_limit=user_limit,
        )
        assert result == AdmissionResult(
            allowed=allowed,
            reason=reason,
            model_active=model_active,
            user_active=user_active,
        )


@pytest.mark.asyncio
async def test_try_admit_unlimited_and_ideal_boundary(fake_redis):
    cases = [
        # (model_active, user_active, ideal, user_limit, allowed, reason)
        (100, 100, None, None, True, None),
        (7, 0, 8, None, True, None),
        (7, 3, 8, None, True, None),
        (8, 1, 8, None, False, REASON_IDEAL),
        (8, 0, 8, None, True, None),
        (8, 1, None, None, True, None),
        (1, 1, 1, None, False, REASON_IDEAL),
    ]
    for model_active, user_active, ideal, user_limit, allowed, reason in cases:
        result = await _admit_with_counters(
            fake_redis,
            model_active=model_active,
            user_active=user_active,
            ideal=ideal,
            user_limit=user_limit,
        )
        assert result == AdmissionResult(
            allowed=allowed,
            reason=reason,
            model_active=model_active,
            user_active=user_active,
        )


def test_admit_script_contract_pins_the_mirrored_admission_rule():
    """The Lua admission script must keep the logic the dict-backed fake implements.

    The walk-through and boundary tests run the store against the dict-backed
    fake, so a Lua edit that reordered the checks, dropped the zero-active
    exception, or incremented before denying would otherwise pass every
    non-Docker unit test. Exact substrings from the current script make that
    edit fail here; update this test together with an intentional change.
    """
    script = _ADMIT_SCRIPT

    user_limit_check = (
        "if user_limit ~= '' and user_active >= tonumber(user_limit) then\n"
        f"    return {{0, '{REASON_USER_LIMIT}', model_active, user_active}}\n"
        "end"
    )
    ideal_check = (
        "if ideal ~= '' and model_active >= tonumber(ideal) "
        "and user_active > 0 then\n"
        f"    return {{0, '{REASON_IDEAL}', model_active, user_active}}\n"
        "end"
    )

    # The user limit denies at >= first; the ideal check follows and carries
    # the zero-active first-request exception. Both return the store's reason
    # constants.
    assert user_limit_check in script
    assert ideal_check in script
    assert script.index(user_limit_check) < script.index(ideal_check)

    increments = "redis.call('incr', KEYS[1])\nredis.call('incr', KEYS[2])"
    expires = (
        "local ttl = tonumber(ARGV[3])\n"
        "redis.call('expire', KEYS[1], ttl)\n"
        "redis.call('expire', KEYS[2], ttl)"
    )

    # Both denials return before any counter is incremented.
    assert increments in script
    assert script.index(ideal_check) < script.index(increments)
    assert script.count("redis.call('incr'") == 2

    # An allowed admission increments both buckets and arms both TTLs from the
    # TTL argument, then returns the pre-admission counts.
    assert expires in script
    assert script.index(increments) < script.index(expires)
    assert script.count("redis.call('expire'") == 2
    assert script.index(expires) < script.index(
        "return {1, '', model_active, user_active}"
    )

    # The argument slots the store passes: ideal, user limit, TTL.
    assert "local ideal = ARGV[1]" in script
    assert "local user_limit = ARGV[2]" in script


def test_release_script_contract_never_creates_or_negatives_a_counter():
    """The Lua release script must keep the guards the fake ``_release`` mirrors.

    Missing counters read as 0, a counter already at 0 is left alone, a counter
    at 1 is deleted instead of left at 0, and nothing in the script can create
    or increment a key.
    """
    script = _RELEASE_SCRIPT

    assert "local current = tonumber(redis.call('get', key) or '0') or 0" in script
    assert "if current <= 0 then\n        return\n    end" in script
    assert (
        "if current == 1 then\n        redis.call('del', key)\n        return\n    end"
    ) in script
    assert script.count("redis.call('decr', key)") == 1
    decr_at = script.index("redis.call('decr', key)")
    assert script.index("if current <= 0 then") < decr_at
    assert script.index("if current == 1 then") < decr_at
    # Both buckets are released; nothing in the script can create a missing key.
    assert "release(KEYS[1])\nrelease(KEYS[2])" in script
    assert "'incr'" not in script
    assert "'set'" not in script


@pytest.mark.asyncio
async def test_store_admit_passes_keys_arguments_and_ttl(fake_redis):
    store = ConcurrencyStore()
    with _patched(fake_redis):
        result = await store.try_admit("qwen3.6:35b", "key-1", ideal=8, user_limit=2)

    assert result == AdmissionResult(
        allowed=True, reason=None, model_active=0, user_active=0
    )
    assert COUNTER_TTL_S == 3600
    assert len(fake_redis.eval_calls) == 1
    script, numkeys, args = fake_redis.eval_calls[0]
    assert script == _ADMIT_SCRIPT
    assert numkeys == 2
    assert args == (
        f"{MODEL_PREFIX}qwen3.6:35b",
        f"{USER_PREFIX}qwen3.6:35b:key-1",
        "8",
        "2",
        str(COUNTER_TTL_S),
    )
    assert args[-1] == "3600"
    assert fake_redis.ttls == {
        f"{MODEL_PREFIX}qwen3.6:35b": 3600,
        f"{USER_PREFIX}qwen3.6:35b:key-1": 3600,
    }


@pytest.mark.asyncio
async def test_store_admit_refreshes_both_ttls_on_allowed_and_not_on_denied(fake_redis):
    store = ConcurrencyStore()
    model_key = "solar:concurrency:model:core"
    actor_key = "solar:concurrency:user:core:key-a"
    with _patched(fake_redis):
        first = await store.try_admit("core", "key-a")
        assert first.allowed is True
        # Age both keys so a refreshed TTL is distinct from the creation TTL.
        fake_redis.ttls = {model_key: 60, actor_key: 60}

        second = await store.try_admit("core", "key-a")
        assert second.allowed is True
        assert fake_redis.ttls == {model_key: 3600, actor_key: 3600}

        fake_redis.ttls = {model_key: 60, actor_key: 60}
        denied = await store.try_admit("core", "key-a", ideal=1)
        assert denied.allowed is False
        assert denied.reason == "ideal"
        # A denied admission neither increments nor re-arms the TTLs.
        assert fake_redis.ttls == {model_key: 60, actor_key: 60}

    assert fake_redis.values == {model_key: "2", actor_key: "2"}


@pytest.mark.asyncio
async def test_store_walkthrough_ideal_eight_through_admission(fake_redis):
    """Issue walk-through driven through the store, mirroring the Lua script."""
    store = ConcurrencyStore()
    with _patched(fake_redis):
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
        assert first == AdmissionResult(
            allowed=True, reason=None, model_active=7, user_active=0
        )
        assert second == AdmissionResult(
            allowed=False, reason="ideal", model_active=8, user_active=1
        )

        seventh = await store.try_admit("core", "u7", ideal=8)
        assert seventh == AdmissionResult(
            allowed=True, reason=None, model_active=8, user_active=0
        )
        assert await store.get_model_active("core") == 9

        # At 9 active, a zero-active key still gets its first request admitted.
        zero_active = await store.try_admit("core", "u8", ideal=8)
        assert zero_active == AdmissionResult(
            allowed=True, reason=None, model_active=9, user_active=0
        )
        # Keys with active calls are denied at or above the ideal.
        denied_active = await store.try_admit("core", "u7", ideal=8)
        assert denied_active == AdmissionResult(
            allowed=False, reason="ideal", model_active=10, user_active=1
        )
        assert await store.get_model_active("core") == 10


@pytest.mark.asyncio
async def test_store_admit_with_unlimited_policy_passes_empty_limits(fake_redis):
    store = ConcurrencyStore()
    with _patched(fake_redis):
        result = await store.try_admit("core", ANONYMOUS_ACTOR)

    assert result.allowed is True
    assert ANONYMOUS_ACTOR == "anonymous"
    assert fake_redis.eval_calls[0][2] == (
        "solar:concurrency:model:core",
        "solar:concurrency:user:core:anonymous",
        "",
        "",
        "3600",
    )


@pytest.mark.asyncio
async def test_store_reports_denied_results_and_pre_admission_counts(fake_redis):
    store = ConcurrencyStore()
    with _patched(fake_redis):
        first = await store.try_admit("core", "key-1", ideal=1)
        denied = await store.try_admit("core", "key-1", ideal=1)
        other = await store.try_admit("core", "key-2", ideal=2)
        limited = await store.try_admit("core", "key-2", user_limit=1)

    assert first == AdmissionResult(
        allowed=True, reason=None, model_active=0, user_active=0
    )
    assert denied == AdmissionResult(
        allowed=False, reason="ideal", model_active=1, user_active=1
    )
    assert other == AdmissionResult(
        allowed=True, reason=None, model_active=1, user_active=0
    )
    assert limited == AdmissionResult(
        allowed=False, reason="user_limit", model_active=2, user_active=1
    )
    assert fake_redis.values == {
        "solar:concurrency:model:core": "2",
        "solar:concurrency:user:core:key-1": "1",
        "solar:concurrency:user:core:key-2": "1",
    }


@pytest.mark.asyncio
async def test_store_actors_are_isolated(fake_redis):
    store = ConcurrencyStore()
    with _patched(fake_redis):
        a1 = await store.try_admit("core", "key-a", user_limit=1)
        a2 = await store.try_admit("core", "key-a", user_limit=1)
        b1 = await store.try_admit("core", "key-b", user_limit=1)

    assert a1.allowed is True
    assert a2 == AdmissionResult(
        allowed=False, reason="user_limit", model_active=1, user_active=1
    )
    assert b1.allowed is True
    assert fake_redis.values == {
        "solar:concurrency:model:core": "2",
        "solar:concurrency:user:core:key-a": "1",
        "solar:concurrency:user:core:key-b": "1",
    }


@pytest.mark.asyncio
async def test_store_ideal_admits_first_request_of_each_actor(fake_redis):
    store = ConcurrencyStore()
    with _patched(fake_redis):
        a1 = await store.try_admit("core", "key-a", ideal=1)
        a2 = await store.try_admit("core", "key-a", ideal=1)
        b1 = await store.try_admit("core", "key-b", ideal=1)
        b2 = await store.try_admit("core", "key-b", ideal=1)

    assert a1.allowed is True
    assert a2.allowed is False and a2.reason == "ideal"
    assert b1.allowed is True
    assert b2.allowed is False and b2.reason == "ideal"
    assert fake_redis.values["solar:concurrency:model:core"] == "2"


@pytest.mark.asyncio
async def test_store_release_decrements_deletes_and_ignores_missing(fake_redis):
    store = ConcurrencyStore()
    with _patched(fake_redis):
        await store.try_admit("core", "key-a")
        await store.try_admit("core", "key-a")
        await store.try_admit("core", "key-b")

        await store.release("core", "key-a")
        assert fake_redis.values == {
            "solar:concurrency:model:core": "2",
            "solar:concurrency:user:core:key-a": "1",
            "solar:concurrency:user:core:key-b": "1",
        }
        await store.release("core", "key-a")
        assert fake_redis.values == {
            "solar:concurrency:model:core": "1",
            "solar:concurrency:user:core:key-b": "1",
        }
        await store.release("core", "key-b")
        assert fake_redis.values == {}
        await store.release("core", "key-b")
        assert fake_redis.values == {}

    assert len(fake_redis.eval_calls) == 7
    script, numkeys, args = fake_redis.eval_calls[-1]
    assert script == _RELEASE_SCRIPT
    assert numkeys == 2
    assert args == (
        "solar:concurrency:model:core",
        "solar:concurrency:user:core:key-b",
    )


@pytest.mark.asyncio
async def test_store_release_does_not_recreate_an_expired_actor_key(fake_redis):
    fake_redis.values = {"solar:concurrency:model:core": "2"}
    store = ConcurrencyStore()
    with _patched(fake_redis):
        await store.release("core", "key-a")

    assert fake_redis.values == {"solar:concurrency:model:core": "1"}
    assert fake_redis.values.get("solar:concurrency:user:core:key-a") is None


@pytest.mark.asyncio
async def test_store_get_active_counts(fake_redis):
    store = ConcurrencyStore()
    with _patched(fake_redis):
        assert await store.get_model_active("core") == 0
        assert await store.get_user_active("core", "key-1") == 0
        await store.try_admit("core", "key-1")
        await store.try_admit("core", "key-1")
        await store.try_admit("wind", "key-2")
        assert await store.get_model_active("core") == 2
        assert await store.get_user_active("core", "key-1") == 2
        assert await store.get_user_active("core", "key-2") == 0
        assert await store.get_model_active("wind") == 1
        assert await store.get_model_active("missing") == 0


@pytest.mark.asyncio
async def test_list_model_active_strips_prefix_and_is_colon_safe(fake_redis):
    # Insertion order (wind, core, ...) differs from sorted order so the
    # sorted-output assertion fails if sorting is dropped.
    fake_redis.values = {
        "solar:concurrency:model:wind": "3",
        "solar:concurrency:model:core": "2",
        "solar:concurrency:model:qwen3.6:35b": "1",
        "solar:concurrency:model:zero": "0",
        "solar:concurrency:user:core:key-1": "3",
    }
    fake_redis.ghost_scan_keys = ["solar:concurrency:model:ghost"]
    store = ConcurrencyStore()
    with _patched(fake_redis):
        active = await store.list_model_active()

    assert active == {"core": 2, "qwen3.6:35b": 1, "wind": 3}
    assert list(active) == ["core", "qwen3.6:35b", "wind"]
    assert len(fake_redis.mget_calls) == 1
    assert set(fake_redis.mget_calls[0]) == {
        "solar:concurrency:model:wind",
        "solar:concurrency:model:core",
        "solar:concurrency:model:qwen3.6:35b",
        "solar:concurrency:model:zero",
        "solar:concurrency:model:ghost",
    }


@pytest.mark.asyncio
async def test_list_model_active_empty(fake_redis):
    store = ConcurrencyStore()
    with _patched(fake_redis):
        assert await store.list_model_active() == {}
    assert fake_redis.mget_calls == []


def test_concurrency_store_is_exported_from_package():
    from app import redis_state
    from app.redis_state.concurrency import concurrency_store

    assert redis_state.concurrency_store is concurrency_store
    assert "concurrency_store" in redis_state.__all__
