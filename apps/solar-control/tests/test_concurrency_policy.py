"""Tests for effective concurrency policy resolution and its Redis cache."""

import json
import logging
from contextlib import contextmanager
from fnmatch import fnmatchcase
from unittest.mock import AsyncMock, patch

import pytest

from app.database.api_keys import ApiKey
from app.database.concurrency import ConcurrencyGroup, ConcurrencyIdeal
from app.services import concurrency_policy
from app.services.concurrency_policy import (
    POLICY_CACHE_PREFIX,
    POLICY_CACHE_TTL_S,
    EffectivePolicy,
    invalidate_concurrency_policy,
    resolve_effective_limit,
    resolve_policy,
)


class _FakeRedis:
    """Minimal async Redis shim for policy cache tests."""

    def __init__(
        self,
        *,
        fail_get: bool = False,
        fail_set: bool = False,
        fail_scan: bool = False,
    ) -> None:
        self.stored: dict[str, str] = {}
        self.gets: list[str] = []
        self.sets: list[tuple[str, str, int | None]] = []
        self.scan_matches: list[str] = []
        self.deleted: list[str] = []
        self.fail_get = fail_get
        self.fail_set = fail_set
        self.fail_scan = fail_scan

    async def get(self, key: str) -> str | None:
        if self.fail_get:
            raise RuntimeError("redis down")
        self.gets.append(key)
        return self.stored.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        if self.fail_set:
            raise RuntimeError("redis down")
        self.sets.append((key, value, ex))
        self.stored[key] = value
        return True

    async def scan_iter(self, match: str = "*"):
        if self.fail_scan:
            raise RuntimeError("redis down")
        self.scan_matches.append(match)
        for key in list(self.stored):
            if fnmatchcase(key, match):
                yield key

    async def delete(self, *keys: str) -> int:
        self.deleted.extend(keys)
        for key in keys:
            self.stored.pop(key, None)
        return len(keys)


def _api_key(**overrides) -> ApiKey:
    values = {"endpoint_id": "ep-1", "name": "key-a"}
    values.update(overrides)
    return ApiKey(**values)


def _group(**overrides) -> ConcurrencyGroup:
    values = {"name": "team-a"}
    values.update(overrides)
    return ConcurrencyGroup(**values)


@contextmanager
def _dbs(*, ideal=None, key=None, group=None):
    with (
        patch(
            "app.services.concurrency_policy.concurrency_ideal_db.get",
            new=AsyncMock(return_value=ideal),
        ) as ideal_get,
        patch(
            "app.services.concurrency_policy.api_key_db.get",
            new=AsyncMock(return_value=key),
        ) as key_get,
        patch(
            "app.services.concurrency_policy.concurrency_group_db.get",
            new=AsyncMock(return_value=group),
        ) as group_get,
    ):
        yield ideal_get, key_get, group_get


@pytest.mark.parametrize(
    ("overrides", "group_limits", "alias", "expected"),
    [
        ({"core": 2}, {"core": 5}, "core", 2),
        ({"core": None}, {"core": 5}, "core", None),
        ({}, {"core": 5}, "core", 5),
        ({}, {"wind": 5}, "core", None),
        ({"wind": 4}, {"core": 5}, "core", 5),
    ],
)
def test_resolve_effective_limit_precedence(overrides, group_limits, alias, expected):
    key = _api_key(concurrency_overrides=overrides)
    group = _group(limits=group_limits)
    assert resolve_effective_limit(key, group, alias) is expected


def test_resolve_effective_limit_missing_key_or_group_is_unlimited():
    assert resolve_effective_limit(None, None, "core") is None
    group = _group(limits={"core": 5})
    assert resolve_effective_limit(None, group, "core") == 5
    key = _api_key(concurrency_overrides={"core": 2})
    assert resolve_effective_limit(key, None, "core") == 2
    assert resolve_effective_limit(key, None, "wind") is None


@pytest.mark.asyncio
async def test_anonymous_policy_has_ideal_without_user_limit_and_is_cached():
    fake = _FakeRedis()
    ideal = ConcurrencyIdeal(alias="core", ideal=8)
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        _dbs(ideal=ideal) as (ideal_get, key_get, group_get),
    ):
        policy = await resolve_policy(None, "core")

    assert policy == EffectivePolicy(ideal=8, user_limit=None)
    ideal_get.assert_awaited_once_with("core")
    key_get.assert_not_awaited()
    group_get.assert_not_awaited()
    assert len(fake.sets) == 1
    key, raw, ex = fake.sets[0]
    assert key == "solar:concurrency:policy:anonymous:core"
    assert json.loads(raw) == {"ideal": 8, "user_limit": None}
    assert ex == POLICY_CACHE_TTL_S == 30


@pytest.mark.asyncio
async def test_api_key_policy_uses_group_and_override_and_caches():
    fake = _FakeRedis()
    key = _api_key(
        id="key-1",
        concurrency_group_id="group-1",
        concurrency_overrides={"core": 2},
    )
    group = _group(id="group-1", limits={"core": 5, "wind": 3})
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        _dbs(ideal=ConcurrencyIdeal(alias="core", ideal=8), key=key, group=group) as (
            ideal_get,
            key_get,
            group_get,
        ),
    ):
        policy = await resolve_policy("key-1", "core")

    assert policy == EffectivePolicy(ideal=8, user_limit=2)
    ideal_get.assert_awaited_once_with("core")
    key_get.assert_awaited_once_with("key-1")
    group_get.assert_awaited_once_with("group-1")
    assert len(fake.sets) == 1
    key, raw, ex = fake.sets[0]
    assert key == "solar:concurrency:policy:key-1:core"
    assert json.loads(raw) == {"ideal": 8, "user_limit": 2}
    assert ex == POLICY_CACHE_TTL_S


@pytest.mark.asyncio
async def test_api_key_without_override_falls_back_to_group_limit():
    fake = _FakeRedis()
    key = _api_key(id="key-1", concurrency_group_id="group-1")
    group = _group(id="group-1", limits={"core": 5})
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        _dbs(ideal=None, key=key, group=group),
    ):
        policy = await resolve_policy("key-1", "core")

    assert policy == EffectivePolicy(ideal=None, user_limit=5)


@pytest.mark.asyncio
async def test_api_key_override_none_means_unlimited_even_with_group_limit():
    fake = _FakeRedis()
    key = _api_key(
        id="key-1",
        concurrency_group_id="group-1",
        concurrency_overrides={"core": None},
    )
    group = _group(id="group-1", limits={"core": 5})
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        _dbs(ideal=None, key=key, group=group),
    ):
        policy = await resolve_policy("key-1", "core")

    assert policy == EffectivePolicy(ideal=None, user_limit=None)


@pytest.mark.asyncio
async def test_missing_api_key_skips_group_and_returns_ideal_only():
    fake = _FakeRedis()
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        _dbs(ideal=ConcurrencyIdeal(alias="core", ideal=4), key=None) as (
            ideal_get,
            key_get,
            group_get,
        ),
    ):
        policy = await resolve_policy("missing-key", "core")

    assert policy == EffectivePolicy(ideal=4, user_limit=None)
    ideal_get.assert_awaited_once_with("core")
    key_get.assert_awaited_once_with("missing-key")
    group_get.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_group_returns_unlimited_without_override():
    fake = _FakeRedis()
    key = _api_key(id="key-1", concurrency_group_id="group-missing")
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        _dbs(ideal=None, key=key, group=None) as (ideal_get, key_get, group_get),
    ):
        policy = await resolve_policy("key-1", "core")

    assert policy == EffectivePolicy(ideal=None, user_limit=None)
    ideal_get.assert_awaited_once_with("core")
    key_get.assert_awaited_once_with("key-1")
    group_get.assert_awaited_once_with("group-missing")


@pytest.mark.asyncio
async def test_missing_ideal_row_yields_none_ideal_and_caches():
    fake = _FakeRedis()
    alias = "qwen3.6:35b"
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        _dbs(ideal=None, key=None) as (ideal_get, key_get, group_get),
    ):
        policy = await resolve_policy(None, alias)

    assert policy == EffectivePolicy(ideal=None, user_limit=None)
    ideal_get.assert_awaited_once_with(alias)
    key_get.assert_not_awaited()
    group_get.assert_not_awaited()
    assert fake.sets[0][0] == f"solar:concurrency:policy:anonymous:{alias}"
    assert json.loads(fake.sets[0][1]) == {"ideal": None, "user_limit": None}


@pytest.mark.asyncio
async def test_cache_hit_skips_database_lookups():
    fake = _FakeRedis()
    fake.stored["solar:concurrency:policy:key-1:core"] = json.dumps(
        {"ideal": 8, "user_limit": 3}
    )
    ideal_get = AsyncMock(side_effect=AssertionError("DB should not be hit"))
    key_get = AsyncMock(side_effect=AssertionError("DB should not be hit"))
    group_get = AsyncMock(side_effect=AssertionError("DB should not be hit"))
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        patch(
            "app.services.concurrency_policy.concurrency_ideal_db.get",
            new=ideal_get,
        ),
        patch("app.services.concurrency_policy.api_key_db.get", new=key_get),
        patch(
            "app.services.concurrency_policy.concurrency_group_db.get",
            new=group_get,
        ),
    ):
        policy = await resolve_policy("key-1", "core")

    assert policy == EffectivePolicy(ideal=8, user_limit=3)
    ideal_get.assert_not_awaited()
    key_get.assert_not_awaited()
    group_get.assert_not_awaited()
    assert fake.sets == []


@pytest.mark.asyncio
async def test_invalidation_forces_refetch_and_cache_ttl_is_pinned():
    fake = _FakeRedis()
    key = _api_key(id="key-1")
    ideal_get = AsyncMock(return_value=ConcurrencyIdeal(alias="core", ideal=8))
    key_get = AsyncMock(return_value=key)
    group_get = AsyncMock(return_value=None)
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        patch(
            "app.services.concurrency_policy.concurrency_ideal_db.get",
            new=ideal_get,
        ),
        patch("app.services.concurrency_policy.api_key_db.get", new=key_get),
        patch(
            "app.services.concurrency_policy.concurrency_group_db.get",
            new=group_get,
        ),
    ):
        first = await resolve_policy("key-1", "core")
        second = await resolve_policy("key-1", "core")
        assert first == second == EffectivePolicy(ideal=8, user_limit=None)
        assert ideal_get.await_count == 1
        assert key_get.await_count == 1

        await invalidate_concurrency_policy()
        assert fake.scan_matches == [f"{POLICY_CACHE_PREFIX}*"]
        assert fake.deleted == ["solar:concurrency:policy:key-1:core"]
        assert fake.stored == {}
        assert POLICY_CACHE_PREFIX == "solar:concurrency:policy:"

        third = await resolve_policy("key-1", "core")

    assert third == EffectivePolicy(ideal=8, user_limit=None)
    assert ideal_get.await_count == 2
    assert key_get.await_count == 2
    assert fake.sets[0][2] == POLICY_CACHE_TTL_S == 30


@pytest.mark.asyncio
async def test_invalidation_logs_warning_when_redis_fails():
    fake = _FakeRedis(fail_scan=True)
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        patch("app.services.concurrency_policy.logger.warning") as warning,
    ):
        await invalidate_concurrency_policy()

    warning.assert_called_once()
    assert "Failed to invalidate concurrency policy cache" in warning.call_args.args[0]


@pytest.mark.asyncio
async def test_redis_failure_fails_open_and_logs_once(monkeypatch):
    monkeypatch.setattr(concurrency_policy, "_WARNED_FAILURE", False)
    fake = _FakeRedis(fail_get=True)
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        patch("app.services.concurrency_policy.logger.warning") as warning,
        _dbs(
            ideal=ConcurrencyIdeal(alias="core", ideal=8), key=_api_key(id="key-1")
        ) as (ideal_get, key_get, group_get),
    ):
        first = await resolve_policy("key-1", "core")
        second = await resolve_policy("key-1", "core")

    assert first == EffectivePolicy(ideal=None, user_limit=None)
    assert second == EffectivePolicy(ideal=None, user_limit=None)
    ideal_get.assert_not_awaited()
    key_get.assert_not_awaited()
    group_get.assert_not_awaited()
    assert warning.call_count == 1


@pytest.mark.asyncio
async def test_fail_open_warning_records_exception_info(monkeypatch, caplog):
    monkeypatch.setattr(concurrency_policy, "_WARNED_FAILURE", False)
    fake = _FakeRedis(fail_get=True)
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        caplog.at_level(logging.WARNING, logger="app.services.concurrency_policy"),
    ):
        policy = await resolve_policy("key-1", "core")

    assert policy == EffectivePolicy(ideal=None, user_limit=None)
    records = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and record.name == "app.services.concurrency_policy"
    ]
    assert len(records) == 1
    assert "Concurrency policy unavailable" in records[0].getMessage()
    assert records[0].exc_info is not None


@pytest.mark.asyncio
async def test_database_failure_fails_open_without_raising(monkeypatch):
    monkeypatch.setattr(concurrency_policy, "_WARNED_FAILURE", False)
    fake = _FakeRedis()
    ideal_get = AsyncMock(side_effect=RuntimeError("db down"))
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        patch(
            "app.services.concurrency_policy.concurrency_ideal_db.get",
            new=ideal_get,
        ),
        patch("app.services.concurrency_policy.logger.warning") as warning,
    ):
        policy = await resolve_policy("key-1", "core")

    assert policy == EffectivePolicy(ideal=None, user_limit=None)
    assert warning.call_count == 1
    assert fake.stored == {}


@pytest.mark.asyncio
async def test_cache_write_failure_still_returns_resolved_policy(monkeypatch):
    monkeypatch.setattr(concurrency_policy, "_WARNED_CACHE_WRITE_FAILURE", False)
    fake = _FakeRedis(fail_set=True)
    key = _api_key(id="key-1", concurrency_overrides={"core": 2})
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        _dbs(ideal=ConcurrencyIdeal(alias="core", ideal=8), key=key) as (
            ideal_get,
            key_get,
            group_get,
        ),
    ):
        policy = await resolve_policy("key-1", "core")

    assert policy == EffectivePolicy(ideal=8, user_limit=2)
    ideal_get.assert_awaited_once_with("core")
    key_get.assert_awaited_once_with("key-1")
    group_get.assert_not_awaited()
    assert fake.stored == {}


@pytest.mark.asyncio
async def test_cache_write_failure_still_resolves_when_raise_on_error(monkeypatch):
    monkeypatch.setattr(concurrency_policy, "_WARNED_CACHE_WRITE_FAILURE", False)
    fake = _FakeRedis(fail_set=True)
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        _dbs(ideal=ConcurrencyIdeal(alias="core", ideal=8)),
    ):
        policy = await resolve_policy(None, "core", raise_on_error=True)

    assert policy == EffectivePolicy(ideal=8, user_limit=None)


@pytest.mark.asyncio
async def test_cache_write_failure_does_not_consume_fail_open_warning(monkeypatch):
    monkeypatch.setattr(concurrency_policy, "_WARNED_FAILURE", False)
    monkeypatch.setattr(concurrency_policy, "_WARNED_CACHE_WRITE_FAILURE", False)
    fake = _FakeRedis(fail_set=True)
    with (
        patch("app.services.concurrency_policy.redis_client", return_value=fake),
        _dbs(ideal=ConcurrencyIdeal(alias="core", ideal=8), key=_api_key(id="key-1")),
        patch("app.services.concurrency_policy.logger.warning") as warning,
    ):
        first = await resolve_policy("key-1", "core")
        fake.fail_get = True
        second = await resolve_policy("key-1", "core")

    assert first == EffectivePolicy(ideal=8, user_limit=None)
    assert second == EffectivePolicy(ideal=None, user_limit=None)
    messages = [call.args[0] for call in warning.call_args_list]
    assert any("Failed to cache concurrency policy" in m for m in messages)
    assert any("Concurrency policy unavailable" in m for m in messages)
