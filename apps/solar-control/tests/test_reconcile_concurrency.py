"""Step 1 (#155): renewable per-intent leases.

The lease replaces the fixed 30 s Redis lock so a cold-start action that runs
for minutes cannot outlive its own lock and let another replica re-enter the
intent. These unit tests use a dict-based fake Redis; the Lua guards are pinned
by an explicit contract test because the fake emulates them.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest
from test_reconciliation import (
    _make_intent,
    _make_managed_instance,
    _make_observed,
)

from app.services.reconcile_lease import (
    RELEASE_SCRIPT,
    RENEW_SCRIPT,
    LeaseLostError,
    RedisLease,
)
from app.services.reconciliation import Action, ActionType, Reconciler

_LOCK_KEY = "solar:reconcile:lock:intent-001"


class _FakeRedis:
    def __init__(self) -> None:
        # key -> (value, expires_at_fake_clock or None)
        self._entries: dict[str, tuple[str, float | None]] = {}
        self._time_offset = 0.0
        self.fail_next_renewals = 0
        self.fail_sets = 0
        self.fail_gets = 0
        self.fail_release = 0
        self.release_gate: tuple[asyncio.Event, asyncio.Event] | None = None
        self.renew_calls = 0
        self.release_calls = 0

    def _now(self) -> float:
        return time.monotonic() + self._time_offset

    def advance(self, seconds: float) -> None:
        self._time_offset += seconds

    def _prune(self, key: str) -> None:
        entry = self._entries.get(key)
        if entry is None:
            return
        _, expires_at = entry
        if expires_at is not None and expires_at <= self._now():
            self._entries.pop(key, None)

    async def set(self, key, value, nx=False, px=None):
        if self.fail_sets > 0:
            self.fail_sets -= 1
            raise ConnectionError("redis set failure")
        self._prune(key)
        if nx and key in self._entries:
            return False
        expires_at = None if px is None else self._now() + int(px) / 1000.0
        self._entries[key] = (str(value), expires_at)
        return True

    async def get(self, key):
        if self.fail_gets > 0:
            self.fail_gets -= 1
            raise ConnectionError("redis get failure")
        self._prune(key)
        entry = self._entries.get(key)
        return entry[0] if entry else None

    async def delete(self, key):
        self._prune(key)
        return 1 if self._entries.pop(key, None) is not None else 0

    async def eval(self, script, numkeys, key, *args):
        self._prune(key)
        if script == RENEW_SCRIPT:
            self.renew_calls += 1
            if self.fail_next_renewals > 0:
                self.fail_next_renewals -= 1
                raise ConnectionError("redis restart")
            token, ttl_ms = args[0], int(args[1])
            entry = self._entries.get(key)
            if entry is None or entry[0] != token:
                return 0
            self._entries[key] = (token, self._now() + ttl_ms / 1000.0)
            return 1
        if script == RELEASE_SCRIPT:
            self.release_calls += 1
            if self.fail_release > 0:
                self.fail_release -= 1
                raise ConnectionError("redis release failure")
            if self.release_gate is not None:
                started, proceed = self.release_gate
                started.set()
                await proceed.wait()
            token = args[0]
            entry = self._entries.get(key)
            if entry is not None and entry[0] == token:
                self._entries.pop(key, None)
                return 1
            return 0
        raise AssertionError(f"unexpected Lua script: {script}")

    def force_expire(self, key: str) -> None:
        self._entries.pop(key, None)

    def overwrite(self, key: str, token: str) -> None:
        self._entries[key] = (token, self._now() + 60.0)

    async def current_value(self, key: str) -> str | None:
        self._prune(key)
        entry = self._entries.get(key)
        return entry[0] if entry else None


@pytest.fixture
def fake_redis(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr("app.services.reconcile_lease.redis_client", lambda: fake)
    return fake


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition not met before timeout")
        await asyncio.sleep(0.005)


def test_lua_scripts_compare_the_token_before_writing():
    assert " ".join(RENEW_SCRIPT.split()) == (
        "if redis.call('get', KEYS[1]) == ARGV[1] then "
        "return redis.call('pexpire', KEYS[1], ARGV[2]) end return 0"
    )
    assert " ".join(RELEASE_SCRIPT.split()) == (
        "if redis.call('get', KEYS[1]) == ARGV[1] then "
        "return redis.call('del', KEYS[1]) end return 0"
    )


@pytest.mark.anyio
async def test_acquire_is_exclusive_and_release_frees_the_key(fake_redis):
    first = await RedisLease.acquire(_LOCK_KEY, 30)
    assert first is not None
    assert first.is_owned

    assert await RedisLease.acquire(_LOCK_KEY, 30) is None

    await first.release()
    assert not first.is_owned

    second = await RedisLease.acquire(_LOCK_KEY, 30)
    assert second is not None
    await second.release()


@pytest.mark.anyio
async def test_acquire_sets_expiry_so_an_unrenewed_lease_expires(fake_redis):
    lease = await RedisLease.acquire(_LOCK_KEY, 30, renew_interval_s=60)
    assert lease is not None
    try:
        fake_redis.advance(31)
        assert await lease.ensure_owned() is False
        assert not lease.is_owned
        second = await RedisLease.acquire(_LOCK_KEY, 30)
        assert second is not None
        await second.release()
    finally:
        await lease.release()


@pytest.mark.anyio
async def test_lease_renews_across_an_action_longer_than_its_ttl(fake_redis):
    ttl = 0.6
    lease = await RedisLease.acquire(_LOCK_KEY, ttl)
    assert lease is not None
    try:
        await _wait_until(lambda: fake_redis.renew_calls >= 1)
        calls_before = fake_redis.renew_calls
        await asyncio.sleep(0.7)  # > the TTL
        assert lease.is_owned
        assert fake_redis.renew_calls > calls_before
        # Still exclusively owned after the original TTL has passed.
        assert await RedisLease.acquire(_LOCK_KEY, ttl) is None
    finally:
        await lease.release()

    probe = await RedisLease.acquire(_LOCK_KEY, 30)
    assert probe is not None
    await probe.release()


@pytest.mark.anyio
async def test_stale_owners_release_does_not_delete_the_new_owners_key(fake_redis):
    stale = await RedisLease.acquire(_LOCK_KEY, 0.1, renew_interval_s=60)
    assert stale is not None
    fake_redis.force_expire(_LOCK_KEY)

    fresh = await RedisLease.acquire(_LOCK_KEY, 30)
    assert fresh is not None
    await stale.release()

    assert await fake_redis.current_value(_LOCK_KEY) == fresh.token
    assert await RedisLease.acquire(_LOCK_KEY, 30) is None
    await fresh.release()


@pytest.mark.anyio
async def test_ensure_owned_detects_a_foreign_owner_and_release_is_safe(fake_redis):
    lease = await RedisLease.acquire(_LOCK_KEY, 30)
    assert lease is not None
    assert await lease.ensure_owned() is True

    fake_redis.overwrite(_LOCK_KEY, "other-replica")
    assert await lease.ensure_owned() is False
    assert not lease.is_owned

    await lease.release()
    assert await fake_redis.current_value(_LOCK_KEY) == "other-replica"


@pytest.mark.anyio
async def test_ensure_owned_keeps_state_on_a_transient_read_error(fake_redis):
    lease = await RedisLease.acquire(_LOCK_KEY, 30)
    assert lease is not None
    try:
        fake_redis.fail_gets = 1
        assert await lease.ensure_owned() is True
        assert lease.is_owned
    finally:
        await lease.release()


@pytest.mark.anyio
async def test_acquire_propagates_a_set_error(fake_redis):
    fake_redis.fail_sets = 1
    with pytest.raises(ConnectionError):
        await RedisLease.acquire(_LOCK_KEY, 30)


@pytest.mark.anyio
async def test_release_tolerates_an_eval_error(fake_redis):
    lease = await RedisLease.acquire(_LOCK_KEY, 30)
    assert lease is not None
    fake_redis.fail_release = 1
    try:
        await lease.release()
        assert not lease.is_owned
        assert await fake_redis.current_value(_LOCK_KEY) is not None
    finally:
        fake_redis.force_expire(_LOCK_KEY)


@pytest.mark.anyio
async def test_release_re_raises_caller_cancellation_after_cleanup(fake_redis):
    lease = await RedisLease.acquire(_LOCK_KEY, 30)
    assert lease is not None
    started = asyncio.Event()
    proceed = asyncio.Event()
    fake_redis.release_gate = (started, proceed)
    try:
        release_task = asyncio.create_task(lease.release())
        await asyncio.wait_for(started.wait(), timeout=1.0)
        release_task.cancel()
        await asyncio.sleep(0)
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(release_task, timeout=1.0)
        assert await fake_redis.current_value(_LOCK_KEY) is None
    finally:
        fake_redis.release_gate = None


@pytest.mark.anyio
async def test_renewal_marks_the_lease_lost_when_the_key_is_taken_over(fake_redis):
    lease = await RedisLease.acquire(_LOCK_KEY, 30, renew_interval_s=0.02)
    assert lease is not None
    fake_redis.overwrite(_LOCK_KEY, "other-replica")

    await _wait_until(lambda: not lease.is_owned)
    await lease.release()
    assert await fake_redis.current_value(_LOCK_KEY) == "other-replica"


@pytest.mark.anyio
async def test_transient_renewal_error_keeps_the_lease_and_retries(fake_redis):
    fake_redis.fail_next_renewals = 1
    lease = await RedisLease.acquire(_LOCK_KEY, 30, renew_interval_s=0.02)
    assert lease is not None
    try:
        await _wait_until(lambda: fake_redis.renew_calls >= 2)
        assert lease.is_owned
        assert await lease.ensure_owned() is True
    finally:
        await lease.release()


def _intent_patches(intent):
    mock_db = AsyncMock()
    mock_db.list_active_for_reconciliation = AsyncMock(return_value=[intent])
    mock_db.get_intent = AsyncMock(return_value=intent)
    return mock_db


@pytest.mark.anyio
async def test_reconcile_all_holds_the_lease_across_a_long_action(
    fake_redis, monkeypatch
):
    monkeypatch.setattr("app.services.reconciliation._LOCK_TTL", 0.6)
    reconciler = Reconciler()
    reconciler._running = True
    intent = _make_intent()
    started = asyncio.Event()
    finish = asyncio.Event()

    async def slow_reconcile(fresh, *, lease=None):
        started.set()
        await finish.wait()

    mock_db = _intent_patches(intent)
    with (
        patch("app.database.intents.intent_db", mock_db),
        patch("app.services.drain.sweep_drained_hosts", new=AsyncMock()),
        patch.object(reconciler, "_reconcile_one", new=slow_reconcile),
    ):
        task = asyncio.create_task(reconciler._reconcile_all())
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await _wait_until(lambda: fake_redis.renew_calls >= 1)
        calls_before = fake_redis.renew_calls
        await asyncio.sleep(0.7)  # > the TTL
        assert fake_redis.renew_calls > calls_before
        assert await RedisLease.acquire(_LOCK_KEY, 30) is None
        finish.set()
        await asyncio.wait_for(task, timeout=1.0)

    probe = await RedisLease.acquire(_LOCK_KEY, 30)
    assert probe is not None
    await probe.release()


@pytest.mark.anyio
async def test_reconcile_all_skips_an_intent_locked_by_another_replica(fake_redis):
    reconciler = Reconciler()
    reconciler._running = True
    intent = _make_intent()
    holder = await RedisLease.acquire(_LOCK_KEY, 30)
    assert holder is not None
    try:
        mock_db = _intent_patches(intent)
        with (
            patch("app.database.intents.intent_db", mock_db),
            patch("app.services.drain.sweep_drained_hosts", new=AsyncMock()),
            patch.object(reconciler, "_reconcile_one", new=AsyncMock()) as reconcile,
        ):
            await reconciler._reconcile_all()
            reconcile.assert_not_awaited()
    finally:
        await holder.release()


@pytest.mark.anyio
async def test_reconcile_all_releases_the_lease_when_reconcile_raises(fake_redis):
    reconciler = Reconciler()
    reconciler._running = True
    intent = _make_intent()

    async def boom(fresh, *, lease=None):
        raise RuntimeError("boom")

    mock_db = _intent_patches(intent)
    with (
        patch("app.database.intents.intent_db", mock_db),
        patch("app.services.drain.sweep_drained_hosts", new=AsyncMock()),
        patch.object(reconciler, "_reconcile_one", new=boom),
    ):
        await reconciler._reconcile_all()

    probe = await RedisLease.acquire(_LOCK_KEY, 30)
    assert probe is not None
    await probe.release()


@pytest.mark.anyio
async def test_reconcile_all_skips_when_lease_is_lost_before_reconcile(fake_redis):
    reconciler = Reconciler()
    reconciler._running = True
    intent = _make_intent()
    mock_db = _intent_patches(intent)

    async def lose_ownership(_intent_id):
        fake_redis.overwrite(_LOCK_KEY, "other-replica")
        return intent

    mock_db.get_intent = AsyncMock(side_effect=lose_ownership)
    with (
        patch("app.database.intents.intent_db", mock_db),
        patch("app.services.drain.sweep_drained_hosts", new=AsyncMock()),
        patch.object(reconciler, "_reconcile_one", new=AsyncMock()) as reconcile,
    ):
        await reconciler._reconcile_all()
        reconcile.assert_not_awaited()
        assert await fake_redis.current_value(_LOCK_KEY) == "other-replica"


@pytest.mark.anyio
async def test_reconcile_all_continues_after_an_acquire_error(fake_redis):
    fake_redis.fail_sets = 1
    reconciler = Reconciler()
    reconciler._running = True
    first = _make_intent(id="intent-001")
    second = _make_intent(id="intent-002")
    mock_db = AsyncMock()
    mock_db.list_active_for_reconciliation = AsyncMock(return_value=[first, second])

    async def get_intent(intent_id):
        return first if intent_id == first.id else second

    mock_db.get_intent = AsyncMock(side_effect=get_intent)
    with (
        patch("app.database.intents.intent_db", mock_db),
        patch("app.services.drain.sweep_drained_hosts", new=AsyncMock()) as sweep,
        patch.object(reconciler, "_reconcile_one", new=AsyncMock()) as reconcile,
    ):
        await reconciler._reconcile_all()
        assert reconcile.await_count == 1
        assert reconcile.await_args.args[0].id == second.id
        sweep.assert_awaited_once()

    probe = await RedisLease.acquire(f"solar:reconcile:lock:{second.id}", 30)
    assert probe is not None
    await probe.release()


@pytest.mark.anyio
async def test_reconcile_all_cancellation_releases_the_lease(fake_redis):
    reconciler = Reconciler()
    reconciler._running = True
    intent = _make_intent()
    started = asyncio.Event()

    async def slow_reconcile(fresh, *, lease=None):
        started.set()
        await asyncio.Event().wait()

    mock_db = _intent_patches(intent)
    with (
        patch("app.database.intents.intent_db", mock_db),
        patch("app.services.drain.sweep_drained_hosts", new=AsyncMock()),
        patch.object(reconciler, "_reconcile_one", new=slow_reconcile),
    ):
        task = asyncio.create_task(reconciler._reconcile_all())
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)

    probe = await RedisLease.acquire(_LOCK_KEY, 30)
    assert probe is not None
    await probe.release()
    lease_tasks = [
        t for t in asyncio.all_tasks() if t.get_name().startswith("redis-lease:")
    ]
    assert lease_tasks == []


@pytest.mark.anyio
async def test_reconcile_one_aborts_when_lease_is_lost_during_action(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    lease = await RedisLease.acquire(_LOCK_KEY, 30, renew_interval_s=0.02)
    assert lease is not None
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_act(_intent, _action):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    action = Action(
        type=ActionType.CREATE,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        reason="shortfall",
    )
    observed = _make_observed()
    try:
        with (
            patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
            patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
            patch.object(reconciler, "_diff", return_value=[action]),
            patch.object(reconciler, "_act", new=slow_act),
            patch.object(
                reconciler, "_update_status", new=AsyncMock()
            ) as update_status,
        ):
            task = asyncio.create_task(reconciler._reconcile_one(intent, lease=lease))
            await asyncio.wait_for(started.wait(), timeout=1.0)
            fake_redis.overwrite(_LOCK_KEY, "other-replica")
            with pytest.raises(LeaseLostError):
                await asyncio.wait_for(task, timeout=2.0)
            assert cancelled.is_set()
            update_status.assert_not_awaited()
    finally:
        await lease.release()


@pytest.mark.anyio
async def test_reconcile_one_does_not_write_status_after_lease_loss(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    lease = await RedisLease.acquire(_LOCK_KEY, 30, renew_interval_s=60)
    assert lease is not None
    observed = _make_observed(
        managed=[_make_managed_instance("inst-1")],
        gateway_aliases={"test-model"},
    )

    async def lose_during_observe(_intent):
        fake_redis.overwrite(_LOCK_KEY, "other-replica")
        return observed

    try:
        with (
            patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
            patch.object(reconciler, "_observe", new=lose_during_observe),
            patch.object(reconciler, "_diff", return_value=[]),
            patch("app.database.intents.intent_db") as mock_db,
        ):
            mock_db.update_status = AsyncMock()
            with pytest.raises(LeaseLostError):
                await reconciler._reconcile_one(intent, lease=lease)
            mock_db.update_status.assert_not_awaited()
    finally:
        await lease.release()
