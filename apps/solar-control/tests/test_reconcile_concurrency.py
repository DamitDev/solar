"""#155 concurrency: renewable per-intent leases and the concurrent scheduler.

The lease replaces the fixed 30 s Redis lock so a cold-start action that runs
for minutes cannot outlive its own lock and let another replica re-enter the
intent. The scheduler runs independent intents in bounded tasks and mirrors
settle/cooldown windows through Redis. These unit tests use a dict-based fake
Redis; the Lua guards are pinned by an explicit contract test because the
fake emulates them.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from redis.exceptions import TimeoutError as RedisTimeoutError
from test_reconciliation import (
    _HostStub,
    _make_intent,
    _make_managed_instance,
    _make_observed,
    _SnapshotStub,
)

from app.models.intent import (
    IntentPhase,
    IntentResponse,
    IntentStatus,
    LastError,
    ReconcileState,
    StrategyProgress,
)
from app.services.reconcile_lease import (
    RELEASE_SCRIPT,
    RENEW_SCRIPT,
    LeaseLostError,
    RedisLease,
)
from app.services.reconciliation import (
    _DISPLACE_COOLDOWN_S,
    _SETTLE_EXTEND_SCRIPT,
    Action,
    ActionDeferred,
    ActionType,
    Reconciler,
    _await_action_with_progress,
    _PullState,
)

_LOCK_KEY = "solar:reconcile:lock:intent-001"


class _FakeRedis:
    def __init__(self) -> None:
        # key -> (value, expires_at_fake_clock or None)
        self._entries: dict[str, tuple[str, float | None]] = {}
        self._time_offset = 0.0
        self.fail_next_renewals = 0
        self.fail_evals = 0
        self.fail_sets = 0
        self.fail_gets = 0
        self.fail_exists = 0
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

    async def set(self, key, value, nx=False, px=None, ex=None):
        if self.fail_sets > 0:
            self.fail_sets -= 1
            raise ConnectionError("redis set failure")
        self._prune(key)
        if nx and key in self._entries:
            return False
        if px is not None:
            ttl_ms = int(px)
        elif ex is not None:
            ttl_ms = int(ex) * 1000
        else:
            ttl_ms = None
        expires_at = None if ttl_ms is None else self._now() + ttl_ms / 1000.0
        self._entries[key] = (str(value), expires_at)
        return True

    async def get(self, key):
        if self.fail_gets > 0:
            self.fail_gets -= 1
            raise ConnectionError("redis get failure")
        self._prune(key)
        entry = self._entries.get(key)
        return entry[0] if entry else None

    async def mget(self, keys):
        values = []
        for key in keys:
            self._prune(key)
            entry = self._entries.get(key)
            values.append(entry[0] if entry else None)
        return values

    async def delete(self, key):
        self._prune(key)
        return 1 if self._entries.pop(key, None) is not None else 0

    async def exists(self, key):
        if self.fail_exists > 0:
            self.fail_exists -= 1
            raise ConnectionError("redis exists failure")
        self._prune(key)
        return 1 if key in self._entries else 0

    async def eval(self, script, numkeys, key, *args):
        self._prune(key)
        if self.fail_evals > 0:
            self.fail_evals -= 1
            raise ConnectionError("redis eval failure")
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
        if script == _SETTLE_EXTEND_SCRIPT:
            value, ttl_ms = args[0], int(args[1])
            entry = self._entries.get(key)
            current_ms = (
                None
                if entry is None
                else (
                    None
                    if entry[1] is None
                    else max(0, int((entry[1] - self._now()) * 1000))
                )
            )
            if current_ms is None or current_ms < ttl_ms:
                self._entries[key] = (str(value), self._now() + ttl_ms / 1000.0)
                return ttl_ms
            return current_ms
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
    monkeypatch.setattr("app.services.reconciliation.redis_client", lambda: fake)
    return fake


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition not met before timeout")
        await asyncio.sleep(0.005)


async def _run_pass(reconciler, timeout: float = 1.0) -> None:
    """Await one scheduler pass with a bound, so a regression fails fast."""
    await asyncio.wait_for(reconciler._reconcile_all(), timeout=timeout)


def _inflight_task(reconciler, intent_id: str) -> asyncio.Task:
    task = reconciler._inflight.get(intent_id)
    assert task is not None, f"intent {intent_id} is not tracked in flight"
    return task


def test_lua_scripts_compare_the_token_before_writing():
    assert " ".join(RENEW_SCRIPT.split()) == (
        "if redis.call('get', KEYS[1]) == ARGV[1] then "
        "return redis.call('pexpire', KEYS[1], ARGV[2]) end return 0"
    )
    assert " ".join(RELEASE_SCRIPT.split()) == (
        "if redis.call('get', KEYS[1]) == ARGV[1] then "
        "return redis.call('del', KEYS[1]) end return 0"
    )


def test_settle_extend_script_only_extends_the_window():
    assert " ".join(_SETTLE_EXTEND_SCRIPT.split()) == (
        "local current = redis.call('pttl', KEYS[1]) "
        "local ttl = tonumber(ARGV[2]) "
        "if current < 0 or current < ttl then "
        "redis.call('set', KEYS[1], ARGV[1], 'px', ttl) return ttl end "
        "return current"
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


@pytest.mark.anyio
async def test_persistent_renewal_errors_lose_the_lease_after_ttl(fake_redis):
    fake_redis.fail_next_renewals = 1000
    lease = await RedisLease.acquire(_LOCK_KEY, 0.15, renew_interval_s=0.02)
    assert lease is not None
    try:
        await _wait_until(lambda: not lease.is_owned, timeout=1.0)
        assert await lease.ensure_owned() is False
    finally:
        await lease.release()


@pytest.mark.anyio
async def test_ensure_owned_read_error_after_ttl_fails_closed(fake_redis):
    lease = await RedisLease.acquire(_LOCK_KEY, 0.12, renew_interval_s=60)
    assert lease is not None
    try:
        fake_redis.fail_gets = 1
        await asyncio.sleep(0.14)
        assert await lease.ensure_owned() is False
        assert not lease.is_owned
    finally:
        await lease.release()


class _HangingLeaseClient:
    """Redis double whose commands hang until cancelled."""

    def __init__(self) -> None:
        self.eval_calls = 0
        self.get_calls = 0

    async def set(self, key, value, nx=False, px=None):
        return True

    async def get(self, key):
        self.get_calls += 1
        await asyncio.Event().wait()

    async def eval(self, script, numkeys, key, *args):
        self.eval_calls += 1
        await asyncio.Event().wait()


class _UncancellableDeleteClient:
    """Redis double whose compare-delete ignores the first cancellation."""

    def __init__(self) -> None:
        self.delete_started = asyncio.Event()
        self.allow_delete_cancel = asyncio.Event()
        self.delete_task: asyncio.Task | None = None

    async def set(self, key, value, nx=False, px=None):
        return True

    async def get(self, key):
        return None

    async def eval(self, script, numkeys, key, *args):
        if script == RELEASE_SCRIPT:
            self.delete_started.set()
            self.delete_task = asyncio.current_task()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await self.allow_delete_cancel.wait()
                raise
        return 0


class _ApplyThenHangSetClient:
    """Redis double that applies SET, then parks before returning."""

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}
        self.set_started = asyncio.Event()
        self.eval_calls = 0

    async def set(self, key, value, nx=False, px=None):
        self.entries[key] = value
        self.set_started.set()
        await asyncio.Event().wait()

    async def get(self, key):
        return self.entries.get(key)

    async def eval(self, script, numkeys, key, *args):
        self.eval_calls += 1
        if script == RELEASE_SCRIPT and self.entries.get(key) == args[0]:
            del self.entries[key]
            return 1
        return 0


@pytest.mark.anyio
async def test_watchdog_marks_lease_lost_when_redis_hangs_past_ttl(monkeypatch):
    client = _HangingLeaseClient()
    monkeypatch.setattr("app.services.reconcile_lease.redis_client", lambda: client)
    lease = await RedisLease.acquire(
        "solar:reconcile:lock:hang", 0.06, renew_interval_s=60
    )
    assert lease is not None
    try:
        await asyncio.wait_for(lease.wait_lost(), timeout=0.5)
        assert not lease.is_owned
    finally:
        await asyncio.wait_for(lease.release(), timeout=0.5)


@pytest.mark.anyio
async def test_release_bounds_a_hung_redis_delete(monkeypatch):
    client = _HangingLeaseClient()
    monkeypatch.setattr("app.services.reconcile_lease.redis_client", lambda: client)
    lease = await RedisLease.acquire("solar:reconcile:lock:hang-release", 0.15)
    assert lease is not None
    started = time.monotonic()
    await asyncio.wait_for(lease.release(), timeout=0.5)
    assert time.monotonic() - started < 0.4
    assert not lease.is_owned
    assert client.eval_calls >= 1


@pytest.mark.anyio
async def test_release_bounds_a_renewal_task_that_ignores_cancellation(fake_redis):
    key = "solar:reconcile:lock:hang-renew"
    lease = await RedisLease.acquire(key, 0.15, renew_interval_s=60)
    assert lease is not None
    if lease._renew_task is not None:
        lease._renew_task.cancel()
        await asyncio.gather(lease._renew_task, return_exceptions=True)
    started = asyncio.Event()
    allow_cancel = asyncio.Event()

    async def hung_renewal():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await allow_cancel.wait()
            raise

    renew_task = asyncio.create_task(hung_renewal())
    lease._renew_task = renew_task
    await asyncio.wait_for(started.wait(), timeout=1.0)
    started_at = time.monotonic()
    try:
        await asyncio.wait_for(lease.release(), timeout=0.5)
        assert time.monotonic() - started_at < 0.4
        assert not lease.is_owned
        assert await fake_redis.current_value(key) is None
    finally:
        allow_cancel.set()
        try:
            await asyncio.wait_for(renew_task, timeout=1.0)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            pass
    assert renew_task.done()


@pytest.mark.anyio
async def test_release_bounds_a_delete_that_ignores_cancellation(monkeypatch):
    client = _UncancellableDeleteClient()
    monkeypatch.setattr("app.services.reconcile_lease.redis_client", lambda: client)
    lease = await RedisLease.acquire(
        "solar:reconcile:lock:hang-delete", 0.15, renew_interval_s=60
    )
    assert lease is not None
    started = time.monotonic()
    try:
        await asyncio.wait_for(lease.release(), timeout=0.5)
        assert time.monotonic() - started < 0.4
        assert not lease.is_owned
        assert client.delete_started.is_set()
    finally:
        client.allow_delete_cancel.set()
        if client.delete_task is not None:
            try:
                await asyncio.wait_for(client.delete_task, timeout=1.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
    assert client.delete_task is not None and client.delete_task.done()


@pytest.mark.anyio
async def test_acquire_cancellation_cleans_up_an_applied_key(monkeypatch):
    client = _ApplyThenHangSetClient()
    monkeypatch.setattr("app.services.reconcile_lease.redis_client", lambda: client)
    key = "solar:reconcile:lock:cancelled-acquire"
    task = asyncio.create_task(RedisLease.acquire(key, 30))
    await asyncio.wait_for(client.set_started.wait(), timeout=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert client.entries == {}
    assert client.eval_calls == 1


@pytest.mark.anyio
async def test_acquire_timeout_cleans_up_an_applied_key(monkeypatch):
    client = _ApplyThenHangSetClient()
    monkeypatch.setattr("app.services.reconcile_lease.redis_client", lambda: client)
    key = "solar:reconcile:lock:timed-out-acquire"
    with pytest.raises(asyncio.TimeoutError):
        await RedisLease.acquire(key, 0.15)
    assert client.entries == {}
    assert client.eval_calls == 1


class _ApplyThenRedisTimeoutSetClient:
    """Redis double that applies SET, then raises redis-py's socket timeout.

    ``redis.exceptions.TimeoutError`` is a ``RedisError``, not the builtin
    ``TimeoutError`` that ``asyncio.wait_for`` raises.
    """

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}
        self.eval_calls = 0

    async def set(self, key, value, nx=False, px=None):
        self.entries[key] = value
        raise RedisTimeoutError("Timeout reading from socket")

    async def get(self, key):
        return self.entries.get(key)

    async def eval(self, script, numkeys, key, *args):
        self.eval_calls += 1
        if script == RELEASE_SCRIPT and self.entries.get(key) == args[0]:
            del self.entries[key]
            return 1
        return 0


@pytest.mark.anyio
async def test_acquire_redis_socket_timeout_cleans_up_an_applied_key(monkeypatch):
    """A redis-py socket timeout must still compare-delete the applied key.

    redis-py can abort the SET with redis.exceptions.TimeoutError (a
    RedisError, not asyncio.TimeoutError) when a socket_timeout is configured
    or the connection drops. The server may already hold our token, so the
    acquire path must run the compare-delete on that error too.
    """
    client = _ApplyThenRedisTimeoutSetClient()
    monkeypatch.setattr("app.services.reconcile_lease.redis_client", lambda: client)
    key = "solar:reconcile:lock:redis-timeout-acquire"
    with pytest.raises(RedisTimeoutError):
        await RedisLease.acquire(key, 30)
    assert client.entries == {}
    assert client.eval_calls == 1


class _ApplyThenHangCleanupClient(_ApplyThenHangSetClient):
    """Redis double that applies SET, then hangs on the cleanup delete."""

    def __init__(self) -> None:
        super().__init__()
        self.cleanup_task: asyncio.Task | None = None

    async def eval(self, script, numkeys, key, *args):
        self.eval_calls += 1
        self.cleanup_task = asyncio.current_task()
        await asyncio.Event().wait()
        return 0


@pytest.mark.anyio
async def test_acquire_timeout_awaits_a_hung_cleanup_delete(monkeypatch):
    """A timed-out cleanup compare-delete is cancelled and awaited.

    Cancelling the cleanup task without awaiting it leaves it pending until
    the loop destroys it ("Task was destroyed but it is pending") or lets an
    exception escape unretrieved.
    """
    client = _ApplyThenHangCleanupClient()
    monkeypatch.setattr("app.services.reconcile_lease.redis_client", lambda: client)
    key = "solar:reconcile:lock:cleanup-delete-hang"
    with pytest.raises(asyncio.TimeoutError):
        await RedisLease.acquire(key, 0.15)
    assert client.cleanup_task is not None
    assert client.cleanup_task.done()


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
    seen_leases: list[RedisLease | None] = []

    async def slow_reconcile(fresh, *, lease=None):
        seen_leases.append(lease)
        started.set()
        await finish.wait()

    mock_db = _intent_patches(intent)
    with (
        patch("app.database.intents.intent_db", mock_db),
        patch("app.services.drain.sweep_drained_hosts", new=AsyncMock()),
        patch.object(reconciler, "_reconcile_one", new=slow_reconcile),
    ):
        await _run_pass(reconciler)
        child = _inflight_task(reconciler, intent.id)
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await _wait_until(lambda: fake_redis.renew_calls >= 1)
        calls_before = fake_redis.renew_calls
        await asyncio.sleep(0.7)  # > the TTL
        assert fake_redis.renew_calls > calls_before
        assert await RedisLease.acquire(_LOCK_KEY, 30) is None
        finish.set()
        await asyncio.wait_for(child, timeout=1.0)

    assert len(seen_leases) == 1
    assert isinstance(seen_leases[0], RedisLease)
    assert seen_leases[0].key == _LOCK_KEY

    probe = await RedisLease.acquire(_LOCK_KEY, 30)
    assert probe is not None
    await probe.release()


@pytest.mark.anyio
async def test_second_reconciler_cannot_reenter_a_renewed_intent_lease(
    fake_redis, monkeypatch
):
    monkeypatch.setattr("app.services.reconciliation._LOCK_TTL", 0.4)
    first = Reconciler()
    first._running = True
    second = Reconciler()
    second._running = True
    intent = _make_intent()
    started = asyncio.Event()
    finish = asyncio.Event()

    async def slow_reconcile(fresh, *, lease=None):
        started.set()
        await finish.wait()

    mock_db = _intent_patches(intent)
    try:
        with (
            patch("app.database.intents.intent_db", mock_db),
            patch("app.services.drain.sweep_drained_hosts", new=AsyncMock()),
            patch.object(first, "_reconcile_one", new=slow_reconcile),
        ):
            await _run_pass(first)
            child = _inflight_task(first, intent.id)
            await asyncio.wait_for(started.wait(), timeout=1.0)
            await asyncio.sleep(0.5)  # > the TTL; renewal keeps the key alive
            second_reconcile = AsyncMock()
            with patch.object(second, "_reconcile_one", new=second_reconcile):
                await _run_pass(second)
                await _finish_inflight(second)
            second_reconcile.assert_not_awaited()
            finish.set()
            await asyncio.wait_for(child, timeout=1.0)
    finally:
        finish.set()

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
            await _run_pass(reconciler)
            await _finish_inflight(reconciler)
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
        await _run_pass(reconciler)
        await _finish_inflight(reconciler)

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
        await _run_pass(reconciler)
        await _finish_inflight(reconciler)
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
        await _run_pass(reconciler)
        await _finish_inflight(reconciler)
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
        await _run_pass(reconciler)
        child = _inflight_task(reconciler, intent.id)
        await asyncio.wait_for(started.wait(), timeout=1.0)
        child.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(child, timeout=1.0)

    probe = await RedisLease.acquire(_LOCK_KEY, 30)
    assert probe is not None
    await probe.release()
    lease_tasks = [
        t for t in asyncio.all_tasks() if t.get_name().startswith("redis-lease")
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


@pytest.mark.anyio
@pytest.mark.parametrize("replicas", [1, 0])
async def test_reconcile_one_settles_after_create_when_lease_is_lost_post_action(
    fake_redis, replicas
):
    """The settle window is recorded even if the lease is lost after CREATE.

    The action already took effect on the host; if the lease expires before
    the post-action ownership check, the next owner must still see the settle
    window or it observes a shortfall ahead of the host's WS instances_update
    and duplicate-CREATEs the replica. Both the main and the delete flow.
    """
    reconciler = Reconciler()
    intent = _make_intent(replicas=replicas)
    lease = await RedisLease.acquire(_LOCK_KEY, 30, renew_interval_s=60)
    assert lease is not None
    action = Action(
        type=ActionType.CREATE,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        reason="shortfall",
    )
    observed = _make_observed()
    observes = 0

    async def observe_then_lose_lease(_intent):
        nonlocal observes
        observes += 1
        if observes == 2:
            # The create landed on the host; the lease is lost during the
            # post-action re-observe, before the ownership check.
            fake_redis.overwrite(_LOCK_KEY, "other-replica")
        return observed

    try:
        with (
            patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
            patch.object(reconciler, "_observe", new=observe_then_lose_lease),
            patch.object(reconciler, "_diff", return_value=[action]),
            patch.object(
                reconciler,
                "_act",
                new=AsyncMock(return_value={"instance_id": "inst-1"}),
            ),
            patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
            pytest.raises(LeaseLostError),
        ):
            await reconciler._reconcile_one(intent, lease=lease)
    finally:
        await lease.release()

    assert observes == 2
    assert reconciler._settle_until[intent.id] > time.monotonic()
    assert await fake_redis.current_value(f"solar:reconcile:settle:{intent.id}") == "1"
    status.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("replicas", [1, 0])
async def test_reconcile_one_settles_after_create_when_lease_is_lost_post_action_check(
    fake_redis, replicas
):
    """The settle window is recorded even if the lease is lost inside
    ``_execute_action``'s post-action ownership check.

    The action already took effect on the host; when the lease is lost right
    as the action returns, the post-action check raised LeaseLostError before
    the caller could record the settle window, so the next owner saw a
    shortfall ahead of the host's WS instances_update and duplicate-CREATEd
    the replica. Both the main and the delete flow.
    """
    reconciler = Reconciler()
    intent = _make_intent(replicas=replicas)
    lease = await RedisLease.acquire(_LOCK_KEY, 30, renew_interval_s=60)
    assert lease is not None
    action = Action(
        type=ActionType.CREATE,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        reason="shortfall",
    )
    observed = _make_observed()

    async def create_then_lose_lease(_intent, _action):
        # The create landed on the host; the lease is lost right after the
        # action returns, before the post-action ownership check.
        fake_redis.overwrite(_LOCK_KEY, "other-replica")
        return {"instance_id": "inst-1"}

    try:
        with (
            patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
            patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
            patch.object(reconciler, "_diff", return_value=[action]),
            patch.object(reconciler, "_act", new=create_then_lose_lease),
            patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
            pytest.raises(LeaseLostError),
        ):
            await reconciler._reconcile_one(intent, lease=lease)
    finally:
        await lease.release()

    assert intent.id in reconciler._settle_until
    assert reconciler._settle_until[intent.id] > time.monotonic()
    assert await fake_redis.current_value(f"solar:reconcile:settle:{intent.id}") == "1"
    status.assert_not_awaited()


class _ActionWatchLease:
    """Lease double for the action watcher's ``asyncio.wait``.

    ``lost`` reports ownership at the upfront check but completes ``wait_lost``
    at once, so it fires in the same wake-up as an action that returns
    without suspending. An owned one never completes its wait.
    """

    key = _LOCK_KEY

    def __init__(self, *, lost: bool) -> None:
        self._lost = lost

    async def ensure_owned(self) -> bool:
        return True

    async def wait_lost(self) -> None:
        if not self._lost:
            await asyncio.Event().wait()


@pytest.mark.anyio
@pytest.mark.parametrize("lost_on", ["lease", "claim"])
async def test_finished_action_result_wins_when_a_loss_lands_in_the_same_wait(lost_on):
    """A finished action's result must beat a loss signalled in the same wait.

    ``asyncio.wait`` hands back every task that completed in the batch, so a
    lease/claim watcher firing alongside a finished action used to discard the
    successful result and raise LeaseLostError/ActionDeferred instead — a
    CREATE/MIGRATE that already took effect on the host then never recorded
    its settle window. The action's own outcome wins, as in
    ``_run_under_claim_watch``.
    """
    lease = _ActionWatchLease(lost=lost_on == "lease")
    claim = _ActionWatchLease(lost=lost_on == "claim")
    action = Action(
        type=ActionType.STOP,
        intent_id="intent-001",
        alias="test-model",
        host_id="h1",
    )

    async def quick_action():
        return {"stopped": "inst-1"}

    result = await _await_action_with_progress(
        quick_action(), action, _make_intent(), lease=lease, claim=claim
    )

    assert result == {"stopped": "inst-1"}


class _OwnershipCheckDouble:
    """Lease/claim double whose pre-action ``ensure_owned`` blocks or raises.

    ``ensure_owned`` is an await point in ``_await_action_with_progress``
    before the action coroutine is ever awaited; blocking (for cancellation)
    or raising there lets a test prove the coroutine is closed rather than
    dropped for the GC.
    """

    key = _LOCK_KEY

    def __init__(self, *, raises: BaseException | None = None) -> None:
        self._raises = raises
        self.entered = asyncio.Event()

    async def ensure_owned(self) -> bool:
        self.entered.set()
        if self._raises is not None:
            raise self._raises
        await asyncio.Event().wait()

    async def wait_lost(self) -> None:
        await asyncio.Event().wait()


@pytest.mark.anyio
@pytest.mark.parametrize("which", ["lease", "claim"])
@pytest.mark.parametrize("outcome", ["cancel", "raise"])
async def test_pre_action_check_failure_closes_the_action_coro(which, outcome):
    """A cancelled or failed ownership check must close the passed coroutine.

    ``_await_action_with_progress`` receives an unstarted action coroutine and
    awaits the lease/claim ownership check before it awaits that coroutine. A
    cancellation or unexpected raise inside the check used to unwind without
    awaiting or closing it, so CPython warned "coroutine was never awaited"
    and the frame was left to the GC.
    """
    action = Action(
        type=ActionType.STOP,
        intent_id="intent-001",
        alias="test-model",
        host_id="h1",
    )

    async def action_coro():
        return {"stopped": "inst-1"}

    coro = action_coro()
    if outcome == "raise":
        double = _OwnershipCheckDouble(raises=RuntimeError("redis read failed"))
        with pytest.raises(RuntimeError):
            await _await_action_with_progress(
                coro, action, _make_intent(), **{which: double}
            )
    else:
        double = _OwnershipCheckDouble()
        task = asyncio.create_task(
            _await_action_with_progress(coro, action, _make_intent(), **{which: double})
        )
        await asyncio.wait_for(double.entered.wait(), timeout=1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED


# ── Step 2: concurrent per-intent scheduler and shared windows ─────────


async def _finish_inflight(reconciler, timeout: float = 2.0) -> None:
    tasks = list(reconciler._inflight.values())
    if tasks:
        await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True), timeout=timeout
        )
    await _wait_until(lambda: not reconciler._inflight, timeout=timeout)


@pytest.mark.anyio
async def test_scheduler_lets_intent_b_finish_while_a_is_blocked(fake_redis):
    reconciler = Reconciler()
    reconciler._running = True
    intent_a = _make_intent(id="intent-a")
    intent_b = _make_intent(id="intent-b")
    by_id = {intent_a.id: intent_a, intent_b.id: intent_b}
    mock_db = AsyncMock()
    mock_db.list_active_for_reconciliation = AsyncMock(
        return_value=[intent_a, intent_b]
    )
    mock_db.get_intent = AsyncMock(side_effect=lambda iid: by_id[iid])

    a_started = asyncio.Event()
    a_release = asyncio.Event()
    b_done = asyncio.Event()
    calls = {intent_a.id: 0, intent_b.id: 0}
    finished: list[str] = []

    async def reconcile(intent, *, lease=None):
        calls[intent.id] += 1
        if intent.id == intent_a.id:
            a_started.set()
            await a_release.wait()
            finished.append(intent.id)
        else:
            finished.append(intent.id)
            b_done.set()

    with (
        patch("app.database.intents.intent_db", mock_db),
        patch("app.services.drain.sweep_drained_hosts", new=AsyncMock()),
        patch.object(reconciler, "_reconcile_one", new=reconcile),
    ):
        await _run_pass(reconciler)
        await asyncio.wait_for(a_started.wait(), timeout=1.0)
        await asyncio.wait_for(b_done.wait(), timeout=1.0)
        assert finished == [intent_b.id]
        assert calls[intent_a.id] == 1
        task_a = _inflight_task(reconciler, intent_a.id)

        # A second scheduling pass while A is still in flight must not spawn
        # another task for A. B already finished and may be scheduled again.
        mock_db.list_active_for_reconciliation = AsyncMock(return_value=[intent_a])
        await _run_pass(reconciler)
        await asyncio.sleep(0)
        assert calls[intent_a.id] == 1
        assert _inflight_task(reconciler, intent_a.id) is task_a

        a_release.set()
        await _finish_inflight(reconciler)

    assert set(finished) == {intent_a.id, intent_b.id}


@pytest.mark.anyio
async def test_sweep_runs_while_an_intent_action_is_still_blocked(fake_redis):
    reconciler = Reconciler()
    reconciler._running = True
    intent = _make_intent()
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_reconcile(fresh, *, lease=None):
        started.set()
        await release.wait()

    mock_db = _intent_patches(intent)
    with (
        patch("app.database.intents.intent_db", mock_db),
        patch("app.services.drain.sweep_drained_hosts", new=AsyncMock()) as sweep,
        patch.object(reconciler, "_reconcile_one", new=slow_reconcile),
    ):
        await _run_pass(reconciler)
        assert sweep.await_count == 1
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert not release.is_set()
        release.set()
        await _finish_inflight(reconciler)


@pytest.mark.anyio
async def test_stop_cancels_inflight_task_and_releases_lease(fake_redis):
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
        await _run_pass(reconciler)
        child = _inflight_task(reconciler, intent.id)
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert await fake_redis.current_value(_LOCK_KEY) is not None

        await reconciler.stop()

    assert child.cancelled()
    assert reconciler._inflight == {}
    assert await fake_redis.current_value(_LOCK_KEY) is None


@pytest.mark.anyio
async def test_semaphore_bounds_concurrent_intent_tasks(fake_redis, monkeypatch):
    monkeypatch.setattr("app.config.settings.reconcile_max_concurrency", 1)
    reconciler = Reconciler()
    reconciler._running = True
    first = _make_intent(id="intent-001")
    second = _make_intent(id="intent-002")
    by_id = {first.id: first, second.id: second}
    mock_db = AsyncMock()
    mock_db.list_active_for_reconciliation = AsyncMock(return_value=[first, second])
    mock_db.get_intent = AsyncMock(side_effect=lambda iid: by_id[iid])

    active = 0
    max_active = 0
    started_ids: list[str] = []
    release = {first.id: asyncio.Event(), second.id: asyncio.Event()}

    async def reconcile(intent, *, lease=None):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        started_ids.append(intent.id)
        await release[intent.id].wait()
        active -= 1

    with (
        patch("app.database.intents.intent_db", mock_db),
        patch("app.services.drain.sweep_drained_hosts", new=AsyncMock()),
        patch.object(reconciler, "_reconcile_one", new=reconcile),
    ):
        await _run_pass(reconciler)
        await _wait_until(lambda: len(started_ids) == 1)
        await asyncio.sleep(0.05)
        assert len(started_ids) == 1
        assert max_active == 1
        release[started_ids[0]].set()
        await _wait_until(lambda: len(started_ids) == 2)
        assert max_active == 1
        for event in release.values():
            event.set()
        await _finish_inflight(reconciler)

    assert max_active == 1


@pytest.mark.anyio
async def test_shared_settle_key_skips_diff_with_empty_local_state(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    assert reconciler._settle_until == {}
    await fake_redis.set(f"solar:reconcile:settle:{intent.id}", "1", px=60000)
    observed = _make_observed(
        managed=[_make_managed_instance("inst-1")],
        gateway_aliases={"test-model"},
    )

    with (
        patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
        patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
        patch.object(reconciler, "_diff", new=Mock()) as diff,
        patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
    ):
        await reconciler._reconcile_one(intent)

    diff.assert_not_called()
    status.assert_awaited_once()


@pytest.mark.anyio
async def test_settle_window_keeps_an_in_flight_strategy_and_prior_error(fake_redis):
    """The settle branch only refreshes status; it must carry the rollout on.

    Status JSON is rebuilt from scratch on every write, so the settle branch
    used to rebuild it with strategy_progress=None and last_error=None. The
    settle key is shared — a displaced intent settled by another intent's
    MIGRATE is visible here through it — so such a tick wiped an in-flight
    strategy_progress and dropped the rollout to the plain diff path.
    """
    reconciler = Reconciler()
    intent, prior = _intent_with_prior_error(
        replicas=1, strategy="rolling", model_source="repo://test:v2"
    )
    progress = StrategyProgress(
        strategy="rolling",
        target_model_source="repo://test:v2",
        drifted_instance_ids=["inst-1"],
        phase="creating_replacement",
        step="1/2",
        updated=0,
        in_progress=1,
        failed=0,
        started_at="2026-01-01T00:00:00+00:00",
        message="Creating replacement",
    )
    intent.status.strategy_progress = progress
    await fake_redis.set(f"solar:reconcile:settle:{intent.id}", "1", px=60000)
    observed = _make_observed(
        managed=[_make_managed_instance("inst-1")],
        gateway_aliases={"test-model"},
    )

    with (
        patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
        patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
        patch.object(reconciler, "_diff", new=Mock()) as diff,
        patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
    ):
        await reconciler._reconcile_one(intent)

    diff.assert_not_called()
    assert status.await_count == 1
    kwargs = status.await_args.kwargs
    assert kwargs.get("strategy_progress") == progress.model_dump()
    assert kwargs.get("last_error") == prior.model_dump()


@pytest.mark.anyio
async def test_settle_intent_mirrors_local_deadline_to_redis(fake_redis):
    reconciler = Reconciler()
    before = time.monotonic()

    await reconciler.settle_intent("intent-001", 4.0)

    assert reconciler._settle_until["intent-001"] >= before + 3.9
    value, expires_at = fake_redis._entries["solar:reconcile:settle:intent-001"]
    assert value == "1"
    assert expires_at is not None
    remaining = expires_at - fake_redis._now()
    assert 3.8 <= remaining <= 4.1


@pytest.mark.anyio
async def test_settle_intent_does_not_shorten_a_longer_window(fake_redis):
    reconciler = Reconciler()
    await reconciler.settle_intent("intent-001", 10.0)
    first_deadline = reconciler._settle_until["intent-001"]

    await reconciler.settle_intent("intent-001", 3.0)

    assert reconciler._settle_until["intent-001"] >= first_deadline
    value, expires_at = fake_redis._entries["solar:reconcile:settle:intent-001"]
    assert value == "1"
    assert expires_at is not None
    assert expires_at - fake_redis._now() > 9.0


@pytest.mark.anyio
async def test_settle_intent_does_not_shorten_shared_window_from_another_replica(
    fake_redis,
):
    writer = Reconciler()
    await writer.settle_intent("intent-001", 10.0)

    other = Reconciler()
    await other.settle_intent("intent-001", 3.0)

    assert other._settle_until["intent-001"] < time.monotonic() + 4.0
    _, expires_at = fake_redis._entries["solar:reconcile:settle:intent-001"]
    assert expires_at is not None
    assert expires_at - fake_redis._now() > 9.0


@pytest.mark.anyio
async def test_settle_intent_keeps_local_window_on_redis_failure(monkeypatch):
    reconciler = Reconciler()

    def broken_redis():
        raise RuntimeError("redis down")

    monkeypatch.setattr("app.services.reconciliation.redis_client", broken_redis)

    await reconciler.settle_intent("intent-001", 4.0)

    assert reconciler._settle_until["intent-001"] > time.monotonic() + 3.0


@pytest.mark.anyio
async def test_shared_displacement_cooldown_is_written_and_checked(fake_redis):
    reconciler = Reconciler()
    assert await reconciler._is_displace_cooled("inst-1") is False

    await reconciler._record_displace_cooldown("inst-1")

    assert reconciler._displace_cooldown["inst-1"] > time.monotonic()
    key = "solar:reconcile:displace-cooldown:inst-1"
    value, expires_at = fake_redis._entries[key]
    assert value == "1"
    assert expires_at is not None
    remaining = expires_at - fake_redis._now()
    assert _DISPLACE_COOLDOWN_S - 2.0 <= remaining <= _DISPLACE_COOLDOWN_S + 0.1
    # Another replica with no local dict sees the shared key.
    other = Reconciler()
    assert await other._is_displace_cooled("inst-1") is True


@pytest.mark.anyio
async def test_strategy_create_uses_progress_aware_bound(monkeypatch):
    monkeypatch.setattr("app.config.settings.action_progress_slice_s", 0.02)
    monkeypatch.setattr("app.services.reconciliation._action_timeout_s", lambda a: 0.2)
    reconciler = Reconciler()
    intent = _make_intent(replicas=1, strategy="rolling")
    host_b = _HostStub(id="h2", name="h2")
    observed = _make_observed(
        managed=[_make_managed_instance("i1", host_id="h1", max_length=512)],
        candidates=[(host_b, _SnapshotStub(host_id="h2"))],
    )
    progress = {
        "strategy": "rolling",
        "target_model_source": intent.model_source,
        "drifted_instance_ids": ["i1"],
        "phase": "creating_replacement",
        "step": "1/1",
        "updated": 0,
        "in_progress": 1,
        "failed": 0,
        "current_host_id": "h1",
        "current_instance_id": None,
        "pending_hosts": [],
        "failed_hosts": [],
        "started_at": "2026-01-01T00:00:00+00:00",
    }

    slow_cancelled = False

    async def slow_act(*args, **kwargs):
        nonlocal slow_cancelled
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            slow_cancelled = True
            raise
        return {}

    async def progress_state(*args, **kwargs):
        # While the action is waiting, report a live pull. Once the synthetic
        # timeout has cancelled the action, return STALE so
        # _failure_is_recoverable only returns True if the exception's own
        # recoverable flag is set.
        if slow_cancelled:
            return _PullState.STALE
        return _PullState.FRESH

    with (
        patch.object(reconciler, "_act", new=slow_act),
        patch(
            "app.services.reconciliation._pull_progress_state",
            new=progress_state,
        ),
        patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
    ):
        started = time.monotonic()
        await reconciler._continue_strategy(intent, observed, progress)
        elapsed = time.monotonic() - started

    assert elapsed < 1.0
    assert status.await_args is not None
    last_error = status.await_args.kwargs["last_error"]
    assert last_error is not None
    assert last_error["code"] == "TimeoutError"
    assert last_error["recoverable"] is True
    assert "still downloading" in last_error["message"]


@pytest.mark.anyio
async def test_local_settle_deadline_skips_diff(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    reconciler._settle_until[intent.id] = time.monotonic() + 60
    observed = _make_observed(
        managed=[_make_managed_instance("inst-1")],
        gateway_aliases={"test-model"},
    )

    with (
        patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
        patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
        patch.object(reconciler, "_diff", new=Mock()) as diff,
        patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
    ):
        await reconciler._reconcile_one(intent)

    diff.assert_not_called()
    status.assert_awaited_once()


@pytest.mark.anyio
async def test_local_windows_short_circuit_before_redis(fake_redis):
    reconciler = Reconciler()
    reconciler._settle_until["intent-001"] = time.monotonic() + 60
    reconciler._displace_cooldown["inst-1"] = time.monotonic() + 60
    fake_redis.fail_exists = 2

    assert await reconciler._is_settled("intent-001") is True
    assert await reconciler._is_displace_cooled("inst-1") is True
    assert fake_redis.fail_exists == 2


@pytest.mark.anyio
async def test_redis_window_read_errors_count_as_not_settled_or_cooled(fake_redis):
    reconciler = Reconciler()
    fake_redis.fail_exists = 2

    assert await reconciler._is_settled("intent-001") is False
    assert await reconciler._is_displace_cooled("inst-1") is False
    assert fake_redis.fail_exists == 0


@pytest.mark.anyio
async def test_settle_intent_keeps_local_window_when_redis_write_fails(fake_redis):
    reconciler = Reconciler()
    fake_redis.fail_evals = 1

    await reconciler.settle_intent("intent-001", 4.0)

    assert reconciler._settle_until["intent-001"] > time.monotonic() + 3.0
    assert "solar:reconcile:settle:intent-001" not in fake_redis._entries
    assert fake_redis.fail_evals == 0


@pytest.mark.anyio
async def test_record_displace_cooldown_keeps_local_window_when_set_fails(fake_redis):
    reconciler = Reconciler()
    fake_redis.fail_sets = 1

    await reconciler._record_displace_cooldown("inst-1")

    assert reconciler._displace_cooldown["inst-1"] > time.monotonic()
    assert "solar:reconcile:displace-cooldown:inst-1" not in fake_redis._entries
    assert fake_redis.fail_sets == 0


@pytest.mark.anyio
async def test_observe_excludes_instance_with_shared_displacement_cooldown(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    host = _HostStub(id="h2", name="h2")
    displaced = {
        "instance_id": "inst-disp",
        "config": {"alias": "other"},
        "_priority": "ephemeral",
    }
    await fake_redis.set("solar:reconcile:displace-cooldown:inst-disp", "1", px=60000)

    with (
        patch(
            "app.database.hosts.host_db.get_all_hosts",
            new=AsyncMock(return_value=[host]),
        ),
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot",
            new=AsyncMock(return_value=SimpleNamespace(host_id="h2")),
        ),
        patch(
            "app.redis_state.host_store.get_host_instances",
            new=AsyncMock(return_value=[]),
        ),
        patch(
            "app.redis_state.registry_store.get_registry",
            new=AsyncMock(return_value={}),
        ),
        patch("app.services.placement.filter_durable_hosts", return_value=[]),
        patch("app.services.placement.find_candidates", new=AsyncMock(return_value=[])),
        patch(
            "app.services.placement.find_displaceable_instances",
            new=AsyncMock(return_value=[displaced]),
        ) as find_displaced,
        patch("app.database.jobs.job_db") as mock_job_db,
    ):
        mock_job_db.get_jobs_by_host = AsyncMock(return_value=[])
        observed = await reconciler._observe(intent)

    find_displaced.assert_awaited_once()
    assert observed["displaceable_map"] == {}


@pytest.mark.anyio
async def test_stop_cleans_up_children_when_loop_task_failed():
    reconciler = Reconciler()
    reconciler._running = True

    async def failing_loop():
        raise RuntimeError("loop crashed")

    loop_task = asyncio.create_task(failing_loop())
    await asyncio.gather(loop_task, return_exceptions=True)
    reconciler._task = loop_task
    child_cancelled = asyncio.Event()

    async def child():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            child_cancelled.set()
            raise

    child_task = asyncio.create_task(child())
    reconciler._inflight["intent-001"] = child_task
    await asyncio.sleep(0)

    await reconciler.stop()

    assert child_cancelled.is_set()
    assert child_task.cancelled()
    assert reconciler._inflight == {}
    assert reconciler._task is None


@pytest.mark.anyio
async def test_stop_cancels_running_loop_task():
    reconciler = Reconciler()
    reconciler._running = True
    entered = asyncio.Event()

    async def loop_forever():
        entered.set()
        await asyncio.Event().wait()

    loop_task = asyncio.create_task(loop_forever())
    reconciler._task = loop_task
    await asyncio.wait_for(entered.wait(), timeout=1.0)

    await reconciler.stop()

    assert loop_task.cancelled()
    assert reconciler._task is None


@pytest.mark.anyio
async def test_loop_wake_during_pass_triggers_second_pass(monkeypatch):
    monkeypatch.setattr("app.config.settings.reconcile_interval_s", 3600.0)
    reconciler = Reconciler()
    reconciler._running = True
    calls = 0
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    second_started = asyncio.Event()

    async def pass_once():
        nonlocal calls
        calls += 1
        if calls == 1:
            first_started.set()
            await release_first.wait()
        else:
            second_started.set()

    with patch.object(reconciler, "_reconcile_all", new=pass_once):
        loop_task = asyncio.create_task(reconciler._loop())
        reconciler._task = loop_task
        try:
            await asyncio.wait_for(first_started.wait(), timeout=1.0)
            reconciler.wake()
            release_first.set()
            await asyncio.wait_for(second_started.wait(), timeout=1.0)
            assert calls >= 2
        finally:
            await reconciler.stop()

    assert loop_task.cancelled()


# ── Step 3: drain/displacement disjointness and instance claims ────────


def _intent_with_prior_error(
    *, replicas: int = 1, **overrides
) -> tuple[IntentResponse, LastError]:
    prior = LastError(
        code="PreviousFailure",
        message="earlier failure",
        host_id="h1",
        source_uri="repo://test:v1",
        at="2026-01-01T00:00:00+00:00",
    )
    intent = _make_intent(
        replicas=replicas,
        status=IntentStatus(
            phase=IntentPhase.RECONCILING,
            reconcile=ReconcileState.FAILED,
            desired_replicas=replicas,
            last_error=prior,
        ),
        **overrides,
    )
    return intent, prior


@pytest.mark.anyio
@pytest.mark.parametrize(
    "action_type",
    [
        ActionType.STOP,
        ActionType.REPLACE,
        ActionType.RECREATE,
        ActionType.EVACUATE,
        ActionType.MIGRATE,
        ActionType.DISOWN,
    ],
)
async def test_execute_action_claims_instance_for_actions_touching_one(
    fake_redis, action_type
):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    action = Action(
        type=action_type,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="test",
    )
    key = "solar:reconcile:instance:inst-1"
    seen: list[str | None] = []

    async def act(_intent, _action):
        seen.append(await fake_redis.current_value(key))

    with (
        patch.object(reconciler, "_act", new=act),
        patch.object(
            reconciler, "_action_target_is_live", new=AsyncMock(return_value=True)
        ),
    ):
        result = await reconciler._execute_action(intent, action)

    assert result is None
    assert len(seen) == 1 and seen[0] is not None
    assert await fake_redis.current_value(key) is None


@pytest.mark.anyio
async def test_execute_action_does_not_claim_when_no_instance_id(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    action = Action(
        type=ActionType.CREATE,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        reason="shortfall",
    )
    calls: list[int] = []

    async def act(_intent, _action):
        calls.append(1)
        assert not any(
            key.startswith("solar:reconcile:instance:") for key in fake_redis._entries
        )

    with patch.object(reconciler, "_act", new=act):
        result = await reconciler._execute_action(intent, action)

    assert result is None
    assert len(calls) == 1
    assert not any(
        k.startswith("solar:reconcile:instance:") for k in fake_redis._entries
    )


@pytest.mark.anyio
async def test_execute_action_defers_when_instance_claim_is_busy(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    key = "solar:reconcile:instance:inst-1"
    holder = await RedisLease.acquire(key, 30)
    assert holder is not None
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="test",
    )
    act = AsyncMock()
    try:
        with (
            patch.object(reconciler, "_act", new=act),
            pytest.raises(ActionDeferred),
        ):
            await reconciler._execute_action(intent, action)
        act.assert_not_awaited()
        assert await fake_redis.current_value(key) == holder.token
    finally:
        await holder.release()


@pytest.mark.anyio
async def test_execute_action_defers_when_claim_acquire_errors(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="test",
    )
    act = AsyncMock()
    fake_redis.fail_sets = 1

    with (
        patch.object(reconciler, "_act", new=act),
        pytest.raises(ActionDeferred),
    ):
        await reconciler._execute_action(intent, action)

    act.assert_not_awaited()
    assert fake_redis.fail_sets == 0


@pytest.mark.anyio
async def test_action_target_revalidation_checks_ownership_and_migrate_alias(
    fake_redis,
):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    target = {
        "instance_id": "inst-1",
        "config": {
            "alias": "test-model",
            "managed_by": "intent",
            "intent_id": intent.id,
        },
    }
    stop = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias="test-model",
        host_id="h1",
        instance_id="inst-1",
        reason="test",
    )
    migrate = Action(
        type=ActionType.MIGRATE,
        intent_id=intent.id,
        alias="other-alias",
        host_id="h1",
        instance_id="inst-1",
        reason="test",
    )
    with patch(
        "app.redis_state.host_store.get_host_instances",
        new=AsyncMock(return_value=[target]),
    ):
        assert await reconciler._action_target_is_live(intent, stop) is True
        assert await reconciler._action_target_is_live(intent, migrate) is False
        target["config"]["intent_id"] = "other-intent"
        assert await reconciler._action_target_is_live(intent, stop) is False
        target["config"]["alias"] = "other-alias"
        assert await reconciler._action_target_is_live(intent, migrate) is True


@pytest.mark.anyio
async def test_stale_action_target_is_skipped_without_error_or_backoff(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="surplus replica",
    )
    observed = _make_observed(managed=[_make_managed_instance("inst-1", host_id="h1")])
    act = AsyncMock()
    with (
        patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
        patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
        patch.object(reconciler, "_diff", return_value=[action]),
        patch.object(reconciler, "_act", new=act),
        patch(
            "app.redis_state.host_store.get_host_instances",
            new=AsyncMock(return_value=[]),
        ),
        patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
    ):
        await reconciler._reconcile_one(intent)

    assert status.await_count == 1
    assert status.await_args is not None
    assert status.await_args.kwargs["last_error"] is None
    assert reconciler._backoff_active(intent.id) is False
    act.assert_not_awaited()


@pytest.mark.anyio
async def test_execute_action_defers_when_target_revalidation_errors(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="test",
    )
    key = "solar:reconcile:instance:inst-1"
    act = AsyncMock()
    with (
        patch.object(reconciler, "_act", new=act),
        patch(
            "app.redis_state.host_store.get_host_instances",
            new=AsyncMock(side_effect=ConnectionError("cache down")),
        ),
        pytest.raises(ActionDeferred),
    ):
        await reconciler._execute_action(intent, action)

    act.assert_not_awaited()
    assert await fake_redis.current_value(key) is None


@pytest.mark.anyio
async def test_instance_claim_serializes_evacuate_and_migrate(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    key = "solar:reconcile:instance:inst-1"
    evacuate = Action(
        type=ActionType.EVACUATE,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        target_host_id="h2",
        reason="host draining",
    )
    migrate = Action(
        type=ActionType.MIGRATE,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="displace",
    )
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[str] = []

    async def act(_intent, action):
        calls.append(action.type)
        if action.type == ActionType.EVACUATE:
            started.set()
            await release.wait()

    with (
        patch.object(reconciler, "_act", new=act),
        patch.object(
            reconciler, "_action_target_is_live", new=AsyncMock(return_value=True)
        ),
    ):
        first = asyncio.create_task(reconciler._execute_action(intent, evacuate))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert await fake_redis.current_value(key) is not None
        with pytest.raises(ActionDeferred):
            await reconciler._execute_action(intent, migrate)
        assert calls == [ActionType.EVACUATE]
        release.set()
        await asyncio.wait_for(first, timeout=1.0)
        assert await fake_redis.current_value(key) is None
        await reconciler._execute_action(intent, migrate)

    assert calls == [ActionType.EVACUATE, ActionType.MIGRATE]
    assert await fake_redis.current_value(key) is None


@pytest.mark.anyio
@pytest.mark.parametrize("action_type", [ActionType.EVACUATE, ActionType.MIGRATE])
async def test_deferred_action_records_no_failure_state(fake_redis, action_type):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    key = "solar:reconcile:instance:inst-1"
    holder = await RedisLease.acquire(key, 30)
    assert holder is not None
    action = Action(
        type=action_type,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        target_host_id="h2",
        reason="test",
    )
    observed = _make_observed(managed=[_make_managed_instance("inst-1", host_id="h1")])
    act = AsyncMock()
    try:
        with (
            patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
            patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
            patch.object(reconciler, "_diff", return_value=[action]),
            patch.object(reconciler, "_act", new=act),
            patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
            patch("app.services.drain.record_stall", new=AsyncMock()) as stall,
        ):
            await reconciler._reconcile_one(intent)
        assert status.await_count == 1
        kwargs = status.await_args.kwargs
        assert kwargs["last_error"] is None
        assert kwargs.get("drift_replace", False) is False
        act.assert_not_awaited()
        stall.assert_not_awaited()
        assert reconciler._backoff_active(intent.id) is False
        assert reconciler._displace_cooldown == {}
        assert intent.id not in reconciler._settle_until
    finally:
        await holder.release()


@pytest.mark.anyio
async def test_deferred_action_in_delete_branch_records_no_error(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=0)
    key = "solar:reconcile:instance:inst-1"
    holder = await RedisLease.acquire(key, 30)
    assert holder is not None
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="replicas=0",
    )
    observed = _make_observed(managed=[_make_managed_instance("inst-1", host_id="h1")])
    act = AsyncMock()
    try:
        with (
            patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
            patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
            patch.object(reconciler, "_diff", return_value=[action]),
            patch.object(reconciler, "_act", new=act),
            patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
        ):
            await reconciler._reconcile_one(intent)
        assert status.await_count == 1
        assert status.await_args.kwargs["last_error"] is None
        act.assert_not_awaited()
        assert reconciler._backoff_active(intent.id) is False
    finally:
        await holder.release()


@pytest.mark.anyio
async def test_deferred_drain_renders_non_failed_status_and_keeps_stall(fake_redis):
    from app.services import drain as drain_service

    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    key = "solar:reconcile:instance:inst-1"
    holder = await RedisLease.acquire(key, 30)
    assert holder is not None
    action = Action(
        type=ActionType.EVACUATE,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="test",
        priority=60,
    )
    observed = _make_observed(
        managed=[_make_managed_instance("inst-1", host_id="h1")],
        gateway_aliases={intent.alias},
    )
    intent_db = Mock()
    intent_db.update_status = AsyncMock()
    intent_db.get_intent = AsyncMock(return_value=None)
    act = AsyncMock()
    try:
        with patch("app.services.drain.redis_client", return_value=fake_redis):
            await drain_service.record_stall("h1", "inst-1", "no eligible target")
        with (
            patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
            patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
            patch.object(reconciler, "_diff", return_value=[action]),
            patch.object(reconciler, "_act", new=act),
            patch("app.database.intents.intent_db", intent_db),
            patch("app.services.drain.redis_client", return_value=fake_redis),
        ):
            await reconciler._reconcile_one(intent)

        assert intent_db.update_status.await_count == 1
        assert intent_db.update_status.await_args is not None
        kwargs = intent_db.update_status.await_args.kwargs
        assert kwargs["phase"] == "ready"
        assert kwargs["reconcile"] == "succeeded"
        assert kwargs["status_json"]["last_error"] is None
        act.assert_not_awaited()
        with patch("app.services.drain.redis_client", return_value=fake_redis):
            assert await drain_service.get_stalls("h1", ["inst-1"]) == {
                "inst-1": "no eligible target"
            }
        assert reconciler._backoff_active(intent.id) is False
    finally:
        await holder.release()


@pytest.mark.anyio
async def test_stalled_drain_defers_without_recording_stall(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    key = "solar:reconcile:instance:inst-1"
    holder = await RedisLease.acquire(key, 30)
    assert holder is not None
    action = Action(
        type=ActionType.EVACUATE,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="host draining",
        priority=60,
    )
    observed = _make_observed(managed=[_make_managed_instance("inst-1", host_id="h1")])
    act = AsyncMock()
    try:
        with (
            patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
            patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
            patch.object(reconciler, "_diff", return_value=[action]),
            patch.object(reconciler, "_act", new=act),
            patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
            patch("app.services.drain.record_stall", new=AsyncMock()) as stall,
        ):
            for _ in range(3):
                await reconciler._reconcile_one(intent)
        assert status.await_count == 3
        assert all(call.kwargs["last_error"] is None for call in status.await_args_list)
        act.assert_not_awaited()
        stall.assert_not_awaited()
        assert reconciler._backoff_active(intent.id) is False
        assert reconciler._displace_cooldown == {}
        assert intent.id not in reconciler._settle_until
    finally:
        await holder.release()


@pytest.mark.anyio
async def test_strategy_stop_deferred_preserves_incoming_progress(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(
        replicas=1, strategy="immediate", model_source="repo://test:v2"
    )
    old = _make_managed_instance("i1", host_id="h1", model_source="repo://test:v1")
    observed = _make_observed(managed=[old], gateway_aliases={"test-model"})
    progress = {
        "strategy": "immediate",
        "target_model_source": "repo://test:v2",
        "drifted_instance_ids": ["i1"],
        "phase": "stopping_old",
        "step": "0/1",
        "updated": 0,
        "in_progress": 1,
        "failed": 0,
        "current_host_id": None,
        "current_instance_id": None,
        "pending_hosts": [],
        "failed_hosts": [],
        "started_at": "2026-01-01T00:00:00+00:00",
        "message": "Stopping old replica(s)",
    }
    key = "solar:reconcile:instance:i1"
    holder = await RedisLease.acquire(key, 30)
    assert holder is not None
    act = AsyncMock(return_value=None)
    try:
        with (
            patch.object(reconciler, "_act", new=act),
            patch.object(
                reconciler, "_action_target_is_live", new=AsyncMock(return_value=True)
            ),
            patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
        ):
            await reconciler._continue_strategy(intent, observed, progress)
            assert status.await_args.kwargs["strategy_progress"] == progress
            assert status.await_args.kwargs["last_error"] is None
            act.assert_not_awaited()
            assert reconciler._backoff_active(intent.id) is False

            await holder.release()
            holder = None
            await reconciler._continue_strategy(intent, observed, progress)

        act.assert_awaited_once()
        executed = act.await_args.args[1]
        assert executed.type == ActionType.STOP
        assert executed.instance_id == "i1"
        updated = status.await_args.kwargs["strategy_progress"]
        assert updated["phase"] == "stopping_old"
        assert updated["message"] != progress["message"]
        assert await fake_redis.current_value(key) is None
    finally:
        if holder is not None:
            await holder.release()


@pytest.mark.anyio
@pytest.mark.parametrize("drain_state", ["draining", "drained"])
async def test_observe_skips_draining_hosts_for_displacement(fake_redis, drain_state):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    host = _HostStub(id="h2", name="h2", drain_state=drain_state)
    displaced = {
        "instance_id": "inst-disp",
        "config": {"alias": "other"},
        "_priority": "ephemeral",
    }

    with (
        patch(
            "app.database.hosts.host_db.get_all_hosts",
            new=AsyncMock(return_value=[host]),
        ),
        patch(
            "app.routes.management.resources._fetch_host_resource_snapshot",
            new=AsyncMock(return_value=SimpleNamespace(host_id="h2")),
        ),
        patch(
            "app.redis_state.host_store.get_host_instances",
            new=AsyncMock(return_value=[]),
        ),
        patch(
            "app.redis_state.registry_store.get_registry",
            new=AsyncMock(return_value={}),
        ),
        patch("app.services.placement.filter_durable_hosts", return_value=[]),
        patch("app.services.placement.find_candidates", new=AsyncMock(return_value=[])),
        patch(
            "app.services.placement.find_displaceable_instances",
            new=AsyncMock(return_value=[displaced]),
        ) as find_displaced,
        patch("app.database.jobs.job_db") as mock_job_db,
    ):
        mock_job_db.get_jobs_by_host = AsyncMock(return_value=[])
        observed = await reconciler._observe(intent)

    find_displaced.assert_not_awaited()
    assert observed["displaceable_map"] == {}


@pytest.mark.anyio
async def test_execute_action_shares_its_claim_with_migration_primitives(fake_redis):
    from app.services.reconciliation import _ACTIVE_INSTANCE_CLAIM

    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    action = Action(
        type=ActionType.MIGRATE,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        target_host_id="h2",
        reason="test",
    )
    seen_claims: list[RedisLease | None] = []

    async def act(_intent, _action):
        seen_claims.append(_ACTIVE_INSTANCE_CLAIM.get())

    with (
        patch.object(reconciler, "_act", new=act),
        patch.object(
            reconciler, "_action_target_is_live", new=AsyncMock(return_value=True)
        ),
    ):
        await reconciler._execute_action(intent, action)

    assert len(seen_claims) == 1
    claim = seen_claims[0]
    assert claim is not None
    assert claim.key == "solar:reconcile:instance:inst-1"
    assert not claim.is_owned
    assert await fake_redis.current_value(claim.key) is None


@pytest.mark.anyio
async def test_execute_action_releases_instance_claim_on_action_error(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    key = "solar:reconcile:instance:inst-1"
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="test",
    )

    async def fail_act(_intent, _action):
        assert await fake_redis.current_value(key) is not None
        raise RuntimeError("action boom")

    with (
        patch.object(reconciler, "_act", new=fail_act),
        patch.object(
            reconciler, "_action_target_is_live", new=AsyncMock(return_value=True)
        ),
        pytest.raises(RuntimeError, match="action boom"),
    ):
        await reconciler._execute_action(intent, action)

    assert await fake_redis.current_value(key) is None


@pytest.mark.anyio
async def test_execute_action_releases_instance_claim_on_cancellation(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    key = "solar:reconcile:instance:inst-1"
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="test",
    )
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_act(_intent, _action):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    with (
        patch.object(reconciler, "_act", new=slow_act),
        patch.object(
            reconciler, "_action_target_is_live", new=AsyncMock(return_value=True)
        ),
    ):
        task = asyncio.create_task(reconciler._execute_action(intent, action))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert await fake_redis.current_value(key) is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)

    assert cancelled.is_set()
    assert await fake_redis.current_value(key) is None


@pytest.mark.anyio
async def test_execute_action_releases_claim_when_intent_lease_is_lost(fake_redis):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    lease = await RedisLease.acquire(_LOCK_KEY, 30, renew_interval_s=0.02)
    assert lease is not None
    key = "solar:reconcile:instance:inst-1"
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="test",
    )
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_act(_intent, _action):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    try:
        with (
            patch.object(reconciler, "_act", new=slow_act),
            patch.object(
                reconciler, "_action_target_is_live", new=AsyncMock(return_value=True)
            ),
        ):
            task = asyncio.create_task(
                reconciler._execute_action(intent, action, lease=lease)
            )
            await asyncio.wait_for(started.wait(), timeout=1.0)
            assert await fake_redis.current_value(key) is not None
            fake_redis.overwrite(_LOCK_KEY, "other-replica")
            with pytest.raises(LeaseLostError):
                await asyncio.wait_for(task, timeout=2.0)
        assert cancelled.is_set()
        assert await fake_redis.current_value(key) is None
    finally:
        await lease.release()


@pytest.mark.anyio
async def test_execute_action_defers_when_instance_claim_is_lost_mid_action(
    fake_redis,
):
    reconciler = Reconciler()
    intent = _make_intent(replicas=1)
    key = "solar:reconcile:instance:inst-1"
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="test",
    )
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_act(_intent, _action):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    with (
        patch("app.services.reconciliation.INSTANCE_CLAIM_TTL_S", 0.12),
        patch.object(reconciler, "_act", new=slow_act),
        patch.object(
            reconciler, "_action_target_is_live", new=AsyncMock(return_value=True)
        ),
    ):
        task = asyncio.create_task(reconciler._execute_action(intent, action))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert await fake_redis.current_value(key) is not None
        fake_redis.overwrite(key, "other-owner")
        with pytest.raises(ActionDeferred):
            await asyncio.wait_for(task, timeout=2.0)

    assert cancelled.is_set()
    assert await fake_redis.current_value(key) == "other-owner"


@pytest.mark.anyio
async def test_stale_action_target_in_delete_branch_preserves_prior_error(fake_redis):
    reconciler = Reconciler()
    intent, prior = _intent_with_prior_error(replicas=0)
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="replicas=0",
    )
    observed = _make_observed(managed=[_make_managed_instance("inst-1", host_id="h1")])
    act = AsyncMock()
    with (
        patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
        patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
        patch.object(reconciler, "_diff", return_value=[action]),
        patch.object(reconciler, "_act", new=act),
        patch(
            "app.redis_state.host_store.get_host_instances",
            new=AsyncMock(return_value=[]),
        ),
        patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
    ):
        await reconciler._reconcile_one(intent)
    assert status.await_count == 1
    assert status.await_args is not None
    assert status.await_args.kwargs["last_error"] == prior.model_dump()
    assert reconciler._backoff_active(intent.id) is False
    act.assert_not_awaited()


@pytest.mark.anyio
async def test_deferred_action_preserves_previous_error_without_backoff(fake_redis):
    reconciler = Reconciler()
    intent, prior = _intent_with_prior_error(replicas=1)
    key = "solar:reconcile:instance:inst-1"
    holder = await RedisLease.acquire(key, 30)
    assert holder is not None
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="test",
    )
    observed = _make_observed(managed=[_make_managed_instance("inst-1", host_id="h1")])
    act = AsyncMock()
    try:
        with (
            patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
            patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
            patch.object(reconciler, "_diff", return_value=[action]),
            patch.object(reconciler, "_act", new=act),
            patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
        ):
            await reconciler._reconcile_one(intent)
        assert status.await_count == 1
        assert status.await_args.kwargs["last_error"] == prior.model_dump()
        assert reconciler._backoff_active(intent.id) is False
        assert intent.id not in reconciler._backoff
        act.assert_not_awaited()
    finally:
        await holder.release()


@pytest.mark.anyio
async def test_deferred_delete_preserves_previous_error(fake_redis):
    reconciler = Reconciler()
    intent, prior = _intent_with_prior_error(replicas=0)
    key = "solar:reconcile:instance:inst-1"
    holder = await RedisLease.acquire(key, 30)
    assert holder is not None
    action = Action(
        type=ActionType.STOP,
        intent_id=intent.id,
        alias=intent.alias,
        host_id="h1",
        instance_id="inst-1",
        reason="replicas=0",
    )
    observed = _make_observed(managed=[_make_managed_instance("inst-1", host_id="h1")])
    act = AsyncMock()
    try:
        with (
            patch.object(reconciler, "_release_finished_reservations", new=AsyncMock()),
            patch.object(reconciler, "_observe", new=AsyncMock(return_value=observed)),
            patch.object(reconciler, "_diff", return_value=[action]),
            patch.object(reconciler, "_act", new=act),
            patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
        ):
            await reconciler._reconcile_one(intent)
        assert status.await_count == 1
        assert status.await_args.kwargs["last_error"] == prior.model_dump()
        assert reconciler._backoff_active(intent.id) is False
        assert intent.id not in reconciler._backoff
        act.assert_not_awaited()
    finally:
        await holder.release()


@pytest.mark.anyio
async def test_rolling_strategy_stale_target_preserves_progress_and_prior_error():
    reconciler = Reconciler()
    intent, prior = _intent_with_prior_error(
        replicas=2, strategy="rolling", model_source="repo://test:v2"
    )
    old = _make_managed_instance("i1", host_id="h1", model_source="repo://test:v1")
    replacement = _make_managed_instance(
        "inst-new-1", host_id="h1", model_source="repo://test:v2"
    )
    observed = _make_observed(
        managed=[old, replacement], gateway_aliases={"test-model"}
    )
    progress = {
        "strategy": "rolling",
        "target_model_source": "repo://test:v2",
        "drifted_instance_ids": ["i1"],
        "phase": "waiting_healthy",
        "step": "1/2",
        "updated": 0,
        "in_progress": 1,
        "failed": 0,
        "current_host_id": "h1",
        "current_instance_id": "inst-new-1",
        "pending_hosts": ["h2"],
        "failed_hosts": [],
        "started_at": "2026-01-01T00:00:00+00:00",
        "message": "Waiting for replacement",
    }
    act = AsyncMock(return_value=None)
    with (
        patch.object(reconciler, "_act", new=act),
        patch.object(
            reconciler, "_action_target_is_live", new=AsyncMock(return_value=False)
        ),
        patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
    ):
        await reconciler._continue_strategy(intent, observed, progress)
    assert status.await_args is not None
    assert status.await_args.kwargs["strategy_progress"] == progress
    assert status.await_args.kwargs["last_error"] == prior.model_dump()
    act.assert_not_awaited()
    assert reconciler._backoff_active(intent.id) is False


@pytest.mark.anyio
async def test_rolling_strategy_stop_deferred_preserves_progress_and_prior_error(
    fake_redis,
):
    reconciler = Reconciler()
    intent, prior = _intent_with_prior_error(
        replicas=2, strategy="rolling", model_source="repo://test:v2"
    )
    old = _make_managed_instance("i1", host_id="h1", model_source="repo://test:v1")
    replacement = _make_managed_instance(
        "inst-new-1", host_id="h1", model_source="repo://test:v2"
    )
    observed = _make_observed(
        managed=[old, replacement], gateway_aliases={"test-model"}
    )
    progress = {
        "strategy": "rolling",
        "target_model_source": "repo://test:v2",
        "drifted_instance_ids": ["i1"],
        "phase": "waiting_healthy",
        "step": "1/2",
        "updated": 0,
        "in_progress": 1,
        "failed": 0,
        "current_host_id": "h1",
        "current_instance_id": "inst-new-1",
        "pending_hosts": ["h2"],
        "failed_hosts": [],
        "started_at": "2026-01-01T00:00:00+00:00",
        "message": "Waiting for replacement",
    }
    key = "solar:reconcile:instance:i1"
    holder = await RedisLease.acquire(key, 30)
    assert holder is not None
    act = AsyncMock(return_value=None)
    try:
        with (
            patch.object(reconciler, "_act", new=act),
            patch.object(
                reconciler, "_action_target_is_live", new=AsyncMock(return_value=True)
            ),
            patch.object(reconciler, "_update_status", new=AsyncMock()) as status,
        ):
            await reconciler._continue_strategy(intent, observed, progress)
            assert status.await_args.kwargs["strategy_progress"] == progress
            assert status.await_args.kwargs["strategy_progress"]["phase"] == (
                "waiting_healthy"
            )
            assert status.await_args.kwargs["last_error"] == prior.model_dump()
            act.assert_not_awaited()
            assert reconciler._backoff_active(intent.id) is False

            await holder.release()
            holder = None
            await reconciler._continue_strategy(intent, observed, progress)

        act.assert_awaited_once()
        executed = act.await_args.args[1]
        assert executed.type == ActionType.STOP
        assert executed.instance_id == "i1"
        updated = status.await_args.kwargs["strategy_progress"]
        assert updated["phase"] == "retiring_old"
        assert updated["current_old_instance_id"] == "i1"
        assert status.await_args.kwargs["last_error"] is None
        assert await fake_redis.current_value(key) is None
    finally:
        if holder is not None:
            await holder.release()
