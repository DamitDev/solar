"""Tests for the full status summary response cache."""

import asyncio
import logging
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from app.config import settings
from app.services.status_summary import StatusSummaryService


class _Payload:
    """Stand-in for StatusSummary: build() re-stamps generated_at."""

    def __init__(self, value: str = "payload") -> None:
        self.value = value
        self.generated_at = "build-time"

    def model_copy(self, update: dict | None = None) -> "_Payload":
        copied = _Payload(self.value)
        for key, value in (update or {}).items():
            setattr(copied, key, value)
        return copied


@pytest.mark.anyio
async def test_build_reuses_the_response_within_ttl():
    svc = StatusSummaryService()
    build = AsyncMock(return_value=_Payload())
    with patch.object(svc, "_build", build):
        first = await svc.build()
        second = await svc.build()
        assert build.await_count == 1
    assert first.value == second.value == "payload"
    assert first.generated_at != "build-time"


@pytest.mark.anyio
async def test_build_rebuilds_after_the_ttl(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    build = AsyncMock(side_effect=[_Payload("old"), _Payload("new")])
    with patch.object(svc, "_build", build):
        old = await svc.build()
        await asyncio.sleep(0)
        assert old.value == "old"
        clock[0] += 11
        fresh = await svc.build()
        await asyncio.sleep(0)
        assert fresh.value == "new"
        assert svc._refresh_task is None
        assert svc._response is not None
        assert svc._response.value == "new"
    assert build.await_count == 2


@pytest.mark.anyio
async def test_regular_poll_after_the_ttl_awaits_fresh_payload(monkeypatch):
    """A 60 s poll interval with a 10 s TTL must not stay one poll behind."""
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    build = AsyncMock(
        side_effect=[_Payload("first"), _Payload("second"), _Payload("third")]
    )
    with patch.object(svc, "_build", build):
        first = await svc.build()
        await asyncio.sleep(0)
        assert first.value == "first"

        clock[0] += 60
        second = await svc.build()
        await asyncio.sleep(0)
        assert second.value == "second"

        clock[0] += 60
        third = await svc.build()
        await asyncio.sleep(0)
        assert third.value == "third"
        assert svc._refresh_task is None
    assert build.await_count == 3


@pytest.mark.anyio
async def test_build_is_single_flight():
    svc = StatusSummaryService()
    gate = asyncio.Event()
    started = asyncio.Event()
    calls = 0

    async def slow(*_args) -> _Payload:
        nonlocal calls
        calls += 1
        started.set()
        await gate.wait()
        return _Payload()

    with patch.object(svc, "_build", side_effect=slow):
        tasks = [asyncio.create_task(svc.build()) for _ in range(5)]
        await started.wait()
        assert calls == 1
        gate.set()
        results = await asyncio.gather(*tasks)

    await asyncio.sleep(0)
    assert calls == 1
    assert all(result.value == "payload" for result in results)
    assert svc._response is not None
    assert svc._refresh_task is None
    with patch.object(svc, "_build", new_callable=AsyncMock) as rebuild:
        await svc.build()
        rebuild.assert_not_awaited()


@pytest.mark.anyio
async def test_cancelled_cold_caller_does_not_cancel_shared_build():
    svc = StatusSummaryService()
    gate = asyncio.Event()
    started = asyncio.Event()
    calls = 0

    async def slow(*_args) -> _Payload:
        nonlocal calls
        calls += 1
        started.set()
        await gate.wait()
        return _Payload()

    with patch.object(svc, "_build", side_effect=slow):
        first = asyncio.create_task(svc.build())
        await started.wait()
        second = asyncio.create_task(svc.build())
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert not second.done()
        assert svc._refresh_task is not None
        gate.set()
        result = await second

    await asyncio.sleep(0)
    assert calls == 1
    assert result.value == "payload"
    assert svc._response is not None
    assert svc._refresh_task is None


@pytest.mark.anyio
async def test_expired_response_awaits_rebuild_and_serves_stale_only_in_flight(
    monkeypatch,
):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])

    class _StaleClockDatetime(datetime):
        current = datetime(2026, 10, 9, 12, 0, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current

    with patch("app.services.status_summary.datetime", _StaleClockDatetime):
        svc = StatusSummaryService()
        with patch.object(svc, "_build", AsyncMock(return_value=_Payload("old"))):
            old = await svc.build()
        await asyncio.sleep(0)
        assert old.value == "old"
        assert svc._response is not None
        assert svc._response.generated_at == _StaleClockDatetime.current.isoformat()

        clock[0] += 11
        _StaleClockDatetime.current = datetime(2026, 10, 9, 12, 5, tzinfo=timezone.utc)
        stale_time = _StaleClockDatetime.current.isoformat()
        gate = asyncio.Event()
        started = asyncio.Event()
        calls = 0

        async def slow(*_args) -> _Payload:
            nonlocal calls
            calls += 1
            started.set()
            await gate.wait()
            return _Payload("new")

        with patch.object(svc, "_build", side_effect=slow):
            # The first reader after expiry waits for the rebuilt payload.
            reader = asyncio.create_task(svc.build())
            await started.wait()
            assert not reader.done()

            # Readers arriving while that refresh is in flight get the previous
            # payload restamped, without starting another build.
            stale_results = await asyncio.gather(svc.build(), svc.build(), svc.build())
            await asyncio.sleep(0)
            assert calls == 1
            assert all(result.value == "old" for result in stale_results)
            for result in stale_results:
                assert result.generated_at == stale_time
                assert result.generated_at != svc._response.generated_at
            assert svc._refresh_task is not None

            gate.set()
            fresh = await reader
            await asyncio.sleep(0)
            assert fresh.value == "new"
            assert svc._refresh_task is None
            assert svc._response_expires_at == pytest.approx(
                clock[0] + settings.status_response_cache_ttl_s
            )
            assert (await svc.build()).value == "new"
            assert svc._refresh_task is None
        assert calls == 1


@pytest.mark.anyio
async def test_expired_reader_wait_is_bounded_while_the_refresh_keeps_running(
    monkeypatch,
):
    """A degraded rebuild must not park the first reader past its own wait."""
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()

    # A cold reader has no previous payload to fall back to: it keeps waiting
    # for the rebuild even past the reader wait.
    cold_started = asyncio.Event()
    cold_gate = asyncio.Event()

    async def cold(*_args) -> _Payload:
        cold_started.set()
        await cold_gate.wait()
        return _Payload("old")

    with patch.object(svc, "_build", side_effect=cold):
        cold_reader = asyncio.create_task(svc.build())
        await cold_started.wait()
        clock[0] += settings.status_reader_wait_s + 1
        for _ in range(5):
            await asyncio.sleep(0)
        assert not cold_reader.done()
        cold_gate.set()
        assert (await cold_reader).value == "old"
    await asyncio.sleep(0)
    assert svc._refresh_task is None

    clock[0] += 11
    started = asyncio.Event()
    gate = asyncio.Event()
    calls = 0

    async def slow(*_args) -> _Payload:
        nonlocal calls
        calls += 1
        started.set()
        await gate.wait()
        return _Payload("new")

    with patch.object(svc, "_build", side_effect=slow):
        reader = asyncio.create_task(svc.build())
        await started.wait()
        assert calls == 1
        # Inside the reader wait the reader is still parked on the rebuild.
        assert not reader.done()
        task = svc._refresh_task
        assert task is not None

        # Past the reader wait the reader is served the previous payload while
        # the shared refresh keeps running; the timed-out wait must not cancel
        # the shared build.
        clock[0] += settings.status_reader_wait_s + 1
        for _ in range(5):
            await asyncio.sleep(0)
        assert reader.done()
        stale = await reader
        assert stale.value == "old"
        assert svc._refresh_task is task
        assert not task.done()
        assert calls == 1
        assert svc._response is not None
        assert svc._response.value == "old"

        # The shared refresh still stores its result for the next reader.
        gate.set()
        assert (await task).value == "new"
        await asyncio.sleep(0)
    assert svc._refresh_task is None
    assert svc._response is not None
    assert svc._response.value == "new"
    assert (await svc.build()).value == "new"
    assert calls == 1


@pytest.mark.anyio
async def test_failed_expired_refresh_keeps_stale_and_retries(monkeypatch, caplog):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    with patch.object(svc, "_build", AsyncMock(return_value=_Payload("old"))):
        old = await svc.build()
    await asyncio.sleep(0)
    assert old.value == "old"

    clock[0] += 11
    build = AsyncMock(side_effect=[RuntimeError("boom"), _Payload("new")])
    with caplog.at_level(logging.WARNING), patch.object(svc, "_build", build):
        stale = await svc.build()
        assert stale.value == "old"
        for _ in range(5):
            await asyncio.sleep(0)
        assert svc._refresh_task is None
        assert svc._response is not None
        assert svc._response.value == "old"
        assert "Status summary: refresh failed" in caplog.text
        assert "Task exception was never retrieved" not in caplog.text

        fresh = await svc.build()
        assert fresh.value == "new"
        await asyncio.sleep(0)
        assert svc._refresh_task is None
        assert svc._response is not None
        assert svc._response.value == "new"
    assert build.await_count == 2


@pytest.mark.anyio
async def test_stale_payload_past_the_age_cap_is_not_served(monkeypatch):
    """A long outage must stop answering 200 with last-good data.

    The previous payload may stand in for a failed rebuild until
    ``status_stale_max_age_s`` past its expiry; past that bound the failure is
    re-raised (the route answers 5xx, the SPA's unreachable alert) instead of
    re-stamping stale data as live.
    """
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    with patch.object(svc, "_build", AsyncMock(return_value=_Payload("old"))):
        assert (await svc.build()).value == "old"
    await asyncio.sleep(0)
    expires_at = svc._response_expires_at
    assert expires_at == pytest.approx(100.0 + settings.status_response_cache_ttl_s)

    failed = AsyncMock(side_effect=RuntimeError("boom"))
    with patch.object(svc, "_build", failed):
        # An hour past expiry the payload is far too old to pass for live: the
        # failed rebuild re-raises instead of re-stamping it.
        clock[0] = expires_at + 3600
        with pytest.raises(RuntimeError):
            await svc.build()
        await asyncio.sleep(0)
        assert svc._refresh_task is None
        # The next reader fails again instead of being handed the old payload.
        with pytest.raises(RuntimeError):
            await svc.build()

        # At the cap the previous payload may still be served ...
        clock[0] = expires_at + settings.status_stale_max_age_s
        assert (await svc.build()).value == "old"
        await asyncio.sleep(0)
        assert svc._refresh_task is None

        # ... and one second later it is too old.
        clock[0] += 1
        with pytest.raises(RuntimeError):
            await svc.build()
    assert svc._response is not None
    assert svc._response.value == "old"


@pytest.mark.anyio
async def test_past_the_age_cap_readers_wait_for_the_rebuild_instead_of_stale(
    monkeypatch,
):
    """An over-age payload is not served even while a rebuild is in flight."""
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    with patch.object(svc, "_build", AsyncMock(return_value=_Payload("old"))):
        assert (await svc.build()).value == "old"
    await asyncio.sleep(0)

    clock[0] = svc._response_expires_at + settings.status_stale_max_age_s + 1
    started = asyncio.Event()
    gate = asyncio.Event()

    async def slow(*_args) -> _Payload:
        started.set()
        await gate.wait()
        return _Payload("new")

    with patch.object(svc, "_build", side_effect=slow):
        first = asyncio.create_task(svc.build())
        await started.wait()
        # Arriving while that rebuild is in flight, a second reader gets no
        # stale fallback: it waits for the rebuild like a cold reader.
        second = asyncio.create_task(svc.build())
        await asyncio.sleep(0)
        assert not second.done()
        gate.set()
        assert (await first).value == "new"
        assert (await second).value == "new"

    await asyncio.sleep(0)
    assert svc._refresh_task is None
    assert svc._response is not None
    assert svc._response.value == "new"


@pytest.mark.anyio
async def test_cold_waiters_share_one_failed_refresh_and_retry_later():
    svc = StatusSummaryService()
    gate = asyncio.Event()
    started = asyncio.Event()
    calls = 0

    async def failing(*_args) -> _Payload:
        nonlocal calls
        calls += 1
        started.set()
        await gate.wait()
        raise RuntimeError("cold build failed")

    with patch.object(svc, "_build", side_effect=failing):
        first = asyncio.create_task(svc.build())
        await started.wait()
        second = asyncio.create_task(svc.build())
        await asyncio.sleep(0)
        gate.set()
        results = await asyncio.gather(first, second, return_exceptions=True)

    await asyncio.sleep(0)
    assert calls == 1
    assert all(isinstance(result, RuntimeError) for result in results)
    assert svc._response is None
    assert svc._refresh_task is None

    retry = AsyncMock(return_value=_Payload("recovered"))
    with patch.object(svc, "_build", retry):
        fresh = await svc.build()
    assert fresh.value == "recovered"
    assert retry.await_count == 1
    assert svc._response is not None


@pytest.mark.anyio
async def test_a_hung_refresh_is_bounded_and_the_next_reader_retries(
    monkeypatch, caplog
):
    """A build that never returns must not pin the stale payload forever."""
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    with patch.object(svc, "_build", AsyncMock(return_value=_Payload("old"))):
        assert (await svc.build()).value == "old"
    await asyncio.sleep(0)

    clock[0] += 11
    started = asyncio.Event()
    never = asyncio.Event()
    calls = 0

    async def hung(*_args) -> _Payload:
        nonlocal calls
        calls += 1
        started.set()
        await never.wait()
        return _Payload("hung")

    with (
        caplog.at_level(logging.WARNING),
        patch.object(svc, "_build", side_effect=hung),
    ):
        reader = asyncio.create_task(svc.build())
        await started.wait()
        # Inside the bound the hung refresh behaves as before: other readers
        # are served the previous payload and no second build starts.
        assert (await svc.build()).value == "old"
        assert calls == 1

        # The hung build overruns the bound: it is cancelled, the shared slot
        # is freed, and the waiting reader is past neither the reader wait nor
        # the stale cap, so it still falls back to the previous payload.
        clock[0] += settings.status_refresh_timeout_s + 1
        for _ in range(5):
            await asyncio.sleep(0)
        assert svc._refresh_task is None
        assert "Status summary: refresh failed" in caplog.text
        assert (await reader).value == "old"
        assert svc._response is not None
        assert svc._response.value == "old"

    retry = AsyncMock(return_value=_Payload("new"))
    with patch.object(svc, "_build", retry):
        fresh = await svc.build()
    assert fresh.value == "new"
    assert retry.await_count == 1
    await asyncio.sleep(0)
    assert svc._refresh_task is None
    assert svc._response is not None
    assert svc._response.value == "new"


@pytest.mark.anyio
async def test_stop_cancels_current_and_detached_refresh_tasks():
    svc = StatusSummaryService()
    first_started = asyncio.Event()
    first_gate = asyncio.Event()

    async def first_slow(*_args) -> _Payload:
        first_started.set()
        await first_gate.wait()
        return _Payload("first")

    with patch.object(svc, "_build", side_effect=first_slow):
        first_reader = asyncio.create_task(svc.build())
        await first_started.wait()
        current = svc._refresh_task
        assert current is not None
        svc.clear_cache()
        assert current in svc._detached_tasks
        assert svc._refresh_task is None

        second_started = asyncio.Event()
        second_gate = asyncio.Event()

        async def second_slow(*_args) -> _Payload:
            second_started.set()
            await second_gate.wait()
            return _Payload("second")

        with patch.object(svc, "_build", side_effect=second_slow):
            second_reader = asyncio.create_task(svc.build())
            await second_started.wait()
            current_second = svc._refresh_task
            assert current_second is not None
            assert current_second is not current

            await svc.stop()
            assert svc._refresh_task is None
            assert svc._detached_tasks == set()
            assert current.cancelled()
            assert current_second.cancelled()

            for reader in (first_reader, second_reader):
                with pytest.raises(asyncio.CancelledError):
                    await reader

    # Idempotent when nothing is in flight.
    await svc.stop()


@pytest.mark.anyio
async def test_clear_cache_during_expired_rebuild_does_not_store(
    monkeypatch,
):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    with patch.object(svc, "_build", AsyncMock(return_value=_Payload("old"))):
        await svc.build()
    await asyncio.sleep(0)

    clock[0] += 11
    started = asyncio.Event()
    gate = asyncio.Event()

    async def slow(*_args) -> _Payload:
        started.set()
        await gate.wait()
        return _Payload("pre-clear")

    with patch.object(svc, "_build", side_effect=slow):
        reader = asyncio.create_task(svc.build())
        await started.wait()
        task = svc._refresh_task
        assert task is not None
        svc.clear_cache()
        assert task in svc._detached_tasks
        gate.set()
        result = await reader
        await asyncio.sleep(0)
        assert result.value == "pre-clear"
        assert svc._response is None
        assert svc._refresh_task is None
        assert task not in svc._detached_tasks

    fresh_build = AsyncMock(return_value=_Payload("fresh"))
    with patch.object(svc, "_build", fresh_build):
        fresh = await svc.build()
    assert fresh.value == "fresh"
    assert fresh_build.await_count == 1
    assert svc._response is not None


@pytest.mark.anyio
async def test_clear_cache_detaches_old_task_and_identity_guard_keeps_new_task(
    monkeypatch,
):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    with patch.object(svc, "_build", AsyncMock(return_value=_Payload("warm"))):
        await svc.build()
    await asyncio.sleep(0)

    clock[0] += 11
    old_gate = asyncio.Event()
    old_started = asyncio.Event()

    async def old_slow(*_args) -> _Payload:
        old_started.set()
        await old_gate.wait()
        return _Payload("old-build")

    with patch.object(svc, "_build", side_effect=old_slow):
        old_reader = asyncio.create_task(svc.build())
        await old_started.wait()
        old_task = svc._refresh_task
        assert old_task is not None
        svc.clear_cache()
        assert svc._refresh_task is None
        assert old_task in svc._detached_tasks

        new_gate = asyncio.Event()
        new_started = asyncio.Event()

        async def new_slow(*_args) -> _Payload:
            new_started.set()
            await new_gate.wait()
            return _Payload("new-build")

        with patch.object(svc, "_build", side_effect=new_slow):
            new_waiter = asyncio.create_task(svc.build())
            await new_started.wait()
            new_task = svc._refresh_task
            assert new_task is not None
            assert new_task is not old_task

            old_gate.set()
            old_result = await old_reader
            await asyncio.sleep(0)
            assert old_result.value == "old-build"
            assert svc._response is None
            assert svc._refresh_task is new_task
            assert old_task not in svc._detached_tasks

            new_gate.set()
            result = await new_waiter
        assert result.value == "new-build"
        assert svc._response is not None
        assert svc._response.value == "new-build"
        await asyncio.sleep(0)
        assert svc._refresh_task is None


@pytest.mark.anyio
async def test_clear_cache_forces_a_rebuild():
    svc = StatusSummaryService()
    build = AsyncMock(return_value=_Payload())
    with patch.object(svc, "_build", build):
        await svc.build()
        await asyncio.sleep(0)
        svc.clear_cache()
        await svc.build()
    assert build.await_count == 2


@pytest.mark.anyio
async def test_a_build_that_raced_an_invalidation_is_not_stored_and_next_reader_rebuilds():
    svc = StatusSummaryService()
    gate = asyncio.Event()
    started = asyncio.Event()
    calls = 0

    async def slow(*_args) -> _Payload:
        nonlocal calls
        calls += 1
        started.set()
        await gate.wait()
        return _Payload("old")

    with patch.object(svc, "_build", side_effect=slow):
        stale = asyncio.create_task(svc.build())
        await started.wait()
        svc.clear_cache()
        gate.set()
        result = await stale
    await asyncio.sleep(0)

    assert calls == 1
    assert result.value == "old"
    assert svc._response is None
    assert svc._refresh_task is None

    new_build = AsyncMock(return_value=_Payload("new"))
    with patch.object(svc, "_build", new_build):
        fresh = await svc.build()
    assert fresh.value == "new"
    assert new_build.await_count == 1
    assert svc._response is not None


def test_status_cache_wait_timeout_setting_is_removed():
    assert not hasattr(settings, "status_cache_wait_timeout_s")


@pytest.mark.anyio
async def test_cached_reuses_within_its_ttl(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    loader = AsyncMock(return_value="value")
    assert await svc._cached("key", loader) == "value"
    clock[0] += 30
    assert await svc._cached("key", loader) == "value"
    assert loader.await_count == 1


@pytest.mark.anyio
async def test_cached_rebuilds_after_its_ttl(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    loader = AsyncMock(return_value="value")
    assert await svc._cached("key", loader) == "value"
    clock[0] += 61
    assert await svc._cached("key", loader) == "value"
    assert loader.await_count == 2


@pytest.mark.anyio
async def test_cached_prunes_expired_entries(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    await svc._cached("a", AsyncMock(return_value="a"))
    clock[0] += 11
    await svc._cached("b", AsyncMock(return_value="b"))
    assert set(svc._cache) == {"a", "b"}
    clock[0] += 50  # a expired at 160, b still valid until 171
    await svc._cached("c", AsyncMock(return_value="c"))
    assert set(svc._cache) == {"b", "c"}


@pytest.mark.anyio
async def test_cached_keeps_a_value_the_caller_rejects_out_of_the_cache(monkeypatch):
    """A degraded value is returned but not stored, so the next call reloads."""
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    loader = AsyncMock(side_effect=["degraded", "good"])

    def cache_if(value: str) -> bool:
        return value != "degraded"

    assert await svc._cached("key", loader, cache_if=cache_if) == "degraded"
    assert "key" not in svc._cache

    assert await svc._cached("key", loader, cache_if=cache_if) == "good"
    assert "key" in svc._cache
    assert loader.await_count == 2


@pytest.mark.anyio
async def test_cached_keys_own_their_deadline(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    svc = StatusSummaryService()
    first = AsyncMock(return_value="a")
    second = AsyncMock(return_value="b")
    await svc._cached("a", first)
    clock[0] += 30
    await svc._cached("b", second)
    clock[0] += 31
    await svc._cached("a", first)
    assert first.await_count == 2
    assert second.await_count == 1
