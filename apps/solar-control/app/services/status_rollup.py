"""Daily rollup materializer for the public status page's uptime history.

Closed UTC days are aggregated from ``instance_state_history`` into the daily
rollup tables (per-alias rows and per-instance tick signatures) so status reads
no longer scan 90 days of raw samples. The current UTC day is never materialized
here: status reads compute it from raw history so availability stays live.
Missing markers fall back to raw in the status read as one coalesced statement,
so a pending catch-up does not add a per-day aggregate to every status build.
"""

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone

from app.database.state_history import (
    CLOSE_GRACE_SECONDS,
    DAY_SECONDS,
    MATERIALIZE_STATEMENT_TIMEOUT_SECONDS,
    STATUS_WINDOW_DAYS,
    state_history_db,
    utc_day_start,
)
from app.redis_state.connection import redis_client

logger = logging.getLogger(__name__)

# Rollup coverage matches the status page's 90-day UTC bucket window
# (today plus the previous 89 closed days).
# Let a tick written just before midnight land before closing the day.
_CLOSE_GRACE_SECONDS = CLOSE_GRACE_SECONDS
# Hourly check; cheap once every closed day has a marker.
_CHECK_INTERVAL_SECONDS = 3600.0
_LOCK_KEY = "solar:status_rollup:lock"
# Held only for one pass and released in finally; a short TTL bounds recovery
# if a replica dies mid-pass. Per-day advisory locks in materialize_status_day
# keep overlapping passes safe if a very large catch-up outlives the lease.
_LOCK_TTL_SECONDS = 600.0
_MAX_CONCURRENCY = 4
# One closed day's materialization is a day-wide aggregate plus its rewrite. A
# day whose query hangs must fail and be retried on the next pass instead of
# holding its semaphore slot, the whole pass and the Redis lease forever. The
# client bound sits slightly above the session's server-side statement_timeout
# so a slow day surfaces the Postgres cancellation error instead of a generic
# client-side timeout racing it.
_DAY_TIMEOUT_SECONDS = MATERIALIZE_STATEMENT_TIMEOUT_SECONDS + 5.0
_RELEASE_LOCK_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""


class StatusRollup:
    """Background loop that materializes closed UTC days for the status page."""

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._running = False

    async def start(self) -> None:
        """Start the catch-up/daily materializer loop."""
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop())
        logger.info(
            "Status daily rollup started (window=%dd, check=%.0fs)",
            STATUS_WINDOW_DAYS,
            _CHECK_INTERVAL_SECONDS,
        )

    async def stop(self) -> None:
        """Stop the materializer loop."""
        self._running = False
        self._stop_event.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("Status daily rollup stopped")

    async def _loop(self) -> None:
        while self._running:
            try:
                await self._tick()
            except Exception:
                logger.exception("Status daily rollup pass failed")

            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=_CHECK_INTERVAL_SECONDS,
                )
            except asyncio.TimeoutError:
                pass

    async def _tick(self, now: datetime | None = None) -> int:
        """Run a catch-up pass unless another replica holds the lock.

        The Redis lease is advisory: when Redis is unreachable the pass still
        runs because materialize_status_day serializes overlapping days with
        Postgres advisory locks. The lease is released in a finally block with
        a compare-and-delete so a pass that overran its TTL cannot drop a
        successor's lease.
        """
        token = uuid.uuid4().hex
        try:
            acquired = await redis_client().set(
                _LOCK_KEY,
                token,
                nx=True,
                px=int(_LOCK_TTL_SECONDS * 1000),
            )
        except Exception:
            logger.warning(
                "Status daily rollup lock unavailable; running without lease",
                exc_info=True,
            )
            return await self.run_once(now)
        if not acquired:
            return 0
        try:
            return await self.run_once(now)
        finally:
            try:
                await redis_client().eval(_RELEASE_LOCK_SCRIPT, 1, _LOCK_KEY, token)
            except Exception:
                logger.warning("Status daily rollup lock release failed", exc_info=True)

    async def run_once(self, now: datetime | None = None) -> int:
        """Materialize every due closed day missing a marker.

        Returns the number of days materialized successfully. Per-day failures
        are logged and left for the next pass; the raw fallback covers those
        days in the meantime. Each day is bounded by ``_DAY_TIMEOUT_SECONDS``
        so a day that hangs rather than failing times out and is left for the
        next pass instead of stalling the pass.
        """
        now = now or datetime.now(timezone.utc)
        today_start = utc_day_start(now)
        window_start = today_start - timedelta(days=STATUS_WINDOW_DAYS - 1)
        markers = await state_history_db.rollup_day_markers(window_start, today_start)
        due: list[datetime] = []
        day = window_start
        while day < today_start:
            day_end = day + timedelta(seconds=DAY_SECONDS)
            if day not in markers and now >= day_end + timedelta(
                seconds=_CLOSE_GRACE_SECONDS
            ):
                due.append(day)
            day = day_end
        if not due:
            return 0

        semaphore = asyncio.Semaphore(_MAX_CONCURRENCY)

        async def materialize_one(day_start: datetime) -> int | None:
            async with semaphore:
                try:
                    async with asyncio.timeout(_DAY_TIMEOUT_SECONDS):
                        return await state_history_db.materialize_status_day(
                            day_start, now=now
                        )
                except TimeoutError:
                    logger.warning(
                        "Status daily rollup timed out for %s; retrying next pass",
                        day_start.isoformat(),
                    )
                    return None
                except Exception:
                    logger.exception(
                        "Status daily rollup failed for %s", day_start.isoformat()
                    )
                    return None

        results = await asyncio.gather(
            *(materialize_one(day_start) for day_start in due)
        )
        succeeded = [rows for rows in results if rows is not None]
        logger.info(
            "Status daily rollup materialized %d/%d days (%d rows)",
            len(succeeded),
            len(due),
            sum(succeeded),
        )
        return len(succeeded)


status_rollup = StatusRollup()
