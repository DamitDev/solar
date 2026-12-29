"""PostgreSQL-backed instance state history (batch insert + windowed reads)."""

import json
import logging
import time
from collections.abc import Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Self

from sqlalchemy import (
    Text,
    and_,
    cast,
    delete,
    false,
    func,
    insert,
    literal_column,
    or_,
    select,
    text,
    union,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.config import settings

from .connection import get_session_factory, isolated_db_op
from .tables import (
    InstanceStateDailyRollupDayRow,
    InstanceStateDailyRollupRow,
    InstanceStateDailyRollupSignatureRow,
    InstanceStateHistoryRow,
)

logger = logging.getLogger(__name__)

STATE_RUNNING = "running"
STATE_OFFLINE = "offline"
DAY_SECONDS = 86400
# Let a tick written just before UTC midnight land before closing the day.
CLOSE_GRACE_SECONDS = 300.0
# Status page uptime window: today plus the previous 89 closed UTC days. Shared
# by the read side and the daily rollup materializer.
STATUS_WINDOW_DAYS = 90
# Bound on the statements of the rollup materializer: one closed day's rewrite
# and the pass's day-marker read. Both run under ``@isolated_db_op`` (a
# shielded task), and a rewrite holds the per-day advisory lock, so a query
# that hangs rather than failing must be cancelled by Postgres instead of
# holding its pool connection (and the lock) forever.
MATERIALIZE_STATEMENT_TIMEOUT_SECONDS = 300.0

Buckets = dict[int, tuple[int, int]]
Signatures = dict[tuple[int, str], int]


class StatusBuckets(tuple):
    """Status history result: unpacks as ``(by_alias, by_instance)``.

    ``signatures`` maps ``(bucket epoch, canonical per-tick alias-state JSON)``
    to the number of instance ticks with that signature, so alias unions (a
    virtual model's targets) can collapse a same-timestamp instance tick
    reported under conflicting aliases exactly like the legacy per-instance
    ``bool_or`` query. In a component-filtered read ``by_instance`` and
    ``signatures`` follow the filter's rows; see
    :meth:`StateHistoryDB.status_buckets`.

    ``incomplete`` is ``True`` when the read could not cover the whole window:
    a raw day whose read failed (a statement timeout included) or a statement
    skipped because the refresh budget was spent. Such a day is absent from
    the buckets, and an absent day renders as a confident outage, so a caller
    must treat an incomplete result as unreadable history (empty series,
    unknown uptime) instead of trusting its gaps.
    """

    def __new__(
        cls,
        by_alias: dict[str, Buckets],
        by_instance: dict[str, Buckets],
        signatures: Signatures,
        *,
        incomplete: bool = False,
    ) -> Self:
        instance = super().__new__(cls, (by_alias, by_instance))
        instance.signatures = signatures
        instance.incomplete = incomplete
        return instance


def _states_from_signature(signature: str) -> dict[str, bool]:
    """Decode the per-tick JSON alias -> ``bool_or(running)`` signature."""
    return json.loads(signature)


def _canonical_signature(states: dict[str, bool]) -> str:
    return json.dumps(states, sort_keys=True, separators=(",", ":"))


def _filter_signature(
    states: dict[str, bool],
    instance_id: str,
    aliases: list[str] | None,
    instance_ids: list[str] | None,
) -> dict[str, bool] | None:
    """Trim a tick signature to the rows a component filter would keep.

    A rollup signature stores every alias the instance reported in that tick,
    while a filtered read only keeps rows matching the requested aliases (or
    the instance id). Trimming to the requested aliases rebuilds the alias map
    the raw query produces for the same filter, so ``by_instance`` and
    ``signatures`` stay equal between rollup-backed and raw days: a tick of an
    instance outside ``instance_ids`` is *up* only when one of the requested
    aliases was running, and counts as down when its only ``running`` row was
    under a non-requested alias. ``None`` when the filter leaves no alias.
    """
    if aliases is None and instance_ids is None:
        return states
    if instance_ids and instance_id in instance_ids:
        return states
    if aliases:
        kept = {alias: states[alias] for alias in aliases if alias in states}
        return kept or None
    return None


def _add_signature_row(
    by_instance: dict[str, Buckets],
    signatures: Signatures,
    epoch: int,
    instance_id: str,
    states: dict[str, bool],
    ticks: int,
) -> None:
    _add_bucket(
        by_instance.setdefault(instance_id, {}),
        epoch,
        ticks,
        ticks if any(states.values()) else 0,
    )
    key = (epoch, _canonical_signature(states))
    signatures[key] = signatures.get(key, 0) + ticks


def _tick_alias_subquery(where):
    """Per ``(alias, instance, sampled_at)`` bool_or collapsed ticks."""
    table = InstanceStateHistoryRow
    return (
        select(
            table.alias.label("alias"),
            table.instance_id.label("instance_id"),
            table.sampled_at.label("sampled_at"),
            func.bool_or(table.state == STATE_RUNNING).label("up"),
        )
        .where(where)
        .group_by(table.alias, table.instance_id, table.sampled_at)
        .subquery()
    )


def _tick_signature_subquery(per_alias):
    """Per ``(instance, sampled_at)`` JSON alias-state signature."""
    return (
        select(
            per_alias.c.sampled_at.label("sampled_at"),
            per_alias.c.instance_id.label("instance_id"),
            cast(func.jsonb_object_agg(per_alias.c.alias, per_alias.c.up), Text).label(
                "signature"
            ),
        )
        .group_by(per_alias.c.sampled_at, per_alias.c.instance_id)
        .subquery()
    )


def utc_day_start(value: datetime) -> datetime:
    """UTC midnight of the day containing ``value``.

    Naive datetimes are treated as UTC rather than host-local time, so behavior
    does not depend on the machine timezone.
    """
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return datetime.fromtimestamp(
        int(value.timestamp()) // DAY_SECONDS * DAY_SECONDS, tz=timezone.utc
    )


def _merge_windows(
    windows: list[tuple[datetime, datetime]],
) -> list[tuple[datetime, datetime]]:
    """Sort and coalesce overlapping/adjacent ``[start, end)`` ranges."""
    spans = sorted((start, end) for start, end in windows if end > start)
    merged: list[tuple[datetime, datetime]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _classify_closed_days(
    start: datetime, closed_start: datetime, closed_end: datetime
) -> tuple[list[datetime], list[tuple[datetime, datetime]]]:
    """Split the closed part of a status window into whole days and raw spans.

    A UTC day lying wholly inside ``[start, closed_end)`` is a *closed day*:
    it is read from the daily rollup when a day marker records it, and from
    raw history otherwise. The partial days at either edge are *raw windows*,
    read from raw history because the rollup rows of a day cover the whole
    day, including the hours outside the requested window. ``closed_start``
    is the UTC-day start of ``start`` and ``closed_end`` the earlier of the
    window's end and the start of the still-open UTC day (see ``now``).

    Returns ``(closed_days, raw_windows)``: UTC-day starts and ``[start,
    end)`` spans. Shared by :meth:`StateHistoryDB.list_components` and
    :meth:`StateHistoryDB.status_buckets` so the two reads classify a window
    identically instead of carrying a copy each.
    """
    closed_days: list[datetime] = []
    raw_windows: list[tuple[datetime, datetime]] = []
    cur = closed_start
    while cur < closed_end:
        day_end = cur + timedelta(seconds=DAY_SECONDS)
        if start <= cur and day_end <= closed_end:
            closed_days.append(cur)
        else:
            raw_windows.append((max(cur, start), min(day_end, closed_end)))
        cur = day_end
    return closed_days, raw_windows


def _add_bucket(
    mapping: dict[int, tuple[int, int]], epoch: int, ticks: int, ticks_up: int
) -> None:
    previous = mapping.get(epoch)
    if previous is None:
        mapping[epoch] = (ticks, ticks_up)
    else:
        mapping[epoch] = (previous[0] + ticks, previous[1] + ticks_up)


def _merge_into(destination: dict[str, Buckets], source: dict[str, Buckets]) -> None:
    for key, buckets in source.items():
        target = destination.setdefault(key, {})
        for epoch, (ticks, ticks_up) in buckets.items():
            _add_bucket(target, epoch, ticks, ticks_up)


def _component_clause(
    alias_col,
    instance_col,
    aliases: Iterable[str] | None,
    instance_ids: Iterable[str] | None,
):
    """Filter rollup/raw rows to the requested alias or instance components.

    ``None`` for both arguments means no filter (fleet-wide read). Passing
    empty collections for both means no component matches.
    """
    if aliases is None and instance_ids is None:
        return None
    clauses = []
    if aliases:
        clauses.append(alias_col.in_(sorted(set(aliases))))
    if instance_ids:
        clauses.append(instance_col.in_(sorted(set(instance_ids))))
    if not clauses:
        return false()
    if len(clauses) == 1:
        return clauses[0]
    return or_(*clauses)


@dataclass(frozen=True)
class StateSample:
    """One instance state observation at a point in time."""

    alias: str
    instance_id: str
    host_id: str | None
    state: str
    sampled_at: datetime


class StateHistoryDB:
    """Database-backed instance state history."""

    def _session(self):
        return get_session_factory()()

    @asynccontextmanager
    async def _status_read_session(self, deadline: float | None = None):
        """Session for status history reads with a server-side statement timeout.

        Status refresh deadlines cancel only the awaiting coroutine: these
        reads are wrapped by ``@isolated_db_op`` (a shielded task), so a hung
        SQL statement would keep running and holding its pool connection after
        the refresh failed. A ``status_refresh_timeout_s`` bound is set as a
        transaction-local ``statement_timeout`` so Postgres cancels the query
        itself and releases its connection: the budget left until *deadline*
        (the ``time.monotonic()`` instant the triggering status refresh must be
        done by) when the caller passes the refresh deadline, a full
        ``status_refresh_timeout_s`` otherwise. A read that splits its work
        into several statements (:meth:`status_buckets`: the day markers, the
        rollup reads and the raw fallback; :meth:`list_components`: the day
        markers and the alias union) re-arms that timeout to the budget left
        before every statement it issues and issues none once the deadline is
        spent (``status_buckets`` flags its result incomplete,
        ``list_components`` raises), so chunking cannot keep the shielded task
        alive for a multiple of it, nor past the refresh deadline that
        triggered it.
        """
        budget = settings.status_refresh_timeout_s
        if deadline is not None:
            budget = deadline - time.monotonic()
        timeout_ms = max(1, int(budget * 1000))
        async with self._session() as session:
            await self._set_statement_timeout(session, timeout_ms)
            yield session

    async def _set_statement_timeout(self, session, timeout_ms: int) -> None:
        """Set the transaction-local ``statement_timeout`` for this session."""
        await session.execute(
            text("SELECT set_config('statement_timeout', :timeout, true)"),
            {"timeout": str(timeout_ms)},
        )

    async def _arm_statement_timeout(self, session, deadline: float) -> bool:
        """Set the transaction-local ``statement_timeout`` to the budget left.

        *deadline* is a ``time.monotonic()`` value. Returns ``False`` when it
        is already past; the caller must then not issue its statement, and a
        zero ``statement_timeout`` would mean no timeout at all to Postgres.
        """
        timeout_ms = int((deadline - time.monotonic()) * 1000)
        if timeout_ms <= 0:
            return False
        await self._set_statement_timeout(session, timeout_ms)
        return True

    @isolated_db_op
    async def insert_batch(self, samples: list[StateSample]) -> int:
        """Insert all samples in one statement. Returns the number written."""
        if not samples:
            return 0
        values = [
            {
                "alias": s.alias,
                "instance_id": s.instance_id,
                "host_id": s.host_id,
                "state": s.state,
                "sampled_at": s.sampled_at,
            }
            for s in samples
        ]
        async with self._session() as session:
            await session.execute(insert(InstanceStateHistoryRow), values)
            await session.commit()
        return len(values)

    @isolated_db_op
    async def delete_older_than(self, cutoff: datetime) -> int:
        """Delete samples with ``sampled_at < cutoff``. Returns rows deleted.

        A sample stamped exactly at *cutoff* is kept.
        """
        stmt = delete(InstanceStateHistoryRow).where(
            InstanceStateHistoryRow.sampled_at < cutoff
        )
        async with self._session() as session:
            result = await session.execute(stmt)
            await session.commit()
            return int(result.rowcount or 0)

    @isolated_db_op
    async def delete_rollup_older_than(self, cutoff: datetime) -> tuple[int, int]:
        """Delete rollup rows and day markers older than *cutoff*.

        Returns ``(rollup_rows_deleted, day_markers_deleted)``.
        """
        rollup = InstanceStateDailyRollupRow
        signature = InstanceStateDailyRollupSignatureRow
        marker = InstanceStateDailyRollupDayRow
        async with self._session() as session:
            rollup_result = await session.execute(
                delete(rollup).where(rollup.bucket_start < cutoff)
            )
            signature_result = await session.execute(
                delete(signature).where(signature.bucket_start < cutoff)
            )
            marker_result = await session.execute(
                delete(marker).where(marker.bucket_start < cutoff)
            )
            await session.commit()
            return (
                int(rollup_result.rowcount or 0) + int(signature_result.rowcount or 0),
                int(marker_result.rowcount or 0),
            )

    @isolated_db_op
    async def list_components(
        self, start: datetime, end: datetime, *, deadline: float | None = None
    ) -> list[str]:
        """Distinct aliases present in the window, sorted.

        Closed days come from the daily rollup rows, like the rest of the
        status read, and so does their fallback: a closed day without a day
        marker (a pending backfill, or a day whose materialization keeps
        failing) is read from raw history exactly as :meth:`status_buckets`
        reads it, so its aliases do not vanish from the registry-unreadable
        fallback. Only the still-open current UTC day is always scanned from
        raw history, so a window whose closed days are all materialized does
        not aggregate 90 days of raw samples. Only the alias is selected: the
        one caller groups its rows per alias, so the per-instance distinct
        work would be discarded.

        ``deadline`` is the ``time.monotonic()`` instant the triggering status
        refresh must be done by; every statement is bounded by the budget left
        until then instead of a fresh ``status_refresh_timeout_s`` (see
        :meth:`_status_read_session`), and a read that finds that budget spent
        raises instead of returning a partial alias list the caller would
        cache.
        """
        rollup = InstanceStateDailyRollupRow
        table = InstanceStateHistoryRow
        if end <= start:
            return []
        closed_start = utc_day_start(start)
        today_start = utc_day_start(end)
        closed_end = min(end, today_start)
        closed_days, raw_windows = _classify_closed_days(
            start, closed_start, closed_end
        )
        read_deadline = (
            time.monotonic() + settings.status_refresh_timeout_s
            if deadline is None
            else deadline
        )
        async with self._status_read_session(deadline=deadline) as session:
            markers: set[datetime] = set()
            if closed_days:
                if not await self._arm_statement_timeout(session, read_deadline):
                    raise TimeoutError("Status components: refresh budget spent")
                markers = await self._markers_in_session(
                    session, closed_start, closed_end
                )
            branches = []
            if closed_days:
                # Exactly the closed days classified above: a day-aligned
                # range would also read the rollup of a partial first day,
                # whose rows cover the whole day including the hours before
                # ``start``.
                branches.append(
                    select(rollup.alias)
                    .where(rollup.bucket_start.in_(closed_days))
                    .distinct()
                )
            raw_windows.extend(
                (day, day + timedelta(seconds=DAY_SECONDS))
                for day in closed_days
                if day not in markers
            )
            if end > today_start:
                raw_windows.append((max(today_start, start), end))
            if raw_windows:
                predicates = [
                    and_(table.sampled_at >= span_start, table.sampled_at < span_end)
                    for span_start, span_end in _merge_windows(raw_windows)
                ]
                if predicates:
                    where = predicates[0] if len(predicates) == 1 else or_(*predicates)
                    # DISTINCT on every branch: when only one branch runs
                    # there is no UNION to collapse its duplicate rows.
                    branches.append(select(table.alias).where(where).distinct())
            if not branches:
                return []
            stmt = branches[0] if len(branches) == 1 else union(*branches)
            if not await self._arm_statement_timeout(session, read_deadline):
                raise TimeoutError("Status components: refresh budget spent")
            result = await session.execute(stmt.order_by(literal_column("alias")))
            return list(result.scalars())

    @isolated_db_op
    async def availability_buckets(
        self,
        start: datetime,
        end: datetime,
        bucket_s: int,
        *,
        aliases: list[str] | None = None,
        instance_id: str | None = None,
    ) -> dict[int, tuple[int, int]]:
        """Per-bucket ``(ticks, ticks_up)`` over ``start <= sampled_at < end``.

        Test-only: production status reads use :meth:`status_buckets`; this
        legacy per-component query is kept for the rollup parity tests, which
        compare its output with the rollup-backed read.

        One sampler tick writes one row per instance, so rows are first collapsed
        per ``(sampled_at, instance_id)``: an instance counts as *up* for a tick
        only when its own row is ``running``. The resulting instance-ticks are then
        counted per epoch-aligned bucket, so a replica set with one of two
        replicas down renders as a partial day instead of a full one. Buckets
        without samples are absent: the caller zero-fills them rather than
        interpolating.
        """
        table = InstanceStateHistoryRow
        ticks = select(
            table.sampled_at.label("sampled_at"),
            table.instance_id.label("instance_id"),
            func.bool_or(table.state == STATE_RUNNING).label("up"),
        ).where(table.sampled_at >= start, table.sampled_at < end)
        if aliases is not None:
            ticks = ticks.where(table.alias.in_(aliases))
        if instance_id is not None:
            ticks = ticks.where(table.instance_id == instance_id)
        ticks = ticks.group_by(table.sampled_at, table.instance_id).subquery()

        # Inlined (an int, never user text) so the SELECT and GROUP BY
        # expressions are textually identical; bound parameters would render
        # as distinct placeholders and Postgres would reject the grouping.
        width = literal_column(str(int(bucket_s)))
        bucket = func.floor(func.extract("epoch", ticks.c.sampled_at) / width) * width
        stmt = select(
            bucket.label("bucket"),
            func.count().label("total"),
            func.count().filter(ticks.c.up).label("up"),
        ).group_by(bucket)
        async with self._session() as session:
            result = await session.execute(stmt)
            return {int(row.bucket): (int(row.total), int(row.up)) for row in result}

    @isolated_db_op
    async def rollup_day_markers(self, start: datetime, end: datetime) -> set[datetime]:
        """UTC-day starts in ``[start, end)`` whose rollup day is materialized.

        Bounded by a transaction-local ``statement_timeout`` like the day
        rewrite: the read runs in the materializer's shielded task, so a marker
        query that hangs rather than failing would otherwise wedge the
        materializer loop for the life of the process.
        """
        table = InstanceStateDailyRollupDayRow
        stmt = select(table.bucket_start).where(
            table.bucket_start >= start, table.bucket_start < end
        )
        async with self._materialize_session() as session:
            result = await session.execute(stmt)
            return {utc_day_start(value) for value in result.scalars()}

    @asynccontextmanager
    async def _materialize_session(self):
        """Session for the rollup materializer's statements with a server timeout.

        :meth:`materialize_status_day` and :meth:`rollup_day_markers` run under
        ``@isolated_db_op`` (a shielded task): a caller-side ``asyncio.timeout``
        cancels only the awaiting coroutine, while the statement keeps holding
        its pool connection and, for a rewrite, the per-day advisory lock. A
        transaction-local ``statement_timeout`` makes Postgres cancel the stuck
        statement itself, so the day (or the pass's marker read) fails and is
        retried on the next pass instead of holding the pass forever.
        """
        timeout_ms = max(1, int(MATERIALIZE_STATEMENT_TIMEOUT_SECONDS * 1000))
        async with self._session() as session:
            await self._set_statement_timeout(session, timeout_ms)
            yield session

    @isolated_db_op
    async def materialize_status_day(
        self, day: datetime, *, now: datetime | None = None
    ) -> int:
        """Recompute one closed UTC day's rollup from raw history.

        Returns the number of per-alias rollup rows written. A day that has
        not ended yet, or is still inside ``CLOSE_GRACE_SECONDS`` after UTC
        midnight of the following day, is skipped (returns 0). Existing rows
        (including per-instance tick signatures) and the day marker are
        replaced atomically, so repeated runs are idempotent. Once a day is
        materialized it is frozen: rows arriving after the grace window are
        not replayed automatically. Every statement of the rewrite is bounded
        by a transaction-local ``statement_timeout`` so a query that hangs is
        cancelled by Postgres and the day is left for the next pass.

        The day is scanned once: the per-instance tick-signature aggregate is
        the rewrite's only read of ``instance_state_history``, and the
        per-alias rollup rows are derived from its signatures, so an 89-day
        catch-up does not aggregate every day twice. Every alias a signature
        carries is one that instance reported in that tick, so summing the
        signature's ``ticks`` per alias reproduces the per-alias tick count
        and ``bool_or`` tick-up count.
        """
        day_start = utc_day_start(day)
        day_end = day_start + timedelta(seconds=DAY_SECONDS)
        now = now or datetime.now(timezone.utc)
        if day_end + timedelta(seconds=CLOSE_GRACE_SECONDS) > now:
            return 0
        table = InstanceStateHistoryRow
        rollup = InstanceStateDailyRollupRow
        signature = InstanceStateDailyRollupSignatureRow
        marker = InstanceStateDailyRollupDayRow
        ticks = _tick_alias_subquery(
            and_(table.sampled_at >= day_start, table.sampled_at < day_end)
        )
        per_tick = _tick_signature_subquery(ticks)
        signature_stmt = select(
            per_tick.c.instance_id,
            per_tick.c.signature,
            func.count().label("ticks"),
        ).group_by(per_tick.c.instance_id, per_tick.c.signature)
        async with self._materialize_session() as session:
            # Serialize concurrent recomputes of the same day across replicas.
            # Without this, two DELETE-then-INSERT runs on an unmarked day can
            # collide on the rollup primary key. The xact lock releases on commit.
            await session.execute(
                text(
                    "SELECT pg_advisory_xact_lock("
                    "hashtext('instance_state_daily_rollup'), hashtext(:day))"
                ),
                {"day": day_start.isoformat()},
            )
            result = await session.execute(signature_stmt)
            signature_rows = [
                {
                    "bucket_start": day_start,
                    "instance_id": row.instance_id,
                    "signature": row.signature,
                    "ticks": int(row.ticks),
                }
                for row in result.all()
            ]
            ticks_by_alias: dict[tuple[str, str], list[int]] = {}
            for row in signature_rows:
                for alias, up in _states_from_signature(row["signature"]).items():
                    counts = ticks_by_alias.setdefault(
                        (alias, row["instance_id"]), [0, 0]
                    )
                    counts[0] += row["ticks"]
                    if up:
                        counts[1] += row["ticks"]
            rows = [
                {
                    "bucket_start": day_start,
                    "alias": alias,
                    "instance_id": instance_id,
                    "ticks": counts[0],
                    "ticks_up": counts[1],
                }
                for (alias, instance_id), counts in sorted(ticks_by_alias.items())
            ]
            await session.execute(
                delete(rollup).where(rollup.bucket_start == day_start)
            )
            await session.execute(
                delete(signature).where(signature.bucket_start == day_start)
            )
            if rows:
                await session.execute(insert(rollup), rows)
            if signature_rows:
                await session.execute(insert(signature), signature_rows)
            marker_stmt = pg_insert(marker).values(
                bucket_start=day_start, materialized_at=func.now()
            )
            marker_stmt = marker_stmt.on_conflict_do_update(
                index_elements=["bucket_start"],
                set_={"materialized_at": func.now()},
            )
            await session.execute(marker_stmt)
            await session.commit()
        return len(rows)

    async def _markers_in_session(
        self, session, start: datetime, end: datetime
    ) -> set[datetime]:
        table = InstanceStateDailyRollupDayRow
        stmt = select(table.bucket_start).where(
            table.bucket_start >= start, table.bucket_start < end
        )
        result = await session.execute(stmt)
        return {utc_day_start(value) for value in result.scalars()}

    async def _rollup_rows_in_session(
        self,
        session,
        days: list[datetime],
        *,
        aliases: Iterable[str] | None = None,
        instance_ids: Iterable[str] | None = None,
    ) -> list[tuple[str, str, int, int, int]]:
        rollup = InstanceStateDailyRollupRow
        stmt = select(
            rollup.bucket_start,
            rollup.alias,
            rollup.instance_id,
            rollup.ticks,
            rollup.ticks_up,
        ).where(rollup.bucket_start.in_(days))
        component_clause = _component_clause(
            rollup.alias, rollup.instance_id, aliases, instance_ids
        )
        if component_clause is not None:
            stmt = stmt.where(component_clause)
        result = await session.execute(stmt)
        return [
            (
                row.alias,
                row.instance_id,
                int(utc_day_start(row.bucket_start).timestamp()),
                int(row.ticks),
                int(row.ticks_up),
            )
            for row in result.all()
        ]

    async def _rollup_signature_rows_in_session(
        self,
        session,
        days: list[datetime],
        *,
        aliases: Iterable[str] | None = None,
        instance_ids: Iterable[str] | None = None,
    ) -> list[tuple[int, str, str, int]]:
        table = InstanceStateDailyRollupSignatureRow
        stmt = select(
            table.bucket_start,
            table.instance_id,
            table.signature,
            table.ticks,
        ).where(table.bucket_start.in_(days))
        # A filtered read only needs the instances that have a filtered
        # rollup row: every alias in a signature also has a rollup row for
        # the same instance and day, so those instances carry a superset of
        # the requested signatures without fetching every instance's rows.
        rollup = InstanceStateDailyRollupRow
        component_clause = _component_clause(
            rollup.alias, rollup.instance_id, aliases, instance_ids
        )
        if component_clause is not None:
            matching_instances = (
                select(rollup.instance_id)
                .where(rollup.bucket_start.in_(days), component_clause)
                .distinct()
            )
            stmt = stmt.where(table.instance_id.in_(matching_instances))
        result = await session.execute(stmt)
        return [
            (
                int(utc_day_start(row.bucket_start).timestamp()),
                row.instance_id,
                row.signature,
                int(row.ticks),
            )
            for row in result.all()
        ]

    async def _raw_buckets_in_session(
        self,
        session,
        windows: list[tuple[datetime, datetime]],
        *,
        aliases: Iterable[str] | None = None,
        instance_ids: Iterable[str] | None = None,
    ) -> tuple[dict[str, Buckets], dict[str, Buckets], Signatures]:
        spans = _merge_windows(windows)
        if not spans:
            return {}, {}, {}
        table = InstanceStateHistoryRow
        predicates = [
            and_(table.sampled_at >= start, table.sampled_at < end)
            for start, end in spans
        ]
        where = predicates[0] if len(predicates) == 1 else or_(*predicates)
        component_clause = _component_clause(
            table.alias, table.instance_id, aliases, instance_ids
        )
        if component_clause is not None:
            where = and_(where, component_clause)
        ticks = _tick_alias_subquery(where)
        per_tick = _tick_signature_subquery(ticks)
        width = literal_column(str(DAY_SECONDS))
        bucket = (
            func.floor(func.extract("epoch", per_tick.c.sampled_at) / width) * width
        )
        stmt = select(
            bucket.label("bucket"),
            per_tick.c.instance_id,
            per_tick.c.signature,
            func.count().label("ticks"),
        ).group_by(bucket, per_tick.c.instance_id, per_tick.c.signature)
        result = await session.execute(stmt)
        by_alias: dict[str, Buckets] = {}
        by_instance: dict[str, Buckets] = {}
        signatures: Signatures = {}
        for row in result.all():
            epoch = int(row.bucket)
            ticks_count = int(row.ticks)
            states = _states_from_signature(row.signature)
            for alias, up in states.items():
                _add_bucket(
                    by_alias.setdefault(alias, {}),
                    epoch,
                    ticks_count,
                    ticks_count if up else 0,
                )
            _add_signature_row(
                by_instance,
                signatures,
                epoch,
                row.instance_id,
                states,
                ticks_count,
            )
        return by_alias, by_instance, signatures

    @isolated_db_op
    async def status_buckets(
        self,
        start: datetime,
        end: datetime,
        *,
        now: datetime | None = None,
        aliases: Iterable[str] | None = None,
        instance_ids: Iterable[str] | None = None,
        deadline: float | None = None,
    ) -> StatusBuckets:
        """Combined per-alias and per-instance daily buckets for the status page.

        Materialized closed days come from the daily rollup tables; missing
        closed days and the still-open current UTC day are computed exactly
        from raw history with the same per-tick collapse. The whole raw
        fallback is one coalesced statement inside a savepoint, so a
        first-deploy catch-up (up to 89 unmarked closed days) does not cost a
        separate aggregate per day on every read; a statement that fails (a
        timeout included) drops those raw days from the buckets and flags the
        result ``incomplete``, because an absent day would otherwise render as
        a confident outage instead of unknown. Every statement the read issues
        (the day markers, the rollup reads and the raw fallback) re-arms the
        transaction-local ``statement_timeout`` to the budget that remains, and
        none is issued once that budget is spent; a statement skipped that way
        flags the result ``incomplete`` too. ``deadline`` is the
        ``time.monotonic()`` instant the read must be done by: the status
        refresh passes its own refresh deadline, so the budget is what the
        refresh has left rather than a fresh ``status_refresh_timeout_s``
        measured from the moment this read starts. Without it the read bounds
        itself with a fresh ``status_refresh_timeout_s``. Returns sparse
        ``(by_alias, by_instance)`` maps keyed by bucket epoch seconds, plus
        ``signatures`` and ``incomplete`` on the returned :class:`StatusBuckets`.

        A same-timestamp instance tick reported under conflicting aliases
        collapses once for ``by_instance`` and for alias unions (virtual-model
        targets), matching the legacy ``bool_or`` collapse per
        ``(sampled_at, instance_id)``; ``by_alias`` keeps per-alias counts.

        ``aliases`` and ``instance_ids`` optionally restrict both the rollup and
        raw reads to the requested components (passing neither keeps the
        fleet-wide read). The filter is a union: rows matching a requested
        alias or a requested instance id are included. In a filtered read
        ``by_instance`` and ``signatures`` follow the same rows: an instance
        named in ``instance_ids`` keeps its full signature, while any other
        instance is covered by its requested-alias rows alone – its tick counts
        as *up* there only when one of those aliases was running, so a tick
        whose only ``running`` row was under a non-requested alias counts as
        down. That is the answer the raw query gives once its alias filter is
        applied in SQL. A caller that needs an instance's full per-alias series
        must name it in ``instance_ids``; ``status_summary._instances`` does,
        for every instance it reads.
        """
        now = now or datetime.now(timezone.utc)
        if end <= start:
            return StatusBuckets({}, {}, {})
        alias_filter = sorted(set(aliases)) if aliases is not None else None
        instance_filter = (
            sorted(set(instance_ids)) if instance_ids is not None else None
        )
        today_start = utc_day_start(now)
        closed_start = utc_day_start(start)
        closed_end = min(end, today_start)
        by_alias: dict[str, Buckets] = {}
        by_instance: dict[str, Buckets] = {}
        signatures: Signatures = {}
        closed_days, raw_windows = _classify_closed_days(
            start, closed_start, closed_end
        )
        # Every statement this read issues re-arms the transaction-local
        # ``statement_timeout`` to the budget still left, and none is issued
        # once the deadline is spent, so a stalled Postgres cannot hold this
        # shielded read and its pool connection for a multiple of it. Anchored
        # to the caller's deadline -- the refresh's own when the status refresh
        # drives the read -- so the budget is what the refresh has left instead
        # of a fresh full ``status_refresh_timeout_s`` measured from here.
        read_deadline = (
            time.monotonic() + settings.status_refresh_timeout_s
            if deadline is None
            else deadline
        )
        # Set once any part of the window is left unread: a raw day whose read
        # failed, or a statement skipped because the refresh budget was spent.
        # Those days are absent from the buckets below, and an absent day
        # renders as a confident outage, so the result must say so.
        incomplete = False
        async with self._status_read_session(deadline=deadline) as session:
            markers: set[datetime] = set()
            if closed_days:
                if await self._arm_statement_timeout(session, read_deadline):
                    markers = await self._markers_in_session(
                        session, closed_start, closed_end
                    )
                else:
                    incomplete = True
            materialized = [day for day in closed_days if day in markers]
            missing = [day for day in closed_days if day not in markers]
            if materialized:
                rollup_kwargs = {}
                if alias_filter is not None:
                    rollup_kwargs["aliases"] = alias_filter
                if instance_filter is not None:
                    rollup_kwargs["instance_ids"] = instance_filter
                rollup_rows: list[tuple[str, str, int, int, int]] = []
                if await self._arm_statement_timeout(session, read_deadline):
                    rollup_rows = await self._rollup_rows_in_session(
                        session, materialized, **rollup_kwargs
                    )
                else:
                    incomplete = True
                for (
                    alias,
                    _instance_id,
                    epoch,
                    ticks,
                    ticks_up,
                ) in rollup_rows:
                    _add_bucket(by_alias.setdefault(alias, {}), epoch, ticks, ticks_up)
                signature_rows: list[tuple[int, str, str, int]] = []
                if await self._arm_statement_timeout(session, read_deadline):
                    signature_rows = await self._rollup_signature_rows_in_session(
                        session, materialized, **rollup_kwargs
                    )
                else:
                    incomplete = True
                for epoch, instance_id, signature, ticks in signature_rows:
                    states = _filter_signature(
                        _states_from_signature(signature),
                        instance_id,
                        alias_filter,
                        instance_filter,
                    )
                    if states is None:
                        continue
                    _add_signature_row(
                        by_instance,
                        signatures,
                        epoch,
                        instance_id,
                        states,
                        ticks,
                    )
            raw_windows.extend(
                (day, day + timedelta(seconds=DAY_SECONDS)) for day in missing
            )
            if end > today_start:
                raw_windows.append((max(today_start, start), end))
            if raw_windows:
                raw_kwargs = {}
                if alias_filter is not None:
                    raw_kwargs["aliases"] = alias_filter
                if instance_filter is not None:
                    raw_kwargs["instance_ids"] = instance_filter
                # One coalesced statement for the whole raw fallback: a cold
                # boot's catch-up leaves up to 89 days unmarked, and reading
                # them one aggregate per day would issue ~90 statements inside
                # the refresh budget -- and, because an incomplete read is not
                # cached, repeat that scan on every response-cache miss. The
                # windows are one statement (adjacent spans merge into a single
                # range) inside its own savepoint, so a statement that fails (a
                # timeout included) drops only the raw days, leaves the rolled
                # up days in the result and flags the read incomplete.
                if not await self._arm_statement_timeout(session, read_deadline):
                    logger.warning(
                        "Status history: raw fallback skipped; refresh budget spent"
                    )
                    incomplete = True
                else:
                    try:
                        async with session.begin_nested():
                            (
                                raw_alias,
                                raw_instance,
                                raw_signatures,
                            ) = await self._raw_buckets_in_session(
                                session, raw_windows, **raw_kwargs
                            )
                    except Exception:
                        logger.warning(
                            "Status history: raw fallback read failed for %s..%s",
                            raw_windows[0][0].isoformat(),
                            raw_windows[-1][1].isoformat(),
                            exc_info=True,
                        )
                        incomplete = True
                    else:
                        _merge_into(by_alias, raw_alias)
                        _merge_into(by_instance, raw_instance)
                        for key, ticks in raw_signatures.items():
                            signatures[key] = signatures.get(key, 0) + ticks
        if incomplete:
            logger.warning(
                "Status history: status buckets read is incomplete for %s..%s",
                start.isoformat(),
                end.isoformat(),
            )
        return StatusBuckets(by_alias, by_instance, signatures, incomplete=incomplete)


state_history_db = StateHistoryDB()
