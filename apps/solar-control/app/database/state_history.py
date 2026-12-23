"""PostgreSQL-backed instance state history (batch insert + windowed reads)."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import (
    and_,
    delete,
    false,
    func,
    insert,
    literal_column,
    or_,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert

from .connection import get_session_factory, isolated_db_op
from .tables import (
    InstanceStateDailyRollupDayRow,
    InstanceStateDailyRollupRow,
    InstanceStateHistoryRow,
)

STATE_RUNNING = "running"
STATE_OFFLINE = "offline"
DAY_SECONDS = 86400
# Let a tick written just before UTC midnight land before closing the day.
CLOSE_GRACE_SECONDS = 300.0

Buckets = dict[int, tuple[int, int]]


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


def _add_bucket(
    mapping: dict[int, tuple[int, int]], epoch: int, ticks: int, ticks_up: int
) -> None:
    previous = mapping.get(epoch)
    if previous is None:
        mapping[epoch] = (ticks, ticks_up)
    else:
        mapping[epoch] = (previous[0] + ticks, previous[1] + ticks_up)


def _add_component_row(
    by_alias: dict[str, Buckets],
    by_instance: dict[str, Buckets],
    alias: str,
    instance_id: str,
    epoch: int,
    ticks: int,
    ticks_up: int,
) -> None:
    _add_bucket(by_alias.setdefault(alias, {}), epoch, ticks, ticks_up)
    _add_bucket(by_instance.setdefault(instance_id, {}), epoch, ticks, ticks_up)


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
        marker = InstanceStateDailyRollupDayRow
        async with self._session() as session:
            rollup_result = await session.execute(
                delete(rollup).where(rollup.bucket_start < cutoff)
            )
            marker_result = await session.execute(
                delete(marker).where(marker.bucket_start < cutoff)
            )
            await session.commit()
            return (
                int(rollup_result.rowcount or 0),
                int(marker_result.rowcount or 0),
            )

    @isolated_db_op
    async def list_components(self, start: datetime, end: datetime) -> list[str]:
        """Distinct aliases sampled in the window, sorted.

        Only the alias is selected: the one caller groups its rows per alias, so
        the per-instance distinct work would be discarded.
        """
        table = InstanceStateHistoryRow
        stmt = (
            select(table.alias)
            .where(table.sampled_at >= start, table.sampled_at < end)
            .distinct()
            .order_by(table.alias)
        )
        async with self._session() as session:
            result = await session.execute(stmt)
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
        """UTC-day starts in ``[start, end)`` whose rollup day is materialized."""
        table = InstanceStateDailyRollupDayRow
        stmt = select(table.bucket_start).where(
            table.bucket_start >= start, table.bucket_start < end
        )
        async with self._session() as session:
            result = await session.execute(stmt)
            return {utc_day_start(value) for value in result.scalars()}

    @isolated_db_op
    async def materialize_status_day(
        self, day: datetime, *, now: datetime | None = None
    ) -> int:
        """Recompute one closed UTC day's rollup from raw history.

        Returns the number of rollup rows written. A day that has not ended
        yet, or is still inside ``CLOSE_GRACE_SECONDS`` after UTC midnight of
        the following day, is skipped (returns 0). Existing rows and the day
        marker are replaced atomically, so repeated runs are idempotent. Once
        a day is materialized it is frozen: rows arriving after the grace
        window are not replayed automatically.
        """
        day_start = utc_day_start(day)
        day_end = day_start + timedelta(seconds=DAY_SECONDS)
        now = now or datetime.now(timezone.utc)
        if day_end + timedelta(seconds=CLOSE_GRACE_SECONDS) > now:
            return 0
        table = InstanceStateHistoryRow
        rollup = InstanceStateDailyRollupRow
        marker = InstanceStateDailyRollupDayRow
        ticks = (
            select(
                table.alias.label("alias"),
                table.instance_id.label("instance_id"),
                table.sampled_at.label("sampled_at"),
                func.bool_or(table.state == STATE_RUNNING).label("up"),
            )
            .where(table.sampled_at >= day_start, table.sampled_at < day_end)
            .group_by(table.alias, table.instance_id, table.sampled_at)
            .subquery()
        )
        stmt = select(
            ticks.c.alias,
            ticks.c.instance_id,
            func.count().label("ticks"),
            func.count().filter(ticks.c.up).label("ticks_up"),
        ).group_by(ticks.c.alias, ticks.c.instance_id)
        async with self._session() as session:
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
            result = await session.execute(stmt)
            rows = [
                {
                    "bucket_start": day_start,
                    "alias": row.alias,
                    "instance_id": row.instance_id,
                    "ticks": int(row.ticks),
                    "ticks_up": int(row.ticks_up),
                }
                for row in result.all()
            ]
            await session.execute(
                delete(rollup).where(rollup.bucket_start == day_start)
            )
            if rows:
                await session.execute(insert(rollup), rows)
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

    async def _raw_buckets_in_session(
        self,
        session,
        windows: list[tuple[datetime, datetime]],
        *,
        aliases: Iterable[str] | None = None,
        instance_ids: Iterable[str] | None = None,
    ) -> tuple[dict[str, Buckets], dict[str, Buckets]]:
        spans = _merge_windows(windows)
        if not spans:
            return {}, {}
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
        ticks = (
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
        width = literal_column(str(DAY_SECONDS))
        bucket = func.floor(func.extract("epoch", ticks.c.sampled_at) / width) * width
        stmt = select(
            ticks.c.alias,
            ticks.c.instance_id,
            bucket.label("bucket"),
            func.count().label("ticks"),
            func.count().filter(ticks.c.up).label("ticks_up"),
        ).group_by(ticks.c.alias, ticks.c.instance_id, bucket)
        result = await session.execute(stmt)
        by_alias: dict[str, Buckets] = {}
        by_instance: dict[str, Buckets] = {}
        for row in result.all():
            _add_component_row(
                by_alias,
                by_instance,
                row.alias,
                row.instance_id,
                int(row.bucket),
                int(row.ticks),
                int(row.ticks_up),
            )
        return by_alias, by_instance

    @isolated_db_op
    async def status_buckets(
        self,
        start: datetime,
        end: datetime,
        *,
        now: datetime | None = None,
        aliases: Iterable[str] | None = None,
        instance_ids: Iterable[str] | None = None,
    ) -> tuple[dict[str, Buckets], dict[str, Buckets]]:
        """Combined per-alias and per-instance daily buckets for the status page.

        Materialized closed days come from the rollup table; missing closed days
        and the still-open current UTC day are computed exactly from raw history
        with the same per-tick collapse. Returns sparse
        ``(by_alias, by_instance)`` maps keyed by bucket epoch seconds.

        ``aliases`` and ``instance_ids`` optionally restrict both the rollup and
        raw reads to the requested components (passing neither keeps the
        fleet-wide read). The filter is a union: rows matching a requested
        alias or a requested instance id are included.

        Ticks are accumulated per alias: a same-timestamp duplicate row for one
        instance under a different alias counts once for each alias in both
        maps. The per-alias rollup cannot reproduce the legacy instance-wide
        ``bool_or`` collapse across conflicting aliases.
        """
        now = now or datetime.now(timezone.utc)
        if end <= start:
            return {}, {}
        alias_filter = sorted(set(aliases)) if aliases is not None else None
        instance_filter = (
            sorted(set(instance_ids)) if instance_ids is not None else None
        )
        today_start = utc_day_start(now)
        closed_end = min(end, today_start)
        by_alias: dict[str, Buckets] = {}
        by_instance: dict[str, Buckets] = {}
        raw_windows: list[tuple[datetime, datetime]] = []
        async with self._session() as session:
            closed_days: list[datetime] = []
            cur = utc_day_start(start)
            while cur < closed_end:
                day_end = cur + timedelta(seconds=DAY_SECONDS)
                if start <= cur and day_end <= closed_end:
                    closed_days.append(cur)
                else:
                    raw_windows.append((max(cur, start), min(day_end, closed_end)))
                cur = day_end
            markers = (
                await self._markers_in_session(session, start, closed_end)
                if closed_days
                else set()
            )
            materialized = [day for day in closed_days if day in markers]
            missing = [day for day in closed_days if day not in markers]
            if materialized:
                rollup_kwargs = {}
                if alias_filter is not None:
                    rollup_kwargs["aliases"] = alias_filter
                if instance_filter is not None:
                    rollup_kwargs["instance_ids"] = instance_filter
                rollup_rows = await self._rollup_rows_in_session(
                    session, materialized, **rollup_kwargs
                )
                for (
                    alias,
                    instance_id,
                    epoch,
                    ticks,
                    ticks_up,
                ) in rollup_rows:
                    _add_component_row(
                        by_alias,
                        by_instance,
                        alias,
                        instance_id,
                        epoch,
                        ticks,
                        ticks_up,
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
                raw_alias, raw_instance = await self._raw_buckets_in_session(
                    session, raw_windows, **raw_kwargs
                )
                _merge_into(by_alias, raw_alias)
                _merge_into(by_instance, raw_instance)
        return by_alias, by_instance


state_history_db = StateHistoryDB()
