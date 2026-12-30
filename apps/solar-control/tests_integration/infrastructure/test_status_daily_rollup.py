"""Postgres integration tests for the status-page daily rollup.

Self-contained: starts its own Postgres container, creates the pre-existing
tables from ORM metadata and applies migration 0015 itself, so it never
touches the shared integration stack database. The exact equivalence checks
compare the rollup/status_buckets result with the existing per-component
``availability_buckets`` queries on the same raw rows.
"""

import asyncio
import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine, delete, insert, inspect, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database.state_history import (
    DAY_SECONDS,
    StateHistoryDB,
    StateSample,
    utc_day_start,
)
from app.database.tables import (
    Base,
    InstanceStateDailyRollupDayRow,
    InstanceStateDailyRollupRow,
    InstanceStateDailyRollupSignatureRow,
    InstanceStateHistoryRow,
)
from app.models.gateway import RegistryEntry
from app.models.intent import IntentPhase
from app.models.virtual_model import VirtualModelContract, VirtualModelResponse
from app.services.status_summary import (
    StatusSummaryService,
    _combine_target_buckets,
    uptime_series,
    window_start,
)
from app.services.virtual_model_cache import virtual_model_cache

NOW = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)
TODAY = datetime(2026, 10, 10, tzinfo=timezone.utc)
DAY = timedelta(seconds=DAY_SECONDS)
WINDOW_START = TODAY - timedelta(days=6)


def _tick(day: datetime, hour: int) -> datetime:
    return day + timedelta(hours=hour)


def _row(alias: str, instance_id: str, host_id: str, state: str, at: datetime):
    return {
        "alias": alias,
        "instance_id": instance_id,
        "host_id": host_id,
        "state": state,
        "sampled_at": at,
    }


def _seed_rows() -> list[dict]:
    rows: list[dict] = []
    for days_ago in (6, 5, 3, 2, 1):
        day = TODAY - timedelta(days=days_ago)
        for hour in (0, 6, 12, 18):
            rows.append(_row("core", "core-1", "h1", "running", _tick(day, hour)))
            state = "offline" if hour == 18 else "running"
            rows.append(_row("core", "core-2", "h2", state, _tick(day, hour)))
            rows.append(_row("wind", "wind-1", "h3", "running", _tick(day, hour)))
    # Duplicate host conflict on Oct 9: same instance tick reported offline by
    # another host; bool_or must keep the tick up and count it once.
    rows.append(
        _row(
            "core",
            "core-1",
            "h4",
            "offline",
            _tick(TODAY - timedelta(days=1), 6),
        )
    )
    # Alias change mid-day on Oct 9: wind-1's noon tick was sampled as "other".
    other = TODAY - timedelta(days=1)
    rows = [
        r
        for r in rows
        if not (r["sampled_at"] == _tick(other, 12) and r["instance_id"] == "wind-1")
    ]
    rows.append(_row("other", "wind-1", "h3", "running", _tick(other, 12)))
    # Current day's raw rows, not part of any rollup yet.
    rows.append(_row("core", "core-1", "h1", "running", _tick(TODAY, 0)))
    rows.append(_row("core", "core-2", "h2", "offline", _tick(TODAY, 0)))
    rows.append(_row("wind", "wind-1", "h3", "running", _tick(TODAY, 0)))
    return rows


ROLLUP_TABLES = {
    "instance_state_daily_rollup",
    "instance_state_daily_rollup_days",
    "instance_state_daily_rollup_signatures",
}


def _load_rollup_migration():
    migration_path = (
        Path(__file__).resolve().parents[2]
        / "app"
        / "database"
        / "migrations"
        / "versions"
        / "0015_add_instance_state_daily_rollup.py"
    )
    spec = importlib.util.spec_from_file_location("m0015", migration_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest_asyncio.fixture(scope="module")
async def rollup_db():
    from testcontainers.community.postgres import PostgresContainer

    container = PostgresContainer("postgres:15-alpine")
    container.start()
    host = container.get_container_host_ip()
    port = container.get_exposed_port(5432)
    url = f"postgresql+asyncpg://test:test@{host}:{port}/test"
    engine = create_async_engine(url)
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda sync_conn: Base.metadata.create_all(
                sync_conn,
                tables=[
                    table
                    for name, table in Base.metadata.tables.items()
                    if name not in ROLLUP_TABLES
                ],
            )
        )
    # Rollup tables must come from migration 0015 itself, not create_all.
    sync_engine = create_engine(f"postgresql+psycopg2://test:test@{host}:{port}/test")
    module = _load_rollup_migration()
    with sync_engine.begin() as conn:
        with Operations.context(MigrationContext.configure(conn)):
            module.upgrade()
        # Applying it twice must be an idempotent no-op.
        with Operations.context(MigrationContext.configure(conn)):
            module.upgrade()
    inspector = inspect(sync_engine)
    assert ROLLUP_TABLES <= set(inspector.get_table_names())
    assert inspector.get_pk_constraint("instance_state_daily_rollup")[
        "constrained_columns"
    ] == ["bucket_start", "alias", "instance_id"]
    assert inspector.get_pk_constraint("instance_state_daily_rollup_days")[
        "constrained_columns"
    ] == ["bucket_start"]
    assert inspector.get_pk_constraint("instance_state_daily_rollup_signatures")[
        "constrained_columns"
    ] == ["bucket_start", "instance_id", "signature"]
    sync_engine.dispose()

    factory = async_sessionmaker(engine, expire_on_commit=False)
    patcher = patch("app.database.state_history.get_session_factory", lambda: factory)
    patcher.start()
    try:
        yield factory
    finally:
        patcher.stop()
        await engine.dispose()
        container.stop()


@pytest_asyncio.fixture(autouse=True)
async def clean_tables(rollup_db):
    async with rollup_db() as session:
        await session.execute(delete(InstanceStateHistoryRow))
        await session.execute(delete(InstanceStateDailyRollupRow))
        await session.execute(delete(InstanceStateDailyRollupSignatureRow))
        await session.execute(delete(InstanceStateDailyRollupDayRow))
        await session.commit()
    yield


async def _seed(factory) -> None:
    async with factory() as session:
        await session.execute(insert(InstanceStateHistoryRow), _seed_rows())
        await session.commit()


async def _old_maps(factory, aliases: list[str], instances: list[str]):
    db = StateHistoryDB()
    by_alias = {
        alias: await db.availability_buckets(
            WINDOW_START, NOW, DAY_SECONDS, aliases=[alias]
        )
        for alias in aliases
    }
    by_instance = {
        instance_id: await db.availability_buckets(
            WINDOW_START, NOW, DAY_SECONDS, instance_id=instance_id
        )
        for instance_id in instances
    }
    return by_alias, by_instance


async def _materialize_closed_days(now: datetime = NOW) -> None:
    db = StateHistoryDB()
    today_start = utc_day_start(now)
    day = WINDOW_START
    while day < today_start:
        await db.materialize_status_day(day, now=now)
        day += DAY


@pytest.mark.asyncio
async def test_status_buckets_filters_requested_components(rollup_db):
    await _seed(rollup_db)
    await _materialize_closed_days()

    db = StateHistoryDB()
    by_alias, by_instance = await db.status_buckets(
        WINDOW_START, NOW, now=NOW, aliases=["core"], instance_ids=[]
    )
    assert set(by_alias) == {"core"}
    assert set(by_instance) == {"core-1", "core-2"}
    old_alias, old_instance = await _old_maps(rollup_db, ["core"], ["core-1", "core-2"])
    assert by_alias["core"] == old_alias["core"]
    assert by_instance["core-1"] == old_instance["core-1"]
    assert by_instance["core-2"] == old_instance["core-2"]

    # An empty component filter matches nothing rather than falling back to
    # the fleet-wide read.
    empty_alias, empty_instance = await db.status_buckets(
        WINDOW_START, NOW, now=NOW, aliases=[], instance_ids=[]
    )
    assert empty_alias == {} and empty_instance == {}

    # Both dimensions together are a union, not an intersection: core rows
    # match by alias while wind-1 rows match by instance id (including its
    # mid-day alias-change tick under "other").
    mixed_alias, mixed_instance = await db.status_buckets(
        WINDOW_START, NOW, now=NOW, aliases=["core"], instance_ids=["wind-1"]
    )
    assert set(mixed_alias) == {"core", "wind", "other"}
    assert set(mixed_instance) == {"core-1", "core-2", "wind-1"}
    assert mixed_alias["core"] == old_alias["core"]
    old_wind1 = await db.availability_buckets(
        WINDOW_START, NOW, DAY_SECONDS, instance_id="wind-1"
    )
    assert mixed_instance["wind-1"] == old_wind1


@pytest.mark.asyncio
async def test_materialize_matches_old_queries_and_marks_empty_day(rollup_db):
    await _seed(rollup_db)
    await _materialize_closed_days()

    markers = await StateHistoryDB().rollup_day_markers(WINDOW_START, TODAY)
    assert markers == {WINDOW_START + timedelta(days=offset) for offset in range(6)}
    # Oct 6 has no rows at all, but its day marker exists.
    assert TODAY - timedelta(days=4) in markers

    by_alias, by_instance = await StateHistoryDB().status_buckets(
        WINDOW_START, NOW, now=NOW
    )
    old_alias, old_instance = await _old_maps(
        rollup_db, ["core", "wind", "other"], ["core-1", "core-2", "wind-1"]
    )
    for alias in ("core", "wind", "other"):
        assert by_alias.get(alias, {}) == old_alias[alias]
    for instance_id in ("core-1", "core-2", "wind-1"):
        assert by_instance.get(instance_id, {}) == old_instance[instance_id]

    # Duplicate host row did not add an extra tick for core-1 on Oct 9.
    d1_epoch = int((TODAY - timedelta(days=1)).timestamp())
    assert by_alias["core"][d1_epoch] == (8, 7)
    core1 = by_instance["core-1"][d1_epoch]
    assert core1 == (4, 4)


@pytest.mark.asyncio
async def test_cross_alias_duplicate_tick_collapses_for_instance_and_target_union(
    rollup_db,
):
    """Conflicting same-timestamp aliases collapse for instance and VM math.

    Per-alias history still matches the legacy per-alias queries, while
    by_instance and virtual-model target unions reproduce the legacy
    instance-wide bool_or collapse across two aliases.
    """
    rows = _seed_rows()
    other_day = TODAY - timedelta(days=1)
    rows.append(_row("other", "wind-1", "h4", "offline", _tick(other_day, 18)))
    async with rollup_db() as session:
        await session.execute(insert(InstanceStateHistoryRow), rows)
        await session.commit()
    await _materialize_closed_days()
    db = StateHistoryDB()
    history = await db.status_buckets(WINDOW_START, NOW, now=NOW)
    by_alias, by_instance = history
    d1_epoch = int(other_day.timestamp())
    old_wind = await db.availability_buckets(
        WINDOW_START, NOW, DAY_SECONDS, aliases=["wind"]
    )
    old_other = await db.availability_buckets(
        WINDOW_START, NOW, DAY_SECONDS, aliases=["other"]
    )
    assert by_alias["wind"] == old_wind
    assert by_alias["other"] == old_other
    assert by_alias["wind"][d1_epoch] == (3, 3)
    assert by_alias["other"][d1_epoch] == (2, 1)
    old_instance = await db.availability_buckets(
        WINDOW_START, NOW, DAY_SECONDS, instance_id="wind-1"
    )
    assert by_instance["wind-1"] == old_instance
    assert by_instance["wind-1"][d1_epoch] == (4, 4)

    old_vm = await db.availability_buckets(
        WINDOW_START, NOW, DAY_SECONDS, aliases=["wind", "other"]
    )
    assert _combine_target_buckets(history, ["wind", "other"]) == old_vm


class _FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


@pytest.mark.asyncio
async def test_status_summary_payload_matches_old_per_component_queries(rollup_db):
    await _seed(rollup_db)
    await _materialize_closed_days()
    registry = {
        "core": [
            RegistryEntry(
                host_id="h1",
                instance_id="core-1",
                url="http://h1",
                api_key="k",
                model_alias="core",
            ),
            RegistryEntry(
                host_id="h2",
                instance_id="core-2",
                url="http://h2",
                api_key="k",
                model_alias="core",
            ),
        ],
        "wind": [
            RegistryEntry(
                host_id="h3",
                instance_id="wind-1",
                url="http://h3",
                api_key="k",
                model_alias="wind",
            ),
        ],
    }
    live_samples = [
        StateSample("core", "core-1", "h1", "running", NOW),
        StateSample("core", "core-2", "h2", "offline", NOW),
        StateSample("wind", "wind-1", "h3", "running", NOW),
    ]
    vms = [
        VirtualModelResponse(
            id="00000000-0000-0000-0000-000000000000",
            name="team-chat",
            targets=["core", "wind"],
            contract=VirtualModelContract(),
        )
    ]
    intents = [
        SimpleNamespace(alias="other", status=SimpleNamespace(phase=IntentPhase.READY))
    ]

    with (
        patch(
            "app.services.status_summary.datetime",
            _FixedDatetime,
        ),
        patch(
            "app.services.status_summary.registry_store.get_registry",
            AsyncMock(return_value=registry),
        ),
        patch(
            "app.services.status_summary.state_sampler.observe",
            AsyncMock(return_value=live_samples),
        ),
        patch(
            "app.services.status_summary.intent_db.list_intents",
            AsyncMock(return_value=intents),
        ),
        patch(
            "app.services.status_summary.virtual_model_db.list_all",
            AsyncMock(return_value=vms),
        ),
        patch.object(virtual_model_cache, "get_all", return_value=None),
        patch.object(virtual_model_cache, "set_all"),
        patch(
            "app.services.status_summary.status_message_db.list_not_ended",
            AsyncMock(return_value=[]),
        ),
    ):
        summary = await StatusSummaryService().build()

    start = window_start(NOW)
    db = StateHistoryDB()
    old_alias = {
        alias: await db.availability_buckets(start, NOW, DAY_SECONDS, aliases=[alias])
        for alias in ("core", "wind", "other")
    }
    old_vm = await db.availability_buckets(
        start, NOW, DAY_SECONDS, aliases=["core", "wind"]
    )
    old_instances = {
        instance_id: await db.availability_buckets(
            start, NOW, DAY_SECONDS, instance_id=instance_id
        )
        for instance_id in ("core-1", "core-2", "wind-1")
    }

    rows = {alias.alias: alias for alias in summary.aliases}
    assert set(rows) == {"core", "wind", "other"}
    for alias, buckets in old_alias.items():
        expected_points, expected_pct = uptime_series(start, NOW, buckets)
        assert rows[alias].history == expected_points
        assert rows[alias].uptime_pct == expected_pct
    expected_points, expected_pct = uptime_series(start, NOW, old_vm)
    assert summary.virtual_models[0].history == expected_points
    assert summary.virtual_models[0].uptime_pct == expected_pct
    instances = {item.instance_id: item for item in summary.instances}
    assert set(instances) == set(old_instances)
    for instance_id, buckets in old_instances.items():
        expected_points, expected_pct = uptime_series(start, NOW, buckets)
        assert instances[instance_id].history == expected_points
        assert instances[instance_id].uptime_pct == expected_pct


@pytest.mark.asyncio
async def test_status_buckets_reads_rollup_only_for_closed_days(rollup_db):
    await _seed(rollup_db)
    await _materialize_closed_days()

    db = StateHistoryDB()
    raw_windows = []
    original_raw = db._raw_buckets_in_session

    async def spy_raw(session, windows):
        raw_windows.append(list(windows))
        return await original_raw(session, windows)

    db._raw_buckets_in_session = spy_raw  # type: ignore[method-assign]
    by_alias, _ = await db.status_buckets(WINDOW_START, NOW, now=NOW)

    assert raw_windows == [[(TODAY, NOW)]]
    assert int(TODAY.timestamp()) in by_alias["core"]


@pytest.mark.asyncio
async def test_status_buckets_falls_back_to_raw_when_marker_missing(rollup_db):
    await _seed(rollup_db)
    await _materialize_closed_days()
    missing_day = TODAY - timedelta(days=2)  # Oct 8

    async with rollup_db() as session:
        await session.execute(
            delete(InstanceStateDailyRollupDayRow).where(
                InstanceStateDailyRollupDayRow.bucket_start == missing_day
            )
        )
        await session.commit()

    db = StateHistoryDB()
    raw_windows = []
    original_raw = db._raw_buckets_in_session

    async def spy_raw(session, windows):
        raw_windows.append(list(windows))
        return await original_raw(session, windows)

    db._raw_buckets_in_session = spy_raw  # type: ignore[method-assign]
    by_alias, by_instance = await db.status_buckets(WINDOW_START, NOW, now=NOW)

    # The unmarked day and the current day are read by one coalesced raw
    # statement, not one statement per day.
    assert raw_windows == [[(missing_day, missing_day + DAY), (TODAY, NOW)]]
    old_alias, old_instance = await _old_maps(
        rollup_db, ["core", "wind", "other"], ["core-1", "core-2", "wind-1"]
    )
    for alias in ("core", "wind", "other"):
        assert by_alias.get(alias, {}) == old_alias[alias]
    for instance_id in ("core-1", "core-2", "wind-1"):
        assert by_instance.get(instance_id, {}) == old_instance[instance_id]


@pytest.mark.asyncio
async def test_partial_day_window_matches_old_queries(rollup_db):
    await _seed(rollup_db)
    day = TODAY - timedelta(days=2)  # Oct 8 has ticks at 0, 6, 12, 18
    start = day + timedelta(hours=6)
    end = day + timedelta(hours=18)
    db = StateHistoryDB()
    by_alias, by_instance = await db.status_buckets(start, end, now=NOW)

    for alias in ("core", "wind", "other"):
        expected = await db.availability_buckets(
            start, end, DAY_SECONDS, aliases=[alias]
        )
        assert by_alias.get(alias, {}) == expected
    for instance_id in ("core-1", "core-2", "wind-1"):
        expected = await db.availability_buckets(
            start, end, DAY_SECONDS, instance_id=instance_id
        )
        assert by_instance.get(instance_id, {}) == expected


class _Rendezvous:
    """Release both callers if two arrive quickly, otherwise time out.

    With the advisory lock only one caller reaches the checkpoint, so it waits
    briefly and proceeds; without the lock both meet and race the next SQL step.
    """

    def __init__(self, timeout: float = 0.15):
        self._timeout = timeout
        self._count = 0
        self._event = asyncio.Event()

    async def wait(self) -> None:
        self._count += 1
        if self._count >= 2:
            self._event.set()
        try:
            await asyncio.wait_for(self._event.wait(), timeout=self._timeout)
        except TimeoutError:
            pass


class _DelayedSession:
    """AsyncSession wrapper that pauses at the raw and DELETE statements.

    Materialization takes the day advisory lock before the raw aggregate query.
    Without the lock both concurrent callers meet at the raw and delete
    checkpoints and then race the INSERT; with the lock the second caller waits
    at the lock and only reaches the checkpoints after the first committed.
    """

    def __init__(self, session, gates):
        self._session = session
        self._gates = gates

    async def __aenter__(self):
        self._inner = await self._session.__aenter__()
        return self

    async def __aexit__(self, *exc):
        return await self._inner.__aexit__(*exc)

    async def execute(self, stmt, params=None):
        result = await self._inner.execute(stmt, params)
        sql = str(stmt)
        if "bool_or" in sql:
            await self._gates["raw"].wait()
        elif sql.startswith("DELETE FROM instance_state_daily_rollup"):
            await self._gates["delete"].wait()
        return result

    async def commit(self):
        return await self._inner.commit()


class _DelayedHistoryDB(StateHistoryDB):
    def __init__(self):
        super().__init__()
        self._gates = {"raw": _Rendezvous(), "delete": _Rendezvous()}

    def _session(self):
        return _DelayedSession(super()._session(), self._gates)


@pytest.mark.asyncio
async def test_materialize_same_day_concurrently_is_serialized(rollup_db):
    await _seed(rollup_db)
    db = _DelayedHistoryDB()
    day = TODAY - timedelta(days=1)
    results = await asyncio.gather(
        db.materialize_status_day(day, now=NOW),
        db.materialize_status_day(day, now=NOW),
    )
    assert results == [4, 4]
    async with rollup_db() as session:
        rows = (
            (
                await session.execute(
                    select(InstanceStateDailyRollupRow).where(
                        InstanceStateDailyRollupRow.bucket_start == day
                    )
                )
            )
            .scalars()
            .all()
        )
    assert len(rows) == 4


@pytest.mark.asyncio
async def test_materialize_is_idempotent_and_replaces_day(rollup_db):
    await _seed(rollup_db)
    db = StateHistoryDB()
    day = TODAY - timedelta(days=1)
    first = await db.materialize_status_day(day, now=NOW)
    async with rollup_db() as session:
        before = (
            (
                await session.execute(
                    select(InstanceStateDailyRollupRow).where(
                        InstanceStateDailyRollupRow.bucket_start == day
                    )
                )
            )
            .scalars()
            .all()
        )
    second = await db.materialize_status_day(day, now=NOW)
    async with rollup_db() as session:
        after = (
            (
                await session.execute(
                    select(InstanceStateDailyRollupRow).where(
                        InstanceStateDailyRollupRow.bucket_start == day
                    )
                )
            )
            .scalars()
            .all()
        )
    assert first == second == len(after)
    assert {(r.alias, r.instance_id, r.ticks, r.ticks_up) for r in before} == {
        (r.alias, r.instance_id, r.ticks, r.ticks_up) for r in after
    }


@pytest.mark.asyncio
async def test_utc_midnight_moves_day_from_current_to_closed(rollup_db):
    await _seed(rollup_db)
    # Materialize after the 5-minute grace so Oct 9 is rollup-backed rather than
    # silently served through the raw missing-marker fallback.
    await _materialize_closed_days(now=TODAY + timedelta(minutes=5))
    db = StateHistoryDB()
    markers = await db.rollup_day_markers(WINDOW_START, TODAY)
    assert TODAY - timedelta(days=1) in markers
    # At exactly Oct 10 00:00, today has no rows yet and Oct 9 is closed rollup.
    by_alias, _ = await db.status_buckets(WINDOW_START, TODAY, now=TODAY)
    assert int(TODAY.timestamp()) not in by_alias["core"]
    assert int((TODAY - timedelta(days=1)).timestamp()) in by_alias["core"]
    # At Oct 11 06:00, Oct 10 is now closed and must be materialized or fallback.
    later = TODAY + timedelta(days=1, hours=6)
    await _materialize_closed_days(now=later)
    by_alias_later, _ = await db.status_buckets(WINDOW_START, later, now=later)
    assert int(TODAY.timestamp()) in by_alias_later["core"]


@pytest.mark.asyncio
async def test_delete_rollup_older_than_removes_rows_and_markers(rollup_db):
    await _seed(rollup_db)
    await _materialize_closed_days()
    cutoff = TODAY - timedelta(days=3)
    rollup_deleted, marker_deleted = await StateHistoryDB().delete_rollup_older_than(
        cutoff
    )
    assert rollup_deleted > 0
    assert marker_deleted > 0
    async with rollup_db() as session:
        remaining_rows = (
            (await session.execute(select(InstanceStateDailyRollupRow))).scalars().all()
        )
        remaining_signatures = (
            (await session.execute(select(InstanceStateDailyRollupSignatureRow)))
            .scalars()
            .all()
        )
        remaining_markers = (
            (await session.execute(select(InstanceStateDailyRollupDayRow)))
            .scalars()
            .all()
        )
    assert remaining_rows
    assert all(row.bucket_start >= cutoff for row in remaining_rows)
    assert remaining_signatures
    assert all(row.bucket_start >= cutoff for row in remaining_signatures)
    assert remaining_markers
    assert all(row.bucket_start >= cutoff for row in remaining_markers)
    # The boundary day survives because deletion is strictly older-than.
    assert any(row.bucket_start == cutoff for row in remaining_markers)
