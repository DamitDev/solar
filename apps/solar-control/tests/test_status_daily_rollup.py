"""Tests for the status-page daily rollup data layer and materializer."""

import asyncio
import importlib.util
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from app.config import settings
from app.database import state_history as state_history_module
from app.database.state_history import (
    DAY_SECONDS,
    STATUS_WINDOW_DAYS,
    StateHistoryDB,
    _classify_closed_days,
    _merge_windows,
    utc_day_start,
)
from app.database.tables import Base
from app.services import status_rollup as rollup_module
from app.services.status_rollup import StatusRollup

NOW = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)
TODAY = datetime(2026, 10, 10, tzinfo=timezone.utc)
DAY = timedelta(seconds=DAY_SECONDS)


class _Result:
    def __init__(self, rows=(), rowcount=0):
        self._rows = list(rows)
        self.rowcount = rowcount

    def all(self):
        return list(self._rows)

    def scalars(self):
        return iter(self._rows)


class _FakeSession:
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.statements = []
        self.params = []
        self.commits = 0
        self.nested = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    @asynccontextmanager
    async def begin_nested(self):
        self.nested += 1
        yield self

    async def execute(self, stmt, params=None):
        self.statements.append(stmt)
        self.params.append(params)
        if self.responses:
            response = self.responses.pop(0)
            return response if isinstance(response, _Result) else _Result(response)
        return _Result(rowcount=0)

    async def commit(self):
        self.commits += 1


class _RawTimeoutSession(_FakeSession):
    """Fake session whose raw aggregate for one window times out."""

    def __init__(self, responses, timeout_fragment):
        super().__init__(responses)
        self.timeout_fragment = timeout_fragment

    async def execute(self, stmt, params=None):
        if isinstance(stmt, sa.sql.Select):
            sql = _sql(stmt, literal=True)
            if "jsonb_object_agg" in sql and self.timeout_fragment in sql:
                self.statements.append(stmt)
                self.params.append(params)
                raise sa.exc.OperationalError(
                    sql, params or {}, Exception("canceling statement")
                )
        return await super().execute(stmt, params)


class _MarkersOnlySession(_FakeSession):
    """Fake session whose only non-empty read is the rollup day markers."""

    def __init__(self, markers):
        super().__init__()
        self.markers = list(markers)

    async def execute(self, stmt, params=None):
        self.statements.append(stmt)
        self.params.append(params)
        if "instance_state_daily_rollup_days" in str(stmt):
            return _Result(self.markers)
        return _Result()


def _patched(session):
    return patch(
        "app.database.state_history.get_session_factory",
        lambda: lambda: session,
    )


def _sql(stmt, *, literal=False) -> str:
    kwargs = {"literal_binds": True} if literal else {}
    return str(stmt.compile(dialect=postgresql.dialect(), compile_kwargs=kwargs))


def _day(days_ago: int) -> datetime:
    return TODAY - timedelta(days=days_ago)


def test_rollup_tables_have_expected_columns_and_keys():
    rollup = Base.metadata.tables["instance_state_daily_rollup"]
    assert {c.name for c in rollup.columns} == {
        "bucket_start",
        "alias",
        "instance_id",
        "ticks",
        "ticks_up",
    }
    assert [c.name for c in rollup.primary_key.columns] == [
        "bucket_start",
        "alias",
        "instance_id",
    ]
    marker = Base.metadata.tables["instance_state_daily_rollup_days"]
    assert {c.name for c in marker.columns} == {"bucket_start", "materialized_at"}
    assert [c.name for c in marker.primary_key.columns] == ["bucket_start"]
    signature = Base.metadata.tables["instance_state_daily_rollup_signatures"]
    assert {c.name for c in signature.columns} == {
        "bucket_start",
        "instance_id",
        "signature",
        "ticks",
    }
    assert [c.name for c in signature.primary_key.columns] == [
        "bucket_start",
        "instance_id",
        "signature",
    ]


def _load_migration(module_name: str):
    versions = (
        Path(__file__).resolve().parents[1]
        / "app"
        / "database"
        / "migrations"
        / "versions"
    )
    spec = importlib.util.spec_from_file_location(
        module_name, versions / f"{module_name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeConn:
    def __init__(self, tables=()):
        self.tables = set(tables)

    def execute(self, statement, params=None):
        sql = str(statement)
        name = (params or {}).get("name")
        return SimpleNamespace(scalar=lambda: name in self.tables and "tables" in sql)


def _table_spec(create_table_call):
    columns = {
        c.name: c for c in create_table_call.args[1:] if isinstance(c, sa.Column)
    }
    pk = next(
        c for c in create_table_call.args[1:] if isinstance(c, sa.PrimaryKeyConstraint)
    )
    return columns, pk


def test_migration_creates_all_tables_only_when_missing():
    module = _load_migration("0015_add_instance_state_daily_rollup")
    assert module.revision == "0015"
    assert module.down_revision == "0014"
    with (
        patch("alembic.op.get_bind", return_value=_FakeConn()),
        patch("alembic.op.create_table") as create_table,
    ):
        module.upgrade()
    assert [c.args[0] for c in create_table.call_args_list] == [
        "instance_state_daily_rollup",
        "instance_state_daily_rollup_days",
        "instance_state_daily_rollup_signatures",
    ]
    rollup_columns, rollup_pk = _table_spec(create_table.call_args_list[0])
    assert set(rollup_columns) == {
        "bucket_start",
        "alias",
        "instance_id",
        "ticks",
        "ticks_up",
    }
    assert isinstance(rollup_columns["bucket_start"].type, sa.DateTime)
    assert rollup_columns["bucket_start"].type.timezone is True
    assert isinstance(rollup_columns["alias"].type, sa.Text)
    assert isinstance(rollup_columns["instance_id"].type, sa.Text)
    assert isinstance(rollup_columns["ticks"].type, sa.BigInteger)
    assert isinstance(rollup_columns["ticks_up"].type, sa.BigInteger)
    assert all(not column.nullable for column in rollup_columns.values())
    assert list(getattr(rollup_pk, "_pending_colargs", [])) == [
        "bucket_start",
        "alias",
        "instance_id",
    ]
    assert rollup_pk.name == "instance_state_daily_rollup_pkey"

    marker_columns, marker_pk = _table_spec(create_table.call_args_list[1])
    assert set(marker_columns) == {"bucket_start", "materialized_at"}
    assert isinstance(marker_columns["bucket_start"].type, sa.DateTime)
    assert marker_columns["bucket_start"].type.timezone is True
    assert isinstance(marker_columns["materialized_at"].type, sa.DateTime)
    assert marker_columns["materialized_at"].type.timezone is True
    assert marker_columns["materialized_at"].server_default is not None
    assert marker_columns["materialized_at"].nullable is False
    assert list(getattr(marker_pk, "_pending_colargs", [])) == ["bucket_start"]
    assert marker_pk.name == "instance_state_daily_rollup_days_pkey"

    signature_columns, signature_pk = _table_spec(create_table.call_args_list[2])
    assert set(signature_columns) == {
        "bucket_start",
        "instance_id",
        "signature",
        "ticks",
    }
    assert isinstance(signature_columns["bucket_start"].type, sa.DateTime)
    assert signature_columns["bucket_start"].type.timezone is True
    assert isinstance(signature_columns["instance_id"].type, sa.Text)
    assert isinstance(signature_columns["signature"].type, sa.Text)
    assert isinstance(signature_columns["ticks"].type, sa.BigInteger)
    assert all(not column.nullable for column in signature_columns.values())
    assert list(getattr(signature_pk, "_pending_colargs", [])) == [
        "bucket_start",
        "instance_id",
        "signature",
    ]
    assert signature_pk.name == "instance_state_daily_rollup_signatures_pkey"

    conn = _FakeConn(
        tables={
            "instance_state_daily_rollup",
            "instance_state_daily_rollup_days",
            "instance_state_daily_rollup_signatures",
        }
    )
    with (
        patch("alembic.op.get_bind", return_value=conn),
        patch("alembic.op.create_table") as create_table,
    ):
        module.upgrade()
    create_table.assert_not_called()


def test_migration_downgrade_drops_only_existing_tables():
    module = _load_migration("0015_add_instance_state_daily_rollup")

    for tables, expected in [
        (
            {
                "instance_state_daily_rollup",
                "instance_state_daily_rollup_days",
                "instance_state_daily_rollup_signatures",
            },
            [
                "instance_state_daily_rollup_signatures",
                "instance_state_daily_rollup_days",
                "instance_state_daily_rollup",
            ],
        ),
        (
            {"instance_state_daily_rollup_days", "instance_state_daily_rollup"},
            ["instance_state_daily_rollup_days", "instance_state_daily_rollup"],
        ),
        (
            {"instance_state_daily_rollup_signatures"},
            ["instance_state_daily_rollup_signatures"],
        ),
        ({"instance_state_daily_rollup"}, ["instance_state_daily_rollup"]),
        (set(), []),
    ]:
        conn = _FakeConn(tables=tables)
        with (
            patch("alembic.op.get_bind", return_value=conn),
            patch("alembic.op.drop_table") as drop_table,
        ):
            module.downgrade()
        assert [c.args[0] for c in drop_table.call_args_list] == expected


def test_rollup_window_matches_status_summary_window():
    assert rollup_module.STATUS_WINDOW_DAYS == STATUS_WINDOW_DAYS


def test_day_timeout_sits_above_the_statement_timeout():
    """The client bound must not race Postgres' server-side cancellation."""
    assert (
        rollup_module._DAY_TIMEOUT_SECONDS
        > state_history_module.MATERIALIZE_STATEMENT_TIMEOUT_SECONDS
    )


def test_utc_day_start_and_merge_windows(monkeypatch):
    assert utc_day_start(NOW) == TODAY
    # Naive datetimes are treated as UTC, not host-local time. Run the check
    # under a positive UTC offset so reading a naive value as host-local time
    # lands on the previous UTC day.
    old_tz = os.environ.get("TZ")
    try:
        monkeypatch.setenv("TZ", "Asia/Tokyo")
        if hasattr(time, "tzset"):
            time.tzset()
        assert utc_day_start(datetime(2026, 10, 10, 0, 30)) == TODAY  # noqa: DTZ001
    finally:
        if old_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old_tz
        if hasattr(time, "tzset"):
            time.tzset()
    assert utc_day_start(
        datetime(2026, 10, 10, 1, 0, tzinfo=timezone(timedelta(hours=2)))
    ) == _day(1)
    merged = _merge_windows(
        [
            (TODAY, TODAY + DAY),
            (TODAY - DAY, TODAY),
            (TODAY - 3 * DAY, TODAY - 2 * DAY),
            (TODAY, TODAY + timedelta(hours=2)),
        ]
    )
    assert merged == [
        (TODAY - 3 * DAY, TODAY - 2 * DAY),
        (TODAY - DAY, TODAY + DAY),
    ]


def test_classify_closed_days_splits_whole_days_from_partial_edges():
    """Both status reads share one closed-day/raw-window split.

    A UTC day wholly inside the window is a closed day (rollup-backed when it
    is marked); the partial days at either edge are raw windows because rollup
    rows cover the whole day, including the hours outside the window.
    """
    start = _day(3) + timedelta(hours=6)
    end = TODAY + timedelta(hours=12)
    closed_days, raw_windows = _classify_closed_days(
        start, utc_day_start(start), min(end, TODAY)
    )
    assert closed_days == [_day(2), _day(1)]
    assert raw_windows == [(_day(3) + timedelta(hours=6), _day(3) + DAY)]

    # A day-aligned window classifies every day as closed, with no raw span.
    assert _classify_closed_days(_day(2), _day(2), TODAY) == ([_day(2), _day(1)], [])


@pytest.mark.asyncio
async def test_materialize_status_day_skips_unclosed_day():
    session = _FakeSession()
    with _patched(session):
        written = await StateHistoryDB().materialize_status_day(TODAY, now=NOW)
    assert written == 0
    assert session.statements == []


@pytest.mark.asyncio
async def test_materialize_status_day_respects_close_grace_window():
    day = _day(1)
    just_before = TODAY + timedelta(minutes=5) - timedelta(seconds=1)
    session = _FakeSession()
    with _patched(session):
        written = await StateHistoryDB().materialize_status_day(day, now=just_before)
    assert written == 0
    assert session.statements == []

    at_boundary = TODAY + timedelta(minutes=5)
    session = _FakeSession([_Result(), _Result([])])
    with _patched(session):
        written = await StateHistoryDB().materialize_status_day(day, now=at_boundary)
    assert written == 0
    assert len(session.statements) == 6


@pytest.mark.asyncio
async def test_materialize_status_day_replaces_day_and_marks_it():
    day = _day(1)
    signature_rows = [
        SimpleNamespace(instance_id="i1", signature='{"core": true}', ticks=3),
        SimpleNamespace(instance_id="i1", signature='{"core": false}', ticks=1),
    ]
    session = _FakeSession([_Result(), _Result(), _Result(signature_rows)])
    with _patched(session):
        written = await StateHistoryDB().materialize_status_day(day, now=NOW)

    assert written == 1
    assert len(session.statements) == 8
    assert str(session.statements[0]) == (
        "SELECT set_config('statement_timeout', :timeout, true)"
    )
    lock_sql = _sql(session.statements[1])
    assert "pg_advisory_xact_lock" in lock_sql
    assert "instance_state_daily_rollup" in lock_sql
    assert session.params[1] == {"day": day.isoformat()}
    # One aggregate over the raw day: the per-alias rollup rows below are
    # derived from its tick signatures instead of a second scan.
    aggregate_sql = _sql(session.statements[2])
    assert "bool_or" in aggregate_sql
    assert "jsonb_object_agg" in aggregate_sql
    assert (
        "GROUP BY instance_state_history.alias, instance_state_history.instance_id, "
        "instance_state_history.sampled_at" in aggregate_sql
    )
    assert (
        sum("FROM instance_state_history" in _sql(stmt) for stmt in session.statements)
        == 1
    )
    assert _sql(session.statements[3]).startswith(
        "DELETE FROM instance_state_daily_rollup"
    )
    assert _sql(session.statements[4]).startswith(
        "DELETE FROM instance_state_daily_rollup_signatures"
    )
    assert session.params[5] == [
        {
            "bucket_start": day,
            "alias": "core",
            "instance_id": "i1",
            "ticks": 4,
            "ticks_up": 3,
        }
    ]
    assert session.params[6] == [
        {
            "bucket_start": day,
            "instance_id": "i1",
            "signature": '{"core": true}',
            "ticks": 3,
        },
        {
            "bucket_start": day,
            "instance_id": "i1",
            "signature": '{"core": false}',
            "ticks": 1,
        },
    ]
    marker_sql = _sql(session.statements[7])
    assert "INSERT INTO instance_state_daily_rollup_days" in marker_sql
    assert "ON CONFLICT (bucket_start) DO UPDATE" in marker_sql
    assert session.commits == 1


@pytest.mark.asyncio
async def test_materialize_status_day_derives_per_alias_rollup_from_signatures():
    """Each alias's ticks and tick-ups sum from the signature ticks it is in."""
    rows = [
        SimpleNamespace(instance_id="i1", signature='{"core": true}', ticks=2),
        SimpleNamespace(
            instance_id="i1", signature='{"core": true, "wind": false}', ticks=1
        ),
        SimpleNamespace(instance_id="i2", signature='{"core": false}', ticks=3),
    ]
    session = _FakeSession([_Result(), _Result(), _Result(rows)])
    with _patched(session):
        written = await StateHistoryDB().materialize_status_day(_day(1), now=NOW)

    assert written == 3
    assert session.params[5] == [
        {
            "bucket_start": _day(1),
            "alias": "core",
            "instance_id": "i1",
            "ticks": 3,
            "ticks_up": 3,
        },
        {
            "bucket_start": _day(1),
            "alias": "core",
            "instance_id": "i2",
            "ticks": 3,
            "ticks_up": 0,
        },
        {
            "bucket_start": _day(1),
            "alias": "wind",
            "instance_id": "i1",
            "ticks": 1,
            "ticks_up": 0,
        },
    ]
    assert session.params[6] == [
        {
            "bucket_start": _day(1),
            "instance_id": "i1",
            "signature": '{"core": true}',
            "ticks": 2,
        },
        {
            "bucket_start": _day(1),
            "instance_id": "i1",
            "signature": '{"core": true, "wind": false}',
            "ticks": 1,
        },
        {
            "bucket_start": _day(1),
            "instance_id": "i2",
            "signature": '{"core": false}',
            "ticks": 3,
        },
    ]


@pytest.mark.asyncio
async def test_materialize_status_day_bounds_its_session_with_a_statement_timeout():
    """A hung rollup statement is cancelled by Postgres, not held forever."""
    session = _FakeSession([_Result(), _Result([])])
    with _patched(session):
        written = await StateHistoryDB().materialize_status_day(_day(1), now=NOW)

    assert written == 0
    assert str(session.statements[0]) == (
        "SELECT set_config('statement_timeout', :timeout, true)"
    )
    assert session.params[0] == {
        "timeout": str(
            int(state_history_module.MATERIALIZE_STATEMENT_TIMEOUT_SECONDS * 1000)
        )
    }


@pytest.mark.asyncio
async def test_materialize_empty_day_still_records_marker_without_rollup_inserts():
    session = _FakeSession([_Result(), _Result([])])
    with _patched(session):
        written = await StateHistoryDB().materialize_status_day(_day(1), now=NOW)

    assert written == 0
    assert len(session.statements) == 6
    sqls = [_sql(stmt) for stmt in session.statements]
    assert "statement_timeout" in sqls[0]
    assert "pg_advisory_xact_lock" in sqls[1]
    assert "bool_or" in sqls[2]
    assert "jsonb_object_agg" in sqls[2]
    assert sqls[3].startswith("DELETE FROM instance_state_daily_rollup")
    assert sqls[4].startswith("DELETE FROM instance_state_daily_rollup_signatures")
    assert "INSERT INTO instance_state_daily_rollup_days" in sqls[5]
    assert not any(
        isinstance(stmt, sa.sql.dml.Insert)
        and stmt.table.name
        in {"instance_state_daily_rollup", "instance_state_daily_rollup_signatures"}
        for stmt in session.statements
    )


@pytest.mark.asyncio
async def test_raw_buckets_collapse_ticks_and_sum_instances_into_aliases():
    rows = [
        SimpleNamespace(
            instance_id="i1", bucket=1000.0, signature='{"core": true}', ticks=1
        ),
        SimpleNamespace(
            instance_id="i1", bucket=1000.0, signature='{"core": false}', ticks=1
        ),
        SimpleNamespace(
            instance_id="i1", bucket=1000.0, signature='{"wind": true}', ticks=4
        ),
        SimpleNamespace(
            instance_id="i2", bucket=1000.0, signature='{"core": true}', ticks=3
        ),
    ]
    session = _FakeSession([_Result(rows)])
    windows = [(TODAY - DAY, TODAY), (TODAY - DAY, TODAY), (TODAY, NOW)]
    by_alias, by_instance, signatures = await StateHistoryDB()._raw_buckets_in_session(
        session, windows
    )

    assert by_alias == {"core": {1000: (5, 4)}, "wind": {1000: (4, 4)}}
    assert by_instance == {"i1": {1000: (6, 5)}, "i2": {1000: (3, 3)}}
    assert signatures == {
        (1000, '{"core":true}'): 4,
        (1000, '{"core":false}'): 1,
        (1000, '{"wind":true}'): 4,
    }
    sql = _sql(session.statements[0], literal=True)
    assert "bool_or" in sql
    assert (
        "GROUP BY instance_state_history.alias, instance_state_history.instance_id, instance_state_history.sampled_at"
        in sql
    )
    assert "jsonb_object_agg" in sql
    assert sql.count("sampled_at >=") == 1


@pytest.mark.asyncio
async def test_raw_buckets_collapse_conflicting_cross_alias_tick_per_instance():
    rows = [
        SimpleNamespace(
            instance_id="wind-1",
            bucket=1000.0,
            signature='{"other": true, "wind": false}',
            ticks=1,
        ),
        SimpleNamespace(
            instance_id="wind-1",
            bucket=1000.0,
            signature='{"wind": true}',
            ticks=2,
        ),
        SimpleNamespace(
            instance_id="wind-1",
            bucket=1000.0,
            signature='{"other": true}',
            ticks=1,
        ),
    ]
    session = _FakeSession([_Result(rows)])
    by_alias, by_instance, signatures = await StateHistoryDB()._raw_buckets_in_session(
        session, [(TODAY, NOW)]
    )

    assert by_alias == {"wind": {1000: (3, 2)}, "other": {1000: (2, 2)}}
    assert by_instance == {"wind-1": {1000: (4, 4)}}
    assert signatures == {
        (1000, '{"other":true,"wind":false}'): 1,
        (1000, '{"other":true}'): 1,
        (1000, '{"wind":true}'): 2,
    }


@pytest.mark.asyncio
async def test_status_buckets_reads_rollup_and_raw_only_for_current_day():
    day1 = _day(2)
    day2 = _day(1)
    epoch1 = int(day1.timestamp())
    epoch2 = int(day2.timestamp())
    today_epoch = int(TODAY.timestamp())
    rollup_rows = [
        SimpleNamespace(
            bucket_start=day1,
            alias="core",
            instance_id="i1",
            ticks=10,
            ticks_up=9,
        ),
        SimpleNamespace(
            bucket_start=day2,
            alias="core",
            instance_id="i1",
            ticks=10,
            ticks_up=10,
        ),
    ]
    signature_rows = [
        SimpleNamespace(
            bucket_start=day1,
            instance_id="i1",
            signature='{"core": true}',
            ticks=9,
        ),
        SimpleNamespace(
            bucket_start=day1,
            instance_id="i1",
            signature='{"core": false}',
            ticks=1,
        ),
        SimpleNamespace(
            bucket_start=day2,
            instance_id="i1",
            signature='{"core": true}',
            ticks=10,
        ),
    ]
    raw_rows = [
        SimpleNamespace(
            instance_id="i1",
            bucket=today_epoch,
            signature='{"core": true}',
            ticks=5,
        )
    ]
    session = _FakeSession(
        [
            _Result(),
            _Result(),
            _Result([day1, day2]),
            _Result(),
            _Result(rollup_rows),
            _Result(),
            _Result(signature_rows),
            _Result(),
            _Result(raw_rows),
        ]
    )
    with _patched(session):
        result = await StateHistoryDB().status_buckets(day1, NOW, now=NOW)
    by_alias, by_instance = result

    expected = {epoch1: (10, 9), epoch2: (10, 10), today_epoch: (5, 5)}
    assert result.incomplete is False
    assert by_alias == {"core": expected}
    assert by_instance == {"i1": expected}
    assert result.signatures == {
        (epoch1, '{"core":true}'): 9,
        (epoch1, '{"core":false}'): 1,
        (epoch2, '{"core":true}'): 10,
        (today_epoch, '{"core":true}'): 5,
    }
    raw_sql = _sql(session.statements[8], literal=True)
    assert "2026-10-10" in raw_sql
    assert "2026-10-08" not in raw_sql
    assert "2026-10-09" not in raw_sql


@pytest.mark.asyncio
async def test_status_buckets_falls_back_to_raw_for_missing_marker_day():
    day1 = _day(2)
    day2 = _day(1)
    rollup_rows = [
        SimpleNamespace(
            bucket_start=day1,
            alias="core",
            instance_id="i1",
            ticks=10,
            ticks_up=9,
        )
    ]
    signature_rows = [
        SimpleNamespace(
            bucket_start=day1,
            instance_id="i1",
            signature='{"core": true}',
            ticks=9,
        ),
        SimpleNamespace(
            bucket_start=day1,
            instance_id="i1",
            signature='{"core": false}',
            ticks=1,
        ),
    ]
    missing_day_rows = [
        SimpleNamespace(
            instance_id="i1",
            bucket=int(day2.timestamp()),
            signature='{"core": true}',
            ticks=8,
        )
    ]
    today_rows = [
        SimpleNamespace(
            instance_id="i1",
            bucket=int(TODAY.timestamp()),
            signature='{"core": true}',
            ticks=2,
        )
    ]
    session = _FakeSession(
        [
            _Result(),
            _Result(),
            _Result([day1]),
            _Result(),
            _Result(rollup_rows),
            _Result(),
            _Result(signature_rows),
            _Result(),
            _Result(missing_day_rows + today_rows),
        ]
    )
    with _patched(session):
        by_alias, _ = await StateHistoryDB().status_buckets(day1, NOW, now=NOW)

    assert by_alias == {
        "core": {
            int(day1.timestamp()): (10, 9),
            int(day2.timestamp()): (8, 8),
            int(TODAY.timestamp()): (2, 2),
        }
    }
    # The unmarked day and today are read by one coalesced statement: adjacent
    # raw windows merge into a single span, and the whole fallback is one
    # aggregate instead of a statement per unmarked day.
    assert len(session.statements) == 9
    raw_sql = _sql(session.statements[8], literal=True)
    assert "sampled_at >= '2026-10-09 00:00:00+00:00'" in raw_sql
    assert "sampled_at < '2026-10-10 12:00:00+00:00'" in raw_sql
    assert "2026-10-08" not in raw_sql


@pytest.mark.asyncio
async def test_status_buckets_coalesces_unmarked_days_into_one_raw_statement():
    """A catch-up's unmarked days cost one aggregate, not one per day."""
    day1 = _day(2)
    day2 = _day(1)
    day1_rows = [
        SimpleNamespace(
            instance_id="i1",
            bucket=int(day1.timestamp()),
            signature='{"core": true}',
            ticks=4,
        )
    ]
    day2_rows = [
        SimpleNamespace(
            instance_id="i1",
            bucket=int(day2.timestamp()),
            signature='{"core": true}',
            ticks=3,
        )
    ]
    today_rows = [
        SimpleNamespace(
            instance_id="i1",
            bucket=int(TODAY.timestamp()),
            signature='{"core": true}',
            ticks=2,
        )
    ]
    session = _FakeSession(
        [
            _Result(),
            _Result(),
            _Result([]),
            _Result(),
            _Result(day1_rows + day2_rows + today_rows),
        ]
    )
    with _patched(session):
        by_alias, by_instance = await StateHistoryDB().status_buckets(
            day1, NOW, now=NOW
        )

    expected = {
        int(day1.timestamp()): (4, 4),
        int(day2.timestamp()): (3, 3),
        int(TODAY.timestamp()): (2, 2),
    }
    assert by_alias == {"core": expected}
    assert by_instance == {"i1": expected}
    # set_config, the day markers, then ONE raw aggregate over the two
    # unmarked days and the still-open current day: the coalesced window
    # merges into a single span, and every statement is preceded by its own
    # budget arming.
    assert len(session.statements) == 5
    raw_sql = _sql(session.statements[4], literal=True)
    assert "sampled_at >= '2026-10-08 00:00:00+00:00'" in raw_sql
    assert "sampled_at < '2026-10-10 12:00:00+00:00'" in raw_sql


@pytest.mark.asyncio
async def test_status_buckets_drops_the_raw_fallback_when_its_statement_times_out():
    missing_day = _day(3)
    day_b = _day(2)
    day_c = _day(1)
    rollup_rows = [
        SimpleNamespace(
            bucket_start=day_b,
            alias="core",
            instance_id="i1",
            ticks=10,
            ticks_up=9,
        )
    ]
    session = _RawTimeoutSession(
        [
            _Result(),
            _Result(),
            _Result([day_b, day_c]),
            _Result(),
            _Result(rollup_rows),
            _Result(),
            _Result([]),
            _Result(),
            _Result(),
        ],
        timeout_fragment="sampled_at >= '2026-10-07 00:00:00",
    )
    with _patched(session):
        result = await StateHistoryDB().status_buckets(missing_day, NOW, now=NOW)
    by_alias, _ = result

    # The timed-out raw fallback is dropped from the buckets, the materialized
    # days still come back, and the result is flagged incomplete so no caller
    # renders the absent raw days as 0% outages.
    assert result.incomplete is True
    assert by_alias == {"core": {int(day_b.timestamp()): (10, 9)}}
    assert int(missing_day.timestamp()) not in by_alias["core"]
    assert int(TODAY.timestamp()) not in by_alias["core"]
    # The coalesced raw aggregate ran inside its own savepoint, so the
    # cancelled statement left the transaction usable for the rollup day's
    # rows read before it and the read as a whole still returned.
    assert session.nested == 1


@pytest.mark.asyncio
async def test_status_buckets_stops_raw_fallback_when_refresh_budget_is_spent(
    monkeypatch,
):
    day1 = _day(2)
    day1_rows = [
        SimpleNamespace(
            instance_id="i1",
            bucket=int(day1.timestamp()),
            signature='{"core": true}',
            ticks=4,
        )
    ]
    session = _FakeSession([_Result(), _Result([]), _Result(day1_rows)])
    ticks = iter([0.0] + [settings.status_refresh_timeout_s + 1.0] * 3)
    monkeypatch.setattr(
        state_history_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks)),
        raising=False,
    )
    with _patched(session):
        result = await StateHistoryDB().status_buckets(day1, NOW, now=NOW)

    assert result == ({}, {})
    assert result.incomplete is True
    # No statement is issued once the refresh budget is already spent, the
    # day markers read included: only the session's own statement_timeout
    # arming runs.
    assert len(session.statements) == 1
    assert session.nested == 0


@pytest.mark.asyncio
async def test_status_buckets_stops_rollup_and_raw_reads_when_budget_is_spent(
    monkeypatch,
):
    """The markers read spends the budget: no rollup or raw statement runs."""
    day1 = _day(2)
    day2 = _day(1)
    session = _MarkersOnlySession([day1, day2])
    ticks = iter([0.0, 1.0, 61.0, 61.0, 61.0])
    monkeypatch.setattr(
        state_history_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks)),
        raising=False,
    )
    with _patched(session):
        result = await StateHistoryDB().status_buckets(day1, NOW, now=NOW)

    assert result == ({}, {})
    assert result.incomplete is True
    # The session's statement_timeout arming, the arming and read of the day
    # markers: the rollup reads and the current-day raw window are skipped
    # once the budget is spent.
    assert len(session.statements) == 3
    assert session.nested == 0


@pytest.mark.asyncio
async def test_status_buckets_rearms_the_statement_timeout_to_the_budget_left(
    monkeypatch,
):
    """Every statement gets only the budget that remains, not a fresh bound."""
    day1 = _day(2)
    day2 = _day(1)
    today_rows = [
        SimpleNamespace(
            instance_id="i1",
            bucket=int(TODAY.timestamp()),
            signature='{"core": true}',
            ticks=2,
        )
    ]
    session = _FakeSession(
        [
            _Result(),
            _Result(),
            _Result([day1, day2]),
            _Result(),
            _Result([]),
            _Result(),
            _Result([]),
            _Result(),
            _Result(today_rows),
        ]
    )
    ticks = iter([0.0, 1.0, 2.0, 3.0, 4.0])
    monkeypatch.setattr(
        state_history_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks)),
        raising=False,
    )
    with _patched(session):
        await StateHistoryDB().status_buckets(day1, NOW, now=NOW)

    timeouts = [
        params["timeout"]
        for stmt, params in zip(session.statements, session.params)
        if "set_config" in str(stmt)
    ]
    timeout = settings.status_refresh_timeout_s
    assert timeouts == [
        str(int((timeout - offset) * 1000)) for offset in (0.0, 1.0, 2.0, 3.0, 4.0)
    ]


@pytest.mark.asyncio
async def test_status_buckets_filters_rollup_and_raw_to_requested_components():
    day = _day(1)
    session = _FakeSession(
        [
            _Result(),
            _Result(),
            _Result([day]),
            _Result(),
            _Result([]),
            _Result(),
            _Result([]),
            _Result(),
            _Result([]),
        ]
    )
    with _patched(session):
        result = await StateHistoryDB().status_buckets(
            day,
            NOW,
            now=NOW,
            aliases=["wind", "core", "wind"],
            instance_ids=["i2", "i1", "i2"],
        )
    assert result == ({}, {})
    rollup_sql = _sql(session.statements[4], literal=True)
    signature_sql = _sql(session.statements[6], literal=True)
    raw_sql = _sql(session.statements[8], literal=True)
    assert "instance_state_daily_rollup.alias IN ('core', 'wind')" in rollup_sql
    assert "instance_state_daily_rollup.instance_id IN ('i1', 'i2')" in rollup_sql
    # The signature read carries the same component filter: it only needs the
    # instances that have a filtered rollup row instead of every instance's
    # signatures for all materialized days.
    assert (
        "instance_state_daily_rollup_signatures.instance_id IN (SELECT DISTINCT "
        "instance_state_daily_rollup.instance_id"
    ) in signature_sql
    assert "instance_state_daily_rollup.alias IN ('core', 'wind')" in signature_sql
    assert "instance_state_daily_rollup.instance_id IN ('i1', 'i2')" in signature_sql
    assert "instance_state_history.alias IN ('core', 'wind')" in raw_sql
    assert "instance_state_history.instance_id IN ('i1', 'i2')" in raw_sql


@pytest.mark.asyncio
async def test_status_buckets_partial_day_uses_clipped_raw_window():
    day = _day(2)
    start = day + timedelta(hours=6)
    end = day + timedelta(hours=18)
    raw_rows = [
        SimpleNamespace(
            instance_id="i1",
            bucket=int(day.timestamp()),
            signature='{"core": true}',
            ticks=1,
        ),
        SimpleNamespace(
            instance_id="i1",
            bucket=int(day.timestamp()),
            signature='{"core": false}',
            ticks=1,
        ),
    ]
    session = _FakeSession([_Result(), _Result(), _Result(raw_rows)])
    with _patched(session):
        by_alias, by_instance = await StateHistoryDB().status_buckets(
            start, end, now=NOW
        )

    assert len(session.statements) == 3
    assert by_alias == {"core": {int(day.timestamp()): (2, 1)}}
    assert by_instance == {"i1": {int(day.timestamp()): (2, 1)}}
    raw_sql = _sql(session.statements[2], literal=True)
    assert "2026-10-08 06:00:00" in raw_sql
    assert "2026-10-08 18:00:00" in raw_sql
    assert "2026-10-08 00:00:00" not in raw_sql


@pytest.mark.asyncio
async def test_status_buckets_reads_day_markers_from_the_day_aligned_start():
    """The marker read starts at the day containing ``start``.

    Same day-aligned lower bound as the sibling ``list_components``: a
    mid-day ``start`` must not leave the containing day's marker out of the
    read's range.
    """
    day = _day(3)
    start = day + timedelta(hours=6)
    session = _FakeSession([_Result(), _Result(), _Result([_day(2), _day(1)])])
    with _patched(session):
        await StateHistoryDB().status_buckets(start, NOW, now=NOW)

    markers_sql = _sql(session.statements[2], literal=True)
    assert "instance_state_daily_rollup_days.bucket_start >=" in markers_sql
    assert (
        "instance_state_daily_rollup_days.bucket_start >= "
        "'2026-10-07 00:00:00+00:00'" in markers_sql
    )
    assert (
        "instance_state_daily_rollup_days.bucket_start < '2026-10-10 00:00:00+00:00'"
        in markers_sql
    )
    assert "2026-10-07 06:00:00" not in markers_sql


@pytest.mark.asyncio
async def test_status_buckets_empty_for_inverted_window():
    session = _FakeSession()
    with _patched(session):
        result = await StateHistoryDB().status_buckets(NOW, TODAY, now=NOW)
    assert result == ({}, {})
    assert session.statements == []


@pytest.mark.asyncio
async def test_status_buckets_bounds_its_session_with_a_statement_timeout():
    """The shielded history read is cancelled server-side by Postgres."""
    day = _day(1)
    session = _FakeSession(
        [
            _Result(),
            _Result(),
            _Result([day]),
            _Result(),
            _Result([]),
            _Result(),
            _Result([]),
            _Result(),
            _Result([]),
        ]
    )
    with _patched(session):
        await StateHistoryDB().status_buckets(day, NOW, now=NOW)

    assert str(session.statements[0]) == (
        "SELECT set_config('statement_timeout', :timeout, true)"
    )
    assert session.params[0] == {
        "timeout": str(int(settings.status_refresh_timeout_s * 1000))
    }


@pytest.mark.asyncio
async def test_status_buckets_arms_statements_against_the_callers_deadline(
    monkeypatch,
):
    """A read started late in a refresh gets only the budget the refresh has left."""
    day = _day(1)
    session = _FakeSession(
        [
            _Result(),
            _Result(),
            _Result([day]),
            _Result(),
            _Result([]),
            _Result(),
            _Result([]),
            _Result(),
            _Result([]),
        ]
    )
    ticks = iter([100.0, 101.0, 102.0, 103.0, 104.0])
    monkeypatch.setattr(
        state_history_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks)),
        raising=False,
    )
    with _patched(session):
        result = await StateHistoryDB().status_buckets(
            day, NOW, now=NOW, deadline=140.0
        )

    assert result == ({}, {})
    assert result.incomplete is False
    timeouts = [
        params["timeout"]
        for stmt, params in zip(session.statements, session.params)
        if "set_config" in str(stmt)
    ]
    # The session arming and one re-arm per statement: every one is what is
    # left until the caller's deadline, never a fresh full timeout.
    assert timeouts == [
        str(int(seconds * 1000)) for seconds in (40.0, 39.0, 38.0, 37.0, 36.0)
    ]


@pytest.mark.asyncio
async def test_delete_rollup_older_than_deletes_rows_and_markers():
    cutoff = NOW - timedelta(days=5)
    session = _FakeSession(
        [_Result(rowcount=5), _Result(rowcount=3), _Result(rowcount=2)]
    )
    with _patched(session):
        deleted = await StateHistoryDB().delete_rollup_older_than(cutoff)
    assert deleted == (8, 2)
    rollup_sql = _sql(session.statements[0], literal=True)
    signature_sql = _sql(session.statements[1], literal=True)
    marker_sql = _sql(session.statements[2], literal=True)
    assert "DELETE FROM instance_state_daily_rollup " in rollup_sql
    assert "DELETE FROM instance_state_daily_rollup_signatures " in signature_sql
    assert "DELETE FROM instance_state_daily_rollup_days " in marker_sql
    for sql in (rollup_sql, signature_sql, marker_sql):
        assert "bucket_start <" in sql and "bucket_start <=" not in sql
    assert session.commits == 1


@pytest.mark.asyncio
async def test_rollup_day_markers_normalizes_days():
    non_midnight = _day(2) + timedelta(hours=5)
    offset_day = datetime(2026, 10, 9, 23, 0, tzinfo=timezone(timedelta(hours=2)))
    session = _FakeSession([_Result(), _Result([non_midnight, offset_day])])
    with _patched(session):
        markers = await StateHistoryDB().rollup_day_markers(_day(3), TODAY)
    assert markers == {_day(2), _day(1)}


@pytest.mark.asyncio
async def test_rollup_day_markers_bounds_its_session_with_a_statement_timeout():
    """The materializer's marker read is cancelled server-side by Postgres."""
    session = _FakeSession([_Result(), _Result([])])
    with _patched(session):
        markers = await StateHistoryDB().rollup_day_markers(_day(3), TODAY)

    assert markers == set()
    assert str(session.statements[0]) == (
        "SELECT set_config('statement_timeout', :timeout, true)"
    )
    assert session.params[0] == {
        "timeout": str(
            int(state_history_module.MATERIALIZE_STATEMENT_TIMEOUT_SECONDS * 1000)
        )
    }


@pytest.mark.asyncio
async def test_rollup_rows_normalize_bucket_epochs():
    row = SimpleNamespace(
        bucket_start=_day(1) + timedelta(hours=5),
        alias="core",
        instance_id="i1",
        ticks=4,
        ticks_up=3,
    )
    session = _FakeSession([_Result([row])])
    rows = await StateHistoryDB()._rollup_rows_in_session(session, [_day(1)])
    assert rows == [("core", "i1", int(_day(1).timestamp()), 4, 3)]


class _FakeDB:
    def __init__(self, markers=(), rows=None, fail_days=(), hang_days=()):
        self.markers = set(markers)
        self.rows = rows or {}
        self.fail_days = set(fail_days)
        self.hang_days = set(hang_days)
        self.marker_calls = []
        self.calls = []

    async def rollup_day_markers(self, start, end):
        self.marker_calls.append((start, end))
        return set(self.markers)

    async def materialize_status_day(self, day, *, now=None):
        self.calls.append((day, now))
        if day in self.hang_days:
            await asyncio.Event().wait()
        if day in self.fail_days:
            raise RuntimeError("boom")
        return self.rows.get(day, 1)


@pytest.mark.asyncio
async def test_run_once_materializes_only_due_missing_days(monkeypatch):
    monkeypatch.setattr(rollup_module, "STATUS_WINDOW_DAYS", 4)
    fake = _FakeDB(markers={_day(3)})
    with patch.object(rollup_module, "state_history_db", fake):
        processed = await StatusRollup().run_once(NOW)

    # Window covers closed days -3, -2, -1; -3 is already marked.
    assert processed == 2
    assert fake.marker_calls == [(_day(3), TODAY)]
    assert [call[0] for call in fake.calls] == [_day(2), _day(1)]
    assert all(call[1] == NOW for call in fake.calls)


@pytest.mark.asyncio
async def test_run_once_respects_midnight_grace_window(monkeypatch):
    monkeypatch.setattr(rollup_module, "STATUS_WINDOW_DAYS", 3)
    just_before = TODAY + timedelta(minutes=5) - timedelta(seconds=1)
    fake_before = _FakeDB()
    with patch.object(rollup_module, "state_history_db", fake_before):
        processed_before = await StatusRollup().run_once(just_before)

    # Yesterday (Oct 9) is not due until 00:05 UTC; Oct 8 is due.
    assert processed_before == 1
    assert [call[0] for call in fake_before.calls] == [_day(2)]

    at_boundary = TODAY + timedelta(minutes=5)
    fake_after = _FakeDB()
    with patch.object(rollup_module, "state_history_db", fake_after):
        processed_after = await StatusRollup().run_once(at_boundary)

    assert processed_after == 2
    assert [call[0] for call in fake_after.calls] == [_day(2), _day(1)]


@pytest.mark.asyncio
async def test_run_once_never_materializes_current_day(monkeypatch):
    monkeypatch.setattr(rollup_module, "STATUS_WINDOW_DAYS", 2)
    fake = _FakeDB()
    with patch.object(rollup_module, "state_history_db", fake):
        await StatusRollup().run_once(NOW)
    assert all(call[0] < TODAY for call in fake.calls)
    assert len(fake.calls) == 1
    assert fake.calls[0][0] == _day(1)


@pytest.mark.asyncio
async def test_run_once_skips_when_all_days_are_marked(monkeypatch):
    monkeypatch.setattr(rollup_module, "STATUS_WINDOW_DAYS", 4)
    fake = _FakeDB(markers={_day(3), _day(2), _day(1)})
    with patch.object(rollup_module, "state_history_db", fake):
        processed = await StatusRollup().run_once(NOW)
    assert processed == 0
    assert fake.calls == []


@pytest.mark.asyncio
async def test_run_once_continues_after_one_day_fails(monkeypatch):
    monkeypatch.setattr(rollup_module, "STATUS_WINDOW_DAYS", 4)
    fake = _FakeDB(markers={_day(3)}, fail_days={_day(2)})
    with patch.object(rollup_module, "state_history_db", fake):
        processed = await StatusRollup().run_once(NOW)
    assert processed == 1
    assert [call[0] for call in fake.calls] == [_day(2), _day(1)]


@pytest.mark.asyncio
async def test_run_once_times_out_a_hung_day_and_retries_it_next_pass(monkeypatch):
    """A day whose query hangs must not hold the pass and the loop forever."""
    monkeypatch.setattr(rollup_module, "STATUS_WINDOW_DAYS", 4)
    monkeypatch.setattr(rollup_module, "_DAY_TIMEOUT_SECONDS", 0.01, raising=False)
    fake = _FakeDB(markers={_day(3)}, hang_days={_day(2)})
    with patch.object(rollup_module, "state_history_db", fake):
        processed = await asyncio.wait_for(StatusRollup().run_once(NOW), timeout=1.0)

    # The hung day fails on its own; the rest of the pass still materializes.
    assert processed == 1
    assert [call[0] for call in fake.calls] == [_day(2), _day(1)]

    # The stuck day was left unmarked, so the next pass picks it up again.
    fake.hang_days.clear()
    with patch.object(rollup_module, "state_history_db", fake):
        retried = await asyncio.wait_for(StatusRollup().run_once(NOW), timeout=1.0)

    assert retried == 2
    assert [call[0] for call in fake.calls] == [
        _day(2),
        _day(1),
        _day(2),
        _day(1),
    ]


@pytest.mark.asyncio
async def test_tick_skips_when_another_replica_holds_the_lock():
    redis = AsyncMock()
    redis.set.return_value = None
    job = StatusRollup()
    with (
        patch("app.services.status_rollup.redis_client", return_value=redis),
        patch.object(job, "run_once", AsyncMock(return_value=2)) as run_once,
    ):
        assert await job._tick(NOW) == 0
    run_once.assert_not_awaited()
    redis.eval.assert_not_awaited()


@pytest.mark.asyncio
async def test_tick_runs_when_lock_acquired_and_releases_it():
    redis = AsyncMock()
    redis.set.return_value = True
    job = StatusRollup()
    with (
        patch("app.services.status_rollup.redis_client", return_value=redis),
        patch.object(job, "run_once", AsyncMock(return_value=3)) as run_once,
    ):
        assert await job._tick(NOW) == 3
    run_once.assert_awaited_once_with(NOW)
    assert redis.set.await_args.args[0] == rollup_module._LOCK_KEY
    token = redis.set.await_args.args[1]
    assert isinstance(token, str) and len(token) == 32
    assert redis.set.await_args.kwargs["nx"] is True
    assert redis.set.await_args.kwargs["px"] == 600_000
    assert rollup_module._LOCK_TTL_SECONDS < rollup_module._CHECK_INTERVAL_SECONDS
    redis.eval.assert_awaited_once()
    release_args = redis.eval.await_args.args
    assert release_args[0] == rollup_module._RELEASE_LOCK_SCRIPT
    assert release_args[1] == 1
    assert release_args[2] == rollup_module._LOCK_KEY
    assert release_args[3] == token
    assert "redis.call('get', KEYS[1]) == ARGV[1]" in release_args[0]
    assert "redis.call('del', KEYS[1])" in release_args[0]


@pytest.mark.asyncio
async def test_tick_releases_lock_when_run_once_raises():
    redis = AsyncMock()
    redis.set.return_value = True
    job = StatusRollup()
    with (
        patch("app.services.status_rollup.redis_client", return_value=redis),
        patch.object(job, "run_once", AsyncMock(side_effect=RuntimeError("boom"))),
        pytest.raises(RuntimeError, match="boom"),
    ):
        await job._tick(NOW)
    token = redis.set.await_args.args[1]
    assert redis.eval.await_args.args[3] == token


@pytest.mark.asyncio
async def test_tick_runs_without_lease_when_redis_set_fails(caplog):
    redis = AsyncMock()
    redis.set.side_effect = ConnectionError("redis down")
    job = StatusRollup()
    with (
        caplog.at_level("WARNING", logger="app.services.status_rollup"),
        patch("app.services.status_rollup.redis_client", return_value=redis),
        patch.object(job, "run_once", AsyncMock(return_value=4)) as run_once,
    ):
        assert await job._tick(NOW) == 4
    run_once.assert_awaited_once_with(NOW)
    redis.eval.assert_not_awaited()
    assert "lock unavailable" in caplog.text


@pytest.mark.asyncio
async def test_tick_swallows_release_failure(caplog):
    redis = AsyncMock()
    redis.set.return_value = True
    redis.eval.side_effect = ConnectionError("redis down")
    job = StatusRollup()
    with (
        caplog.at_level("WARNING", logger="app.services.status_rollup"),
        patch("app.services.status_rollup.redis_client", return_value=redis),
        patch.object(job, "run_once", AsyncMock(return_value=2)),
    ):
        assert await job._tick(NOW) == 2
    assert "lock release failed" in caplog.text


@pytest.mark.asyncio
async def test_loop_survives_failing_tick_and_stops_cleanly():
    job = StatusRollup()
    calls = 0
    two_calls = asyncio.Event()

    async def _tick():
        nonlocal calls
        calls += 1
        if calls >= 2:
            two_calls.set()
        raise RuntimeError("boom")

    with (
        patch.object(job, "_tick", _tick),
        patch.object(rollup_module, "_CHECK_INTERVAL_SECONDS", 0.01),
    ):
        await job.start()
        await asyncio.wait_for(two_calls.wait(), timeout=2)
        await job.stop()

    assert calls >= 2
    assert job._task is None
    assert not job._running
