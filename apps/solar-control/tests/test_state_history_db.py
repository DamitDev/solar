"""Tests for the instance state history table and StateHistoryDB.

A fake session stands in for Postgres so the statements the helpers build
are pinned without a live database.
"""

import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sqlalchemy.dialects import postgresql

from app.config import settings
from app.database import state_history as state_history_module
from app.database.state_history import StateHistoryDB, StateSample
from app.database.tables import Base

NOW = datetime(2026, 10, 21, 12, 0, tzinfo=timezone.utc)


class _FakeSession:
    def __init__(self, rows=(), responses=None):
        self.statements: list = []
        self.params: list = []
        self.commits = 0
        self._rows = list(rows)
        # When given, one result row list per executed statement instead of
        # the same ``rows`` for every statement.
        self._responses = (
            None if responses is None else [list(response) for response in responses]
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, stmt, params=None):
        self.statements.append(stmt)
        self.params.append(params)
        rows = self._rows
        if self._responses:
            rows = self._responses.pop(0)
        return SimpleNamespace(scalars=lambda: iter(rows))

    async def commit(self):
        self.commits += 1


def _patched(session):
    return patch(
        "app.database.state_history.get_session_factory",
        lambda: lambda: session,
    )


def _sql(stmt) -> str:
    return str(
        stmt.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )


def _rollup_days(sql: str) -> list[str]:
    """The ``bucket_start`` values the rollup branch of the alias read uses."""
    match = re.search(r"instance_state_daily_rollup\.bucket_start IN \(([^)]*)\)", sql)
    assert match is not None, sql
    return [value.strip().strip("'") for value in match.group(1).split(",")]


def test_table_columns_and_indexes():
    table = Base.metadata.tables["instance_state_history"]
    assert {c.name for c in table.columns} == {
        "id",
        "alias",
        "instance_id",
        "host_id",
        "state",
        "sampled_at",
    }
    assert table.c.sampled_at.type.timezone is True

    indexed = {
        tuple(col.name for col in idx.columns): idx.name for idx in table.indexes
    }
    # alias / instance reads over a sampled_at window, and range cleanup.
    assert ("alias", "sampled_at") in indexed
    assert ("instance_id", "sampled_at") in indexed
    assert ("sampled_at",) in indexed


@pytest.mark.asyncio
async def test_insert_batch_writes_all_samples_in_one_statement():
    session = _FakeSession()
    samples = [
        StateSample("core", "i-1", "host-a", "running", NOW),
        StateSample("wind", "i-2", None, "offline", NOW),
    ]
    with _patched(session):
        written = await StateHistoryDB().insert_batch(samples)

    assert written == 2
    assert len(session.statements) == 1
    assert session.commits == 1
    assert session.params[0] == [
        {
            "alias": "core",
            "instance_id": "i-1",
            "host_id": "host-a",
            "state": "running",
            "sampled_at": NOW,
        },
        {
            "alias": "wind",
            "instance_id": "i-2",
            "host_id": None,
            "state": "offline",
            "sampled_at": NOW,
        },
    ]


@pytest.mark.asyncio
async def test_insert_batch_empty_is_a_noop():
    session = _FakeSession()
    with _patched(session):
        assert await StateHistoryDB().insert_batch([]) == 0
    assert session.statements == []
    assert session.commits == 0


@pytest.mark.asyncio
async def test_list_components_reads_rollup_days_and_only_todays_raw_window():
    """Closed days come from the rollup, not a 90-day raw DISTINCT scan."""
    today_start = datetime(2026, 10, 21, tzinfo=timezone.utc)
    marked = [today_start - timedelta(days=days) for days in range(1, 91)]
    session = _FakeSession(
        responses=[
            [],  # the session's statement_timeout arming
            [],  # budget re-arm before the day markers
            marked,
            [],  # budget re-arm before the alias read
            ["core", "wind"],
        ]
    )
    with _patched(session):
        out = await StateHistoryDB().list_components(
            datetime(2026, 7, 23, tzinfo=timezone.utc), NOW
        )

    assert out == ["core", "wind"]
    assert len(session.statements) == 5
    markers_sql = _sql(session.statements[2])
    assert "instance_state_daily_rollup_days.bucket_start >=" in markers_sql
    assert "instance_state_daily_rollup_days.bucket_start <" in markers_sql
    sql = _sql(session.statements[4])
    # Closed days: the distinct aliases of the daily rollup rows of exactly
    # the classified closed days (the whole window's days, start day-aligned).
    assert "SELECT DISTINCT instance_state_daily_rollup.alias" in sql
    assert _rollup_days(sql) == [
        str(today_start - timedelta(days=days)) for days in range(90, 0, -1)
    ]
    # Only the still-open current UTC day is scanned from raw history.
    assert "instance_state_history.sampled_at >= '2026-10-21 00:00:00+00:00'" in sql
    assert "instance_state_history.sampled_at < '2026-10-21 12:00:00+00:00'" in sql
    assert "instance_state_history.sampled_at < '2026-10-21 00:00:00+00:00'" not in sql
    assert "instance_id" not in sql
    assert "ORDER BY alias" in sql


@pytest.mark.asyncio
async def test_list_components_rollup_branch_reads_only_the_closed_days():
    """A mid-day start must not borrow the whole-day rollup of its first day.

    The rollup rows of the day containing ``start`` cover that whole day,
    including the hours before ``start``; only the complete closed days come
    from the rollup, and the partial first day is read raw for the span the
    window actually covers.
    """
    today_start = datetime(2026, 10, 21, tzinfo=timezone.utc)
    marked = [today_start - timedelta(days=days) for days in range(1, 91)]
    session = _FakeSession(responses=[[], [], marked, [], ["core"]])
    with _patched(session):
        out = await StateHistoryDB().list_components(
            datetime(2026, 7, 23, 10, 0, tzinfo=timezone.utc), NOW
        )

    assert out == ["core"]
    sql = _sql(session.statements[4])
    rollup_days = _rollup_days(sql)
    assert "2026-07-23 00:00:00+00:00" not in rollup_days
    assert rollup_days[0] == "2026-07-24 00:00:00+00:00"
    assert rollup_days[-1] == "2026-10-20 00:00:00+00:00"
    assert "instance_state_history.sampled_at >= '2026-07-23 10:00:00+00:00'" in sql
    assert "instance_state_history.sampled_at < '2026-07-24 00:00:00+00:00'" in sql


@pytest.mark.asyncio
async def test_list_components_dedupes_aliases_when_only_the_raw_branch_runs():
    """A window inside the open UTC day has no union to collapse duplicates.

    ``list_components`` promises distinct aliases; when only one branch runs
    there is no UNION to dedupe its rows, so the raw branch is DISTINCT too.
    """
    session = _FakeSession(responses=[[], [], ["core"]])
    with _patched(session):
        out = await StateHistoryDB().list_components(
            datetime(2026, 10, 21, 10, 0, tzinfo=timezone.utc), NOW
        )

    assert out == ["core"]
    sql = _sql(session.statements[2])
    assert "SELECT DISTINCT instance_state_history.alias" in sql
    assert "UNION" not in sql


@pytest.mark.asyncio
async def test_list_components_dedupes_aliases_when_only_the_rollup_branch_runs():
    """The mirror single-branch case: a day-aligned window, all days marked."""
    today_start = datetime(2026, 10, 21, tzinfo=timezone.utc)
    marked = [today_start - timedelta(days=days) for days in range(1, 91)]
    session = _FakeSession(responses=[[], [], marked, [], ["core"]])
    with _patched(session):
        out = await StateHistoryDB().list_components(
            today_start - timedelta(days=90), today_start
        )

    assert out == ["core"]
    sql = _sql(session.statements[4])
    assert "SELECT DISTINCT instance_state_daily_rollup.alias" in sql
    assert "UNION" not in sql


@pytest.mark.asyncio
async def test_list_components_falls_back_to_raw_for_closed_days_without_a_marker():
    """An unmarked closed day must still contribute its aliases.

    ``status_buckets`` reads such a day from raw history; the
    registry-unreadable fallback has to cover it the same way instead of
    returning only the materialized days' aliases.
    """
    today_start = datetime(2026, 10, 21, tzinfo=timezone.utc)
    marked = [today_start - timedelta(days=1)]  # Oct 20 is materialized
    session = _FakeSession(
        responses=[
            [],
            [],  # budget re-arm before the day markers
            marked,
            [],  # budget re-arm before the alias read
            ["core", "wind", "other"],
        ]
    )
    with _patched(session):
        out = await StateHistoryDB().list_components(
            datetime(2026, 7, 23, tzinfo=timezone.utc), NOW
        )

    assert out == ["core", "wind", "other"]
    sql = _sql(session.statements[4])
    # The unmarked closed days are read from raw history ...
    assert "instance_state_history.sampled_at >= '2026-07-23 00:00:00+00:00'" in sql
    assert "instance_state_history.sampled_at < '2026-10-20 00:00:00+00:00'" in sql
    # ... while materialized Oct 20 stays rollup-backed, so only the current
    # day is read raw after it.
    assert "instance_state_history.sampled_at >= '2026-10-20 00:00:00+00:00'" not in sql
    assert "instance_state_history.sampled_at >= '2026-10-21 00:00:00+00:00'" in sql


@pytest.mark.asyncio
async def test_list_components_bounds_its_session_with_a_statement_timeout():
    """The fallback status read is cancelled server-side by Postgres."""
    session = _FakeSession(responses=[[], [], [], [], ["core"]])
    with _patched(session):
        await StateHistoryDB().list_components(NOW - timedelta(days=90), NOW)

    assert str(session.statements[0]) == (
        "SELECT set_config('statement_timeout', :timeout, true)"
    )
    assert session.params[0] == {
        "timeout": str(int(settings.status_refresh_timeout_s * 1000))
    }


@pytest.mark.asyncio
async def test_list_components_arms_its_session_against_the_callers_deadline(
    monkeypatch,
):
    """The shielded fallback gets only the budget the refresh has left."""
    session = _FakeSession(responses=[[], [], [], [], ["core"]])
    ticks = iter([100.0, 101.0, 102.0])
    monkeypatch.setattr(
        state_history_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks)),
        raising=False,
    )
    with _patched(session):
        await StateHistoryDB().list_components(
            NOW - timedelta(days=90), NOW, deadline=140.0
        )

    assert str(session.statements[0]) == (
        "SELECT set_config('statement_timeout', :timeout, true)"
    )
    assert session.params[0] == {"timeout": str(int(40.0 * 1000))}
    # The day markers and the alias union each get only what is left of the
    # refresh budget, never a fresh full timeout.
    assert session.params[1] == {"timeout": str(int(39.0 * 1000))}
    assert session.params[3] == {"timeout": str(int(38.0 * 1000))}


@pytest.mark.asyncio
async def test_list_components_raises_when_the_refresh_budget_is_spent(monkeypatch):
    """A spent budget must not return a partial list the caller would cache."""
    session = _FakeSession(responses=[[], [], []])
    ticks = iter([0.0, 100.0])
    monkeypatch.setattr(
        state_history_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(ticks)),
        raising=False,
    )
    with _patched(session), pytest.raises(TimeoutError):
        await StateHistoryDB().list_components(
            datetime(2026, 7, 23, tzinfo=timezone.utc), NOW
        )

    # Only the session's own statement_timeout arming ran: the day markers
    # are not read and no aliases are returned.
    assert len(session.statements) == 1
