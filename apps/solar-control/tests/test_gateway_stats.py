"""Tests for the gateway stats aggregation (read_stats).

read_stats computes everything in SQL; these unit tests stand in for the
database with fake sessions so the derived cache-aware fields are pinned
without needing a live Postgres.
"""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sqlalchemy.dialects import postgresql

from app.database.logs import GatewayLogger
from app.gateway import OpenAIGateway
from app.models import RegistryEntry
from app.routes.management.gateway import get_attribution

START = datetime(2026, 8, 17, tzinfo=timezone.utc)
END = datetime(2026, 8, 18, tzinfo=timezone.utc)


class _Result:
    def __init__(self, value):
        self._value = value

    def one(self):
        return self._value

    def all(self):
        return self._value

    def scalar(self):
        return self._value


class _FakeSession:
    """Canned results per execute() call, popped in order."""

    def __init__(self, results):
        self._results = list(results)
        # Keep every statement so a test can compile the SQL it was handed.
        self.statements = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, stmt):
        self.statements.append(stmt)
        return _Result(self._results.pop(0))


def _patch_session(results):
    # get_session_factory() returns an async_sessionmaker, which is called to
    # produce the session -- mirror that with a factory of a factory.
    return patch(
        "app.database.logs.get_session_factory", lambda: lambda: _FakeSession(results)
    )


def _agg_row(**over):
    base = {
        "completed": 0,
        "missed": 0,
        "error": 0,
        "token_in_total": 0,
        "token_out_total": 0,
        "token_cached_total": 0,
        "token_in_measured_total": 0,
        "p_count": 0,
        "c_count": 0,
    }
    base.update(over)
    return SimpleNamespace(**base)


def _model_row(model, completed=1, token_in=0, token_cached=0, token_out=0):
    return SimpleNamespace(
        model_key=model,
        completed=completed,
        token_in=token_in,
        token_cached=token_cached,
        token_out=token_out,
        avg_duration_s=1.0,
    )


def _host_row(host_id, completed=1, token_in=0, token_cached=0, token_out=0):
    return SimpleNamespace(
        host_id=host_id,
        host_name=f"Host {host_id}",
        completed=completed,
        token_in=token_in,
        token_cached=token_cached,
        token_out=token_out,
        avg_duration_s=1.0,
    )


def _user_row(
    api_key_id,
    api_key_name,
    completed=1,
    token_in=0,
    token_in_measured=0,
    token_cached=0,
    token_out=0,
    endpoint_name=None,
):
    return SimpleNamespace(
        api_key_id=api_key_id,
        api_key_name=api_key_name,
        endpoint_name=endpoint_name,
        completed=completed,
        token_in=token_in,
        token_in_measured=token_in_measured,
        token_cached=token_cached,
        token_out=token_out,
        avg_duration_s=1.0,
    )


@pytest.mark.anyio
async def test_users_breakdown_groups_by_api_key():
    """The users[] aggregation mirrors models/hosts: per-key rows with the
    name snapshot as label, falling back to the id when a row somehow lost
    its name."""
    logger = GatewayLogger()
    results = [
        _agg_row(completed=18, token_in_total=21330, p_count=18, c_count=18),
        [_model_row("test-model", completed=18)],
        [_host_row("h1", completed=18)],
        [
            _user_row(
                "11111111-1111-1111-1111-111111111111",
                "alice",
                completed=9,
                token_in=10665,
                token_out=2295,
                endpoint_name="UI Test Endpoint",
            ),
            _user_row(
                "22222222-2222-2222-2222-222222222222",
                None,
                completed=9,
                token_in=10665,
                token_out=2295,
            ),
        ],
        0,
    ]

    with _patch_session(results):
        stats = await logger.read_stats(START, END)

    by_name = {u["api_key_name"]: u for u in stats["users"]}
    assert by_name["alice"]["completed"] == 9
    assert by_name["alice"]["token_in"] == 10665
    # The owning endpoint name rides along for the By User table.
    assert by_name["alice"]["endpoint_name"] == "UI Test Endpoint"
    # NULL name snapshot falls back to the key id for the label
    assert stats["users"][1]["api_key_name"] == "22222222-2222-2222-2222-222222222222"


@pytest.mark.anyio
async def test_user_breakdown_carries_the_measured_denominator():
    """Each users[] entry exposes the denominator the By User hit ratio divides
    by: prompt tokens over that key's cache-aware rows only, the same rule the
    page-level rate uses. Unattributed input must not dilute the ratio, and a
    key with no cache-aware success reports 0 (the WebUI shows a dash, not 0%)."""
    logger = GatewayLogger()
    results = [
        _agg_row(completed=5, token_in_total=1200, p_count=5, c_count=5),
        [_model_row("m1", completed=5)],
        [_host_row("h1", completed=5)],
        [
            # 300 cached of 500 measured prompt tokens; the other 200 came
            # from a NULL-cached_tokens row that stays out of the denominator.
            _user_row(
                "k1",
                "alice",
                completed=3,
                token_in=700,
                token_in_measured=500,
                token_cached=300,
            ),
            # Cache-aware but nothing hit: a real 0%, distinguishable from
            # the unmeasured case only by its non-zero denominator.
            _user_row(
                "k2",
                "bob",
                completed=1,
                token_in=300,
                token_in_measured=300,
                token_cached=0,
            ),
            # No cache-aware success at all.
            _user_row(
                "k3",
                "carol",
                completed=1,
                token_in=200,
                token_in_measured=0,
                token_cached=0,
            ),
        ],
        0,
    ]

    session = _FakeSession(results)
    with patch("app.database.logs.get_session_factory", lambda: lambda: session):
        stats = await logger.read_stats(START, END)

    by_name = {u["api_key_name"]: u for u in stats["users"]}
    assert by_name["alice"]["token_in"] == 700
    assert by_name["alice"]["token_in_measured"] == 500
    assert by_name["alice"]["token_cached"] == 300
    assert by_name["bob"]["token_in_measured"] == 300
    assert by_name["carol"]["token_in_measured"] == 0

    # The denominator is computed in SQL, so pin it there: canned rows alone
    # cannot prove the users[] aggregate actually drops unattributed requests.
    # agg, models, hosts, users, reroutes -- the By User SELECT is the fourth.
    user_sql = str(session.statements[3].compile(dialect=postgresql.dialect()))
    assert "AS token_in_measured" in user_sql
    assert (
        "sum(gateway_requests.prompt_tokens) "
        "FILTER (WHERE gateway_requests.cached_tokens IS NOT NULL)" in user_sql
    )


@pytest.mark.anyio
async def test_log_event_carries_api_key_attribution():
    """request_start + request_success with attribution kwargs produce a
    summary (and therefore a stored row) carrying id + name snapshot."""
    logger = GatewayLogger()
    start = {
        "type": "request_start",
        "data": {
            "request_id": "r1",
            "model": "m",
            "endpoint": "/v1/chat/completions",
            "timestamp": START.isoformat(),
        },
    }
    success = {
        "type": "request_success",
        "data": {
            "request_id": "r1",
            "model": "m",
            "duration": 1.0,
            "timestamp": END.isoformat(),
        },
    }
    kw = {"api_key_id": "abc", "api_key_name": "alice"}

    await logger.log_event(start, **kw)
    summary = await logger.log_event(success, **kw)

    assert summary is not None
    assert summary.api_key_id == "abc"
    assert summary.api_key_name == "alice"
    # The queued row that _flush_all inserts carries the same fields.
    assert logger._request_buffer[0]["api_key_id"] == "abc"
    assert logger._request_buffer[0]["api_key_name"] == "alice"


@pytest.mark.anyio
async def test_cache_hit_rate_counts_only_cache_aware_rows():
    """A NULL-cached_tokens request still adds its prompt tokens to the input
    total but not to the measured denominator, so the rate is 300/500, not
    300/700."""
    logger = GatewayLogger()
    results = [
        _agg_row(
            completed=2,
            missed=0,
            error=1,  # the failed request contributes nothing
            token_in_total=700,
            token_out_total=300,
            token_cached_total=300,
            token_in_measured_total=500,
            p_count=2,
            c_count=2,
        ),
        [
            _model_row("m1", token_in=500, token_cached=300, token_out=200),
            _model_row("m2", token_in=200, token_cached=0, token_out=100),
        ],
        [_host_row("h1", token_in=700, token_cached=300, token_out=300)],
        [],  # users
        0,  # rerouted requests
    ]

    with _patch_session(results):
        stats = await logger.read_stats(START, END)

    assert stats["token_in_total"] == 700
    assert stats["token_cached_total"] == 300
    assert stats["token_uncached_total"] == 400
    assert stats["token_in_measured_total"] == 500
    assert stats["cache_hit_rate"] == pytest.approx(0.6)
    assert {m["model"]: m["token_cached"] for m in stats["models"]} == {
        "m1": 300,
        "m2": 0,
    }
    assert stats["hosts"][0]["token_cached"] == 300


@pytest.mark.anyio
async def test_cache_hit_rate_is_zero_when_nothing_was_measured():
    """A fleet with no cache-aware rows reports cached 0 -- never a division
    error, never a phantom rate."""
    logger = GatewayLogger()
    results = [
        _agg_row(
            completed=1,
            missed=0,
            error=0,
            token_in_total=100,
            token_out_total=50,
            token_cached_total=0,
            token_in_measured_total=0,
            p_count=1,
            c_count=1,
        ),
        [_model_row("hf-model", token_in=100, token_cached=0, token_out=50)],
        [_host_row("h1", token_in=100, token_cached=0, token_out=50)],
        [],
        0,
    ]

    with _patch_session(results):
        stats = await logger.read_stats(START, END)

    assert stats["token_cached_total"] == 0
    assert stats["token_uncached_total"] == 100
    assert stats["cache_hit_rate"] == 0


@pytest.mark.anyio
async def test_everything_cached_reports_a_full_rate():
    logger = GatewayLogger()
    results = [
        _agg_row(
            completed=2,
            token_in_total=1000,
            token_out_total=100,
            token_cached_total=1000,
            token_in_measured_total=1000,
            p_count=2,
            c_count=2,
        ),
        [
            _model_row("m1", completed=1, token_in=400, token_cached=400, token_out=50),
            _model_row("m2", completed=1, token_in=600, token_cached=600, token_out=50),
        ],
        [_host_row("h1", completed=2, token_in=1000, token_cached=1000, token_out=100)],
        [],
        1,
    ]

    with _patch_session(results):
        stats = await logger.read_stats(START, END)

    assert stats["cache_hit_rate"] == pytest.approx(1.0)
    assert stats["rerouted_requests"] == 1


@pytest.mark.anyio
async def test_attribution_endpoint_exposes_per_instance_counters():
    """The /api/gateway/attribution route reads the gateway's in-memory
    attribution counters, so a NULL rate is diagnosable from outside."""
    from app.gateway import gateway as gateway_singleton

    seeded = {"host-1/inst-1": {"upstream_split": 2, "host_fill_success": 1, "skip": 3}}

    with patch.object(gateway_singleton, "_attribution", seeded):
        payload = await get_attribution()

    assert payload["attribution"]["host-1/inst-1"] == {
        "upstream_split": 2,
        "host_fill_success": 1,
        "skip": 3,
    }


def _entry() -> RegistryEntry:
    return RegistryEntry(
        host_id="host-1",
        instance_id="inst-1",
        url="http://test-host:3500",
        api_key="instance-api-key",
        model_alias="m",
        backend_type="sglang",
    )


@pytest.mark.anyio
async def test_concurrent_fills_do_not_double_arm_the_backoff():
    """Two concurrent coroutines for the same key must not both pass the
    miss-check with misses==0: the per-key lock serializes check -> fetch ->
    arm, so the second coroutine sees the armed window and skips."""
    import asyncio

    class _FakeClock:
        def __init__(self) -> None:
            self.now = 1000.0

        def __call__(self) -> float:
            return self.now

    gateway = OpenAIGateway()
    clock = _FakeClock()
    entry = _entry()
    fetches: list = []

    async def _fetch(host_id, instance_id, within_s=None):
        fetches.append(clock.now)
        await asyncio.sleep(0)  # yield: the window check races the arm
        return {}

    with (
        patch("app.gateway.time.monotonic", clock),
        patch.object(gateway, "_fetch_last_generation_metrics", _fetch),
    ):
        await asyncio.gather(
            gateway._fill_usage_gaps(
                {"prompt_tokens": 500, "completion_tokens": 100}, entry
            ),
            gateway._fill_usage_gaps(
                {"prompt_tokens": 500, "completion_tokens": 100}, entry
            ),
        )

    assert len(fetches) == 1
    assert gateway._attribution[entry.host_id + "/" + entry.instance_id]["skip"] == 1
