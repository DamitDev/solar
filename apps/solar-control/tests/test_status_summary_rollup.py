"""Tests for the status summary's single rollup-backed history read."""

import asyncio
import copy
import json
import logging
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, patch

import pytest

from app.config import settings
from app.database.state_history import StateSample, StatusBuckets
from app.models.gateway import RegistryEntry
from app.models.intent import IntentPhase
from app.models.status_message import StatusMessageResponse
from app.models.virtual_model import VirtualModelContract, VirtualModelResponse
from app.services.status_summary import StatusSummaryService, window_start
from app.services.virtual_model_cache import virtual_model_cache


def _entry(host_id: str, instance_id: str, alias: str) -> RegistryEntry:
    return RegistryEntry(
        host_id=host_id,
        instance_id=instance_id,
        url=f"http://{host_id}",
        api_key="k",
        model_alias=alias,
    )


def _vm(name: str, targets: list[str]) -> VirtualModelResponse:
    return VirtualModelResponse(
        id="00000000-0000-0000-0000-000000000000",
        name=name,
        targets=targets,
        contract=VirtualModelContract(),
    )


def _sample(alias: str, instance_id: str, state: str = "running") -> StateSample:
    return StateSample(
        alias=alias,
        instance_id=instance_id,
        host_id="h1",
        state=state,
        sampled_at=datetime.now(timezone.utc),
    )


def _intent(alias: str) -> SimpleNamespace:
    return SimpleNamespace(alias=alias, status=SimpleNamespace(phase=IntentPhase.READY))


def _message(
    type_: Literal["incident", "maintenance", "planned maintenance", "resolution"],
    start: datetime,
    end: datetime | None,
) -> StatusMessageResponse:
    return StatusMessageResponse(
        id="00000000-0000-0000-0000-000000000001",
        body=f"{type_} body",
        type=type_,
        start_time=start,
        end_time=end,
    )


def _day_epoch(days_ago: int) -> int:
    today = int(datetime.now(timezone.utc).timestamp()) // 86400 * 86400
    return today - days_ago * 86400


def _status_buckets(by_alias, by_instance):
    """Wire test alias/instance buckets into a ``StatusBuckets`` result.

    The real read carries per-instance tick signatures, which the virtual-model
    target union is summed from; mirror each per-alias count as one up and one
    down signature for that alias so the union matches the per-alias sums.
    """
    signatures = {}
    for alias, buckets in by_alias.items():
        for epoch, (ticks, ticks_up) in buckets.items():
            for up, count in ((True, ticks_up), (False, ticks - ticks_up)):
                if count:
                    key = (
                        epoch,
                        json.dumps({alias: up}, sort_keys=True, separators=(",", ":")),
                    )
                    signatures[key] = signatures.get(key, 0) + count
    return StatusBuckets(by_alias, by_instance, signatures)


@contextmanager
def _sources(
    *,
    registry=None,
    live=None,
    intents=None,
    vms=None,
    by_alias=None,
    by_instance=None,
    components=None,
    messages=None,
    status_buckets_error=None,
    status_buckets_effects=None,
    live_error=None,
):
    registry = registry if registry is not None else {}
    live = live if live is not None else []
    intents = intents if intents is not None else []
    vms = vms if vms is not None else []
    by_alias = by_alias if by_alias is not None else {}
    by_instance = by_instance if by_instance is not None else {}
    components = components if components is not None else []
    messages = messages if messages is not None else []

    if live_error is not None:
        live_mock = AsyncMock(side_effect=live_error)
    else:
        live_mock = AsyncMock(return_value=live)
    if status_buckets_effects is not None:
        buckets_mock = AsyncMock(side_effect=status_buckets_effects)
    elif status_buckets_error is not None:
        buckets_mock = AsyncMock(side_effect=status_buckets_error)
    else:
        buckets_mock = AsyncMock(
            side_effect=lambda *args, **kwargs: _status_buckets(
                copy.deepcopy(by_alias),
                copy.deepcopy(by_instance),
            )
        )
    availability_mock = AsyncMock(
        side_effect=AssertionError("legacy per-component availability_buckets used")
    )
    components_mock = AsyncMock(return_value=components)

    with (
        patch(
            "app.services.status_summary.registry_store.get_registry",
            AsyncMock(return_value=registry),
        ),
        patch("app.services.status_summary.state_sampler.observe", live_mock),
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
            AsyncMock(return_value=messages),
        ),
        patch(
            "app.services.status_summary.state_history_db.status_buckets",
            buckets_mock,
        ),
        patch(
            "app.services.status_summary.state_history_db.availability_buckets",
            availability_mock,
        ),
        patch(
            "app.services.status_summary.state_history_db.list_components",
            components_mock,
        ),
    ):
        yield SimpleNamespace(
            buckets=buckets_mock,
            availability=availability_mock,
            components=components_mock,
            live=live_mock,
        )


async def _build_after_expiry(svc: StatusSummaryService):
    """Expired readers await the fresh rebuild before returning."""
    result = await svc.build()
    await asyncio.sleep(0)
    return result


@pytest.mark.anyio
async def test_cold_build_issues_one_history_query_and_reuses_cache(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    aliases = [f"alias-{i:02d}" for i in range(1, 20)]
    today = _day_epoch(0)
    closed = _day_epoch(1)
    registry = {alias: [_entry("h1", f"i-{alias}", alias)] for alias in aliases}
    live = [_sample(alias, f"i-{alias}") for alias in aliases]
    intents = [_intent(alias) for alias in aliases]
    vms = [
        _vm("core", ["alias-01", "alias-02"]),
        _vm("wind", ["alias-10", "ghost"]),
    ]
    by_alias = {alias: {closed: (10, 10), today: (10, 8)} for alias in aliases}
    by_alias["alias-02"][today] = (10, 6)

    with _sources(
        registry=registry,
        live=live,
        intents=intents,
        vms=vms,
        by_alias=by_alias,
    ) as mocks:
        svc = StatusSummaryService()
        summary = await svc.build()

        assert mocks.buckets.await_count == 1
        call = mocks.buckets.await_args
        start_arg, end_arg = call.args
        assert call.kwargs["now"] == end_arg
        assert call.kwargs["aliases"] == sorted([*aliases, "ghost"])
        assert call.kwargs["instance_ids"] == []
        assert start_arg == window_start(end_arg)
        assert mocks.availability.await_count == 0
        assert mocks.components.await_count == 0
        assert len(summary.aliases) == 19
        core_vm = next(vm for vm in summary.virtual_models if vm.name == "core")
        # Two targets' buckets sum per day: (10+10) ticks, (8+6) up today.
        assert core_vm.history[-1].uptime == pytest.approx(14 / 20)
        assert core_vm.uptime_pct == 100.0
        history_key = next(key for key in svc._cache if key[0] == "status_buckets")
        assert "ghost" in history_key[2]
        assert history_key[2] == tuple(sorted([*aliases, "ghost"]))
        assert history_key[3] == ()

        # Response cache hit: no second build.
        await svc.build()
        assert mocks.buckets.await_count == 1

        # Response TTL expired, history TTL still valid: rebuild, reuse history.
        clock[0] += 11
        await _build_after_expiry(svc)
        assert mocks.buckets.await_count == 1

        # History TTL expired: one new loader call.
        clock[0] += 50
        await _build_after_expiry(svc)
        assert mocks.buckets.await_count == 2


@pytest.mark.anyio
async def test_history_read_is_armed_against_the_remaining_refresh_budget(monkeypatch):
    """The shielded history read gets the budget the refresh has left."""
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    today = _day_epoch(0)
    registry = {"core": [_entry("h1", "i1", "core")]}
    live = [_sample("core", "i1")]
    by_alias = {"core": {today: (10, 10)}}

    async def spend_then_return_live(*args, **kwargs):
        # The sources read before history burn 25 s of the refresh bound.
        clock[0] += 25.0
        return live

    with _sources(registry=registry, live=live, by_alias=by_alias) as mocks:
        mocks.live.side_effect = spend_then_return_live
        await StatusSummaryService().build()
        deadline = mocks.buckets.await_args.kwargs["deadline"]

    # The read is armed against the refresh deadline set when the rebuild
    # started, not against a fresh full bound measured from the read itself.
    assert deadline == pytest.approx(100.0 + settings.status_refresh_timeout_s)
    assert deadline - clock[0] == pytest.approx(
        settings.status_refresh_timeout_s - 25.0
    )


@pytest.mark.anyio
async def test_new_alias_changes_cache_key_and_keeps_old_components(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    today = _day_epoch(0)
    registry = {"core": [_entry("h1", "i1", "core")]}
    live = [_sample("core", "i1")]
    intents = [_intent("core")]
    by_alias = {"core": {today: (10, 10)}}

    with _sources(
        registry=registry,
        live=live,
        intents=intents,
        by_alias=by_alias,
    ) as mocks:
        svc = StatusSummaryService()
        first = await svc.build()
        assert [alias.alias for alias in first.aliases] == ["core"]
        assert mocks.buckets.await_count == 1

        clock[0] += 11
        registry["wind"] = [_entry("h2", "i2", "wind")]
        live.append(_sample("wind", "i2"))
        intents.append(_intent("wind"))
        by_alias["wind"] = {today: (10, 4)}
        second = await _build_after_expiry(svc)

        assert mocks.buckets.await_count == 2
        assert [alias.alias for alias in second.aliases] == ["core", "wind"]
        rows = {alias.alias: alias for alias in second.aliases}
        assert rows["core"].history[-1].uptime == 1.0
        assert rows["wind"].history[-1].uptime == pytest.approx(0.4)
        history_keys = [key for key in svc._cache if key[0] == "status_buckets"]
        assert any("wind" in key[2] for key in history_keys)

        # Removing a component within TTL changes the key and drops its row.
        clock[0] += 11
        registry.pop("core")
        live[:] = [sample for sample in live if sample.alias != "core"]
        intents[:] = [intent for intent in intents if intent.alias != "core"]
        third = await _build_after_expiry(svc)

        assert mocks.buckets.await_count == 3
        assert [alias.alias for alias in third.aliases] == ["wind"]
        assert third.aliases[0].history[-1].uptime == pytest.approx(0.4)


@pytest.mark.anyio
async def test_new_unmanaged_instance_changes_cache_key(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    today = _day_epoch(0)
    live = [_sample("adhoc", "i2")]
    by_instance = {"i2": {today: (10, 9)}}

    with _sources(live=live, by_instance=by_instance) as mocks:
        svc = StatusSummaryService()
        first = await svc.build()
        assert [item.instance_id for item in first.instances] == ["i2"]
        assert mocks.buckets.await_count == 1
        assert mocks.buckets.await_args.kwargs["aliases"] == ["adhoc"]
        assert mocks.buckets.await_args.kwargs["instance_ids"] == ["i2"]

        clock[0] += 11
        live.append(_sample("adhoc", "i3"))
        by_instance["i3"] = {today: (10, 10)}
        second = await _build_after_expiry(svc)

        assert mocks.buckets.await_count == 2
        assert [item.instance_id for item in second.instances] == ["i2", "i3"]
        rows = {item.instance_id: item for item in second.instances}
        assert rows["i2"].history[-1].uptime == pytest.approx(0.9)
        assert rows["i3"].history[-1].uptime == 1.0
        history_keys = [key for key in svc._cache if key[0] == "status_buckets"]
        assert any(key[3] == ("i2", "i3") for key in history_keys)

        # Removing a different instance yields a never-seen key and drops it.
        clock[0] += 11
        live[:] = [sample for sample in live if sample.instance_id != "i2"]
        third = await _build_after_expiry(svc)

        assert mocks.buckets.await_count == 3
        assert [item.instance_id for item in third.instances] == ["i3"]
        assert third.instances[0].history[-1].uptime == 1.0


@pytest.mark.anyio
async def test_payload_parity_messages_and_current_day_refresh(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    now = datetime.now(timezone.utc)
    today = _day_epoch(0)
    closed = _day_epoch(1)
    registry = {
        "core": [_entry("h1", "i1", "core")],
        "wind": [_entry("h1", "i2", "wind")],
        "adhoc": [_entry("h2", "i4", "adhoc")],
    }
    live = [
        _sample("core", "i1"),
        _sample("wind", "i2"),
        _sample("adhoc", "i4"),
    ]
    intents = [_intent("core"), _intent("wind")]
    vms = [_vm("team-chat", ["core", "wind"])]
    by_alias = {
        "core": {closed: (10, 10), today: (10, 10)},
        "wind": {closed: (10, 10), today: (10, 10)},
    }
    by_instance = {"i4": {closed: (10, 9), today: (10, 7)}}
    messages = [
        _message("incident", now - timedelta(hours=1), None),
        _message(
            "planned maintenance", now + timedelta(hours=1), now + timedelta(hours=2)
        ),
        _message("maintenance", now + timedelta(hours=1), now + timedelta(hours=2)),
    ]

    with _sources(
        registry=registry,
        live=live,
        intents=intents,
        vms=vms,
        by_alias=by_alias,
        by_instance=by_instance,
        messages=messages,
    ) as mocks:
        svc = StatusSummaryService()
        summary = await svc.build()

        rows = {alias.alias: alias for alias in summary.aliases}
        assert rows["core"].history[-1].uptime == 1.0
        assert rows["core"].uptime_pct == 100.0
        team_chat = summary.virtual_models[0]
        assert team_chat.history[-1].uptime == 1.0
        assert team_chat.uptime_pct == 100.0
        [instance] = summary.instances
        assert instance.instance_id == "i4"
        assert instance.history[-1].uptime == pytest.approx(0.7)
        assert instance.uptime_pct == pytest.approx(90.0)
        assert datetime.fromisoformat(summary.generated_at).tzinfo is not None
        assert [message.type for message in summary.messages] == [
            "incident",
            "planned maintenance",
        ]
        assert mocks.buckets.await_count == 1

        clock[0] += 61
        by_alias["core"][today] = (10, 0)
        refreshed = await _build_after_expiry(svc)

        rows = {alias.alias: alias for alias in refreshed.aliases}
        assert rows["core"].history[-1].uptime == 0.0
        assert rows["core"].history[-2].uptime == 1.0
        assert rows["core"].uptime_pct == 100.0
        assert refreshed.virtual_models[0].history[-1].uptime == pytest.approx(0.5)
        assert mocks.buckets.await_count == 2


@pytest.mark.anyio
async def test_history_failure_degrades_all_histories_but_keeps_live_state():
    registry = {
        "core": [_entry("h1", "i1", "core")],
        "adhoc": [_entry("h2", "i4", "adhoc")],
    }
    live = [_sample("core", "i1"), _sample("adhoc", "i4")]
    intents = [_intent("core")]

    with _sources(
        registry=registry,
        live=live,
        intents=intents,
        vms=[_vm("team-chat", ["core"])],
        status_buckets_error=RuntimeError("postgres unavailable"),
    ) as mocks:
        svc = StatusSummaryService()
        summary = await svc.build()

        rows = {alias.alias: alias for alias in summary.aliases}
        assert rows["core"].availability == "operational"
        assert rows["core"].history == []
        assert rows["core"].uptime_pct is None
        assert rows["adhoc"].availability == "operational"
        assert rows["adhoc"].history == []
        team_chat = summary.virtual_models[0]
        assert team_chat.availability == "operational"
        assert team_chat.history == []
        assert team_chat.uptime_pct is None
        [instance] = summary.instances
        assert instance.availability == "operational"
        assert instance.history == []
        assert instance.uptime_pct is None
        assert mocks.components.await_count == 0


@pytest.mark.anyio
async def test_incomplete_history_read_blanks_histories_and_is_not_cached(monkeypatch):
    """A read that missed a day must not paint that day as a confident outage."""
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    today = _day_epoch(0)
    closed = _day_epoch(1)
    registry = {"core": [_entry("h1", "i1", "core")]}
    live = [_sample("core", "i1")]
    intents = [_intent("core")]
    by_alias = {"core": {closed: (10, 10), today: (10, 10)}}
    degraded = _status_buckets(by_alias, {})
    degraded.incomplete = True  # a raw day's read failed
    complete = _status_buckets(by_alias, {})

    with _sources(
        registry=registry,
        live=live,
        intents=intents,
        status_buckets_effects=[degraded, complete],
    ) as mocks:
        svc = StatusSummaryService()
        first = await svc.build()

        # The absent day would render as a 0% bar and drag uptime_pct down;
        # an incomplete read is unknown history instead.
        assert first.aliases[0].history == []
        assert first.aliases[0].uptime_pct is None
        assert mocks.buckets.await_count == 1
        assert not [key for key in svc._cache if key[0] == "status_buckets"]

        clock[0] += 11
        second = await _build_after_expiry(svc)

        assert mocks.buckets.await_count == 2
        assert second.aliases[0].history[-1].uptime == pytest.approx(1.0)
        assert second.aliases[0].uptime_pct == 100.0


@pytest.mark.anyio
async def test_components_fallback_is_armed_against_the_remaining_refresh_budget(
    monkeypatch,
):
    """The registry-unreadable fallback read gets the refresh deadline too."""
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    today = _day_epoch(0)
    with _sources(
        components=["core"],
        live_error=RuntimeError("redis unavailable"),
        by_alias={"core": {today: (10, 10)}},
    ) as mocks:
        await StatusSummaryService().build()

    assert mocks.components.await_count == 1
    assert mocks.components.await_args.kwargs.get("deadline") == pytest.approx(
        100.0 + settings.status_refresh_timeout_s
    )


@pytest.mark.anyio
async def test_empty_status_skips_history_query():
    with _sources(vms=[_vm("empty", [])]) as mocks:
        svc = StatusSummaryService()
        summary = await svc.build()

        assert mocks.buckets.await_count == 0
        assert summary.aliases == []
        assert summary.instances == []
        [vm] = summary.virtual_models
        assert vm.targets == []
        assert len(vm.history) == 90
        assert vm.uptime_pct is None


@pytest.mark.anyio
async def test_failed_history_read_is_not_cached_and_retries(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    today = _day_epoch(0)
    registry = {"core": [_entry("h1", "i1", "core")]}
    live = [_sample("core", "i1")]
    intents = [_intent("core")]
    by_alias = {"core": {today: (10, 10)}}

    with _sources(
        registry=registry,
        live=live,
        intents=intents,
        status_buckets_effects=[
            RuntimeError("postgres unavailable"),
            _status_buckets(by_alias, {}),
        ],
    ) as mocks:
        svc = StatusSummaryService()
        first = await svc.build()
        assert first.aliases[0].history == []
        assert first.aliases[0].uptime_pct is None
        assert mocks.buckets.await_count == 1

        clock[0] += 11
        second = await _build_after_expiry(svc)
        assert mocks.buckets.await_count == 2
        assert second.aliases[0].history[-1].uptime == 1.0


@pytest.mark.anyio
async def test_utc_midnight_changes_cache_key_and_reloads_history(monkeypatch):
    class _MidnightDatetime(datetime):
        current = datetime(2026, 10, 9, 23, 59, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current

    day1_start = int(_MidnightDatetime.current.timestamp()) // 86400 * 86400
    day2_start = day1_start + 86400
    clock = [100.0]
    monkeypatch.setattr("app.services.status_summary.time.monotonic", lambda: clock[0])
    registry = {"core": [_entry("h1", "i1", "core")]}
    live = [_sample("core", "i1")]
    intents = [_intent("core")]
    by_alias = {"core": {day1_start: (10, 10)}}

    with (
        patch("app.services.status_summary.datetime", _MidnightDatetime),
        _sources(
            registry=registry,
            live=live,
            intents=intents,
            by_alias=by_alias,
        ) as mocks,
    ):
        svc = StatusSummaryService()
        first = await svc.build()
        assert first.aliases[0].history[-1].uptime == 1.0
        assert mocks.buckets.await_count == 1
        first_start = mocks.buckets.await_args.args[0]

        clock[0] += 11
        _MidnightDatetime.current = datetime(2026, 10, 10, 0, 1, tzinfo=timezone.utc)
        by_alias["core"][day2_start] = (10, 8)
        second = await _build_after_expiry(svc)

        assert mocks.buckets.await_count == 2
        second_start = mocks.buckets.await_args.args[0]
        assert second_start == window_start(_MidnightDatetime.current)
        assert second_start != first_start
        assert second.aliases[0].history[-1].uptime == pytest.approx(0.8)
        assert second.aliases[0].history[-2].uptime == 1.0


@pytest.mark.anyio
async def test_duplicate_vm_targets_are_not_double_counted():
    today = _day_epoch(0)
    with _sources(
        registry={
            "core": [_entry("h1", "i1", "core")],
            "wind": [_entry("h2", "i2", "wind")],
        },
        live=[_sample("core", "i1"), _sample("wind", "i2")],
        intents=[_intent("core"), _intent("wind")],
        vms=[_vm("dup", ["core", "wind", "core"])],
        by_alias={
            "core": {today: (10, 10)},
            "wind": {today: (10, 0)},
        },
    ):
        svc = StatusSummaryService()
        summary = await svc.build()

        [vm] = summary.virtual_models
        # Deduplicated targets: (10+10) up / (10+10) ticks = 0.5.
        # Duplicating core would give (10+10+10) up / 30 ticks = 0.667.
        assert vm.history[-1].uptime == pytest.approx(0.5)


@pytest.mark.anyio
async def test_components_fallback_only_when_live_is_unreadable():
    today = _day_epoch(0)
    with _sources(
        components=["core"],
        live_error=RuntimeError("redis unavailable"),
        by_alias={"core": {today: (10, 10)}},
    ) as mocks:
        svc = StatusSummaryService()
        summary = await svc.build()

        assert mocks.components.await_count == 1
        assert mocks.buckets.await_count == 1
        [core] = summary.aliases
        assert core.alias == "core"
        assert core.availability == "unknown"
        assert core.history[-1].uptime == 1.0


@pytest.mark.anyio
async def test_virtual_model_signatures_are_decoded_once_for_all_models():
    """Each (epoch, signature) entry is parsed once, not once per VM."""
    today = _day_epoch(0)
    registry = {
        "core": [_entry("h1", "i1", "core")],
        "wind": [_entry("h2", "i2", "wind")],
    }
    live = [_sample("core", "i1"), _sample("wind", "i2")]
    vms = [
        _vm("team-chat", ["core", "wind"]),
        _vm("wind-only", ["wind"]),
        _vm("core-only", ["core"]),
    ]
    by_alias = {"core": {today: (10, 10)}, "wind": {today: (10, 4)}}

    with _sources(
        registry=registry,
        live=live,
        vms=vms,
        by_alias=by_alias,
    ):
        svc = StatusSummaryService()
        with patch(
            "app.services.status_summary.json.loads", wraps=json.loads
        ) as parsed:
            summary = await svc.build()

    assert len(summary.virtual_models) == 3
    history = next(
        value for key, (_, value) in svc._cache.items() if key[0] == "status_buckets"
    )
    assert parsed.call_count == len(history.signatures)


@pytest.mark.anyio
async def test_undecodable_signature_does_not_fail_the_build(caplog):
    """One malformed signature entry must not turn every build into a 500."""
    today = _day_epoch(0)
    registry = {"core": [_entry("h1", "i1", "core")]}
    live = [_sample("core", "i1")]
    intents = [_intent("core")]
    history = _status_buckets({"core": {today: (10, 10)}}, {})
    history.signatures[(today, "{broken")] = 3

    with (
        _sources(
            registry=registry,
            live=live,
            intents=intents,
            vms=[_vm("team-chat", ["core"])],
            status_buckets_effects=[history],
        ),
        caplog.at_level(logging.WARNING),
    ):
        summary = await StatusSummaryService().build()

    assert summary.virtual_models[0].history[-1].uptime == pytest.approx(1.0)
    assert "skipping undecodable history signature" in caplog.text
