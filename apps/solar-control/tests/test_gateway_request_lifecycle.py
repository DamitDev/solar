"""Gateway-side request lifecycle: identity capture, heartbeat, terminal delete.

The registry store is covered elsewhere; these tests pin the wiring at the single
choke point (``_update_active_registry`` / ``_broadcast_routing_event``), which is
what makes per-user counts and long-running visibility work end to end.
"""

import asyncio
from contextlib import ExitStack, asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config import Settings, settings
from app.gateway import OpenAIGateway, VirtualModelUnavailableError
from app.models import RegistryEntry, WSMessageType


def _start_payload() -> dict:
    return {
        "request_id": "r1",
        "model": "qwen-7b",
        "endpoint": "/v1/chat/completions",
        "client_ip": "10.0.0.1",
        "timestamp": "2026-12-07T10:00:00+00:00",
    }


@pytest.mark.anyio
async def test_request_start_stores_identity_and_arms_the_heartbeat():
    gateway = OpenAIGateway()
    create = AsyncMock()
    with (
        patch("app.gateway.routing_store.create_request", create),
        patch.object(OpenAIGateway, "_schedule_concurrency_emit", MagicMock()),
    ):
        await gateway._update_active_registry(
            WSMessageType.REQUEST_START,
            _start_payload(),
            endpoint_id="ep-1",
            api_key_id="k1",
            api_key_name="team-alpha",
        )

    create.assert_awaited_once()
    kwargs = create.await_args.kwargs
    # The endpoint record id (not the API path) is what the graph aggregates on.
    assert kwargs["endpoint_id"] == "ep-1"
    assert kwargs["api_key_id"] == "k1"
    assert kwargs["api_key_name"] == "team-alpha"
    assert kwargs["ttl"] == gateway._request_ttl_s()
    # The ceiling the heartbeat and the snapshot builder both honour.
    assert kwargs["deadline"]
    assert "r1" in gateway._request_heartbeats

    gateway._stop_request_heartbeat("r1")


@pytest.mark.anyio
async def test_a_routed_event_restamps_the_deadline_and_keeps_the_entry_live():
    """A virtual request walks several targets and each target clears its own
    attempts, so the static ceiling covers only one segment. Every routed event
    re-stamps the entry's deadline; without it a request that is still placing
    attempts is dropped the moment the first segment's ceiling passes."""
    from app.services.routing_snapshot_builder import _is_live

    gateway = OpenAIGateway()
    now = datetime.now(timezone.utc)
    entry = {
        "request_id": "r1",
        "model": "qwen-7b",
        "timestamp": now.isoformat(),
        "last_seen_at": now.isoformat(),
        "deadline": (now - timedelta(seconds=5)).isoformat(),
    }
    # The first segment's ceiling already passed: the entry is only kept if the
    # routed event below extends it.
    assert _is_live(entry, now, 60.0) is False

    async def update(request_id, **kwargs):
        entry.update({key: value for key, value in kwargs.items() if value is not None})
        return dict(entry)

    with (
        patch("app.gateway.routing_store.update_request", update),
        patch.object(OpenAIGateway, "_schedule_concurrency_emit", MagicMock()),
    ):
        await gateway._update_active_registry(
            WSMessageType.REQUEST_ROUTED,
            {
                "request_id": "r1",
                "host_id": "h1",
                "instance_id": "i1",
                "resolved_model": "qwen-7b",
                "attempt": 2,
            },
        )

    assert datetime.fromisoformat(entry["deadline"]) > now
    assert _is_live(entry, datetime.now(timezone.utc), 60.0) is True

    gateway._stop_request_heartbeat("r1")


@pytest.mark.anyio
async def test_a_routed_event_restarts_the_heartbeat_task():
    """The heartbeat task's own monotonic ceiling has to move with the Redis
    deadline, or a virtual request that keeps routing still dies at the first
    segment's ceiling inside the serving replica."""
    gateway = OpenAIGateway()
    original = asyncio.create_task(asyncio.sleep(60))
    gateway._request_heartbeats["r1"] = original

    with (
        patch("app.gateway.routing_store.update_request", AsyncMock()),
        patch.object(OpenAIGateway, "_schedule_concurrency_emit", MagicMock()),
    ):
        await gateway._update_active_registry(
            WSMessageType.REQUEST_REROUTE,
            {"request_id": "r1", "host_id": "h1", "instance_id": "i1"},
        )

    replacement = gateway._request_heartbeats["r1"]
    assert replacement is not original
    await asyncio.sleep(0)  # let the cancelled task's done-callback run
    assert original.cancelled()
    # The old task's done-callback must not pop the replacement by identity.
    assert gateway._request_heartbeats.get("r1") is replacement

    gateway._stop_request_heartbeat("r1")


@pytest.mark.anyio
async def test_terminal_event_deletes_the_entry_and_disarms_the_heartbeat():
    gateway = OpenAIGateway()
    task = asyncio.create_task(asyncio.sleep(60))
    gateway._request_heartbeats["r1"] = task
    delete = AsyncMock()
    with (
        patch("app.gateway.routing_store.delete_request", delete),
        patch.object(OpenAIGateway, "_schedule_concurrency_emit", MagicMock()),
    ):
        await gateway._update_active_registry(
            WSMessageType.REQUEST_SUCCESS, {"request_id": "r1"}
        )

    delete.assert_awaited_once_with("r1")
    assert "r1" not in gateway._request_heartbeats
    await asyncio.sleep(0)  # let the cancellation land
    assert task.cancelled()


@pytest.mark.anyio
async def test_heartbeat_loop_stops_once_the_entry_is_gone(monkeypatch):
    """A terminal delete on another replica ends the loop instead of resurrecting
    the entry: touch_request reports the key is gone."""
    monkeypatch.setattr(settings, "active_request_heartbeat_s", 0.01)
    gateway = OpenAIGateway()
    touch = AsyncMock(side_effect=[True, False])
    with patch("app.gateway.routing_store.touch_request", touch):
        await gateway._request_heartbeat_loop("r1")

    assert touch.await_count == 2


@pytest.mark.anyio
async def test_start_payload_carries_identity_to_live_clients():
    """A client that is already connected labels the request immediately instead
    of waiting for the next reconciliation snapshot."""
    gateway = OpenAIGateway()
    sent: dict[str, dict] = {}

    async def fake_broadcast(event: str, data: dict) -> None:
        sent[event] = data

    with (
        patch("app.gateway.routing_store.create_request", AsyncMock()),
        patch.object(OpenAIGateway, "_schedule_concurrency_emit", MagicMock()),
        patch(
            "app.database.logs.gateway_logger.log_event", AsyncMock(return_value=None)
        ),
        patch(
            "app.socketio_app.webui_handlers.broadcast_to_webui",
            side_effect=fake_broadcast,
        ),
    ):
        await gateway._broadcast_routing_event(
            {"type": WSMessageType.REQUEST_START, "data": _start_payload()},
            endpoint_id="ep-1",
            api_key_id="k1",
            api_key_name="team-alpha",
        )

    assert sent["request_start"]["api_key_id"] == "k1"
    assert sent["request_start"]["api_key_name"] == "team-alpha"
    assert sent["request_start"]["endpoint_id"] == "ep-1"

    gateway._stop_request_heartbeat("r1")


@pytest.mark.anyio
async def test_management_traffic_leaves_the_identity_unset():
    gateway = OpenAIGateway()
    create = AsyncMock()
    with (
        patch("app.gateway.routing_store.create_request", create),
        patch.object(OpenAIGateway, "_schedule_concurrency_emit", MagicMock()),
    ):
        await gateway._update_active_registry(
            WSMessageType.REQUEST_START, _start_payload()
        )

    assert create.await_args.kwargs["api_key_id"] is None
    assert create.await_args.kwargs["api_key_name"] is None
    gateway._stop_request_heartbeat("r1")


def test_registry_ttl_has_three_beats_of_slack(monkeypatch):
    monkeypatch.setattr(settings, "active_request_heartbeat_s", 30.0)
    monkeypatch.setattr(settings, "active_request_stale_after_s", 60.0)
    assert OpenAIGateway()._request_ttl_s() == 90

    # A tiny heartbeat never yields a TTL so short that a slow beat drops a
    # live request; the stale window is narrowed with it so this pins the floor.
    monkeypatch.setattr(settings, "active_request_heartbeat_s", 1.0)
    monkeypatch.setattr(settings, "active_request_stale_after_s", 2.0)
    assert OpenAIGateway()._request_ttl_s() == 30


@pytest.mark.anyio
async def test_abandoned_request_deletes_the_entry_and_reports_once():
    gateway = OpenAIGateway()
    delete = AsyncMock()
    emit = AsyncMock()
    with (
        patch(
            "app.gateway.routing_store.get_request",
            AsyncMock(
                return_value={
                    "request_id": "r1",
                    "timestamp": _start_payload()["timestamp"],
                }
            ),
        ),
        patch("app.gateway.routing_store.delete_request", delete),
        patch.object(OpenAIGateway, "_emit_error", emit),
    ):
        await gateway._finish_abandoned_request(
            "r1", "qwen-7b", "ep-1", reason="Client disconnected"
        )

    delete.assert_awaited_once_with("r1")
    emit.assert_awaited_once()


@pytest.mark.anyio
async def test_abandoned_request_tolerates_a_naive_registry_timestamp():
    """A registry stamp without an offset (seeded entry, mixed-version write) must
    not break the duration arithmetic: the entry is already deleted by then, so a
    TypeError here kills the spawned cleanup and the /gateway row is never sent.
    """
    gateway = OpenAIGateway()
    emit = AsyncMock()
    with (
        patch(
            "app.gateway.routing_store.get_request",
            AsyncMock(
                return_value={
                    "request_id": "r1",
                    # No offset: naive, exactly what the snapshot's _is_live
                    # normalises before it does the same subtraction.
                    "timestamp": "2026-12-07T10:00:00",
                }
            ),
        ),
        patch("app.gateway.routing_store.delete_request", AsyncMock(return_value=1)),
        patch.object(OpenAIGateway, "_emit_error", emit),
    ):
        await gateway._finish_abandoned_request(
            "r1", "qwen-7b", "ep-1", reason="Client disconnected"
        )

    emit.assert_awaited_once()
    emitted = emit.await_args
    assert emitted is not None
    duration = emitted.args[3]
    assert isinstance(duration, float)
    assert duration >= 0


@pytest.mark.anyio
async def test_abandoned_request_is_a_no_op_when_the_terminal_event_landed():
    """A path that emits and then re-raises must not produce a second error."""
    gateway = OpenAIGateway()
    delete = AsyncMock()
    emit = AsyncMock()
    with (
        patch("app.gateway.routing_store.get_request", AsyncMock(return_value=None)),
        patch("app.gateway.routing_store.delete_request", delete),
        patch.object(OpenAIGateway, "_emit_error", emit),
    ):
        await gateway._finish_abandoned_request(
            "r1", "qwen-7b", "ep-1", reason="Client disconnected"
        )

    delete.assert_not_awaited()
    emit.assert_not_awaited()


@pytest.mark.anyio
async def test_stream_failure_before_placement_cleans_up_the_entry():
    """`stream_request` used to raise before placement and leave the registry
    entry (plus its heartbeat) behind forever."""
    gateway = OpenAIGateway()
    schedule = MagicMock()
    with (
        patch.object(OpenAIGateway, "_ensure_session", AsyncMock()),
        patch.object(OpenAIGateway, "_broadcast_routing_event", AsyncMock()),
        patch.object(
            OpenAIGateway,
            "_resolve_virtual",
            AsyncMock(return_value=(None, {"qwen-7b": "no satisfying instance"}, None)),
        ),
        patch.object(OpenAIGateway, "_schedule_abandoned_request", schedule),
    ):
        gateway.session = object()  # type: ignore[assignment]
        stream = gateway.stream_request("virtual-x", "/v1/chat/completions", {})
        with pytest.raises(VirtualModelUnavailableError):
            await stream.__anext__()

    schedule.assert_called_once()
    assert "no available target" in schedule.call_args.kwargs["reason"]


@pytest.mark.anyio
async def test_cancelled_stream_cleans_up_the_entry():
    """A client that disconnects mid-stream cancels the task; the cleanup has to
    be scheduled because every inline await would re-raise."""
    gateway = OpenAIGateway()
    schedule = MagicMock()

    class _BlockingPost:
        async def __aenter__(self):
            await asyncio.Event().wait()  # never completes; cancellation lands here

        async def __aexit__(self, *exc):  # pragma: no cover - not reached
            return False

    fake_session = SimpleNamespace(post=lambda *a, **k: _BlockingPost())

    @asynccontextmanager
    async def _ctx(*_a, **_k):
        yield

    instance = SimpleNamespace(
        host_id="h1",
        instance_id="i1",
        model_alias="qwen-7b",
        served_model_name="qwen-7b",
        url="http://up",
        api_key="k",
    )
    with (
        patch.object(OpenAIGateway, "_ensure_session", AsyncMock()),
        patch.object(OpenAIGateway, "_broadcast_routing_event", AsyncMock()),
        patch.object(
            OpenAIGateway,
            "_resolve_virtual",
            AsyncMock(return_value=(None, None, None)),
        ),
        patch.object(
            OpenAIGateway, "_find_instance_or_retry", AsyncMock(return_value=instance)
        ),
        patch.object(OpenAIGateway, "_routing_context", _ctx),
        patch.object(OpenAIGateway, "_schedule_abandoned_request", schedule),
        patch("app.gateway.host_db.get_host", AsyncMock(return_value=None)),
    ):
        gateway.session = fake_session  # type: ignore[assignment]
        stream = gateway.stream_request("qwen-7b", "/v1/chat/completions", {})
        task = asyncio.create_task(stream.__anext__())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    schedule.assert_called_once()
    assert schedule.call_args.kwargs["reason"] == "Client disconnected"


@pytest.mark.anyio
async def test_heartbeat_drops_the_entry_at_its_ceiling(monkeypatch):
    """When the terminal event never arrives, every touch succeeds — the ceiling
    is what stops the entry (and this task) from living on."""
    monkeypatch.setattr(settings, "active_request_heartbeat_s", 0.01)
    monkeypatch.setattr(settings, "active_request_max_age_s", 0.05)
    gateway = OpenAIGateway()
    touch = AsyncMock(return_value=True)
    delete = AsyncMock()
    with (
        patch("app.gateway.routing_store.touch_request", touch),
        patch("app.gateway.routing_store.delete_request", delete),
    ):
        await asyncio.wait_for(gateway._request_heartbeat_loop("r1"), timeout=2)

    delete.assert_awaited_once_with("r1")
    assert touch.await_count == 0


def test_liveness_invariant_rejects_a_stale_window_below_two_beats():
    too_tight = Settings(
        active_request_heartbeat_s=40.0,
        active_request_stale_after_s=60.0,
        active_request_max_age_s=2100.0,
    )
    assert "2 x ACTIVE_REQUEST_HEARTBEAT_S" in (
        too_tight.liveness_invariant_error() or ""
    )

    ceiling_too_low = Settings(
        active_request_heartbeat_s=20.0,
        active_request_stale_after_s=60.0,
        active_request_max_age_s=30.0,
    )
    assert "MAX_AGE_S" in (ceiling_too_low.liveness_invariant_error() or "")

    ceiling_below_route_timeout = Settings(
        active_request_heartbeat_s=20.0,
        active_request_stale_after_s=60.0,
        active_request_max_age_s=1200.0,
    )
    assert "ROUTE_TOTAL_TIMEOUT_S" in (
        ceiling_below_route_timeout.liveness_invariant_error() or ""
    )

    healthy = Settings(
        active_request_heartbeat_s=20.0,
        active_request_stale_after_s=60.0,
        active_request_max_age_s=2100.0,
    )
    assert healthy.liveness_invariant_error() is None


def test_liveness_invariant_default_covers_one_route_segment():
    """The static ceiling covers one segment only: the longest single route
    timeout plus margin. A request that keeps routing (new attempt, new virtual
    target) re-stamps its deadline on every routed/reroute, so the bound is not
    multiplied by ROUTE_MAX_ATTEMPTS or by the target count."""
    default = Settings()
    longest = max(default.route_total_timeout_s, default.audio_route_total_timeout_s)
    assert default.active_request_max_age_s == 2100.0
    assert default.active_request_max_age_s > longest
    assert default.liveness_invariant_error() is None


def test_liveness_invariant_rejects_a_ceiling_below_the_longest_route_timeout():
    """A ceiling below one full audio attempt would reap a live transcription;
    one second above it is accepted. Attempts and virtual targets are covered by
    the routed/reroute re-stamp, not by this static check."""
    below = Settings(
        route_total_timeout_s=600.0,
        audio_route_total_timeout_s=1860.0,
        active_request_heartbeat_s=20.0,
        active_request_stale_after_s=60.0,
        active_request_max_age_s=1859.0,
    )
    error = below.liveness_invariant_error() or ""
    assert "longest route timeout" in error
    assert "ROUTE_MAX_ATTEMPTS" not in error

    above = Settings(
        route_total_timeout_s=600.0,
        audio_route_total_timeout_s=1860.0,
        active_request_heartbeat_s=20.0,
        active_request_stale_after_s=60.0,
        active_request_max_age_s=1861.0,
    )
    assert above.liveness_invariant_error() is None


def test_liveness_invariant_rejects_a_non_positive_instance_state_window():
    """The routing view owns no freshness constant: it ages instance states
    with the window this control plane advertises, and sizes its own clock from
    a fraction of it. A window of zero (or less) means nothing can ever be
    current, and the client's clock collapses into a continuous re-render -- so
    it is a startup error rather than a quietly broken view."""
    zero = Settings(instance_state_stale_after_s=0.0)
    error = zero.liveness_invariant_error() or ""
    assert "INSTANCE_STATE_STALE_AFTER_S" in error

    negative = Settings(instance_state_stale_after_s=-1.0)
    assert "INSTANCE_STATE_STALE_AFTER_S" in (negative.liveness_invariant_error() or "")

    # Any positive window is legal; the client floors its own tick.
    assert Settings(instance_state_stale_after_s=0.5).liveness_invariant_error() is None


@pytest.mark.anyio
async def test_cancellation_before_placement_cleans_up_the_entry():
    """The window between the start broadcast and the first placement step: the
    entry exists and its heartbeat is beating, so a cancellation there used to
    leave a phantom that only the 35-minute ceiling would reap."""
    gateway = OpenAIGateway()
    schedule = MagicMock()

    async def _fake_broadcast(self, event, **_kwargs):
        if event["type"] == WSMessageType.REQUEST_START:
            # The real path starts the heartbeat right after create_request; a
            # finished task is enough for the guard under test.
            task = asyncio.get_running_loop().create_task(asyncio.sleep(0))
            self._request_heartbeats[event["data"]["request_id"]] = task

    with (
        patch.object(OpenAIGateway, "_broadcast_routing_event", _fake_broadcast),
        patch.object(
            OpenAIGateway,
            "_ensure_session",
            AsyncMock(side_effect=asyncio.CancelledError),
        ),
        patch.object(OpenAIGateway, "_schedule_abandoned_request", schedule),
        pytest.raises(asyncio.CancelledError),
    ):
        await gateway.route_request("qwen-7b", "/v1/chat/completions", {})

    schedule.assert_called_once()
    assert schedule.call_args.kwargs["reason"] == "Client disconnected"


@pytest.mark.anyio
@pytest.mark.parametrize("streaming", [False, True], ids=["route", "stream"])
async def test_cancellation_during_the_start_broadcast_cleans_up_the_entry(streaming):
    """The start broadcast itself creates the registry entry and arms its
    heartbeat, so a cancel *inside* it is the earliest window where a phantom
    can appear. The broadcast must sit inside the lifecycle ``try``: otherwise
    no ``finally`` runs, the heartbeat keeps touching the entry and only the
    35-minute ceiling reaps it.
    """
    gateway = OpenAIGateway()
    created: list[str] = []
    deleted: list[str] = []

    async def create_request(request_id, **_kwargs):
        created.append(request_id)

    async def cancel_on_broadcast(event, _data):
        # The registry entry and its heartbeat exist by now; the client goes
        # away while the start event is still being fanned out.
        if event == WSMessageType.REQUEST_START:
            raise asyncio.CancelledError

    async def read_entry(request_id):
        return {"request_id": request_id, "timestamp": _start_payload()["timestamp"]}

    async def delete_entry(request_id):
        # Only the first delete of an id removes the key, like Redis DEL.
        claimed = request_id not in deleted
        deleted.append(request_id)
        return 1 if claimed else 0

    with (
        patch(
            "app.socketio_app.webui_handlers.broadcast_to_webui", cancel_on_broadcast
        ),
        patch(
            "app.database.logs.gateway_logger.log_event", AsyncMock(return_value=None)
        ),
        patch("app.gateway.routing_store.create_request", create_request),
        patch("app.gateway.routing_store.get_request", read_entry),
        patch("app.gateway.routing_store.delete_request", delete_entry),
        patch.object(OpenAIGateway, "_schedule_concurrency_emit", MagicMock()),
        patch.object(OpenAIGateway, "_ensure_session", AsyncMock(return_value=None)),
    ):
        gateway.session = object()  # type: ignore[assignment]
        with pytest.raises(asyncio.CancelledError):
            if streaming:
                stream = gateway.stream_request("qwen-7b", "/v1/chat/completions", {})
                await stream.__anext__()
            else:
                await gateway.route_request("qwen-7b", "/v1/chat/completions", {})
        # Let the spawned cleanup run while the store patches are still active.
        for _ in range(20):
            await asyncio.sleep(0)

    assert created, "the start broadcast must have created the registry entry"
    assert gateway._request_heartbeats == {}
    # The scheduled cleanup claimed the entry and removed it: its delete is the
    # first one for this request.
    assert deleted and deleted[0] == created[0]


@pytest.mark.anyio
@pytest.mark.parametrize("streaming", [False, True], ids=["route", "stream"])
async def test_cancellation_during_virtual_resolution_reports_a_client_disconnect(
    streaming,
):
    """``_resolve_virtual`` runs before placement: a cancel there is the client
    going away, exactly like one before or during placement, and /gateway must
    not read `CancelledError: `."""
    gateway = OpenAIGateway()
    schedule = MagicMock()

    async def _fake_broadcast(self, event, **_kwargs):
        if event["type"] == WSMessageType.REQUEST_START:
            task = asyncio.get_running_loop().create_task(asyncio.sleep(0))
            self._request_heartbeats[event["data"]["request_id"]] = task

    with (
        patch.object(OpenAIGateway, "_broadcast_routing_event", _fake_broadcast),
        patch.object(OpenAIGateway, "_ensure_session", AsyncMock(return_value=None)),
        patch.object(
            OpenAIGateway,
            "_resolve_virtual",
            AsyncMock(side_effect=asyncio.CancelledError),
        ),
        patch.object(OpenAIGateway, "_schedule_abandoned_request", schedule),
        pytest.raises(asyncio.CancelledError),
    ):
        gateway.session = object()  # type: ignore[assignment]
        if streaming:
            stream = gateway.stream_request("qwen-7b", "/v1/chat/completions", {})
            await stream.__anext__()
        else:
            await gateway.route_request("qwen-7b", "/v1/chat/completions", {})

    reasons = [call.kwargs["reason"] for call in schedule.call_args_list]
    assert reasons
    assert set(reasons) == {"Client disconnected"}


@pytest.mark.anyio
async def test_cancellation_during_route_placement_reports_a_client_disconnect():
    """A cancel inside placement is the client going away, exactly like one
    before placement: the cleanup must say so, not `CancelledError: `."""
    gateway = OpenAIGateway()
    schedule = MagicMock()

    async def _fake_broadcast(self, event, **_kwargs):
        if event["type"] == WSMessageType.REQUEST_START:
            task = asyncio.get_running_loop().create_task(asyncio.sleep(0))
            self._request_heartbeats[event["data"]["request_id"]] = task

    with (
        patch.object(OpenAIGateway, "_broadcast_routing_event", _fake_broadcast),
        patch.object(OpenAIGateway, "_ensure_session", AsyncMock(return_value=None)),
        patch.object(
            OpenAIGateway,
            "_resolve_virtual",
            AsyncMock(return_value=(None, None, None)),
        ),
        patch.object(
            OpenAIGateway,
            "_find_instance_or_retry",
            AsyncMock(side_effect=asyncio.CancelledError),
        ),
        patch.object(OpenAIGateway, "_schedule_abandoned_request", schedule),
        pytest.raises(asyncio.CancelledError),
    ):
        gateway.session = object()  # type: ignore[assignment]
        await gateway.route_request("qwen-7b", "/v1/chat/completions", {})

    reasons = [call.kwargs["reason"] for call in schedule.call_args_list]
    assert reasons
    assert set(reasons) == {"Client disconnected"}


@pytest.mark.anyio
async def test_cancellation_during_stream_placement_reports_a_client_disconnect():
    """The streaming placement handler has the same rule: a cancel there is the
    client disconnecting, not a named server fault."""
    gateway = OpenAIGateway()
    schedule = MagicMock()

    async def _fake_broadcast(self, event, **_kwargs):
        if event["type"] == WSMessageType.REQUEST_START:
            task = asyncio.get_running_loop().create_task(asyncio.sleep(0))
            self._request_heartbeats[event["data"]["request_id"]] = task

    with (
        patch.object(OpenAIGateway, "_broadcast_routing_event", _fake_broadcast),
        patch.object(OpenAIGateway, "_ensure_session", AsyncMock(return_value=None)),
        patch.object(
            OpenAIGateway,
            "_resolve_virtual",
            AsyncMock(return_value=(None, None, None)),
        ),
        patch.object(
            OpenAIGateway,
            "_find_instance_or_retry",
            AsyncMock(side_effect=asyncio.CancelledError),
        ),
        patch.object(OpenAIGateway, "_schedule_abandoned_request", schedule),
        pytest.raises(asyncio.CancelledError),
    ):
        gateway.session = object()  # type: ignore[assignment]
        stream = gateway.stream_request("qwen-7b", "/v1/chat/completions", {})
        await stream.__anext__()

    reasons = [call.kwargs["reason"] for call in schedule.call_args_list]
    assert reasons
    assert set(reasons) == {"Client disconnected"}


@pytest.mark.anyio
async def test_racing_abandoned_cleanups_report_once():
    """Both cleanups may read the entry before either deletes it. The delete is
    the atomic claim, so exactly one wins and /gateway gets one error row."""
    gateway = OpenAIGateway()
    emit = AsyncMock()
    delete = AsyncMock(side_effect=[1, 0])

    async def read_entry(request_id):
        # Yield so the sibling cleanup also reads before either deletes.
        await asyncio.sleep(0)
        return {
            "request_id": request_id,
            "timestamp": _start_payload()["timestamp"],
        }

    with (
        patch("app.gateway.routing_store.get_request", read_entry),
        patch("app.gateway.routing_store.delete_request", delete),
        patch.object(OpenAIGateway, "_emit_error", emit),
    ):
        await asyncio.gather(
            gateway._finish_abandoned_request(
                "r1", "qwen-7b", "ep-1", reason="Client disconnected"
            ),
            gateway._finish_abandoned_request(
                "r1",
                "qwen-7b",
                "ep-1",
                reason="Request ended without a terminal event",
            ),
        )

    assert delete.await_count == 2
    emit.assert_awaited_once()


class _StreamingUpstream:
    """A fake aiohttp session whose 200 body relays one SSE event.

    ``block`` keeps the event unterminated and the body open instead of
    finishing it, which is where a real client disconnect lands: the relay is
    still reading the upstream, so nothing has been yielded yet.
    """

    def __init__(self, *, block: bool = False) -> None:
        self.block = block
        self.posts = 0

    def post(self, *_args, **_kwargs):
        upstream = self

        class _Response:
            status = 200

            async def text(self) -> str:
                return ""

            @property
            def content(self):
                async def gen():
                    yield b'data: {"choices": []}\n'
                    if upstream.block:
                        await asyncio.Event().wait()
                    yield b"\n"

                return gen()

        class _Post:
            async def __aenter__(self):
                upstream.posts += 1
                return _Response()

            async def __aexit__(self, *exc):
                return False

        return _Post()


@asynccontextmanager
async def _no_routing_context(*_a, **_k):
    yield


@contextmanager
def _stream_gateway(upstream: _StreamingUpstream):
    """Patch `stream_request` down to the streaming relay of a fake upstream."""
    gateway = OpenAIGateway()
    instance = RegistryEntry(
        host_id="h1",
        instance_id="i1",
        url="http://up",
        api_key="k",
        model_alias="qwen-7b",
    )

    async def _fake_broadcast(self, event, **_kwargs):
        if event["type"] == WSMessageType.REQUEST_START:
            # The real path starts the heartbeat right after create_request; a
            # long sleep is enough for the membership guard under test.
            task = asyncio.get_running_loop().create_task(asyncio.sleep(60))
            self._request_heartbeats[event["data"]["request_id"]] = task

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(OpenAIGateway, "_broadcast_routing_event", _fake_broadcast)
        )
        stack.enter_context(patch.object(OpenAIGateway, "_ensure_session", AsyncMock()))
        stack.enter_context(
            patch.object(
                OpenAIGateway,
                "_resolve_virtual",
                AsyncMock(return_value=(None, None, None)),
            )
        )
        stack.enter_context(
            patch.object(
                OpenAIGateway,
                "_find_instance_or_retry",
                AsyncMock(return_value=instance),
            )
        )
        stack.enter_context(
            patch.object(OpenAIGateway, "_routing_context", _no_routing_context)
        )
        stack.enter_context(
            patch.object(OpenAIGateway, "_fill_usage_gaps", AsyncMock(return_value={}))
        )
        stack.enter_context(
            patch("app.gateway.host_db.get_host", AsyncMock(return_value=None))
        )
        stack.enter_context(patch("app.gateway.health_store.mark_healthy", AsyncMock()))
        gateway.session = upstream  # type: ignore[assignment]
        yield gateway, instance


@pytest.mark.anyio
async def test_completed_stream_disconnect_reports_nothing():
    """A stream that delivered its whole body must not get an error row.

    The relay finishes the body, then the client goes away before the success
    event lands: the streaming handler schedules a silent cleanup
    (``reason=None``) and the enclosing ``finally`` schedules a second one with
    "Client disconnected" while the first spawned task has not run yet (the
    heartbeat is still registered). Both used to race for the registry delete,
    so the loud one could win and write a spurious /gateway row for a request
    that had already completed.
    """
    emit = AsyncMock()
    reads: list[str] = []
    deletes: list[str] = []

    async def read_entry(request_id):
        reads.append(request_id)
        if len(reads) == 1:
            # Give a sibling cleanup the chance to read the same entry before
            # this one deletes it, so the ordering is not the thing under test.
            for _ in range(5):
                await asyncio.sleep(0)
        return {"request_id": request_id, "timestamp": _start_payload()["timestamp"]}

    async def delete_entry(request_id):
        deletes.append(request_id)
        return 1 if len(deletes) == 1 else 0

    with (
        _stream_gateway(_StreamingUpstream()) as (gateway, _instance),
        patch.object(
            OpenAIGateway,
            "_emit_success",
            AsyncMock(side_effect=asyncio.CancelledError),
        ),
        patch.object(OpenAIGateway, "_emit_error", emit),
        patch("app.gateway.routing_store.get_request", read_entry),
        patch("app.gateway.routing_store.delete_request", delete_entry),
    ):
        stream = gateway.stream_request("qwen-7b", "/v1/chat/completions", {})
        with pytest.raises(asyncio.CancelledError):
            async for _ in stream:
                pass
        for _ in range(20):
            await asyncio.sleep(0)

    for task in list(gateway._request_heartbeats.values()):
        task.cancel()

    # One cleanup owns the request: the first (silent) schedule.
    assert len(deletes) == 1
    assert reads == deletes
    emit.assert_not_awaited()


@pytest.mark.anyio
async def test_mid_stream_disconnect_still_reports_the_client_gone():
    """A client that leaves mid-stream must still produce exactly one row."""
    emit = AsyncMock()
    deletes: list[str] = []

    async def read_entry(request_id):
        await asyncio.sleep(0)
        return {"request_id": request_id, "timestamp": _start_payload()["timestamp"]}

    async def delete_entry(request_id):
        deletes.append(request_id)
        return 1 if len(deletes) == 1 else 0

    with (
        _stream_gateway(_StreamingUpstream(block=True)) as (gateway, _instance),
        patch.object(OpenAIGateway, "_emit_error", emit),
        patch("app.gateway.routing_store.get_request", read_entry),
        patch("app.gateway.routing_store.delete_request", delete_entry),
    ):
        stream = gateway.stream_request("qwen-7b", "/v1/chat/completions", {})
        task = asyncio.create_task(stream.__anext__())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        for _ in range(20):
            await asyncio.sleep(0)

    for task in list(gateway._request_heartbeats.values()):
        task.cancel()

    assert len(deletes) == 1
    emit.assert_awaited_once()
    assert emit.await_args is not None
    assert emit.await_args.args[2] == "Client disconnected"


def _participants(*rooms):
    """A Socket.IO manager stand-in that yields the given accepted rooms."""
    accepted = set(rooms)

    def get_participants(namespace, room):
        return iter([("sid-1", "eio-1")] if room in accepted else [])

    return SimpleNamespace(get_participants=get_participants)


@pytest.mark.anyio
async def test_stream_upstream_rejection_is_reported_once():
    """The streaming non-200 branch emits its own terminal row; the attempt
    loop's catch-all must not report the same upstream failure a second time
    (two rows for one request on /gateway)."""
    gateway = OpenAIGateway()
    emit = AsyncMock()

    class _Response:
        status = 400

        def __init__(self) -> None:
            self.headers = {"Content-Type": "application/json"}

        async def text(self) -> str:
            return '{"error": {"message": "bad request"}}'

    class _Post:
        async def __aenter__(self):
            return _Response()

        async def __aexit__(self, *exc):
            return False

    fake_session = SimpleNamespace(post=lambda *a, **k: _Post())
    instance = RegistryEntry(
        host_id="h1",
        instance_id="i1",
        url="http://up",
        api_key="k",
        model_alias="qwen-7b",
    )

    @asynccontextmanager
    async def _ctx(*_a, **_k):
        yield

    with (
        patch.object(OpenAIGateway, "_ensure_session", AsyncMock()),
        patch.object(OpenAIGateway, "_broadcast_routing_event", AsyncMock()),
        patch.object(
            OpenAIGateway,
            "_resolve_virtual",
            AsyncMock(return_value=(None, None, None)),
        ),
        patch.object(
            OpenAIGateway, "_find_instance_or_retry", AsyncMock(return_value=instance)
        ),
        patch.object(OpenAIGateway, "_routing_context", _ctx),
        patch.object(OpenAIGateway, "_emit_error", emit),
        patch("app.gateway.host_db.get_host", AsyncMock(return_value=None)),
        pytest.raises(ValueError),
    ):
        gateway.session = fake_session  # type: ignore[assignment]
        stream = gateway.stream_request("qwen-7b", "/v1/chat/completions", {})
        async for _ in stream:  # pragma: no cover - no body on a 400
            pass

    emit.assert_awaited_once()


@pytest.mark.anyio
async def test_concurrency_emit_scans_and_broadcasts_without_local_participants(
    monkeypatch,
):
    """A request handled by a replica with no browser on it must still push.

    `get_participants` only reports the clients connected to this replica, while
    the Redis manager fans the emit out to every replica: API traffic and the
    browser can land on different pods, so a local-only gate starves viewers
    attached elsewhere until the next snapshot tick.
    """
    from app.socketio_app import webui_handlers

    monkeypatch.setattr(settings, "routing_concurrency_debounce_ms", 0)
    gateway = OpenAIGateway()
    listing = AsyncMock(return_value=[])
    broadcast = AsyncMock()
    with (
        patch("app.gateway.routing_store.list_requests", listing),
        patch.object(webui_handlers.sio, "manager", _participants()),
        patch.object(webui_handlers, "broadcast_routing_concurrency", broadcast),
    ):
        await gateway._emit_concurrency_soon()

    listing.assert_awaited_once()
    broadcast.assert_awaited_once()


@pytest.mark.anyio
async def test_concurrency_emit_still_reaches_a_connected_client(monkeypatch):
    from app.socketio_app import webui_handlers

    monkeypatch.setattr(settings, "routing_concurrency_debounce_ms", 0)
    gateway = OpenAIGateway()
    listing = AsyncMock(return_value=[])
    broadcast = AsyncMock()
    with (
        patch("app.gateway.routing_store.list_requests", listing),
        patch.object(webui_handlers.sio, "manager", _participants(None)),
        patch.object(webui_handlers, "broadcast_routing_concurrency", broadcast),
    ):
        await gateway._emit_concurrency_soon()

    listing.assert_awaited_once()
    broadcast.assert_awaited_once()


@pytest.mark.anyio
async def test_concurrency_emit_rescans_when_a_change_lands_past_the_scan(
    monkeypatch,
):
    """A change that lands once the emit has scanned must still reach the client.

    ``_schedule_concurrency_emit`` coalesces a burst into one task, but a
    registry change arriving while that task is already past ``list_requests``
    used to be dropped outright: the task is not ``done()`` yet, so nothing
    re-scanned and the last ``name xN`` badge on /routing stayed stale until the
    next request event or the 15 s snapshot. The change has to leave a dirty
    mark that runs exactly one follow-up scan.
    """
    from app.socketio_app import webui_handlers

    monkeypatch.setattr(settings, "routing_concurrency_debounce_ms", 0)
    gateway = OpenAIGateway()
    listing = AsyncMock(return_value=[])
    scanned = asyncio.Event()
    release = asyncio.Event()
    broadcasts: list[dict] = []

    async def broadcast(payload):
        broadcasts.append(payload)
        if len(broadcasts) == 1:
            # The first emit has its counts; hold it here so the terminal
            # change below provably lands after the scan, not before it.
            scanned.set()
            await release.wait()

    with (
        patch("app.gateway.routing_store.list_requests", listing),
        patch.object(webui_handlers, "broadcast_routing_concurrency", broadcast),
    ):
        gateway._schedule_concurrency_emit()
        first = gateway._concurrency_task
        assert first is not None
        await asyncio.wait_for(scanned.wait(), 1)
        assert not first.done()

        # A terminal event deletes its entry now and asks for an emit; the
        # running task has already read the registry, so this is a lost update
        # unless it is remembered. A second event in the same window must
        # coalesce into the same single follow-up, not queue one each.
        gateway._schedule_concurrency_emit()
        gateway._schedule_concurrency_emit()
        release.set()
        await asyncio.wait_for(first, 1)

        for _ in range(100):
            if listing.await_count >= 2:
                break
            await asyncio.sleep(0.001)
        # Settle: an unwanted second re-run would land in here.
        await asyncio.sleep(0.02)

    assert listing.await_count == 2
    assert len(broadcasts) == 2
