"""Tests for :mod:`app.services.routing_snapshot_builder`.

Patches the store/db namespaces the builder imports directly and verifies the
composed payload shape, the server-computed tallies, and the field contract the
WebUI consumers code against.
"""

import json
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest

from app.config import settings
from app.database.endpoints import ApiEndpoint
from app.models import Host, HostStatus
from app.models.routing_snapshot import SCHEMA_VERSION
from app.services.routing_snapshot_builder import build_routing_snapshot


def _host(*, host_id: str = "host-1", name: str = "host-one", **kw) -> Host:
    defaults = {
        "url": f"http://{host_id}:8000",
        "api_key": "key",
        "status": HostStatus.ONLINE,
        "last_seen": datetime(2026, 9, 2, 10, 0, tzinfo=timezone.utc),
        "gpu_type": "H100",
    }
    defaults.update(kw)
    return Host(id=host_id, name=name, **defaults)


def _istate_entry(
    *,
    host_id: str = "host-1",
    instance_id: str = "inst-1",
    data: dict | None = None,
    timestamp: str | None = None,
) -> dict:
    return {
        "host_id": host_id,
        "host_name": "host-one",
        "instance_id": instance_id,
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "data": data or {"load": 0.6},
    }


def _active_request(
    *,
    request_id: str = "req-1",
    host_id: str | None = "host-1",
    instance_id: str | None = "inst-1",
    model: str | None = "qwen-7b",
    resolved_model: str | None = None,
    endpoint: str | None = "ep-1",
    endpoint_id: str | None = None,
    api_key_id: str | None = None,
    api_key_name: str | None = None,
    last_seen_at: str | None = None,
    deadline: str | None = None,
) -> dict:
    return {
        "deadline": deadline,
        "request_id": request_id,
        "model": model,
        "resolved_model": resolved_model or model,
        "endpoint": endpoint,
        "endpoint_id": endpoint_id if endpoint_id is not None else endpoint,
        "host_id": host_id,
        "host_name": "host-one" if host_id else None,
        "instance_id": instance_id,
        "attempt": 1,
        "timestamp": "2026-09-02T10:00:01+00:00",
        "api_key_id": api_key_id,
        "api_key_name": api_key_name,
        "last_seen_at": last_seen_at,
    }


_cm = pytest.mark.anyio


@_cm
async def test_empty_snapshot_shapes():
    with _patched():
        snap = await build_routing_snapshot()

    assert snap.schema_version == SCHEMA_VERSION
    assert snap.generated_at
    assert snap.hosts == []
    assert snap.instance_states == []
    assert snap.active_requests == []
    assert snap.endpoints == []
    assert snap.pending_hosts == []
    assert snap.aggregates.by_instance == {}
    assert snap.aggregates.queued == 0
    assert snap.aggregates.processing == 0
    assert snap.aggregates.errored == 0


@_cm
async def test_generated_at_is_stamped_before_the_data_reads():
    """The client tells a raced delta apart by this stamp.

    A stamp taken at the end of the build claims coverage of a registry read it
    never saw: a ``request_start`` applied while the build ran would be wiped by
    the older payload. Stamped first, "newer than generated_at" means "not
    covered by this snapshot", which is what the WebUI keeps a request on.
    """
    read_at: list[datetime] = []

    async def _list_requests():
        read_at.append(datetime.now(timezone.utc))
        return []

    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            side_effect=_list_requests
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert read_at, "the builder must read the request registry"
    assert datetime.fromisoformat(snap.generated_at) <= read_at[0]


@_cm
async def test_hosts_compiled_with_status_drain_and_health():
    h = _host(host_id="host-1", name="box-a")
    overrides = {
        "app.services.routing_snapshot_builder.host_db.get_all_hosts": AsyncMock(
            return_value=[h]
        ),
        "app.services.routing_snapshot_builder.host_store.get_connected_host_ids": AsyncMock(
            return_value=["host-1"]
        ),
        "app.services.routing_snapshot_builder.host_store.get_host_instances": AsyncMock(
            return_value=[{"id": "inst-1", "alias": "a"}]
        ),
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert len(snap.hosts) == 1
    host = snap.hosts[0]
    assert host.host_id == "host-1"
    assert host.name == "box-a"
    assert host.status == "online"
    assert host.connected is True
    assert host.gpu_type == "H100"
    assert host.instances == [{"id": "inst-1", "alias": "a"}]


@_cm
async def test_instance_states_carry_data_and_timestamp():
    overrides = {
        "app.services.routing_snapshot_builder.instance_states_store.get_all": AsyncMock(
            return_value=[_istate_entry(host_id="host-1", instance_id="inst-1")]
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert len(snap.instance_states) == 1
    state = snap.instance_states[0]
    assert state.host_id == "host-1"
    assert state.instance_id == "inst-1"
    assert state.data["load"] == 0.6


@_cm
async def test_stale_instance_states_are_not_served():
    """A state older than instance_state_stale_after_s is not current.

    Hosts push changes only; when a drain transition is lost the store would
    otherwise serve a mid-generation state as current until the TTL expires.
    """
    stale = _istate_entry(
        instance_id="inst-stale",
        timestamp="2026-09-02T10:00:00+00:00",
        data={"busy": True, "phase": "generating", "decode_tps": 457.23},
    )
    fresh = _istate_entry(instance_id="inst-fresh")
    entries = [stale, fresh]
    overrides = {
        "app.services.routing_snapshot_builder.instance_states_store.get_all": AsyncMock(
            return_value=entries
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    served = {e.instance_id for e in snap.instance_states}
    assert served == {"inst-fresh"}


@_cm
async def test_aggregates_count_inflight_by_instance_host_model_endpoint():
    requests = [
        _active_request(
            request_id="r1",
            host_id="host-1",
            instance_id="inst-1",
            model="qwen-7b",
            endpoint="ep-1",
        ),
        _active_request(
            request_id="r2",
            host_id="host-1",
            instance_id="inst-1",
            model="qwen-7b",
            endpoint="ep-1",
        ),
        _active_request(
            request_id="r3",
            host_id="host-1",
            instance_id="inst-2",
            model="llama-8b",
            endpoint="ep-2",
        ),
    ]
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=requests
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    agg = snap.aggregates
    assert agg.by_instance["host-1:inst-1"] == 2
    assert agg.by_instance["host-1:inst-2"] == 1
    assert agg.by_host["host-1"] == 3
    assert agg.by_model["qwen-7b"] == 2
    assert agg.by_model["llama-8b"] == 1
    assert agg.by_endpoint["ep-1"] == 2
    assert agg.by_endpoint["ep-2"] == 1
    assert agg.processing == 3
    assert agg.queued == 0
    assert agg.errored == 0

    assert len(snap.active_requests) == 3
    assert {r.request_id for r in snap.active_requests} == {"r1", "r2", "r3"}


@_cm
async def test_unrouted_request_counts_as_queued():
    requests = [
        _active_request(
            request_id="r1",
            host_id=None,
            instance_id=None,
            model="qwen-7b",
            endpoint="ep-1",
        )
    ]
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=requests
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    request = snap.active_requests[0]
    assert request.status == "queued"
    assert request.host_id is None
    assert snap.aggregates.queued == 1
    assert snap.aggregates.processing == 0
    assert snap.aggregates.by_instance == {}
    assert snap.aggregates.by_host == {}


@_cm
async def test_aggregates_use_resolved_model_fallback_and_no_endpoint():
    requests = [
        _active_request(
            request_id="r1", model="alias-x", resolved_model="resolved-x", endpoint=None
        )
    ]
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=requests
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert snap.aggregates.by_model["resolved-x"] == 1
    assert snap.aggregates.by_endpoint == {}


@_cm
async def test_endpoints_and_pending_hosts_passed_through():
    endpoint = _ApiEndpoint(
        {"id": "ep-1", "name": "Endpoint One", "serve_all_models": True}
    )
    pending = {"pending_id": "p-1", "host_name": "pending-box"}
    overrides = {
        "app.services.routing_snapshot_builder.endpoint_db.get_all_endpoints": AsyncMock(
            return_value=[endpoint]
        ),
        "app.services.routing_snapshot_builder.host_store.get_all_pending": AsyncMock(
            return_value=[pending]
        ),
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert snap.endpoints == [
        {"id": "ep-1", "name": "Endpoint One", "serve_all_models": True}
    ]
    assert snap.pending_hosts == [pending]


class _patched:
    """Patch every external dependency, allowing per-call overrides."""

    def __init__(self, **overrides):
        self._overrides = overrides

    def __enter__(self):
        defaults = {
            "app.services.routing_snapshot_builder.host_db.get_all_hosts": AsyncMock(
                return_value=[]
            ),
            "app.services.routing_snapshot_builder.host_store.get_connected_host_ids": AsyncMock(
                return_value=[]
            ),
            "app.services.routing_snapshot_builder.host_store.get_host_instances": AsyncMock(
                return_value=[]
            ),
            "app.services.routing_snapshot_builder.host_store.get_all_pending": AsyncMock(
                return_value=[]
            ),
            "app.services.routing_snapshot_builder.endpoint_db.get_all_endpoints": AsyncMock(
                return_value=[]
            ),
            "app.services.routing_snapshot_builder.instance_states_store.get_all": AsyncMock(
                return_value=[]
            ),
            "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
                return_value=[]
            ),
            "app.services.routing_snapshot_builder.routing_store.delete_request": AsyncMock(),
        }
        defaults.update(self._overrides)
        self._stack = ExitStack()
        for target, mock in defaults.items():
            self._stack.enter_context(patch(target, new=mock))
        return self

    def __exit__(self, *exc):
        return self._stack.__exit__(*exc)


class _ApiEndpoint:
    def __init__(self, data: dict):
        self._data = data

    def model_dump(self, *, mode: str = "python") -> dict:
        return self._data


@_cm
async def test_snapshot_dump_is_json_serializable():
    """Regression: ApiEndpoint datetime fields must not leak into the payload.

    The snapshot is emitted over Socket.IO, whose encoder is plain
    ``json.dumps``; ``ApiEndpoint`` carries ``datetime`` fields, so any
    non-JSON-mode dump crashes the ``routing_snapshot`` emit on WebUI
    connect (and with it the connect handler).
    """
    endpoint = ApiEndpoint(
        id="ep-1",
        name="Endpoint One",
        created_at=datetime(2026, 9, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 9, 2, tzinfo=timezone.utc),
    )
    with _patched(
        **{
            "app.services.routing_snapshot_builder.endpoint_db.get_all_endpoints": AsyncMock(
                return_value=[endpoint]
            )
        }
    ):
        snap = await build_routing_snapshot()

    dumped = snap.model_dump()  # same call the Socket.IO emit path makes
    encoded = json.dumps(dumped)  # must not raise TypeError
    payload = json.loads(encoded)
    assert payload["endpoints"] == [
        {
            "id": "ep-1",
            "name": "Endpoint One",
            "description": None,
            "serve_all_models": True,
            "model_patterns": [],
            "created_at": "2026-09-01T00:00:00Z",
            "updated_at": "2026-09-02T00:00:00Z",
        }
    ]


@_cm
async def test_by_endpoint_keys_on_endpoint_id_not_the_api_path():
    """The graph's endpoint nodes are keyed by endpoint record id; the API path
    stored in ``endpoint`` must never become an aggregate key (it would leave
    every endpoint hop showing zero load)."""
    requests = [
        _active_request(
            request_id="r1", endpoint="/v1/chat/completions", endpoint_id="ep-7"
        ),
        _active_request(
            request_id="r2", endpoint="/v1/chat/completions", endpoint_id="ep-7"
        ),
        _active_request(request_id="r3", endpoint="/v1/embeddings", endpoint_id="ep-9"),
    ]
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=requests
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert snap.aggregates.by_endpoint == {"ep-7": 2, "ep-9": 1}
    assert snap.active_requests[0].endpoint_id == "ep-7"
    assert snap.active_requests[0].endpoint == "/v1/chat/completions"


@_cm
async def test_by_model_user_counts_and_management_bucket():
    """Counts are cluster-wide per (model, API key); management traffic has a
    null identity that the client labels explicitly."""
    requests = [
        _active_request(
            request_id="r1",
            model="qwen-7b",
            api_key_id="k1",
            api_key_name="team-alpha",
        ),
        _active_request(
            request_id="r2",
            model="qwen-7b",
            api_key_id="k1",
            api_key_name="team-alpha",
        ),
        _active_request(
            request_id="r3",
            model="qwen-7b",
            api_key_id="k2",
            api_key_name="team-beta",
        ),
        _active_request(request_id="r4", model="qwen-7b"),
        _active_request(
            request_id="r5",
            model="llama-8b",
            api_key_id="k1",
            api_key_name="team-alpha",
        ),
    ]
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=requests
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    qwen = snap.aggregates.by_model_user["qwen-7b"]
    assert [(c.api_key_name, c.count) for c in qwen] == [
        ("team-alpha", 2),
        ("team-beta", 1),
        (None, 1),
    ]
    assert qwen[-1].api_key_id is None
    assert snap.aggregates.by_model_user["llama-8b"][0].count == 1


@_cm
async def test_renamed_api_key_is_one_bucket_under_its_latest_name():
    """A key renamed while requests are in flight is still one identity.

    Buckets keyed by ``(api_key_id, api_key_name)`` split the count across two
    rows with the same id: the model's users line rendered the same key twice
    and ``nodes.tsx`` got duplicate React keys from it. The id is the identity;
    the name is display only, so the entry with the greatest heartbeat wins.
    """
    now = datetime.now(timezone.utc)
    requests = [
        _active_request(
            request_id="r1",
            model="qwen-7b",
            api_key_id="k1",
            api_key_name="old-name",
            last_seen_at=(now - timedelta(seconds=20)).isoformat(),
        ),
        _active_request(
            request_id="r2",
            model="qwen-7b",
            api_key_id="k1",
            api_key_name="new-name",
            last_seen_at=now.isoformat(),
        ),
    ]
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=requests
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    qwen = snap.aggregates.by_model_user["qwen-7b"]
    assert [(c.api_key_id, c.api_key_name, c.count) for c in qwen] == [
        ("k1", "new-name", 2)
    ]
    assert snap.aggregates.by_model["qwen-7b"] == 2


@_cm
async def test_renamed_api_key_without_heartbeats_is_still_one_bucket():
    """Entries predating the heartbeat (mixed-version rollout) have no stamp to
    order the names by; they must still collapse to the one id, never to two
    rows the client would key on identically."""
    requests = [
        _active_request(
            request_id="r1", model="qwen-7b", api_key_id="k1", api_key_name="a-name"
        ),
        _active_request(
            request_id="r2", model="qwen-7b", api_key_id="k1", api_key_name="b-name"
        ),
    ]
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=requests
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    qwen = snap.aggregates.by_model_user["qwen-7b"]
    assert len(qwen) == 1
    assert qwen[0].api_key_id == "k1"
    assert qwen[0].count == 2
    assert qwen[0].api_key_name in {"a-name", "b-name"}


@_cm
async def test_model_user_counts_follow_the_resolved_model():
    """A request routed through a virtual model counts under the model served,
    matching ``by_model``."""
    requests = [
        _active_request(
            request_id="r1",
            model="chat-default",
            resolved_model="qwen-7b",
            api_key_id="k1",
            api_key_name="team-alpha",
        )
    ]
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=requests
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert snap.aggregates.by_model == {"qwen-7b": 1}
    assert list(snap.aggregates.by_model_user) == ["qwen-7b"]
    assert snap.active_requests[0].model == "chat-default"


@_cm
async def test_stale_heartbeat_entry_leaves_the_view_without_being_deleted():
    """A silent replica's entry must leave the live view, but the builder must
    not delete it: the judgement compares two replicas' clocks, and a delete is
    irreversible for the replica that still owns the request."""
    now = datetime.now(timezone.utc)
    requests = [
        _active_request(request_id="live", last_seen_at=now.isoformat()),
        _active_request(
            request_id="ghost",
            last_seen_at=(now - timedelta(seconds=300)).isoformat(),
        ),
    ]
    delete = AsyncMock()
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=requests
        ),
        "app.services.routing_snapshot_builder.routing_store.delete_request": delete,
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert [r.request_id for r in snap.active_requests] == ["live"]
    assert snap.aggregates.processing == 1
    assert snap.aggregates.by_model == {"qwen-7b": 1}
    # The TTL reaps it; the builder only declines to publish it.
    delete.assert_not_awaited()


@_cm
async def test_entry_without_heartbeat_is_treated_as_live():
    """Entries predating the heartbeat (mixed-version rollout) fall back to the
    TTL: age alone must not hide a long generation."""
    requests = [
        _active_request(
            request_id="legacy",
            last_seen_at=None,
        )
    ]
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=requests
        )
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert [r.request_id for r in snap.active_requests] == ["legacy"]


@_cm
async def test_snapshot_advertises_the_instance_state_freshness_window(monkeypatch):
    """The client ages local deltas with this number, so it must travel in the
    payload rather than being duplicated client-side.

    Patched to a non-default value on purpose: comparing the field to the setting
    when both are 60.0 passes even if the builder stops copying it over.
    """
    monkeypatch.setattr(settings, "instance_state_stale_after_s", 42.0)
    with _patched():
        snap = await build_routing_snapshot()

    assert snap.instance_state_stale_after_s == 42.0


@pytest.mark.anyio
async def test_entry_past_its_deadline_is_dropped_even_with_a_fresh_heartbeat():
    """The heartbeat always succeeds for a leaked entry, so the deadline is the
    only thing that bounds it."""
    now = datetime.now(timezone.utc)
    requests = [
        _active_request(
            request_id="leaked",
            last_seen_at=now.isoformat(),
            deadline=(now - timedelta(minutes=5)).isoformat(),
        )
    ]
    delete = AsyncMock()
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=requests
        ),
        "app.services.routing_snapshot_builder.routing_store.delete_request": delete,
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert snap.active_requests == []
    assert snap.aggregates.processing == 0
    delete.assert_not_awaited()


@pytest.mark.anyio
async def test_long_generation_with_a_live_heartbeat_is_still_published():
    """The point of the heartbeat: a request running for longer than the old
    300 s TTL must stay in the live view while it keeps beating."""
    now = datetime.now(timezone.utc)
    request = _active_request(
        request_id="long-stream",
        last_seen_at=now.isoformat(),
    )
    request["timestamp"] = (now - timedelta(minutes=12)).isoformat()
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=[request]
        ),
        "app.services.routing_snapshot_builder.routing_store.delete_request": AsyncMock(),
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert [r.request_id for r in snap.active_requests] == ["long-stream"]


@_cm
async def test_entry_stamped_ahead_of_the_builder_is_still_published():
    """The skew that matters: entries are stamped by the replica serving the
    request, so a builder whose clock lags must not hide them."""
    now = datetime.now(timezone.utc)
    request = _active_request(
        request_id="ahead",
        last_seen_at=(now + timedelta(seconds=120)).isoformat(),
    )
    overrides = {
        "app.services.routing_snapshot_builder.routing_store.list_requests": AsyncMock(
            return_value=[request]
        ),
        "app.services.routing_snapshot_builder.routing_store.delete_request": AsyncMock(),
    }
    with _patched(**overrides):
        snap = await build_routing_snapshot()

    assert [r.request_id for r in snap.active_requests] == ["ahead"]
