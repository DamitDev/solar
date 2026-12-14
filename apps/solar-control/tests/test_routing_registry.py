"""Tests for the per-request active registry on ``RoutingStore``.

The store runs against a dict-based fake Redis (the store itself is the real
``RoutingStore``). The fake records every ``expire`` issued so tests can assert a
TTL is applied on write and refreshed by the heartbeat, that the heartbeat cannot
resurrect a deleted entry, and that a terminal delete removes the entry
regardless of who created it (cross-pod delete semantics).

Entries are Redis hashes, which is what lets the heartbeat and a
``request_routed`` merge write disjoint fields without a read-modify-write race.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.config import Settings, settings
from app.redis_state.routing import (
    REQ_PREFIX,
    RoutingStore,
    request_ttl_s,
)


class _FakePipeline:
    def __init__(self, redis: _FakeRedis) -> None:
        self._redis = redis
        self._ops: list[tuple[Any, ...]] = []

    def hset(self, key, mapping=None, **kwargs):
        self._ops.append(("hset", key, mapping or {}))
        return self

    def hgetall(self, key):
        self._ops.append(("hgetall", key))
        return self

    def expire(self, key, ttl):
        self._ops.append(("expire", key, ttl))
        return self

    async def execute(self):
        results = []
        for op in self._ops:
            kind = op[0]
            if kind == "hset":
                results.append(await self._redis.hset(op[1], op[2]))
            elif kind == "hgetall":
                results.append(await self._redis.hgetall(op[1]))
            elif kind == "expire":
                results.append(await self._redis.expire(op[1], op[2]))
        return results


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, dict[str, str]] = {}
        self.expire_calls: list[tuple[str, int]] = []

    def pipeline(self) -> _FakePipeline:
        return _FakePipeline(self)

    async def hset(self, key, mapping=None):
        fields = self.store.setdefault(key, {})
        for name, value in (mapping or {}).items():
            fields[str(name)] = str(value)
        return len(fields)

    async def hgetall(self, key):
        return dict(self.store.get(key, {}))

    async def exists(self, key):
        return 1 if key in self.store else 0

    async def expire(self, key, ttl):
        self.expire_calls.append((key, ttl))
        return 1 if key in self.store else 0

    async def delete(self, key):
        # Mirrors Redis DEL: the number of keys actually removed, so a caller
        # can use it as an atomic claim.
        return 1 if self.store.pop(key, None) is not None else 0

    async def eval(self, script, numkeys, *args):
        """Emulate the two guards the store ships.

        Note this is an emulation, not the Lua itself: the real scripts are
        exercised by the integration suite. What these unit tests pin is the
        caller's behaviour around a guarded merge/refresh (no resurrection, TTL
        only touched for a live key), so the emulation mirrors that contract.
        """
        key = args[0]
        if "last_seen_at" in script:
            last_seen_at, ttl = args[1], int(args[2])
            if key not in self.store:
                return 0
            self.store[key]["last_seen_at"] = last_seen_at
            self.expire_calls.append((key, ttl))
            return 1
        # Routed/rerouted merge: fields arrive as a JSON object.
        import json

        fields = json.loads(args[1])
        ttl = int(args[2])
        if key not in self.store:
            return 0
        for name, value in fields.items():
            self.store[key][str(name)] = str(value)
        self.expire_calls.append((key, ttl))
        return 1

    async def scan_iter(self, match=None):
        import fnmatch

        for key in list(self.store):
            if match is None or fnmatch.fnmatch(key, match):
                yield key


@pytest.fixture
def fake_redis(monkeypatch):
    redis = _FakeRedis()
    monkeypatch.setattr("app.redis_state.routing.redis_client", lambda: redis)
    return redis


@pytest.mark.anyio
async def test_create_request_persists_entry_and_issues_ttl(fake_redis):
    store = RoutingStore()
    await store.create_request(
        "req-1",
        model="model-x",
        endpoint="/v1/chat/completions",
        endpoint_id="ep-1",
        client_ip="1.2.3.4",
        timestamp="2026-09-02T10:00:00+00:00",
        api_key_id="key-1",
        api_key_name="team-alpha",
    )

    entry = await store.get_request("req-1")
    assert entry is not None
    assert entry["model"] == "model-x"
    assert entry["endpoint"] == "/v1/chat/completions"
    assert entry["endpoint_id"] == "ep-1"
    assert entry["client_ip"] == "1.2.3.4"
    assert entry["timestamp"] == "2026-09-02T10:00:00+00:00"
    assert entry["api_key_id"] == "key-1"
    assert entry["api_key_name"] == "team-alpha"
    assert entry["last_seen_at"] == "2026-09-02T10:00:00+00:00"
    assert (f"{REQ_PREFIX}req-1", request_ttl_s()) in fake_redis.expire_calls


@pytest.mark.anyio
async def test_management_traffic_has_no_identity(fake_redis):
    """A management-key request has no API key; the entry must simply lack it."""
    store = RoutingStore()
    await store.create_request(
        "req-1",
        model="model-x",
        endpoint="/v1",
        client_ip="",
        timestamp="ts",
        api_key_id=None,
        api_key_name=None,
    )

    entry = await store.get_request("req-1")
    assert entry is not None
    assert entry.get("api_key_id") is None
    assert entry.get("api_key_name") is None


@pytest.mark.anyio
async def test_create_request_persists_all_fields_unconditionally(fake_redis):
    """All required fields (including empty strings) are persisted as-is; the
    store never drops create fields, matching the update contract."""
    store = RoutingStore()
    await store.create_request(
        "req-1", model="", endpoint="/v1", client_ip="", timestamp="ts"
    )

    entry = await store.get_request("req-1")
    assert entry is not None
    assert entry["model"] == ""
    assert entry["client_ip"] == ""
    assert entry["endpoint"] == "/v1"


@pytest.mark.anyio
async def test_create_request_honors_custom_ttl(fake_redis):
    store = RoutingStore()
    await store.create_request(
        "req-1",
        model="model-x",
        endpoint="/v1",
        client_ip="1.2.3.4",
        timestamp="ts",
        ttl=60,
    )

    assert (f"{REQ_PREFIX}req-1", 60) in fake_redis.expire_calls


@pytest.mark.anyio
async def test_default_ttl_follows_the_heartbeat_window(fake_redis, monkeypatch):
    """A caller that omits ``ttl`` gets the same lifetime the snapshot's liveness
    window implies: three beats of slack, never below 30 s. The gateway passes
    this value explicitly (``_request_ttl_s``); the store's own fallback has to
    agree or an entry lives a different length than its freshness rule implies.
    """
    monkeypatch.setattr(settings, "active_request_heartbeat_s", 25.0)
    monkeypatch.setattr(settings, "active_request_stale_after_s", 60.0)
    store = RoutingStore()
    await store.create_request(
        "req-1", model="m", endpoint="/v1", client_ip="", timestamp="ts"
    )
    assert (f"{REQ_PREFIX}req-1", 75) in fake_redis.expire_calls

    # A tiny heartbeat never yields a TTL so short that a slow beat drops a
    # live request; the stale window is narrowed with it so this pins the floor.
    monkeypatch.setattr(settings, "active_request_heartbeat_s", 1.0)
    monkeypatch.setattr(settings, "active_request_stale_after_s", 2.0)
    await store.create_request(
        "req-2", model="m", endpoint="/v1", client_ip="", timestamp="ts"
    )
    assert (f"{REQ_PREFIX}req-2", 30) in fake_redis.expire_calls


@pytest.mark.anyio
async def test_default_ttl_never_expires_inside_the_advertised_stale_window(
    fake_redis, monkeypatch
):
    """The snapshot advertises and filters on ``active_request_stale_after_s``,
    and the liveness invariant accepts any stale window above two heartbeats --
    so a TTL of only three heartbeats can be shorter than the window the live
    view promises. A live entry that misses one beat would then have its key
    expire while the snapshot would still call it fresh."""
    configured = Settings(
        active_request_heartbeat_s=20.0,
        active_request_stale_after_s=90.0,
        active_request_max_age_s=2100.0,
    )
    assert configured.liveness_invariant_error() is None
    assert (
        3 * configured.active_request_heartbeat_s
        < configured.active_request_stale_after_s
    )

    monkeypatch.setattr(settings, "active_request_heartbeat_s", 20.0)
    monkeypatch.setattr(settings, "active_request_stale_after_s", 90.0)
    store = RoutingStore()
    await store.create_request(
        "req-1", model="m", endpoint="/v1", client_ip="", timestamp="ts"
    )

    assert (f"{REQ_PREFIX}req-1", 90) in fake_redis.expire_calls


@pytest.mark.anyio
async def test_update_request_merges_routed_fields(fake_redis):
    store = RoutingStore()
    await store.create_request(
        "req-1",
        model="model-x",
        endpoint="/v1",
        client_ip="1.2.3.4",
        timestamp="ts",
        api_key_id="key-1",
        api_key_name="team-alpha",
    )
    updated = await store.update_request(
        "req-1",
        host_id="host-1",
        host_name="host-one",
        instance_id="inst-1",
        resolved_model="model-x-32b",
        attempt=1,
    )

    assert updated is not None
    assert updated["host_id"] == "host-1"
    assert updated["host_name"] == "host-one"
    assert updated["instance_id"] == "inst-1"
    assert updated["resolved_model"] == "model-x-32b"
    assert updated["attempt"] == 1
    assert updated["model"] == "model-x"
    # A routed merge must not clobber the identity written at start.
    assert updated["api_key_id"] == "key-1"
    assert updated["api_key_name"] == "team-alpha"


@pytest.mark.anyio
async def test_update_request_merges_a_new_deadline(fake_redis):
    """A routed/reroute merge re-stamps the entry's ceiling: the hash carries
    the new deadline, so the snapshot's ``_is_live`` sees the extended window."""
    store = RoutingStore()
    first = "2026-01-01T00:00:00+00:00"
    extended = "2026-01-01T01:00:00+00:00"
    await store.create_request(
        "req-1",
        model="model-x",
        endpoint="/v1",
        client_ip="",
        timestamp="ts",
        deadline=first,
    )

    updated = await store.update_request("req-1", deadline=extended)

    assert updated is not None
    assert updated["deadline"] == extended
    # The merge is additive: the start fields survive the re-stamp.
    assert updated["model"] == "model-x"


@pytest.mark.anyio
async def test_update_request_missing_returns_none(fake_redis):
    store = RoutingStore()
    assert await store.update_request("nope", host_id="host-1") is None
    # A routed event for an unknown request must not create a new entry.
    assert await store.get_request("nope") is None


@pytest.mark.anyio
async def test_update_request_can_set_endpoint_id_late(fake_redis):
    """Reroutes and older starts may carry the endpoint id only later."""
    store = RoutingStore()
    await store.create_request(
        "req-1", model="m", endpoint="/v1", client_ip="", timestamp="ts"
    )
    await store.update_request("req-1", endpoint_id="ep-9")

    entry = await store.get_request("req-1")
    assert entry is not None
    assert entry["endpoint_id"] == "ep-9"


@pytest.mark.anyio
async def test_touch_request_refreshes_last_seen_and_ttl(fake_redis):
    store = RoutingStore()
    await store.create_request(
        "req-1",
        model="m",
        endpoint="/v1",
        client_ip="",
        timestamp="2026-01-01T00:00:00+00:00",
    )
    fake_redis.expire_calls.clear()

    assert await store.touch_request("req-1") is True

    entry = await store.get_request("req-1")
    assert entry is not None
    assert entry["last_seen_at"] != "2026-01-01T00:00:00+00:00"
    assert (f"{REQ_PREFIX}req-1", request_ttl_s()) in fake_redis.expire_calls


@pytest.mark.anyio
async def test_touch_request_cannot_resurrect_a_deleted_entry(fake_redis):
    """The heartbeat races the terminal delete across replicas; a late beat must
    not recreate a ghost entry."""
    store = RoutingStore()
    await store.create_request(
        "req-1", model="m", endpoint="/v1", client_ip="", timestamp="ts"
    )
    await store.delete_request("req-1")

    assert await store.touch_request("req-1") is False
    assert await store.get_request("req-1") is None


@pytest.mark.anyio
async def test_delete_request_removes_entry(fake_redis):
    store = RoutingStore()
    await store.create_request(
        "req-1", model="model-x", endpoint="/v1", client_ip="1.2.3.4", timestamp="ts"
    )
    # The first DEL claims the entry; every later one reports that it is gone,
    # which is what lets a racing cleanup decide who reports the error.
    assert await store.delete_request("req-1") == 1
    assert await store.delete_request("req-1") == 0

    assert await store.get_request("req-1") is None


@pytest.mark.anyio
async def test_cross_pod_delete_semantics(fake_redis):
    """A second store instance (simulating another replica) can delete an entry
    created by the first — the shared Redis key is removed regardless of which
    replica created it."""
    store_a = RoutingStore()
    store_b = RoutingStore()

    await store_a.create_request(
        "req-1",
        model="model-x",
        endpoint="/v1",
        client_ip="1.2.3.4",
        timestamp="ts",
    )
    assert await store_b.get_request("req-1") is not None

    await store_b.delete_request("req-1")

    assert await store_a.get_request("req-1") is None


@pytest.mark.anyio
async def test_create_request_stores_request_id_in_payload(fake_redis):
    """The hash repeats request_id: list_requests() reads hashes, and the
    snapshot projection needs the id on each entry."""
    store = RoutingStore()
    await store.create_request(
        "req-1", model="model-x", endpoint="/v1", client_ip="1.2.3.4", timestamp="ts"
    )

    entries = await store.list_requests()
    assert len(entries) == 1
    assert entries[0]["request_id"] == "req-1"


@pytest.mark.anyio
async def test_attempt_is_returned_as_int(fake_redis):
    """Hash values are strings; the snapshot model expects an int attempt."""
    store = RoutingStore()
    await store.create_request(
        "req-1", model="m", endpoint="/v1", client_ip="", timestamp="ts"
    )
    await store.update_request("req-1", attempt=2)

    entries = await store.list_requests()
    assert entries[0]["attempt"] == 2


@pytest.mark.anyio
async def test_list_requests_empty_registry_returns_empty_list(fake_redis):
    """An empty registry is the steady state — no keys must not raise."""
    store = RoutingStore()
    assert await store.list_requests() == []


@pytest.mark.anyio
async def test_list_requests_returns_live_entries_excluding_expired(fake_redis):
    store = RoutingStore()
    await store.create_request(
        "req-1", model="model-a", endpoint="/v1", client_ip="1.1.1.1", timestamp="ts1"
    )
    await store.create_request(
        "req-2", model="model-b", endpoint="/v2", client_ip="2.2.2.2", timestamp="ts2"
    )
    await store.create_request(
        "req-3", model="model-c", endpoint="/v3", client_ip="3.3.3.3", timestamp="ts3"
    )
    await store.delete_request("req-2")

    entries = await store.list_requests()
    assert {e["model"] for e in entries} == {"model-a", "model-c"}


def test_shipped_scripts_only_write_to_an_existing_key():
    """The fake above emulates the guards; this pins what ships."""
    from app.redis_state import routing as routing_module

    for script in (routing_module._TOUCH_SCRIPT, routing_module._UPDATE_SCRIPT):
        assert "exists" in script
        assert "return 0" in script
