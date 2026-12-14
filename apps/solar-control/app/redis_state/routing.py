"""Routing state in Redis: active request counts, host weights, round-robin.

All operations are atomic to ensure consistency across replicas.

Also hosts a per-request active registry (``REQ_PREFIX``), the server-authoritative
source for the WebUI's active-request view. Each in-flight request is a Redis hash
keyed by ``request_id`` and removed when a terminal event (success/error) arrives.
Because the registry lives in shared Redis, a terminal event on any replica
removes the entry regardless of which replica created it (cross-pod delete).

Liveness is a heartbeat, not a fixed TTL: the replica handling the request writes
``last_seen_at`` every ``ACTIVE_REQUEST_HEARTBEAT_S`` and refreshes the TTL, so a
long generation never expires mid-flight while a crashed replica's entries die
within a few heartbeats. The hash layout (rather than one JSON string) is what
lets the heartbeat and a ``request_routed`` merge write disjoint fields without
a read-modify-write race.

The ``v2`` prefix deliberately leaves pre-heartbeat string entries behind: they
expire on their own TTL and are never read as hashes.
"""

import json
import math
from datetime import datetime, timezone
from typing import Any

from app.config import settings

from .connection import redis_client

ACTIVE_PREFIX = "solar:active:"
WEIGHT_PREFIX = "solar:weight:"
RR_PREFIX = "solar:rr:"
REQ_PREFIX = "solar:active-req:v2:"

# TTL for active counters - auto-cleanup if a replica crashes mid-request
ACTIVE_TTL_S = 300


def request_ttl_s() -> int:
    """Fallback registry TTL for a caller that omits ``ttl``.

    Same rule the gateway passes explicitly (``_request_ttl_s``): the longest of
    three heartbeats of slack (a busy event loop or a slow Redis round-trip must
    not drop a live request), the snapshot's ``active_request_stale_after_s``
    (its key must not expire while the live view still calls the entry fresh,
    which the liveness invariant alone would allow), and the 30 s floor. Derived
    rather than fixed so an entry's lifetime matches the freshness window the
    snapshot advertises at the configured beat.
    """
    return math.ceil(
        max(
            30,
            settings.active_request_heartbeat_s * 3,
            settings.active_request_stale_after_s,
        )
    )


# Only touch an entry that still exists: a heartbeat that re-created a key after
# a terminal delete on another replica would resurrect a ghost.
_TOUCH_SCRIPT = """
if redis.call('exists', KEYS[1]) == 1 then
    redis.call('hset', KEYS[1], 'last_seen_at', ARGV[1])
    redis.call('expire', KEYS[1], ARGV[2])
    return 1
end
return 0
"""

# Same guard for a routed/rerouted merge: a check-then-write pair here can
# interleave with a terminal delete on another replica and re-create a hash that
# has no model, timestamp or last_seen_at — a ghost the builder would publish as
# a processing request with no model attached.
_UPDATE_SCRIPT = """
if redis.call('exists', KEYS[1]) == 1 then
    local fields = cjson.decode(ARGV[1])
    for field, value in pairs(fields) do
        redis.call('hset', KEYS[1], field, value)
    end
    redis.call('expire', KEYS[1], ARGV[2])
    return 1
end
return 0
"""


class RoutingStore:
    """Atomic routing state shared across all solar-control replicas."""

    # --- Active request counts per instance ---

    async def increment_active(self, host_id: str, instance_id: str) -> int:
        r = redis_client()
        key = f"{ACTIVE_PREFIX}{host_id}:{instance_id}"
        pipe = r.pipeline()
        pipe.incr(key)
        pipe.expire(key, ACTIVE_TTL_S)
        val, _ = await pipe.execute()
        return val

    async def decrement_active(self, host_id: str, instance_id: str) -> int:
        r = redis_client()
        key = f"{ACTIVE_PREFIX}{host_id}:{instance_id}"
        val = await r.decr(key)
        if val <= 0:
            await r.delete(key)
            return 0
        return val

    async def get_active(self, host_id: str, instance_id: str) -> int:
        r = redis_client()
        val = await r.get(f"{ACTIVE_PREFIX}{host_id}:{instance_id}")
        return int(val) if val else 0

    # --- Host active weight (sum of model sizes in B) ---

    async def add_weight(self, host_id: str, weight: float) -> float:
        r = redis_client()
        key = f"{WEIGHT_PREFIX}{host_id}"
        pipe = r.pipeline()
        pipe.incrbyfloat(key, weight)
        pipe.expire(key, ACTIVE_TTL_S)
        val, _ = await pipe.execute()
        return val

    async def remove_weight(self, host_id: str, weight: float) -> float:
        r = redis_client()
        key = f"{WEIGHT_PREFIX}{host_id}"
        val = await r.incrbyfloat(key, -weight)
        if val <= 0:
            await r.delete(key)
            return 0.0
        return val

    async def get_weight(self, host_id: str) -> float:
        r = redis_client()
        val = await r.get(f"{WEIGHT_PREFIX}{host_id}")
        return float(val) if val else 0.0

    # --- Host active count (total requests on a host) ---

    async def increment_host_active(self, host_id: str) -> int:
        r = redis_client()
        key = f"{ACTIVE_PREFIX}host:{host_id}"
        pipe = r.pipeline()
        pipe.incr(key)
        pipe.expire(key, ACTIVE_TTL_S)
        val, _ = await pipe.execute()
        return val

    async def decrement_host_active(self, host_id: str) -> int:
        r = redis_client()
        key = f"{ACTIVE_PREFIX}host:{host_id}"
        val = await r.decr(key)
        if val <= 0:
            await r.delete(key)
            return 0
        return val

    async def get_host_active(self, host_id: str) -> int:
        r = redis_client()
        val = await r.get(f"{ACTIVE_PREFIX}host:{host_id}")
        return int(val) if val else 0

    # --- Round-robin per model ---

    RR_TTL_S = 3600

    async def next_rr_index(self, model: str) -> int:
        """Get and increment the round-robin index for a model."""
        r = redis_client()
        key = f"{RR_PREFIX}{model}"
        pipe = r.pipeline()
        pipe.incr(key)
        pipe.expire(key, self.RR_TTL_S)
        val, _ = await pipe.execute()
        return val

    # --- Per-request active registry (server-authoritative routing view) ---

    @staticmethod
    def _req_key(request_id: str) -> str:
        return f"{REQ_PREFIX}{request_id}"

    @classmethod
    def request_key(cls, request_id: str) -> str:
        """Public form of the registry key.

        Used by out-of-repo tooling (the demo/seed scripts) that needs to read or
        age an entry directly; nothing in this package calls it.
        """
        return cls._req_key(request_id)

    @staticmethod
    async def _req_write(
        request_id: str, data: dict[str, Any], *, ttl: int | None = None
    ) -> None:
        """Merge ``data`` into the registry hash and refresh its TTL.

        ``None`` values are dropped rather than written: HSET has no null, and a
        missing field already reads back as "unset" (management traffic, for
        example, legitimately has no API key id).
        """
        r = redis_client()
        key = RoutingStore._req_key(request_id)
        fields = {k: str(v) for k, v in data.items() if v is not None}
        # The key carries the id, but the hash repeats it: list_requests() reads
        # hashes, and the snapshot projection needs request_id on each entry.
        fields["request_id"] = request_id
        pipe = r.pipeline()
        pipe.hset(key, mapping=fields)
        pipe.expire(key, ttl or request_ttl_s())
        await pipe.execute()

    async def create_request(
        self,
        request_id: str,
        *,
        model: str,
        endpoint: str,
        client_ip: str,
        timestamp: str,
        endpoint_id: str | None = None,
        api_key_id: str | None = None,
        api_key_name: str | None = None,
        deadline: str | None = None,
        ttl: int | None = None,
    ) -> None:
        """Record an in-flight request when it starts (``request_start``).

        ``endpoint_id`` is the endpoint record the request arrived on; the graph
        aggregates load per endpoint node, so the id (not the API path) is what
        it needs. ``api_key_id``/``api_key_name`` are the request's identity:
        management traffic legitimately has neither. ``deadline`` is the absolute
        ceiling that bounds an entry whose terminal event never arrives; without
        it a heartbeat that keeps succeeding keeps the entry alive indefinitely.
        """
        await self._req_write(
            request_id,
            {
                "model": model,
                "endpoint": endpoint,
                "endpoint_id": endpoint_id,
                "client_ip": client_ip,
                "timestamp": timestamp,
                "api_key_id": api_key_id,
                "api_key_name": api_key_name,
                "deadline": deadline,
                "last_seen_at": timestamp,
            },
            ttl=ttl,
        )

    async def update_request(
        self,
        request_id: str,
        *,
        host_id: str | None = None,
        host_name: str | None = None,
        instance_id: str | None = None,
        resolved_model: str | None = None,
        attempt: int | None = None,
        endpoint_id: str | None = None,
        deadline: str | None = None,
        ttl: int | None = None,
    ) -> dict[str, Any] | None:
        """Merge routing details (host/instance/resolved_model/attempt) into an
        in-flight request (``request_routed`` / ``request_reroute``).

        ``deadline`` re-stamps the entry's no-progress ceiling: a request that
        keeps routing (a new attempt, a new virtual target) must outlive the
        static one-segment bound, so the gateway passes a fresh ceiling on every
        routed/reroute and the snapshot's ``_is_live`` sees the extended window.

        The merge is a Lua script rather than exists-then-write, because the
        terminal delete can land between the two and leave a hash with only the
        routed fields — no model, no timestamp, no heartbeat — which the snapshot
        would then publish as a processing request with no model.
        """
        r = redis_client()
        key = self._req_key(request_id)
        fields = {
            field: str(value)
            for field, value in {
                "host_id": host_id,
                "host_name": host_name,
                "instance_id": instance_id,
                "resolved_model": resolved_model,
                "attempt": attempt,
                "endpoint_id": endpoint_id,
                "deadline": deadline,
            }.items()
            if value is not None
        }
        if not fields:
            return await self.get_request(request_id)
        merged = await r.eval(
            _UPDATE_SCRIPT,
            1,
            key,
            json.dumps(fields),
            ttl or request_ttl_s(),
        )
        if not merged:
            return None
        return await self.get_request(request_id)

    async def touch_request(self, request_id: str, *, ttl: int | None = None) -> bool:
        """Heartbeat a live request: refresh ``last_seen_at`` and the TTL.

        Returns False when the entry is gone (terminal event handled on another
        replica, or already expired). The check-and-write is a Lua script so a
        racing terminal delete can never be undone by this write.
        """
        r = redis_client()
        now = datetime.now(timezone.utc).isoformat()
        touched = await r.eval(
            _TOUCH_SCRIPT, 1, self._req_key(request_id), now, ttl or request_ttl_s()
        )
        return bool(touched)

    async def delete_request(self, request_id: str) -> int:
        """Remove an in-flight request on a terminal event
        (``request_success`` / ``request_error``).

        Works across pods: the shared Redis key is removed regardless of which
        replica originally created it. Returns the number of keys removed: 1
        for the caller that actually removed the entry and 0 for every later
        one, so an abandoned-request cleanup can use this single ``DEL`` as the
        atomic claim that decides which caller reports the error. A separate
        exists-then-delete would let two cleanups both see the entry and both
        report it.
        """
        r = redis_client()
        return int(await r.delete(self._req_key(request_id)))

    @staticmethod
    def _decode(row: dict[str, Any]) -> dict[str, Any]:
        """Normalise a hash row to the entry shape the snapshot expects."""
        entry: dict[str, Any] = dict(row)
        attempt = entry.get("attempt")
        if attempt in (None, ""):
            entry.pop("attempt", None)
        else:
            try:
                entry["attempt"] = int(attempt)
            except (TypeError, ValueError):
                entry.pop("attempt", None)
        for field in ("endpoint_id", "api_key_id", "api_key_name"):
            if entry.get(field) == "":
                entry[field] = None
        return entry

    async def get_request(self, request_id: str) -> dict[str, Any] | None:
        """Read the live registry entry for ``request_id``, or None."""
        r = redis_client()
        row = await r.hgetall(self._req_key(request_id))
        if not row:
            return None
        entry = self._decode(row)
        entry.setdefault("request_id", request_id)
        return entry

    async def list_requests(self) -> list[dict[str, Any]]:
        """Return every live in-flight request entry (used by snapshotting)."""
        r = redis_client()
        keys = [key async for key in r.scan_iter(match=f"{REQ_PREFIX}*")]
        if not keys:
            # An empty registry is the steady state, not an error.
            return []
        pipe = r.pipeline()
        for key in keys:
            pipe.hgetall(key)
        rows = await pipe.execute()
        entries: list[dict[str, Any]] = []
        for key, row in zip(keys, rows):
            if not row:
                # Expired between SCAN and HGETALL; nothing to report.
                continue
            entry = self._decode(row)
            entry.setdefault("request_id", key[len(REQ_PREFIX) :])
            entries.append(entry)
        return entries
