"""Atomic per-alias and per-actor concurrency counters in Redis.

Every admitted request increments two keys: the model bucket for the served
alias and the actor bucket for the calling API key (or the shared anonymous
actor). Admission runs as a single Lua script so two replicas cannot both take
the same last slot. An actor with zero active calls is still admitted when the
model is at its ideal load, so a fresh caller is not starved by traffic that is
already in flight. Each counter key carries a TTL armed when the key is created
and never re-armed by later admissions, so a crashed replica's leaked admission
is reaped within at most one TTL of its creation even while the alias keeps
receiving traffic.
"""

from dataclasses import dataclass

from .connection import redis_client

MODEL_PREFIX = "solar:concurrency:model:"
USER_PREFIX = "solar:concurrency:user:"
ANONYMOUS_ACTOR = "anonymous"

# Armed when a counter key is created, and longer than the 1860 s audio route
# timeout so the lease of the request that created the key cannot expire
# mid-flight. The TTL is never re-armed by later admissions, so a leaked
# counter is reaped within one TTL of its creation even under continuous
# traffic.
COUNTER_TTL_S = 3600

REASON_USER_LIMIT = "user_limit"
REASON_IDEAL = "ideal"


@dataclass(frozen=True)
class AdmissionDecision:
    """Pure admission result used to mirror the Lua script in Python."""

    allowed: bool
    reason: str | None = None


@dataclass(frozen=True)
class AdmissionResult:
    """Result of an atomic admission attempt.

    ``model_active`` and ``user_active`` are the counters observed when the
    check ran, before any increment for an admitted request.
    """

    allowed: bool
    reason: str | None = None
    model_active: int = 0
    user_active: int = 0


def evaluate_admission(
    model_active: int,
    user_active: int,
    ideal: int | None,
    user_limit: int | None,
) -> AdmissionDecision:
    """Apply the user check then the model ideal check.

    ``None`` disables a check. When the model is at or above its ideal, an
    actor with zero active calls is still admitted (first-request rule).
    """
    if user_limit is not None and user_active >= user_limit:
        return AdmissionDecision(allowed=False, reason=REASON_USER_LIMIT)
    if ideal is not None and model_active >= ideal and user_active > 0:
        return AdmissionDecision(allowed=False, reason=REASON_IDEAL)
    return AdmissionDecision(allowed=True)


def _model_key(alias: str) -> str:
    return f"{MODEL_PREFIX}{alias}"


def _user_key(alias: str, actor: str) -> str:
    return f"{USER_PREFIX}{alias}:{actor}"


# KEYS[1] model bucket, KEYS[2] actor bucket.
# ARGV[1] ideal ("" disables), ARGV[2] user limit ("" disables), ARGV[3] TTL.
# Returns {allowed, reason, model_active_before, user_active_before}.
_ADMIT_SCRIPT = f"""
local model_active = tonumber(redis.call('get', KEYS[1]) or '0') or 0
local user_active = tonumber(redis.call('get', KEYS[2]) or '0') or 0
local ideal = ARGV[1]
local user_limit = ARGV[2]

if user_limit ~= '' and user_active >= tonumber(user_limit) then
    return {{0, '{REASON_USER_LIMIT}', model_active, user_active}}
end
if ideal ~= '' and model_active >= tonumber(ideal) and user_active > 0 then
    return {{0, '{REASON_IDEAL}', model_active, user_active}}
end

local ttl = tonumber(ARGV[3])
if redis.call('incr', KEYS[1]) == 1 then
    redis.call('expire', KEYS[1], ttl)
end
if redis.call('incr', KEYS[2]) == 1 then
    redis.call('expire', KEYS[2], ttl)
end
return {{1, '', model_active, user_active}}
"""

# KEYS[1] model bucket, KEYS[2] actor bucket.
# Decrements each existing counter, deletes it at zero, and never creates a
# missing key or drives a counter negative.
_RELEASE_SCRIPT = """
local function release(key)
    local current = tonumber(redis.call('get', key) or '0') or 0
    if current <= 0 then
        return
    end
    if current == 1 then
        redis.call('del', key)
        return
    end
    redis.call('decr', key)
end

release(KEYS[1])
release(KEYS[2])
"""


class ConcurrencyStore:
    """Atomic concurrency admission counters shared across replicas."""

    async def try_admit(
        self,
        alias: str,
        actor: str,
        *,
        ideal: int | None = None,
        user_limit: int | None = None,
    ) -> AdmissionResult:
        r = redis_client()
        raw = await r.eval(
            _ADMIT_SCRIPT,
            2,
            _model_key(alias),
            _user_key(alias, actor),
            "" if ideal is None else str(ideal),
            "" if user_limit is None else str(user_limit),
            str(COUNTER_TTL_S),
        )
        allowed = bool(int(raw[0]))
        reason = str(raw[1]) if raw[1] else None
        return AdmissionResult(
            allowed=allowed,
            reason=reason,
            model_active=int(raw[2]),
            user_active=int(raw[3]),
        )

    async def release(self, alias: str, actor: str) -> None:
        r = redis_client()
        await r.eval(
            _RELEASE_SCRIPT,
            2,
            _model_key(alias),
            _user_key(alias, actor),
        )

    async def get_model_active(self, alias: str) -> int:
        r = redis_client()
        val = await r.get(_model_key(alias))
        return int(val) if val else 0

    async def get_user_active(self, alias: str, actor: str) -> int:
        r = redis_client()
        val = await r.get(_user_key(alias, actor))
        return int(val) if val else 0

    async def list_model_active(self) -> dict[str, int]:
        """Return positive model counters keyed by the alias after the prefix."""
        r = redis_client()
        keys = [key async for key in r.scan_iter(match=f"{MODEL_PREFIX}*")]
        if not keys:
            return {}
        values = await r.mget(keys)
        active: dict[str, int] = {}
        for key, raw in zip(keys, values):
            if raw is None:
                continue
            count = int(raw)
            if count <= 0:
                continue
            active[key.removeprefix(MODEL_PREFIX)] = count
        return dict(sorted(active.items()))


concurrency_store = ConcurrencyStore()
