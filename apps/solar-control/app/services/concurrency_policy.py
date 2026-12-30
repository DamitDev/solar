"""Effective concurrency policy resolution and Redis cache (#102).

The effective policy for one request is the pair ``(ideal, user_limit)``:

- ``ideal`` is the per-alias model-level ideal from ``concurrency_ideals``;
- ``user_limit`` resolves per alias as key override > group limit > unlimited,
  with an explicit ``None`` override meaning unlimited.

Resolved pairs are cached in Redis for ``POLICY_CACHE_TTL_S`` seconds so the
hot gateway path does not hit Postgres on every request. A cache read, cache
payload parse or database error fails open to ``EffectivePolicy(None, None)``
(unlimited), matching the existing rate limiter's availability stance, and
logs one warning per process. A cache write error is logged and ignored so the
resolved pair is still returned and enforced.
"""

import json
import logging
from dataclasses import dataclass

from app.database.api_keys import ApiKey, api_key_db
from app.database.concurrency import (
    ConcurrencyGroup,
    concurrency_group_db,
    concurrency_ideal_db,
)
from app.redis_state.concurrency import ANONYMOUS_ACTOR
from app.redis_state.connection import redis_client

logger = logging.getLogger(__name__)

POLICY_CACHE_PREFIX = "solar:concurrency:policy:"
POLICY_CACHE_TTL_S = 30

_WARNED_FAILURE = False
_WARNED_CACHE_WRITE_FAILURE = False


@dataclass(frozen=True)
class EffectivePolicy:
    """Resolved limits for one actor on one model alias."""

    ideal: int | None = None
    user_limit: int | None = None


def resolve_effective_limit(
    api_key: ApiKey | None,
    group: ConcurrencyGroup | None,
    alias: str,
) -> int | None:
    """Return key override > group limit > unlimited for one alias.

    A present alias in the key's override map wins even when its value is
    ``None`` (explicitly unlimited). An absent override falls back to the
    group's limit for the alias; an absent alias in both maps is unlimited.
    """
    overrides = api_key.concurrency_overrides if api_key is not None else {}
    if alias in overrides:
        return overrides[alias]
    limits = group.limits if group is not None else {}
    if alias in limits:
        return limits[alias]
    return None


def _policy_cache_key(api_key_id: str | None, alias: str) -> str:
    actor = api_key_id or ANONYMOUS_ACTOR
    return f"{POLICY_CACHE_PREFIX}{actor}:{alias}"


class PolicyUnavailableError(RuntimeError):
    """Policy resolution failed after a caller asked for the error to propagate."""


def _warn_policy_failure(exc: Exception) -> None:
    """Log the fail-open path once per process, not once per request."""
    global _WARNED_FAILURE
    if _WARNED_FAILURE:
        return
    _WARNED_FAILURE = True
    logger.warning(
        "Concurrency policy unavailable, allowing requests: %s", exc, exc_info=exc
    )


def _warn_cache_write_failure(exc: Exception) -> None:
    """Log a failed policy cache write once per process, not once per request."""
    global _WARNED_CACHE_WRITE_FAILURE
    if _WARNED_CACHE_WRITE_FAILURE:
        return
    _WARNED_CACHE_WRITE_FAILURE = True
    logger.warning("Failed to cache concurrency policy: %s", exc)


async def resolve_policy(
    api_key_id: str | None,
    alias: str,
    *,
    raise_on_error: bool = False,
) -> EffectivePolicy:
    """Resolve and cache the effective policy for an actor and model alias.

    By default a cache-read or database error fails open to an unlimited
    policy; the cache write is best-effort, so a failed cache write still
    returns the resolved policy. Callers that must distinguish degradation from
    a legitimate unlimited policy can pass ``raise_on_error=True`` to receive
    ``PolicyUnavailableError`` instead of the fallback policy.
    """
    try:
        cache_key = _policy_cache_key(api_key_id, alias)
        r = redis_client()
        cached = await r.get(cache_key)
        if cached:
            data = json.loads(cached)
            return EffectivePolicy(
                ideal=data.get("ideal"),
                user_limit=data.get("user_limit"),
            )

        ideal_row = await concurrency_ideal_db.get(alias)
        ideal = ideal_row.ideal if ideal_row is not None else None

        api_key: ApiKey | None = None
        group: ConcurrencyGroup | None = None
        if api_key_id is not None:
            api_key = await api_key_db.get(api_key_id)
            if api_key is not None and api_key.concurrency_group_id:
                group = await concurrency_group_db.get(api_key.concurrency_group_id)

        user_limit = resolve_effective_limit(api_key, group, alias)
        policy = EffectivePolicy(ideal=ideal, user_limit=user_limit)
    except Exception as exc:
        _warn_policy_failure(exc)
        if raise_on_error:
            raise PolicyUnavailableError(str(exc)) from exc
        return EffectivePolicy(None, None)

    try:
        await r.set(
            cache_key,
            json.dumps({"ideal": policy.ideal, "user_limit": policy.user_limit}),
            ex=POLICY_CACHE_TTL_S,
        )
    except Exception as exc:  # noqa: BLE001 - a cache write must not discard the policy
        _warn_cache_write_failure(exc)
    return policy


async def invalidate_concurrency_policy() -> None:
    """Clear all cached concurrency policies across all replicas."""
    try:
        r = redis_client()
        keys = [key async for key in r.scan_iter(match=f"{POLICY_CACHE_PREFIX}*")]
        if keys:
            await r.delete(*keys)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to invalidate concurrency policy cache: %s", exc)
