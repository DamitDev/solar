"""Gateway concurrency admission leases and denial errors (#102).

Admission resolves the effective policy for the served model alias and then
atomically reserves a slot in the Redis counters. The resulting lease is held
for the lifetime of the request and released exactly once, including when a
client disconnects mid-stream. Policy and Redis failures fail open so a
degraded limiter never takes the gateway down with it.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Self

from app.database.connection import run_isolated
from app.redis_state.concurrency import (
    ANONYMOUS_ACTOR,
    REASON_IDEAL,
    REASON_USER_LIMIT,
    AdmissionResult,
    ConcurrencyStore,
    concurrency_store,
)
from app.services.concurrency_policy import (
    PolicyUnavailableError,
    resolve_policy,
)

logger = logging.getLogger(__name__)

_WARNED_ADMISSION_FAILURE = False
_WARNED_RELEASE_FAILURE = False

_ADMISSION_TASKS: set[asyncio.Task] = set()


class LeaseUnset:
    """Sentinel for a route or stream call that has not attempted admission."""

    __slots__ = ()


LEASE_UNSET = LeaseUnset()


class ConcurrencyLimitError(ValueError):
    """A request was denied by the user-level or model-level concurrency check."""

    def __init__(
        self,
        *,
        alias: str,
        reason: str,
        ideal: int | None = None,
        limit: int | None = None,
        active: int = 0,
        actor: str | None = None,
    ) -> None:
        self.alias = alias
        self.reason = reason
        self.ideal = ideal
        self.limit = limit
        self.active = active
        self.actor = actor
        if reason == REASON_USER_LIMIT:
            label = actor or "unknown"
            message = (
                f"CONCURRENCY: API key '{label}' is at its concurrency limit of "
                f"{limit} for model {alias}"
            )
        else:
            message = (
                f"CONCURRENCY: model {alias} is at its ideal load of "
                f"{ideal} concurrent requests"
            )
        super().__init__(message)


def _warn_admission_failure(exc: Exception) -> None:
    """Log the admission fail-open path once per process, not per request."""
    global _WARNED_ADMISSION_FAILURE
    if _WARNED_ADMISSION_FAILURE:
        return
    _WARNED_ADMISSION_FAILURE = True
    logger.warning("Concurrency admission unavailable, allowing requests: %s", exc)


def _warn_release_failure(exc: Exception, alias: str, actor: str) -> None:
    """Log a failed lease release once per process; the counter TTL reaps it."""
    global _WARNED_RELEASE_FAILURE
    if _WARNED_RELEASE_FAILURE:
        return
    _WARNED_RELEASE_FAILURE = True
    logger.warning(
        "Failed to release concurrency lease for %s/%s: %s", alias, actor, exc
    )


@dataclass
class ConcurrencyLease:
    """One admitted request's hold on a model and actor concurrency slot."""

    alias: str
    actor: str
    store: ConcurrencyStore
    active: bool = True
    released: bool = False

    async def _release_slot(self) -> None:
        try:
            await self.store.release(self.alias, self.actor)
        except Exception as exc:  # noqa: BLE001 - release must not mask outcome
            _warn_release_failure(exc, self.alias, self.actor)

    async def release(self) -> None:
        """Release the slot at most once, surviving caller cancellation.

        ``run_isolated`` shields the decrement in its own task: a client
        disconnect cancels the request handler while it is releasing in
        ``finally``, but the Redis decrement still finishes in the background.
        A release error is logged once and swallowed so it cannot mask the
        request outcome; the counter's TTL, armed when the key was created, is
        the final backstop.
        """
        if self.released or not self.active:
            self.released = True
            return
        self.released = True
        try:
            await run_isolated(self._release_slot())
        except Exception as exc:  # noqa: BLE001 - release must not mask outcome
            _warn_release_failure(exc, self.alias, self.actor)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.release()


def _actor_label(api_key_id: str | None, api_key_name: str | None) -> str:
    return api_key_name or api_key_id or ANONYMOUS_ACTOR


async def _release_orphaned_admission(
    store: ConcurrencyStore, alias: str, actor: str
) -> None:
    try:
        await store.release(alias, actor)
    except Exception as exc:  # noqa: BLE001 - release must not mask outcome
        _warn_release_failure(exc, alias, actor)


async def _try_admit_cancellation_safe(
    store: ConcurrencyStore,
    alias: str,
    actor: str,
    *,
    ideal: int | None,
    user_limit: int | None,
) -> AdmissionResult:
    """Admit in a shielded task; release the slot if the caller is cancelled."""
    task = asyncio.create_task(
        store.try_admit(alias, actor, ideal=ideal, user_limit=user_limit)
    )
    state = {"abandoned": False, "cleaned": False}

    def cleanup(done: asyncio.Task) -> None:
        if not state["abandoned"] or state["cleaned"]:
            return
        state["cleaned"] = True
        if done.cancelled():
            return
        try:
            result = done.result()
        except Exception as exc:  # noqa: BLE001 - log the abandoned failure
            _warn_admission_failure(exc)
            return
        if result.allowed:
            release_task = asyncio.create_task(
                _release_orphaned_admission(store, alias, actor)
            )
            _ADMISSION_TASKS.add(release_task)
            release_task.add_done_callback(_ADMISSION_TASKS.discard)

    def done_callback(done: asyncio.Task) -> None:
        _ADMISSION_TASKS.discard(done)
        cleanup(done)

    _ADMISSION_TASKS.add(task)
    task.add_done_callback(done_callback)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        state["abandoned"] = True
        if task.done():
            cleanup(task)
        raise


async def acquire_lease(
    alias: str,
    *,
    api_key_id: str | None,
    api_key_name: str | None = None,
) -> ConcurrencyLease:
    """Resolve policy and atomically admit one request for ``alias``.

    Raises ``ConcurrencyLimitError`` on a denial. Any policy or Redis failure
    fails open with an inactive lease: no counter is incremented, so
    ``release`` is a no-op. A cancellation during the Redis admission call
    releases a slot if the shielded admission still succeeds.
    """
    actor = api_key_id or ANONYMOUS_ACTOR
    store = concurrency_store
    try:
        policy = await resolve_policy(api_key_id, alias, raise_on_error=True)
    except PolicyUnavailableError:
        return ConcurrencyLease(
            alias=alias,
            actor=actor,
            store=store,
            active=False,
        )
    except Exception as exc:  # noqa: BLE001 - availability wins over limiting
        _warn_admission_failure(exc)
        return ConcurrencyLease(
            alias=alias,
            actor=actor,
            store=store,
            active=False,
        )

    try:
        result = await _try_admit_cancellation_safe(
            store,
            alias,
            actor,
            ideal=policy.ideal,
            user_limit=policy.user_limit,
        )
    except Exception as exc:  # noqa: BLE001 - availability wins over limiting
        _warn_admission_failure(exc)
        return ConcurrencyLease(
            alias=alias,
            actor=actor,
            store=store,
            active=False,
        )

    if not result.allowed:
        reason = (
            result.reason
            if result.reason in (REASON_USER_LIMIT, REASON_IDEAL)
            else REASON_IDEAL
        )
        active = (
            result.user_active if reason == REASON_USER_LIMIT else result.model_active
        )
        raise ConcurrencyLimitError(
            alias=alias,
            reason=reason,
            ideal=policy.ideal,
            limit=policy.user_limit,
            active=active,
            actor=_actor_label(api_key_id, api_key_name),
        )
    return ConcurrencyLease(alias=alias, actor=actor, store=store)
