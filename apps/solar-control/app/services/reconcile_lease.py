"""Renewable Redis leases for cross-replica reconciliation coordination.

A plain ``SET NX EX`` lock expires while a legitimate action is still running -
a cold-start model pull can take tens of minutes - so another replica can
re-enter the same intent mid-action. A lease renews its own TTL in the
background, and releases only the token it acquired, so an expired owner can
never delete a newer owner's key.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any

from app.redis_state.connection import redis_client

logger = logging.getLogger(__name__)

# Shared instance-action claim prefix and TTL (deployment-intent.md §8.3).
INSTANCE_CLAIM_PREFIX = "solar:reconcile:instance:"
INSTANCE_CLAIM_TTL_S = 30.0


def _operation_timeout_s(ttl_s: float) -> float:
    """Bound one lease Redis round trip well below the lease TTL."""
    return min(5.0, max(0.01, ttl_s / 3))


async def acquire_instance_claim(instance_id: str) -> RedisLease | None:
    """Acquire the non-blocking per-instance action claim."""
    return await RedisLease.acquire(
        f"{INSTANCE_CLAIM_PREFIX}{instance_id}", INSTANCE_CLAIM_TTL_S
    )


class LeaseLostError(RuntimeError):
    """Raised by a pass that lost its lease before acting or persisting state."""


# Compare-and-renew / compare-and-delete are Lua so a lease that expired can
# never clobber the next owner's key between the read and the write.
RENEW_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('pexpire', KEYS[1], ARGV[2])
end
return 0
"""

RELEASE_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""


async def _best_effort_delete_token(
    client: Any, key: str, token: str, timeout_s: float
) -> None:
    """Compare-delete *token* after a cancelled or timed-out acquisition."""
    delete_task = asyncio.ensure_future(client.eval(RELEASE_SCRIPT, 1, key, token))

    async def _stop_delete_task() -> None:
        delete_task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(delete_task), timeout=timeout_s)
        except asyncio.TimeoutError:
            logger.debug(
                "Cleanup delete for %s ignored cancellation before timeout", key
            )
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.debug("Cleanup delete failed for %s", key, exc_info=True)

    try:
        await asyncio.wait_for(asyncio.shield(delete_task), timeout=timeout_s)
    except asyncio.TimeoutError:
        await _stop_delete_task()
        logger.debug("Cleanup delete for %s did not finish before timeout", key)
    except asyncio.CancelledError:
        await _stop_delete_task()
        raise
    except Exception:
        logger.debug("Cleanup delete failed for %s", key, exc_info=True)


class RedisLease:
    """A renewable, token-owned Redis key lease."""

    def __init__(
        self,
        *,
        key: str,
        token: str,
        ttl_ms: int,
        client: Any,
        renew_interval_s: float,
    ) -> None:
        self.key = key
        self.token = token
        self.ttl_ms = ttl_ms
        self._client = client
        self._renew_interval_s = renew_interval_s
        self._ttl_s = ttl_ms / 1000.0
        self._last_renewed_at = time.monotonic()
        self._owned = True
        self._lost_event = asyncio.Event()
        self._renew_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None

    def _operation_timeout_s(self) -> float:
        return _operation_timeout_s(self._ttl_s)

    @classmethod
    async def acquire(
        cls,
        key: str,
        ttl_s: float,
        *,
        renew_interval_s: float | None = None,
    ) -> RedisLease | None:
        """Acquire *key* non-blocking; ``None`` when another owner holds it.

        The returned lease starts renewing itself immediately. Pass an explicit
        *renew_interval_s* only in tests; production uses ``ttl_s / 3`` so two
        missed beats still fit inside the TTL.
        """
        if ttl_s <= 0:
            raise ValueError("lease ttl_s must be positive")
        interval = ttl_s / 3 if renew_interval_s is None else renew_interval_s
        if interval <= 0:
            raise ValueError("lease renew_interval_s must be positive")

        token = uuid.uuid4().hex
        ttl_ms = max(1, round(ttl_s * 1000))
        client = redis_client()
        timeout_s = _operation_timeout_s(ttl_s)
        try:
            acquired = await asyncio.wait_for(
                client.set(key, token, nx=True, px=ttl_ms),
                timeout=timeout_s,
            )
        except asyncio.CancelledError:
            # Redis may have applied the SET before cancellation arrived.
            # Compare-delete our token so the key does not outlive the caller.
            try:
                await _best_effort_delete_token(client, key, token, timeout_s)
            except asyncio.CancelledError:
                pass
            raise
        except asyncio.TimeoutError:
            await _best_effort_delete_token(client, key, token, timeout_s)
            raise
        except Exception:
            # A Redis error other than asyncio.TimeoutError (e.g. redis-py's
            # redis.exceptions.TimeoutError from a configured socket_timeout
            # or a dropped connection) can surface after the server applied
            # the SET. Compare-delete our token before re-raising so the key
            # cannot outlive the caller.
            await _best_effort_delete_token(client, key, token, timeout_s)
            raise
        if not acquired:
            return None

        lease = cls(
            key=key,
            token=token,
            ttl_ms=ttl_ms,
            client=client,
            renew_interval_s=interval,
        )
        lease._renew_task = asyncio.create_task(
            lease._renew_loop(), name=f"redis-lease:{key}"
        )
        lease._watchdog_task = asyncio.create_task(
            lease._watchdog_loop(), name=f"redis-lease-watchdog:{key}"
        )
        return lease

    @property
    def is_owned(self) -> bool:
        """Whether this lease still believes it owns the key."""
        return self._owned

    async def wait_lost(self) -> None:
        """Block until this lease is lost (expired or taken over)."""
        await self._lost_event.wait()

    async def ensure_owned(self) -> bool:
        """Verify ownership against Redis before an action.

        A Redis read failure keeps the current ownership state only while the
        last successful renewal is still within the TTL. Once that renewal
        deadline passes, the key can have expired and been taken over, so
        ownership fails closed and the lease is marked lost.
        """
        if not self._owned:
            return False
        try:
            value = await asyncio.wait_for(
                self._client.get(self.key), timeout=self._operation_timeout_s()
            )
        except Exception:
            if self._ownership_expired():
                self._lease_lost("could not verify ownership before lease TTL elapsed")
                return False
            logger.warning(
                "Could not verify lease %s; keeping current ownership state",
                self.key,
                exc_info=True,
            )
            return self._owned
        if isinstance(value, bytes):
            value = value.decode()
        if value != self.token:
            self._lease_lost("verified missing or owned by another token")
            return False
        return True

    def _ownership_expired(self) -> bool:
        """Whether the last successful renewal is older than the lease TTL."""
        return (time.monotonic() - self._last_renewed_at) >= self._ttl_s

    async def release(self) -> None:
        """Stop renewing and delete the key only if we still own it.

        An outer cancellation while waiting for the renewal task or the delete
        is re-raised after cleanup: the child task's CancelledError is never
        swallowed as if it were the caller's, and the compare-and-delete is
        still attempted before the caller unwinds. Background-task joins and
        post-timeout cleanup are bounded so a hung Redis call cannot hold
        shutdown indefinitely.
        """
        tasks = [
            task
            for task in (self._renew_task, self._watchdog_task)
            if task is not None and task is not asyncio.current_task()
        ]
        self._renew_task = None
        self._watchdog_task = None
        self._owned = False
        cancelled: asyncio.CancelledError | None = None
        timeout_s = self._operation_timeout_s()

        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            if task.done():
                continue
            try:
                _, pending = await asyncio.wait({task}, timeout=timeout_s)
            except asyncio.CancelledError as exc:
                cancelled = exc
                continue
            if pending:
                logger.warning(
                    "Lease background task for %s did not stop before the "
                    "operation timeout",
                    self.key,
                )
        for task in tasks:
            if task.done() and not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    logger.debug(
                        "Lease background task ended with an error",
                        exc_info=(type(exc), exc, exc.__traceback__),
                    )

        delete_task = asyncio.ensure_future(
            self._client.eval(RELEASE_SCRIPT, 1, self.key, self.token)
        )
        delete_logged = False

        async def _stop_delete_task() -> None:
            delete_task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(delete_task), timeout=timeout_s)
            except asyncio.TimeoutError:
                logger.warning(
                    "Lease release delete for %s did not stop before the "
                    "operation timeout",
                    self.key,
                )
            except asyncio.CancelledError:
                logger.debug("Lease release delete cancelled for %s", self.key)
            except Exception:
                logger.debug(
                    "Lease release delete failed for %s", self.key, exc_info=True
                )

        try:
            await asyncio.wait_for(asyncio.shield(delete_task), timeout=timeout_s)
        except asyncio.TimeoutError:
            delete_logged = True
            await _stop_delete_task()
            logger.warning(
                "Could not release lease %s before the operation timeout",
                self.key,
            )
        except asyncio.CancelledError as exc:
            cancelled = exc
            # Do not lose the already-issued compare-and-delete: let it finish
            # before propagating the caller's cancellation, but bound it.
            try:
                await asyncio.wait_for(asyncio.shield(delete_task), timeout=timeout_s)
            except asyncio.TimeoutError:
                delete_logged = True
                await _stop_delete_task()
                logger.warning(
                    "Could not release lease %s before the operation timeout",
                    self.key,
                )
            except asyncio.CancelledError:
                delete_task.cancel()
            except Exception as exc:
                delete_logged = True
                logger.warning(
                    "Could not release lease %s",
                    self.key,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
        except Exception as exc:
            delete_logged = True
            logger.warning(
                "Could not release lease %s",
                self.key,
                exc_info=(type(exc), exc, exc.__traceback__),
            )
        if not delete_logged and delete_task.done() and not delete_task.cancelled():
            exc = delete_task.exception()
            if exc is not None:
                logger.warning(
                    "Could not release lease %s",
                    self.key,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
        if cancelled is not None:
            raise cancelled

    async def _watchdog_loop(self) -> None:
        """Mark the lease lost once its TTL passes without a successful renewal.

        This is independent of Redis I/O so a hung renewal call cannot keep
        ownership alive past the key's expiry while the action keeps running.
        """
        while self._owned:
            remaining = self._ttl_s - (time.monotonic() - self._last_renewed_at)
            if remaining > 0:
                await asyncio.sleep(remaining + 0.001)
                continue
            self._lease_lost("lease TTL elapsed without a successful renewal")
            break

    async def _renew_loop(self) -> None:
        while self._owned:
            await asyncio.sleep(self._renew_interval_s)
            if not self._owned:
                break
            try:
                renewed = await asyncio.wait_for(
                    self._client.eval(
                        RENEW_SCRIPT, 1, self.key, self.token, self.ttl_ms
                    ),
                    timeout=self._operation_timeout_s(),
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                if self._ownership_expired():
                    logger.warning(
                        "Could not renew lease %s past its TTL; marking lost",
                        self.key,
                        exc_info=True,
                    )
                    self._lease_lost("renewal failed for longer than the TTL")
                    break
                logger.warning(
                    "Could not renew lease %s; retrying on the next beat",
                    self.key,
                    exc_info=True,
                )
                continue
            if not renewed:
                self._lease_lost("expired or taken over before renewal")
                break
            self._last_renewed_at = time.monotonic()

    def _lease_lost(self, reason: str) -> None:
        if not self._owned and self._lost_event.is_set():
            return
        self._owned = False
        self._lost_event.set()
        logger.warning("Lease %s lost: %s", self.key, reason)
