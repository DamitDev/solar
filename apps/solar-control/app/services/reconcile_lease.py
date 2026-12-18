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
import uuid
from typing import Any

from app.redis_state.connection import redis_client

logger = logging.getLogger(__name__)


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
        self._owned = True
        self._lost_event = asyncio.Event()
        self._renew_task: asyncio.Task[None] | None = None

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
        acquired = await client.set(key, token, nx=True, px=ttl_ms)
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

        A Redis read failure keeps the current ownership state (retrying is the
        renewal loop's job); only a confirmed missing/foreign token revokes it.
        """
        if not self._owned:
            return False
        try:
            value = await self._client.get(self.key)
        except Exception:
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

    async def release(self) -> None:
        """Stop renewing and delete the key only if we still own it.

        An outer cancellation while waiting for the renewal task or the delete
        is re-raised after cleanup: the child task's CancelledError is never
        swallowed as if it were the caller's, and the compare-and-delete is
        still attempted before the caller unwinds.
        """
        task, self._renew_task = self._renew_task, None
        self._owned = False
        cancelled: asyncio.CancelledError | None = None

        if task is not None and task is not asyncio.current_task():
            if not task.done():
                task.cancel()
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError as exc:
                cancelled = exc
            if task.done() and not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    logger.debug(
                        "Lease renew task ended with an error",
                        exc_info=(type(exc), exc, exc.__traceback__),
                    )

        delete_task = asyncio.ensure_future(
            self._client.eval(RELEASE_SCRIPT, 1, self.key, self.token)
        )
        delete_logged = False
        try:
            await asyncio.shield(delete_task)
        except asyncio.CancelledError as exc:
            cancelled = exc
            # Do not lose the already-issued compare-and-delete: let it finish
            # before propagating the caller's cancellation.
            try:
                await delete_task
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

    async def _renew_loop(self) -> None:
        while self._owned:
            await asyncio.sleep(self._renew_interval_s)
            if not self._owned:
                break
            try:
                renewed = await self._client.eval(
                    RENEW_SCRIPT, 1, self.key, self.token, self.ttl_ms
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "Could not renew lease %s; retrying on the next beat",
                    self.key,
                    exc_info=True,
                )
                continue
            if not renewed:
                self._lease_lost("expired or taken over before renewal")
                break

    def _lease_lost(self, reason: str) -> None:
        self._owned = False
        self._lost_event.set()
        logger.warning("Lease %s lost: %s", self.key, reason)
