"""PostgreSQL-backed intent CRUD operations (S-040)."""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import case, select

from app.models.intent import (
    IntentPhase,
    IntentResponse,
    IntentStatus,
    PlacementConstraints,
    ReconcileState,
    ResourceRequirements,
)

from ..validation import derive_gpu_count
from .connection import get_session_factory, isolated_db_op
from .tables import IntentRow


def _hydrate_resources(row: IntentRow) -> ResourceRequirements:
    """Hydrate a stored intent's resources, deriving ``gpu_count`` when absent.

    Intents stored before S-058 carry no ``gpu_count`` key in their
    ``resources`` JSON. Deriving the count here — from the stored backend
    (sglang ``tp_size``; vllm ``tensor_parallel_size`` /
    ``pipeline_parallel_size``; llama.cpp ``devices`` / ``tensor_split``)
    rather than via an Alembic backfill — also covers rows an older control
    replica writes during a rolling upgrade. Every consumer (reconciler,
    cold-start reservations, fleet validation, the API response) inherits
    the resolved count with one change of layer.
    """
    data = dict(row.resources or {})
    if data.get("gpu_count") is None:
        data["gpu_count"] = derive_gpu_count({"backend": row.backend or {}}) or 1
    return ResourceRequirements(**data)


class _Unset:
    """Marker for "argument not supplied", where None is a real value."""


_UNSET = _Unset()


class IntentDB:
    """Database-backed intent management."""

    def _session(self):
        return get_session_factory()()

    def _row_to_response(self, row: IntentRow) -> IntentResponse:
        status = row.status_json or {}
        return IntentResponse(
            id=str(row.id),
            alias=row.alias,
            model_source=row.model_source,
            replicas=row.replicas,
            priority=row.priority,
            strategy=row.strategy,
            backend=row.backend or {},
            placement=PlacementConstraints(**(row.placement or {})),
            resources=_hydrate_resources(row),
            metadata=row.metadata_ or {},
            status=IntentStatus(
                phase=IntentPhase(row.phase),
                reconcile=ReconcileState(row.reconcile),
                desired_replicas=row.replicas,
                observed_replicas=status.get("observed_replicas", 0),
                ready_replicas=status.get("ready_replicas", 0),
                updated_replicas=status.get("updated_replicas", 0),
                available=status.get("available", False),
                shortfall=status.get("shortfall", 0),
                replica_set=status.get("replica_set", []),
                conditions=status.get("conditions", []),
                strategy_progress=status.get("strategy_progress"),
                last_error=status.get("last_error"),
                spec_changed_at=status.get("spec_changed_at"),
                # C1: the drift circuit breaker only counts across ticks if
                # the persisted counter survives the reload. Without these the
                # breaker resets to 0 every tick and can never trip.
                drift_replace_attempts=status.get("drift_replace_attempts", 0),
                drift_unsettled_keys=status.get("drift_unsettled_keys", []),
                shortfall_reason=status.get("shortfall_reason"),
                created_at=row.created_at.isoformat() if row.created_at else None,
                updated_at=row.updated_at.isoformat() if row.updated_at else None,
                last_reconciled_at=(
                    row.last_reconciled_at.isoformat()
                    if row.last_reconciled_at
                    else None
                ),
                ready_at=row.ready_at.isoformat() if row.ready_at else None,
            ),
        )

    def _build_status_json(self) -> dict[str, Any]:
        """Build the initial status JSON for a new intent."""
        return {
            "observed_replicas": 0,
            "ready_replicas": 0,
            "updated_replicas": 0,
            "available": False,
            "shortfall": 0,
            "replica_set": [],
            "conditions": [],
            "strategy_progress": None,
            "last_error": None,
        }

    @isolated_db_op
    async def create_intent(
        self,
        *,
        alias: str,
        model_source: str,
        replicas: int,
        priority: str,
        strategy: str,
        backend: dict[str, Any],
        placement: dict[str, Any],
        resources: dict[str, Any],
        metadata: dict[str, str],
    ) -> IntentResponse:
        """Insert a new intent with phase='pending'."""
        now = datetime.now(timezone.utc)
        async with self._session() as session:
            row = IntentRow(
                alias=alias,
                model_source=model_source,
                replicas=replicas,
                priority=priority,
                strategy=strategy,
                backend=backend,
                placement=placement,
                resources=resources,
                metadata_=metadata,
                phase="pending",
                reconcile="idle",
                status_json=self._build_status_json(),
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return self._row_to_response(row)

    @isolated_db_op
    async def update_intent(
        self,
        intent_id: str,
        *,
        model_source: str,
        replicas: int,
        priority: str,
        strategy: str,
        backend: dict[str, Any],
        placement: dict[str, Any],
        resources: dict[str, Any],
        metadata: dict[str, str],
    ) -> IntentResponse | None:
        """Replace an intent's spec (S-044, §12.5 full-replace semantics).

        Returns None when the intent is unknown, already soft-deleted, or
        being deleted — a spec write must not resurrect a deleting intent.

        ``alias`` is immutable and therefore not a parameter.

        When the spec actually changes, the in-flight ``strategy_progress``
        is dropped so the next tick re-plans the rollout against the new
        spec instead of continuing toward the superseded target (§11.5.1),
        and ``spec_changed_at`` is stamped so the reconciler compares the
        full instance configuration until the replicas match again.
        """
        now = datetime.now(timezone.utc)
        async with self._session() as session:
            # Locked for the same reason as the status write below: a spec
            # change rewrites status_json from the copy read here, so an
            # unserialized read reverts whatever the tick in between recorded.
            row = await session.get(IntentRow, intent_id, with_for_update=True)
            if row is None or row.deleted_at is not None or row.phase == "deleting":
                return None

            spec_changed = (
                row.model_source != model_source
                or row.replicas != replicas
                or row.priority != priority
                or row.strategy != strategy
                or (row.backend or {}) != backend
                or (row.placement or {}) != placement
                or (row.resources or {}) != resources
                or (row.metadata_ or {}) != metadata
            )

            row.model_source = model_source
            row.replicas = replicas
            row.priority = priority
            row.strategy = strategy
            row.backend = backend
            row.placement = placement
            row.resources = resources
            row.metadata_ = metadata
            row.updated_at = now

            if spec_changed:
                status = dict(row.status_json or {})
                status["strategy_progress"] = None
                status["spec_changed_at"] = now.isoformat()
                # The recorded error belongs to the previous spec; the next
                # pass reports whatever the new one runs into.
                status["last_error"] = None
                # A new spec restarts the C1 drift circuit breaker: the
                # counter and the recorded mismatching keys are about the
                # *previous* drift vector.
                status["drift_replace_attempts"] = 0
                status["drift_unsettled_keys"] = []
                row.status_json = status

            await session.commit()
            await session.refresh(row)
            return self._row_to_response(row)

    @isolated_db_op
    async def get_intent(self, intent_id: str) -> IntentResponse | None:
        """Get a single intent by ID (excluding soft-deleted)."""
        async with self._session() as session:
            row = await session.get(IntentRow, intent_id)
            if row is None or row.deleted_at is not None:
                return None
            return self._row_to_response(row)

    @isolated_db_op
    async def get_intent_by_alias(self, alias: str) -> IntentResponse | None:
        """Get an active (non-deleted) intent by alias."""
        async with self._session() as session:
            result = await session.execute(
                select(IntentRow).where(
                    IntentRow.alias == alias,
                    IntentRow.deleted_at.is_(None),
                )
            )
            row = result.scalar_one_or_none()
            return self._row_to_response(row) if row else None

    @isolated_db_op
    async def list_intents(
        self,
        *,
        alias: str | None = None,
        priority: str | None = None,
        phase: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[IntentResponse]:
        """List active (non-deleted) intents with optional filters."""
        async with self._session() as session:
            stmt = select(IntentRow).where(IntentRow.deleted_at.is_(None))

            if alias:
                stmt = stmt.where(IntentRow.alias == alias)
            if priority:
                stmt = stmt.where(IntentRow.priority == priority)
            if phase:
                stmt = stmt.where(IntentRow.phase == phase)

            stmt = (
                stmt.order_by(IntentRow.created_at.desc()).limit(limit).offset(offset)
            )
            result = await session.execute(stmt)
            return [self._row_to_response(row) for row in result.scalars()]

    @isolated_db_op
    async def soft_delete_intent(
        self, intent_id: str, *, orphan: bool = False
    ) -> IntentResponse | None:
        """Transition an intent to 'deleting' so the reconciler cleans it up.

        The reconciler (S-041) will stop or disown managed instances, then
        transition the phase to 'deleted'.  ``deleted_at`` is set by
        ``update_status()`` once reconciliation confirms zero observed
        replicas — setting it here would exclude the intent from
        ``list_active_for_reconciliation()`` and block cleanup.

        If *orphan* is True, the reconciler will clear ownership markers
        instead of stopping managed instances.
        """
        now = datetime.now(timezone.utc)
        async with self._session() as session:
            row = await session.get(IntentRow, intent_id)
            if row is None or row.deleted_at is not None:
                return None
            row.phase = "deleting"
            row.updated_at = now
            # Store orphan flag in metadata so the reconciler can read it
            if orphan:
                meta = dict(row.metadata_ or {})
                meta["orphan"] = "true"
                row.metadata_ = meta
            await session.commit()
            await session.refresh(row)
            return self._row_to_response(row)

    @isolated_db_op
    async def list_active_for_reconciliation(self) -> list[IntentResponse]:
        """List all non-deleted intents, ordered by priority for reconciliation.

        Ordering gives higher-priority intents a head start when per-intent
        tasks are spawned, but it is best effort under the concurrent
        scheduler: independent tasks interleave, so production is not
        guaranteed to claim capacity before a lower-priority intent.
        """
        async with self._session() as session:
            stmt = (
                select(IntentRow)
                .where(IntentRow.deleted_at.is_(None))
                .order_by(
                    case(
                        (IntentRow.priority == "production", 0),
                        (IntentRow.priority == "staging", 1),
                        (IntentRow.priority == "ephemeral", 2),
                        else_=3,
                    ),
                    IntentRow.created_at.asc(),
                )
            )
            result = await session.execute(stmt)
            return [self._row_to_response(row) for row in result.scalars()]

    @isolated_db_op
    async def check_alias_conflict(
        self, alias: str, *, exclude_id: str | None = None
    ) -> bool:
        """Return True if an active (non-deleted) intent already uses this alias."""
        async with self._session() as session:
            stmt = select(IntentRow).where(
                IntentRow.alias == alias,
                IntentRow.deleted_at.is_(None),
            )
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
            if row is None:
                return False
            return not (exclude_id and str(row.id) == exclude_id)

    @isolated_db_op
    async def update_status(
        self,
        intent_id: str,
        *,
        phase: str | None = None,
        reconcile: str | None = None,
        status_json: dict[str, Any] | None = None,
        last_reconciled_at: datetime | None = None,
        ready_at: datetime | str | None = None,
        spec_version_seen: str | None | _Unset = _UNSET,
    ) -> IntentResponse | None:
        """Update an intent's status fields atomically.

        Only the provided non-None kwargs are written; all others are
        left unchanged.  Returns the updated intent or None if the
        intent is unknown or has already been soft-deleted.

        When *phase* transitions to ``"deleted"``, ``deleted_at`` is set
        automatically so ``list_active_for_reconciliation()`` excludes
        the intent from future reconciliation passes.

        *spec_version_seen* is the ``spec_changed_at`` the caller reconciled
        against. Because a whole status document is written at once, a pass
        that read the intent before an edit landed would otherwise erase the
        marker and the resets that edit just wrote — and the edit would be
        lost for good, since the marker is the only record that the replicas
        still have to be compared against the new spec. Pass it to keep the
        spec write's fields whenever the spec changed mid-pass.
        """
        now = datetime.now(timezone.utc)
        async with self._session() as session:
            # Locked, because the spec_version_seen guard below compares
            # against a value read here: an unlocked read lets a spec write
            # commit between it and this transaction's write, so the guard
            # sees "unchanged" and the whole status document — built before
            # that edit existed — erases the marker it just stamped.
            row = await session.get(IntentRow, intent_id, with_for_update=True)
            if row is None:
                return None
            # Once soft-deleted, status updates are rejected
            if row.deleted_at is not None:
                return None
            if phase is not None:
                # "deleting" is terminal: nothing but "deleted" may move it.
                # A stale reconcile pass (e.g. a settle-window status refresh
                # racing the DELETE) must never resurrect a deleting intent —
                # otherwise the reconciler recreates forever and the soft
                # delete never completes.
                if row.phase == "deleting" and phase != "deleted":
                    phase = "deleting"
                row.phase = phase
                # Auto-soft-delete when the reconciler confirms cleanup
                if phase == "deleted":
                    row.deleted_at = now
            if reconcile is not None:
                row.reconcile = reconcile
            if status_json is not None:
                stored = row.status_json or {}
                if (
                    not isinstance(spec_version_seen, _Unset)
                    and stored.get("spec_changed_at") != spec_version_seen
                ):
                    # Every field the spec write owns comes back off the row,
                    # not just the marker. This pass counted its drift and
                    # recorded its error against the *previous* spec, so
                    # keeping its versions hands the fresh edit the old
                    # vector's spent breaker — and the reconciler then refuses
                    # to roll out an edit that has never been attempted once.
                    status_json = dict(status_json)
                    status_json["spec_changed_at"] = stored.get("spec_changed_at")
                    status_json["strategy_progress"] = stored.get("strategy_progress")
                    status_json["last_error"] = stored.get("last_error")
                    status_json["drift_replace_attempts"] = stored.get(
                        "drift_replace_attempts", 0
                    )
                    status_json["drift_unsettled_keys"] = stored.get(
                        "drift_unsettled_keys", []
                    )
                row.status_json = status_json
            if last_reconciled_at is not None:
                row.last_reconciled_at = last_reconciled_at
            if ready_at is not None:
                if isinstance(ready_at, str):
                    ready_at = datetime.fromisoformat(ready_at)
                row.ready_at = ready_at
            row.updated_at = now
            await session.commit()
            await session.refresh(row)
            return self._row_to_response(row)


intent_db = IntentDB()
