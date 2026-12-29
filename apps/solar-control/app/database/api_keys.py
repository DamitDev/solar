"""PostgreSQL-backed API key CRUD operations using SQLAlchemy ORM.

Keys belong to exactly one endpoint (``endpoint_id`` NOT NULL, CASCADE
delete). An endpoint can hold many keys; telemetry stays attributed to the
endpoint, and per-key visibility comes from ``last_used_at``.
"""

import secrets
import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError

from .concurrency import normalize_override_map
from .connection import get_session_factory, isolated_db_op
from .tables import ApiKeyRow


class ApiKey(BaseModel):
    """A credential for one API endpoint."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    endpoint_id: str
    name: str
    key: str = Field(default_factory=lambda: f"sk-{secrets.token_urlsafe(32)}")
    description: str | None = None
    enabled: bool = True
    concurrency_group_id: str | None = None
    concurrency_overrides: dict[str, int | None] = Field(default_factory=dict)
    last_used_at: datetime | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("concurrency_overrides", mode="before")
    @classmethod
    def _concurrency_overrides(cls, value):
        try:
            return normalize_override_map(value)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc


_UNSET = object()


def _is_concurrency_group_fk_error(exc: IntegrityError) -> bool:
    """Whether an IntegrityError is the concurrency group foreign key.

    When the driver exposes the structured Postgres error fields on
    ``exc.orig`` (asyncpg sets ``sqlstate`` and ``constraint_name``), the
    violation is classified from them: sqlstate ``23503`` on the
    ``api_keys_concurrency_group_id_fkey`` constraint. SQLAlchemy's asyncpg
    adapter copies only ``sqlstate`` onto its wrapper error and keeps the
    asyncpg error carrying ``constraint_name`` as the wrapper's ``__cause__``,
    so the cause is consulted when the wrapper lacks the field. Drivers and
    test doubles without those attributes fall back to the rendered text, where
    Postgres reports the violation as ``insert or update on table "api_keys"
    violates foreign key constraint "api_keys_concurrency_group_id_fkey"``.
    """
    orig = getattr(exc, "orig", None)
    sqlstate = getattr(orig, "sqlstate", None)
    constraint_name = getattr(orig, "constraint_name", None)
    if constraint_name is None:
        cause = getattr(orig, "__cause__", None)
        if sqlstate is None:
            sqlstate = getattr(cause, "sqlstate", None)
        constraint_name = getattr(cause, "constraint_name", None)
    if sqlstate is not None:
        if sqlstate != "23503":
            return False
        if constraint_name is not None:
            return constraint_name == "api_keys_concurrency_group_id_fkey"
    text = str(exc).lower()
    return "foreign key" in text and "concurrency_group_id" in text


def api_key_from_row(row: ApiKeyRow) -> ApiKey:
    """Map an ApiKeyRow to the ApiKey model (single field-mapping source)."""
    return ApiKey(
        id=str(row.id),
        endpoint_id=str(row.endpoint_id),
        name=row.name,
        key=row.key,
        description=row.description,
        enabled=row.enabled,
        concurrency_group_id=(
            str(row.concurrency_group_id) if row.concurrency_group_id else None
        ),
        concurrency_overrides=dict(row.concurrency_overrides or {}),
        last_used_at=row.last_used_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


class ApiKeyDB:
    """Database-backed API key management."""

    def _session(self):
        return get_session_factory()()

    def _row_to_key(self, row: ApiKeyRow) -> ApiKey:
        return api_key_from_row(row)

    @isolated_db_op
    async def create(
        self,
        endpoint_id: str,
        name: str,
        *,
        description: str | None = None,
        key: str | None = None,
        concurrency_group_id: str | None = None,
        concurrency_overrides: dict[str, int | None] | None = None,
    ) -> ApiKey:
        ak = ApiKey(
            endpoint_id=endpoint_id,
            name=name,
            description=description,
            concurrency_group_id=concurrency_group_id,
            concurrency_overrides=(
                {} if concurrency_overrides is None else concurrency_overrides
            ),
        )
        if key:
            ak.key = key
        async with self._session() as session:
            session.add(
                ApiKeyRow(
                    id=ak.id,
                    endpoint_id=ak.endpoint_id,
                    name=ak.name,
                    key=ak.key,
                    description=ak.description,
                    enabled=ak.enabled,
                    concurrency_group_id=ak.concurrency_group_id,
                    concurrency_overrides=ak.concurrency_overrides,
                    created_at=ak.created_at,
                    updated_at=ak.updated_at,
                )
            )
            try:
                await session.commit()
            except IntegrityError as exc:
                await session.rollback()
                if _is_concurrency_group_fk_error(exc):
                    raise ValueError("Concurrency group not found") from exc
                raise
        return ak

    @isolated_db_op
    async def get(self, key_id: str) -> ApiKey | None:
        async with self._session() as session:
            row = await session.get(ApiKeyRow, key_id)
            return self._row_to_key(row) if row else None

    @isolated_db_op
    async def get_by_key(self, key: str) -> ApiKey | None:
        async with self._session() as session:
            result = await session.execute(
                select(ApiKeyRow).where(ApiKeyRow.key == key)
            )
            row = result.scalar_one_or_none()
            return self._row_to_key(row) if row else None

    @isolated_db_op
    async def list_for_endpoint(self, endpoint_id: str) -> list[ApiKey]:
        async with self._session() as session:
            result = await session.execute(
                select(ApiKeyRow)
                .where(ApiKeyRow.endpoint_id == endpoint_id)
                .order_by(ApiKeyRow.created_at)
            )
            return [self._row_to_key(row) for row in result.scalars()]

    @isolated_db_op
    async def list_all(self) -> list[ApiKey]:
        async with self._session() as session:
            result = await session.execute(
                select(ApiKeyRow).order_by(ApiKeyRow.created_at)
            )
            return [self._row_to_key(row) for row in result.scalars()]

    @isolated_db_op
    async def update(
        self,
        key_id: str,
        *,
        name: str | None = None,
        description: str | None = _UNSET,  # type: ignore[assignment]
        enabled: bool | None = None,
        endpoint_id: str | None = None,
        concurrency_group_id: str | None = _UNSET,  # type: ignore[assignment]
        concurrency_overrides: (
            dict[str, int | None] | None
        ) = _UNSET,  # type: ignore[assignment]
    ) -> ApiKey | None:
        values: dict = {}
        if name is not None:
            values["name"] = name
        if description is not _UNSET:
            values["description"] = description
        if enabled is not None:
            values["enabled"] = enabled
        if endpoint_id is not None:
            values["endpoint_id"] = endpoint_id
        if concurrency_group_id is not _UNSET:
            values["concurrency_group_id"] = concurrency_group_id
        if concurrency_overrides is not _UNSET:
            try:
                values["concurrency_overrides"] = normalize_override_map(
                    concurrency_overrides
                )
            except TypeError as exc:
                raise ValueError(str(exc)) from exc

        if not values:
            return await self.get(key_id)

        values["updated_at"] = datetime.now(timezone.utc)

        async with self._session() as session:
            try:
                result = await session.execute(
                    update(ApiKeyRow)
                    .where(ApiKeyRow.id == key_id)
                    .values(**values)
                    .returning(ApiKeyRow)
                )
                row = result.scalar_one_or_none()
                await session.commit()
            except IntegrityError as exc:
                await session.rollback()
                if _is_concurrency_group_fk_error(exc):
                    raise ValueError("Concurrency group not found") from exc
                raise
            return self._row_to_key(row) if row else None

    @isolated_db_op
    async def rotate(self, key_id: str) -> ApiKey | None:
        """Replace the key material; every other field is left untouched."""
        new_key = f"sk-{secrets.token_urlsafe(32)}"
        async with self._session() as session:
            result = await session.execute(
                update(ApiKeyRow)
                .where(ApiKeyRow.id == key_id)
                .values(key=new_key, updated_at=datetime.now(timezone.utc))
                .returning(ApiKeyRow)
            )
            row = result.scalar_one_or_none()
            await session.commit()
            return self._row_to_key(row) if row else None

    @isolated_db_op
    async def delete(self, key_id: str) -> bool:
        async with self._session() as session:
            result = await session.execute(
                delete(ApiKeyRow).where(ApiKeyRow.id == key_id)
            )
            await session.commit()
            return result.rowcount == 1

    @isolated_db_op
    async def touch_last_used(self, key_id: str) -> None:
        """Stamp ``last_used_at`` without bumping ``updated_at``."""
        async with self._session() as session:
            await session.execute(
                update(ApiKeyRow)
                .where(ApiKeyRow.id == key_id)
                .values(last_used_at=func.now())
            )
            await session.commit()


api_key_db = ApiKeyDB()
