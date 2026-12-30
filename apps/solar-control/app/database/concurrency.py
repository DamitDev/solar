"""PostgreSQL-backed concurrency policy storage (#102).

Stores named concurrency groups (per-model limit maps) and per-alias ideal
concurrency values, plus shared validation helpers for the maps carried on
API keys. Limits are always positive integers; API key overrides additionally
accept ``None`` to explicitly lift a group limit for that key.
"""

import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any, cast

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError

from .connection import get_session_factory, isolated_db_op
from .tables import ConcurrencyGroupRow, ConcurrencyIdealRow


def normalize_alias(value: Any) -> str:
    """Return a trimmed, non-empty model alias.

    Raises TypeError for a non-string value and ValueError when blank.
    """
    if not isinstance(value, str):
        raise TypeError("model alias must be a string")
    alias = value.strip()
    if not alias:
        raise ValueError("model alias must not be empty")
    return alias


def normalize_group_name(value: Any) -> str:
    """Return a trimmed, non-empty concurrency group name.

    Raises TypeError for a non-string value and ValueError when blank.
    """
    if not isinstance(value, str):
        raise TypeError("group name must be a string")
    name = value.strip()
    if not name:
        raise ValueError("group name must not be empty")
    return name


def normalize_group_id(value: Any) -> str:
    """Return a canonical UUID string for a concurrency group id.

    Raises TypeError for a non-string value and ValueError when the value is
    not a valid UUID.
    """
    if not isinstance(value, str):
        raise TypeError("group id must be a string")
    try:
        return str(uuid.UUID(value))
    except (AttributeError, ValueError) as exc:
        raise ValueError("group id must be a valid UUID") from exc


def _is_concurrency_group_name_duplicate_error(exc: IntegrityError) -> bool:
    """Whether an IntegrityError is the concurrency group unique name.

    When the driver exposes the structured Postgres error fields on
    ``exc.orig`` (asyncpg sets ``sqlstate`` and ``constraint_name``), the
    violation is classified from them: sqlstate ``23505`` on the
    ``concurrency_groups_name_key`` constraint. SQLAlchemy's asyncpg adapter
    copies only ``sqlstate`` onto its wrapper error and keeps the asyncpg error
    carrying ``constraint_name`` as the wrapper's ``__cause__``, so the cause
    is consulted when the wrapper lacks the field. Drivers and test doubles
    without those attributes fall back to the rendered text: Postgres reports
    the unique-name violation as ``duplicate key value violates unique
    constraint "concurrency_groups_name_key"``. An unnamed duplicate-key
    message (no constraint identifier) is also treated as that violation; a
    message naming any other constraint is not.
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
        if sqlstate != "23505":
            return False
        if constraint_name is not None:
            return constraint_name == "concurrency_groups_name_key"
    text = str(exc).lower()
    if "concurrency_groups_name_key" in text:
        return True
    if "duplicate key value" not in text:
        return False
    if "unique constraint" in text:
        # A message naming another constraint only identifies the group name
        # through the Postgres DETAIL line "Key (name)=(...)".
        return "key (name)" in text
    return not any(
        marker in text
        for marker in (
            "pkey",
            "primary key",
            "foreign key",
            "check constraint",
            "not-null",
            "not null",
        )
    )


def _validation_value(func: Callable[[Any], Any], value: Any) -> Any:
    """Run a normalizer, surfacing wrong-type input as ValueError."""
    try:
        return func(value)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


def _normalize_limit_map(value: Any, *, allow_null: bool) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError("limits must be a mapping of model alias to limit")
    normalized: dict[str, Any] = {}
    for raw_alias, raw_limit in value.items():
        alias = normalize_alias(raw_alias)
        if alias in normalized:
            raise ValueError(f"duplicate model alias after trimming: '{alias}'")
        if raw_limit is None:
            if not allow_null:
                raise ValueError(f"limit for '{alias}' must be a positive integer")
            normalized[alias] = None
            continue
        if (
            isinstance(raw_limit, bool)
            or not isinstance(raw_limit, int)
            or raw_limit < 1
        ):
            raise ValueError(f"limit for '{alias}' must be a positive integer")
        normalized[alias] = raw_limit
    return normalized


def normalize_limits_map(value: Any) -> dict[str, int]:
    """Validate a group/model limits map: non-empty alias keys, positive ints."""
    return cast(dict[str, int], _normalize_limit_map(value, allow_null=False))


def normalize_override_map(value: Any) -> dict[str, int | None]:
    """Validate an API key override map: positive ints or None (unlimited)."""
    return cast(dict[str, int | None], _normalize_limit_map(value, allow_null=True))


def validate_ideal(value: Any) -> int:
    """Return a positive integer ideal or raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("ideal must be a positive integer")
    return value


class ConcurrencyGroup(BaseModel):
    """A named concurrency policy: per-model concurrent request limits."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    limits: dict[str, int] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return cast(str, _validation_value(normalize_group_name, value))

    @field_validator("limits", mode="before")
    @classmethod
    def _limits(cls, value: Any) -> dict[str, int]:
        return cast(dict[str, int], _validation_value(normalize_limits_map, value))


class ConcurrencyIdeal(BaseModel):
    """Per-alias ideal concurrency consumed by the admission check."""

    alias: str
    ideal: int
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("alias")
    @classmethod
    def _alias(cls, value: str) -> str:
        return cast(str, _validation_value(normalize_alias, value))

    @field_validator("ideal", mode="before")
    @classmethod
    def _ideal(cls, value: Any) -> int:
        return validate_ideal(value)


class ConcurrencyGroupDB:
    """Database-backed concurrency group management."""

    def _session(self):
        return get_session_factory()()

    @staticmethod
    def _row_to_group(row: ConcurrencyGroupRow) -> ConcurrencyGroup:
        return ConcurrencyGroup(
            id=str(row.id),
            name=row.name,
            limits=dict(row.limits or {}),
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    @isolated_db_op
    async def list_all(self) -> list[ConcurrencyGroup]:
        async with self._session() as session:
            result = await session.execute(
                select(ConcurrencyGroupRow).order_by(ConcurrencyGroupRow.name)
            )
            return [self._row_to_group(row) for row in result.scalars()]

    @isolated_db_op
    async def get(self, group_id: str) -> ConcurrencyGroup | None:
        try:
            key = normalize_group_id(group_id)
        except (TypeError, ValueError):
            return None
        async with self._session() as session:
            row = await session.get(ConcurrencyGroupRow, key)
            return self._row_to_group(row) if row else None

    @isolated_db_op
    async def create(
        self, name: str, limits: dict[str, int] | None = None
    ) -> ConcurrencyGroup:
        group = ConcurrencyGroup(name=name, limits={} if limits is None else limits)
        now = datetime.now(timezone.utc)
        async with self._session() as session:
            row = ConcurrencyGroupRow(
                id=group.id,
                name=group.name,
                limits=group.limits,
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            try:
                await session.commit()
            except IntegrityError as exc:
                await session.rollback()
                if not _is_concurrency_group_name_duplicate_error(exc):
                    raise
                raise ValueError(
                    f"concurrency group '{group.name}' already exists"
                ) from exc
            await session.refresh(row)
            return self._row_to_group(row)

    @isolated_db_op
    async def update(
        self,
        group_id: str,
        *,
        name: str | None = None,
        limits: dict[str, int] | None = None,
    ) -> ConcurrencyGroup | None:
        values: dict[str, Any] = {}
        if name is not None:
            values["name"] = _validation_value(normalize_group_name, name)
        if limits is not None:
            values["limits"] = _validation_value(normalize_limits_map, limits)
        if not values:
            return await self.get(group_id)

        try:
            key = normalize_group_id(group_id)
        except (TypeError, ValueError):
            return None

        values["updated_at"] = datetime.now(timezone.utc)
        async with self._session() as session:
            try:
                result = await session.execute(
                    update(ConcurrencyGroupRow)
                    .where(ConcurrencyGroupRow.id == key)
                    .values(**values)
                    .returning(ConcurrencyGroupRow)
                )
                row = result.scalar_one_or_none()
                await session.commit()
            except IntegrityError as exc:
                await session.rollback()
                if not _is_concurrency_group_name_duplicate_error(exc):
                    raise
                detail = (
                    f"concurrency group '{values['name']}' already exists"
                    if "name" in values
                    else "concurrency group update conflicts with an existing group"
                )
                raise ValueError(detail) from exc
            return self._row_to_group(row) if row else None

    @isolated_db_op
    async def delete(self, group_id: str) -> bool:
        try:
            key = normalize_group_id(group_id)
        except (TypeError, ValueError):
            return False
        async with self._session() as session:
            result = await session.execute(
                delete(ConcurrencyGroupRow).where(ConcurrencyGroupRow.id == key)
            )
            await session.commit()
            return result.rowcount == 1


class ConcurrencyIdealDB:
    """Database-backed per-alias ideal concurrency management."""

    def _session(self):
        return get_session_factory()()

    @staticmethod
    def _row_to_ideal(row: ConcurrencyIdealRow) -> ConcurrencyIdeal:
        return ConcurrencyIdeal(
            alias=row.alias,
            ideal=row.ideal,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    @isolated_db_op
    async def list_all(self) -> list[ConcurrencyIdeal]:
        async with self._session() as session:
            result = await session.execute(
                select(ConcurrencyIdealRow).order_by(ConcurrencyIdealRow.alias)
            )
            return [self._row_to_ideal(row) for row in result.scalars()]

    @isolated_db_op
    async def get(self, alias: str) -> ConcurrencyIdeal | None:
        try:
            key = normalize_alias(alias)
        except (TypeError, ValueError):
            return None
        async with self._session() as session:
            row = await session.get(ConcurrencyIdealRow, key)
            return self._row_to_ideal(row) if row else None

    @isolated_db_op
    async def upsert(self, alias: str, ideal: int) -> ConcurrencyIdeal:
        key = cast(str, _validation_value(normalize_alias, alias))
        value = validate_ideal(ideal)
        now = datetime.now(timezone.utc)
        stmt = (
            pg_insert(ConcurrencyIdealRow)
            .values(
                alias=key,
                ideal=value,
                created_at=now,
                updated_at=now,
            )
            .on_conflict_do_update(
                index_elements=["alias"],
                set_={"ideal": value, "updated_at": now},
            )
            .returning(ConcurrencyIdealRow)
        )
        async with self._session() as session:
            result = await session.execute(stmt)
            row = result.scalar_one_or_none()
            await session.commit()
            if row is None:  # pragma: no cover - returning always yields the row
                row = await session.get(ConcurrencyIdealRow, key)
            return self._row_to_ideal(row)

    @isolated_db_op
    async def delete(self, alias: str) -> bool:
        try:
            key = normalize_alias(alias)
        except (TypeError, ValueError):
            return False
        async with self._session() as session:
            result = await session.execute(
                delete(ConcurrencyIdealRow).where(ConcurrencyIdealRow.alias == key)
            )
            await session.commit()
            return result.rowcount == 1


concurrency_group_db = ConcurrencyGroupDB()
concurrency_ideal_db = ConcurrencyIdealDB()
