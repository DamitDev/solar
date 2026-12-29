"""Concurrency policy management routes (#102).

Groups:
GET    /api/concurrency/groups
POST   /api/concurrency/groups
GET    /api/concurrency/groups/{group_id}
PUT    /api/concurrency/groups/{group_id}
DELETE /api/concurrency/groups/{group_id}

Ideals:
GET    /api/concurrency/ideals
PUT    /api/concurrency/ideals/{alias:path}
DELETE /api/concurrency/ideals/{alias:path}

Load:
GET    /api/concurrency/load
"""

import logging
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.database.concurrency import (
    ConcurrencyGroup,
    ConcurrencyIdeal,
    concurrency_group_db,
    concurrency_ideal_db,
    normalize_alias,
    normalize_group_name,
    normalize_limits_map,
    validate_ideal,
)
from app.redis_state import concurrency_store, registry_store
from app.services.concurrency_policy import invalidate_concurrency_policy

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/concurrency", tags=["concurrency"])


def _validate_request_name(value: Any) -> str:
    try:
        return normalize_group_name(value)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


def _validate_request_limits(value: Any) -> dict[str, int]:
    if value is None:
        raise ValueError("limits must be a mapping of model alias to limit")
    try:
        return normalize_limits_map(value)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


class ConcurrencyGroupCreate(BaseModel):
    name: str
    limits: dict[str, int] = Field(default_factory=dict)

    @field_validator("name", mode="before")
    @classmethod
    def _name(cls, value: Any) -> str:
        return _validate_request_name(value)

    @field_validator("limits", mode="before")
    @classmethod
    def _limits(cls, value: Any) -> dict[str, int]:
        return _validate_request_limits(value)


class ConcurrencyGroupUpdate(BaseModel):
    """Partial update. Omitted fields are left untouched."""

    name: str | None = None
    limits: dict[str, int] | None = None

    @field_validator("name", mode="before")
    @classmethod
    def _name(cls, value: Any) -> str:
        return _validate_request_name(value)

    @field_validator("limits", mode="before")
    @classmethod
    def _limits(cls, value: Any) -> dict[str, int]:
        return _validate_request_limits(value)


class ConcurrencyIdealUpsert(BaseModel):
    ideal: int

    @field_validator("ideal", mode="before")
    @classmethod
    def _ideal(cls, value: Any) -> int:
        return validate_ideal(value)


class ConcurrencyLoadEntry(BaseModel):
    alias: str
    active: int
    ideal: int | None = None


class ConcurrencyLoadResponse(BaseModel):
    generated_at: datetime
    models: list[ConcurrencyLoadEntry]


def _group_not_found(group_id: str) -> HTTPException:
    return HTTPException(
        status_code=404, detail=f"Concurrency group '{group_id}' not found"
    )


def _ideal_not_found(alias: str) -> HTTPException:
    return HTTPException(
        status_code=404, detail=f"Concurrency ideal '{alias}' not found"
    )


def _require_alias(alias: str) -> str:
    try:
        return normalize_alias(alias)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/groups", response_model=list[ConcurrencyGroup])
async def list_concurrency_groups() -> list[ConcurrencyGroup]:
    return await concurrency_group_db.list_all()


@router.post("/groups", response_model=ConcurrencyGroup, status_code=201)
async def create_concurrency_group(
    body: ConcurrencyGroupCreate,
) -> ConcurrencyGroup:
    try:
        group = await concurrency_group_db.create(name=body.name, limits=body.limits)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    await invalidate_concurrency_policy()
    return group


@router.get("/groups/{group_id}", response_model=ConcurrencyGroup)
async def get_concurrency_group(group_id: str) -> ConcurrencyGroup:
    group = await concurrency_group_db.get(group_id)
    if not group:
        raise _group_not_found(group_id)
    return group


@router.put("/groups/{group_id}", response_model=ConcurrencyGroup)
async def update_concurrency_group(
    group_id: str, body: ConcurrencyGroupUpdate
) -> ConcurrencyGroup:
    kwargs: dict[str, Any] = {}
    if body.name is not None:
        kwargs["name"] = body.name
    if body.limits is not None:
        kwargs["limits"] = body.limits
    try:
        group = await concurrency_group_db.update(group_id, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not group:
        raise _group_not_found(group_id)
    await invalidate_concurrency_policy()
    return group


@router.delete("/groups/{group_id}")
async def delete_concurrency_group(group_id: str) -> dict:
    if not await concurrency_group_db.delete(group_id):
        raise _group_not_found(group_id)
    await invalidate_concurrency_policy()
    return {"message": f"Concurrency group '{group_id}' deleted", "id": group_id}


@router.get("/ideals", response_model=list[ConcurrencyIdeal])
async def list_concurrency_ideals() -> list[ConcurrencyIdeal]:
    return await concurrency_ideal_db.list_all()


@router.put("/ideals/{alias:path}", response_model=ConcurrencyIdeal)
async def upsert_concurrency_ideal(
    alias: str, body: ConcurrencyIdealUpsert
) -> ConcurrencyIdeal:
    normalized = _require_alias(alias)
    ideal = await concurrency_ideal_db.upsert(normalized, body.ideal)
    await invalidate_concurrency_policy()
    return ideal


@router.delete("/ideals/{alias:path}")
async def delete_concurrency_ideal(alias: str) -> dict:
    normalized = _require_alias(alias)
    if not await concurrency_ideal_db.delete(normalized):
        raise _ideal_not_found(normalized)
    await invalidate_concurrency_policy()
    return {"message": f"Concurrency ideal '{normalized}' deleted", "alias": normalized}


async def _registry_aliases() -> set[str]:
    try:
        registry = await registry_store.get_registry()
    except Exception as exc:  # noqa: BLE001 - degraded page must still render
        logger.warning("Concurrency load: failed to read registry: %s", exc)
        return set()
    return {alias for alias, instances in registry.items() if instances}


async def _model_active() -> dict[str, int]:
    try:
        return await concurrency_store.list_model_active()
    except Exception as exc:  # noqa: BLE001 - degraded page must still render
        logger.warning("Concurrency load: failed to read active counters: %s", exc)
        return {}


async def _ideal_map() -> dict[str, int]:
    try:
        return {
            ideal.alias: ideal.ideal for ideal in await concurrency_ideal_db.list_all()
        }
    except Exception as exc:  # noqa: BLE001 - degraded page must still render
        logger.warning("Concurrency load: failed to read ideals: %s", exc)
        return {}


async def _group_aliases() -> set[str]:
    try:
        groups = await concurrency_group_db.list_all()
    except Exception as exc:  # noqa: BLE001 - degraded page must still render
        logger.warning("Concurrency load: failed to read group limits: %s", exc)
        return set()
    aliases: set[str] = set()
    for group in groups:
        aliases.update(group.limits)
    return aliases


@router.get("/load", response_model=ConcurrencyLoadResponse)
async def get_concurrency_load() -> ConcurrencyLoadResponse:
    active = await _model_active()
    ideals = await _ideal_map()
    group_aliases = await _group_aliases()
    registry_aliases = await _registry_aliases()
    aliases = set(active) | set(ideals) | group_aliases | registry_aliases
    return ConcurrencyLoadResponse(
        generated_at=datetime.now(timezone.utc),
        models=[
            ConcurrencyLoadEntry(
                alias=alias,
                active=active.get(alias, 0),
                ideal=ideals.get(alias),
            )
            for alias in sorted(aliases)
        ],
    )
