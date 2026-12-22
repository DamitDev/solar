"""API key management routes (flat /api/api-keys)."""

import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.auth import invalidate_endpoint_cache
from app.database.api_keys import api_key_db
from app.database.concurrency import (
    concurrency_group_db,
    normalize_group_id,
    normalize_override_map,
)
from app.database.endpoints import endpoint_db
from app.services.concurrency_policy import invalidate_concurrency_policy

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api-keys", tags=["api-keys"])


def _validate_overrides(value: Any) -> dict[str, int | None]:
    if value is None:
        raise ValueError(
            "concurrency_overrides must be a mapping of model alias to limit"
        )
    try:
        return normalize_override_map(value)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


class ApiKeyCreate(BaseModel):
    endpoint_id: str
    name: str
    description: str | None = None
    concurrency_group_id: str | None = None
    concurrency_overrides: dict[str, int | None] = Field(default_factory=dict)

    @field_validator("concurrency_overrides", mode="before")
    @classmethod
    def _concurrency_overrides(cls, value: Any) -> dict[str, int | None]:
        return _validate_overrides(value)


class ApiKeyUpdate(BaseModel):
    """Partial update. Absent keys are left untouched.

    Presence is read from ``model_fields_set`` so that an explicit ``null``
    ``description`` clears the column while omitting the key preserves it.
    """

    name: str | None = None
    description: str | None = None
    enabled: bool | None = None
    endpoint_id: str | None = None
    concurrency_group_id: str | None = None
    concurrency_overrides: dict[str, int | None] | None = None

    @field_validator("concurrency_overrides", mode="before")
    @classmethod
    def _concurrency_overrides(cls, value: Any) -> dict[str, int | None]:
        return _validate_overrides(value)


async def _validate_concurrency_group(group_id: str | None) -> str | None:
    """Return the canonical group id, or raise 404 when it does not exist."""
    if group_id is None:
        return None
    group = await concurrency_group_db.get(group_id)
    if not group:
        raise HTTPException(status_code=404, detail="Concurrency group not found")
    try:
        return normalize_group_id(group_id)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=404, detail="Concurrency group not found"
        ) from exc


def _api_key_db_http_error(exc: Exception) -> HTTPException:
    message = str(exc)
    lowered = message.lower()
    if "concurrency group not found" in lowered:
        return HTTPException(status_code=404, detail="Concurrency group not found")
    if "unique" in lowered:
        return HTTPException(
            status_code=409,
            detail="Key name already exists for this endpoint",
        )
    return HTTPException(status_code=500, detail=message)


async def _emit_api_keys_update() -> None:
    """Emit the full API key list on /webui after any key mutation."""
    try:
        from app.socketio_app import sio

        keys = await api_key_db.list_all()
        await sio.emit(
            "api_keys_update",
            # JSON mode: ApiKey carries datetime fields and Socket.IO's
            # encoder is plain json.dumps.
            {"api_keys": [key.model_dump(mode="json") for key in keys]},
            namespace="/webui",
        )
    except Exception:
        logger.warning("Failed to emit api_keys_update", exc_info=True)


@router.get("")
async def list_api_keys(endpoint_id: str | None = None):
    if endpoint_id:
        ep = await endpoint_db.get_endpoint(endpoint_id)
        if not ep:
            raise HTTPException(status_code=404, detail="Endpoint not found")
        keys = await api_key_db.list_for_endpoint(endpoint_id)
    else:
        keys = await api_key_db.list_all()
    return [key.model_dump() for key in keys]


@router.post("")
async def create_api_key(data: ApiKeyCreate):
    ep = await endpoint_db.get_endpoint(data.endpoint_id)
    if not ep:
        raise HTTPException(status_code=404, detail="Endpoint not found")
    group_id = await _validate_concurrency_group(data.concurrency_group_id)
    try:
        key = await api_key_db.create(
            endpoint_id=data.endpoint_id,
            name=data.name,
            description=data.description,
            concurrency_group_id=group_id,
            concurrency_overrides=data.concurrency_overrides,
        )
    except Exception as e:
        raise _api_key_db_http_error(e) from e
    await invalidate_endpoint_cache()
    await invalidate_concurrency_policy()
    await _emit_api_keys_update()
    return key.model_dump()


@router.get("/{key_id}")
async def get_api_key(key_id: str):
    key = await api_key_db.get(key_id)
    if not key:
        raise HTTPException(status_code=404, detail="API key not found")
    return key.model_dump()


@router.put("/{key_id}")
async def update_api_key(key_id: str, data: ApiKeyUpdate):
    provided = data.model_fields_set
    kwargs: dict = {}
    if data.name is not None:
        kwargs["name"] = data.name
    if "description" in provided:
        kwargs["description"] = data.description
    if data.endpoint_id is not None:
        ep = await endpoint_db.get_endpoint(data.endpoint_id)
        if not ep:
            raise HTTPException(status_code=404, detail="Endpoint not found")
        kwargs["endpoint_id"] = data.endpoint_id
    if data.enabled is not None:
        kwargs["enabled"] = data.enabled
    if "concurrency_group_id" in provided:
        kwargs["concurrency_group_id"] = await _validate_concurrency_group(
            data.concurrency_group_id
        )
    if data.concurrency_overrides is not None:
        kwargs["concurrency_overrides"] = data.concurrency_overrides

    if not kwargs:
        key = await api_key_db.get(key_id)
    else:
        try:
            key = await api_key_db.update(key_id, **kwargs)
        except Exception as e:
            raise _api_key_db_http_error(e) from e
    if not key:
        raise HTTPException(status_code=404, detail="API key not found")
    await invalidate_endpoint_cache()
    await invalidate_concurrency_policy()
    await _emit_api_keys_update()
    return key.model_dump()


@router.post("/{key_id}/rotate")
async def rotate_api_key(key_id: str):
    key = await api_key_db.rotate(key_id)
    if not key:
        raise HTTPException(status_code=404, detail="API key not found")
    await invalidate_endpoint_cache()
    await _emit_api_keys_update()
    return key.model_dump()


@router.delete("/{key_id}")
async def delete_api_key(key_id: str):
    key = await api_key_db.get(key_id)
    if not key:
        raise HTTPException(status_code=404, detail="API key not found")
    await api_key_db.delete(key_id)
    await invalidate_endpoint_cache()
    await invalidate_concurrency_policy()
    await _emit_api_keys_update()
    return {"message": f"API key '{key.name}' deleted", "id": key_id}
