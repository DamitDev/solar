"""Tests for the /api/api-keys management router."""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.config import settings
from app.database.api_keys import ApiKey
from app.database.concurrency import ConcurrencyGroup
from app.routes.management.api_keys import (
    ApiKeyCreate,
    ApiKeyUpdate,
    create_api_key,
    delete_api_key,
    list_api_keys,
    rotate_api_key,
    update_api_key,
)

pytestmark = pytest.mark.anyio

MANAGEMENT_KEY = {"X-API-Key": settings.management_api_key}
GROUP_ID = "abcdef01-2345-6789-abcd-ef0123456789"


def _group():
    return ConcurrencyGroup(id=GROUP_ID, name="team-a", limits={"core": 2})


# The routes are driven with the real request models: partial updates key off
# ``model_fields_set``, so a hand-rolled stub with every attribute assigned
# would report fields as provided that a real request body never sent.


def _key(
    endpoint_id: str = "ep-1",
    key_id: str = "key-1",
    name: str = "default",
    concurrency_group_id: str | None = None,
    concurrency_overrides: dict[str, int | None] | None = None,
):
    return ApiKey(
        id=key_id,
        endpoint_id=endpoint_id,
        name=name,
        key="sk-test-123",
        enabled=True,
        concurrency_group_id=concurrency_group_id,
        concurrency_overrides=(
            {} if concurrency_overrides is None else concurrency_overrides
        ),
    )


@pytest.fixture(autouse=True)
def _noop_side_effects():
    """Keep cache invalidation and socket events inert in unit tests."""
    with (
        patch(
            "app.routes.management.api_keys.invalidate_endpoint_cache",
            new=AsyncMock(),
        ),
        patch(
            "app.routes.management.api_keys.invalidate_concurrency_policy",
            new=AsyncMock(),
        ) as policy_invalidation,
        patch("app.routes.management.api_keys._emit_api_keys_update", new=AsyncMock()),
    ):
        yield policy_invalidation


@pytest.fixture
def dbs():
    """The DB singletons used by the route handlers (AsyncMock so their
    attributes are awaitable)."""
    with (
        patch("app.routes.management.api_keys.endpoint_db", new=AsyncMock()) as mock_ep,
        patch(
            "app.routes.management.api_keys.api_key_db", new=AsyncMock()
        ) as mock_keys,
    ):
        yield mock_ep, mock_keys


@pytest.fixture
def concurrency_groups():
    with patch(
        "app.routes.management.api_keys.concurrency_group_db", new=AsyncMock()
    ) as mock_groups:
        yield mock_groups


async def test_list_api_keys(dbs, _noop_side_effects):
    _, mock_keys = dbs
    mock_keys.list_all.return_value = [_key(), _key("ep-2", "key-2", "secondary")]
    result = await list_api_keys()
    assert len(result) == 2
    assert result[0]["endpoint_id"] == "ep-1"
    _noop_side_effects.assert_not_awaited()


async def test_list_api_keys_filtered_by_endpoint(dbs, _noop_side_effects):
    mock_ep, mock_keys = dbs
    mock_ep.get_endpoint.return_value = object()
    mock_keys.list_for_endpoint.return_value = [_key()]
    result = await list_api_keys(endpoint_id="ep-1")
    mock_keys.list_for_endpoint.assert_awaited_once_with("ep-1")
    assert len(result) == 1
    _noop_side_effects.assert_not_awaited()


async def test_list_api_keys_unknown_endpoint_404(dbs, _noop_side_effects):
    mock_ep, _ = dbs
    mock_ep.get_endpoint.return_value = None
    with pytest.raises(HTTPException) as exc:
        await list_api_keys(endpoint_id="missing")
    assert exc.value.status_code == 404
    _noop_side_effects.assert_not_awaited()


async def test_create_api_key(dbs, _noop_side_effects):
    mock_ep, mock_keys = dbs
    mock_ep.get_endpoint.return_value = object()
    mock_keys.create.return_value = _key(name="ci")
    result = await create_api_key(
        ApiKeyCreate(endpoint_id="ep-1", name="ci", description="CI runner")
    )
    assert result["name"] == "ci"
    assert result["concurrency_group_id"] is None
    assert result["concurrency_overrides"] == {}
    mock_keys.create.assert_awaited()
    assert _noop_side_effects.await_count == 1


async def test_create_api_key_passes_concurrency_fields(
    dbs, concurrency_groups, _noop_side_effects
):
    mock_ep, mock_keys = dbs
    mock_ep.get_endpoint.return_value = object()
    concurrency_groups.get.return_value = _group()
    mock_keys.create.return_value = _key(
        name="ci",
        concurrency_group_id=GROUP_ID,
        concurrency_overrides={"core": 2, "wind": None},
    )
    result = await create_api_key(
        ApiKeyCreate(
            endpoint_id="ep-1",
            name="ci",
            concurrency_group_id=GROUP_ID,
            concurrency_overrides={"core": 2, "wind": None},
        )
    )
    assert result["concurrency_group_id"] == GROUP_ID
    assert result["concurrency_overrides"] == {"core": 2, "wind": None}
    concurrency_groups.get.assert_awaited_once_with(GROUP_ID)
    kwargs = mock_keys.create.await_args.kwargs
    assert kwargs["concurrency_group_id"] == GROUP_ID
    assert kwargs["concurrency_overrides"] == {"core": 2, "wind": None}
    assert _noop_side_effects.await_count == 1


@pytest.mark.parametrize(
    "raw_group_id",
    [
        "urn:uuid:" + GROUP_ID,
        "{" + GROUP_ID + "}",
        GROUP_ID.upper(),
    ],
)
async def test_create_api_key_canonicalizes_group_id(
    dbs, concurrency_groups, _noop_side_effects, raw_group_id
):
    mock_ep, mock_keys = dbs
    mock_ep.get_endpoint.return_value = object()
    concurrency_groups.get.return_value = _group()
    mock_keys.create.return_value = _key(concurrency_group_id=GROUP_ID)
    result = await create_api_key(
        ApiKeyCreate(
            endpoint_id="ep-1",
            name="ci",
            concurrency_group_id=raw_group_id,
        )
    )
    concurrency_groups.get.assert_awaited_once_with(raw_group_id)
    assert mock_keys.create.await_args.kwargs["concurrency_group_id"] == GROUP_ID
    assert result["concurrency_group_id"] == GROUP_ID
    assert _noop_side_effects.await_count == 1


async def test_create_api_key_unknown_group_404(
    dbs, concurrency_groups, _noop_side_effects
):
    mock_ep, mock_keys = dbs
    mock_ep.get_endpoint.return_value = object()
    concurrency_groups.get.return_value = None
    with pytest.raises(HTTPException) as exc:
        await create_api_key(
            ApiKeyCreate(
                endpoint_id="ep-1",
                name="ci",
                concurrency_group_id="missing-group",
            )
        )
    assert exc.value.status_code == 404
    assert exc.value.detail == "Concurrency group not found"
    concurrency_groups.get.assert_awaited_once_with("missing-group")
    mock_keys.create.assert_not_awaited()
    _noop_side_effects.assert_not_awaited()


async def test_create_api_key_unknown_endpoint_404(dbs, _noop_side_effects):
    mock_ep, _ = dbs
    mock_ep.get_endpoint.return_value = None
    with pytest.raises(HTTPException) as exc:
        await create_api_key(ApiKeyCreate(endpoint_id="ep-1", name="ci"))
    assert exc.value.status_code == 404
    _noop_side_effects.assert_not_awaited()


async def test_create_api_key_duplicate_name_409(dbs, _noop_side_effects):
    mock_ep, mock_keys = dbs
    mock_ep.get_endpoint.return_value = object()
    mock_keys.create.side_effect = Exception("duplicate key value violates unique")
    with pytest.raises(HTTPException) as exc:
        await create_api_key(ApiKeyCreate(endpoint_id="ep-1", name="ci"))
    assert exc.value.status_code == 409
    assert "already exists" in exc.value.detail
    _noop_side_effects.assert_not_awaited()


async def test_create_api_key_group_fk_race_maps_to_404(
    dbs, concurrency_groups, _noop_side_effects
):
    mock_ep, mock_keys = dbs
    mock_ep.get_endpoint.return_value = object()
    concurrency_groups.get.return_value = _group()
    mock_keys.create.side_effect = ValueError("Concurrency group not found")
    with pytest.raises(HTTPException) as exc:
        await create_api_key(
            ApiKeyCreate(endpoint_id="ep-1", name="ci", concurrency_group_id=GROUP_ID)
        )
    assert exc.value.status_code == 404
    assert exc.value.detail == "Concurrency group not found"
    _noop_side_effects.assert_not_awaited()


async def test_create_api_key_db_error_500(dbs, _noop_side_effects):
    mock_ep, mock_keys = dbs
    mock_ep.get_endpoint.return_value = object()
    mock_keys.create.side_effect = RuntimeError("boom")
    with pytest.raises(HTTPException) as exc:
        await create_api_key(ApiKeyCreate(endpoint_id="ep-1", name="ci"))
    assert exc.value.status_code == 500
    assert exc.value.detail == "boom"
    _noop_side_effects.assert_not_awaited()


async def test_update_api_key_rename(dbs, _noop_side_effects):
    _, mock_keys = dbs
    mock_keys.update.return_value = _key(name="new-name")
    result = await update_api_key("key-1", ApiKeyUpdate(name="new-name"))
    assert result["name"] == "new-name"
    assert mock_keys.update.await_args.kwargs["name"] == "new-name"
    assert "concurrency_group_id" not in mock_keys.update.await_args.kwargs
    assert "concurrency_overrides" not in mock_keys.update.await_args.kwargs
    assert _noop_side_effects.await_count == 1


async def test_update_api_key_sets_concurrency_group(
    dbs, concurrency_groups, _noop_side_effects
):
    _, mock_keys = dbs
    concurrency_groups.get.return_value = _group()
    mock_keys.update.return_value = _key(concurrency_group_id=GROUP_ID)
    result = await update_api_key("key-1", ApiKeyUpdate(concurrency_group_id=GROUP_ID))
    assert result["concurrency_group_id"] == GROUP_ID
    concurrency_groups.get.assert_awaited_once_with(GROUP_ID)
    assert mock_keys.update.await_args.kwargs["concurrency_group_id"] == GROUP_ID
    assert _noop_side_effects.await_count == 1


@pytest.mark.parametrize(
    "raw_group_id",
    [
        "urn:uuid:" + GROUP_ID,
        "{" + GROUP_ID + "}",
        GROUP_ID.upper(),
    ],
)
async def test_update_api_key_canonicalizes_group_id(
    dbs, concurrency_groups, _noop_side_effects, raw_group_id
):
    _, mock_keys = dbs
    concurrency_groups.get.return_value = _group()
    mock_keys.update.return_value = _key(concurrency_group_id=GROUP_ID)
    result = await update_api_key(
        "key-1", ApiKeyUpdate(concurrency_group_id=raw_group_id)
    )
    concurrency_groups.get.assert_awaited_once_with(raw_group_id)
    assert mock_keys.update.await_args.kwargs["concurrency_group_id"] == GROUP_ID
    assert result["concurrency_group_id"] == GROUP_ID
    assert _noop_side_effects.await_count == 1


async def test_update_api_key_clears_concurrency_group_explicit_null(
    dbs, concurrency_groups, _noop_side_effects
):
    _, mock_keys = dbs
    mock_keys.update.return_value = _key(concurrency_group_id=None)
    result = await update_api_key("key-1", ApiKeyUpdate(concurrency_group_id=None))
    assert result["concurrency_group_id"] is None
    concurrency_groups.get.assert_not_awaited()
    assert mock_keys.update.await_args.kwargs["concurrency_group_id"] is None
    assert _noop_side_effects.await_count == 1


async def test_update_api_key_unknown_group_404(
    dbs, concurrency_groups, _noop_side_effects
):
    _, mock_keys = dbs
    concurrency_groups.get.return_value = None
    with pytest.raises(HTTPException) as exc:
        await update_api_key(
            "key-1", ApiKeyUpdate(concurrency_group_id="missing-group")
        )
    assert exc.value.status_code == 404
    assert exc.value.detail == "Concurrency group not found"
    concurrency_groups.get.assert_awaited_once_with("missing-group")
    mock_keys.update.assert_not_awaited()
    _noop_side_effects.assert_not_awaited()


async def test_update_api_key_replaces_concurrency_overrides(
    dbs, concurrency_groups, _noop_side_effects
):
    _, mock_keys = dbs
    mock_keys.update.return_value = _key(
        concurrency_overrides={"core": 3, "wind": None}
    )
    result = await update_api_key(
        "key-1",
        ApiKeyUpdate(concurrency_overrides={"core": 3, "wind": None}),
    )
    assert result["concurrency_overrides"] == {"core": 3, "wind": None}
    concurrency_groups.get.assert_not_awaited()
    assert mock_keys.update.await_args.kwargs["concurrency_overrides"] == {
        "core": 3,
        "wind": None,
    }
    assert _noop_side_effects.await_count == 1


async def test_update_api_key_empty_overrides_replaces_map(dbs, _noop_side_effects):
    _, mock_keys = dbs
    mock_keys.update.return_value = _key(concurrency_overrides={})
    await update_api_key("key-1", ApiKeyUpdate(concurrency_overrides={}))
    assert mock_keys.update.await_args.kwargs["concurrency_overrides"] == {}
    assert _noop_side_effects.await_count == 1


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        (
            "post",
            "/api/api-keys",
            {
                "endpoint_id": "ep-1",
                "name": "ci",
                "concurrency_overrides": {"core": 0},
            },
        ),
        (
            "post",
            "/api/api-keys",
            {
                "endpoint_id": "ep-1",
                "name": "ci",
                "concurrency_overrides": {"core": True},
            },
        ),
        (
            "post",
            "/api/api-keys",
            {
                "endpoint_id": "ep-1",
                "name": "ci",
                "concurrency_overrides": None,
            },
        ),
        (
            "put",
            "/api/api-keys/key-1",
            {"concurrency_overrides": {"wind": -1}},
        ),
        ("put", "/api/api-keys/key-1", {"concurrency_overrides": None}),
    ],
)
def test_api_key_invalid_concurrency_overrides_422(method, path, payload):
    response = getattr(TestClient(_client_app()), method)(
        path, json=payload, headers=MANAGEMENT_KEY
    )
    assert response.status_code == 422


def _client_app():
    from app.main import app

    return app


async def test_update_api_key_description(dbs):
    _, mock_keys = dbs
    mock_keys.update.return_value = _key()
    await update_api_key("key-1", ApiKeyUpdate(description="updated"))
    assert mock_keys.update.await_args.kwargs["description"] == "updated"


async def test_update_api_key_clears_description_when_explicitly_null(dbs):
    _, mock_keys = dbs
    mock_keys.update.return_value = _key()
    await update_api_key("key-1", ApiKeyUpdate(description=None))
    assert mock_keys.update.await_args.kwargs["description"] is None


async def test_update_api_key_omitted_description_is_untouched(dbs):
    _, mock_keys = dbs
    mock_keys.update.return_value = _key()
    await update_api_key("key-1", ApiKeyUpdate(name="renamed"))
    assert "description" not in mock_keys.update.await_args.kwargs


async def test_update_api_key_toggle_enabled(dbs):
    _, mock_keys = dbs
    mock_keys.update.return_value = _key()
    await update_api_key("key-1", ApiKeyUpdate(enabled=False))
    assert mock_keys.update.await_args.kwargs["enabled"] is False


async def test_update_api_key_reassign_endpoint(dbs):
    mock_ep, mock_keys = dbs
    mock_ep.get_endpoint.return_value = object()
    mock_keys.update.return_value = _key("ep-2")
    await update_api_key("key-1", ApiKeyUpdate(endpoint_id="ep-2"))
    mock_ep.get_endpoint.assert_awaited_once_with("ep-2")
    assert mock_keys.update.await_args.kwargs["endpoint_id"] == "ep-2"


async def test_update_api_key_reassign_missing_endpoint_404(dbs):
    mock_ep, _ = dbs
    mock_ep.get_endpoint.return_value = None
    with pytest.raises(HTTPException) as exc:
        await update_api_key("key-1", ApiKeyUpdate(endpoint_id="ep-2"))
    assert exc.value.status_code == 404


async def test_update_api_key_conflict_409(dbs, _noop_side_effects):
    _, mock_keys = dbs
    mock_keys.update.side_effect = Exception("unique constraint")
    with pytest.raises(HTTPException) as exc:
        await update_api_key("key-1", ApiKeyUpdate(name="taken"))
    assert exc.value.status_code == 409
    _noop_side_effects.assert_not_awaited()


async def test_update_api_key_not_found(dbs, _noop_side_effects):
    _, mock_keys = dbs
    mock_keys.update.return_value = None
    with pytest.raises(HTTPException) as exc:
        await update_api_key("nope", ApiKeyUpdate(name="x"))
    assert exc.value.status_code == 404
    _noop_side_effects.assert_not_awaited()


async def test_update_api_key_group_fk_race_maps_to_404(
    dbs, concurrency_groups, _noop_side_effects
):
    _, mock_keys = dbs
    concurrency_groups.get.return_value = _group()
    mock_keys.update.side_effect = ValueError("Concurrency group not found")
    with pytest.raises(HTTPException) as exc:
        await update_api_key("key-1", ApiKeyUpdate(concurrency_group_id=GROUP_ID))
    assert exc.value.status_code == 404
    assert exc.value.detail == "Concurrency group not found"
    _noop_side_effects.assert_not_awaited()


async def test_update_api_key_db_error_500(dbs, _noop_side_effects):
    _, mock_keys = dbs
    mock_keys.update.side_effect = RuntimeError("boom")
    with pytest.raises(HTTPException) as exc:
        await update_api_key("key-1", ApiKeyUpdate(name="renamed"))
    assert exc.value.status_code == 500
    assert exc.value.detail == "boom"
    _noop_side_effects.assert_not_awaited()


async def test_rotate_api_key(dbs, _noop_side_effects):
    _, mock_keys = dbs
    rotated = _key()
    rotated.key = "sk-new-material"
    mock_keys.rotate.return_value = rotated
    result = await rotate_api_key("key-1")
    assert result["key"] == "sk-new-material"
    mock_keys.rotate.assert_awaited_once_with("key-1")
    _noop_side_effects.assert_not_awaited()


async def test_rotate_missing_key_404(dbs, _noop_side_effects):
    _, mock_keys = dbs
    mock_keys.rotate.return_value = None
    with pytest.raises(HTTPException) as exc:
        await rotate_api_key("nope")
    assert exc.value.status_code == 404
    _noop_side_effects.assert_not_awaited()


async def test_delete_api_key(dbs, _noop_side_effects):
    _, mock_keys = dbs
    mock_keys.get.return_value = _key(name="primary-key")
    result = await delete_api_key("key-1")
    assert result["id"] == "key-1"
    mock_keys.delete.assert_awaited_once_with("key-1")
    assert _noop_side_effects.await_count == 1


async def test_delete_missing_key_404(dbs, _noop_side_effects):
    _, mock_keys = dbs
    mock_keys.get.return_value = None
    with pytest.raises(HTTPException) as exc:
        await delete_api_key("nope")
    assert exc.value.status_code == 404
    _noop_side_effects.assert_not_awaited()
