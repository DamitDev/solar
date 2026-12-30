"""Tests for the /api/concurrency management router (#102)."""

import logging
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.database.concurrency import ConcurrencyGroup, ConcurrencyIdeal

MANAGEMENT_KEY = {"X-API-Key": settings.management_api_key}
GROUP_ID = "00000000-0000-0000-0000-000000000001"
GROUP_DB = "app.routes.management.concurrency.concurrency_group_db"
IDEAL_DB = "app.routes.management.concurrency.concurrency_ideal_db"
STORE = "app.routes.management.concurrency.concurrency_store"
REGISTRY = "app.routes.management.concurrency.registry_store"
VIRTUAL_DB = "app.database.virtual_models.virtual_model_db"
INVALIDATE = "app.routes.management.concurrency.invalidate_concurrency_policy"

ROUTE_CASES = [
    ("get", "/api/concurrency/groups", None),
    ("post", "/api/concurrency/groups", {"name": "team-a"}),
    ("get", f"/api/concurrency/groups/{GROUP_ID}", None),
    ("put", f"/api/concurrency/groups/{GROUP_ID}", {"name": "renamed"}),
    ("delete", f"/api/concurrency/groups/{GROUP_ID}", None),
    ("get", "/api/concurrency/ideals", None),
    ("put", "/api/concurrency/ideals/core", {"ideal": 8}),
    ("delete", "/api/concurrency/ideals/core", None),
    ("get", "/api/concurrency/load", None),
]


def _client(*, raise_server_exceptions: bool = True) -> TestClient:
    from app.main import app

    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


def _group(name: str = "team-a", limits=None, group_id: str = GROUP_ID):
    return ConcurrencyGroup(id=group_id, name=name, limits=limits or {})


def _ideal(alias: str = "core", ideal: int = 8):
    return ConcurrencyIdeal(alias=alias, ideal=ideal)


@pytest.fixture
def client():
    return _client()


@pytest.fixture
def error_client():
    """Client that returns a 500 response instead of raising server errors."""
    return _client(raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def invalidation():
    with patch(INVALIDATE, new=AsyncMock()) as mock:
        yield mock


class TestGroupRoutes:
    def test_list_groups(self, client, invalidation):
        groups = [_group("team-a", {"core": 2}), _group("team-b", {"wind": 5}, "g-2")]
        with patch(
            f"{GROUP_DB}.list_all", new=AsyncMock(return_value=groups)
        ) as list_all:
            response = client.get("/api/concurrency/groups", headers=MANAGEMENT_KEY)
        assert response.status_code == 200
        data = response.json()
        assert [item["name"] for item in data] == ["team-a", "team-b"]
        assert data[0]["limits"] == {"core": 2}
        list_all.assert_awaited_once_with()
        invalidation.assert_not_awaited()

    def test_get_group(self, client, invalidation):
        group = _group("team-a", {"core": 2})
        with patch(f"{GROUP_DB}.get", new=AsyncMock(return_value=group)) as get_group:
            response = client.get(
                f"/api/concurrency/groups/{GROUP_ID}", headers=MANAGEMENT_KEY
            )
        assert response.status_code == 200
        assert response.json()["name"] == "team-a"
        get_group.assert_awaited_once_with(GROUP_ID)
        invalidation.assert_not_awaited()

    def test_get_group_missing_404(self, client, invalidation):
        with patch(f"{GROUP_DB}.get", new=AsyncMock(return_value=None)):
            response = client.get(
                f"/api/concurrency/groups/{GROUP_ID}", headers=MANAGEMENT_KEY
            )
        assert response.status_code == 404
        invalidation.assert_not_awaited()

    def test_create_group(self, client, invalidation):
        group = _group("team-a", {"core": 2})
        with patch(f"{GROUP_DB}.create", new=AsyncMock(return_value=group)) as create:
            response = client.post(
                "/api/concurrency/groups",
                json={"name": "team-a", "limits": {"core": 2}},
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "team-a"
        assert data["limits"] == {"core": 2}
        create.assert_awaited_once_with(name="team-a", limits={"core": 2})
        assert invalidation.await_count == 1

    def test_create_group_duplicate_name_409(self, client, invalidation):
        with patch(
            f"{GROUP_DB}.create",
            new=AsyncMock(
                side_effect=ValueError("concurrency group 'team-a' already exists")
            ),
        ):
            response = client.post(
                "/api/concurrency/groups",
                json={"name": "team-a"},
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 409
        assert "already exists" in response.json()["detail"]
        invalidation.assert_not_awaited()

    @pytest.mark.parametrize(
        "payload",
        [
            {"limits": {"core": 1}},
            {"name": "", "limits": {}},
            {"name": "   "},
            {"name": "team-a", "limits": {"core": 0}},
            {"name": "team-a", "limits": {"core": -1}},
            {"name": "team-a", "limits": {"core": True}},
            {"name": "team-a", "limits": {"": 2}},
            {"name": "team-a", "limits": {"core": 1, " core ": 2}},
            {"name": "team-a", "limits": "core"},
            {"name": "team-a", "limits": None},
        ],
    )
    def test_create_group_invalid_payload_422(self, client, payload, invalidation):
        with patch(f"{GROUP_DB}.create", new=AsyncMock()) as create:
            response = client.post(
                "/api/concurrency/groups", json=payload, headers=MANAGEMENT_KEY
            )
        assert response.status_code == 422
        create.assert_not_awaited()
        invalidation.assert_not_awaited()

    def test_update_group_partial_name(self, client, invalidation):
        updated = _group("renamed", {"core": 2})
        with patch(f"{GROUP_DB}.update", new=AsyncMock(return_value=updated)) as update:
            response = client.put(
                f"/api/concurrency/groups/{GROUP_ID}",
                json={"name": "renamed"},
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 200
        assert response.json()["name"] == "renamed"
        update.assert_awaited_once_with(GROUP_ID, name="renamed")
        assert invalidation.await_count == 1

    def test_update_group_replaces_limits_map(self, client, invalidation):
        updated = _group("team-a", {"wind": 3})
        with patch(f"{GROUP_DB}.update", new=AsyncMock(return_value=updated)) as update:
            response = client.put(
                f"/api/concurrency/groups/{GROUP_ID}",
                json={"limits": {"wind": 3}},
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 200
        assert response.json()["limits"] == {"wind": 3}
        update.assert_awaited_once_with(GROUP_ID, limits={"wind": 3})
        assert invalidation.await_count == 1

    def test_update_group_empty_limits_clears_map(self, client, invalidation):
        updated = _group("team-a", {})
        with patch(f"{GROUP_DB}.update", new=AsyncMock(return_value=updated)) as update:
            response = client.put(
                f"/api/concurrency/groups/{GROUP_ID}",
                json={"limits": {}},
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 200
        assert response.json()["limits"] == {}
        update.assert_awaited_once_with(GROUP_ID, limits={})
        assert invalidation.await_count == 1

    def test_update_group_empty_body_returns_existing(self, client, invalidation):
        existing = _group("team-a", {"core": 2})
        with patch(
            f"{GROUP_DB}.update", new=AsyncMock(return_value=existing)
        ) as update:
            response = client.put(
                f"/api/concurrency/groups/{GROUP_ID}",
                json={},
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 200
        assert response.json()["name"] == "team-a"
        update.assert_awaited_once_with(GROUP_ID)
        assert invalidation.await_count == 1

    @pytest.mark.parametrize(
        "payload",
        [
            {"name": None},
            {"name": "   "},
            {"limits": None},
            {"limits": {"core": 0}},
            {"limits": {"core": False}},
            {"limits": {" ": 1}},
        ],
    )
    def test_update_group_invalid_payload_422(self, client, payload, invalidation):
        with patch(f"{GROUP_DB}.update", new=AsyncMock()) as update:
            response = client.put(
                f"/api/concurrency/groups/{GROUP_ID}",
                json=payload,
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 422
        update.assert_not_awaited()
        invalidation.assert_not_awaited()

    def test_update_group_missing_404(self, client, invalidation):
        with patch(f"{GROUP_DB}.update", new=AsyncMock(return_value=None)):
            response = client.put(
                f"/api/concurrency/groups/{GROUP_ID}",
                json={"name": "renamed"},
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 404
        invalidation.assert_not_awaited()

    def test_update_group_duplicate_name_409(self, client, invalidation):
        with patch(
            f"{GROUP_DB}.update",
            new=AsyncMock(
                side_effect=ValueError("concurrency group 'taken' already exists")
            ),
        ):
            response = client.put(
                f"/api/concurrency/groups/{GROUP_ID}",
                json={"name": "taken"},
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 409
        assert "already exists" in response.json()["detail"]
        invalidation.assert_not_awaited()

    def test_delete_group(self, client, invalidation):
        with patch(f"{GROUP_DB}.delete", new=AsyncMock(return_value=True)) as delete:
            response = client.delete(
                f"/api/concurrency/groups/{GROUP_ID}", headers=MANAGEMENT_KEY
            )
        assert response.status_code == 200
        assert response.json()["id"] == GROUP_ID
        assert GROUP_ID in response.json()["message"]
        delete.assert_awaited_once_with(GROUP_ID)
        assert invalidation.await_count == 1

    def test_delete_group_missing_404(self, client, invalidation):
        with patch(f"{GROUP_DB}.delete", new=AsyncMock(return_value=False)):
            response = client.delete(
                f"/api/concurrency/groups/{GROUP_ID}", headers=MANAGEMENT_KEY
            )
        assert response.status_code == 404
        invalidation.assert_not_awaited()


class TestIdealRoutes:
    def test_list_ideals(self, client, invalidation):
        ideals = [_ideal("core", 8), _ideal("wind", 4)]
        with patch(
            f"{IDEAL_DB}.list_all", new=AsyncMock(return_value=ideals)
        ) as list_all:
            response = client.get("/api/concurrency/ideals", headers=MANAGEMENT_KEY)
        assert response.status_code == 200
        data = response.json()
        assert [(item["alias"], item["ideal"]) for item in data] == [
            ("core", 8),
            ("wind", 4),
        ]
        list_all.assert_awaited_once_with()
        invalidation.assert_not_awaited()

    def test_upsert_ideal_colon_alias_encoded(self, client, invalidation):
        ideal = _ideal("qwen3.6:35b", 4)
        with patch(f"{IDEAL_DB}.upsert", new=AsyncMock(return_value=ideal)) as upsert:
            response = client.put(
                "/api/concurrency/ideals/qwen3.6%3A35b",
                json={"ideal": 4},
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 200
        data = response.json()
        assert data["alias"] == "qwen3.6:35b"
        assert data["ideal"] == 4
        upsert.assert_awaited_once_with("qwen3.6:35b", 4)
        assert invalidation.await_count == 1

    def test_upsert_ideal_trims_alias(self, client, invalidation):
        ideal = _ideal("core", 8)
        with patch(f"{IDEAL_DB}.upsert", new=AsyncMock(return_value=ideal)) as upsert:
            response = client.put(
                "/api/concurrency/ideals/%20core%20",
                json={"ideal": 8},
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 200
        upsert.assert_awaited_once_with("core", 8)
        assert invalidation.await_count == 1

    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"ideal": 0},
            {"ideal": -1},
            {"ideal": True},
            {"ideal": "8"},
            {"ideal": 8.0},
            {"ideal": None},
        ],
    )
    def test_upsert_ideal_invalid_payload_422(self, client, payload, invalidation):
        with patch(f"{IDEAL_DB}.upsert", new=AsyncMock()) as upsert:
            response = client.put(
                "/api/concurrency/ideals/core",
                json=payload,
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 422
        upsert.assert_not_awaited()
        invalidation.assert_not_awaited()

    def test_upsert_ideal_blank_alias_422(self, client, invalidation):
        with patch(f"{IDEAL_DB}.upsert", new=AsyncMock()) as upsert:
            response = client.put(
                "/api/concurrency/ideals/%20%20",
                json={"ideal": 8},
                headers=MANAGEMENT_KEY,
            )
        assert response.status_code == 422
        upsert.assert_not_awaited()
        invalidation.assert_not_awaited()

    def test_delete_ideal(self, client, invalidation):
        with patch(f"{IDEAL_DB}.delete", new=AsyncMock(return_value=True)) as delete:
            response = client.delete(
                "/api/concurrency/ideals/qwen3.6%3A35b", headers=MANAGEMENT_KEY
            )
        assert response.status_code == 200
        assert response.json()["alias"] == "qwen3.6:35b"
        delete.assert_awaited_once_with("qwen3.6:35b")
        assert invalidation.await_count == 1

    def test_delete_ideal_missing_404(self, client, invalidation):
        with patch(f"{IDEAL_DB}.delete", new=AsyncMock(return_value=False)):
            response = client.delete(
                "/api/concurrency/ideals/missing", headers=MANAGEMENT_KEY
            )
        assert response.status_code == 404
        invalidation.assert_not_awaited()

    def test_delete_ideal_blank_alias_422(self, client, invalidation):
        with patch(f"{IDEAL_DB}.delete", new=AsyncMock()) as delete:
            response = client.delete(
                "/api/concurrency/ideals/%20%20", headers=MANAGEMENT_KEY
            )
        assert response.status_code == 422
        delete.assert_not_awaited()
        invalidation.assert_not_awaited()

    @pytest.mark.parametrize(
        "path",
        [
            "/api/concurrency/ideals/owner%2Frepo%3Atag",
            "/api/concurrency/ideals/owner/repo%3Atag",
        ],
    )
    def test_slash_alias_round_trip(self, client, invalidation, path):
        """A merged ``owner/repo:tag`` alias can be saved, listed and deleted."""
        alias = "owner/repo:tag"
        stored: dict[str, ConcurrencyIdeal] = {}

        async def upsert(key: str, value: int) -> ConcurrencyIdeal:
            stored[key] = _ideal(key, value)
            return stored[key]

        async def list_all() -> list[ConcurrencyIdeal]:
            return list(stored.values())

        async def delete(key: str) -> bool:
            return stored.pop(key, None) is not None

        with (
            patch(f"{IDEAL_DB}.upsert", new=AsyncMock(side_effect=upsert)),
            patch(f"{IDEAL_DB}.list_all", new=AsyncMock(side_effect=list_all)),
            patch(f"{IDEAL_DB}.delete", new=AsyncMock(side_effect=delete)),
        ):
            put_response = client.put(path, json={"ideal": 4}, headers=MANAGEMENT_KEY)
            listed = client.get("/api/concurrency/ideals", headers=MANAGEMENT_KEY)
            delete_response = client.delete(path, headers=MANAGEMENT_KEY)

        assert put_response.status_code == 200
        assert put_response.json()["alias"] == alias
        assert put_response.json()["ideal"] == 4
        assert listed.status_code == 200
        assert [(item["alias"], item["ideal"]) for item in listed.json()] == [
            (alias, 4)
        ]
        assert delete_response.status_code == 200
        assert delete_response.json()["alias"] == alias
        assert stored == {}
        assert invalidation.await_count == 2


class TestLoadRoute:
    def test_load_merges_sources_and_sorts(self, client, invalidation):
        active = {"core": 3, "qwen3.6:35b": 1, "solo-active": 2}
        ideals = [_ideal("core", 8), _ideal("solo", 4)]
        groups = [_group("team-a", {"wind": 5, "core": 2})]
        registry_names = ["gamma", "qwen3.6:35b"]
        virtuals = [
            SimpleNamespace(name="team-chat"),
            SimpleNamespace(name="core"),
        ]
        with (
            patch(f"{STORE}.list_model_active", new=AsyncMock(return_value=active)),
            patch(f"{IDEAL_DB}.list_all", new=AsyncMock(return_value=ideals)),
            patch(f"{GROUP_DB}.list_all", new=AsyncMock(return_value=groups)),
            patch(
                f"{REGISTRY}.get_all_model_names",
                new=AsyncMock(return_value=registry_names),
            ) as get_all_model_names,
            patch(f"{REGISTRY}.get_registry", new=AsyncMock()) as get_registry,
            patch(f"{VIRTUAL_DB}.list_all", new=AsyncMock(return_value=virtuals)),
        ):
            response = client.get("/api/concurrency/load", headers=MANAGEMENT_KEY)

        assert response.status_code == 200
        get_all_model_names.assert_awaited_once_with()
        get_registry.assert_not_awaited()
        data = response.json()
        parsed = datetime.fromisoformat(data["generated_at"].replace("Z", "+00:00"))
        assert parsed.tzinfo is not None
        assert parsed.utcoffset() == timedelta(0)
        assert [entry["alias"] for entry in data["models"]] == [
            "core",
            "gamma",
            "qwen3.6:35b",
            "solo",
            "solo-active",
            "wind",
        ]
        by_alias = {entry["alias"]: entry for entry in data["models"]}
        assert by_alias["core"] == {"alias": "core", "active": 3, "ideal": 8}
        assert by_alias["gamma"] == {"alias": "gamma", "active": 0, "ideal": None}
        assert by_alias["qwen3.6:35b"] == {
            "alias": "qwen3.6:35b",
            "active": 1,
            "ideal": None,
        }
        assert by_alias["solo"] == {"alias": "solo", "active": 0, "ideal": 4}
        assert by_alias["solo-active"] == {
            "alias": "solo-active",
            "active": 2,
            "ideal": None,
        }
        assert by_alias["wind"] == {"alias": "wind", "active": 0, "ideal": None}
        # A virtual model name has no admission counter of its own: admission
        # counts the resolved target alias, so the virtual name must not appear.
        assert "team-chat" not in by_alias
        invalidation.assert_not_awaited()

    def test_load_degrades_registry_error(self, client, invalidation):
        with (
            patch(f"{STORE}.list_model_active", new=AsyncMock(return_value={})),
            patch(
                f"{IDEAL_DB}.list_all",
                new=AsyncMock(return_value=[_ideal("core", 8)]),
            ),
            patch(f"{GROUP_DB}.list_all", new=AsyncMock(return_value=[])),
            patch(
                f"{REGISTRY}.get_all_model_names",
                new=AsyncMock(side_effect=RuntimeError("registry down")),
            ),
        ):
            response = client.get("/api/concurrency/load", headers=MANAGEMENT_KEY)

        assert response.status_code == 200
        assert response.json()["models"] == [{"alias": "core", "active": 0, "ideal": 8}]
        invalidation.assert_not_awaited()

    def test_load_degrades_counter_read_error(self, client, invalidation, caplog):
        caplog.set_level(logging.WARNING, logger="app.routes.management.concurrency")
        with (
            patch(
                f"{STORE}.list_model_active",
                new=AsyncMock(side_effect=RuntimeError("redis down")),
            ),
            patch(
                f"{IDEAL_DB}.list_all",
                new=AsyncMock(return_value=[_ideal("core", 8)]),
            ),
            patch(
                f"{GROUP_DB}.list_all",
                new=AsyncMock(return_value=[_group("team-a", {"wind": 5})]),
            ),
            patch(f"{REGISTRY}.get_all_model_names", new=AsyncMock(return_value=[])),
        ):
            response = client.get("/api/concurrency/load", headers=MANAGEMENT_KEY)

        assert response.status_code == 200
        assert response.json()["models"] == [
            {"alias": "core", "active": 0, "ideal": 8},
            {"alias": "wind", "active": 0, "ideal": None},
        ]
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "Concurrency load: failed to read active counters" in (
            warnings[0].getMessage()
        )
        invalidation.assert_not_awaited()

    def test_load_degrades_ideal_list_error(self, error_client, invalidation, caplog):
        caplog.set_level(logging.WARNING, logger="app.routes.management.concurrency")
        with (
            patch(
                f"{STORE}.list_model_active",
                new=AsyncMock(return_value={"core": 2}),
            ),
            patch(
                f"{IDEAL_DB}.list_all",
                new=AsyncMock(side_effect=RuntimeError("ideals down")),
            ),
            patch(
                f"{GROUP_DB}.list_all",
                new=AsyncMock(return_value=[_group("team-a", {"wind": 5})]),
            ),
            patch(f"{REGISTRY}.get_all_model_names", new=AsyncMock(return_value=[])),
        ):
            response = error_client.get("/api/concurrency/load", headers=MANAGEMENT_KEY)

        assert response.status_code == 200
        assert response.json()["models"] == [
            {"alias": "core", "active": 2, "ideal": None},
            {"alias": "wind", "active": 0, "ideal": None},
        ]
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "Concurrency load: failed to read ideals" in warnings[0].getMessage()
        invalidation.assert_not_awaited()

    def test_load_degrades_group_list_error(self, error_client, invalidation, caplog):
        caplog.set_level(logging.WARNING, logger="app.routes.management.concurrency")
        with (
            patch(
                f"{STORE}.list_model_active",
                new=AsyncMock(return_value={"core": 2}),
            ),
            patch(
                f"{IDEAL_DB}.list_all",
                new=AsyncMock(return_value=[_ideal("core", 8)]),
            ),
            patch(
                f"{GROUP_DB}.list_all",
                new=AsyncMock(side_effect=RuntimeError("groups down")),
            ),
            patch(
                f"{REGISTRY}.get_all_model_names",
                new=AsyncMock(return_value=["gamma"]),
            ),
        ):
            response = error_client.get("/api/concurrency/load", headers=MANAGEMENT_KEY)

        assert response.status_code == 200
        assert response.json()["models"] == [
            {"alias": "core", "active": 2, "ideal": 8},
            {"alias": "gamma", "active": 0, "ideal": None},
        ]
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "Concurrency load: failed to read group limits" in (
            warnings[0].getMessage()
        )
        invalidation.assert_not_awaited()

    def test_load_empty_sources(self, client, invalidation):
        with (
            patch(f"{STORE}.list_model_active", new=AsyncMock(return_value={})),
            patch(f"{IDEAL_DB}.list_all", new=AsyncMock(return_value=[])),
            patch(f"{GROUP_DB}.list_all", new=AsyncMock(return_value=[])),
            patch(f"{REGISTRY}.get_all_model_names", new=AsyncMock(return_value=[])),
        ):
            response = client.get("/api/concurrency/load", headers=MANAGEMENT_KEY)

        assert response.status_code == 200
        assert response.json()["models"] == []
        invalidation.assert_not_awaited()


@pytest.mark.parametrize(("method", "path", "payload"), ROUTE_CASES)
def test_routes_require_management_key(client, method, path, payload, invalidation):
    kwargs = {"json": payload} if payload is not None else {}
    response = getattr(client, method)(path, **kwargs)
    assert response.status_code == 401
    invalidation.assert_not_awaited()


@pytest.mark.parametrize(("method", "path", "payload"), ROUTE_CASES)
@pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": settings.management_api_key + "-wrong"},
        {"X-API-Key": "sk-tenant-key"},
    ],
)
def test_routes_reject_wrong_or_tenant_key(
    client, method, path, payload, headers, invalidation
):
    kwargs = {"json": payload} if payload is not None else {}
    response = getattr(client, method)(path, headers=headers, **kwargs)
    assert response.status_code == 401
    invalidation.assert_not_awaited()
