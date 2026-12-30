"""Tests for the concurrency policy DB layer (#102).

A fake session stands in for Postgres so the statements and validation rules
are pinned without a live database.
"""

from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import IntegrityError

from app.database.api_keys import ApiKey, ApiKeyDB
from app.database.concurrency import (
    ConcurrencyGroup,
    ConcurrencyGroupDB,
    ConcurrencyIdeal,
    ConcurrencyIdealDB,
    normalize_alias,
    normalize_group_id,
    normalize_group_name,
    normalize_limits_map,
    normalize_override_map,
    validate_ideal,
)
from app.database.endpoints import EndpointDB
from app.database.tables import (
    ApiEndpointRow,
    ApiKeyRow,
    Base,
    ConcurrencyGroupRow,
    ConcurrencyIdealRow,
)

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)


class _FakeResult:
    def __init__(self, *, scalar_one=None, rows=(), rowcount=0, one=None):
        self._scalar_one = scalar_one
        self._rows = list(rows)
        self._one = one
        self.rowcount = rowcount

    def scalar_one_or_none(self):
        return self._scalar_one

    def scalars(self):
        return iter(self._rows)

    def scalar(self):
        return self._scalar_one

    def one_or_none(self):
        return self._one


class _FakeSession:
    def __init__(self, *, results=None, get_results=None):
        self.statements: list = []
        self.gets: list[tuple] = []
        self.added: list = []
        self.commits = 0
        self.rollbacks = 0
        self._results = list(results or [])
        self._get_results = list(get_results or [])

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, statement):
        self.statements.append(statement)
        return self._results.pop(0) if self._results else _FakeResult()

    async def get(self, model, key):
        self.gets.append((model, key))
        return self._get_results.pop(0) if self._get_results else None

    def add(self, row):
        self.added.append(row)

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1

    async def refresh(self, row):
        return None


def _patched(session: _FakeSession, module: str):
    return patch(
        f"app.database.{module}.get_session_factory",
        lambda: lambda: session,
    )


def _compiled(statement):
    return statement.compile(dialect=postgresql.dialect())


def _group_row(**overrides) -> ConcurrencyGroupRow:
    data = {
        "id": "11111111-1111-1111-1111-111111111111",
        "name": "team-a",
        "limits": {"core": 2},
        "created_at": NOW,
        "updated_at": NOW,
    }
    data.update(overrides)
    return ConcurrencyGroupRow(**data)


def _ideal_row(**overrides) -> ConcurrencyIdealRow:
    data = {
        "alias": "core",
        "ideal": 8,
        "created_at": NOW,
        "updated_at": NOW,
    }
    data.update(overrides)
    return ConcurrencyIdealRow(**data)


# ── Schema metadata ─────────────────────────────────────────────────


def test_concurrency_table_metadata():
    groups = Base.metadata.tables["concurrency_groups"]
    assert {c.name for c in groups.columns} == {
        "id",
        "name",
        "limits",
        "created_at",
        "updated_at",
    }
    assert isinstance(groups.c.limits.type, JSONB)
    assert groups.c.name.unique is True

    ideals = Base.metadata.tables["concurrency_ideals"]
    assert {c.name for c in ideals.columns} == {
        "alias",
        "ideal",
        "created_at",
        "updated_at",
    }
    assert ideals.c.alias.primary_key is True
    assert "ck_concurrency_ideals_ideal_positive" in {
        constraint.name for constraint in ideals.constraints
    }

    api_keys = Base.metadata.tables["api_keys"]
    assert "concurrency_group_id" in api_keys.c
    assert "concurrency_overrides" in api_keys.c
    assert isinstance(api_keys.c.concurrency_overrides.type, JSONB)
    foreign_key = next(iter(api_keys.c.concurrency_group_id.foreign_keys))
    assert foreign_key.target_fullname == "concurrency_groups.id"
    assert foreign_key.ondelete == "SET NULL"
    assert "ix_api_keys_concurrency_group_id" in {
        index.name for index in api_keys.indexes
    }


def test_ideal_check_constraint_sqltext():
    constraint = next(
        constraint
        for constraint in Base.metadata.tables["concurrency_ideals"].constraints
        if constraint.name == "ck_concurrency_ideals_ideal_positive"
    )
    assert str(constraint.sqltext) == "ideal > 0"


# ── Validation ──────────────────────────────────────────────────────


def test_alias_and_group_name_normalization():
    assert normalize_alias(" core ") == "core"
    assert normalize_group_name(" team-a ") == "team-a"

    for bad in ("", "   "):
        with pytest.raises(ValueError):
            normalize_alias(bad)
        with pytest.raises(ValueError):
            normalize_group_name(bad)
    for bad in (None, 3):
        with pytest.raises(TypeError):
            normalize_alias(bad)
        with pytest.raises(TypeError):
            normalize_group_name(bad)


def test_group_id_normalization():
    assert (
        normalize_group_id("AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE")
        == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    )
    with pytest.raises(ValueError):
        normalize_group_id("missing")
    with pytest.raises(TypeError):
        normalize_group_id(3)


def test_limits_map_accepts_positive_ints_and_trims_aliases():
    assert normalize_limits_map({" core ": 2, "wind": 5}) == {"core": 2, "wind": 5}
    assert normalize_limits_map({}) == {}
    assert normalize_limits_map(None) == {}


@pytest.mark.parametrize(
    "limits",
    [
        {"core": 0},
        {"core": -1},
        {"core": True},
        {"core": 1.5},
        {"core": "2"},
        {"": 2},
        {"   ": 2},
        {" core ": 2, "core": 3},
        {"core": None},
    ],
)
def test_limits_map_rejects_invalid_values(limits):
    with pytest.raises(ValueError):
        normalize_limits_map(limits)


def test_limits_map_rejects_non_mapping_and_non_string_aliases():
    with pytest.raises(TypeError):
        normalize_limits_map(["core"])
    with pytest.raises(TypeError):
        normalize_limits_map({1: 2})


def test_override_map_accepts_null_and_positive_ints():
    assert normalize_override_map({"core": None, "wind": 3}) == {
        "core": None,
        "wind": 3,
    }
    assert normalize_override_map(None) == {}


@pytest.mark.parametrize(
    "overrides",
    [
        {"core": 0},
        {"core": -2},
        {"core": True},
        {"core": "2"},
        {"": None},
    ],
)
def test_override_map_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        normalize_override_map(overrides)


def test_ideal_validation_rejects_non_positive_and_bool():
    assert validate_ideal(8) == 8
    for bad in (0, -1, True, 8.0, "8"):
        with pytest.raises(ValueError):
            validate_ideal(bad)


def test_pydantic_models_normalize_and_validate():
    group = ConcurrencyGroup(name=" team-a ", limits={" core ": 2})
    assert group.name == "team-a"
    assert group.limits == {"core": 2}

    ideal = ConcurrencyIdeal(alias=" core ", ideal=8)
    assert ideal.alias == "core"
    assert ideal.ideal == 8

    with pytest.raises(ValueError):
        ConcurrencyGroup(name="team-a", limits={"core": 0})
    for bad in (0, -1, True, 8.0, "8"):
        with pytest.raises(ValueError):
            ConcurrencyIdeal(alias="core", ideal=bad)


# ── ConcurrencyGroupDB ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_group_create_inserts_normalized_row():
    session = _FakeSession()
    with _patched(session, "concurrency"):
        created = await ConcurrencyGroupDB().create(" team-a ", {" core ": 2})

    assert created.name == "team-a"
    assert created.limits == {"core": 2}
    assert len(session.added) == 1
    row = session.added[0]
    assert isinstance(row, ConcurrencyGroupRow)
    assert row.name == "team-a"
    assert row.limits == {"core": 2}
    assert session.commits == 1


@pytest.mark.asyncio
async def test_group_create_rejects_falsy_non_mapping_limits_and_accepts_none():
    for bad in ([], "", 0):
        session = _FakeSession()
        with _patched(session, "concurrency"), pytest.raises(ValueError):
            await ConcurrencyGroupDB().create("team-a", bad)
        assert session.added == []
        assert session.statements == []

    session = _FakeSession()
    with _patched(session, "concurrency"):
        created = await ConcurrencyGroupDB().create("team-a", None)
    assert created.limits == {}


@pytest.mark.asyncio
async def test_group_create_duplicate_name_raises_value_error():
    session = _FakeSession()
    session.commit = _commit_raising(
        IntegrityError("INSERT", {}, Exception("duplicate key value"))
    )
    with (
        _patched(session, "concurrency"),
        pytest.raises(ValueError, match="already exists"),
    ):
        await ConcurrencyGroupDB().create("team-a", {"core": 2})
    assert session.rollbacks == 1


def _integrity_error(message: str) -> IntegrityError:
    return IntegrityError("INSERT", {}, Exception(message))


def _not_null_error() -> IntegrityError:
    return _integrity_error(
        'null value in column "name" of relation "concurrency_groups" '
        "violates not-null constraint"
    )


def _primary_key_error() -> IntegrityError:
    return _integrity_error(
        'duplicate key value violates unique constraint "concurrency_groups_pkey"'
    )


@pytest.mark.asyncio
async def test_group_create_duplicate_name_constraint_maps_to_value_error():
    session = _FakeSession()
    session.commit = _commit_raising(
        _integrity_error(
            "duplicate key value violates unique constraint "
            '"concurrency_groups_name_key"'
        )
    )
    with (
        _patched(session, "concurrency"),
        pytest.raises(ValueError, match="already exists"),
    ):
        await ConcurrencyGroupDB().create("team-a", {"core": 2})
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_group_create_keeps_non_duplicate_integrity_errors():
    session = _FakeSession()
    session.commit = _commit_raising(_not_null_error())
    with (
        _patched(session, "concurrency"),
        pytest.raises(IntegrityError, match="not-null"),
    ):
        await ConcurrencyGroupDB().create("team-a", {"core": 2})
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_group_create_keeps_other_unique_constraint_errors():
    session = _FakeSession()
    session.commit = _commit_raising(_primary_key_error())
    with (
        _patched(session, "concurrency"),
        pytest.raises(IntegrityError, match="concurrency_groups_pkey"),
    ):
        await ConcurrencyGroupDB().create("team-a", {"core": 2})
    assert session.rollbacks == 1


class _PgError(Exception):
    """Test double for an asyncpg error with structured fields."""

    def __init__(
        self, message: str, *, sqlstate: str, constraint_name: str | None
    ) -> None:
        super().__init__(message)
        self.sqlstate = sqlstate
        self.constraint_name = constraint_name


def _structured_integrity_error(
    message: str, *, sqlstate: str, constraint_name: str | None
) -> IntegrityError:
    return IntegrityError(
        "INSERT",
        {},
        _PgError(message, sqlstate=sqlstate, constraint_name=constraint_name),
    )


@pytest.mark.asyncio
async def test_group_create_name_duplicate_structured_error_maps_to_value_error():
    session = _FakeSession()
    session.commit = _commit_raising(
        _structured_integrity_error(
            "unique violation",
            sqlstate="23505",
            constraint_name="concurrency_groups_name_key",
        )
    )
    with (
        _patched(session, "concurrency"),
        pytest.raises(ValueError, match="already exists"),
    ):
        await ConcurrencyGroupDB().create("team-a", {"core": 2})
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_group_create_other_unique_structured_error_is_reraised():
    session = _FakeSession()
    session.commit = _commit_raising(
        _structured_integrity_error(
            "duplicate key value",
            sqlstate="23505",
            constraint_name="concurrency_groups_pkey",
        )
    )
    with (
        _patched(session, "concurrency"),
        pytest.raises(IntegrityError, match="duplicate key value"),
    ):
        await ConcurrencyGroupDB().create("team-a", {"core": 2})
    assert session.rollbacks == 1


class _WrappedPgError(Exception):
    """Stand-in for SQLAlchemy's asyncpg adapter wrapper error.

    The adapter copies ``sqlstate`` onto its own error class and keeps the
    asyncpg error, which carries ``constraint_name``, as the ``__cause__``.
    """

    def __init__(self, message: str, *, sqlstate: str, cause: Exception) -> None:
        super().__init__(message)
        self.sqlstate = sqlstate
        self.__cause__ = cause


@pytest.mark.asyncio
async def test_group_create_wrapped_name_duplicate_maps_to_value_error():
    session = _FakeSession()
    session.commit = _commit_raising(
        IntegrityError(
            "INSERT",
            {},
            _WrappedPgError(
                "unique violation",
                sqlstate="23505",
                cause=_PgError(
                    "unique violation",
                    sqlstate="23505",
                    constraint_name="concurrency_groups_name_key",
                ),
            ),
        )
    )
    with (
        _patched(session, "concurrency"),
        pytest.raises(ValueError, match="already exists"),
    ):
        await ConcurrencyGroupDB().create("team-a", {"core": 2})
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_group_create_wrapped_other_unique_is_reraised():
    session = _FakeSession()
    session.commit = _commit_raising(
        IntegrityError(
            "INSERT",
            {},
            _WrappedPgError(
                "duplicate key value",
                sqlstate="23505",
                cause=_PgError(
                    "duplicate key value",
                    sqlstate="23505",
                    constraint_name="concurrency_groups_pkey",
                ),
            ),
        )
    )
    with (
        _patched(session, "concurrency"),
        pytest.raises(IntegrityError, match="duplicate key value"),
    ):
        await ConcurrencyGroupDB().create("team-a", {"core": 2})
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_group_update_name_duplicate_structured_error_maps_to_value_error():
    updated = _group_row()
    session = _FakeSession(results=[_FakeResult(scalar_one=updated)])
    session.commit = _commit_raising(
        IntegrityError(
            "UPDATE",
            {},
            _PgError(
                "unique violation",
                sqlstate="23505",
                constraint_name="concurrency_groups_name_key",
            ),
        )
    )
    with (
        _patched(session, "concurrency"),
        pytest.raises(ValueError, match="already exists"),
    ):
        await ConcurrencyGroupDB().update(str(updated.id), name="taken")
    assert session.rollbacks == 1


def _commit_raising(exc: Exception):
    async def _commit():
        raise exc

    return _commit


def _fk_error() -> IntegrityError:
    return IntegrityError(
        "INSERT INTO api_keys",
        {},
        Exception(
            'insert or update on table "api_keys" violates foreign key constraint '
            '"api_keys_concurrency_group_id_fkey"'
        ),
    )


@pytest.mark.asyncio
async def test_group_list_and_get():
    row = _group_row()
    session = _FakeSession(results=[_FakeResult(rows=[row])], get_results=[row])
    with _patched(session, "concurrency"):
        listed = await ConcurrencyGroupDB().list_all()
        fetched = await ConcurrencyGroupDB().get(str(row.id))

    assert [group.name for group in listed] == ["team-a"]
    assert listed[0].limits == {"core": 2}
    assert fetched is not None
    assert fetched.id == str(row.id)
    compiled = _compiled(session.statements[0])
    assert "ORDER BY concurrency_groups.name" in str(compiled)
    assert session.gets[0][0] is ConcurrencyGroupRow

    session_missing = _FakeSession(get_results=[None])
    with _patched(session_missing, "concurrency"):
        assert (
            await ConcurrencyGroupDB().get("99999999-9999-9999-9999-999999999999")
            is None
        )
    assert session_missing.gets[0][0] is ConcurrencyGroupRow
    assert session_missing.gets[0][1] == "99999999-9999-9999-9999-999999999999"


@pytest.mark.asyncio
async def test_group_malformed_ids_return_none_false_without_db_calls():
    session = _FakeSession()
    with _patched(session, "concurrency"):
        assert await ConcurrencyGroupDB().get("missing") is None
        assert await ConcurrencyGroupDB().update("missing", name="new") is None
        assert await ConcurrencyGroupDB().delete("not-a-uuid") is False
    assert session.statements == []
    assert session.gets == []


@pytest.mark.asyncio
async def test_group_update_replaces_limits_and_keeps_omitted_name():
    updated = _group_row(limits={"wind": 5})
    session = _FakeSession(results=[_FakeResult(scalar_one=updated)])
    with _patched(session, "concurrency"):
        result = await ConcurrencyGroupDB().update(str(updated.id), limits={"wind": 5})

    assert result is not None
    assert result.limits == {"wind": 5}
    assert result.name == "team-a"
    compiled = _compiled(session.statements[0])
    assert "UPDATE concurrency_groups" in str(compiled)
    assert compiled.params["limits"] == {"wind": 5}
    assert "name" not in compiled.params
    assert "updated_at" in compiled.params


@pytest.mark.asyncio
async def test_group_update_normalizes_and_validates_fields():
    updated = _group_row(name="team-b", limits={"core": 3})
    session = _FakeSession(results=[_FakeResult(scalar_one=updated)])
    with _patched(session, "concurrency"):
        result = await ConcurrencyGroupDB().update(
            str(updated.id), name=" team-b ", limits={" core ": 3}
        )

    assert result is not None
    compiled = _compiled(session.statements[0])
    assert compiled.params["name"] == "team-b"
    assert compiled.params["limits"] == {"core": 3}

    for kwargs in ({"name": 3}, {"limits": []}, {"limits": {"core": 0}}):
        bad_session = _FakeSession()
        with (
            _patched(bad_session, "concurrency"),
            pytest.raises(ValueError),
        ):
            await ConcurrencyGroupDB().update(str(updated.id), **kwargs)
        assert bad_session.statements == []


@pytest.mark.asyncio
async def test_group_update_without_fields_reads_existing_group():
    row = _group_row()
    session = _FakeSession(get_results=[row])
    with _patched(session, "concurrency"):
        result = await ConcurrencyGroupDB().update(str(row.id))

    assert result is not None
    assert result.id == str(row.id)
    assert session.statements == []
    assert session.gets[0][0] is ConcurrencyGroupRow


@pytest.mark.asyncio
async def test_group_update_missing_returns_none():
    session = _FakeSession(results=[_FakeResult(scalar_one=None)])
    with _patched(session, "concurrency"):
        assert (
            await ConcurrencyGroupDB().update(
                "99999999-9999-9999-9999-999999999999", name="new"
            )
            is None
        )
    assert len(session.statements) == 1


@pytest.mark.asyncio
async def test_group_update_duplicate_name_raises_value_error():
    updated = _group_row()
    session = _FakeSession(results=[_FakeResult(scalar_one=updated)])
    session.commit = _commit_raising(
        IntegrityError("UPDATE", {}, Exception("duplicate key value"))
    )
    with (
        _patched(session, "concurrency"),
        pytest.raises(ValueError, match="already exists"),
    ):
        await ConcurrencyGroupDB().update(str(updated.id), name="taken")
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_group_update_keeps_non_duplicate_integrity_errors():
    updated = _group_row()
    session = _FakeSession(results=[_FakeResult(scalar_one=updated)])
    session.commit = _commit_raising(_not_null_error())
    with (
        _patched(session, "concurrency"),
        pytest.raises(IntegrityError, match="not-null"),
    ):
        await ConcurrencyGroupDB().update(str(updated.id), limits={"core": 2})
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_group_update_keeps_other_unique_constraint_errors():
    updated = _group_row()
    session = _FakeSession(results=[_FakeResult(scalar_one=updated)])
    session.commit = _commit_raising(_primary_key_error())
    with (
        _patched(session, "concurrency"),
        pytest.raises(IntegrityError, match="concurrency_groups_pkey"),
    ):
        await ConcurrencyGroupDB().update(str(updated.id), name="taken")
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_group_delete_reports_rowcount():
    session = _FakeSession(results=[_FakeResult(rowcount=1), _FakeResult(rowcount=0)])
    with _patched(session, "concurrency"):
        first = await ConcurrencyGroupDB().delete(
            "11111111-1111-1111-1111-111111111111"
        )
        second = await ConcurrencyGroupDB().delete(
            "99999999-9999-9999-9999-999999999999"
        )

    assert first is True
    assert second is False
    assert "DELETE FROM concurrency_groups" in str(_compiled(session.statements[0]))


# ── ConcurrencyIdealDB ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ideal_upsert_uses_conflict_update_and_returns_row():
    row = _ideal_row(alias="core", ideal=8)
    session = _FakeSession(results=[_FakeResult(scalar_one=row)])
    with _patched(session, "concurrency"):
        result = await ConcurrencyIdealDB().upsert(" core ", 8)

    assert result.alias == "core"
    assert result.ideal == 8
    assert session.commits == 1
    compiled = _compiled(session.statements[0])
    sql = str(compiled)
    assert "INSERT INTO concurrency_ideals" in sql
    assert "ON CONFLICT (alias) DO UPDATE" in sql
    assert "RETURNING concurrency_ideals.alias" in sql
    conflict = sql.split("ON CONFLICT", 1)[1].split("RETURNING", 1)[0]
    assert "ideal" in conflict
    assert "updated_at" in conflict
    assert "created_at" not in conflict
    assert compiled.params["alias"] == "core"
    assert compiled.params["ideal"] == 8


@pytest.mark.asyncio
async def test_ideal_upsert_validates_alias_and_ideal():
    session = _FakeSession()
    with _patched(session, "concurrency"):
        with pytest.raises(ValueError):
            await ConcurrencyIdealDB().upsert(" ", 8)
        with pytest.raises(ValueError):
            await ConcurrencyIdealDB().upsert(None, 8)
        with pytest.raises(ValueError):
            await ConcurrencyIdealDB().upsert("core", 0)
        with pytest.raises(ValueError):
            await ConcurrencyIdealDB().upsert("core", True)
    assert session.statements == []


@pytest.mark.asyncio
async def test_ideal_list_get_and_delete():
    row = _ideal_row()
    session = _FakeSession(
        results=[
            _FakeResult(rows=[row]),
            _FakeResult(rowcount=1),
            _FakeResult(rowcount=0),
        ],
        get_results=[row],
    )
    with _patched(session, "concurrency"):
        listed = await ConcurrencyIdealDB().list_all()
        fetched = await ConcurrencyIdealDB().get(" core ")
        deleted = await ConcurrencyIdealDB().delete(" core ")
        missing = await ConcurrencyIdealDB().delete("missing")

    assert [item.alias for item in listed] == ["core"]
    assert fetched is not None
    assert fetched.ideal == 8
    assert session.gets[0][1] == "core"
    assert deleted is True
    assert missing is False
    assert "ORDER BY concurrency_ideals.alias" in str(_compiled(session.statements[0]))
    assert list(_compiled(session.statements[1]).params.values()) == ["core"]


@pytest.mark.asyncio
async def test_ideal_get_and_delete_tolerate_blank_alias():
    session = _FakeSession()
    with _patched(session, "concurrency"):
        assert await ConcurrencyIdealDB().get("   ") is None
        assert await ConcurrencyIdealDB().delete("   ") is False
        assert await ConcurrencyIdealDB().get(3) is None
        assert await ConcurrencyIdealDB().delete(3) is False
    assert session.gets == []
    assert session.statements == []


# ── ApiKey model and DB ─────────────────────────────────────────────


def test_api_key_model_defaults_and_overrides_validation():
    key = ApiKey(endpoint_id="ep-1", name="ci")
    assert key.concurrency_group_id is None
    assert key.concurrency_overrides == {}

    configured = ApiKey(
        endpoint_id="ep-1",
        name="ci",
        concurrency_group_id="grp-1",
        concurrency_overrides={"core": None, "wind": 3},
    )
    assert configured.concurrency_group_id == "grp-1"
    assert configured.concurrency_overrides == {"core": None, "wind": 3}

    with pytest.raises(ValueError):
        ApiKey(
            endpoint_id="ep-1",
            name="ci",
            concurrency_overrides={"core": 0},
        )


def test_api_key_row_to_key_includes_concurrency_fields():
    row = ApiKeyRow(
        id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        endpoint_id="ep-1",
        name="ci",
        key="sk-test",
        description=None,
        enabled=True,
        concurrency_group_id="11111111-1111-1111-1111-111111111111",
        concurrency_overrides={"core": 2, "wind": None},
        created_at=NOW,
        updated_at=NOW,
    )

    key = ApiKeyDB()._row_to_key(row)

    assert key.concurrency_group_id == "11111111-1111-1111-1111-111111111111"
    assert key.concurrency_overrides == {"core": 2, "wind": None}


@pytest.mark.asyncio
async def test_api_key_create_persists_concurrency_fields():
    session = _FakeSession()
    with _patched(session, "api_keys"):
        created = await ApiKeyDB().create(
            "ep-1",
            "ci",
            concurrency_group_id="grp-1",
            concurrency_overrides={" core ": 2, "wind": None},
        )

    assert created.concurrency_group_id == "grp-1"
    assert created.concurrency_overrides == {"core": 2, "wind": None}
    row = session.added[0]
    assert row.concurrency_group_id == "grp-1"
    assert row.concurrency_overrides == {"core": 2, "wind": None}


@pytest.mark.asyncio
async def test_api_key_create_rejects_falsy_non_mapping_overrides_and_accepts_none():
    for bad in ([], "", 0):
        session = _FakeSession()
        with _patched(session, "api_keys"), pytest.raises(ValueError):
            await ApiKeyDB().create("ep-1", "ci", concurrency_overrides=bad)
        assert session.added == []

    session = _FakeSession()
    with _patched(session, "api_keys"):
        created = await ApiKeyDB().create("ep-1", "ci", concurrency_overrides=None)
    assert created.concurrency_overrides == {}


@pytest.mark.asyncio
async def test_api_key_create_maps_group_fk_error_to_value_error():
    session = _FakeSession()
    session.commit = _commit_raising(_fk_error())
    with (
        _patched(session, "api_keys"),
        pytest.raises(ValueError, match="Concurrency group"),
    ):
        await ApiKeyDB().create("ep-1", "ci", concurrency_group_id="grp-1")
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_api_key_create_keeps_other_integrity_errors():
    session = _FakeSession()
    session.commit = _commit_raising(
        IntegrityError(
            "INSERT",
            {},
            Exception("duplicate key value violates unique constraint"),
        )
    )
    with (
        _patched(session, "api_keys"),
        pytest.raises(IntegrityError),
    ):
        await ApiKeyDB().create("ep-1", "ci")
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_api_key_create_fk_structured_error_maps_to_value_error():
    session = _FakeSession()
    session.commit = _commit_raising(
        _structured_integrity_error(
            "foreign key violation",
            sqlstate="23503",
            constraint_name="api_keys_concurrency_group_id_fkey",
        )
    )
    with (
        _patched(session, "api_keys"),
        pytest.raises(ValueError, match="Concurrency group not found"),
    ):
        await ApiKeyDB().create("ep-1", "ci", concurrency_group_id="grp-missing")
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_api_key_create_other_constraint_structured_error_is_reraised():
    session = _FakeSession()
    session.commit = _commit_raising(
        _structured_integrity_error(
            "foreign key violation",
            sqlstate="23503",
            constraint_name="api_keys_pkey",
        )
    )
    with (
        _patched(session, "api_keys"),
        pytest.raises(IntegrityError, match="foreign key violation"),
    ):
        await ApiKeyDB().create("ep-1", "ci", concurrency_group_id="grp-missing")
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_api_key_create_other_sqlstate_structured_error_is_reraised():
    session = _FakeSession()
    session.commit = _commit_raising(
        _structured_integrity_error(
            "unique violation",
            sqlstate="23505",
            constraint_name="api_keys_concurrency_group_id_fkey",
        )
    )
    with (
        _patched(session, "api_keys"),
        pytest.raises(IntegrityError, match="unique violation"),
    ):
        await ApiKeyDB().create("ep-1", "ci", concurrency_group_id="grp-missing")
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_api_key_create_wrapped_fk_error_maps_to_value_error():
    session = _FakeSession()
    session.commit = _commit_raising(
        IntegrityError(
            "INSERT",
            {},
            _WrappedPgError(
                "foreign key violation",
                sqlstate="23503",
                cause=_PgError(
                    "foreign key violation",
                    sqlstate="23503",
                    constraint_name="api_keys_concurrency_group_id_fkey",
                ),
            ),
        )
    )
    with (
        _patched(session, "api_keys"),
        pytest.raises(ValueError, match="Concurrency group not found"),
    ):
        await ApiKeyDB().create("ep-1", "ci", concurrency_group_id="grp-missing")
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_api_key_create_wrapped_other_constraint_is_reraised():
    session = _FakeSession()
    session.commit = _commit_raising(
        IntegrityError(
            "INSERT",
            {},
            _WrappedPgError(
                "foreign key violation",
                sqlstate="23503",
                cause=_PgError(
                    "foreign key violation",
                    sqlstate="23503",
                    constraint_name="api_keys_pkey",
                ),
            ),
        )
    )
    with (
        _patched(session, "api_keys"),
        pytest.raises(IntegrityError, match="foreign key violation"),
    ):
        await ApiKeyDB().create("ep-1", "ci", concurrency_group_id="grp-missing")
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_api_key_update_sets_and_clears_concurrency_fields():
    cleared_row = _ApiKeyRowFactory(concurrency_group_id=None)
    session = _FakeSession(results=[_FakeResult(scalar_one=cleared_row)])
    with _patched(session, "api_keys"):
        cleared = await ApiKeyDB().update("key-1", concurrency_group_id=None)

    assert cleared is not None
    assert cleared.concurrency_group_id is None
    compiled = _compiled(session.statements[0])
    assert "concurrency_group_id" in compiled.params
    assert compiled.params["concurrency_group_id"] is None
    assert "concurrency_overrides" not in compiled.params

    overridden_row = _ApiKeyRowFactory(
        concurrency_group_id="grp-1",
        concurrency_overrides={"core": 4, "wind": None},
    )
    session = _FakeSession(results=[_FakeResult(scalar_one=overridden_row)])
    with _patched(session, "api_keys"):
        overridden = await ApiKeyDB().update(
            "key-1",
            concurrency_overrides={"core": 4, "wind": None},
        )

    assert overridden is not None
    assert overridden.concurrency_overrides == {"core": 4, "wind": None}
    compiled = _compiled(session.statements[0])
    assert compiled.params["concurrency_overrides"] == {"core": 4, "wind": None}
    assert "concurrency_group_id" not in compiled.params


@pytest.mark.asyncio
async def test_api_key_update_normalizes_and_validates_overrides():
    row = _ApiKeyRowFactory(concurrency_overrides={"core": 2, "wind": None})
    session = _FakeSession(results=[_FakeResult(scalar_one=row)])
    with _patched(session, "api_keys"):
        updated = await ApiKeyDB().update(
            "key-1", concurrency_overrides={" core ": 2, "wind": None}
        )

    assert updated is not None
    compiled = _compiled(session.statements[0])
    assert compiled.params["concurrency_overrides"] == {"core": 2, "wind": None}

    for bad in ({"core": 0}, [], ""):
        bad_session = _FakeSession()
        with (
            _patched(bad_session, "api_keys"),
            pytest.raises(ValueError),
        ):
            await ApiKeyDB().update("key-1", concurrency_overrides=bad)
        assert bad_session.statements == []


@pytest.mark.asyncio
async def test_api_key_update_maps_group_fk_error_to_value_error():
    session = _FakeSession(results=[_FakeResult(scalar_one=None)])
    session.commit = _commit_raising(_fk_error())
    with (
        _patched(session, "api_keys"),
        pytest.raises(ValueError, match="Concurrency group"),
    ):
        await ApiKeyDB().update("key-1", concurrency_group_id="grp-missing")
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_api_key_update_fk_structured_error_maps_to_value_error():
    session = _FakeSession(results=[_FakeResult(scalar_one=None)])
    session.commit = _commit_raising(
        _structured_integrity_error(
            "foreign key violation",
            sqlstate="23503",
            constraint_name="api_keys_concurrency_group_id_fkey",
        )
    )
    with (
        _patched(session, "api_keys"),
        pytest.raises(ValueError, match="Concurrency group not found"),
    ):
        await ApiKeyDB().update("key-1", concurrency_group_id="grp-missing")
    assert session.rollbacks == 1


@pytest.mark.asyncio
async def test_api_key_update_omitted_concurrency_fields_are_untouched():
    row = _ApiKeyRowFactory(
        name="renamed",
        concurrency_group_id="grp-1",
        concurrency_overrides={"core": 2},
    )
    session = _FakeSession(results=[_FakeResult(scalar_one=row)])
    with _patched(session, "api_keys"):
        updated = await ApiKeyDB().update("key-1", name="renamed")

    assert updated is not None
    assert updated.concurrency_group_id == "grp-1"
    assert updated.concurrency_overrides == {"core": 2}
    compiled = _compiled(session.statements[0])
    assert "concurrency_group_id" not in compiled.params
    assert "concurrency_overrides" not in compiled.params


@pytest.mark.asyncio
async def test_api_key_update_with_no_fields_reads_existing_key():
    row = _ApiKeyRowFactory()
    session = _FakeSession(get_results=[row])
    with _patched(session, "api_keys"):
        result = await ApiKeyDB().update("key-1")

    assert result is not None
    assert session.statements == []
    assert session.gets[0][1] == "key-1"


def _ApiKeyRowFactory(**overrides) -> ApiKeyRow:
    data = {
        "id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "endpoint_id": "ep-1",
        "name": "ci",
        "key": "sk-test",
        "description": None,
        "enabled": True,
        "concurrency_group_id": "grp-1",
        "concurrency_overrides": {"core": 2},
        "created_at": NOW,
        "updated_at": NOW,
    }
    data.update(overrides)
    return ApiKeyRow(**data)


# ── EndpointDB.resolve_by_api_key ───────────────────────────────────


@pytest.mark.asyncio
async def test_resolve_by_api_key_includes_concurrency_fields():
    endpoint_row = ApiEndpointRow(
        id="ep-1",
        name="primary",
        description=None,
        serve_all_models=True,
        model_patterns=[],
        created_at=NOW,
        updated_at=NOW,
    )
    key_row = _ApiKeyRowFactory(
        concurrency_group_id="grp-1",
        concurrency_overrides={"core": 2, "wind": None},
    )
    result = _FakeResult(one=(endpoint_row, key_row))
    session = _FakeSession(results=[result])
    with _patched(session, "endpoints"):
        resolved = await EndpointDB().resolve_by_api_key("sk-test")

    assert resolved is not None
    endpoint, key = resolved
    assert endpoint.id == "ep-1"
    assert key.concurrency_group_id == "grp-1"
    assert key.concurrency_overrides == {"core": 2, "wind": None}
