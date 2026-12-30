"""Tests for the concurrency-controls migration (0014).

The migration must be idempotent: a fresh database gets both tables and the
two api_keys columns, while a database where create_all or a partial run left
some objects behind only gets the missing pieces. The captured DDL is also
compared with the SQLAlchemy metadata so the migration and tables.py cannot
drift apart.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sqlalchemy as sa

from app.database.tables import Base

VERSIONS = (
    Path(__file__).resolve().parents[1] / "app" / "database" / "migrations" / "versions"
)


def _load(module_name: str):
    spec = importlib.util.spec_from_file_location(
        module_name, VERSIONS / f"{module_name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeConn:
    """Answers information_schema and pg_indexes probes from fixed sets."""

    def __init__(self, tables=(), columns=(), indexes=()):
        self.tables = set(tables)
        self.columns = set(columns)
        self.indexes = set(indexes)

    def execute(self, statement, params=None):
        sql = str(statement)
        params = params or {}
        if "information_schema.tables" in sql:
            found = params.get("name") in self.tables
        elif "information_schema.columns" in sql:
            found = (
                params.get("table_name"),
                params.get("column_name"),
            ) in self.columns
        elif "pg_indexes" in sql:
            found = params.get("name") in self.indexes
        else:  # pragma: no cover - unexpected probe
            found = False
        return SimpleNamespace(scalar=lambda: found)


class _Capture:
    """Collects the DDL calls made by the migration's upgrade."""

    def __init__(self):
        self.tables: list[str] = []
        self.table_args: dict[str, tuple] = {}
        self.columns: list[tuple[str, str]] = []
        self.column_objects: dict[str, sa.Column] = {}
        self.indexes: list[str] = []
        self.index_specs: list[tuple[str, str, tuple[str, ...]]] = []

    def add_table(self, name, args):
        self.tables.append(name)
        self.table_args[name] = args

    def add_column(self, table, column):
        self.columns.append((table, column.name))
        self.column_objects[column.name] = column

    def add_index(self, name, table_name, columns):
        self.indexes.append(name)
        self.index_specs.append((name, table_name, tuple(columns)))


def _upgrade(conn: _FakeConn) -> _Capture:
    capture = _Capture()

    def create_table(name, *args, **kwargs):
        capture.add_table(name, args)

    def add_column(table, column, *args, **kwargs):
        capture.add_column(table, column)

    def create_index(name, table_name, columns, *args, **kwargs):
        capture.add_index(name, table_name, columns)

    module = _load("0014_add_concurrency_controls")
    with (
        patch("alembic.op.get_bind", return_value=conn),
        patch("alembic.op.create_table", side_effect=create_table),
        patch("alembic.op.add_column", side_effect=add_column),
        patch("alembic.op.create_index", side_effect=create_index),
    ):
        module.upgrade()
    return capture


def _column_spec(column: sa.Column) -> dict:
    server_default = None
    if column.server_default is not None:
        server_default = str(column.server_default.arg)
    foreign_keys = sorted(
        (fk.target_fullname, fk.ondelete) for fk in column.foreign_keys
    )
    return {
        "type": column.type.__class__.__name__,
        "timezone": getattr(column.type, "timezone", None),
        "nullable": bool(column.nullable),
        "primary_key": bool(column.primary_key),
        "unique": bool(column.unique) if column.unique is not None else None,
        "server_default": server_default,
        "foreign_keys": foreign_keys,
    }


def _migration_columns(args) -> dict[str, dict]:
    return {arg.name: _column_spec(arg) for arg in args if isinstance(arg, sa.Column)}


def _metadata_columns(table) -> dict[str, dict]:
    return {column.name: _column_spec(column) for column in table.columns}


def _migration_checks(args) -> dict[str, str]:
    return {
        arg.name: str(arg.sqltext)
        for arg in args
        if isinstance(arg, sa.CheckConstraint)
    }


def _metadata_checks(table) -> dict[str, str]:
    return {
        constraint.name: str(constraint.sqltext)
        for constraint in table.constraints
        if isinstance(constraint, sa.CheckConstraint)
    }


def test_fresh_schema_creates_tables_columns_and_index():
    capture = _upgrade(_FakeConn())

    assert capture.tables == ["concurrency_groups", "concurrency_ideals"]
    assert capture.columns == [
        ("api_keys", "concurrency_group_id"),
        ("api_keys", "concurrency_overrides"),
    ]
    assert capture.indexes == ["ix_api_keys_concurrency_group_id"]


def test_existing_tables_still_add_missing_columns_and_index():
    conn = _FakeConn(tables={"concurrency_groups", "concurrency_ideals"})

    capture = _upgrade(conn)

    assert capture.tables == []
    assert capture.columns == [
        ("api_keys", "concurrency_group_id"),
        ("api_keys", "concurrency_overrides"),
    ]
    assert capture.indexes == ["ix_api_keys_concurrency_group_id"]


def test_one_existing_api_key_column_still_adds_the_other():
    conn = _FakeConn(
        tables={"concurrency_groups", "concurrency_ideals"},
        columns={("api_keys", "concurrency_group_id")},
    )

    capture = _upgrade(conn)

    assert capture.tables == []
    assert capture.columns == [("api_keys", "concurrency_overrides")]
    assert capture.indexes == ["ix_api_keys_concurrency_group_id"]


def test_existing_columns_still_create_missing_index():
    conn = _FakeConn(
        tables={"concurrency_groups", "concurrency_ideals"},
        columns={
            ("api_keys", "concurrency_group_id"),
            ("api_keys", "concurrency_overrides"),
        },
    )

    capture = _upgrade(conn)

    assert capture.tables == []
    assert capture.columns == []
    assert capture.indexes == ["ix_api_keys_concurrency_group_id"]


def test_existing_objects_are_not_recreated():
    conn = _FakeConn(
        tables={"concurrency_groups", "concurrency_ideals"},
        columns={
            ("api_keys", "concurrency_group_id"),
            ("api_keys", "concurrency_overrides"),
        },
        indexes={"ix_api_keys_concurrency_group_id"},
    )

    capture = _upgrade(conn)

    assert capture.tables == []
    assert capture.columns == []
    assert capture.indexes == []


def test_migration_table_specs_match_metadata():
    capture = _upgrade(_FakeConn())

    for table_name in ("concurrency_groups", "concurrency_ideals"):
        metadata = Base.metadata.tables[table_name]
        args = capture.table_args[table_name]
        assert _migration_columns(args) == _metadata_columns(metadata)
        assert _migration_checks(args) == _metadata_checks(metadata)

    api_keys = Base.metadata.tables["api_keys"]
    for name, column in capture.column_objects.items():
        assert _column_spec(column) == _column_spec(api_keys.c[name])
    assert capture.index_specs == [
        ("ix_api_keys_concurrency_group_id", "api_keys", ("concurrency_group_id",))
    ]
    metadata_index = next(
        index
        for index in api_keys.indexes
        if index.name == "ix_api_keys_concurrency_group_id"
    )
    assert tuple(column.name for column in metadata_index.columns) == (
        "concurrency_group_id",
    )


def test_migration_declares_required_defaults_and_constraints():
    capture = _upgrade(_FakeConn())

    groups = _migration_columns(capture.table_args["concurrency_groups"])
    assert groups["id"]["server_default"] == "gen_random_uuid()"
    assert groups["name"]["unique"] is True
    assert groups["limits"]["type"] == "JSONB"
    assert groups["limits"]["nullable"] is False
    assert groups["limits"]["server_default"] == "'{}'::jsonb"
    assert groups["created_at"]["timezone"] is True
    assert groups["updated_at"]["timezone"] is True

    ideals = _migration_columns(capture.table_args["concurrency_ideals"])
    assert ideals["alias"]["primary_key"] is True
    assert ideals["created_at"]["server_default"] == "now()"
    assert _migration_checks(capture.table_args["concurrency_ideals"]) == {
        "ck_concurrency_ideals_ideal_positive": "ideal > 0"
    }

    api_key_columns = {
        name: _column_spec(column) for name, column in capture.column_objects.items()
    }
    assert api_key_columns["concurrency_group_id"]["nullable"] is True
    assert api_key_columns["concurrency_group_id"]["foreign_keys"] == [
        ("concurrency_groups.id", "SET NULL")
    ]
    assert api_key_columns["concurrency_overrides"]["type"] == "JSONB"
    assert api_key_columns["concurrency_overrides"]["nullable"] is False
    assert api_key_columns["concurrency_overrides"]["server_default"] == "'{}'::jsonb"


def test_downgrade_drops_new_objects():
    module = _load("0014_add_concurrency_controls")
    calls: list[tuple] = []

    def record(kind):
        def _inner(*args, **kwargs):
            calls.append((kind, args, kwargs))

        return _inner

    with (
        patch("alembic.op.drop_index", side_effect=record("index")),
        patch("alembic.op.drop_column", side_effect=record("column")),
        patch("alembic.op.drop_table", side_effect=record("table")),
    ):
        module.downgrade()

    assert calls == [
        (
            "index",
            ("ix_api_keys_concurrency_group_id",),
            {"table_name": "api_keys"},
        ),
        ("column", ("api_keys", "concurrency_overrides"), {}),
        ("column", ("api_keys", "concurrency_group_id"), {}),
        ("table", ("concurrency_ideals",), {}),
        ("table", ("concurrency_groups",), {}),
    ]


def test_revision_chain_follows_status_messages():
    migration = _load("0014_add_concurrency_controls")
    previous = _load("0013_add_status_messages")

    assert migration.revision == "0014"
    assert migration.down_revision == "0013"
    assert previous.revision == "0013"
