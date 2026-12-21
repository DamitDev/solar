"""Add concurrency controls: groups, per-alias ideals, API key fields

Adds the storage for the policy-based request concurrency limiter (#102):

- ``concurrency_groups``: named per-model concurrency limits as a JSONB map
  ``{alias: limit}``.
- ``concurrency_ideals``: per-alias ideal concurrency (for example core = 8).
- ``api_keys.concurrency_group_id``: nullable group reference, cleared when
  the group is deleted.
- ``api_keys.concurrency_overrides``: per-key per-alias override map; a null
  value explicitly lifts a group limit for that key.

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-21 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _table_exists(conn, table_name: str) -> bool:
    result = conn.execute(
        sa.text(
            "SELECT EXISTS ("
            "  SELECT 1 FROM information_schema.tables"
            "  WHERE table_name = :name"
            "  AND table_schema = current_schema()"
            ")"
        ),
        {"name": table_name},
    )
    return bool(result.scalar())


def _column_exists(conn, table_name: str, column_name: str) -> bool:
    result = conn.execute(
        sa.text(
            "SELECT EXISTS ("
            "  SELECT 1 FROM information_schema.columns"
            "  WHERE table_name = :table_name"
            "    AND column_name = :column_name"
            "    AND table_schema = current_schema()"
            ")"
        ),
        {"table_name": table_name, "column_name": column_name},
    )
    return bool(result.scalar())


def _index_exists(conn, index_name: str) -> bool:
    result = conn.execute(
        sa.text(
            "SELECT EXISTS ("
            "  SELECT 1 FROM pg_indexes"
            "  WHERE indexname = :name"
            "  AND schemaname = current_schema()"
            ")"
        ),
        {"name": index_name},
    )
    return bool(result.scalar())


def upgrade() -> None:
    conn = op.get_bind()
    if not _table_exists(conn, "concurrency_groups"):
        op.create_table(
            "concurrency_groups",
            sa.Column(
                "id",
                postgresql.UUID(as_uuid=False),
                server_default=sa.func.gen_random_uuid(),
                primary_key=True,
            ),
            sa.Column("name", sa.Text(), unique=True, nullable=False),
            sa.Column(
                "limits",
                postgresql.JSONB(),
                nullable=False,
                server_default=sa.text("'{}'::jsonb"),
            ),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
            sa.Column(
                "updated_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
        )

    if not _table_exists(conn, "concurrency_ideals"):
        op.create_table(
            "concurrency_ideals",
            sa.Column("alias", sa.Text(), primary_key=True),
            sa.Column("ideal", sa.Integer(), nullable=False),
            sa.CheckConstraint(
                "ideal > 0", name="ck_concurrency_ideals_ideal_positive"
            ),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
            sa.Column(
                "updated_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
        )

    if not _column_exists(conn, "api_keys", "concurrency_group_id"):
        op.add_column(
            "api_keys",
            sa.Column(
                "concurrency_group_id",
                postgresql.UUID(as_uuid=False),
                sa.ForeignKey("concurrency_groups.id", ondelete="SET NULL"),
                nullable=True,
            ),
        )
    if not _column_exists(conn, "api_keys", "concurrency_overrides"):
        op.add_column(
            "api_keys",
            sa.Column(
                "concurrency_overrides",
                postgresql.JSONB(),
                nullable=False,
                server_default=sa.text("'{}'::jsonb"),
            ),
        )
    if not _index_exists(conn, "ix_api_keys_concurrency_group_id"):
        op.create_index(
            "ix_api_keys_concurrency_group_id", "api_keys", ["concurrency_group_id"]
        )


def downgrade() -> None:
    op.drop_index("ix_api_keys_concurrency_group_id", table_name="api_keys")
    op.drop_column("api_keys", "concurrency_overrides")
    op.drop_column("api_keys", "concurrency_group_id")
    op.drop_table("concurrency_ideals")
    op.drop_table("concurrency_groups")
