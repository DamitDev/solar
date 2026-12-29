"""Add daily uptime rollup tables for the public status page

Revision ID: 0015
Revises: 0013
Create Date: 2026-12-23 00:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0015"
# 0014 is reserved for the open concurrency-limiter PR; this branch chains off
# the current main head so standalone CI can run. Rebase onto 0014 once that PR
# lands (final chain 0013 -> 0014 -> 0015).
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


def upgrade() -> None:
    conn = op.get_bind()
    if not _table_exists(conn, "instance_state_daily_rollup"):
        op.create_table(
            "instance_state_daily_rollup",
            sa.Column("bucket_start", sa.DateTime(timezone=True), nullable=False),
            sa.Column("alias", sa.Text(), nullable=False),
            sa.Column("instance_id", sa.Text(), nullable=False),
            sa.Column("ticks", sa.BigInteger(), nullable=False),
            sa.Column("ticks_up", sa.BigInteger(), nullable=False),
            sa.PrimaryKeyConstraint(
                "bucket_start",
                "alias",
                "instance_id",
                name="instance_state_daily_rollup_pkey",
            ),
        )
    if not _table_exists(conn, "instance_state_daily_rollup_days"):
        op.create_table(
            "instance_state_daily_rollup_days",
            sa.Column("bucket_start", sa.DateTime(timezone=True), nullable=False),
            sa.Column(
                "materialized_at",
                sa.DateTime(timezone=True),
                server_default=sa.func.now(),
                nullable=False,
            ),
            sa.PrimaryKeyConstraint(
                "bucket_start", name="instance_state_daily_rollup_days_pkey"
            ),
        )
    if not _table_exists(conn, "instance_state_daily_rollup_signatures"):
        op.create_table(
            "instance_state_daily_rollup_signatures",
            sa.Column("bucket_start", sa.DateTime(timezone=True), nullable=False),
            sa.Column("instance_id", sa.Text(), nullable=False),
            sa.Column("signature", sa.Text(), nullable=False),
            sa.Column("ticks", sa.BigInteger(), nullable=False),
            sa.PrimaryKeyConstraint(
                "bucket_start",
                "instance_id",
                "signature",
                name="instance_state_daily_rollup_signatures_pkey",
            ),
        )


def downgrade() -> None:
    conn = op.get_bind()
    if _table_exists(conn, "instance_state_daily_rollup_signatures"):
        op.drop_table("instance_state_daily_rollup_signatures")
    if _table_exists(conn, "instance_state_daily_rollup_days"):
        op.drop_table("instance_state_daily_rollup_days")
    if _table_exists(conn, "instance_state_daily_rollup"):
        op.drop_table("instance_state_daily_rollup")
