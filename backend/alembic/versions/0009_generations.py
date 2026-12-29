"""Generations: full script/topic + reference-style -> rendered-video runs (app.services.generation)

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-29 16:00:00
"""
from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.create_table(
        "generations",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("topic", sa.String(length=300), nullable=False, server_default=""),
        sa.Column("script", sa.Text(), nullable=False, server_default=""),
        sa.Column("reference_style_id", sa.Integer(), nullable=True),
        sa.Column("orientation", sa.String(length=16), nullable=False, server_default="portrait"),
        sa.Column("target_seconds", sa.Float(), nullable=True),
        sa.Column("music", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("seed", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("scenes", JSON, nullable=False, server_default="[]"),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="queued"),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("job_id", sa.Integer(), nullable=True),
        sa.Column("render_key", sa.String(length=500), nullable=True),
        sa.Column("thumbnail_key", sa.String(length=500), nullable=True),
        sa.Column("render_meta", JSON, nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["reference_style_id"], ["reference_styles.id"], ondelete="SET NULL"),
    )
    op.create_index("ix_generations_reference_style_id", "generations", ["reference_style_id"])
    op.create_index("ix_generations_status", "generations", ["status"])


def downgrade() -> None:
    op.drop_index("ix_generations_status", table_name="generations")
    op.drop_index("ix_generations_reference_style_id", table_name="generations")
    op.drop_table("generations")
