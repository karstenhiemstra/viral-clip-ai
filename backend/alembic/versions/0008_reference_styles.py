"""Reference-video style profiles (app.video.style_analysis)

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-29 15:00:00
"""
from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    op.create_table(
        "reference_styles",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False, server_default=""),
        sa.Column("source_video_id", sa.Integer(), nullable=True),
        sa.Column("source_filename", sa.String(length=300), nullable=False, server_default=""),
        sa.Column("profile", JSON, nullable=False, server_default="{}"),
        sa.Column("render_params", JSON, nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["source_video_id"], ["videos.id"], ondelete="SET NULL"),
    )
    op.create_index("ix_reference_styles_source_video_id", "reference_styles", ["source_video_id"])


def downgrade() -> None:
    op.drop_index("ix_reference_styles_source_video_id", table_name="reference_styles")
    op.drop_table("reference_styles")
