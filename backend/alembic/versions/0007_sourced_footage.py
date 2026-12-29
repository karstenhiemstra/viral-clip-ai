"""Provenance ledger for auto-sourced stock footage (Pexels/Pixabay/Wikimedia Commons)

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-29 14:00:00
"""
from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "sourced_footage",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("source", sa.String(length=16), nullable=False),
        sa.Column("source_id", sa.String(length=200), nullable=False),
        sa.Column("query", sa.String(length=300), nullable=False, server_default=""),
        sa.Column("page_url", sa.String(length=600), nullable=False, server_default=""),
        sa.Column("download_url", sa.String(length=1000), nullable=False, server_default=""),
        sa.Column("preview_url", sa.String(length=1000), nullable=True),
        sa.Column("license", sa.String(length=160), nullable=False, server_default=""),
        sa.Column("credit", sa.String(length=300), nullable=True),
        sa.Column("width", sa.Integer(), nullable=True),
        sa.Column("height", sa.Integer(), nullable=True),
        sa.Column("duration", sa.Float(), nullable=True),
        sa.Column("storage_key", sa.String(length=500), nullable=True),
        sa.Column("bytes", sa.Integer(), nullable=True),
        sa.Column("used_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_used_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("source", "source_id", name="uq_sourced_footage_source_id"),
    )
    op.create_index("ix_sourced_footage_source", "sourced_footage", ["source"])


def downgrade() -> None:
    op.drop_index("ix_sourced_footage_source", table_name="sourced_footage")
    op.drop_table("sourced_footage")
