"""add_superseded_to_ingestion_attempt_status

Revision ID: 1f4aac88a0fe
Revises: 406d21c97544
Create Date: 2026-12-25 16:38:16.640750

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '1f4aac88a0fe'
down_revision: Union[str, Sequence[str], None] = '406d21c97544'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_constraint(
        "ingestion_attempt_status",
        "ingestion_attempts",
        type_="check",
    )
    op.create_check_constraint(
        "ingestion_attempt_status",
        "ingestion_attempts",
        "status IN ('PENDING', 'PROCESSING', 'SUCCEEDED', 'FAILED', 'SUPERSEDED')",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ingestion_attempt_status",
        "ingestion_attempts",
        type_="check",
    )
    op.create_check_constraint(
        "ingestion_attempt_status",
        "ingestion_attempts",
        "status IN ('PENDING', 'PROCESSING', 'SUCCEEDED', 'FAILED')",
    )
