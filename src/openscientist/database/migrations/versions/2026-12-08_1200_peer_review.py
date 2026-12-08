"""Store the optional peer-review configuration on a job.

The agent login receives no additional writes: review configuration is fixed
when the job is created. The existing row-level policies still limit both the
web and agent logins to the jobs they may reach.

Revision ID: peer_review
Revises: job_cost_visibility
Create Date: 2026-12-08 12:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "peer_review"
down_revision: str | None = "job_cost_visibility"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "jobs",
        sa.Column(
            "peer_review_enabled",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
            comment="Whether the job runs Open ScholarPeer review and revision",
        ),
    )
    op.add_column(
        "jobs",
        sa.Column(
            "peer_review_literature_rounds",
            sa.Integer(),
            nullable=False,
            server_default="1",
            comment="Configured literature retrieval rounds (1-3)",
        ),
    )
    op.add_column(
        "jobs",
        sa.Column(
            "peer_review_qa_pairs_per_criterion",
            sa.Integer(),
            nullable=False,
            server_default="2",
            comment="Configured Q&A pairs for each review criterion (1-5)",
        ),
    )
    op.add_column(
        "jobs",
        sa.Column(
            "peer_review_iterations",
            sa.Integer(),
            nullable=False,
            server_default="3",
            comment="Maximum review-driven revision turns (1-5)",
        ),
    )
    op.create_check_constraint(
        "ck_jobs_peer_review_literature_rounds",
        "jobs",
        "peer_review_literature_rounds BETWEEN 1 AND 3",
    )
    op.create_check_constraint(
        "ck_jobs_peer_review_qa_pairs",
        "jobs",
        "peer_review_qa_pairs_per_criterion BETWEEN 1 AND 5",
    )
    op.create_check_constraint(
        "ck_jobs_peer_review_iterations",
        "jobs",
        "peer_review_iterations BETWEEN 1 AND 5",
    )
    op.create_check_constraint(
        "ck_jobs_peer_review_requires_hypotheses",
        "jobs",
        "NOT peer_review_enabled OR use_hypotheses",
    )


def downgrade() -> None:
    for name in (
        "ck_jobs_peer_review_requires_hypotheses",
        "ck_jobs_peer_review_iterations",
        "ck_jobs_peer_review_qa_pairs",
        "ck_jobs_peer_review_literature_rounds",
    ):
        op.drop_constraint(name, "jobs", type_="check")
    op.drop_column("jobs", "peer_review_iterations")
    op.drop_column("jobs", "peer_review_qa_pairs_per_criterion")
    op.drop_column("jobs", "peer_review_literature_rounds")
    op.drop_column("jobs", "peer_review_enabled")
