from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import Connection, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

_MIGRATION = (
    Path(__file__).parent.parent
    / "src/openscientist/database/migrations/versions"
    / "2026-12-08_1200_peer_review.py"
)


def _migration() -> ModuleType:
    spec = importlib.util.spec_from_file_location("peer_review_migration", _MIGRATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _columns(connection: Connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'jobs' AND column_name LIKE 'peer_review_%'"
            )
        )
    }


@pytest.mark.asyncio
async def test_peer_review_migration_and_constraints(test_engine: AsyncEngine) -> None:
    module = _migration()

    def run(connection: Connection) -> None:
        transaction = connection.begin()
        try:
            with Operations.context(MigrationContext.configure(connection)):
                module.downgrade()
                assert _columns(connection) == set()
                module.upgrade()
            assert _columns(connection) == {
                "peer_review_enabled",
                "peer_review_literature_rounds",
                "peer_review_qa_pairs_per_criterion",
                "peer_review_iterations",
            }

            with pytest.raises(IntegrityError):
                with connection.begin_nested():
                    connection.execute(
                        text(
                            "INSERT INTO jobs "
                            "(research_question, peer_review_enabled, use_hypotheses) "
                            "VALUES ('needs hypotheses', true, false)"
                        )
                    )

            with pytest.raises(IntegrityError):
                with connection.begin_nested():
                    connection.execute(
                        text(
                            "INSERT INTO jobs "
                            "(research_question, use_hypotheses, peer_review_literature_rounds) "
                            "VALUES ('too many rounds', true, 4)"
                        )
                    )
        finally:
            if transaction.is_active:
                transaction.rollback()

    async with test_engine.connect() as conn:
        await conn.run_sync(run)
