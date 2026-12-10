"""Shared fixtures for plugin end-to-end orchestrator tests."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from openscientist.agent.base import IterationResult, TurnOutcome
from openscientist.database.models import Job, User
from openscientist.exec_broker_client import BudgetCheck
from openscientist.knowledge_state import KnowledgeState
from openscientist.orchestrator import discovery, report
from openscientist.plugins.registry import PIPELINE_CONFIG_ENV
from openscientist.settings import clear_settings_cache
from tests.db_logins import ADMIN_PASSWORD, login_url

_LOGIN_PASSWORD = "hooks-test-login"


@asynccontextmanager
async def _committed(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session


class JobTestEnv:
    """Real PostgreSQL job row paired with its workspace directory."""

    def __init__(self, job_id: str, job_dir: Path, engine: AsyncEngine) -> None:
        self.job_id = job_id
        self.job_dir = job_dir
        self.engine = engine

    async def db_status(self) -> tuple[str, str | None, int]:
        async with self.engine.connect() as conn:
            row = (
                await conn.execute(
                    text("SELECT status, stop_note, current_iteration FROM jobs WHERE id = :id"),
                    {"id": UUID(self.job_id)},
                )
            ).one()
            return str(row[0]), (str(row[1]) if row[1] is not None else None), int(row[2])


class FakeDiscoveryExecutor:
    """Deterministic agent driving real discovery, revision, report, and consensus turns."""

    file_write_tool = "Write"

    def __init__(self, job_id: str, job_dir: Path) -> None:
        self._job_id = job_id
        self._job_dir = job_dir
        self.model_profile = SimpleNamespace(context_window_tokens=131072)
        self.turns: list[tuple[str, bool]] = []
        self.report_writes = 0
        self._mtime_ns = 1_700_000_000_000_000_000

    def apply_runtime_environment(self) -> None:
        return None

    async def prepare_job_workspace(self, *, use_hypotheses: bool = False) -> None:
        return None

    async def warm_model_profile(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    def prompt_fragments(self) -> Any:
        return SimpleNamespace(mcp_tool_prefix="mcp__openscientist__")

    async def run_iteration(self, prompt: str, *, reset_session: bool = False) -> IterationResult:
        self.turns.append((prompt, reset_session))
        if "final_report.md" in prompt and "Do **not** rewrite `final_report.md`" not in prompt:
            version = self.report_writes
            self.report_writes += 1
            report_path = self._job_dir / "final_report.md"
            report_path.write_text(
                f"# Discovery Report v{version}\n\nSynthesized findings for version {version}.\n",
                encoding="utf-8",
            )
            self._mtime_ns += 1_000_000_000
            os.utime(report_path, ns=(self._mtime_ns, self._mtime_ns))
            return IterationResult(
                outcome=TurnOutcome.COMPLETED,
                output=f"Wrote final_report.md v{version}",
                tool_calls=1,
                transcript=[],
            )
        if "set_consensus_answer" in prompt:
            ks = await KnowledgeState.load_from_database(self._job_id)
            ks.data["consensus_answer"] = f"Consensus v{self.report_writes - 1}"
            await ks.save_to_database(self._job_id)
            return IterationResult(
                outcome=TurnOutcome.COMPLETED,
                output="Recorded consensus answer",
                tool_calls=1,
                transcript=[],
            )
        return IterationResult(
            outcome=TurnOutcome.COMPLETED,
            output="Completed analysis turn",
            tool_calls=2,
            transcript=[],
        )


def patch_orchestrator_io(
    monkeypatch: pytest.MonkeyPatch,
    executor: FakeDiscoveryExecutor,
    *,
    budget_side_effect: Any = None,
) -> None:
    monkeypatch.setattr(discovery, "_build_agent_executor", lambda *args, **kwargs: executor)
    monkeypatch.setattr(discovery, "_sync_version_metadata", AsyncMock())
    monkeypatch.setattr(report, "_try_generate_report_pdf", AsyncMock())
    if budget_side_effect is None:
        monkeypatch.setattr(
            discovery,
            "ask_budget",
            AsyncMock(return_value=BudgetCheck(ok=True, limit=None, message="")),
        )
    else:
        monkeypatch.setattr(
            discovery,
            "ask_budget",
            AsyncMock(side_effect=budget_side_effect),
        )


@pytest_asyncio.fixture
async def make_job_env(
    test_engine: AsyncEngine,
    test_database_url: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Create a real Job row with an RLS-scoped agent login and job_dir."""
    created: list[tuple[str, str, UUID]] = []
    monkeypatch.delenv(PIPELINE_CONFIG_ENV, raising=False)

    async def _create(
        *,
        max_iterations: int = 1,
        investigation_mode: str = "autonomous",
    ) -> JobTestEnv:
        async with _committed(test_engine) as session:
            owner = User(email=f"hooks-{uuid4().hex[:10]}@example.com", name="Hooks Owner")
            session.add(owner)
            await session.flush()
            job = Job(
                owner_id=owner.id,
                research_question="Does pathway X regulate phenotype Y?",
                status="running",
                max_iterations=max_iterations,
                current_iteration=1,
                investigation_mode=investigation_mode,
                llm_provider="anthropic",
                llm_config={"model": "claude-sonnet-4-6"},
            )
            session.add(job)
            await session.commit()
            job_id = str(job.id)
            owner_id = owner.id

        job_dir = tmp_path / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        role = f"agent_{uuid4().hex}"
        async with test_engine.begin() as conn:
            await conn.execute(
                text(
                    f"CREATE ROLE {role} LOGIN PASSWORD '{_LOGIN_PASSWORD}' "
                    "IN ROLE openscientist_agent"
                )
            )
            await conn.execute(
                text("INSERT INTO agent_job_roles (role_name, job_id) VALUES (:role, :job)"),
                {"role": role, "job": job_id},
            )

        monkeypatch.setenv("DATABASE_URL", login_url(test_database_url, role, _LOGIN_PASSWORD))
        monkeypatch.setenv(
            "ADMIN_DATABASE_URL",
            login_url(test_database_url, "openscientist_admin", ADMIN_PASSWORD),
        )
        clear_settings_cache()

        created.append((job_id, role, owner_id))
        return JobTestEnv(job_id, job_dir, test_engine)

    try:
        yield _create
    finally:
        monkeypatch.undo()
        clear_settings_cache()
        async with test_engine.begin() as conn:
            for job_id, role, owner_id in reversed(created):
                await conn.execute(
                    text("DELETE FROM agent_job_roles WHERE role_name = :role"), {"role": role}
                )
                await conn.execute(text(f"DROP ROLE IF EXISTS {role}"))
                await conn.execute(text("DELETE FROM jobs WHERE id = :job"), {"job": job_id})
                await conn.execute(text("DELETE FROM users WHERE id = :user"), {"user": owner_id})
