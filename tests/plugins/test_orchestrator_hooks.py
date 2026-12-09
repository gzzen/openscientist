"""End-to-end Milestone 2 verification tests for orchestrator lifecycle hooks."""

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
from openscientist.orchestrator.discovery import run_discovery_async
from openscientist.plugins import (
    ArtifactRef,
    HookName,
    JobContext,
    StageResult,
    WorkspaceLayout,
    read_events,
)
from openscientist.plugins.registry import PIPELINE_CONFIG_ENV
from openscientist.settings import clear_settings_cache
from tests.db_logins import ADMIN_PASSWORD, login_url

_LOGIN_PASSWORD = "hooks-test-login"


# ── Deterministic real StagePlugin classes loaded via job_dir/pipeline.toml ──


class ReviseOncePlugin:
    """Returns 'revise' with a markdown review on round 0 and 'pass' on round 1+."""

    name = "review_agent"
    hooks: tuple[HookName, ...] = ("after_report",)

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        assert ctx.stage_dir is not None
        assert ctx.report_path.is_file()
        layout = WorkspaceLayout(ctx.workspace_dir)
        critique_path = ctx.stage_dir / "review_critique.md"

        if ctx.revision_round == 0:
            critique_path.write_text(
                "# Methodology Review\n\nRe-investigate H2 with a negative control.\n",
                encoding="utf-8",
            )
            return StageResult(
                status="revise",
                summary="Hypothesis H2 requires an additional negative control.",
                target_hypotheses=["H2"],
                artifacts=[
                    ArtifactRef(
                        path=layout.relpath(critique_path),
                        kind="markdown_review",
                        label="Methodology Review",
                        mime_type="text/markdown",
                    )
                ],
            )

        critique_path.write_text(
            "# Methodology Review\n\nAll concerns resolved.\n", encoding="utf-8"
        )
        return StageResult(
            status="pass",
            summary="Revised report resolves all review concerns.",
            artifacts=[
                ArtifactRef(
                    path=layout.relpath(critique_path),
                    kind="markdown_review",
                    label="Final Review",
                    mime_type="text/markdown",
                )
            ],
        )


class AlwaysRevisePlugin:
    """Always requests revision so max_revision_rounds enforcement can be verified."""

    name = "strict_reviewer"
    hooks: tuple[HookName, ...] = ("after_report",)

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        assert ctx.stage_dir is not None
        layout = WorkspaceLayout(ctx.workspace_dir)
        note_path = ctx.stage_dir / "review_critique.md"
        note_path.write_text(
            f"# Round {ctx.revision_round}\n\nStill needs work.\n", encoding="utf-8"
        )
        return StageResult(
            status="revise",
            summary=f"Round {ctx.revision_round} still requires revision.",
            target_hypotheses=["H1"],
            artifacts=[
                ArtifactRef(
                    path=layout.relpath(note_path),
                    kind="markdown_review",
                    label=f"Critique round {ctx.revision_round}",
                    mime_type="text/markdown",
                )
            ],
        )


class CrashingReviewerPlugin:
    """Raises an exception on after_report to test on_error='warn' and 'abort'."""

    name = "crashing_reviewer"
    hooks: tuple[HookName, ...] = ("after_report",)

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        raise RuntimeError("reviewer service unavailable")


class CompletionRecorderPlugin:
    """Records the final revision_round seen on on_job_complete."""

    name = "completion_recorder"
    hooks: tuple[HookName, ...] = ("on_job_complete",)

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        assert ctx.stage_dir is not None
        marker = ctx.stage_dir / "completed.txt"
        marker.write_text(f"completed_round={ctx.revision_round}\n", encoding="utf-8")
        return StageResult(
            status="pass",
            summary=f"Recorded completion at round {ctx.revision_round}",
            metadata={"revision_round": ctx.revision_round},
        )


# ── Real PostgreSQL job environment fixture ──


@asynccontextmanager
async def _committed(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session


class _JobEnv:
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

    async def _create(*, max_iterations: int = 1) -> _JobEnv:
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
        return _JobEnv(job_id, job_dir, test_engine)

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


class _FakeDiscoveryExecutor:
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
            # Ensure strictly newer mtime across back-to-back fast writes on coarse filesystems.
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


def _patch_orchestrator_io(
    monkeypatch: pytest.MonkeyPatch,
    executor: _FakeDiscoveryExecutor,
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


# ── Verification Checkpoint 1: Zero-plugin regression test ──


@pytest.mark.asyncio
async def test_checkpoint1_zero_plugin_regression(
    make_job_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    env: _JobEnv = await make_job_env(max_iterations=2)
    (env.job_dir / "pipeline.toml").write_text("", encoding="utf-8")

    executor = _FakeDiscoveryExecutor(env.job_id, env.job_dir)
    _patch_orchestrator_io(monkeypatch, executor)

    result = await run_discovery_async(env.job_dir)

    assert result["status"] == "completed"
    status, stop_note, current_iteration = await env.db_status()
    assert status == "completed"
    assert stop_note is None
    assert current_iteration == 2
    assert executor.report_writes == 1

    # Primary discovery (2 turns) + report (1) + consensus (1) = 4 turns; zero revision turns.
    assert len(executor.turns) == 4
    assert not any("# Revision Round" in prompt for prompt, _ in executor.turns)

    live_report = (env.job_dir / "final_report.md").read_text("utf-8")
    v0_report = (env.job_dir / "stages" / "reports" / "report_v0.md").read_text("utf-8")
    assert live_report == v0_report
    assert "Discovery Report v0" in live_report
    assert not (env.job_dir / "stages" / "reports" / "report_v1.md").exists()

    events = read_events(env.job_dir)
    assert [e.event for e in events] == [
        "job_started",
        "iteration_completed",
        "iteration_completed",
        "report_archived",
        "job_completed",
    ]


# ── Verification Checkpoint 2: Deterministic reviewer loop test ──


@pytest.mark.asyncio
async def test_checkpoint2_reviewer_revise_and_regenerate_loop(
    make_job_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    env: _JobEnv = await make_job_env(max_iterations=1)
    (env.job_dir / "pipeline.toml").write_text(
        f"""
[pipeline]
max_revision_rounds = 2
max_revision_iterations = 2

[[plugins]]
name = "review_agent"
target = "{__name__}:ReviseOncePlugin"
hooks = ["after_report"]
on_error = "warn"

[[plugins]]
name = "completion_recorder"
target = "{__name__}:CompletionRecorderPlugin"
hooks = ["on_job_complete"]
on_error = "abort"
""",
        encoding="utf-8",
    )

    executor = _FakeDiscoveryExecutor(env.job_id, env.job_dir)
    _patch_orchestrator_io(monkeypatch, executor)

    result = await run_discovery_async(env.job_dir)

    assert result["status"] == "completed"
    status, _, current_iteration = await env.db_status()
    assert status == "completed"
    # Revision iterations must not inflate current_iteration past max_iterations.
    assert current_iteration == 1
    assert executor.report_writes == 2

    revision_turns = [(p, reset) for p, reset in executor.turns if "# Revision Round 1" in p]
    assert len(revision_turns) == 2
    assert revision_turns[0][1] is True
    assert revision_turns[1][1] is False
    assert "stages/review_agent/round_0/review_critique.md" in revision_turns[0][0]
    assert "`H2`" in revision_turns[0][0]
    assert "`mcp__openscientist__execute_code`" in revision_turns[0][0]

    assert (env.job_dir / "provenance" / "revision_r1_iter1_transcript.json").is_file()
    assert (env.job_dir / "provenance" / "revision_r1_iter2_transcript.json").is_file()

    v0 = (env.job_dir / "stages" / "reports" / "report_v0.md").read_text("utf-8")
    v1 = (env.job_dir / "stages" / "reports" / "report_v1.md").read_text("utf-8")
    live = (env.job_dir / "final_report.md").read_text("utf-8")
    assert "Discovery Report v0" in v0
    assert "Discovery Report v1" in v1
    assert live == v1

    layout = WorkspaceLayout(env.job_dir)
    stage_results = layout.load_stage_results()
    assert [(r.plugin_name, r.revision_round, r.status) for r in stage_results] == [
        ("review_agent", 0, "revise"),
        ("completion_recorder", 1, "pass"),
        ("review_agent", 1, "pass"),
    ]
    assert (env.job_dir / "stages" / "completion_recorder" / "round_1" / "completed.txt").read_text(
        "utf-8"
    ) == "completed_round=1\n"

    event_names = [e.event for e in read_events(env.job_dir)]
    assert event_names == [
        "job_started",
        "iteration_completed",
        "report_archived",
        "stage_started",
        "stage_completed",
        "revision_started",
        "revision_iteration_completed",
        "revision_iteration_completed",
        "report_archived",
        "stage_started",
        "stage_completed",
        "stage_started",
        "stage_completed",
        "job_completed",
    ]


# ── Verification Checkpoint 3: Cap, failure policy, and budget-stop tests ──


@pytest.mark.asyncio
async def test_checkpoint3_max_revision_rounds_cap_terminates_cleanly(
    make_job_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    env: _JobEnv = await make_job_env(max_iterations=1)
    (env.job_dir / "pipeline.toml").write_text(
        f"""
[pipeline]
max_revision_rounds = 2
max_revision_iterations = 1

[[plugins]]
name = "strict_reviewer"
target = "{__name__}:AlwaysRevisePlugin"
hooks = ["after_report"]
""",
        encoding="utf-8",
    )

    executor = _FakeDiscoveryExecutor(env.job_id, env.job_dir)
    _patch_orchestrator_io(monkeypatch, executor)

    result = await run_discovery_async(env.job_dir)

    assert result["status"] == "completed"
    assert executor.report_writes == 3
    for version in (0, 1, 2):
        archived = (env.job_dir / "stages" / "reports" / f"report_v{version}.md").read_text("utf-8")
        assert f"Discovery Report v{version}" in archived
    assert not (env.job_dir / "stages" / "reports" / "report_v3.md").exists()
    assert (env.job_dir / "final_report.md").read_text("utf-8") == (
        env.job_dir / "stages" / "reports" / "report_v2.md"
    ).read_text("utf-8")


@pytest.mark.asyncio
async def test_checkpoint3_on_error_warn_completes_without_corrupting_report(
    make_job_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    env: _JobEnv = await make_job_env(max_iterations=1)
    (env.job_dir / "pipeline.toml").write_text(
        f"""
[[plugins]]
name = "crashing_reviewer"
target = "{__name__}:CrashingReviewerPlugin"
hooks = ["after_report"]
on_error = "warn"
""",
        encoding="utf-8",
    )

    executor = _FakeDiscoveryExecutor(env.job_id, env.job_dir)
    _patch_orchestrator_io(monkeypatch, executor)

    result = await run_discovery_async(env.job_dir)

    assert result["status"] == "completed"
    status, _, _ = await env.db_status()
    assert status == "completed"
    assert (env.job_dir / "final_report.md").read_text("utf-8") == (
        env.job_dir / "stages" / "reports" / "report_v0.md"
    ).read_text("utf-8")

    stage_results = WorkspaceLayout(env.job_dir).load_stage_results()
    assert len(stage_results) == 1
    assert stage_results[0].status == "error"
    assert "reviewer service unavailable" in (stage_results[0].error or "")
    assert "stage_failed" in [e.event for e in read_events(env.job_dir)]


@pytest.mark.asyncio
async def test_checkpoint3_on_error_abort_fails_job_without_corrupting_report(
    make_job_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    env: _JobEnv = await make_job_env(max_iterations=1)
    (env.job_dir / "pipeline.toml").write_text(
        f"""
[[plugins]]
name = "crashing_reviewer"
target = "{__name__}:CrashingReviewerPlugin"
hooks = ["after_report"]
on_error = "abort"
""",
        encoding="utf-8",
    )

    executor = _FakeDiscoveryExecutor(env.job_id, env.job_dir)
    _patch_orchestrator_io(monkeypatch, executor)

    result = await run_discovery_async(env.job_dir)

    assert result["status"] == "failed"
    status, _, _ = await env.db_status()
    assert status == "failed"
    # Archived v0 and final_report.md remain intact.
    assert "Discovery Report v0" in (env.job_dir / "final_report.md").read_text("utf-8")
    assert "Discovery Report v0" in (env.job_dir / "stages" / "reports" / "report_v0.md").read_text(
        "utf-8"
    )

    event_names = [e.event for e in read_events(env.job_dir)]
    assert "stage_failed" in event_names
    assert event_names[-1] == "job_failed"


@pytest.mark.asyncio
async def test_budget_stop_runs_after_report_but_skips_revision_iterations(
    make_job_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    env: _JobEnv = await make_job_env(max_iterations=2)
    (env.job_dir / "pipeline.toml").write_text(
        f"""
[pipeline]
max_revision_rounds = 2
max_revision_iterations = 2

[[plugins]]
name = "strict_reviewer"
target = "{__name__}:AlwaysRevisePlugin"
hooks = ["after_report"]
""",
        encoding="utf-8",
    )

    executor = _FakeDiscoveryExecutor(env.job_id, env.job_dir)
    _patch_orchestrator_io(
        monkeypatch,
        executor,
        budget_side_effect=[
            BudgetCheck(ok=True, limit=None, message=""),
            BudgetCheck(ok=False, limit="job_budget", message="Reached $5.00 job budget"),
        ],
    )

    result = await run_discovery_async(env.job_dir)

    assert result["status"] == "completed"
    status, stop_note, _ = await env.db_status()
    assert status == "completed"
    assert stop_note == "Reached $5.00 job budget"
    assert executor.report_writes == 1
    assert not any("# Revision Round" in prompt for prompt, _ in executor.turns)
    # Advisory after_report still ran on v0, but revision iterations were skipped.
    stage_results = WorkspaceLayout(env.job_dir).load_stage_results()
    assert [(r.plugin_name, r.revision_round, r.status) for r in stage_results] == [
        ("strict_reviewer", 0, "revise"),
    ]
