"""End-to-end Milestone 2 verification tests for orchestrator lifecycle hooks."""

from __future__ import annotations

from typing import Any

import pytest

from openscientist.exec_broker_client import BudgetCheck
from openscientist.orchestrator.discovery import run_discovery_async
from openscientist.plugins import (
    ArtifactRef,
    HookName,
    JobContext,
    StageResult,
    WorkspaceLayout,
    read_events,
)
from tests.plugins.conftest import (
    FakeDiscoveryExecutor,
    JobTestEnv,
    patch_orchestrator_io,
)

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


# ── Verification Checkpoint 1: Zero-plugin regression test ──


@pytest.mark.asyncio
async def test_checkpoint1_zero_plugin_regression(
    make_job_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    env: JobTestEnv = await make_job_env(max_iterations=2)
    (env.job_dir / "pipeline.toml").write_text("", encoding="utf-8")

    executor = FakeDiscoveryExecutor(env.job_id, env.job_dir)
    patch_orchestrator_io(monkeypatch, executor)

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
    env: JobTestEnv = await make_job_env(max_iterations=1)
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

    executor = FakeDiscoveryExecutor(env.job_id, env.job_dir)
    patch_orchestrator_io(monkeypatch, executor)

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
    env: JobTestEnv = await make_job_env(max_iterations=1)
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

    executor = FakeDiscoveryExecutor(env.job_id, env.job_dir)
    patch_orchestrator_io(monkeypatch, executor)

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
    env: JobTestEnv = await make_job_env(max_iterations=1)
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

    executor = FakeDiscoveryExecutor(env.job_id, env.job_dir)
    patch_orchestrator_io(monkeypatch, executor)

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
    env: JobTestEnv = await make_job_env(max_iterations=1)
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

    executor = FakeDiscoveryExecutor(env.job_id, env.job_dir)
    patch_orchestrator_io(monkeypatch, executor)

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
    env: JobTestEnv = await make_job_env(max_iterations=2)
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

    executor = FakeDiscoveryExecutor(env.job_id, env.job_dir)
    patch_orchestrator_io(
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
