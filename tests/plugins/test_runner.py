"""Tests for openscientist.plugins.runner."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from openscientist.plugins import (
    ArtifactRef,
    EventSink,
    HookName,
    JobContext,
    PluginExecutionError,
    PluginRegistry,
    PluginRunner,
    PluginTimeoutError,
    StageResult,
    WorkspaceLayout,
    archive_report,
    build_job_context,
    read_events,
)
from openscientist.plugins.registry import PIPELINE_CONFIG_ENV


class _ReviewStubPlugin:
    """Deterministic multi-round reviewer: asks for revision on round 0, passes on round 1+."""

    name = "review_agent"
    hooks: tuple[HookName, ...] = ("after_report",)

    def __init__(self, *, always_revise: bool = False) -> None:
        self.always_revise = always_revise
        self.calls: list[tuple[HookName, int]] = []

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        self.calls.append((hook, ctx.revision_round))
        assert ctx.stage_dir is not None
        critique_path = ctx.stage_dir / "review_critique.md"
        layout = WorkspaceLayout(ctx.workspace_dir)

        if self.always_revise or ctx.revision_round == 0:
            critique_path.write_text("# Critique\n\nRe-check hypothesis H2.\n", encoding="utf-8")
            return StageResult(
                status="revise",
                summary="H2 requires additional validation.",
                target_hypotheses=["H2"],
                artifacts=[
                    ArtifactRef(
                        path=layout.relpath(critique_path),
                        kind="markdown_review",
                        label="Review Critique",
                        mime_type="text/markdown",
                    )
                ],
            )

        critique_path.write_text("# Critique\n\nAll checks passed.\n", encoding="utf-8")
        return StageResult(
            status="pass",
            summary="No remaining issues.",
            artifacts=[
                ArtifactRef(
                    path=layout.relpath(critique_path),
                    kind="markdown_review",
                    label="Review Critique",
                    mime_type="text/markdown",
                )
            ],
        )


class _RecordingPlugin:
    def __init__(self, name: str, hooks: tuple[HookName, ...], trace: list[str]) -> None:
        self.name = name
        self.hooks = hooks
        self._trace = trace

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        self._trace.append(f"{self.name}:{hook}:{ctx.revision_round}")
        return StageResult(status="pass", summary=f"ok from {self.name}")


class _FailingPlugin:
    name = "flaky_plugin"
    hooks: tuple[HookName, ...] = ("after_report",)

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        raise RuntimeError("upstream LLM 503")


class _SlowPlugin:
    name = "slow_plugin"
    hooks: tuple[HookName, ...] = ("after_report",)

    def __init__(self, delay_seconds: float = 5.0) -> None:
        self._delay = delay_seconds

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        await asyncio.sleep(self._delay)
        return StageResult(status="pass")


@pytest.mark.asyncio
async def test_zero_plugin_runner_is_noop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PIPELINE_CONFIG_ENV, raising=False)

    runner = PluginRunner.from_workspace(tmp_path, job_id="job-empty")
    ctx = build_job_context("job-empty", tmp_path, revision_round=0)
    results = await runner.run_hook("after_report", ctx)

    assert results == []
    assert runner.settings.max_revision_rounds == 2
    assert runner.settings.max_revision_iterations == 3
    assert read_events(tmp_path) == []
    assert not (tmp_path / "stages").exists()


@pytest.mark.asyncio
async def test_multi_plugin_order_hook_filtering_and_manifest_persistence(tmp_path: Path) -> None:
    trace: list[str] = []
    registry = PluginRegistry()
    registry.register(_RecordingPlugin("first", ("after_report",), trace))
    registry.register(_RecordingPlugin("other_hook", ("on_job_complete",), trace))
    registry.register(_RecordingPlugin("second", ("after_report", "on_job_complete"), trace))

    sink = EventSink(tmp_path, job_id="job-order")
    runner = PluginRunner(registry=registry, event_sink=sink)
    ctx = build_job_context("job-order", tmp_path, revision_round=0)

    after_results = await runner.run_hook("after_report", ctx)
    assert trace == ["first:after_report:0", "second:after_report:0"]
    assert [r.plugin_name for r in after_results] == ["first", "second"]
    assert all(r.status == "pass" and r.duration_ms is not None for r in after_results)

    events = sink.read_events()
    assert [(e.event, e.plugin) for e in events] == [
        ("stage_started", "first"),
        ("stage_completed", "first"),
        ("stage_started", "second"),
        ("stage_completed", "second"),
    ]
    assert len(runner.layout.load_stage_results()) == 2


@pytest.mark.asyncio
async def test_on_error_warn_records_failure_and_continues(tmp_path: Path) -> None:
    trace: list[str] = []
    registry = PluginRegistry()
    registry.register(_FailingPlugin(), on_error="warn")
    registry.register(_RecordingPlugin("after_failure", ("after_report",), trace))

    sink = EventSink(tmp_path, job_id="job-warn")
    runner = PluginRunner(registry=registry, event_sink=sink)
    ctx = build_job_context("job-warn", tmp_path, revision_round=0)

    results = await runner.run_hook("after_report", ctx)
    assert len(results) == 2
    assert results[0].status == "error"
    assert results[0].error == "RuntimeError: upstream LLM 503"
    assert results[1].status == "pass"
    assert trace == ["after_failure:after_report:0"]

    persisted = runner.layout.load_stage_results()
    by_name = {r.plugin_name: r for r in persisted}
    assert by_name["flaky_plugin"].status == "error"
    assert by_name["after_failure"].status == "pass"

    events = sink.read_events()
    assert [(e.event, e.plugin) for e in events] == [
        ("stage_started", "flaky_plugin"),
        ("stage_failed", "flaky_plugin"),
        ("stage_started", "after_failure"),
        ("stage_completed", "after_failure"),
    ]


@pytest.mark.asyncio
async def test_on_error_abort_persists_failure_and_halts_pipeline(tmp_path: Path) -> None:
    trace: list[str] = []
    registry = PluginRegistry()
    registry.register(_FailingPlugin(), on_error="abort")
    registry.register(_RecordingPlugin("never_runs", ("after_report",), trace))

    sink = EventSink(tmp_path, job_id="job-abort")
    runner = PluginRunner(registry=registry, event_sink=sink)
    ctx = build_job_context("job-abort", tmp_path, revision_round=0)

    with pytest.raises(PluginExecutionError, match="upstream LLM 503") as exc_info:
        await runner.run_hook("after_report", ctx)

    assert exc_info.value.plugin_name == "flaky_plugin"
    assert exc_info.value.hook == "after_report"
    assert exc_info.value.result is not None
    assert exc_info.value.result.status == "error"
    assert trace == []

    persisted = runner.layout.load_stage_results()
    assert len(persisted) == 1
    assert persisted[0].status == "error"
    assert [e.event for e in sink.read_events()] == ["stage_started", "stage_failed"]


@pytest.mark.asyncio
async def test_timeout_warn_and_abort_policies(tmp_path: Path) -> None:
    trace: list[str] = []
    warn_registry = PluginRegistry()
    warn_registry.register(_SlowPlugin(delay_seconds=5.0), on_error="warn", timeout_seconds=0.05)
    warn_registry.register(_RecordingPlugin("after_timeout", ("after_report",), trace))

    warn_ws = tmp_path / "warn_job"
    warn_runner = PluginRunner(
        registry=warn_registry,
        event_sink=EventSink(warn_ws, job_id="job-timeout-warn"),
    )
    results = await warn_runner.run_hook(
        "after_report", build_job_context("job-timeout-warn", warn_ws, revision_round=0)
    )
    assert results[0].status == "timed_out"
    assert results[0].error is not None and "timed out" in results[0].error
    assert results[1].status == "pass"
    assert trace == ["after_timeout:after_report:0"]
    assert [(e.event, e.plugin) for e in read_events(warn_ws)] == [
        ("stage_started", "slow_plugin"),
        ("stage_timed_out", "slow_plugin"),
        ("stage_started", "after_timeout"),
        ("stage_completed", "after_timeout"),
    ]

    abort_registry = PluginRegistry()
    abort_registry.register(_SlowPlugin(delay_seconds=5.0), on_error="abort", timeout_seconds=0.05)
    abort_ws = tmp_path / "abort_job"
    abort_runner = PluginRunner(
        registry=abort_registry,
        event_sink=EventSink(abort_ws, job_id="job-timeout-abort"),
    )
    with pytest.raises(PluginTimeoutError, match="timed out") as exc_info:
        await abort_runner.run_hook(
            "after_report", build_job_context("job-timeout-abort", abort_ws, revision_round=0)
        )
    assert exc_info.value.result is not None
    assert exc_info.value.result.status == "timed_out"
    assert [e.event for e in read_events(abort_ws)] == ["stage_started", "stage_timed_out"]


@pytest.mark.asyncio
async def test_cancelled_error_is_never_swallowed(tmp_path: Path) -> None:
    started = asyncio.Event()

    class _CancellablePlugin:
        name = "cancellable"
        hooks: tuple[HookName, ...] = ("after_report",)

        async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
            started.set()
            await asyncio.sleep(60)
            return StageResult(status="pass")

    registry = PluginRegistry()
    registry.register(_CancellablePlugin(), on_error="warn", timeout_seconds=30.0)
    runner = PluginRunner(registry=registry, event_sink=EventSink(tmp_path, job_id="job-cancel"))

    task = asyncio.create_task(
        runner.run_hook("after_report", build_job_context("job-cancel", tmp_path))
    )
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_multi_round_revision_loop_simulation(tmp_path: Path) -> None:
    (tmp_path / "final_report.md").write_text("# Report v0\n", encoding="utf-8")

    reviewer = _ReviewStubPlugin()
    registry = PluginRegistry()
    registry.register(reviewer)
    sink = EventSink(tmp_path, job_id="job-loop")
    runner = PluginRunner(registry=registry, event_sink=sink)

    revision_round = 0
    archive_report(tmp_path, version=revision_round)

    while True:
        ctx = build_job_context("job-loop", tmp_path, revision_round=revision_round)
        results = await runner.run_hook("after_report", ctx)
        revisions = [r for r in results if r.status == "revise"]
        if not revisions or revision_round >= runner.settings.max_revision_rounds:
            break
        revision_round += 1
        (tmp_path / "final_report.md").write_text(f"# Report v{revision_round}\n", encoding="utf-8")
        archive_report(tmp_path, version=revision_round)

    assert revision_round == 1
    assert reviewer.calls == [("after_report", 0), ("after_report", 1)]
    assert (tmp_path / "stages" / "reports" / "report_v0.md").read_text("utf-8") == "# Report v0\n"
    assert (tmp_path / "stages" / "reports" / "report_v1.md").read_text("utf-8") == "# Report v1\n"
    assert (tmp_path / "final_report.md").read_text("utf-8") == "# Report v1\n"

    persisted = runner.layout.load_stage_results()
    assert [(r.revision_round, r.status, r.target_hypotheses) for r in persisted] == [
        (0, "revise", ["H2"]),
        (1, "pass", []),
    ]
    assert (tmp_path / "stages" / "review_agent" / "round_0" / "review_critique.md").is_file()
    assert (tmp_path / "stages" / "review_agent" / "round_1" / "review_critique.md").is_file()
    assert [e.event for e in sink.read_events()] == [
        "stage_started",
        "stage_completed",
        "stage_started",
        "stage_completed",
    ]


@pytest.mark.asyncio
async def test_after_iteration_routes_to_iter_dirs_and_stamps_iteration_events(
    tmp_path: Path,
) -> None:
    seen_dirs: list[Path] = []

    class _IterSummaryStub:
        name = "iteration_summary"
        hooks: tuple[HookName, ...] = ("after_iteration",)

        async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
            assert ctx.stage_dir is not None
            seen_dirs.append(ctx.stage_dir)
            iter_num = int(ctx.metadata["iteration"])
            summary_file = ctx.stage_dir / "summary.md"
            summary_file.write_text(f"# Iteration {iter_num}\n", encoding="utf-8")
            return StageResult(
                status="pass",
                summary=f"Summary {iter_num}",
                artifacts=[
                    ArtifactRef(
                        path=f"stages/iteration_summary/iter_{iter_num}/summary.md",
                        kind="iteration_summary",
                        label=f"Iteration {iter_num} Summary",
                    )
                ],
            )

    registry = PluginRegistry()
    registry.register(_IterSummaryStub())
    sink = EventSink(tmp_path, job_id="job-iter-stages")
    runner = PluginRunner(registry=registry, event_sink=sink)

    for iter_num in (1, 2):
        ctx = build_job_context(
            "job-iter-stages",
            tmp_path,
            revision_round=0,
            metadata={"iteration": iter_num, "max_iterations": 5},
        )
        results = await runner.run_hook("after_iteration", ctx)
        assert len(results) == 1
        assert results[0].iteration == iter_num

    assert seen_dirs == [
        tmp_path / "stages" / "iteration_summary" / "iter_1",
        tmp_path / "stages" / "iteration_summary" / "iter_2",
    ]
    persisted = runner.layout.load_stage_results()
    assert [(r.plugin_name, r.iteration, r.summary) for r in persisted] == [
        ("iteration_summary", 1, "Summary 1"),
        ("iteration_summary", 2, "Summary 2"),
    ]
    events = sink.read_events()
    assert [(e.event, e.data.get("iteration")) for e in events] == [
        ("stage_started", 1),
        ("stage_completed", 1),
        ("stage_started", 2),
        ("stage_completed", 2),
    ]
