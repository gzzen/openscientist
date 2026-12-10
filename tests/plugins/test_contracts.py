"""Tests for openscientist.plugins.contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from openscientist.plugins.contracts import (
    LIVE_REPORT_FILENAME,
    ArtifactRef,
    HookName,
    JobContext,
    PluginConfigError,
    PluginError,
    PluginExecutionError,
    PluginTimeoutError,
    StagePlugin,
    StageResult,
    validate_relative_path,
)


class _DummyPlugin:
    name = "dummy"
    hooks: tuple[HookName, ...] = ("after_report",)

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        return StageResult(
            plugin_name=self.name,
            hook=hook,
            revision_round=ctx.revision_round,
            status="pass",
        )


@pytest.mark.parametrize(
    "valid_path",
    [
        "final_report.md",
        "stages/reports/report_v0.md",
        "stages/review_agent/round_0/review_critique.md",
        "plots/fig-1_v2.png",
    ],
)
def test_validate_relative_path_accepts_safe_paths(valid_path: str) -> None:
    assert validate_relative_path(valid_path) == valid_path


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "",
        "/",
        "/etc/passwd",
        ".",
        "..",
        "./stages/a.md",
        "stages/./a.md",
        "stages/../secret.txt",
        "../outside.md",
        "stages//double.md",
        "stages/trailing/",
        "stages\\windows.md",
        "stages/nul\x00byte.md",
    ],
)
def test_artifact_ref_rejects_unsafe_paths(unsafe_path: str) -> None:
    with pytest.raises(ValidationError, match="unsafe relative artifact path"):
        ArtifactRef(path=unsafe_path, kind="markdown_review")


def test_artifact_ref_round_trip_and_extra_forbid() -> None:
    ref = ArtifactRef(
        path="stages/review_agent/round_0/review_critique.md",
        kind="markdown_review",
        label="Methodology Critique",
        mime_type="text/markdown",
        metadata={"severity": "major"},
    )
    restored = ArtifactRef.model_validate_json(ref.model_dump_json())
    assert restored == ref

    with pytest.raises(ValidationError):
        ArtifactRef.model_validate(
            {
                "path": "stages/review_agent/round_0/review_critique.md",
                "kind": "markdown_review",
                "unexpected": True,
            }
        )


def test_job_context_defaults_report_path(tmp_path: Path) -> None:
    ctx = JobContext(job_id="job-123", workspace_dir=tmp_path)
    assert ctx.report_path == tmp_path / LIVE_REPORT_FILENAME
    assert ctx.revision_round == 0
    assert ctx.knowledge_state_path is None
    assert ctx.stage_dir is None
    assert ctx.research_question == ""
    assert ctx.metadata == {}

    from_dict = JobContext.model_validate({"job_id": "job-123", "workspace_dir": str(tmp_path)})
    assert from_dict.report_path == tmp_path / LIVE_REPORT_FILENAME


def test_job_context_preserves_explicit_report_path_and_validates_fields(tmp_path: Path) -> None:
    custom_report = tmp_path / "stages" / "reports" / "report_v1.md"
    ctx = JobContext(
        job_id="job-456",
        workspace_dir=tmp_path,
        revision_round=1,
        report_path=custom_report,
        research_question="Does X regulate Y?",
    )
    assert ctx.report_path == custom_report
    assert ctx.revision_round == 1

    with pytest.raises(ValidationError):
        JobContext(job_id="", workspace_dir=tmp_path)

    with pytest.raises(ValidationError):
        JobContext(job_id="job-456", workspace_dir=tmp_path, revision_round=-1)


def test_stage_result_serialization_and_validation() -> None:
    artifact = ArtifactRef(
        path="stages/review_agent/round_0/review_critique.md",
        kind="markdown_review",
        label="Review",
    )
    result = StageResult(
        plugin_name="review_agent",
        hook="after_report",
        revision_round=0,
        status="revise",
        summary="Hypothesis H2 lacks a negative control.",
        target_hypotheses=["H2"],
        artifacts=[artifact],
        duration_ms=420,
        metadata={"model": "test-model"},
    )
    raw = result.model_dump_json()
    restored = StageResult.model_validate_json(raw)
    assert restored == result

    with pytest.raises(ValidationError):
        StageResult.model_validate({"status": "invalid_status"})

    with pytest.raises(ValidationError):
        StageResult(status="pass", duration_ms=-1)


def test_stage_plugin_runtime_protocol_check(tmp_path: Path) -> None:
    plugin = _DummyPlugin()
    assert isinstance(plugin, StagePlugin)
    assert not isinstance(object(), StagePlugin)

    ctx = JobContext(job_id="job-789", workspace_dir=tmp_path)
    assert ctx.report_path == tmp_path / LIVE_REPORT_FILENAME


@pytest.mark.asyncio
async def test_stage_plugin_async_run(tmp_path: Path) -> None:
    plugin = _DummyPlugin()
    ctx = JobContext(job_id="job-789", workspace_dir=tmp_path, revision_round=2)
    result = await plugin.run("after_report", ctx)
    assert result.status == "pass"
    assert result.plugin_name == "dummy"
    assert result.hook == "after_report"
    assert result.revision_round == 2


def test_exception_hierarchy() -> None:
    result = StageResult(plugin_name="review_agent", hook="after_report", status="timed_out")
    timeout_err = PluginTimeoutError(
        "timed out",
        plugin_name="review_agent",
        hook="after_report",
        result=result,
    )
    assert isinstance(timeout_err, PluginExecutionError)
    assert isinstance(timeout_err, PluginError)
    assert timeout_err.plugin_name == "review_agent"
    assert timeout_err.hook == "after_report"
    assert timeout_err.result == result

    cfg_err = PluginConfigError("bad config")
    assert isinstance(cfg_err, PluginError)
