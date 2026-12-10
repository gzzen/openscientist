"""Tests for openscientist.plugins.workspace."""

from __future__ import annotations

from pathlib import Path

import pytest

from openscientist.plugins.contracts import ArtifactRef, StageResult
from openscientist.plugins.workspace import (
    EVENTS_FILENAME,
    REPORTS_DIRNAME,
    STAGE_RESULT_FILENAME,
    STAGES_DIRNAME,
    WorkspaceLayout,
    archive_report,
    build_job_context,
    validate_plugin_name,
)


@pytest.mark.parametrize(
    "valid_name",
    [
        "review_agent",
        "citation-verifier",
        "audit2",
        "a",
    ],
)
def test_validate_plugin_name_accepts_valid_names(valid_name: str) -> None:
    assert validate_plugin_name(valid_name) == valid_name


@pytest.mark.parametrize(
    "invalid_name",
    [
        "",
        "reports",
        "ReviewAgent",
        "../escape",
        "a/b",
        "_leading_underscore",
        "-leading-dash",
        "has space",
        "a" * 65,
    ],
)
def test_validate_plugin_name_rejects_invalid_names(invalid_name: str) -> None:
    with pytest.raises(ValueError, match="invalid plugin name"):
        validate_plugin_name(invalid_name)


def test_workspace_layout_paths(tmp_path: Path) -> None:
    layout = WorkspaceLayout(tmp_path)
    assert layout.workspace_dir == tmp_path
    assert layout.events_path == tmp_path / EVENTS_FILENAME
    assert layout.report_path == tmp_path / "final_report.md"
    assert layout.stages_dir == tmp_path / STAGES_DIRNAME
    assert layout.reports_dir == tmp_path / STAGES_DIRNAME / REPORTS_DIRNAME
    assert layout.report_version_path(0) == tmp_path / "stages" / "reports" / "report_v0.md"
    assert layout.report_version_path(2) == tmp_path / "stages" / "reports" / "report_v2.md"
    assert (
        layout.stage_round_dir("review_agent", 1)
        == tmp_path / "stages" / "review_agent" / "round_1"
    )
    assert (
        layout.stage_result_path("review_agent", 1)
        == tmp_path / "stages" / "review_agent" / "round_1" / STAGE_RESULT_FILENAME
    )

    with pytest.raises(ValueError, match="version must be >= 0"):
        layout.report_version_path(-1)

    with pytest.raises(ValueError, match="revision_round must be >= 0"):
        layout.stage_round_dir("review_agent", -1)


def test_relpath_resolves_inside_workspace_and_blocks_escapes(tmp_path: Path) -> None:
    workspace = tmp_path / "job-1"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    layout = WorkspaceLayout(workspace)
    nested = workspace / "stages" / "review_agent" / "round_0" / "critique.md"
    assert layout.relpath(nested) == "stages/review_agent/round_0/critique.md"
    assert layout.relpath(Path("final_report.md")) == "final_report.md"

    with pytest.raises(ValueError, match="escapes workspace"):
        layout.relpath(workspace)

    with pytest.raises(ValueError, match="escapes workspace"):
        layout.relpath(outside)

    with pytest.raises(ValueError, match="escapes workspace"):
        layout.relpath(Path("../secret.txt"))

    planted_link = workspace / "escaped.md"
    planted_link.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes workspace"):
        layout.relpath(planted_link)


def test_archive_report_preserves_live_report_and_versions(tmp_path: Path) -> None:
    import stat

    from openscientist.job_container.identity import JOB_FILE_MODE

    live = tmp_path / "final_report.md"
    live.write_text("# Draft v0\n", encoding="utf-8")

    ref_v0 = archive_report(tmp_path, version=0)
    assert ref_v0 == ArtifactRef(
        path="stages/reports/report_v0.md",
        kind="report_version",
        label="Report v0",
        mime_type="text/markdown",
    )
    archived_v0 = tmp_path / "stages" / "reports" / "report_v0.md"
    assert archived_v0.read_text("utf-8") == "# Draft v0\n"
    assert stat.S_IMODE(archived_v0.stat().st_mode) == JOB_FILE_MODE
    assert live.read_text("utf-8") == "# Draft v0\n"

    live.write_text("# Revised v1\n", encoding="utf-8")
    ref_v1 = archive_report(tmp_path, version=1)
    assert ref_v1.path == "stages/reports/report_v1.md"
    assert (tmp_path / "stages" / "reports" / "report_v0.md").read_text("utf-8") == "# Draft v0\n"
    assert (tmp_path / "stages" / "reports" / "report_v1.md").read_text("utf-8") == "# Revised v1\n"


def test_archive_report_rejects_missing_or_symlinked_source(tmp_path: Path) -> None:
    layout = WorkspaceLayout(tmp_path)
    with pytest.raises(FileNotFoundError, match="report file not found"):
        layout.archive_report(0)

    outside = tmp_path.parent / f"{tmp_path.name}_outside.md"
    outside.write_text("outside", encoding="utf-8")
    try:
        (tmp_path / "final_report.md").symlink_to(outside)
        with pytest.raises(ValueError, match="symlinked report"):
            layout.archive_report(0)
    finally:
        outside.unlink(missing_ok=True)


def test_write_and_load_stage_results(tmp_path: Path) -> None:
    layout = WorkspaceLayout(tmp_path)
    assert layout.load_stage_results() == []

    r1 = StageResult(
        plugin_name="review_agent",
        hook="after_report",
        revision_round=1,
        status="pass",
        summary="All issues addressed.",
    )
    r0 = StageResult(
        plugin_name="review_agent",
        hook="after_report",
        revision_round=0,
        status="revise",
        target_hypotheses=["H2"],
        artifacts=[
            ArtifactRef(
                path="stages/review_agent/round_0/review_critique.md",
                kind="markdown_review",
                label="Critique",
            )
        ],
    )
    audit0 = StageResult(
        plugin_name="audit_agent",
        hook="after_report",
        revision_round=0,
        status="warn",
    )

    p1 = layout.write_stage_result(r1)
    p0 = layout.write_stage_result(r0)
    layout.write_stage_result(audit0)

    assert p0 == tmp_path / "stages" / "review_agent" / "round_0" / "result.json"
    assert p1 == tmp_path / "stages" / "review_agent" / "round_1" / "result.json"

    # Unrelated files and report archives under stages/ are ignored cleanly.
    (tmp_path / "final_report.md").write_text("# Report\n", encoding="utf-8")
    layout.archive_report(0)
    (tmp_path / "stages" / "review_agent" / "notes.txt").write_text("ignore", encoding="utf-8")
    (tmp_path / "stages" / "review_agent" / "not_a_round").mkdir()
    (tmp_path / "stages" / "review_agent" / "round_99").mkdir()

    loaded = layout.load_stage_results()
    assert loaded == [audit0, r0, r1]


def test_write_stage_result_rejects_empty_plugin_name(tmp_path: Path) -> None:
    layout = WorkspaceLayout(tmp_path)
    with pytest.raises(ValueError, match="invalid plugin name"):
        layout.write_stage_result(StageResult(status="pass"))


def test_build_job_context(tmp_path: Path) -> None:
    ctx = build_job_context(
        "job-abc",
        tmp_path,
        revision_round=2,
        research_question="What drives phenotype P?",
        metadata={"profile": "strict"},
    )
    assert ctx.job_id == "job-abc"
    assert ctx.workspace_dir == tmp_path
    assert ctx.revision_round == 2
    assert ctx.report_path == tmp_path / "final_report.md"
    assert ctx.research_question == "What drives phenotype P?"
    assert ctx.metadata == {"profile": "strict"}


def test_iteration_scoped_stage_dirs_preserve_all_iterations(tmp_path: Path) -> None:
    layout = WorkspaceLayout(tmp_path)
    with pytest.raises(ValueError, match="iteration must be >= 1"):
        layout.stage_iteration_dir("iteration_summary", 0)

    i1 = StageResult(
        plugin_name="iteration_summary",
        hook="after_iteration",
        revision_round=0,
        iteration=1,
        status="pass",
        summary="Iter 1 recap",
        artifacts=[
            ArtifactRef(
                path="stages/iteration_summary/iter_1/summary.md",
                kind="iteration_summary",
                label="Iteration 1 Summary",
            )
        ],
    )
    i2 = StageResult(
        plugin_name="iteration_summary",
        hook="after_iteration",
        revision_round=0,
        iteration=2,
        status="pass",
        summary="Iter 2 recap",
    )
    r0 = StageResult(
        plugin_name="review_agent",
        hook="after_report",
        revision_round=0,
        status="pass",
        summary="Report approved",
    )

    p1 = layout.write_stage_result(i1)
    p2 = layout.write_stage_result(i2)
    pr = layout.write_stage_result(r0)

    assert p1 == tmp_path / "stages" / "iteration_summary" / "iter_1" / "result.json"
    assert p2 == tmp_path / "stages" / "iteration_summary" / "iter_2" / "result.json"
    assert pr == tmp_path / "stages" / "review_agent" / "round_0" / "result.json"

    loaded = layout.load_stage_results()
    assert loaded == [r0, i1, i2]
