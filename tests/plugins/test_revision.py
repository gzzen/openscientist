"""Tests for openscientist.plugins.revision."""

from __future__ import annotations

from pathlib import Path

from openscientist.plugins import (
    ArtifactRef,
    StageResult,
    build_revision_prompt,
    collect_review_artifacts,
    collect_target_hypotheses,
)


def test_collect_target_hypotheses_and_review_artifacts_deduplicate_in_order() -> None:
    r1 = StageResult(
        plugin_name="review_agent",
        status="revise",
        target_hypotheses=["H2", "H3", " H2 "],
        artifacts=[
            ArtifactRef(
                path="stages/review_agent/round_0/review_critique.md",
                kind="markdown_review",
                label="Critique",
            ),
            ArtifactRef(
                path="stages/review_agent/round_0/metrics.json",
                kind="structured_json",
                label="Metrics",
            ),
        ],
    )
    r2 = StageResult(
        plugin_name="stat_auditor",
        status="revise",
        target_hypotheses=["H3", "H1"],
        artifacts=[
            ArtifactRef(
                path="stages/review_agent/round_0/review_critique.md",
                kind="markdown_review",
            ),
            ArtifactRef(
                path="stages/stat_auditor/round_0/stats.md",
                kind="markdown_review",
                label="Stats Audit",
            ),
        ],
    )

    assert collect_target_hypotheses([r1, r2]) == ["H2", "H3", "H1"]
    assert [a.path for a in collect_review_artifacts([r1, r2])] == [
        "stages/review_agent/round_0/review_critique.md",
        "stages/stat_auditor/round_0/stats.md",
    ]


def test_build_revision_prompt_includes_paths_hypotheses_and_namespaced_tools(
    tmp_path: Path,
) -> None:
    review = StageResult(
        plugin_name="review_agent",
        status="revise",
        summary="Hypothesis H2 lacks a negative control; verify with execute_code note untouched.",
        target_hypotheses=["H2"],
        artifacts=[
            ArtifactRef(
                path="stages/review_agent/round_0/review_critique.md",
                kind="markdown_review",
                label="Methodology Critique",
            )
        ],
    )

    prompt = build_revision_prompt(
        [review],
        tmp_path,
        revision_round=1,
        revision_iteration=2,
        max_revision_iterations=3,
        research_question="Does X regulate Y via execute_code?",
        ks_summary="Findings: F001",
        description="Focus on human cohorts.",
        tool_prefix="mcp__openscientist__",
    )

    assert "# Revision Round 1 — Iteration 2 of 3" in prompt
    assert "stages/review_agent/round_0/review_critique.md" in prompt
    assert str(tmp_path / "stages/review_agent/round_0/review_critique.md") in prompt
    assert "`H2`" in prompt
    assert "Focus on human cohorts." in prompt
    assert "Findings: F001" in prompt
    # Repository-authored instructions are namespaced; caller text is preserved verbatim.
    assert "`mcp__openscientist__execute_code`" in prompt
    assert "`mcp__openscientist__update_knowledge_state`" in prompt
    assert "Does X regulate Y via execute_code?" in prompt
    assert "Do **not** rewrite `final_report.md`" in prompt
