from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from openscientist.agent.base import IterationResult, TurnOutcome
from openscientist.job_files import read_job_file_text
from openscientist.peer_review.prompts import build_review_prompt
from openscientist.peer_review.reviewer import (
    REVIEW_REPORT_FILENAME,
    REVIEW_TRANSCRIPT_FILENAME,
    generate_job_review,
)


def test_one_shot_review_prompt_is_evidence_constrained(tmp_path: Path) -> None:
    prompt = build_review_prompt(
        "Does X change Y?",
        job_dir=tmp_path,
        final_report_markdown="# Report\n\nStrong claim.",
        job_context="F001 evidence",
    )
    assert "Does X change Y?" in prompt
    assert "Major Concerns" in prompt
    assert "Do not modify hypotheses" in prompt
    assert "<final_report_markdown>" in prompt


async def test_one_shot_review_writes_report_and_transcript(tmp_path: Path) -> None:
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "final_report.md").write_text("# Report\n\nAnalysis.", encoding="utf-8")
    agent = MagicMock()
    agent.run_iteration = AsyncMock(
        return_value=IterationResult(
            outcome=TurnOutcome.COMPLETED,
            output="# Review\n\n## Summary\nLimited.",
            tool_calls=2,
            transcript=[],
        )
    )
    agent.shutdown = AsyncMock()
    ks = MagicMock()
    ks.get_report_outline.return_value = "F001 evidence"

    with (
        patch("openscientist.peer_review.reviewer.get_agent", return_value=agent),
        patch(
            "openscientist.peer_review.reviewer.KnowledgeState.load_from_database",
            new_callable=AsyncMock,
            return_value=ks,
        ),
    ):
        result = await generate_job_review(
            job_id="job",
            job_dir=job_dir,
            research_question="Does X change Y?",
        )

    assert result.tool_calls == 2
    report = read_job_file_text(job_dir, REVIEW_REPORT_FILENAME)
    assert report is not None and report.startswith("# Review")
    assert (job_dir / "provenance" / REVIEW_TRANSCRIPT_FILENAME).exists()
    agent.apply_runtime_environment.assert_called_once()
    agent.shutdown.assert_awaited_once()
