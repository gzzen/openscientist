"""Generate an independent one-shot reviewer report for a completed job."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from openscientist.agent.base import AgentConfig, IterationResult
from openscientist.agent.factory import get_agent
from openscientist.job_files import (
    ensure_job_directory,
    read_job_file_text,
    write_job_file,
)
from openscientist.knowledge_state import KnowledgeState
from openscientist.peer_review.prompts import build_review_prompt
from openscientist.transcript import save_transcript

logger = logging.getLogger(__name__)

REVIEW_REPORT_FILENAME = "reviewer_report.md"
REVIEW_TRANSCRIPT_FILENAME = "reviewer_transcript.json"


@dataclass(frozen=True)
class ReviewGenerationResult:
    review_path: Path
    transcript_path: Path
    tool_calls: int


def review_report_path(job_dir: Path) -> Path:
    return Path(job_dir) / REVIEW_REPORT_FILENAME


def review_transcript_path(job_dir: Path) -> Path:
    return Path(job_dir) / "provenance" / REVIEW_TRANSCRIPT_FILENAME


def read_review_metadata(job_dir: Path) -> dict[str, object]:
    text = read_job_file_text(job_dir, REVIEW_REPORT_FILENAME, max_size=10 * 1024 * 1024)
    if text is None:
        return {"available": False}
    return {
        "available": True,
        "filename": REVIEW_REPORT_FILENAME,
        "size_bytes": len(text.encode("utf-8")),
    }


async def generate_job_review(
    *,
    job_id: str,
    job_dir: Path,
    research_question: str,
) -> ReviewGenerationResult:
    """Run one review turn and persist its report and transcript."""
    job_dir = Path(job_dir)
    final_report = read_job_file_text(job_dir, "final_report.md", max_size=10 * 1024 * 1024)
    if final_report is None:
        raise FileNotFoundError("Final report not found or unreadable")
    ks = await KnowledgeState.load_from_database(job_id)
    prompt = build_review_prompt(
        research_question,
        job_dir=job_dir,
        final_report_markdown=final_report,
        job_context=ks.get_report_outline(budget_chars=20_000),
    )

    agent = get_agent(
        AgentConfig(
            job_dir=job_dir,
            system_prompt=(
                "You are an independent scientific reviewer for completed OpenScientist "
                "analyses. Evaluate rigor, evidence, reproducibility and overclaiming. "
                "Be specific, fair and read-only."
            ),
            tool_server_env={"OPENSCIENTIST_TOOL_ROLE": "review"},
        )
    )
    agent.apply_runtime_environment()
    try:
        result: IterationResult = await agent.run_iteration(prompt, reset_session=True)
        if not result.success:
            raise RuntimeError(result.error or "Reviewer agent failed")
        review = result.output.strip()
        if not review:
            raise RuntimeError("Reviewer agent returned no output")
        ensure_job_directory(job_dir, "provenance")
        write_job_file(job_dir, REVIEW_REPORT_FILENAME, review + "\n")
        transcript_path = review_transcript_path(job_dir)
        save_transcript(transcript_path, result.transcript)
        return ReviewGenerationResult(
            review_path=review_report_path(job_dir),
            transcript_path=transcript_path,
            tool_calls=result.tool_calls,
        )
    finally:
        await agent.shutdown()
