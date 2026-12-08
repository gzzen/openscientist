"""Symlink-safe, bounded access to the job's ScholarPeer-compatible artifacts."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

from pydantic import ValidationError

from openscientist.job_files import (
    JobFileError,
    ensure_job_directory,
    job_file_exists,
    read_job_file_text,
    write_job_file,
)
from openscientist.peer_review.models import (
    GENERIC_CRITERIA,
    PeerReviewSession,
    PhaseStatus,
    ReviewPhaseName,
)

REVIEW_ROOT = ".brain"
SESSION_PATH = f"{REVIEW_ROOT}/session.json"
INPUT_DIR = f"{REVIEW_ROOT}/input"
RAW_DIR = f"{REVIEW_ROOT}/raw"
REVIEW_DIR = f"{REVIEW_ROOT}/review"
TRANSCRIPT_DIR = f"{RAW_DIR}/transcripts"

PRE_REVIEW_REPORT = f"{INPUT_DIR}/pre_review_report.md"
PRE_REVIEW_CONSENSUS = f"{INPUT_DIR}/pre_review_consensus.txt"
PRE_REVIEW_REPORT_PROVENANCE = "provenance/pre_review/final_report.md"
PRE_REVIEW_CONSENSUS_PROVENANCE = "provenance/pre_review/consensus_answer.txt"

REVIEW_GUIDELINES = f"{RAW_DIR}/00_review_guidelines.md"
STRUCTURED_SUMMARY = f"{RAW_DIR}/01_structured_summary.md"
LITERATURE_ROUNDS: tuple[str, ...] = (
    f"{RAW_DIR}/02a_literature_round1.md",
    f"{RAW_DIR}/02b_literature_round2.md",
    f"{RAW_DIR}/02c_literature_round3.md",
)
RETRIEVED_LITERATURE = f"{RAW_DIR}/02_retrieved_literature.md"
DOMAIN_NARRATIVE = f"{RAW_DIR}/03_domain_narrative.md"
MISSING_BASELINES = f"{RAW_DIR}/04_missing_baselines.md"
FINAL_REVIEW = f"{REVIEW_DIR}/final_review.md"
REVIEW_RESULT = f"{REVIEW_DIR}/review_result.json"
REVIEW_SUMMARY = "review_summary.md"
REVISIONS_DIR = f"{REVIEW_DIR}/revisions"

MAX_ARTIFACT_BYTES = 2 * 1024 * 1024
MAX_SESSION_BYTES = 512 * 1024

_REQUIRED_SECTIONS = ("## Method", "## Output", "## Provenance")
_REPORT_ARTIFACTS = {
    STRUCTURED_SUMMARY,
    *LITERATURE_ROUNDS,
    RETRIEVED_LITERATURE,
    DOMAIN_NARRATIVE,
    MISSING_BASELINES,
}


class PeerReviewArtifactError(RuntimeError):
    """A review artifact is missing, unsafe, malformed or too large."""


def qa_artifact(criterion_slug: str) -> str:
    return f"{RAW_DIR}/05_qa_{criterion_slug}.md"


def transcript_artifact(stage: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", stage).strip("_")
    return f"{TRANSCRIPT_DIR}/{safe}.json"


def revision_summary_artifact(iteration: int) -> str:
    return f"{REVISIONS_DIR}/R{iteration}.md"


def revision_transcript_artifact(iteration: int) -> str:
    return transcript_artifact(f"revision_R{iteration}")


def ensure_review_layout(job_dir: Path) -> None:
    """Create the fixed review directories and criteria guidelines."""
    for relative in (REVIEW_ROOT, INPUT_DIR, RAW_DIR, REVIEW_DIR, TRANSCRIPT_DIR, REVISIONS_DIR):
        ensure_job_directory(job_dir, relative)
    if not job_file_exists(job_dir, REVIEW_GUIDELINES):
        write_job_file(job_dir, REVIEW_GUIDELINES, render_generic_guidelines())


def render_generic_guidelines() -> str:
    rows = "\n".join(
        f"| `{criterion.slug}` | {criterion.label} | {criterion.definition} |"
        for criterion in GENERIC_CRITERIA
    )
    return f"""# Peer Review Guidelines

These generic criteria are used when no venue-specific form is supplied.

| Slug | Label | Definition |
|---|---|---|
{rows}

## Review requirements

- Every weakness must point to evidence in a review artifact.
- An unsupported concern is labelled as uncertain rather than presented as a finding.
- Literature claims must use papers retrieved during review or already present in the job.
- The final recommendation uses: accept, weak accept, borderline, weak reject, or reject.
- Confidence is recorded on a 1-5 scale.
"""


def read_artifact(job_dir: Path, relative: str) -> str:
    """Read one bounded UTF-8 artifact, refusing links and malformed files."""
    text = read_job_file_text(job_dir, relative, max_size=MAX_ARTIFACT_BYTES)
    if text is None:
        raise PeerReviewArtifactError(f"artifact is missing, unsafe or unreadable: {relative}")
    return text


def write_artifact(job_dir: Path, relative: str, content: str) -> None:
    """Atomically write one artifact, refusing a linked path."""
    parent = str(Path(relative).parent)
    if parent not in ("", "."):
        ensure_job_directory(job_dir, parent)
    if len(content.encode("utf-8")) > MAX_ARTIFACT_BYTES:
        raise PeerReviewArtifactError(f"artifact exceeds the size cap: {relative}")
    try:
        write_job_file(job_dir, relative, content.rstrip() + "\n")
    except JobFileError as exc:
        raise PeerReviewArtifactError(f"cannot write artifact {relative}: {exc}") from exc


def validate_markdown_artifact(text: str, relative: str) -> None:
    missing = [section for section in _REQUIRED_SECTIONS if section not in text]
    if missing:
        raise PeerReviewArtifactError(
            f"{relative} is missing required section(s): {', '.join(missing)}"
        )
    if not text.lstrip().startswith("# "):
        raise PeerReviewArtifactError(f"{relative} must start with a level-one title")


def validate_qa_artifact(text: str, expected_pairs: int, relative: str) -> None:
    validate_markdown_artifact(text, relative)
    questions = {int(match) for match in re.findall(r"^### Q(\d+)\s*$", text, re.MULTILINE)}
    answers = {int(match) for match in re.findall(r"^### A(\d+)\s*$", text, re.MULTILINE)}
    expected = set(range(1, expected_pairs + 1))
    if questions != expected or answers != expected:
        raise PeerReviewArtifactError(
            f"{relative} must contain exactly Q1/A1 through Q{expected_pairs}/A{expected_pairs}"
        )
    if not re.search(r"Mode:.*self-reflection", text):
        raise PeerReviewArtifactError(f"{relative} must record the Q&A mode as `self-reflection`")


def validate_artifact(
    job_dir: Path,
    relative: str,
    *,
    qa_pairs: int | None = None,
) -> None:
    text = read_artifact(job_dir, relative)
    if qa_pairs is not None:
        validate_qa_artifact(text, qa_pairs, relative)
    elif relative in _REPORT_ARTIFACTS or relative == FINAL_REVIEW:
        validate_markdown_artifact(text, relative)


def artifact_is_complete(
    job_dir: Path,
    relative: str,
    *,
    qa_pairs: int | None = None,
) -> bool:
    try:
        validate_artifact(job_dir, relative, qa_pairs=qa_pairs)
    except PeerReviewArtifactError:
        return False
    return True


def save_session(job_dir: Path, session: PeerReviewSession) -> None:
    payload = session.model_dump_json(indent=2)
    if len(payload.encode("utf-8")) > MAX_SESSION_BYTES:
        raise PeerReviewArtifactError("review session exceeds the size cap")
    write_artifact(job_dir, SESSION_PATH, payload)


def load_session(job_dir: Path) -> PeerReviewSession:
    text = read_job_file_text(job_dir, SESSION_PATH, max_size=MAX_SESSION_BYTES)
    if text is None:
        raise PeerReviewArtifactError("review session is missing, unsafe or too large")
    try:
        raw = json.loads(text)
        return PeerReviewSession.model_validate(raw)
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise PeerReviewArtifactError(f"review session is malformed: {exc}") from exc


def legal_artifact_paths(session: PeerReviewSession) -> set[str]:
    paths = {
        REVIEW_GUIDELINES,
        STRUCTURED_SUMMARY,
        *LITERATURE_ROUNDS,
        RETRIEVED_LITERATURE,
        DOMAIN_NARRATIVE,
        MISSING_BASELINES,
        FINAL_REVIEW,
        REVIEW_RESULT,
        PRE_REVIEW_REPORT,
    }
    paths.update(qa_artifact(criterion.slug) for criterion in session.qa_criteria)
    return paths


def required_artifacts_for_phase(
    session: PeerReviewSession, phase: ReviewPhaseName
) -> tuple[str, ...]:
    if phase is ReviewPhaseName.ONBOARDING:
        return (REVIEW_GUIDELINES,)
    if phase is ReviewPhaseName.SUMMARY:
        return (STRUCTURED_SUMMARY,)
    if phase is ReviewPhaseName.LITERATURE:
        rounds = session.configuration.literature_rounds
        return (*LITERATURE_ROUNDS[:rounds], RETRIEVED_LITERATURE)
    if phase is ReviewPhaseName.HISTORIAN:
        return (DOMAIN_NARRATIVE,)
    if phase is ReviewPhaseName.BASELINE_SCOUT:
        return (MISSING_BASELINES,)
    if phase is ReviewPhaseName.QA:
        return tuple(qa_artifact(criterion.slug) for criterion in session.qa_criteria)
    if phase is ReviewPhaseName.REVIEW:
        return (FINAL_REVIEW, REVIEW_RESULT)
    return ()


def phase_is_complete(job_dir: Path, session: PeerReviewSession, phase: ReviewPhaseName) -> bool:
    phase_state = session.phases[phase]
    if phase_state.status is not PhaseStatus.COMPLETED:
        return False
    if phase is ReviewPhaseName.QA:
        for criterion in session.qa_criteria:
            relative = qa_artifact(criterion.slug)
            if phase_state.criteria_progress.get(criterion.slug) is not PhaseStatus.COMPLETED:
                return False
            if not artifact_is_complete(
                job_dir,
                relative,
                qa_pairs=session.configuration.qa_pairs_per_criterion,
            ):
                return False
        return True
    if phase is ReviewPhaseName.REVIEW:
        return artifact_is_complete(job_dir, FINAL_REVIEW) and job_file_exists(
            job_dir, REVIEW_RESULT
        )
    return all(
        artifact_is_complete(job_dir, path) for path in required_artifacts_for_phase(session, phase)
    )


def first_incomplete_phase(job_dir: Path, session: PeerReviewSession) -> ReviewPhaseName | None:
    """The first phase that must run, or None when review is complete."""
    for phase in (
        ReviewPhaseName.SUMMARY,
        ReviewPhaseName.LITERATURE,
        ReviewPhaseName.HISTORIAN,
        ReviewPhaseName.BASELINE_SCOUT,
        ReviewPhaseName.QA,
        ReviewPhaseName.REVIEW,
    ):
        if not phase_is_complete(job_dir, session, phase):
            return phase
    return None


def update_resume_pointer(job_dir: Path, session: PeerReviewSession) -> None:
    next_phase = first_incomplete_phase(job_dir, session)
    session.resume_from = next_phase or "completed"


def existing_transcript_paths(session: PeerReviewSession) -> Iterable[str]:
    return (path for path in session.completed_artifacts if "/transcripts/" in path)
