"""Creation, completion and phase transitions for a peer-review session."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openscientist.job_files import (
    ensure_job_directory,
    job_file_exists,
    read_job_file_text,
    write_job_file,
)
from openscientist.knowledge_state import KnowledgeState
from openscientist.peer_review.artifacts import (
    PRE_REVIEW_CONSENSUS,
    PRE_REVIEW_CONSENSUS_PROVENANCE,
    PRE_REVIEW_REPORT,
    PRE_REVIEW_REPORT_PROVENANCE,
    REVIEW_RESULT,
    SESSION_PATH,
    ensure_review_layout,
    first_incomplete_phase,
    load_session,
    read_artifact,
    save_session,
    update_resume_pointer,
    write_artifact,
)
from openscientist.peer_review.models import (
    BaselineSnapshot,
    PeerReviewSession,
    PhaseState,
    PhaseStatus,
    ReviewConfiguration,
    ReviewIssue,
    ReviewPhaseName,
    ReviewResult,
)


def create_review_session(
    *,
    literature_rounds: int,
    qa_pairs_per_criterion: int,
    max_revisions: int,
    ks: KnowledgeState,
) -> PeerReviewSession:
    configuration = ReviewConfiguration(
        literature_rounds=literature_rounds,
        qa_pairs_per_criterion=qa_pairs_per_criterion,
        max_revisions=max_revisions,
    )
    session = PeerReviewSession(
        configuration=configuration,
        qa_pairs_per_criterion=configuration.qa_pairs_per_criterion,
        baseline=BaselineSnapshot(
            hypotheses=ks.data.get("hypotheses", []),
            findings=ks.data.get("findings", []),
            consensus_answer=ks.data.get("consensus_answer"),
        ),
    )
    session.revision_progress.max_revisions = max_revisions
    return session


def initialize_review(
    job_dir: Path,
    *,
    literature_rounds: int,
    qa_pairs_per_criterion: int,
    max_revisions: int,
    ks: KnowledgeState,
) -> PeerReviewSession:
    ensure_review_layout(job_dir)
    if job_file_exists(job_dir, SESSION_PATH):
        return load_session(job_dir)
    session = create_review_session(
        literature_rounds=literature_rounds,
        qa_pairs_per_criterion=qa_pairs_per_criterion,
        max_revisions=max_revisions,
        ks=ks,
    )
    session.phases[ReviewPhaseName.ONBOARDING].complete("Generic review scaffolded")
    session.mark_artifact(".brain/raw/00_review_guidelines.md")
    update_resume_pointer(job_dir, session)
    save_session(job_dir, session)
    return session


def archive_pre_review(job_dir: Path, ks: KnowledgeState) -> None:
    """Preserve the initial report and consensus byte-for-byte before revision."""
    ensure_review_layout(job_dir)
    ensure_job_directory(job_dir, "provenance/pre_review")
    report = read_job_file_text(job_dir, "final_report.md")
    if report is None:
        raise FileNotFoundError("final_report.md is missing or unreadable")
    write_job_file(job_dir, PRE_REVIEW_REPORT, report)
    consensus = ks.data.get("consensus_answer") or ""
    write_job_file(job_dir, PRE_REVIEW_CONSENSUS, consensus)
    write_job_file(job_dir, PRE_REVIEW_REPORT_PROVENANCE, report)
    write_job_file(job_dir, PRE_REVIEW_CONSENSUS_PROVENANCE, consensus)


def pre_review_report(job_dir: Path) -> str | None:
    return read_job_file_text(job_dir, PRE_REVIEW_REPORT) or read_job_file_text(
        job_dir, PRE_REVIEW_REPORT_PROVENANCE
    )


def begin_phase(session: PeerReviewSession, phase: ReviewPhaseName) -> None:
    state = session.phases[phase]
    if state.status is not PhaseStatus.COMPLETED:
        state.begin()
    session.updated_at = datetime.now(UTC)


def complete_phase(
    job_dir: Path,
    session: PeerReviewSession,
    phase: ReviewPhaseName,
    *,
    notes: str,
    artifacts: list[str] | tuple[str, ...],
    rounds_completed: int | None = None,
) -> None:
    phase_state: PhaseState = session.phases[phase]
    phase_state.complete(notes)
    if rounds_completed is not None:
        phase_state.rounds_completed = rounds_completed
    for relative in artifacts:
        session.mark_artifact(relative)
    update_resume_pointer(job_dir, session)
    save_session(job_dir, session)


def set_qa_criterion_complete(
    job_dir: Path,
    session: PeerReviewSession,
    criterion_slug: str,
    artifact: str,
) -> None:
    session.phases[ReviewPhaseName.QA].criteria_progress[criterion_slug] = PhaseStatus.COMPLETED
    session.mark_artifact(artifact)
    update_resume_pointer(job_dir, session)
    save_session(job_dir, session)


def complete_qa(job_dir: Path, session: PeerReviewSession, artifacts: list[str]) -> None:
    complete_phase(
        job_dir,
        session,
        ReviewPhaseName.QA,
        notes=f"{len(artifacts)} review criteria covered",
        artifacts=artifacts,
    )


def stage_for_resume(job_dir: Path) -> ReviewPhaseName | None:
    return first_incomplete_phase(job_dir, load_session(job_dir))


def apply_review_result(job_dir: Path, session: PeerReviewSession, result: ReviewResult) -> None:
    session.decision = result.decision
    session.confidence = result.confidence
    session.issues = result.issues
    write_artifact(job_dir, REVIEW_RESULT, result.model_dump_json(indent=2))
    session.mark_artifact(REVIEW_RESULT)
    session.updated_at = datetime.now(UTC)
    save_session(job_dir, session)


def replace_issue(job_dir: Path, session: PeerReviewSession, issue: ReviewIssue) -> None:
    for index, existing in enumerate(session.issues):
        if existing.id == issue.id:
            session.issues[index] = issue
            break
    else:
        session.issues.append(issue)
    session.updated_at = datetime.now(UTC)
    save_session(job_dir, session)


def review_stage_coverage(session: PeerReviewSession) -> dict[str, dict[str, Any]]:
    return {
        phase.value: {
            "status": state.status.value,
            "notes": state.notes,
            "skip_reason": state.skip_reason,
            "rounds_completed": state.rounds_completed,
            "criteria_progress": {
                slug: status.value for slug, status in state.criteria_progress.items()
            },
        }
        for phase, state in session.phases.items()
    }


def read_required_artifact(job_dir: Path, relative: str) -> str:
    return read_artifact(job_dir, relative)
