"""Staged review and bounded review-driven revision."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openscientist.agent.base import AbstractAgent, AgentConfig, IterationResult, TurnOutcome
from openscientist.agent.factory import agent_class_for_provider_id, get_agent
from openscientist.exec_broker_client import ask_budget
from openscientist.job.types import FailedPhase, JobStatus
from openscientist.job_files import ensure_job_directory
from openscientist.knowledge_state import KnowledgeState
from openscientist.peer_review.artifacts import (
    DOMAIN_NARRATIVE,
    FINAL_REVIEW,
    LITERATURE_ROUNDS,
    MISSING_BASELINES,
    PRE_REVIEW_REPORT,
    RETRIEVED_LITERATURE,
    REVIEW_GUIDELINES,
    REVIEW_RESULT,
    STRUCTURED_SUMMARY,
    artifact_is_complete,
    ensure_review_layout,
    job_file_exists,
    phase_is_complete,
    qa_artifact,
    read_artifact,
    revision_summary_artifact,
    revision_transcript_artifact,
    save_session,
    transcript_artifact,
    validate_markdown_artifact,
    validate_qa_artifact,
    write_artifact,
)
from openscientist.peer_review.models import (
    IssueStatus,
    PeerReviewSession,
    PhaseStatus,
    ReviewPhaseName,
    RevisionTurnRecord,
)
from openscientist.peer_review.prompts import build_revision_prompt, build_stage_prompt
from openscientist.peer_review.session import (
    archive_pre_review,
    begin_phase,
    complete_phase,
    complete_qa,
    initialize_review,
    load_session,
    set_qa_criterion_complete,
)
from openscientist.settings import get_settings
from openscientist.transcript import save_transcript

logger = logging.getLogger(__name__)

_PROMPT_RESERVE_TOKENS = 10_000
_CHARS_PER_TOKEN = 3.5
_LITERATURE_STRATEGIES = (
    ("sub-domain-anchor", "established prior art in the analyzed sub-domain"),
    ("method-anchor", "prior and concurrent work using the same methods"),
    ("temporal-expansion", "recent, preprint and concurrent work"),
)


class PeerReviewRunError(RuntimeError):
    def __init__(
        self,
        phase: ReviewPhaseName,
        message: str,
        failed_phase: FailedPhase = FailedPhase.REVIEW,
    ) -> None:
        super().__init__(message)
        self.phase = phase
        self.failed_phase = failed_phase


class PeerReviewCancelledError(PeerReviewRunError):
    def __init__(self) -> None:
        super().__init__(ReviewPhaseName.REVIEW, "Peer review was cancelled")


@dataclass(frozen=True)
class PeerReviewOutcome:
    session: PeerReviewSession
    revisions_completed: int
    stable_stop: bool


def _context_chars(agent: AbstractAgent[Any]) -> int:
    return max(
        12_000,
        int(
            (agent.model_profile.context_window_tokens - _PROMPT_RESERVE_TOKENS) * _CHARS_PER_TOKEN
        ),
    )


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n[... truncated to fit the model context ...]"


async def _assert_status(job_dir: Path, expected: tuple[str, ...]) -> None:
    from openscientist.orchestrator.iteration import _get_job_status

    status = await _get_job_status(job_dir.name)
    if status == JobStatus.CANCELLED.value:
        raise PeerReviewCancelledError()
    if status not in expected:
        raise PeerReviewCancelledError()


async def _check_budget(job_id: str, failed_phase: FailedPhase = FailedPhase.REVIEW) -> None:
    verdict = await ask_budget(job_id=job_id)
    if not verdict.ok:
        raise PeerReviewRunError(
            ReviewPhaseName.REVIEW,
            verdict.message or "Peer review budget was exhausted",
            failed_phase=failed_phase,
        )


def _review_agent(system_prompt: str, job_dir: Path, role: str) -> AbstractAgent[Any]:
    agent_cls = agent_class_for_provider_id(get_settings().provider.provider_id)
    agent = get_agent(
        AgentConfig(
            job_dir=job_dir,
            system_prompt=f"{agent_cls.discovery_system_prompt(use_hypotheses=True)}\n\n{system_prompt}",
            use_hypotheses=True,
            tool_server_env={"OPENSCIENTIST_TOOL_ROLE": role},
        )
    )
    agent.apply_runtime_environment()
    return agent


def _stage_prompt_too_long(result: IterationResult) -> bool:
    return "prompt is too long" in f"{result.output}\n{result.error}".lower()


async def _run_turn(
    agent: AbstractAgent[Any],
    prompt_builder: Callable[[int], str],
) -> IterationResult:
    context_limit = _context_chars(agent)
    result = await agent.run_iteration(prompt_builder(context_limit), reset_session=True)
    if result.outcome is TurnOutcome.FAILED and _stage_prompt_too_long(result):
        logger.warning("Review prompt exceeded context; retrying with half the artifact budget")
        result = await agent.run_iteration(
            prompt_builder(max(8_000, context_limit // 2)),
            reset_session=True,
        )
    return result


async def _run_stage(
    *,
    agent: AbstractAgent[Any],
    job_dir: Path,
    job_id: str,
    stage: str,
    phase: ReviewPhaseName,
    target: str,
    task: str,
    inputs: list[str],
    context: str,
    validator: Callable[[str], None],
) -> IterationResult:
    await _assert_status(job_dir, (JobStatus.REVIEWING.value,))
    await _check_budget(job_id)
    result = await _run_turn(
        agent,
        lambda limit: build_stage_prompt(
            stage,
            task=task,
            context=_clip(context, limit),
            inputs=inputs,
            target=target,
        ),
    )
    if not result.success:
        raise PeerReviewRunError(
            phase,
            result.error or f"{stage} review turn failed",
        )
    content = result.output.strip()
    if not content:
        raise PeerReviewRunError(phase, f"{stage} review turn returned no artifact")
    validator(content)
    write_artifact(job_dir, target, content)
    transcript = transcript_artifact(f"{stage}-{phase.value}")
    ensure_job_directory(job_dir, str(Path(transcript).parent))
    save_transcript(job_dir / transcript, result.transcript)
    return result


def _markdown_validator(
    job_dir: Path, relative: str, qa_pairs: int | None = None
) -> Callable[[str], None]:
    def validate(content: str) -> None:
        if qa_pairs is not None:
            validate_qa_artifact(content, qa_pairs, relative)
        else:
            validate_markdown_artifact(content, relative)

    return validate


async def _run_review_phases(
    *, job_dir: Path, runtime: dict[str, Any], session: PeerReviewSession
) -> None:
    ks = await KnowledgeState.load_from_database(runtime["job_id"])
    report = read_artifact(job_dir, PRE_REVIEW_REPORT)
    report_outline = ks.get_report_outline(budget_chars=80_000)
    guidelines = read_artifact(job_dir, REVIEW_GUIDELINES)

    agent = _review_agent(
        "You are the isolated Open ScholarPeer review pipeline. Review evidence carefully "
        "and never mutate analysis state.",
        job_dir,
        "review",
    )
    try:
        if not phase_is_complete(job_dir, session, ReviewPhaseName.SUMMARY):
            begin_phase(session, ReviewPhaseName.SUMMARY)
            save_session(job_dir, session)
            await _run_stage(
                agent=agent,
                job_dir=job_dir,
                job_id=runtime["job_id"],
                stage="summary",
                phase=ReviewPhaseName.SUMMARY,
                target=STRUCTURED_SUMMARY,
                task="Create the structured review summary.",
                inputs=[PRE_REVIEW_REPORT],
                context=f"Research question:\n{runtime['research_question']}\n\n"
                f"Pre-review report:\n{report}\n\nJob facts:\n{report_outline}",
                validator=_markdown_validator(job_dir, STRUCTURED_SUMMARY),
            )
            complete_phase(
                job_dir,
                session,
                ReviewPhaseName.SUMMARY,
                notes="Structured claims, method and evidence extracted",
                artifacts=[STRUCTURED_SUMMARY],
            )

        if not phase_is_complete(job_dir, session, ReviewPhaseName.LITERATURE):
            begin_phase(session, ReviewPhaseName.LITERATURE)
            save_session(job_dir, session)
            structured = read_artifact(job_dir, STRUCTURED_SUMMARY)
            for index in range(session.configuration.literature_rounds):
                target = LITERATURE_ROUNDS[index]
                strategy, goal = _LITERATURE_STRATEGIES[index]
                if artifact_is_complete(job_dir, target):
                    session.phases[ReviewPhaseName.LITERATURE].rounds_completed = index + 1
                    session.mark_artifact(target)
                    save_session(job_dir, session)
                    continue
                await _run_stage(
                    agent=agent,
                    job_dir=job_dir,
                    job_id=runtime["job_id"],
                    stage="literature",
                    phase=ReviewPhaseName.LITERATURE,
                    target=target,
                    task=f"Run literature round {index + 1}: {strategy} — {goal}.",
                    inputs=[STRUCTURED_SUMMARY],
                    context=(
                        f"{structured}\n\nExisting job literature:\n"
                        f"{json.dumps(ks.data.get('literature', [])[:100], indent=2)}"
                    ),
                    validator=_markdown_validator(job_dir, target),
                )
                session.phases[ReviewPhaseName.LITERATURE].rounds_completed = index + 1
                session.mark_artifact(target)
                save_session(job_dir, session)

            rounds = "\n\n".join(
                read_artifact(job_dir, LITERATURE_ROUNDS[index])
                for index in range(session.configuration.literature_rounds)
            )
            if not artifact_is_complete(job_dir, RETRIEVED_LITERATURE):
                await _run_stage(
                    agent=agent,
                    job_dir=job_dir,
                    job_id=runtime["job_id"],
                    stage="consolidation",
                    phase=ReviewPhaseName.LITERATURE,
                    target=RETRIEVED_LITERATURE,
                    task="Consolidate and deduplicate the retrieved papers.",
                    inputs=list(LITERATURE_ROUNDS[: session.configuration.literature_rounds]),
                    context=rounds,
                    validator=_markdown_validator(job_dir, RETRIEVED_LITERATURE),
                )
            complete_phase(
                job_dir,
                session,
                ReviewPhaseName.LITERATURE,
                notes=f"{session.configuration.literature_rounds} literature rounds consolidated",
                artifacts=[
                    *LITERATURE_ROUNDS[: session.configuration.literature_rounds],
                    RETRIEVED_LITERATURE,
                ],
                rounds_completed=session.configuration.literature_rounds,
            )

        if not phase_is_complete(job_dir, session, ReviewPhaseName.HISTORIAN):
            begin_phase(session, ReviewPhaseName.HISTORIAN)
            save_session(job_dir, session)
            await _run_stage(
                agent=agent,
                job_dir=job_dir,
                job_id=runtime["job_id"],
                stage="historian",
                phase=ReviewPhaseName.HISTORIAN,
                target=DOMAIN_NARRATIVE,
                task="Build the chronological domain narrative.",
                inputs=[STRUCTURED_SUMMARY, RETRIEVED_LITERATURE],
                context=(
                    f"{read_artifact(job_dir, STRUCTURED_SUMMARY)}\n\n"
                    f"{read_artifact(job_dir, RETRIEVED_LITERATURE)}"
                ),
                validator=_markdown_validator(job_dir, DOMAIN_NARRATIVE),
            )
            complete_phase(
                job_dir,
                session,
                ReviewPhaseName.HISTORIAN,
                notes="Domain narrative written",
                artifacts=[DOMAIN_NARRATIVE],
            )

        if not phase_is_complete(job_dir, session, ReviewPhaseName.BASELINE_SCOUT):
            begin_phase(session, ReviewPhaseName.BASELINE_SCOUT)
            save_session(job_dir, session)
            await _run_stage(
                agent=agent,
                job_dir=job_dir,
                job_id=runtime["job_id"],
                stage="baseline",
                phase=ReviewPhaseName.BASELINE_SCOUT,
                target=MISSING_BASELINES,
                task="Audit missing baselines, datasets and benchmarks.",
                inputs=[STRUCTURED_SUMMARY, RETRIEVED_LITERATURE],
                context=(
                    f"{read_artifact(job_dir, STRUCTURED_SUMMARY)}\n\n"
                    f"{read_artifact(job_dir, RETRIEVED_LITERATURE)}"
                ),
                validator=_markdown_validator(job_dir, MISSING_BASELINES),
            )
            complete_phase(
                job_dir,
                session,
                ReviewPhaseName.BASELINE_SCOUT,
                notes="Missing baselines audited",
                artifacts=[MISSING_BASELINES],
            )

        if not phase_is_complete(job_dir, session, ReviewPhaseName.QA):
            qa_phase = session.phases[ReviewPhaseName.QA]
            begin_phase(session, ReviewPhaseName.QA)
            save_session(job_dir, session)
            qa_inputs = [
                STRUCTURED_SUMMARY,
                DOMAIN_NARRATIVE,
                MISSING_BASELINES,
            ]
            base_context = "\n\n".join(read_artifact(job_dir, path) for path in qa_inputs)
            qa_artifacts: list[str] = []
            for criterion in session.qa_criteria:
                target = qa_artifact(criterion.slug)
                if qa_phase.criteria_progress.get(
                    criterion.slug
                ) is PhaseStatus.COMPLETED and artifact_is_complete(
                    job_dir,
                    target,
                    qa_pairs=session.configuration.qa_pairs_per_criterion,
                ):
                    qa_artifacts.append(target)
                    continue
                await _run_stage(
                    agent=agent,
                    job_dir=job_dir,
                    job_id=runtime["job_id"],
                    stage="qa",
                    phase=ReviewPhaseName.QA,
                    target=target,
                    task=(
                        f"Interrogate the {criterion.label} criterion with exactly "
                        f"{session.configuration.qa_pairs_per_criterion} Q&A pairs. "
                        f"Definition: {criterion.definition}"
                    ),
                    inputs=qa_inputs,
                    context=f"{guidelines}\n\n{base_context}",
                    validator=_markdown_validator(
                        job_dir,
                        target,
                        session.configuration.qa_pairs_per_criterion,
                    ),
                )
                set_qa_criterion_complete(job_dir, session, criterion.slug, target)
                qa_artifacts.append(target)
            complete_qa(job_dir, session, qa_artifacts)

        if not phase_is_complete(job_dir, session, ReviewPhaseName.REVIEW):
            begin_phase(session, ReviewPhaseName.REVIEW)
            save_session(job_dir, session)
            qa_files = [qa_artifact(c.slug) for c in session.qa_criteria]
            inputs = [
                REVIEW_GUIDELINES,
                STRUCTURED_SUMMARY,
                RETRIEVED_LITERATURE,
                DOMAIN_NARRATIVE,
                MISSING_BASELINES,
                *qa_files,
            ]
            context = "\n\n".join(read_artifact(job_dir, path) for path in inputs)
            await _run_stage(
                agent=agent,
                job_dir=job_dir,
                job_id=runtime["job_id"],
                stage="final_review",
                phase=ReviewPhaseName.REVIEW,
                target=FINAL_REVIEW,
                task="Write the final review and submit its structured result.",
                inputs=inputs,
                context=context,
                validator=_markdown_validator(job_dir, FINAL_REVIEW),
            )
            refreshed = load_session(job_dir)
            if refreshed.decision is None or not job_file_exists(job_dir, REVIEW_RESULT):
                raise PeerReviewRunError(
                    ReviewPhaseName.REVIEW,
                    "Final review did not submit a structured review result",
                )
            session = refreshed
            decision = session.decision.value if session.decision else "not recorded"
            complete_phase(
                job_dir,
                session,
                ReviewPhaseName.REVIEW,
                notes=f"Decision: {decision}; issues: {len(session.issues)}",
                artifacts=[FINAL_REVIEW, REVIEW_RESULT],
            )
    finally:
        await agent.shutdown()


def _change_set(before: KnowledgeState, after: KnowledgeState) -> tuple[set[str], set[str]]:
    before_h = {item["id"]: item for item in before.data.get("hypotheses", [])}
    after_h = {item["id"]: item for item in after.data.get("hypotheses", [])}
    before_f = {item["id"]: item for item in before.data.get("findings", [])}
    after_f = {item["id"]: item for item in after.data.get("findings", [])}
    changed_h = {key for key in before_h.keys() & after_h.keys() if before_h[key] != after_h[key]}
    changed_f = {key for key in before_f.keys() & after_f.keys() if before_f[key] != after_f[key]}
    changed_f.update(after_f.keys() - before_f.keys())
    return changed_h, changed_f


async def run_revision_loop(
    *, job_dir: Path, runtime: dict[str, Any], session: PeerReviewSession
) -> PeerReviewOutcome:
    open_issues = session.open_issues()
    if not open_issues:
        session.revision_progress.stable_stop = True
        save_session(job_dir, session)
        return PeerReviewOutcome(session, 0, True)

    from openscientist.orchestrator.iteration import update_job_status

    if not await update_job_status(job_dir, "revising", allowed_from=("reviewing",)):
        raise PeerReviewCancelledError()

    agent = _review_agent(
        "You are OpenScientist's review-driven revision agent. Use evidence and preserve "
        "stable IDs. You cannot create hypotheses.",
        job_dir,
        "revision",
    )
    try:
        for iteration in range(
            session.revision_progress.revisions_completed + 1,
            session.configuration.max_revisions + 1,
        ):
            await _assert_status(job_dir, (JobStatus.REVISING.value,))
            await _check_budget(runtime["job_id"], FailedPhase.REVISION)
            before_ks = await KnowledgeState.load_from_database(runtime["job_id"])
            before_session = load_session(job_dir)
            open_before = {issue.id for issue in before_session.open_issues()}
            facts = {
                "open_issues": [
                    issue.model_dump(mode="json") for issue in before_session.open_issues()
                ],
                "hypotheses": before_ks.data.get("hypotheses", []),
                "findings": before_ks.data.get("findings", []),
                "artifact_paths": [path for path in before_session.completed_artifacts],
            }
            context = before_ks.get_report_outline(budget_chars=60_000)

            def revision_prompt(
                limit: int,
                *,
                current_iteration: int = iteration,
                max_revisions: int = session.configuration.max_revisions,
                current_facts: dict[str, Any] = facts,
                current_context: str = context,
            ) -> str:
                return build_revision_prompt(
                    iteration=current_iteration,
                    max_iterations=max_revisions,
                    session_facts=current_facts,
                    context=_clip(current_context, limit),
                )

            result = await _run_turn(agent, revision_prompt)
            if not result.success:
                raise PeerReviewRunError(
                    ReviewPhaseName.REVIEW,
                    result.error or f"Revision turn R{iteration} failed",
                    failed_phase=FailedPhase.REVISION,
                )
            summary_path = revision_summary_artifact(iteration)
            transcript_path = revision_transcript_artifact(iteration)
            write_artifact(job_dir, summary_path, result.output or "No changes reported.")
            save_transcript(job_dir / transcript_path, result.transcript)
            after_session = load_session(job_dir)
            after_ks = await KnowledgeState.load_from_database(runtime["job_id"])
            open_after = {issue.id for issue in after_session.open_issues()}
            closed = sorted(open_before - open_after)
            changed_h, changed_f = _change_set(before_ks, after_ks)
            made_progress = bool(closed or changed_h or changed_f)
            record = RevisionTurnRecord(
                iteration=iteration,
                opened_issue_ids=sorted(open_before),
                closed_issue_ids=closed,
                changed_hypothesis_ids=sorted(changed_h),
                changed_finding_ids=sorted(changed_f),
                made_progress=made_progress,
                summary_path=summary_path,
                transcript_path=transcript_path,
            )
            after_session.revision_progress.revisions_completed = iteration
            after_session.revision_progress.turns.append(record)
            after_session.mark_artifact(summary_path)
            after_session.mark_artifact(transcript_path)
            after_session.updated_at = record.completed_at
            save_session(job_dir, after_session)
            session = after_session
            if not made_progress:
                session.revision_progress.stable_stop = True
                save_session(job_dir, session)
                break
            if not session.open_issues():
                break
    finally:
        await agent.shutdown()

    if session.open_issues():
        session.revision_progress.exhausted = (
            session.revision_progress.revisions_completed >= session.configuration.max_revisions
        )
        ks = await KnowledgeState.load_from_database(runtime["job_id"])
        for issue in session.open_issues():
            issue.status = IssueStatus.UNRESOLVED
            issue.resolution = "Revision limit reached before the issue was closed"
            ks.set_review_issue_status(
                issue.id,
                IssueStatus.UNRESOLVED.value,
                resolution=issue.resolution,
            )
        await ks.save_to_database(runtime["job_id"])
    save_session(job_dir, session)
    return PeerReviewOutcome(
        session=session,
        revisions_completed=session.revision_progress.revisions_completed,
        stable_stop=session.revision_progress.stable_stop,
    )


async def run_peer_review(*, job_dir: Path, runtime: dict[str, Any]) -> PeerReviewOutcome:
    """Run or resume every incomplete review stage and the revision loop."""
    ensure_review_layout(job_dir)
    ks = await KnowledgeState.load_from_database(runtime["job_id"])
    if job_file_exists(job_dir, ".brain/session.json"):
        session = load_session(job_dir)
    else:
        session = initialize_review(
            job_dir,
            literature_rounds=runtime["peer_review_literature_rounds"],
            qa_pairs_per_criterion=runtime["peer_review_qa_pairs_per_criterion"],
            max_revisions=runtime["peer_review_iterations"],
            ks=ks,
        )
    if not job_file_exists(job_dir, PRE_REVIEW_REPORT):
        archive_pre_review(job_dir, ks)

    from openscientist.orchestrator.iteration import update_job_status

    allowed_from = ("generating_report", "reviewing", "revising")
    if not await update_job_status(job_dir, "reviewing", allowed_from=allowed_from):
        raise PeerReviewCancelledError()
    try:
        await _run_review_phases(job_dir=job_dir, runtime=runtime, session=session)
        try:
            return await run_revision_loop(
                job_dir=job_dir,
                runtime=runtime,
                session=load_session(job_dir),
            )
        except PeerReviewRunError:
            raise
        except Exception as exc:
            raise PeerReviewRunError(
                ReviewPhaseName.REVIEW,
                str(exc),
                failed_phase=FailedPhase.REVISION,
            ) from exc
    except PeerReviewRunError:
        raise
    except Exception as exc:
        raise PeerReviewRunError(ReviewPhaseName.REVIEW, str(exc)) from exc
