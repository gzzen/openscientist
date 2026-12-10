"""Post-report plugin revision loop for OpenScientist discovery runs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from openscientist.agent.base import AbstractAgent, IterationResult, TurnOutcome
from openscientist.artifact_packager import TRANSCRIPT_SUFFIX
from openscientist.knowledge_state import KnowledgeState
from openscientist.orchestrator.iteration import update_job_status
from openscientist.orchestrator.report import _ReportOutcome, _run_report_generation_phase
from openscientist.plugins import (
    PluginRunner,
    StageResult,
    build_job_context,
    build_revision_prompt,
    collect_target_hypotheses,
)
from openscientist.providers.base import Provider

logger = logging.getLogger(__name__)


async def notify_iteration_completed(
    plugin_runner: PluginRunner | None,
    *,
    job_id: str,
    job_dir: Path,
    research_question: str,
    iteration: int,
    max_iterations: int,
    result: IterationResult,
) -> list[StageResult]:
    """Emit ``iteration_completed`` and invoke ``after_iteration`` plugins."""
    if plugin_runner is None:
        return []
    plugin_runner.event_sink.emit(
        "iteration_completed",
        revision_round=0,
        data={
            "iteration": iteration,
            "max_iterations": max_iterations,
            "tool_calls": result.tool_calls,
            "outcome": result.outcome.value,
        },
    )
    ctx = build_job_context(
        job_id,
        job_dir,
        revision_round=0,
        research_question=research_question,
        metadata={"iteration": iteration, "max_iterations": max_iterations},
    )
    return await plugin_runner.run_hook("after_iteration", ctx)


async def _run_revision_iterations(
    *,
    executor: AbstractAgent[Provider],
    job_dir: Path,
    runtime: dict[str, Any],
    revisions: list[StageResult],
    revision_round: int,
    max_revision_iterations: int,
    provenance_dir: Path,
    log_file: Path,
    plugin_runner: PluginRunner,
) -> None:
    """Run bounded agent revision iterations targeting review feedback."""
    from openscientist.orchestrator.discovery import (
        _append_log,
        _assert_job_not_cancelled,
        _check_budget_before_iteration,
        _check_turn_outcome,
        _save_transcript,
    )

    job_id = runtime["job_id"]
    for rev_iter in range(1, max_revision_iterations + 1):
        await _assert_job_not_cancelled(job_id)
        await _check_budget_before_iteration(job_id)
        ks = await KnowledgeState.load_from_database(job_id)
        prompt = build_revision_prompt(
            revisions,
            job_dir,
            revision_round=revision_round,
            revision_iteration=rev_iter,
            max_revision_iterations=max_revision_iterations,
            research_question=runtime["research_question"],
            ks_summary=ks.get_summary(),
            description=runtime.get("description"),
            tool_prefix=executor.prompt_fragments().mcp_tool_prefix,
        )
        result = await executor.run_iteration(prompt, reset_session=(rev_iter == 1))
        await _check_turn_outcome(result, rev_iter, job_id)
        _save_transcript(
            provenance_dir / f"revision_r{revision_round}_iter{rev_iter}{TRANSCRIPT_SUFFIX}",
            result.transcript,
        )
        _append_log(
            log_file,
            rev_iter,
            prompt,
            result.output,
            result.tool_calls,
            timed_out=result.outcome is TurnOutcome.TIMED_OUT,
            label=f"Revision Round {revision_round} - Iteration {rev_iter}",
        )
        plugin_runner.event_sink.emit(
            "revision_iteration_completed",
            revision_round=revision_round,
            data={
                "revision_iteration": rev_iter,
                "max_revision_iterations": max_revision_iterations,
                "tool_calls": result.tool_calls,
                "outcome": result.outcome.value,
            },
        )
        await _assert_job_not_cancelled(job_id)


async def run_post_report_revision_loop(
    *,
    executor: AbstractAgent[Provider],
    job_dir: Path,
    runtime: dict[str, Any],
    provenance_dir: Path,
    log_file: Path,
    plugin_runner: PluginRunner,
    report_outcome: _ReportOutcome,
    stop_note: str | None,
) -> tuple[_ReportOutcome, int, str | None]:
    """Archive report versions and run bounded after_report -> revise -> regenerate rounds."""
    from openscientist.orchestrator.discovery import (
        _BudgetStopError,
        _DiscoveryCancelledError,
        _explained,
    )

    job_id = runtime["job_id"]
    question = runtime["research_question"]
    revision_round = 0
    plugin_runner.archive_report_if_present(revision_round)

    while True:
        ctx = build_job_context(
            job_id,
            job_dir,
            revision_round=revision_round,
            research_question=question,
        )
        results = await plugin_runner.run_hook("after_report", ctx)
        revisions = [r for r in results if r.status == "revise"]
        if (
            not revisions
            or revision_round >= plugin_runner.settings.max_revision_rounds
            or stop_note is not None
        ):
            break

        revision_round += 1
        plugin_runner.event_sink.emit(
            "revision_started",
            revision_round=revision_round,
            data={
                "max_revision_iterations": plugin_runner.settings.max_revision_iterations,
                "target_hypotheses": collect_target_hypotheses(revisions),
                "plugins": [r.plugin_name for r in revisions],
            },
        )
        if not await update_job_status(job_dir, "running", allowed_from=("generating_report",)):
            raise _DiscoveryCancelledError(f"Job {job_id} is no longer generating_report")

        try:
            await _run_revision_iterations(
                executor=executor,
                job_dir=job_dir,
                runtime=runtime,
                revisions=revisions,
                revision_round=revision_round,
                max_revision_iterations=plugin_runner.settings.max_revision_iterations,
                provenance_dir=provenance_dir,
                log_file=log_file,
                plugin_runner=plugin_runner,
            )
        except _BudgetStopError as stopped:
            stop_note = stopped.note
            logger.info(
                "Revision round %d stopped at a budget limit for job %s: %s",
                revision_round,
                job_id,
                stopped.note,
            )

        await plugin_runner.run_hook(
            "before_report",
            build_job_context(
                job_id,
                job_dir,
                revision_round=revision_round,
                research_question=question,
            ),
        )
        report_outcome = await _run_report_generation_phase(
            executor=executor,
            job_dir=job_dir,
            research_question=question,
            description=runtime.get("description"),
        )
        report_outcome = await _explained(job_id, report_outcome)
        if not report_outcome.success:
            break
        plugin_runner.archive_report_if_present(revision_round)

    return report_outcome, revision_round, stop_note
