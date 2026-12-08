"""Review tab for one-shot and integrated peer-review results."""

from __future__ import annotations

import logging

from nicegui import ui

from openscientist.job.types import JobStatus
from openscientist.job_files import job_file_exists, read_job_file_text
from openscientist.peer_review.artifacts import (
    FINAL_REVIEW,
    REVIEW_SUMMARY,
    SESSION_PATH,
    load_session,
)
from openscientist.peer_review.reviewer import REVIEW_REPORT_FILENAME, generate_job_review
from openscientist.webapp_components.components.agent_markdown import render_agent_markdown
from openscientist.webapp_components.components.banners import render_alert_banner
from openscientist.webapp_components.pages.job_detail.common import _JobDetailContext

logger = logging.getLogger(__name__)


def _review_text(context: _JobDetailContext) -> tuple[str, str] | None:
    if context.job_info.peer_review_enabled:
        summary = read_job_file_text(context.job_dir, REVIEW_SUMMARY, max_size=2 * 1024 * 1024)
        if summary is not None:
            return "Review Summary", summary
        if context.direct_access:
            review = read_job_file_text(context.job_dir, FINAL_REVIEW, max_size=2 * 1024 * 1024)
            if review is not None:
                return "Peer Review", review
    if context.direct_access:
        review = read_job_file_text(
            context.job_dir, REVIEW_REPORT_FILENAME, max_size=10 * 1024 * 1024
        )
        if review is not None:
            return "Independent Review", review
    return None


def _render_review_status(context: _JobDetailContext) -> None:
    if context.job_info.peer_review_enabled:
        stage = "review"
        if job_file_exists(context.job_dir, SESSION_PATH):
            try:
                session = load_session(context.job_dir)
                stage = session.resume_from.replace("_", " ")
            except Exception:
                stage = "unreadable state"
        if context.job_info.status in (JobStatus.REVIEWING, JobStatus.REVISING):
            render_alert_banner(
                title="Peer review in progress",
                message=f"Current stage: {stage}.",
                severity="info",
            )
        elif (
            context.job_info.status is JobStatus.FAILED
            and context.job_info.failed_phase is not None
        ):
            render_alert_banner(
                title="Peer review did not finish",
                message=(
                    f"The {context.job_info.failed_phase.value} phase failed. "
                    "The pre-review report remains available from the Report tab."
                ),
                severity="error",
            )


async def _generate_one_shot(context: _JobDetailContext, content: ui.refreshable) -> None:
    try:
        ui.notify("Generating independent review...", type="info")
        await generate_job_review(
            job_id=context.job_id,
            job_dir=context.job_dir,
            research_question=context.job_info.research_question,
        )
        content.refresh()
        ui.notify("Review generated", type="positive")
    except FileNotFoundError:
        ui.notify("The final report is not available yet.", type="negative")
    except Exception:
        logger.exception("Review generation failed for %s", context.job_id)
        ui.notify("Review generation failed. Please try again.", type="negative")


async def _retry_peer_review(context: _JobDetailContext) -> None:
    try:
        await context.job_manager.retry_peer_review(context.job_id)
    except Exception as exc:
        logger.warning("Could not retry peer review for %s: %s", context.job_id, exc)
        ui.notify(str(exc), type="negative")
        return
    ui.notify("Peer review resumed from the first incomplete stage.", type="positive")
    ui.navigate.to(f"/job/{context.job_id}")


def render_review_tab(context: _JobDetailContext) -> None:
    """Render review status, generated Markdown and permitted actions."""
    _render_review_status(context)

    @ui.refreshable
    def content() -> None:
        review = _review_text(context)
        if review is None:
            if context.job_info.peer_review_enabled:
                message = (
                    "Peer-review output appears here while the job runs and after it completes."
                )
            else:
                message = "No independent review has been generated yet."
            ui.label(message).classes("text-gray-500 italic")
        else:
            heading, markdown = review
            with ui.row().classes("w-full items-center justify-between mb-2"):
                ui.label(heading).classes("text-subtitle1 font-bold")
                if context.direct_access:
                    ui.button(
                        "Download",
                        icon="download",
                        on_click=lambda: ui.download(f"/web/jobs/{context.job_id}/review.md"),
                    ).props("outline color=primary")
            render_agent_markdown(markdown).classes("w-full")

        if (
            not context.job_info.peer_review_enabled
            and context.job_info.status is JobStatus.COMPLETED
            and context.can_edit
        ):
            label = "Regenerate Review" if review else "Generate Independent Review"
            ui.button(
                label,
                icon="rate_review",
                on_click=lambda: _generate_one_shot(context, content),
            ).props("color=primary")

        if getattr(context.job_info, "peer_review_retryable", False) and context.can_edit:
            ui.button(
                "Retry Peer Review",
                icon="restart_alt",
                on_click=lambda: _retry_peer_review(context),
            ).props("color=warning")

    content()
