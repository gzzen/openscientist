from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from openscientist.job.types import FailedPhase, JobStatus
from openscientist.job_files import write_job_file
from openscientist.peer_review.artifacts import (
    FINAL_REVIEW,
    PRE_REVIEW_REPORT,
    REVIEW_SUMMARY,
    ensure_review_layout,
)
from openscientist.webapp_components.pages.job_detail import report
from openscientist.webapp_components.pages.job_detail.review import render_review_tab


def _context(tmp_path: Path, **job_overrides):
    job = {
        "job_id": "job-1",
        "research_question": "Question?",
        "status": JobStatus.COMPLETED,
        "created_at": "2026-01-01T00:00:00",
        "peer_review_enabled": True,
        "failed_phase": None,
    }
    job.update(job_overrides)
    return SimpleNamespace(
        job_id="job-1",
        job_dir=tmp_path,
        job_info=SimpleNamespace(**job),
        can_edit=True,
        direct_access=True,
        job_manager=None,
    )


@pytest.mark.asyncio
async def test_review_tab_renders_the_sanitized_public_summary(tmp_path: Path) -> None:
    ensure_review_layout(tmp_path)
    write_job_file(
        tmp_path,
        REVIEW_SUMMARY,
        "# Peer Review Summary\n\n**Weak Accept**, confidence 4/5.\n\n"
        "H001 changed. <script>window.alert('bad')</script>\n",
    )
    write_job_file(tmp_path, FINAL_REVIEW, "# Raw final review must stay private")
    context = _context(tmp_path, direct_access=False)

    async def page() -> None:
        render_review_tab(context)

    async with user_simulation(root=page) as browser:
        await browser.open("/")
        await browser.should_see("Review Summary")
        await browser.should_see("Weak Accept")
        await browser.should_see("H001 changed")
        await browser.should_not_see("Raw final review must stay private")


@pytest.mark.asyncio
async def test_failed_peer_review_shows_preserved_report_and_owner_retry(
    tmp_path: Path,
) -> None:
    ensure_review_layout(tmp_path)
    write_job_file(tmp_path, PRE_REVIEW_REPORT, "# Pre-review Report\n\nOriginal analysis.")
    context = _context(
        tmp_path,
        status=JobStatus.FAILED,
        failed_phase=FailedPhase.REVIEW,
    )
    context.job_info.peer_review_retryable = True

    async def page() -> None:
        with ui.tabs() as tabs:
            report_tab = ui.tab("Report")
        tabs.set_value(report_tab)
        with ui.tab_panels(tabs):
            report._render_report_tab(context, tabs, report_tab)
        render_review_tab(context)

    async with user_simulation(root=page) as browser:
        await browser.open("/")
        await browser.should_see("Showing the preserved pre-review report")
        await browser.should_see("Retry Peer Review")
