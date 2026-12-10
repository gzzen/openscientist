"""REST endpoint for submitting interactive co-investigation feedback."""

from __future__ import annotations

import logging
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from openscientist.admin_settings import current_admin_settings
from openscientist.api.auth import get_current_user_from_api_key
from openscientist.api.endpoints.jobs import get_job_by_id
from openscientist.database.models import (
    AnalysisLog,
    FeedbackHistory,
    IterationSummary,
    Job,
    JobShare,
    User,
)
from openscientist.database.session import get_admin_session, get_session
from openscientist.job.status import status_update_statement
from openscientist.job.types import JobStatus

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/jobs", tags=["Jobs"])

CURRENT_USER_DEP = Depends(get_current_user_from_api_key)
SESSION_DEP = Depends(get_session)

FeedbackAction = Literal["continue", "finish"]


class JobFeedbackRequest(BaseModel):
    """Request payload for responding to a paused co-investigation iteration."""

    action: FeedbackAction = Field(
        default="continue",
        description=(
            "Whether to 'continue' with another iteration or 'finish' discovery and "
            "generate the final report"
        ),
    )
    feedback: str = Field(
        default="",
        max_length=10_000,
        description=(
            "Optional guidance injected into the next iteration (when action='continue') "
            "or into the final report prompt (when action='finish')"
        ),
    )
    extra_iterations: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description=(
            "Optional number of additional iterations to extend max_iterations by when "
            "action='continue' (always clamped to the administrator max_iterations cap)"
        ),
    )


class JobFeedbackResponse(BaseModel):
    """Response returned after recording feedback and transitioning job status."""

    job_id: str
    status: str
    iteration: int = Field(ge=1)
    action: FeedbackAction
    max_iterations: int = Field(ge=1)
    feedback_recorded: bool


async def _viewer_can_edit_job(session: AsyncSession, job: Job, user_id: UUID) -> bool:
    if job.owner_id == user_id:
        return True
    result = await session.execute(
        select(JobShare.id).where(
            JobShare.job_id == job.id,
            JobShare.shared_with_user_id == user_id,
            JobShare.permission_level == "edit",
        )
    )
    return result.first() is not None


async def _resolve_completed_iteration(session: AsyncSession, job: Job) -> int:
    """Return the completed iteration number for a job paused in ``awaiting_feedback``.

    When ``current_iteration < max_iterations`` was pre-incremented before pausing
    (to stay aligned with the NiceGUI feedback panel), no summary or analysis log
    exists yet for ``current_iteration``, so the completed iteration is
    ``current_iteration - 1``.
    """
    current = max(1, int(job.current_iteration))
    if current <= 1:
        return 1

    has_summary = (
        await session.execute(
            select(IterationSummary.id)
            .where(IterationSummary.job_id == job.id, IterationSummary.iteration == current)
            .limit(1)
        )
    ).first()
    if has_summary is not None:
        return current

    has_log = (
        await session.execute(
            select(AnalysisLog.id)
            .where(AnalysisLog.job_id == job.id, AnalysisLog.iteration == current)
            .limit(1)
        )
    ).first()
    if has_log is not None:
        return current

    return current - 1


async def _extend_job_max_iterations(job_id: UUID, new_max_iterations: int) -> bool:
    """Extend ``jobs.max_iterations`` via admin session (``openscientist_app`` lacks UPDATE on it)."""
    async with get_admin_session() as admin_session:
        result = await admin_session.execute(
            update(Job)
            .where(
                Job.id == job_id,
                Job.status == JobStatus.AWAITING_FEEDBACK.value,
                Job.max_iterations < new_max_iterations,
            )
            .values(max_iterations=new_max_iterations)
            .returning(Job.id)
        )
        updated = result.scalar_one_or_none() is not None
        await admin_session.commit()
        return updated


@router.post("/{job_id}/feedback", response_model=JobFeedbackResponse)
async def submit_job_feedback(
    job_id: str,
    payload: JobFeedbackRequest,
    user: User = CURRENT_USER_DEP,
    session: AsyncSession = SESSION_DEP,
) -> JobFeedbackResponse:
    """Submit feedback for a co-investigation job awaiting user input.

    - ``action="continue"``: records optional guidance, extends ``max_iterations`` (up to the
      administrator cap) if needed, and transitions ``awaiting_feedback`` → ``running``.
    - ``action="finish"``: records optional closing guidance for the report and transitions
      ``awaiting_feedback`` → ``generating_report``.
    """
    job = await get_job_by_id(job_id, user, session)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or access denied",
        )

    if not await _viewer_can_edit_job(session, job, user.id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have edit permission for this job",
        )

    if job.status != JobStatus.AWAITING_FEEDBACK.value:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job is currently '{job.status}', not '{JobStatus.AWAITING_FEEDBACK.value}'",
        )

    completed_iter = await _resolve_completed_iteration(session, job)
    cleaned_feedback = payload.feedback.strip()
    effective_max = int(job.max_iterations)

    if payload.action == "continue":
        admin = await current_admin_settings()
        if completed_iter >= admin.max_iterations:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Job has reached the administrator limit of {admin.max_iterations} "
                    "iterations; submit action='finish' to generate the final report."
                ),
            )
        if completed_iter >= effective_max or payload.extra_iterations is not None:
            bump = payload.extra_iterations if payload.extra_iterations is not None else 1
            desired_max = max(effective_max, completed_iter + bump)
            clamped_max = min(desired_max, admin.max_iterations)
            if clamped_max > effective_max:
                await _extend_job_max_iterations(job.id, clamped_max)
                effective_max = clamped_max

        target_status = JobStatus.RUNNING
        feedback_type = "user_feedback"
    else:
        target_status = JobStatus.GENERATING_REPORT
        feedback_type = "finish"

    feedback_recorded = False
    if cleaned_feedback:
        session.add(
            FeedbackHistory(
                job_id=job.id,
                iteration=completed_iter,
                feedback_type=feedback_type,
                feedback_text=cleaned_feedback,
            )
        )
        feedback_recorded = True

    stmt = status_update_statement(
        job.id,
        target_status,
        allowed_from=(JobStatus.AWAITING_FEEDBACK,),
    ).returning(Job.id)
    updated_id = (await session.execute(stmt)).scalar_one_or_none()
    if updated_id is None:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Job is no longer awaiting feedback",
        )

    await session.commit()
    logger.info(
        "Recorded %s feedback for job %s after iteration %d (status=%s, max_iterations=%d)",
        payload.action,
        job.id,
        completed_iter,
        target_status.value,
        effective_max,
    )

    return JobFeedbackResponse(
        job_id=str(job.id),
        status=target_status.value,
        iteration=completed_iter,
        action=payload.action,
        max_iterations=effective_max,
        feedback_recorded=feedback_recorded,
    )
