"""Headless lifecycle pipeline endpoints: SSE events, stage manifests, and artifact files."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from openscientist.api.auth import get_current_user_from_api_key
from openscientist.api.endpoints.jobs import _get_jobs_dir, get_job_by_id
from openscientist.artifact_packager import MAX_ARTIFACT_FILE_SIZE_BYTES, artifact_file
from openscientist.database.models import Job, User
from openscientist.database.rls import set_current_user
from openscientist.database.session import async_session_local, get_session
from openscientist.job.types import JobStatus
from openscientist.job_files import (
    job_file_exists,
    list_job_files,
    list_job_subdirs,
    read_job_file_text,
    serve_job_file,
)
from openscientist.plugins import (
    EVENTS_FILENAME,
    LIVE_REPORT_FILENAME,
    REPORTS_DIRNAME,
    STAGE_RESULT_FILENAME,
    STAGES_DIRNAME,
    ArtifactRef,
    EventRecord,
    StageResult,
)
from openscientist.share_service import viewer_has_direct_access

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/jobs", tags=["Jobs"])

CURRENT_USER_DEP = Depends(get_current_user_from_api_key)
SESSION_DEP = Depends(get_session)

_TERMINAL_JOB_STATUSES: frozenset[str] = frozenset(
    {JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value}
)
_TERMINAL_EVENTS: frozenset[str] = frozenset({"job_completed", "job_failed", "job_cancelled"})
_REPORT_VERSION_RE = re.compile(r"^report_v([0-9]+)\.md$")
_ROUND_DIR_RE = re.compile(r"^round_([0-9]+)$")

# Module-level intervals (tunable in tests without changing endpoint signatures).
SSE_POLL_INTERVAL_SECONDS = 0.5
SSE_KEEPALIVE_SECONDS = 15.0
SSE_DB_STATUS_CHECK_SECONDS = 2.0

_EXPLICIT_MEDIA_TYPES: dict[str, str] = {
    ".md": "text/markdown; charset=utf-8",
    ".markdown": "text/markdown; charset=utf-8",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".toml": "application/toml; charset=utf-8",
}


class ReportVersionInfo(BaseModel):
    """Metadata for one archived report version under ``stages/reports/``."""

    version: int = Field(ge=0)
    path: str
    artifact: ArtifactRef


class StageRoundSummary(BaseModel):
    """All plugin stage results executed during a single revision round."""

    revision_round: int = Field(ge=0)
    stages: list[StageResult] = Field(default_factory=list)


class JobStagesResponse(BaseModel):
    """Structured manifest of report versions, revision rounds, and stage verdicts."""

    job_id: str
    status: str
    live_report_path: str | None = None
    report_versions: list[ReportVersionInfo] = Field(default_factory=list)
    rounds: list[StageRoundSummary] = Field(default_factory=list)
    stages: list[StageResult] = Field(default_factory=list)


def _read_safe_events(job_dir: Path, *, after_seq: int) -> list[EventRecord]:
    raw = read_job_file_text(job_dir, EVENTS_FILENAME, max_size=MAX_ARTIFACT_FILE_SIZE_BYTES)
    if raw is None:
        return []
    records: list[EventRecord] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = EventRecord.model_validate_json(stripped)
        except ValidationError as exc:
            logger.warning(
                "Skipping malformed line in %s/%s: %s", job_dir.name, EVENTS_FILENAME, exc
            )
            continue
        if record.seq > after_seq:
            records.append(record)
    return records


def _format_sse_event(record: EventRecord) -> str:
    return f"id: {record.seq}\nevent: {record.event}\ndata: {record.model_dump_json()}\n\n"


async def _fetch_job_status(job_uuid: UUID, user_id: UUID) -> str | None:
    try:
        async with async_session_local() as poll_session:
            await set_current_user(poll_session, user_id)
            value = await poll_session.scalar(select(Job.status).where(Job.id == job_uuid))
            return str(value) if value is not None else None
    except Exception as exc:
        logger.warning("Failed to refresh status for job %s during SSE: %s", job_uuid, exc)
        return None


def _parse_last_event_id(request: Request, after_seq: int) -> int:
    header_val = request.headers.get("last-event-id")
    if header_val is None or not header_val.strip():
        return after_seq
    try:
        parsed = int(header_val.strip())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid Last-Event-ID header: expected non-negative integer",
        ) from exc
    if parsed < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid Last-Event-ID header: expected non-negative integer",
        )
    return max(parsed, after_seq)


@router.get("/{job_id}/events")
async def stream_job_events(
    job_id: str,
    request: Request,
    after_seq: int = Query(0, ge=0, description="Only emit events with seq > after_seq"),
    follow: bool = Query(
        True,
        description="Keep streaming until the job reaches a terminal state; false returns backlog only",
    ),
    user: User = CURRENT_USER_DEP,
    session: AsyncSession = SESSION_DEP,
) -> StreamingResponse:
    """Stream job lifecycle events from ``events.jsonl`` as Server-Sent Events (SSE)."""
    job = await get_job_by_id(job_id, user, session)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or access denied",
        )

    start_seq = _parse_last_event_id(request, after_seq)
    job_uuid = job.id
    user_id = user.id
    initial_status = job.status
    job_dir = _get_jobs_dir() / str(job_uuid)

    async def event_generator() -> AsyncIterator[str]:
        cursor = start_seq
        current_status = initial_status
        last_activity = time.monotonic()
        last_status_check = time.monotonic()

        while True:
            events = _read_safe_events(job_dir, after_seq=cursor)
            saw_terminal_event = False
            for record in events:
                yield _format_sse_event(record)
                cursor = record.seq
                last_activity = time.monotonic()
                if record.event in _TERMINAL_EVENTS:
                    saw_terminal_event = True

            if not follow or saw_terminal_event or current_status in _TERMINAL_JOB_STATUSES:
                return

            if await request.is_disconnected():
                return

            now = time.monotonic()
            if now - last_status_check >= SSE_DB_STATUS_CHECK_SECONDS:
                refreshed = await _fetch_job_status(job_uuid, user_id)
                last_status_check = now
                if refreshed is not None:
                    current_status = refreshed
                if current_status in _TERMINAL_JOB_STATUSES:
                    # Flush one final pass for any trailing events written before exit.
                    for record in _read_safe_events(job_dir, after_seq=cursor):
                        yield _format_sse_event(record)
                        cursor = record.seq
                    return

            if now - last_activity >= SSE_KEEPALIVE_SECONDS:
                yield ": keepalive\n\n"
                last_activity = now

            await asyncio.sleep(SSE_POLL_INTERVAL_SECONDS)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _collect_report_versions(job_dir: Path) -> list[ReportVersionInfo]:
    reports_rel = f"{STAGES_DIRNAME}/{REPORTS_DIRNAME}"
    versions: list[ReportVersionInfo] = []
    for filename in list_job_files(job_dir, reports_rel):
        match = _REPORT_VERSION_RE.fullmatch(filename)
        if match is None:
            continue
        version_num = int(match.group(1))
        rel_path = f"{reports_rel}/{filename}"
        versions.append(
            ReportVersionInfo(
                version=version_num,
                path=rel_path,
                artifact=ArtifactRef(
                    path=rel_path,
                    kind="report_version",
                    label=f"Report v{version_num}",
                    mime_type="text/markdown",
                ),
            )
        )
    versions.sort(key=lambda item: item.version)
    return versions


def _collect_stage_results(job_dir: Path) -> list[StageResult]:
    stages: list[StageResult] = []
    for plugin_name in list_job_subdirs(job_dir, STAGES_DIRNAME):
        if plugin_name == REPORTS_DIRNAME:
            continue
        plugin_rel = f"{STAGES_DIRNAME}/{plugin_name}"
        for round_name in list_job_subdirs(job_dir, plugin_rel):
            if _ROUND_DIR_RE.fullmatch(round_name) is None:
                continue
            result_rel = f"{plugin_rel}/{round_name}/{STAGE_RESULT_FILENAME}"
            raw = read_job_file_text(job_dir, result_rel, max_size=MAX_ARTIFACT_FILE_SIZE_BYTES)
            if raw is None:
                continue
            try:
                stages.append(StageResult.model_validate_json(raw))
            except ValidationError as exc:
                logger.warning(
                    "Skipping invalid stage manifest %s/%s: %s", job_dir.name, result_rel, exc
                )
    stages.sort(key=lambda item: (item.revision_round, item.plugin_name))
    return stages


@router.get("/{job_id}/stages", response_model=JobStagesResponse)
async def get_job_stages(
    job_id: str,
    user: User = CURRENT_USER_DEP,
    session: AsyncSession = SESSION_DEP,
) -> JobStagesResponse:
    """Return structured stage runs, revision rounds, verdicts, and artifact manifests."""
    job = await get_job_by_id(job_id, user, session)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or access denied",
        )

    job_dir = _get_jobs_dir() / str(job.id)
    report_versions = _collect_report_versions(job_dir)
    stages = _collect_stage_results(job_dir)

    by_round: dict[int, list[StageResult]] = {}
    for stage in stages:
        by_round.setdefault(stage.revision_round, []).append(stage)
    rounds = [
        StageRoundSummary(revision_round=round_num, stages=round_stages)
        for round_num, round_stages in sorted(by_round.items())
    ]

    live_report_path = (
        LIVE_REPORT_FILENAME if job_file_exists(job_dir, LIVE_REPORT_FILENAME) else None
    )

    return JobStagesResponse(
        job_id=str(job.id),
        status=job.status,
        live_report_path=live_report_path,
        report_versions=report_versions,
        rounds=rounds,
        stages=stages,
    )


@router.get("/{job_id}/artifacts/{rel_path:path}")
async def get_job_artifact(
    job_id: str,
    rel_path: str,
    user: User = CURRENT_USER_DEP,
    session: AsyncSession = SESSION_DEP,
) -> Response:
    """Serve a single path-validated, symlink-safe job artifact file."""
    job = await get_job_by_id(job_id, user, session)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or access denied",
        )

    job_dir = _get_jobs_dir() / str(job.id)
    public_reader = not await viewer_has_direct_access(session, job, user.id)
    job_file = artifact_file(job_dir, rel_path, public_reader=public_reader)
    if job_file is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Artifact not found",
        )

    media_type = _EXPLICIT_MEDIA_TYPES.get(job_file.path.suffix.lower())
    return serve_job_file(job_file, media_type=media_type)
