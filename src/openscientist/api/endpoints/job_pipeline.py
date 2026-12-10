"""Headless lifecycle pipeline endpoints: SSE events, stage manifests, and artifact files."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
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
from openscientist.database.session import get_session, thread_safe_user_session
from openscientist.job.types import JobStatus
from openscientist.job_files import (
    job_file_exists,
    list_job_files,
    list_job_subdirs,
    read_job_file_text,
    serve_job_file,
)
from openscientist.knowledge_state_db import job_page_snapshot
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
_ITER_DIR_RE = re.compile(r"^iter_([1-9][0-9]*)$")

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


@dataclass(frozen=True)
class _LiveKnowledgeSnapshot:
    """Compact probe compared across SSE ticks to detect KnowledgeState or plot changes."""

    status: str
    current_iteration: int
    agent_status: str | None
    action_counts: dict[int, dict[str, int]]
    hypotheses: tuple[int, datetime | None]
    findings: tuple[int, datetime | None]
    literature: tuple[int, datetime | None]
    summaries: tuple[int, datetime | None]
    plot_names: tuple[str, ...]


async def _read_live_snapshot(
    session: AsyncSession, job_uuid: UUID, job_dir: Path
) -> _LiveKnowledgeSnapshot | None:
    probe = await job_page_snapshot(session, job_uuid)
    if probe is None:
        return None
    _, snap = probe
    plot_names = tuple(
        name for name in list_job_files(job_dir, "provenance") if name.endswith((".png", ".json"))
    )
    return _LiveKnowledgeSnapshot(
        status=snap.status,
        current_iteration=snap.current_iteration,
        agent_status=snap.agent_status,
        action_counts=snap.action_counts,
        hypotheses=snap.hypotheses,
        findings=snap.findings,
        literature=snap.literature,
        summaries=snap.summaries,
        plot_names=plot_names,
    )


async def _fetch_live_snapshot(
    job_uuid: UUID, user_id: UUID, job_dir: Path
) -> _LiveKnowledgeSnapshot | None:
    try:
        async with thread_safe_user_session(user_id) as poll_session:
            return await _read_live_snapshot(poll_session, job_uuid, job_dir)
    except Exception as exc:
        logger.warning("Failed to refresh snapshot for job %s during SSE: %s", job_uuid, exc)
        return None


def _diff_knowledge_snapshots(
    previous: _LiveKnowledgeSnapshot, current: _LiveKnowledgeSnapshot
) -> list[str]:
    changed: list[str] = []
    if previous.current_iteration != current.current_iteration:
        changed.append("iteration")
    if previous.agent_status != current.agent_status:
        changed.append("agent_status")
    if previous.hypotheses != current.hypotheses:
        changed.append("hypotheses")
    if previous.findings != current.findings:
        changed.append("findings")
    if previous.literature != current.literature:
        changed.append("literature")
    if previous.summaries != current.summaries:
        changed.append("iteration_summaries")
    if previous.action_counts != current.action_counts:
        changed.append("actions")
    if previous.plot_names != current.plot_names:
        changed.append("visualizations")
    return changed


def _format_knowledge_updated_sse(
    job_id: str, snapshot: _LiveKnowledgeSnapshot, changed: list[str]
) -> str:
    """Format an ephemeral SSE frame (no ``id:`` line so ``Last-Event-ID`` stays on events.jsonl)."""
    total_actions = sum(
        count for per_iter in snapshot.action_counts.values() for count in per_iter.values()
    )
    plot_count = sum(1 for name in snapshot.plot_names if name.endswith(".png"))
    payload = {
        "job_id": job_id,
        "ts": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "status": snapshot.status,
        "current_iteration": snapshot.current_iteration,
        "agent_status": snapshot.agent_status,
        "changed": changed,
        "counts": {
            "hypotheses": snapshot.hypotheses[0],
            "findings": snapshot.findings[0],
            "literature": snapshot.literature[0],
            "iteration_summaries": snapshot.summaries[0],
            "visualizations": plot_count,
            "actions": total_actions,
        },
    }
    return f"event: knowledge_updated\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


async def _fetch_job_status(job_uuid: UUID, user_id: UUID) -> str | None:
    try:
        async with thread_safe_user_session(user_id) as poll_session:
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
    initial_snapshot: _LiveKnowledgeSnapshot | None = None
    if follow and initial_status not in _TERMINAL_JOB_STATUSES:
        initial_snapshot = await _read_live_snapshot(session, job_uuid, job_dir)

    async def event_generator() -> AsyncIterator[str]:
        cursor = start_seq
        current_status = initial_status
        last_snapshot = initial_snapshot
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
                snapshot = await _fetch_live_snapshot(job_uuid, user_id, job_dir)
                last_status_check = now
                if snapshot is not None:
                    if last_snapshot is not None:
                        changed = _diff_knowledge_snapshots(last_snapshot, snapshot)
                        if changed:
                            yield _format_knowledge_updated_sse(str(job_uuid), snapshot, changed)
                            last_activity = now
                    last_snapshot = snapshot
                    current_status = snapshot.status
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
        for entry_name in list_job_subdirs(job_dir, plugin_rel):
            if (
                _ROUND_DIR_RE.fullmatch(entry_name) is None
                and _ITER_DIR_RE.fullmatch(entry_name) is None
            ):
                continue
            result_rel = f"{plugin_rel}/{entry_name}/{STAGE_RESULT_FILENAME}"
            raw = read_job_file_text(job_dir, result_rel, max_size=MAX_ARTIFACT_FILE_SIZE_BYTES)
            if raw is None:
                continue
            try:
                stages.append(StageResult.model_validate_json(raw))
            except ValidationError as exc:
                logger.warning(
                    "Skipping invalid stage manifest %s/%s: %s", job_dir.name, result_rel, exc
                )
    stages.sort(key=lambda item: (item.revision_round, item.iteration or 0, item.plugin_name))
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
