"""Read-only REST endpoints for a job's structured KnowledgeState, visualizations, and actions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from openscientist.api.auth import get_current_user_from_api_key
from openscientist.api.endpoints.jobs import _get_jobs_dir, get_job_by_id
from openscientist.artifact_packager import MAX_ARTIFACT_FILE_SIZE_BYTES
from openscientist.database.models import User
from openscientist.database.session import get_session
from openscientist.job_files import list_job_files, read_job_file_text
from openscientist.knowledge_state import KnowledgeState
from openscientist.knowledge_state_db import analysis_log_action_counts, load_job_analysis_log

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/jobs", tags=["Jobs"])

CURRENT_USER_DEP = Depends(get_current_user_from_api_key)
SESSION_DEP = Depends(get_session)

_KNOWN_ACTION_KEYS: frozenset[str] = frozenset(
    {
        "iteration",
        "action",
        "timestamp",
        "description",
        "success",
        "execution_time",
        "code",
        "query",
        "results_count",
        "plots",
        "output",
    }
)


class IterationSummaryItem(BaseModel):
    """Agent-generated summary for one discovery iteration."""

    iteration: int
    strapline: str = ""
    summary: str = ""
    created_at: str | None = None


class HypothesisItem(BaseModel):
    """Hypothesis tracked in KnowledgeState."""

    id: str
    iteration_proposed: int
    statement: str
    status: str
    proposed_by: str = "agent"
    tested_at_iteration: int | None = None
    test_code: str | None = None
    result: Any = None
    spawned_hypotheses: list[str] = Field(default_factory=list)


class CitationItem(BaseModel):
    """Literature citation snippet attached to a finding."""

    model_config = ConfigDict(extra="allow")

    pmid: str = ""
    snippet: str = ""
    explanation: str | None = None
    validation_status: str | None = None


class FindingItem(BaseModel):
    """Confirmed scientific finding in KnowledgeState."""

    id: str
    iteration_discovered: int
    title: str
    evidence: str = ""
    supporting_hypotheses: list[str] = Field(default_factory=list)
    literature_support: list[str] = Field(default_factory=list)
    plots: list[str] = Field(default_factory=list)
    biological_interpretation: str = ""
    citations: list[CitationItem] = Field(default_factory=list)


class LiteratureItem(BaseModel):
    """Literature paper retrieved during discovery."""

    id: str
    pmid: str = ""
    title: str
    abstract: str | None = None
    relevance_to: list[str] = Field(default_factory=list)
    retrieved_at_iteration: int | None = None
    search_query: str | None = None


class LiteratureSearchItem(BaseModel):
    """Recorded PubMed / literature search query from the analysis log."""

    iteration: int
    timestamp: str
    query: str = ""
    results_count: int = 0
    description: str = ""


class VisualizationItem(BaseModel):
    """Plot file generated under ``provenance/`` with its sidecar metadata."""

    filename: str
    path: str
    title: str
    iteration: int | None = None
    description: str = ""
    code: str | None = None
    artifact_url: str


class FeedbackItem(BaseModel):
    """Scientist feedback submitted between iterations."""

    after_iteration: int
    text: str
    submitted_at: str | None = None


class AnalysisActionItem(BaseModel):
    """One recorded action from the job's analysis log."""

    iteration: int
    action: str
    timestamp: str
    description: str = ""
    success: bool = True
    execution_time: float | None = None
    code: str | None = None
    query: str | None = None
    results_count: int | None = None
    plots: list[str] = Field(default_factory=list)
    output: str | None = None
    output_truncated: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)


class JobKnowledgeResponse(BaseModel):
    """Structured discovery state backing the vanilla job detail UI."""

    job_id: str
    status: str
    current_iteration: int
    max_iterations: int
    agent_status: str | None = None
    agent_status_updated_at: str | None = None
    consensus_answer: str | None = None
    data_summary: dict[str, Any] = Field(default_factory=dict)
    iteration_summaries: list[IterationSummaryItem] = Field(default_factory=list)
    hypotheses: list[HypothesisItem] = Field(default_factory=list)
    findings: list[FindingItem] = Field(default_factory=list)
    literature: list[LiteratureItem] = Field(default_factory=list)
    literature_searches: list[LiteratureSearchItem] = Field(default_factory=list)
    visualizations: list[VisualizationItem] = Field(default_factory=list)
    feedback_history: list[FeedbackItem] = Field(default_factory=list)
    action_counts: dict[int, dict[str, int]] = Field(default_factory=dict)
    actions: list[AnalysisActionItem] | None = None


class JobActionsResponse(BaseModel):
    """Paginated analysis log actions for a job."""

    job_id: str
    total: int = Field(ge=0)
    offset: int = Field(ge=0)
    limit: int = Field(ge=1)
    actions: list[AnalysisActionItem] = Field(default_factory=list)


def _to_action_item(entry: dict[str, Any], *, output_chars: int) -> AnalysisActionItem:
    raw_output = entry.get("output")
    output: str | None = None
    output_truncated = False
    if isinstance(raw_output, str) and output_chars > 0:
        if len(raw_output) > output_chars:
            output = raw_output[:output_chars]
            output_truncated = True
        else:
            output = raw_output

    raw_plots = entry.get("plots")
    plots = [str(p) for p in raw_plots] if isinstance(raw_plots, list) else []

    raw_results_count = entry.get("results_count")
    results_count = (
        int(raw_results_count)
        if isinstance(raw_results_count, int) and not isinstance(raw_results_count, bool)
        else None
    )

    raw_exec_time = entry.get("execution_time")
    execution_time = (
        float(raw_exec_time)
        if isinstance(raw_exec_time, (int, float)) and not isinstance(raw_exec_time, bool)
        else None
    )

    extra = {k: v for k, v in entry.items() if k not in _KNOWN_ACTION_KEYS}

    return AnalysisActionItem(
        iteration=int(entry["iteration"]),
        action=str(entry["action"]),
        timestamp=str(entry["timestamp"]),
        description=str(entry.get("description") or ""),
        success=bool(entry.get("success", True)),
        execution_time=execution_time,
        code=str(entry["code"]) if isinstance(entry.get("code"), str) else None,
        query=str(entry["query"]) if isinstance(entry.get("query"), str) else None,
        results_count=results_count,
        plots=plots,
        output=output,
        output_truncated=output_truncated,
        extra=extra,
    )


def _collect_visualizations(
    job_id: str,
    job_dir: Path,
    *,
    iteration: int | None = None,
) -> list[VisualizationItem]:
    visualizations: list[VisualizationItem] = []
    for name in list_job_files(job_dir, "provenance"):
        if not name.endswith(".png"):
            continue
        metadata_name = Path(name).with_suffix(".json").name
        metadata_text = read_job_file_text(
            job_dir,
            f"provenance/{metadata_name}",
            max_size=MAX_ARTIFACT_FILE_SIZE_BYTES,
        )
        metadata: dict[str, Any] = {}
        if metadata_text is not None:
            try:
                parsed = json.loads(metadata_text)
                if isinstance(parsed, dict):
                    metadata = parsed
            except json.JSONDecodeError:
                pass

        raw_iter = metadata.get("iteration")
        plot_iteration = (
            raw_iter if isinstance(raw_iter, int) and not isinstance(raw_iter, bool) else None
        )
        if iteration is not None and plot_iteration != iteration:
            continue

        raw_desc = metadata.get("description")
        description = str(raw_desc) if isinstance(raw_desc, str) else ""
        raw_code = metadata.get("code")
        code = str(raw_code) if isinstance(raw_code, str) else None

        visualizations.append(
            VisualizationItem(
                filename=name,
                path=f"provenance/{name}",
                title=Path(name).stem.replace("_", " ").title(),
                iteration=plot_iteration,
                description=description,
                code=code,
                artifact_url=f"/api/v1/jobs/{job_id}/artifacts/provenance/{quote(name)}",
            )
        )

    visualizations.sort(
        key=lambda item: (item.iteration is None, item.iteration or 0, item.filename)
    )
    return visualizations


@router.get("/{job_id}/knowledge", response_model=JobKnowledgeResponse)
async def get_job_knowledge(
    job_id: str,
    iteration: int | None = Query(
        None,
        ge=1,
        description="Optional iteration number to filter summaries, hypotheses, findings, literature, visualizations, and actions",
    ),
    include_actions: bool = Query(
        False,
        description="Include analysis log actions directly in the response (bounded by actions_limit)",
    ),
    actions_limit: int = Query(
        200,
        ge=1,
        le=500,
        description="Maximum number of actions to embed when include_actions=true",
    ),
    output_chars: int = Query(
        2000,
        ge=0,
        le=50_000,
        description="Maximum characters per action output when include_actions=true (0 omits output)",
    ),
    user: User = CURRENT_USER_DEP,
    session: AsyncSession = SESSION_DEP,
) -> JobKnowledgeResponse:
    """Return structured discovery state (summaries, hypotheses, findings, literature, plots, action counts)."""
    job = await get_job_by_id(job_id, user, session)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or access denied",
        )

    ks = await KnowledgeState.load_from_database(str(job.id), session)
    ks_data = ks.to_dict()
    all_counts = await analysis_log_action_counts(session, job.id)
    search_rows, _ = await load_job_analysis_log(
        session,
        job.id,
        output_chars=0,
        iteration=iteration,
        action_type="search_pubmed",
    )

    summaries = [
        IterationSummaryItem.model_validate(item)
        for item in ks_data.get("iteration_summaries", [])
        if iteration is None or item.get("iteration") == iteration
    ]
    hypotheses = [
        HypothesisItem.model_validate(item)
        for item in ks_data.get("hypotheses", [])
        if iteration is None
        or item.get("iteration_proposed") == iteration
        or item.get("tested_at_iteration") == iteration
    ]
    findings = [
        FindingItem.model_validate(item)
        for item in ks_data.get("findings", [])
        if iteration is None or item.get("iteration_discovered") == iteration
    ]
    literature = [
        LiteratureItem.model_validate(item)
        for item in ks_data.get("literature", [])
        if iteration is None or item.get("retrieved_at_iteration") == iteration
    ]
    literature_searches = [
        LiteratureSearchItem(
            iteration=int(row["iteration"]),
            timestamp=str(row["timestamp"]),
            query=str(row.get("query") or ""),
            results_count=(
                int(row["results_count"])
                if isinstance(row.get("results_count"), int)
                and not isinstance(row.get("results_count"), bool)
                else 0
            ),
            description=str(row.get("description") or ""),
        )
        for row in search_rows
    ]
    feedback_history = [
        FeedbackItem.model_validate(item)
        for item in ks_data.get("feedback_history", [])
        if iteration is None or item.get("after_iteration") == iteration
    ]

    if iteration is not None:
        action_counts = {iteration: all_counts[iteration]} if iteration in all_counts else {}
    else:
        action_counts = all_counts

    actions: list[AnalysisActionItem] | None = None
    if include_actions:
        raw_actions, _ = await load_job_analysis_log(
            session,
            job.id,
            output_chars=output_chars,
            iteration=iteration,
            offset=0,
            limit=actions_limit,
        )
        actions = [_to_action_item(entry, output_chars=output_chars) for entry in raw_actions]

    job_dir = _get_jobs_dir() / str(job.id)
    visualizations = _collect_visualizations(str(job.id), job_dir, iteration=iteration)

    return JobKnowledgeResponse(
        job_id=str(job.id),
        status=job.status,
        current_iteration=job.current_iteration,
        max_iterations=job.max_iterations,
        agent_status=ks_data.get("agent_status"),
        agent_status_updated_at=ks_data.get("agent_status_updated_at"),
        consensus_answer=ks_data.get("consensus_answer"),
        data_summary=ks_data.get("data_summary") or {},
        iteration_summaries=summaries,
        hypotheses=hypotheses,
        findings=findings,
        literature=literature,
        literature_searches=literature_searches,
        visualizations=visualizations,
        feedback_history=feedback_history,
        action_counts=action_counts,
        actions=actions,
    )


@router.get("/{job_id}/actions", response_model=JobActionsResponse)
async def get_job_actions(
    job_id: str,
    iteration: int | None = Query(None, ge=1, description="Filter actions to a specific iteration"),
    action_type: str | None = Query(
        None,
        description="Filter by action type (e.g. 'execute_code', 'search_pubmed', 'add_hypothesis')",
    ),
    offset: int = Query(0, ge=0, description="Number of matching actions to skip"),
    limit: int = Query(50, ge=1, le=200, description="Maximum number of actions to return"),
    output_chars: int = Query(
        2000,
        ge=0,
        le=50_000,
        description="Maximum characters of action output to return (0 omits output)",
    ),
    user: User = CURRENT_USER_DEP,
    session: AsyncSession = SESSION_DEP,
) -> JobActionsResponse:
    """Return paginated, filterable analysis log actions for a job.

    PostgreSQL RLS automatically withholds raw ``output`` (returning ``null``) for
    viewers who only have public read access to the job.
    """
    job = await get_job_by_id(job_id, user, session)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or access denied",
        )

    raw_actions, total = await load_job_analysis_log(
        session,
        job.id,
        output_chars=output_chars,
        iteration=iteration,
        action_type=action_type,
        offset=offset,
        limit=limit,
    )
    items = [_to_action_item(entry, output_chars=output_chars) for entry in raw_actions]

    return JobActionsResponse(
        job_id=str(job.id),
        total=total,
        offset=offset,
        limit=limit,
        actions=items,
    )
