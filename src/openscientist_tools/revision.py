"""Tools available only to the revision role."""

from __future__ import annotations

from datetime import UTC, datetime

from openscientist.knowledge_state import KnowledgeState
from openscientist.peer_review.artifacts import load_session
from openscientist.peer_review.models import IssueStatus
from openscientist.peer_review.session import replace_issue
from openscientist_tools.server import mcp
from openscientist_tools.state import STATE


@mcp.tool()
async def record_review_issue_finding(
    issue_id: str,
    title: str,
    evidence: str,
    interpretation: str = "",
    citations: list[dict[str, str]] | None = None,
) -> str:
    """Record one review concern that has no defensible hypothesis mapping."""
    try:
        session = load_session(STATE.job_dir)
    except RuntimeError as exc:
        return f"❌ {exc}"
    if not any(issue.id == issue_id for issue in session.issues):
        return f"❌ Review issue {issue_id} is not in the session"
    ks = await KnowledgeState.load_from_database(STATE.job_id)
    finding_id = ks.record_review_issue(
        issue_id=issue_id,
        title=title,
        evidence=evidence,
        interpretation=interpretation,
        citations=citations,
    )
    ks.log_analysis(
        action="record_review_issue",
        review_issue_id=issue_id,
        finding_id=finding_id,
        title=title,
    )
    await ks.save_to_database(STATE.job_id)
    return f"✅ Review issue {issue_id} recorded as {finding_id}"


@mcp.tool()
async def close_review_issue(
    issue_id: str,
    status: str,
    resolution: str,
) -> str:
    """Close an issue as resolved, unresolved, or not_applicable."""
    try:
        issue_status = IssueStatus(status.strip().lower().replace("-", "_"))
    except ValueError:
        return "❌ status must be resolved, unresolved, or not_applicable"
    if issue_status is IssueStatus.OPEN:
        return "❌ status must be resolved, unresolved, or not_applicable"
    try:
        session = load_session(STATE.job_dir)
    except RuntimeError as exc:
        return f"❌ {exc}"
    issue = next((item for item in session.issues if item.id == issue_id), None)
    if issue is None:
        return f"❌ Review issue {issue_id} is not in the session"
    issue.status = issue_status
    issue.resolution = resolution
    issue.resolved_at = datetime.now(UTC)
    replace_issue(STATE.job_dir, session, issue)

    ks = await KnowledgeState.load_from_database(STATE.job_id)
    ks.set_review_issue_status(issue_id, issue_status.value, resolution=resolution)
    ks.log_analysis(
        action="close_review_issue",
        review_issue_id=issue_id,
        status=issue_status.value,
        resolution=resolution,
    )
    await ks.save_to_database(STATE.job_id)
    return f"✅ Review issue {issue_id} marked {issue_status.value}"
