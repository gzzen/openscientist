"""Structured final-review submission for the read-only review role."""

from __future__ import annotations

from pydantic import ValidationError

from openscientist.job_files import job_file_exists
from openscientist.knowledge_state import KnowledgeState
from openscientist.peer_review.artifacts import (
    legal_artifact_paths,
    load_session,
)
from openscientist.peer_review.models import ReviewResult
from openscientist.peer_review.session import apply_review_result
from openscientist_tools.server import mcp
from openscientist_tools.state import STATE


@mcp.tool()
async def submit_review_result(result: dict[str, object]) -> str:
    """Submit the final decision, confidence, criteria coverage and review issues."""
    try:
        parsed = ReviewResult.model_validate(result)
        session = load_session(STATE.job_dir)
        ks = await KnowledgeState.load_from_database(STATE.job_id)
    except (ValidationError, ValueError, RuntimeError) as exc:
        return f"❌ Invalid review result: {exc}"

    criterion_slugs = {criterion.slug for criterion in session.qa_criteria}
    missing = criterion_slugs - set(parsed.criteria_coverage)
    unknown = set(parsed.criteria_coverage) - criterion_slugs
    if missing or unknown:
        return (
            "❌ Criteria coverage must name every session criterion exactly once "
            f"(missing={sorted(missing)}, unknown={sorted(unknown)})"
        )

    artifact_paths = legal_artifact_paths(session)
    hypothesis_ids = {
        str(item.get("id"))
        for item in [*session.baseline.hypotheses, *ks.data.get("hypotheses", [])]
        if item.get("id")
    }
    finding_ids = {
        str(item.get("id"))
        for item in [*session.baseline.findings, *ks.data.get("findings", [])]
        if item.get("id")
    }
    for issue in parsed.issues:
        source = issue.source_artifact.removeprefix("/")
        if source not in artifact_paths or not job_file_exists(STATE.job_dir, source):
            return f"❌ Issue {issue.id} names an unknown or missing source artifact: {source}"
        if issue.criterion not in criterion_slugs:
            return f"❌ Issue {issue.id} names an unknown criterion: {issue.criterion}"
        if issue.hypothesis_id and issue.hypothesis_id not in hypothesis_ids:
            return f"❌ Issue {issue.id} names an unknown hypothesis: {issue.hypothesis_id}"
        if issue.finding_id and issue.finding_id not in finding_ids:
            return f"❌ Issue {issue.id} names an unknown finding: {issue.finding_id}"

    apply_review_result(STATE.job_dir, session, parsed)
    return (
        f"✅ Review result recorded: decision={parsed.decision.value}, "
        f"confidence={parsed.confidence}, issues={len(parsed.issues)}"
    )
