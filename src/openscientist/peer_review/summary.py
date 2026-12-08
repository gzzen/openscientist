"""Deterministic review-change accounting and the final review summary."""

from __future__ import annotations

import html
import json
import logging
import re
from pathlib import Path
from typing import Any

from openscientist.agent.base import AbstractAgent, IterationResult
from openscientist.knowledge_state import KnowledgeState
from openscientist.peer_review.artifacts import (
    REVIEW_SUMMARY,
    load_session,
    transcript_artifact,
    write_artifact,
)
from openscientist.peer_review.models import (
    IssueStatus,
    PeerReviewSession,
    ReviewPhaseName,
)
from openscientist.peer_review.orchestrator import (
    PeerReviewRunError,
    _check_budget,
    _review_agent,
    _run_turn,
)
from openscientist.peer_review.prompts import build_summary_narrative_prompt
from openscientist.peer_review.session import review_stage_coverage
from openscientist.transcript import save_transcript

logger = logging.getLogger(__name__)

_HYPOTHESIS_ID = re.compile(r"\bH\d{3,}\b")
_PM_ID = re.compile(r"\bPMID\s*[:#]?\s*(\d{7,9})\b", re.IGNORECASE)
_HTML_TAG = re.compile(r"<[^>]+>")


def _table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_No changes._\n"
    escaped = [[cell.replace("|", "\\|").replace("\n", " ") for cell in row] for row in rows]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(row) + " |" for row in escaped),
    ]
    return "\n".join(lines) + "\n"


def change_tables(session: PeerReviewSession, ks: KnowledgeState) -> tuple[str, str]:
    """Return deterministic hypothesis and finding change tables."""
    baseline_hypotheses = {item["id"]: item for item in session.baseline.hypotheses}
    current_hypotheses = {item["id"]: item for item in ks.data.get("hypotheses", [])}
    hypothesis_rows: list[list[str]] = []
    for hypothesis_id in sorted(baseline_hypotheses.keys() & current_hypotheses.keys()):
        before = baseline_hypotheses[hypothesis_id]
        after = current_hypotheses[hypothesis_id]
        if before == after:
            continue
        hypothesis_rows.append(
            [
                hypothesis_id,
                str(before.get("status", "")),
                str(after.get("status", "")),
                str((before.get("result") or {}).get("summary", "")),
                str((after.get("result") or {}).get("summary", "")),
            ]
        )

    baseline_findings = {item["id"]: item for item in session.baseline.findings}
    current_findings = {item["id"]: item for item in ks.data.get("findings", [])}
    finding_rows: list[list[str]] = []
    for finding_id in sorted(baseline_findings.keys() & current_findings.keys()):
        before = baseline_findings[finding_id]
        after = current_findings[finding_id]
        if before == after:
            continue
        finding_rows.append(
            [
                finding_id,
                str(before.get("title", "")),
                str(before.get("evidence", "")),
                str(after.get("evidence", "")),
                str(after.get("biological_interpretation", "")),
            ]
        )
    for finding_id in sorted(current_findings.keys() - baseline_findings.keys()):
        finding = current_findings[finding_id]
        finding_rows.append(
            [
                finding_id,
                str(finding.get("title", "")),
                "not present",
                str(finding.get("evidence", "")),
                str(finding.get("biological_interpretation", "")),
            ]
        )

    hypotheses = "## Hypothesis Changes\n\n" + _table(
        ["ID", "Before status", "After status", "Before result", "After result"],
        hypothesis_rows,
    )
    findings = "## Finding Changes\n\n" + _table(
        ["ID", "Title", "Before evidence", "After evidence", "Interpretation"],
        finding_rows,
    )
    return hypotheses, findings


def validate_narrative(
    narrative: str, *, allowed_hypothesis_ids: set[str], allowed_pmids: set[str]
) -> str:
    """Strip active HTML and refuse IDs or citations absent from the facts."""
    cleaned = _HTML_TAG.sub("", narrative).strip()
    unknown_hypotheses = set(_HYPOTHESIS_ID.findall(cleaned)) - allowed_hypothesis_ids
    unknown_pmids = set(_PM_ID.findall(cleaned)) - allowed_pmids
    if unknown_hypotheses:
        raise PeerReviewRunError(
            ReviewPhaseName.REVIEW,
            f"review summary introduced unknown hypothesis IDs: {sorted(unknown_hypotheses)}",
        )
    if unknown_pmids:
        raise ValueError(f"review summary introduced unknown citations: {sorted(unknown_pmids)}")
    return cleaned


def _facts(session: PeerReviewSession, ks: KnowledgeState) -> dict[str, Any]:
    return {
        "decision": session.decision.value if session.decision else None,
        "confidence": session.confidence,
        "hypotheses": ks.data.get("hypotheses", []),
        "findings": ks.data.get("findings", []),
        "issues": [issue.model_dump(mode="json") for issue in session.issues],
        "revision_progress": session.revision_progress.model_dump(mode="json"),
        "stages": review_stage_coverage(session),
        "completed_artifacts": session.completed_artifacts,
    }


async def _narrative(
    *,
    job_dir: Path,
    runtime: dict[str, Any],
    facts: dict[str, Any],
) -> str:
    agent: AbstractAgent[Any] | None = None
    try:
        await _check_budget(runtime["job_id"])
        agent = _review_agent(
            "Write one constrained review-change narrative. Add no new evidence.",
            job_dir,
            "review",
        )
        compact_facts = json.dumps(facts, indent=2, sort_keys=True)
        result: IterationResult = await _run_turn(
            agent, lambda _limit: build_summary_narrative_prompt(compact_facts)
        )
        if not result.success or not result.output.strip():
            raise ValueError(result.error or "summary narrative was empty")
        transcript = transcript_artifact("review-summary-narrative")
        save_transcript(job_dir / transcript, result.transcript)
        allowed_hypotheses = {
            str(item.get("id")) for item in [*session_items(facts, "hypotheses")] if item.get("id")
        }
        allowed_pmids = {
            str(item.get("pmid")) for item in ks_literature_from_facts(facts) if item.get("pmid")
        }
        for finding in session_items(facts, "findings"):
            for citation in finding.get("citations", []):
                if citation.get("pmid"):
                    allowed_pmids.add(str(citation["pmid"]))
        return validate_narrative(
            result.output,
            allowed_hypothesis_ids=allowed_hypotheses,
            allowed_pmids=allowed_pmids,
        )
    except Exception as exc:
        logger.warning("Review summary narrative omitted: %s", exc)
        return (
            "Review changes are reported in the deterministic tables below. "
            "The optional narrative could not be produced within the review constraints."
        )
    finally:
        if agent is not None:
            await agent.shutdown()


def session_items(facts: dict[str, Any], key: str) -> list[dict[str, Any]]:
    raw = facts.get(key, [])
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def ks_literature_from_facts(facts: dict[str, Any]) -> list[dict[str, Any]]:
    raw = facts.get("literature", [])
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _unresolved_table(session: PeerReviewSession) -> str:
    rows = [
        [
            issue.id,
            issue.severity.value,
            issue.criterion,
            issue.evidence,
            issue.status.value,
            issue.resolution,
        ]
        for issue in session.issues
        if issue.status in (IssueStatus.OPEN, IssueStatus.UNRESOLVED)
    ]
    return _table(
        ["Issue", "Severity", "Criterion", "Evidence", "Status", "Resolution"],
        rows,
    )


def _stage_table(session: PeerReviewSession) -> str:
    rows = []
    for phase, facts in review_stage_coverage(session).items():
        detail = facts["notes"]
        if facts["rounds_completed"]:
            detail = f"{detail}; rounds={facts['rounds_completed']}"
        if facts["criteria_progress"]:
            detail = f"{detail}; criteria={len(facts['criteria_progress'])}"
        rows.append([phase, facts["status"], detail, facts["skip_reason"]])
    return _table(["Stage", "Status", "Notes", "Gap"], rows)


async def generate_review_summary(*, job_dir: Path, runtime: dict[str, Any]) -> Path:
    """Write the public-safe review summary and return its path."""
    session = load_session(job_dir)
    ks = await KnowledgeState.load_from_database(runtime["job_id"])
    facts = _facts(session, ks)
    facts["literature"] = ks.data.get("literature", [])
    narrative = await _narrative(job_dir=job_dir, runtime=runtime, facts=facts)
    hypothesis_table, finding_table = change_tables(session, ks)
    decision = session.decision.value.replace("_", " ") if session.decision else "not recorded"
    provenance = "\n".join(f"- `{path}`" for path in session.completed_artifacts)
    content = f"""# Peer Review Summary

## Decision

**{decision.title()}**, confidence {session.confidence or "not recorded"}/5.

## Review Narrative

{narrative}

{hypothesis_table}
{finding_table}
## Unresolved Review Concerns

{_unresolved_table(session)}
## Stage Coverage

{_stage_table(session)}
## Revision Progress

- Revisions completed: {session.revision_progress.revisions_completed}
- Stable stop: {"yes" if session.revision_progress.stable_stop else "no"}
- Revision limit reached: {"yes" if session.revision_progress.exhausted else "no"}

## Provenance

{provenance or "- No review artifacts were recorded."}
"""
    write_artifact(job_dir, REVIEW_SUMMARY, html.unescape(content))
    return job_dir / REVIEW_SUMMARY
