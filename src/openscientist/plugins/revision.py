"""Targeted revision prompt builder for post-report plugin review rounds."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from openscientist.plugins.contracts import ArtifactRef, StageResult
from openscientist.prompts.common import namespace_tool_mentions


def collect_target_hypotheses(revisions: Sequence[StageResult]) -> list[str]:
    """Return deduplicated target hypothesis IDs across revision requests in order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for result in revisions:
        for hyp in result.target_hypotheses:
            cleaned = hyp.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                ordered.append(cleaned)
    return ordered


def collect_review_artifacts(revisions: Sequence[StageResult]) -> list[ArtifactRef]:
    """Return deduplicated ``markdown_review`` artifacts across revision requests."""
    seen: set[str] = set()
    ordered: list[ArtifactRef] = []
    for result in revisions:
        for artifact in result.artifacts:
            if artifact.kind == "markdown_review" and artifact.path not in seen:
                seen.add(artifact.path)
                ordered.append(artifact)
    return ordered


def build_revision_prompt(
    revisions: Sequence[StageResult],
    workspace_dir: Path,
    *,
    revision_round: int,
    revision_iteration: int = 1,
    max_revision_iterations: int = 3,
    research_question: str = "",
    ks_summary: str = "",
    description: str | None = None,
    tool_prefix: str = "",
) -> str:
    """Build a targeted revision turn prompt pointing the agent to review artifacts."""
    target_hypotheses = collect_target_hypotheses(revisions)
    review_artifacts = collect_review_artifacts(revisions)

    sections: list[str] = [
        f"# Revision Round {revision_round} — Iteration {revision_iteration} of {max_revision_iterations}"
    ]

    if research_question:
        sections.append(f"## Research Question\n{research_question}")

    if description:
        sections.append(f"## Additional Job Context\n{description}")

    summary_lines: list[str] = []
    for result in revisions:
        label = result.plugin_name or "reviewer"
        summary = result.summary.strip() or "Revision requested."
        summary_lines.append(f"- **{label}**: {summary}")
    if summary_lines:
        sections.append("## Review Summary\n" + "\n".join(summary_lines))

    if target_hypotheses:
        sections.append(
            "## Flagged Hypotheses\n" + ", ".join(f"`{hyp}`" for hyp in target_hypotheses)
        )

    if review_artifacts:
        artifact_lines: list[str] = []
        for artifact in review_artifacts:
            resolved = workspace_dir / artifact.path
            label = f" ({artifact.label})" if artifact.label else ""
            artifact_lines.append(f"- `{artifact.path}`{label} (`{resolved}`)")
        sections.append("## Review Files (Read First)\n" + "\n".join(artifact_lines))

    if ks_summary:
        sections.append(f"## Current Knowledge State\n{ks_summary}")

    instructions = namespace_tool_mentions(
        """## Revision Instructions
1. Read every review file listed above first before taking action.
2. Re-investigate **only** the flagged hypotheses, claims, or methodological gaps using `execute_code` and/or `search_pubmed`.
3. Preserve unflagged hypotheses and verified findings in the knowledge state; update or add findings with `update_knowledge_state` (and update hypotheses if applicable).
4. Finish this turn with `save_iteration_summary` (1-2 sentences).
5. Do **not** rewrite `final_report.md` during this revision turn — the orchestrator will recompile the report after your revision iterations complete.""",
        tool_prefix,
    )
    sections.append(instructions)

    return "\n\n".join(sections) + "\n"
