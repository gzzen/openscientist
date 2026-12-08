"""Prompt construction for one-shot and staged peer review."""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any


def _resource(name: str) -> str:
    return (
        resources.files("openscientist.peer_review.resources")
        .joinpath(name)
        .read_text(encoding="utf-8")
    )


def build_review_prompt(
    research_question: str,
    *,
    job_dir: Path,
    final_report_markdown: str,
    job_context: str = "",
) -> str:
    """Build the self-contained prompt for an independent one-shot review."""
    context = job_context.strip() or "No structured job context was available."
    instructions = _resource("reviewer.md")
    return f"""A completed OpenScientist analysis is ready for independent scientific review.

Research question:
{research_question}

Working directory:
{job_dir.resolve()}

Inspect the final report and supporting artifacts. Do not modify hypotheses, findings,
consensus, iteration summaries, job metadata, or the final report. Return only the Markdown review;
the application saves it as `reviewer_report.md`.

## Structured Job Context

{context}

## Final Report To Review

<final_report_markdown>
{final_report_markdown}
</final_report_markdown>

{instructions}
"""


def build_stage_prompt(
    stage: str,
    *,
    task: str,
    context: str,
    inputs: list[str],
    target: str,
) -> str:
    contract = _resource("stage_contract.md")
    stage_contract = _resource(f"{stage}.md")
    input_lines = "\n".join(f"- `{path}`" for path in inputs) or "- None"
    return f"""{stage_contract}

## Task

{task}

## Allowed Inputs

{input_lines}

## Artifact Contract

Write only `{target}`. Do not modify another artifact.

{contract}

## Review Context

{context}
"""


def build_revision_prompt(
    *,
    iteration: int,
    max_iterations: int,
    session_facts: dict[str, Any],
    context: str,
) -> str:
    import json

    return f"""Revision turn R{iteration} of {max_iterations}.

{_resource("revision.md")}

## Open Issues And Stable IDs

```json
{json.dumps(session_facts, indent=2, sort_keys=True)}
```

## Current Analysis Context

{context}

Return a short Markdown summary of the changes and evidence checks completed this turn.
"""


def build_summary_narrative_prompt(facts: str) -> str:
    return f"""{_resource("narrative.md")}

## Deterministic Review Facts

{facts}
"""
