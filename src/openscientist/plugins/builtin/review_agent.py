"""Built-in independent Review Agent lifecycle plugin.

Evaluates the compiled report, KnowledgeState, and optional execution logs via
an independent LLM call, writes human- and agent-readable Markdown critiques
into ``stages/review_agent/round_{k}/``, and returns a structured ``StageResult``
so the orchestrator routes deterministically without parsing prose.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from openscientist.artifact_packager import ITERATION_LOG_FILE
from openscientist.plugins.builtin._llm_client import (
    ApiFormat,
    ReasoningEffort,
    ResolvedEndpoint,
    call_llm,
    extract_response_text,
    iter_json_candidates,
    resolve_llm_endpoint,
)
from openscientist.plugins.contracts import (
    ArtifactRef,
    HookName,
    JobContext,
    PluginConfigError,
    StageResult,
)
from openscientist.plugins.workspace import WorkspaceLayout, _atomic_write_bytes

logger = logging.getLogger(__name__)

RubricLevel = Literal["strict", "standard"]
ReviewEvaluator = Callable[[str, str], Awaitable[str]]

_SAFE_STEM_RE = re.compile(r"[^a-z0-9_-]+")
_ResolvedEndpoint = ResolvedEndpoint
_iter_json_candidates = iter_json_candidates
_extract_response_text = extract_response_text


class ReviewAgentConfig(BaseModel):
    """Configuration schema for ``[plugins.config]`` of ``review_agent``."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    rubric: RubricLevel = "strict"
    custom_rubric: str | None = None
    include_execution_logs: bool = True
    max_report_chars: int = Field(default=40_000, ge=1000)
    max_knowledge_chars: int = Field(default=20_000, ge=1000)
    max_log_chars: int = Field(default=12_000, ge=500)
    temperature: float | None = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=16_384, ge=256)
    reasoning_effort: ReasoningEffort | None = None
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    api_format: ApiFormat = "auto"
    base_url: str | None = None
    api_key_env: str | None = None


class ReviewDocument(BaseModel):
    """One Markdown critique file produced by the reviewer."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1)
    title: str = Field(min_length=1)
    content_markdown: str = Field(min_length=1)
    hypothesis_ids: list[str] = Field(default_factory=list)


class ReviewVerdict(BaseModel):
    """Split prose + structured verdict JSON contract returned by the reviewer LLM."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["pass", "revise"]
    summary: str = Field(min_length=1)
    target_hypotheses: list[str] = Field(default_factory=list)
    major_issues: list[str] = Field(default_factory=list)
    minor_issues: list[str] = Field(default_factory=list)
    reviews: list[ReviewDocument] = Field(default_factory=list)


@dataclass(frozen=True)
class _ReviewInputs:
    report_text: str
    knowledge_summary: str
    execution_log_excerpt: str
    prior_round_summary: str


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    kept = text[: max(0, limit - 48)].rstrip()
    return f"{kept}\n\n[truncated; original length {len(text)} chars]"


def _read_regular_text(path: Path) -> str:
    if path.is_symlink():
        raise ValueError(f"refusing to read symlinked file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"required file not found: {path}")
    return path.read_text(encoding="utf-8")


def _format_knowledge_state(ks_data: Mapping[str, Any], *, max_chars: int) -> str:
    parts: list[str] = []

    consensus = ks_data.get("consensus_answer")
    if isinstance(consensus, str) and consensus.strip():
        parts.append(f"### Consensus Answer\n{consensus.strip()}")

    hypotheses = ks_data.get("hypotheses")
    if isinstance(hypotheses, list) and hypotheses:
        lines = ["### Hypotheses"]
        for hyp in hypotheses:
            if not isinstance(hyp, Mapping):
                continue
            hyp_id = hyp.get("id", "?")
            status = hyp.get("status", "unknown")
            statement = str(hyp.get("statement", "")).strip()
            result = hyp.get("result")
            line = f"- **{hyp_id}** [{status}]: {statement}"
            if result:
                line += f" | Result: {str(result).strip()}"
            lines.append(line)
        parts.append("\n".join(lines))

    findings = ks_data.get("findings")
    if isinstance(findings, list) and findings:
        lines = ["### Findings"]
        for finding in findings:
            if not isinstance(finding, Mapping):
                continue
            fid = finding.get("id", "?")
            title = str(finding.get("title", "")).strip()
            evidence = str(finding.get("evidence", "")).strip()
            sup = finding.get("supporting_hypotheses") or []
            citations = finding.get("citations") or []
            citation_notes: list[str] = []
            if isinstance(citations, list):
                for cit in citations:
                    if isinstance(cit, Mapping):
                        pmid = cit.get("pmid", "?")
                        vstatus = cit.get("validation_status", "unchecked")
                        citation_notes.append(f"PMID:{pmid} ({vstatus})")
            line = f"- **{fid}**: {title}\n  Evidence: {evidence}"
            if sup:
                line += f"\n  Supporting hypotheses: {sup}"
            if citation_notes:
                line += f"\n  Citations: {', '.join(citation_notes)}"
            lines.append(line)
        parts.append("\n".join(lines))

    literature = ks_data.get("literature")
    if isinstance(literature, list) and literature:
        lines = [f"### Literature ({len(literature)} references)"]
        for lit in literature[:15]:
            if not isinstance(lit, Mapping):
                continue
            lid = lit.get("id", "?")
            pmid = lit.get("pmid", "?")
            title = str(lit.get("title", "")).strip()
            lines.append(f"- **{lid}** (PMID:{pmid}): {title}")
        parts.append("\n".join(lines))

    return _truncate_text("\n\n".join(parts), max_chars) if parts else ""


def _format_analysis_and_iteration_logs(
    ks_data: Mapping[str, Any] | None,
    workspace_dir: Path,
    *,
    max_chars: int,
) -> str:
    sections: list[str] = []

    if ks_data is not None:
        analysis_log = ks_data.get("analysis_log")
        if isinstance(analysis_log, list) and analysis_log:
            entries: list[str] = ["### Recorded Analysis Log"]
            for idx, item in enumerate(analysis_log[-10:], start=1):
                if isinstance(item, Mapping):
                    desc = str(item.get("description", item.get("summary", ""))).strip()
                    code = str(item.get("code", "")).strip()
                    output = str(item.get("output", item.get("result", ""))).strip()
                    block = f"#### Entry {idx}: {desc}" if desc else f"#### Entry {idx}"
                    if code:
                        block += f"\n```python\n{_truncate_text(code, 1200)}\n```"
                    if output:
                        block += f"\nOutput:\n{_truncate_text(output, 1000)}"
                    entries.append(block)
            if len(entries) > 1:
                sections.append("\n\n".join(entries))

    iter_log = workspace_dir / ITERATION_LOG_FILE
    if iter_log.is_symlink():
        raise ValueError(f"refusing to read symlinked execution log: {iter_log}")
    if iter_log.is_file():
        raw_log = iter_log.read_text(encoding="utf-8", errors="replace")
        if raw_log.strip():
            # Keep the tail of the iteration log so recent execution output is preserved.
            tail = raw_log[-max_chars:]
            if len(raw_log) > max_chars:
                tail = f"[earlier log lines omitted]\n{tail}"
            sections.append(f"### Execution Log Tail ({ITERATION_LOG_FILE})\n{tail}")

    return _truncate_text("\n\n".join(sections), max_chars) if sections else ""


def _load_prior_round_summary(
    layout: WorkspaceLayout, plugin_name: str, revision_round: int
) -> str:
    if revision_round <= 0:
        return ""
    prior_path = layout.stage_result_path(plugin_name, revision_round - 1)
    if prior_path.is_symlink() or not prior_path.is_file():
        return ""
    try:
        prior = StageResult.model_validate_json(prior_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        logger.warning("Could not read prior review result %s: %s", prior_path, exc)
        return ""

    lines = [
        f"Previous review (round {revision_round - 1}) returned status `{prior.status}`.",
        f"Summary: {prior.summary}",
    ]
    if prior.target_hypotheses:
        lines.append(f"Previously flagged hypotheses: {', '.join(prior.target_hypotheses)}")
    major = prior.metadata.get("major_issues")
    if isinstance(major, list) and major:
        lines.append("Previously flagged major issues:")
        lines.extend(f"- {item}" for item in major)
    return "\n".join(lines)


async def _load_knowledge_data(ctx: JobContext) -> dict[str, Any] | None:
    if ctx.knowledge_state_path is not None:
        raw = _read_regular_text(ctx.knowledge_state_path)
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(
                f"knowledge state file must contain a JSON object: {ctx.knowledge_state_path}"
            )
        return parsed

    try:
        from openscientist.knowledge_state import KnowledgeState

        ks = await KnowledgeState.load_from_database(ctx.job_id)
        return dict(ks.data)
    except Exception as exc:
        logger.warning(
            "ReviewAgent could not load KnowledgeState from database for job %s "
            "(continuing with report only): %s",
            ctx.job_id,
            exc,
        )
        return None


async def _gather_review_inputs(
    ctx: JobContext,
    config: ReviewAgentConfig,
    plugin_name: str,
) -> _ReviewInputs:
    report_text = _truncate_text(_read_regular_text(ctx.report_path), config.max_report_chars)
    ks_data = await _load_knowledge_data(ctx)
    knowledge_summary = (
        _format_knowledge_state(ks_data, max_chars=config.max_knowledge_chars)
        if ks_data is not None
        else ""
    )
    execution_log_excerpt = (
        _format_analysis_and_iteration_logs(
            ks_data,
            ctx.workspace_dir,
            max_chars=config.max_log_chars,
        )
        if config.include_execution_logs
        else ""
    )
    prior_round_summary = _load_prior_round_summary(
        WorkspaceLayout(ctx.workspace_dir),
        plugin_name,
        ctx.revision_round,
    )
    return _ReviewInputs(
        report_text=report_text,
        knowledge_summary=knowledge_summary,
        execution_log_excerpt=execution_log_excerpt,
        prior_round_summary=prior_round_summary,
    )


def _build_system_prompt(config: ReviewAgentConfig) -> str:
    strictness_block = (
        "Apply a STRICT scientific peer-review rubric: return status='revise' whenever a "
        "primary claim lacks statistical/experimental backing, relies on unverified or mismatched "
        "citations, skips necessary controls or confounders, contains numerical inconsistencies "
        "between the report and execution logs/knowledge state, or overstates causal conclusions. "
        "Do NOT rubber-stamp weak or unverified claims."
        if config.rubric == "strict"
        else "Apply a balanced scientific peer-review rubric: return status='revise' only for "
        "substantive methodological flaws, unsupported claims, or material numerical/citation "
        "errors; return status='pass' when findings are well-supported and any remaining notes "
        "are minor."
    )
    custom_section = (
        f"\n\nAdditional Domain Rubric:\n{config.custom_rubric.strip()}"
        if config.custom_rubric and config.custom_rubric.strip()
        else ""
    )
    return (
        "You are an independent, skeptical scientific peer reviewer evaluating an autonomous "
        "discovery report.\n\n"
        f"{strictness_block}{custom_section}\n\n"
        "Respond with ONLY a single valid JSON object (no surrounding markdown prose) matching "
        "this exact schema:\n"
        "{\n"
        '  "status": "pass" | "revise",\n'
        '  "summary": "Concise 1-3 sentence executive verdict",\n'
        '  "target_hypotheses": ["H1", ...],\n'
        '  "major_issues": ["..."],\n'
        '  "minor_issues": ["..."],\n'
        '  "reviews": [\n'
        "    {\n"
        '      "filename": "review_methodology.md",\n'
        '      "title": "Methodology & Evidence Review",\n'
        '      "content_markdown": "# Methodology Review\\n\\nDetailed actionable critique...",\n'
        '      "hypothesis_ids": ["H2"]\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "- Include at least one entry in `reviews` with specific, actionable Markdown feedback "
        "(you may split into multiple files such as `review_methodology.md` and "
        "`review_hypothesis_H2.md`).\n"
        "- When `status` is `revise`, list every hypothesis ID that must be re-investigated in "
        "`target_hypotheses` and give concrete verification steps in `content_markdown`.\n"
        "- When `status` is `pass`, set `target_hypotheses` to `[]`.\n"
        "- When reviewing a revised report (revision_round > 0), explicitly verify whether "
        "previously flagged major issues were resolved."
    )


def _build_user_prompt(ctx: JobContext, inputs: _ReviewInputs) -> str:
    sections: list[str] = [
        f"# Review Target (Job {ctx.job_id}, Revision Round {ctx.revision_round})"
    ]
    if ctx.research_question:
        sections.append(f"## Research Question\n{ctx.research_question}")
    if inputs.prior_round_summary:
        sections.append(f"## Previous Review Context\n{inputs.prior_round_summary}")
    sections.append(f"## Report (`{ctx.report_path.name}`)\n{inputs.report_text}")
    if inputs.knowledge_summary:
        sections.append(f"## Knowledge State Digest\n{inputs.knowledge_summary}")
    if inputs.execution_log_excerpt:
        sections.append(f"## Code & Execution Log Excerpts\n{inputs.execution_log_excerpt}")
    sections.append("Produce your JSON peer-review verdict now.")
    return "\n\n".join(sections)


def _parse_review_verdict(raw_text: str) -> ReviewVerdict:
    candidates = _iter_json_candidates(raw_text)
    if not candidates:
        stripped = raw_text.strip()
        if "{" not in stripped:
            raise ValueError("reviewer response did not contain a JSON object")
        start = stripped.find("{")
        end = stripped.rfind("}")
        snippet = stripped[start : end + 1] if end > start else stripped[start:]
        try:
            json.loads(snippet)
        except json.JSONDecodeError as exc:
            raise ValueError(f"reviewer returned invalid JSON: {exc}") from exc
        raise ValueError("reviewer response did not contain a JSON object")

    last_validation_error: ValidationError | None = None
    # Prefer the last valid ReviewVerdict object if earlier JSON snippets appeared in prose.
    for payload in reversed(candidates):
        try:
            return ReviewVerdict.model_validate(payload)
        except ValidationError as exc:
            last_validation_error = exc

    raise ValueError(
        f"reviewer JSON did not match ReviewVerdict schema: {last_validation_error}"
    ) from last_validation_error


def _sanitize_review_filename(raw_name: str, *, fallback_index: int, used: set[str]) -> str:
    base = Path(raw_name.replace("\\", "/")).name
    stem = Path(base).stem.lower()
    stem = _SAFE_STEM_RE.sub("_", stem).strip("_-")
    if not stem:
        stem = f"review_{fallback_index}"
    candidate = f"{stem[:60]}.md"
    suffix = 2
    while candidate in used:
        candidate = f"{stem[:54]}_{suffix}.md"
        suffix += 1
    used.add(candidate)
    return candidate


def _synthesize_fallback_markdown(verdict: ReviewVerdict) -> str:
    lines = [
        "# Peer Review Critique",
        "",
        f"**Verdict**: `{verdict.status}`",
        "",
        "## Summary",
        verdict.summary,
    ]
    if verdict.target_hypotheses:
        lines.extend(
            [
                "",
                "## Flagged Hypotheses",
                ", ".join(f"`{h}`" for h in verdict.target_hypotheses),
            ]
        )
    if verdict.major_issues:
        lines.extend(["", "## Major Issues", *(f"- {issue}" for issue in verdict.major_issues)])
    if verdict.minor_issues:
        lines.extend(["", "## Minor Issues", *(f"- {issue}" for issue in verdict.minor_issues)])
    return "\n".join(lines) + "\n"


def _resolve_llm_endpoint(config: ReviewAgentConfig) -> ResolvedEndpoint:
    return resolve_llm_endpoint(config, plugin_name="review_agent")


async def _call_llm(
    endpoint: ResolvedEndpoint,
    *,
    system_prompt: str,
    user_prompt: str,
    config: ReviewAgentConfig,
    transport: httpx.AsyncBaseTransport | None = None,
    debug_dir: Path | None = None,
) -> str:
    return await call_llm(
        endpoint,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        config=config,
        plugin_name="review_agent",
        transport=transport,
        debug_dir=debug_dir,
    )


class ReviewAgentPlugin:
    """Built-in ``after_report`` plugin performing independent scientific peer review."""

    name = "review_agent"
    hooks: tuple[HookName, ...] = ("after_report",)

    def __init__(
        self,
        config: ReviewAgentConfig | Mapping[str, Any] | None = None,
        *,
        evaluator: ReviewEvaluator | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if isinstance(config, ReviewAgentConfig):
            self._config = config
        else:
            try:
                self._config = ReviewAgentConfig.model_validate(dict(config or {}))
            except ValidationError as exc:
                raise PluginConfigError(f"invalid review_agent config: {exc}") from exc
        self._evaluator = evaluator
        self._http_transport = http_transport

    @property
    def config(self) -> ReviewAgentConfig:
        return self._config

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> ReviewAgentPlugin:
        return cls(config=config)

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        layout = WorkspaceLayout(ctx.workspace_dir)
        stage_dir = (
            ctx.stage_dir
            if ctx.stage_dir is not None
            else layout.stage_round_dir(self.name, ctx.revision_round)
        )
        stage_dir.mkdir(parents=True, exist_ok=True)

        inputs = await _gather_review_inputs(ctx, self._config, self.name)
        system_prompt = _build_system_prompt(self._config)
        user_prompt = _build_user_prompt(ctx, inputs)

        endpoint: _ResolvedEndpoint | None = None
        if self._evaluator is not None:
            raw_response = await self._evaluator(system_prompt, user_prompt)
        else:
            endpoint = _resolve_llm_endpoint(self._config)
            raw_response = await _call_llm(
                endpoint,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                config=self._config,
                transport=self._http_transport,
                debug_dir=stage_dir,
            )

        try:
            verdict = _parse_review_verdict(raw_response)
        except ValueError:
            _atomic_write_bytes(
                stage_dir / "raw_response.txt",
                raw_response.encode("utf-8", errors="replace"),
            )
            logger.warning(
                "review_agent response failed JSON parsing (saved raw_response.txt; preview: %.300s)",
                raw_response,
            )
            raise

        documents = list(verdict.reviews)
        if not documents:
            documents = [
                ReviewDocument(
                    filename="review_critique.md",
                    title="Peer Review Critique",
                    content_markdown=_synthesize_fallback_markdown(verdict),
                    hypothesis_ids=list(verdict.target_hypotheses),
                )
            ]

        used_names: set[str] = set()
        artifacts: list[ArtifactRef] = []
        merged_targets: list[str] = []
        seen_targets: set[str] = set()

        for hyp in verdict.target_hypotheses:
            cleaned = hyp.strip()
            if cleaned and cleaned not in seen_targets:
                seen_targets.add(cleaned)
                merged_targets.append(cleaned)

        for idx, doc in enumerate(documents, start=1):
            filename = _sanitize_review_filename(doc.filename, fallback_index=idx, used=used_names)
            dest = stage_dir / filename
            content = doc.content_markdown.rstrip() + "\n"
            _atomic_write_bytes(dest, content.encode("utf-8"))
            artifacts.append(
                ArtifactRef(
                    path=layout.relpath(dest),
                    kind="markdown_review",
                    label=doc.title,
                    mime_type="text/markdown",
                    metadata={"hypothesis_ids": list(doc.hypothesis_ids)},
                )
            )
            if verdict.status == "revise":
                for hyp in doc.hypothesis_ids:
                    cleaned = hyp.strip()
                    if cleaned and cleaned not in seen_targets:
                        seen_targets.add(cleaned)
                        merged_targets.append(cleaned)

        if verdict.status == "pass":
            merged_targets = []

        metadata: dict[str, Any] = {
            "rubric": self._config.rubric,
            "major_issues": list(verdict.major_issues),
            "minor_issues": list(verdict.minor_issues),
        }
        if endpoint is not None:
            metadata["model"] = endpoint.model
            metadata["provider"] = endpoint.provider_id
            metadata["api_format"] = endpoint.api_format
        elif self._config.model is not None:
            metadata["model"] = self._config.model

        return StageResult(
            plugin_name=self.name,
            hook=hook,
            revision_round=ctx.revision_round,
            status=verdict.status,
            summary=verdict.summary,
            target_hypotheses=merged_targets,
            artifacts=artifacts,
            metadata=metadata,
        )
