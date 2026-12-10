"""Built-in independent Review Agent lifecycle plugin.

Evaluates the compiled report, KnowledgeState, and optional execution logs via
an independent LLM call, writes human- and agent-readable Markdown critiques
into ``stages/review_agent/round_{k}/``, and returns a structured ``StageResult``
so the orchestrator routes deterministically without parsing prose.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from openscientist.artifact_packager import ITERATION_LOG_FILE
from openscientist.plugins.contracts import (
    ArtifactRef,
    HookName,
    JobContext,
    PluginConfigError,
    StageResult,
)
from openscientist.plugins.workspace import WorkspaceLayout, _atomic_write_bytes

logger = logging.getLogger(__name__)

ApiFormat = Literal["auto", "anthropic_messages", "openai_responses", "openai_chat"]
ResolvedApiFormat = Literal["anthropic_messages", "openai_responses", "openai_chat"]
RubricLevel = Literal["strict", "standard"]
ReasoningEffort = Literal["low", "medium", "high", "max"]

ReviewEvaluator = Callable[[str, str], Awaitable[str]]

_LLM_PROXY_URL_ENV = "OPENSCIENTIST_LLM_PROXY_URL"
_ANTHROPIC_VERSION = "2023-06-01"
_SAFE_STEM_RE = re.compile(r"[^a-z0-9_-]+")

_DEFAULT_MODELS: dict[str, str] = {
    "anthropic": "claude-sonnet-4-6",
    "cborg": "claude-sonnet-4-6",
    "foundry": "claude-sonnet-4-6",
    "openai": "gpt-4.1",
    "azure-openai": "gpt-4.1",
    "deepseek": "deepseek-flash",
}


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
class _ResolvedEndpoint:
    api_format: ResolvedApiFormat
    url: str
    headers: dict[str, str]
    model: str
    provider_id: str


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


def _iter_json_candidates(raw_text: str) -> list[dict[str, Any]]:
    """Extract all top-level JSON objects embedded in ``raw_text`` via ``raw_decode``.

    Handles bare JSON, markdown-fenced JSON (even when ``content_markdown``
    contains nested code fences), and surrounding prose containing ``{braces}``.
    """
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    pos = 0
    length = len(raw_text)
    while pos < length:
        brace = raw_text.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(raw_text, brace)
        except json.JSONDecodeError:
            pos = brace + 1
            continue
        if isinstance(obj, dict):
            candidates.append(obj)
        pos = end
    return candidates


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


def _resolve_llm_endpoint(config: ReviewAgentConfig) -> _ResolvedEndpoint:
    from openscientist.settings import get_settings

    provider_settings = get_settings().provider
    provider_id = provider_settings.provider_id.strip().lower()
    proxy_url = os.environ.get(_LLM_PROXY_URL_ENV)  # env-ok

    api_format: ResolvedApiFormat
    if config.api_format != "auto":
        api_format = config.api_format
    elif provider_id in {"anthropic", "cborg", "foundry"}:
        api_format = "anthropic_messages"
    elif provider_id in {"openai", "azure-openai", "deepseek"}:
        api_format = "openai_responses"
    elif provider_id in {"ollama", "vllm", "llamacpp", "github-copilot"}:
        api_format = "openai_chat"
    else:
        raise PluginConfigError(
            f"review_agent cannot auto-detect HTTP wire format for provider {provider_id!r}; "
            "set [plugins.config] api_format and base_url explicitly"
        )

    model = config.model or provider_settings.model or _DEFAULT_MODELS.get(provider_id)
    if not model:
        raise PluginConfigError(
            f"review_agent requires a model id for provider {provider_id!r}; "
            "set [plugins.config] model or OPENSCIENTIST_MODEL"
        )

    headers: dict[str, str] = {"content-type": "application/json"}

    if config.base_url:
        base = config.base_url.rstrip("/")
        if config.api_key_env:
            token = os.environ.get(config.api_key_env, "")  # env-ok
            if not token:
                raise PluginConfigError(
                    f"review_agent api_key_env={config.api_key_env!r} is not set"
                )
            if api_format == "anthropic_messages":
                headers["x-api-key"] = token
                headers["anthropic-version"] = _ANTHROPIC_VERSION
            else:
                headers["authorization"] = f"Bearer {token}"
        elif api_format == "anthropic_messages":
            headers["anthropic-version"] = _ANTHROPIC_VERSION
    elif api_format == "anthropic_messages":
        headers["anthropic-version"] = _ANTHROPIC_VERSION
        if provider_id == "foundry":
            base = (
                os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")  # env-ok
                or provider_settings.anthropic_foundry_base_url
                or ""
            ).rstrip("/")
            key = (
                os.environ.get("ANTHROPIC_FOUNDRY_API_KEY")  # env-ok
                or provider_settings.anthropic_foundry_api_key
            )
            if key:
                headers["x-api-key"] = key
        else:
            base = (
                os.environ.get("ANTHROPIC_BASE_URL")  # env-ok
                or provider_settings.anthropic_base_url
                or "https://api.anthropic.com"
            ).rstrip("/")
            api_key = (
                os.environ.get("ANTHROPIC_API_KEY") or provider_settings.anthropic_api_key
            )  # env-ok
            oauth = (
                os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")  # env-ok
                or provider_settings.claude_code_oauth_token
            )
            auth_tok = (
                os.environ.get("ANTHROPIC_AUTH_TOKEN")  # env-ok
                or provider_settings.anthropic_auth_token
            )
            if api_key:
                headers["x-api-key"] = api_key
            elif oauth:
                headers["authorization"] = f"Bearer {oauth}"
            elif auth_tok:
                headers["authorization"] = f"Bearer {auth_tok}"
        if not base:
            raise PluginConfigError(f"no base URL resolved for provider {provider_id!r}")
    elif api_format == "openai_responses":
        if provider_id == "deepseek":
            base = (proxy_url or "https://api.deepseek.com").rstrip("/")
            key = os.environ.get("DEEPSEEK_API_KEY") or provider_settings.deepseek_api_key  # env-ok
        elif provider_id == "azure-openai":
            base = (proxy_url or "").rstrip("/")
            key = (
                os.environ.get("AZURE_OPENAI_API_KEY")  # env-ok
                or provider_settings.azure_openai_api_key
            )
        else:
            base = (proxy_url or "https://api.openai.com/v1").rstrip("/")
            key = (
                os.environ.get("CODEX_API_KEY")  # env-ok
                or os.environ.get("OPENAI_API_KEY")  # env-ok
                or provider_settings.openai_api_key
            )
        if not base:
            raise PluginConfigError(f"no base URL resolved for provider {provider_id!r}")
        if key:
            headers["authorization"] = f"Bearer {key}"
    else:
        if provider_id == "ollama":
            base = (proxy_url or f"{provider_settings.ollama_base_url.rstrip('/')}/v1").rstrip("/")
            key = os.environ.get("OPENAI_API_KEY")  # env-ok
        elif provider_id == "vllm":
            base = (proxy_url or f"{provider_settings.vllm_base_url.rstrip('/')}/v1").rstrip("/")
            key = os.environ.get("OPENAI_API_KEY") or provider_settings.vllm_api_key  # env-ok
        elif provider_id == "llamacpp":
            base = (proxy_url or f"{provider_settings.llamacpp_base_url.rstrip('/')}/v1").rstrip(
                "/"
            )
            key = os.environ.get("OPENAI_API_KEY") or provider_settings.llamacpp_api_key  # env-ok
        else:
            base = (proxy_url or "https://api.openai.com/v1").rstrip("/")
            key = os.environ.get("OPENAI_API_KEY") or provider_settings.openai_api_key  # env-ok
        if key:
            headers["authorization"] = f"Bearer {key}"

    suffix = {
        "anthropic_messages": "/v1/messages",
        "openai_responses": "/responses",
        "openai_chat": "/chat/completions",
    }[api_format]
    url = base if base.endswith(suffix) else f"{base}{suffix}"
    return _ResolvedEndpoint(
        api_format=api_format,
        url=url,
        headers=headers,
        model=model,
        provider_id=provider_id or "custom",
    )


def _responses_payload_diagnostics(payload: Mapping[str, Any]) -> str:
    parts: list[str] = []
    status = payload.get("status")
    if isinstance(status, str) and status:
        parts.append(f"status={status}")
    incomplete = payload.get("incomplete_details")
    reason: str | None = None
    if isinstance(incomplete, Mapping):
        raw_reason = incomplete.get("reason")
        if isinstance(raw_reason, str) and raw_reason:
            reason = raw_reason
            parts.append(f"reason={reason}")
    output = payload.get("output")
    if isinstance(output, list):
        item_types = [
            str(item.get("type"))
            for item in output
            if isinstance(item, Mapping) and item.get("type") is not None
        ]
        parts.append(f"output_types={item_types}")
    usage = payload.get("usage")
    if isinstance(usage, Mapping):
        out_tokens = usage.get("output_tokens")
        if out_tokens is not None:
            parts.append(f"output_tokens={out_tokens}")
        details = usage.get("output_tokens_details")
        if isinstance(details, Mapping) and details.get("reasoning_tokens") is not None:
            parts.append(f"reasoning_tokens={details['reasoning_tokens']}")
    if not parts:
        return ""
    hint = (
        "; increase review_agent max_output_tokens or lower reasoning_effort"
        if reason == "max_output_tokens"
        else ""
    )
    return f" ({', '.join(parts)}{hint})"


def _extract_response_text(api_format: ResolvedApiFormat, payload: Mapping[str, Any]) -> str:
    if api_format == "anthropic_messages":
        blocks = payload.get("content")
        if isinstance(blocks, list):
            texts = [
                str(block["text"])
                for block in blocks
                if isinstance(block, Mapping) and block.get("type") == "text" and "text" in block
            ]
            if texts:
                return "\n".join(texts)
        raise ValueError("Anthropic response contained no text content blocks")

    if api_format == "openai_responses":
        top_text = payload.get("output_text")
        if isinstance(top_text, str) and top_text.strip():
            return top_text
        output = payload.get("output")
        if isinstance(output, list):
            message_texts: list[str] = []
            fallback_texts: list[str] = []
            for item in output:
                if not isinstance(item, Mapping):
                    continue
                item_type = item.get("type")
                if item_type == "reasoning":
                    continue
                if item_type == "output_text" and isinstance(item.get("text"), str):
                    message_texts.append(str(item["text"]))
                    continue
                content = item.get("content")
                if isinstance(content, str) and content.strip():
                    if item_type == "message":
                        message_texts.append(content)
                    else:
                        fallback_texts.append(content)
                    continue
                if not isinstance(content, list):
                    continue
                for part in content:
                    if not isinstance(part, Mapping):
                        continue
                    part_type = part.get("type")
                    if part_type == "reasoning_text":
                        continue
                    part_text = part.get("text")
                    if isinstance(part_text, str):
                        if item_type == "message" or part_type == "output_text":
                            message_texts.append(part_text)
                        else:
                            fallback_texts.append(part_text)
            if message_texts:
                return "\n".join(message_texts)
            if fallback_texts:
                return "\n".join(fallback_texts)
        raise ValueError(
            f"OpenAI Responses payload contained no text output{_responses_payload_diagnostics(payload)}"
        )

    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            msg = first.get("message")
            if isinstance(msg, Mapping):
                msg_content = msg.get("content")
                if isinstance(msg_content, str):
                    return msg_content
    raise ValueError("OpenAI Chat Completions payload contained no message content")


async def _call_llm(
    endpoint: _ResolvedEndpoint,
    *,
    system_prompt: str,
    user_prompt: str,
    config: ReviewAgentConfig,
    transport: httpx.AsyncBaseTransport | None = None,
    debug_dir: Path | None = None,
) -> str:
    body: dict[str, Any]
    if endpoint.api_format == "anthropic_messages":
        body = {
            "model": endpoint.model,
            "max_tokens": config.max_output_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if config.temperature is not None:
            body["temperature"] = config.temperature
    elif endpoint.api_format == "openai_responses":
        body = {
            "model": endpoint.model,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": config.max_output_tokens,
        }
        if config.temperature is not None:
            body["temperature"] = config.temperature
        if config.reasoning_effort is not None:
            body["reasoning"] = {"effort": config.reasoning_effort}
    else:
        body = {
            "model": endpoint.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": config.max_output_tokens,
        }
        if config.temperature is not None:
            body["temperature"] = config.temperature

    async with httpx.AsyncClient(
        timeout=config.request_timeout_seconds,
        transport=transport,
    ) as client:
        response = await client.post(endpoint.url, headers=endpoint.headers, json=body)

    if response.status_code >= 400:
        detail = response.text[:400].strip()
        raise RuntimeError(
            f"review_agent LLM call failed ({response.status_code} from {endpoint.url}): {detail}"
        )

    data = response.json()
    if not isinstance(data, Mapping):
        raise ValueError(f"expected JSON object from {endpoint.url}, got {type(data).__name__}")
    try:
        return _extract_response_text(endpoint.api_format, data)
    except ValueError:
        if debug_dir is not None:
            _atomic_write_bytes(
                debug_dir / "raw_payload.json",
                json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8", errors="replace"),
            )
            logger.warning(
                "review_agent payload contained no usable text (saved raw_payload.json in %s)",
                debug_dir,
            )
        raise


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
