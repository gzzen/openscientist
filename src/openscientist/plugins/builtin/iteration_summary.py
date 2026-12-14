"""Built-in ``after_iteration`` plugin producing conversational iteration summaries.

Synthesizes a concise, scientist-facing Markdown recap of the completed iteration,
links and embeds visualizations generated in ``provenance/`` during that iteration,
and outputs a structured completion readiness hint + suggested next steps so a
conversational client can ask the user whether to continue or conclude.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal
from uuid import UUID

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from openscientist.artifact_packager import MAX_ARTIFACT_FILE_SIZE_BYTES
from openscientist.job_files import list_job_files, read_job_file_text
from openscientist.plugins.builtin._llm_client import (
    LLM_API_FORBIDDEN_CONFIG_KEYS,
    ApiFormat,
    ReasoningEffort,
    TextEvaluator,
    call_llm,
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

SummaryMode = Literal["llm", "deterministic"]
CompletionConfidence = Literal["low", "medium", "high"]


class IterationSummaryConfig(BaseModel):
    """Configuration schema for ``[plugins.config]`` of ``iteration_summary``."""

    model_config = ConfigDict(extra="forbid")

    mode: SummaryMode = Field(
        default="llm",
        description="Summary generation mode: 'llm' synthesis or zero-LLM 'deterministic' recap.",
    )
    fallback_to_deterministic: bool = Field(
        default=True,
        description="Fall back to a deterministic summary if the LLM request fails.",
    )
    model: str | None = Field(
        default=None,
        description="Optional LLM model override; defaults to the deployment provider model.",
    )
    temperature: float | None = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for LLM summary synthesis.",
    )
    max_output_tokens: int = Field(
        default=8192,
        ge=256,
        description="Maximum output tokens generated for the iteration briefing.",
    )
    reasoning_effort: ReasoningEffort | None = Field(
        default=None,
        description="Optional reasoning effort level for models that support extended thinking.",
    )
    request_timeout_seconds: float = Field(
        default=90.0,
        gt=0,
        description="HTTP timeout in seconds for the summary LLM request.",
    )
    api_format: ApiFormat = Field(
        default="auto",
        description="Wire format for the LLM API call ('auto', 'anthropic_messages', 'openai_responses', or 'openai_chat').",
    )
    base_url: str | None = None
    api_key_env: str | None = None
    max_actions: int = Field(
        default=25,
        ge=1,
        le=200,
        description="Maximum logged actions from the iteration included in the prompt.",
    )
    max_action_output_chars: int = Field(
        default=800,
        ge=100,
        le=10_000,
        description="Maximum characters kept from each action's output.",
    )


class IterationBriefing(BaseModel):
    """Structured conversational briefing returned by the summary LLM or deterministic builder."""

    model_config = ConfigDict(extra="forbid")

    headline: str = Field(min_length=1)
    summary_markdown: str = Field(min_length=1)
    ready_to_conclude: bool = False
    completion_confidence: CompletionConfidence = "low"
    completion_reason: str = ""
    suggested_next_steps: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class _IterationPlot:
    filename: str
    path: str
    title: str
    description: str


@dataclass(frozen=True)
class _IterationInputs:
    iteration: int
    research_question: str
    agent_summary: str
    agent_strapline: str
    hypotheses_this_iter: list[dict[str, Any]] = field(default_factory=list)
    all_hypotheses: list[dict[str, Any]] = field(default_factory=list)
    findings_this_iter: list[dict[str, Any]] = field(default_factory=list)
    all_findings: list[dict[str, Any]] = field(default_factory=list)
    literature_this_iter: list[dict[str, Any]] = field(default_factory=list)
    actions_this_iter: list[dict[str, Any]] = field(default_factory=list)
    plots_this_iter: list[_IterationPlot] = field(default_factory=list)
    prior_feedback: list[dict[str, Any]] = field(default_factory=list)


def _read_regular_json(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise ValueError(f"refusing to read symlinked file: {path}")
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"knowledge state file must contain a JSON object: {path}")
    return parsed


def _collect_iteration_plots(workspace_dir: Path, iteration: int) -> list[_IterationPlot]:
    plots: list[_IterationPlot] = []
    for name in list_job_files(workspace_dir, "provenance"):
        if not name.endswith(".png"):
            continue
        meta_name = Path(name).with_suffix(".json").name
        meta_text = read_job_file_text(
            workspace_dir,
            f"provenance/{meta_name}",
            max_size=MAX_ARTIFACT_FILE_SIZE_BYTES,
        )
        if meta_text is None:
            continue
        try:
            meta = json.loads(meta_text)
        except json.JSONDecodeError:
            continue
        if not isinstance(meta, dict) or meta.get("iteration") != iteration:
            continue
        raw_desc = meta.get("description")
        description = str(raw_desc) if isinstance(raw_desc, str) else ""
        plots.append(
            _IterationPlot(
                filename=name,
                path=f"provenance/{name}",
                title=Path(name).stem.replace("_", " ").title(),
                description=description,
            )
        )
    plots.sort(key=lambda item: item.filename)
    return plots


async def _load_state_and_actions(
    ctx: JobContext,
    iteration: int,
    config: IterationSummaryConfig,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if ctx.knowledge_state_path is not None:
        ks_data = _read_regular_json(ctx.knowledge_state_path)
        raw_log = ks_data.get("analysis_log", [])
        actions = [
            entry
            for entry in raw_log
            if isinstance(entry, dict) and entry.get("iteration") == iteration
        ][: config.max_actions]
        return ks_data, actions

    ks_data = {}
    actions = []
    try:
        from openscientist.database.session import async_session_local
        from openscientist.knowledge_state import KnowledgeState
        from openscientist.knowledge_state_db import load_iteration_analysis_log

        ks = await KnowledgeState.load_from_database(ctx.job_id)
        ks_data = dict(ks.data)
        async with async_session_local() as session:
            actions = await load_iteration_analysis_log(
                session,
                UUID(ctx.job_id),
                iteration,
                output_chars=config.max_action_output_chars,
                limit=config.max_actions,
            )
    except Exception as exc:
        logger.warning(
            "iteration_summary could not load KnowledgeState/actions from database for job %s "
            "(continuing with available workspace artifacts): %s",
            ctx.job_id,
            exc,
        )
    return ks_data, actions


async def _gather_iteration_inputs(
    ctx: JobContext,
    config: IterationSummaryConfig,
) -> _IterationInputs:
    raw_iter = ctx.metadata.get("iteration")
    explicit_iter = (
        raw_iter
        if isinstance(raw_iter, int) and not isinstance(raw_iter, bool) and raw_iter >= 1
        else None
    )
    target_iter = explicit_iter if explicit_iter is not None else 1
    ks_data, actions = await _load_state_and_actions(ctx, target_iter, config)
    if explicit_iter is None:
        raw_ks_iter = ks_data.get("iteration")
        if isinstance(raw_ks_iter, int) and raw_ks_iter >= 1:
            target_iter = raw_ks_iter

    summaries = [
        s
        for s in ks_data.get("iteration_summaries", [])
        if isinstance(s, dict) and s.get("iteration") == target_iter
    ]
    agent_summary = str(summaries[-1].get("summary") or "") if summaries else ""
    agent_strapline = str(summaries[-1].get("strapline") or "") if summaries else ""

    all_hypotheses = [h for h in ks_data.get("hypotheses", []) if isinstance(h, dict)]
    hypotheses_this_iter = [
        h
        for h in all_hypotheses
        if h.get("iteration_proposed") == target_iter or h.get("tested_at_iteration") == target_iter
    ]
    all_findings = [f for f in ks_data.get("findings", []) if isinstance(f, dict)]
    findings_this_iter = [f for f in all_findings if f.get("iteration_discovered") == target_iter]
    literature_this_iter = [
        lit
        for lit in ks_data.get("literature", [])
        if isinstance(lit, dict) and lit.get("retrieved_at_iteration") == target_iter
    ]
    prior_feedback = [fb for fb in ks_data.get("feedback_history", []) if isinstance(fb, dict)]
    plots_this_iter = _collect_iteration_plots(ctx.workspace_dir, target_iter)

    research_question = ctx.research_question or str(
        (ks_data.get("config") or {}).get("research_question") or ""
    )

    return _IterationInputs(
        iteration=target_iter,
        research_question=research_question,
        agent_summary=agent_summary,
        agent_strapline=agent_strapline,
        hypotheses_this_iter=hypotheses_this_iter,
        all_hypotheses=all_hypotheses,
        findings_this_iter=findings_this_iter,
        all_findings=all_findings,
        literature_this_iter=literature_this_iter,
        actions_this_iter=actions,
        plots_this_iter=plots_this_iter,
        prior_feedback=prior_feedback,
    )


def _build_deterministic_briefing(inputs: _IterationInputs) -> IterationBriefing:
    headline = inputs.agent_strapline or (
        f"Iteration {inputs.iteration}: {len(inputs.findings_this_iter)} new finding(s), "
        f"{len(inputs.plots_this_iter)} plot(s)"
    )
    lines: list[str] = [f"# Iteration {inputs.iteration} Summary", ""]
    if inputs.agent_summary:
        lines.extend([inputs.agent_summary, ""])
    else:
        lines.extend(
            [
                f"Completed iteration {inputs.iteration} with {len(inputs.actions_this_iter)} "
                f"logged action(s), {len(inputs.findings_this_iter)} new finding(s), and "
                f"{len(inputs.plots_this_iter)} visualization(s).",
                "",
            ]
        )

    if inputs.hypotheses_this_iter:
        lines.append("## Hypotheses")
        for hyp in inputs.hypotheses_this_iter:
            lines.append(
                f"- **{hyp.get('id', '?')}** (`{hyp.get('status', 'pending')}`): "
                f"{hyp.get('statement', '')}"
            )
        lines.append("")

    if inputs.findings_this_iter:
        lines.append("## Key Findings")
        for finding in inputs.findings_this_iter:
            title = finding.get("title", "")
            evidence = str(finding.get("evidence") or "").strip()
            bullet = f"- **{finding.get('id', '?')} — {title}**"
            if evidence:
                bullet += f": {evidence[:300]}"
            lines.append(bullet)
        lines.append("")

    if inputs.literature_this_iter:
        lines.append("## Literature Retrieved")
        for paper in inputs.literature_this_iter[:8]:
            pmid = paper.get("pmid")
            pmid_tag = f" (PMID {pmid})" if pmid else ""
            lines.append(f"- {paper.get('title', 'Untitled')}{pmid_tag}")
        lines.append("")

    pending_hyps = [h for h in inputs.all_hypotheses if h.get("status") in ("pending", "testing")]
    ready = len(inputs.all_findings) >= 2 and not pending_hyps and inputs.iteration >= 2
    if ready:
        confidence: CompletionConfidence = "medium"
        reason = (
            f"{len(inputs.all_findings)} confirmed finding(s) recorded and no pending hypotheses "
            "remain; you may wrap up or ask for deeper validation."
        )
    else:
        confidence = "low"
        if pending_hyps:
            reason = f"{len(pending_hyps)} hypothesis(es) remain untested or in progress."
        elif not inputs.all_findings:
            reason = "No confirmed findings have been recorded yet."
        else:
            reason = "Early investigation phase; additional sensitivity checks or follow-ups may strengthen conclusions."

    suggested_steps: list[str] = []
    if pending_hyps:
        first_pending = str(pending_hyps[0].get("statement") or "")[:120]
        suggested_steps.append(
            f"Test pending hypothesis {pending_hyps[0].get('id', '')}: {first_pending}"
        )
    if not inputs.plots_this_iter:
        suggested_steps.append(
            "Generate a visualization summarizing the main quantitative comparison."
        )
    if inputs.all_findings:
        suggested_steps.append("Run sensitivity / confounder checks on the leading findings.")
    if ready:
        suggested_steps.append("Finish discovery and generate the final report.")
    if not suggested_steps:
        suggested_steps.append("Continue exploring the dataset and formulate testable hypotheses.")

    return IterationBriefing(
        headline=headline,
        summary_markdown="\n".join(lines).strip(),
        ready_to_conclude=ready,
        completion_confidence=confidence,
        completion_reason=reason,
        suggested_next_steps=suggested_steps[:4],
    )


def _build_system_prompt() -> str:
    return (
        "You are a concise scientific research assistant briefing a scientist right after one "
        "autonomous analysis iteration completes in an interactive co-investigation session.\n\n"
        "Your job is to summarize what happened in this iteration, highlight key quantitative "
        "results and any plots produced, honestly assess whether the research question is "
        "sufficiently answered to conclude and write the final report, and propose 2-4 concrete "
        "next-step options the scientist could choose.\n\n"
        "Respond with a single JSON object (no surrounding prose) matching this exact schema:\n"
        "{\n"
        '  "headline": "Short 5-12 word headline summarizing this iteration",\n'
        '  "summary_markdown": "# Iteration Summary\\n\\nConcise, conversational Markdown briefing...",\n'
        '  "ready_to_conclude": false,\n'
        '  "completion_confidence": "low" | "medium" | "high",\n'
        '  "completion_reason": "1-2 sentences explaining why the investigation is or is not ready to conclude",\n'
        '  "suggested_next_steps": ["Concrete option 1", "Concrete option 2"]\n'
        "}\n\n"
        "Rules:\n"
        "- Be grounded strictly in the provided findings, actions, literature, and plots; never invent numbers.\n"
        "- When plots are listed under Visualizations, reference them in `summary_markdown` using "
        "Markdown image syntax `![Title](provenance/filename.png)`.\n"
        "- Keep `summary_markdown` crisp (roughly 150-350 words) so the scientist can scan it quickly and reply."
    )


def _build_user_prompt(inputs: _IterationInputs) -> str:
    sections: list[str] = [f"# Completed Iteration {inputs.iteration}"]
    if inputs.research_question:
        sections.append(f"## Research Question\n{inputs.research_question}")
    if inputs.agent_strapline or inputs.agent_summary:
        sections.append(
            f"## Agent End-of-Iteration Note\n**{inputs.agent_strapline}**\n\n{inputs.agent_summary}"
        )

    if inputs.hypotheses_this_iter:
        h_lines = [
            f"- {h.get('id', '?')} [{h.get('status', 'pending')}]: {h.get('statement', '')}"
            for h in inputs.hypotheses_this_iter
        ]
        sections.append("## Hypotheses Active This Iteration\n" + "\n".join(h_lines))

    if inputs.findings_this_iter:
        f_lines = [
            f"- {f.get('id', '?')} — {f.get('title', '')}: {str(f.get('evidence') or '')[:500]}"
            for f in inputs.findings_this_iter
        ]
        sections.append("## New Findings This Iteration\n" + "\n".join(f_lines))

    sections.append(
        "## Cumulative Progress\n"
        f"- Total hypotheses tracked: {len(inputs.all_hypotheses)}\n"
        f"- Total findings recorded: {len(inputs.all_findings)}\n"
        f"- Papers retrieved this iteration: {len(inputs.literature_this_iter)}"
    )

    if inputs.plots_this_iter:
        p_lines = [
            f"- `{p.path}` — {p.title}" + (f": {p.description}" if p.description else "")
            for p in inputs.plots_this_iter
        ]
        sections.append("## Visualizations Generated This Iteration\n" + "\n".join(p_lines))

    if inputs.actions_this_iter:
        a_lines: list[str] = []
        for act in inputs.actions_this_iter:
            desc = str(act.get("description") or act.get("action") or "")
            ok = "ok" if act.get("success", True) else "failed"
            line = f"- `{act.get('action', '?')}` ({ok}): {desc[:200]}"
            out = str(act.get("output") or "").strip()
            if out:
                line += f" | output: {out[:200]}"
            a_lines.append(line)
        sections.append("## Actions Logged This Iteration\n" + "\n".join(a_lines))

    if inputs.prior_feedback:
        fb_lines = [
            f"- After iter {fb.get('after_iteration')}: {str(fb.get('text') or '')[:250]}"
            for fb in inputs.prior_feedback[-3:]
        ]
        sections.append("## Recent Scientist Feedback\n" + "\n".join(fb_lines))

    sections.append("Produce your JSON iteration briefing now.")
    return "\n\n".join(sections)


def _parse_iteration_briefing(raw_text: str) -> IterationBriefing:
    candidates = iter_json_candidates(raw_text)
    if not candidates:
        raise ValueError("iteration_summary response did not contain a JSON object")

    last_error: ValidationError | None = None
    for payload in reversed(candidates):
        try:
            return IterationBriefing.model_validate(payload)
        except ValidationError as exc:
            last_error = exc
    raise ValueError(
        f"iteration_summary JSON did not match IterationBriefing schema: {last_error}"
    ) from last_error


def _render_summary_markdown(briefing: IterationBriefing, inputs: _IterationInputs) -> str:
    body = briefing.summary_markdown.strip()
    parts: list[str] = [body]

    missing_plots = [plot for plot in inputs.plots_this_iter if plot.path not in body]
    if missing_plots:
        viz_lines = ["## Visualizations"]
        for plot in missing_plots:
            viz_lines.append(f"### {plot.title}")
            if plot.description:
                viz_lines.append(plot.description)
            viz_lines.append(f"![{plot.title}]({plot.path})")
            viz_lines.append("")
        parts.append("\n".join(viz_lines).strip())

    status_label = (
        "Ready to conclude" if briefing.ready_to_conclude else "More investigation suggested"
    )
    readiness_lines = [
        "## Completion Readiness",
        f"- **Assessment**: {status_label} (`{briefing.completion_confidence}` confidence)",
    ]
    if briefing.completion_reason:
        readiness_lines.append(f"- **Rationale**: {briefing.completion_reason}")
    parts.append("\n".join(readiness_lines))

    if briefing.suggested_next_steps:
        step_lines = [
            "## Suggested Next Steps",
            *(f"- {step}" for step in briefing.suggested_next_steps),
        ]
        parts.append("\n".join(step_lines))

    return "\n\n".join(parts).rstrip() + "\n"


class IterationSummaryPlugin:
    """Built-in ``after_iteration`` plugin generating scientist-facing iteration summaries."""

    name = "iteration_summary"
    display_name: ClassVar[str] = "Iteration Summary"
    description: ClassVar[str] = (
        "Generates a scientist-facing Markdown briefing and completion readiness "
        "assessment after each iteration."
    )
    hooks: tuple[HookName, ...] = ("after_iteration",)
    config_model: ClassVar[type[BaseModel]] = IterationSummaryConfig
    api_forbidden_config_keys: ClassVar[frozenset[str]] = LLM_API_FORBIDDEN_CONFIG_KEYS

    def __init__(
        self,
        config: IterationSummaryConfig | Mapping[str, Any] | None = None,
        *,
        evaluator: TextEvaluator | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if isinstance(config, IterationSummaryConfig):
            self._config = config
        else:
            try:
                self._config = IterationSummaryConfig.model_validate(dict(config or {}))
            except ValidationError as exc:
                raise PluginConfigError(f"invalid iteration_summary config: {exc}") from exc
        self._evaluator = evaluator
        self._http_transport = http_transport

    @property
    def config(self) -> IterationSummaryConfig:
        return self._config

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> IterationSummaryPlugin:
        return cls(config=config)

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        inputs = await _gather_iteration_inputs(ctx, self._config)
        layout = WorkspaceLayout(ctx.workspace_dir)
        stage_dir = (
            ctx.stage_dir
            if ctx.stage_dir is not None
            else layout.stage_iteration_dir(self.name, inputs.iteration)
        )
        stage_dir.mkdir(parents=True, exist_ok=True)

        mode_used: SummaryMode = self._config.mode
        fallback_used = False
        model_used: str | None = None
        briefing: IterationBriefing

        if self._config.mode == "deterministic":
            briefing = _build_deterministic_briefing(inputs)
        else:
            system_prompt = _build_system_prompt()
            user_prompt = _build_user_prompt(inputs)
            try:
                if self._evaluator is not None:
                    raw_response = await self._evaluator(system_prompt, user_prompt)
                else:
                    endpoint = resolve_llm_endpoint(self._config, plugin_name=self.name)
                    model_used = endpoint.model
                    raw_response = await call_llm(
                        endpoint,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        config=self._config,
                        plugin_name=self.name,
                        transport=self._http_transport,
                        debug_dir=stage_dir,
                    )
                briefing = _parse_iteration_briefing(raw_response)
            except Exception as exc:
                if not self._config.fallback_to_deterministic:
                    raise
                logger.warning(
                    "iteration_summary LLM synthesis failed on iter %d (falling back to deterministic): %s",
                    inputs.iteration,
                    exc,
                )
                briefing = _build_deterministic_briefing(inputs)
                mode_used = "deterministic"
                fallback_used = True

        summary_dest = stage_dir / "summary.md"
        rendered = _render_summary_markdown(briefing, inputs)
        _atomic_write_bytes(summary_dest, rendered.encode("utf-8"))

        artifacts: list[ArtifactRef] = [
            ArtifactRef(
                path=layout.relpath(summary_dest),
                kind="iteration_summary",
                label=f"Iteration {inputs.iteration} Summary",
                mime_type="text/markdown",
                metadata={"iteration": inputs.iteration},
            )
        ]
        for plot in inputs.plots_this_iter:
            artifacts.append(
                ArtifactRef(
                    path=plot.path,
                    kind="plot",
                    label=plot.title,
                    mime_type="image/png",
                    metadata={
                        "iteration": inputs.iteration,
                        "description": plot.description,
                    },
                )
            )

        metadata: dict[str, Any] = {
            "iteration": inputs.iteration,
            "mode_used": mode_used,
            "fallback_used": fallback_used,
            "ready_to_conclude": briefing.ready_to_conclude,
            "completion_confidence": briefing.completion_confidence,
            "completion_reason": briefing.completion_reason,
            "suggested_next_steps": list(briefing.suggested_next_steps),
            "visualizations": [
                {
                    "filename": p.filename,
                    "path": p.path,
                    "title": p.title,
                    "description": p.description,
                }
                for p in inputs.plots_this_iter
            ],
            "counts": {
                "hypotheses_this_iter": len(inputs.hypotheses_this_iter),
                "findings_this_iter": len(inputs.findings_this_iter),
                "literature_this_iter": len(inputs.literature_this_iter),
                "actions_this_iter": len(inputs.actions_this_iter),
                "visualizations_this_iter": len(inputs.plots_this_iter),
                "total_hypotheses": len(inputs.all_hypotheses),
                "total_findings": len(inputs.all_findings),
            },
        }
        if model_used is not None:
            metadata["model"] = model_used

        return StageResult(
            plugin_name=self.name,
            hook=hook,
            revision_round=ctx.revision_round,
            iteration=inputs.iteration,
            status="pass",
            summary=briefing.headline,
            artifacts=artifacts,
            metadata=metadata,
        )
