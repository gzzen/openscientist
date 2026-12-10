"""Lifecycle hook runner with timeouts, failure policies, and event logging."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from openscientist.plugins.contracts import (
    HookName,
    JobContext,
    PluginExecutionError,
    PluginTimeoutError,
    StageResult,
)
from openscientist.plugins.events import EventSink
from openscientist.plugins.registry import (
    BoundPlugin,
    PipelineConfig,
    PipelineSettings,
    PluginRegistry,
    load_pipeline_config,
)
from openscientist.plugins.workspace import WorkspaceLayout

logger = logging.getLogger(__name__)


class PluginRunner:
    """Executes lifecycle hooks with timeouts, error policies, and timeline logging."""

    def __init__(
        self,
        *,
        registry: PluginRegistry,
        event_sink: EventSink,
        layout: WorkspaceLayout | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self._registry = registry
        self._event_sink = event_sink
        self._layout = (
            layout if layout is not None else WorkspaceLayout(event_sink.events_path.parent)
        )
        self._config = config if config is not None else PipelineConfig()

    @property
    def registry(self) -> PluginRegistry:
        return self._registry

    @property
    def event_sink(self) -> EventSink:
        return self._event_sink

    @property
    def layout(self) -> WorkspaceLayout:
        return self._layout

    @property
    def config(self) -> PipelineConfig:
        return self._config

    @property
    def settings(self) -> PipelineSettings:
        return self._config.pipeline

    @classmethod
    def from_workspace(
        cls,
        workspace_dir: Path,
        job_id: str,
        *,
        config_path: Path | None = None,
        missing_ok: bool = True,
        builtins: Mapping[str, Any] | None = None,
    ) -> PluginRunner:
        """Build a ``PluginRunner`` from ``pipeline.toml`` and a job workspace."""
        config = load_pipeline_config(
            config_path,
            workspace_dir=workspace_dir,
            missing_ok=missing_ok,
        )
        registry = PluginRegistry.from_config(config, builtins=builtins)
        layout = WorkspaceLayout(workspace_dir)
        event_sink = EventSink(workspace_dir, job_id)
        return cls(
            registry=registry,
            event_sink=event_sink,
            layout=layout,
            config=config,
        )

    async def _run_binding(
        self,
        binding: BoundPlugin,
        hook: HookName,
        ctx: JobContext,
    ) -> StageResult:
        raw_iteration = ctx.metadata.get("iteration") if hook == "after_iteration" else None
        iteration = (
            raw_iteration
            if isinstance(raw_iteration, int)
            and not isinstance(raw_iteration, bool)
            and raw_iteration >= 1
            else None
        )
        stage_dir = self._layout.stage_dir_for(
            binding.name,
            hook=hook,
            revision_round=ctx.revision_round,
            iteration=iteration,
        )
        stage_dir.mkdir(parents=True, exist_ok=True)
        plugin_ctx = ctx.model_copy(update={"stage_dir": stage_dir})

        started_data: dict[str, Any] = {"stage_dir": self._layout.relpath(stage_dir)}
        if iteration is not None:
            started_data["iteration"] = iteration
        self._event_sink.emit(
            "stage_started",
            hook=hook,
            plugin=binding.name,
            revision_round=ctx.revision_round,
            data=started_data,
        )

        started_at = time.monotonic()
        try:
            async with asyncio.timeout(binding.timeout_seconds):
                raw_result = await binding.plugin.run(hook, plugin_ctx)

            if not isinstance(raw_result, StageResult):
                raise TypeError(
                    f"plugin {binding.name!r} returned {type(raw_result).__name__}, "
                    "expected StageResult"
                )
            for artifact in raw_result.artifacts:
                self._layout.relpath(self._layout.workspace_dir / artifact.path)

            duration_ms = int((time.monotonic() - started_at) * 1000)
            result = raw_result.model_copy(
                update={
                    "plugin_name": binding.name,
                    "hook": hook,
                    "revision_round": ctx.revision_round,
                    "iteration": iteration,
                    "duration_ms": duration_ms,
                }
            )
            result_path = self._layout.write_stage_result(result)
            completed_data: dict[str, Any] = {
                "status": result.status,
                "duration_ms": duration_ms,
                "summary": result.summary,
                "target_hypotheses": list(result.target_hypotheses),
                "artifacts": [a.model_dump(mode="json") for a in result.artifacts],
                "result_path": self._layout.relpath(result_path),
            }
            if iteration is not None:
                completed_data["iteration"] = iteration
            self._event_sink.emit(
                "stage_completed",
                hook=hook,
                plugin=binding.name,
                revision_round=ctx.revision_round,
                data=completed_data,
            )
            return result

        except TimeoutError as exc:
            duration_ms = int((time.monotonic() - started_at) * 1000)
            error_msg = f"Plugin {binding.name!r} timed out after {binding.timeout_seconds}s"
            result = StageResult(
                plugin_name=binding.name,
                hook=hook,
                revision_round=ctx.revision_round,
                iteration=iteration,
                status="timed_out",
                duration_ms=duration_ms,
                error=error_msg,
            )
            result_path = self._layout.write_stage_result(result)
            timeout_data: dict[str, Any] = {
                "duration_ms": duration_ms,
                "timeout_seconds": binding.timeout_seconds,
                "error": error_msg,
                "on_error": binding.on_error,
                "result_path": self._layout.relpath(result_path),
            }
            if iteration is not None:
                timeout_data["iteration"] = iteration
            self._event_sink.emit(
                "stage_timed_out",
                hook=hook,
                plugin=binding.name,
                revision_round=ctx.revision_round,
                data=timeout_data,
            )
            if binding.on_error == "abort":
                raise PluginTimeoutError(
                    error_msg,
                    plugin_name=binding.name,
                    hook=hook,
                    result=result,
                ) from exc
            logger.warning("%s (on_error=warn; continuing)", error_msg)
            return result

        except Exception as exc:
            duration_ms = int((time.monotonic() - started_at) * 1000)
            error_msg = f"{type(exc).__name__}: {exc}"
            result = StageResult(
                plugin_name=binding.name,
                hook=hook,
                revision_round=ctx.revision_round,
                iteration=iteration,
                status="error",
                duration_ms=duration_ms,
                error=error_msg,
            )
            result_path = self._layout.write_stage_result(result)
            failed_data: dict[str, Any] = {
                "duration_ms": duration_ms,
                "error": error_msg,
                "on_error": binding.on_error,
                "result_path": self._layout.relpath(result_path),
            }
            if iteration is not None:
                failed_data["iteration"] = iteration
            self._event_sink.emit(
                "stage_failed",
                hook=hook,
                plugin=binding.name,
                revision_round=ctx.revision_round,
                data=failed_data,
            )
            if binding.on_error == "abort":
                raise PluginExecutionError(
                    error_msg,
                    plugin_name=binding.name,
                    hook=hook,
                    result=result,
                ) from exc
            logger.warning(
                "Plugin %r failed on hook %r (on_error=warn; continuing): %s",
                binding.name,
                hook,
                error_msg,
                exc_info=True,
            )
            return result

    async def run_hook(self, hook: HookName, ctx: JobContext) -> list[StageResult]:
        """Run every enabled plugin subscribed to ``hook`` in declaration order."""
        bindings = self._registry.plugins_for_hook(hook)
        if not bindings:
            return []

        results: list[StageResult] = []
        for binding in bindings:
            results.append(await self._run_binding(binding, hook, ctx))
        return results

    def emit_safe(
        self,
        event: str,
        *,
        revision_round: int | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        """Emit an event without allowing I/O errors to mask caller error handling."""
        try:
            self._event_sink.emit(event, revision_round=revision_round, data=data)
        except Exception as exc:
            logger.warning("Failed to record %s event: %s", event, exc)

    def archive_report_if_present(self, version: int) -> None:
        """Archive ``final_report.md`` as ``report_v{version}.md`` when present on disk."""
        if not self._layout.report_path.is_file():
            return
        ref = self._layout.archive_report(version)
        self._event_sink.emit(
            "report_archived",
            revision_round=version,
            data={"version": version, "artifact": ref.model_dump(mode="json")},
        )
