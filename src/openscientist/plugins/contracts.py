"""Core data contracts, plugin protocol, and exceptions for lifecycle hooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

LIVE_REPORT_FILENAME = "final_report.md"

HookName = Literal[
    "on_job_start",
    "after_iteration",
    "before_report",
    "after_report",
    "on_job_complete",
]

StageStatus = Literal["pass", "revise", "warn", "error", "timed_out", "skipped"]

ArtifactKind = Literal[
    "markdown_review",
    "report_version",
    "structured_json",
    "plot",
    "approval_gate",
    "iteration_summary",
]

OnErrorPolicy = Literal["warn", "abort"]


def validate_relative_path(path: str) -> str:
    """Validate that ``path`` is a safe, normalized workspace-relative POSIX path.

    Refuses absolute paths, backslashes, NUL bytes, empty segments, and ``.`` or
    ``..`` traversal segments so artifact references cannot escape ``job_dir``.
    """
    if not path or "\x00" in path or "\\" in path or path.startswith("/"):
        raise ValueError(f"unsafe relative artifact path: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"unsafe relative artifact path: {path!r}")
    return path


def _default_report_path(data: dict[str, Any]) -> Path:
    return Path(data["workspace_dir"]) / LIVE_REPORT_FILENAME


class ArtifactRef(BaseModel):
    """Reference to a workspace-relative artifact produced by a stage or hook."""

    model_config = ConfigDict(extra="forbid")

    path: str
    kind: ArtifactKind
    label: str = ""
    mime_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        return validate_relative_path(value)


class JobContext(BaseModel):
    """Runtime context passed to lifecycle hook plugins."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1)
    workspace_dir: Path
    revision_round: int = Field(default=0, ge=0)
    report_path: Path = Field(default_factory=_default_report_path)
    knowledge_state_path: Path | None = None
    stage_dir: Path | None = None
    research_question: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class StageResult(BaseModel):
    """Structured outcome returned by a StagePlugin and persisted to result.json."""

    model_config = ConfigDict(extra="forbid")

    plugin_name: str = ""
    hook: HookName | None = None
    revision_round: int = Field(default=0, ge=0)
    iteration: int | None = Field(default=None, ge=1)
    status: StageStatus
    summary: str = ""
    target_hypotheses: list[str] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    duration_ms: int | None = Field(default=None, ge=0)
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class StagePlugin(Protocol):
    """Contract implemented by all lifecycle hook plugins."""

    name: str
    hooks: tuple[HookName, ...]

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult: ...


class PluginError(Exception):
    """Base exception for the OpenScientist plugin subsystem."""


class PluginConfigError(PluginError):
    """Raised when pipeline.toml or plugin registration is invalid."""


class PluginExecutionError(PluginError):
    """Raised when a plugin fails under ``on_error="abort"``."""

    def __init__(
        self,
        message: str,
        *,
        plugin_name: str,
        hook: HookName,
        result: StageResult | None = None,
    ) -> None:
        super().__init__(message)
        self.plugin_name = plugin_name
        self.hook = hook
        self.result = result


class PluginTimeoutError(PluginExecutionError):
    """Raised when a plugin exceeds its execution timeout under ``on_error="abort"``."""
