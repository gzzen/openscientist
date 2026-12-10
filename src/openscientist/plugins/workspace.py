"""Workspace layout conventions, report archiving, and stage result persistence."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any

from openscientist.job_container.identity import JOB_FILE_MODE
from openscientist.plugins.contracts import (
    LIVE_REPORT_FILENAME,
    ArtifactRef,
    HookName,
    JobContext,
    StageResult,
    validate_relative_path,
)

EVENTS_FILENAME = "events.jsonl"
STAGES_DIRNAME = "stages"
REPORTS_DIRNAME = "reports"
STAGE_RESULT_FILENAME = "result.json"

_PLUGIN_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ROUND_DIR_RE = re.compile(r"^round_([0-9]+)$")
_ITER_DIR_RE = re.compile(r"^iter_([1-9][0-9]*)$")


def validate_plugin_name(name: str) -> str:
    """Validate that ``name`` is a safe directory segment and not reserved."""
    if not _PLUGIN_NAME_RE.fullmatch(name) or name == REPORTS_DIRNAME:
        raise ValueError(
            f"invalid plugin name {name!r}: expected lowercase [a-z0-9][a-z0-9_-]{{0,63}} "
            f"and not {REPORTS_DIRNAME!r}"
        )
    return name


def _validate_non_negative(value: int, field_name: str) -> int:
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")
    return value


def _validate_positive(value: int, field_name: str) -> int:
    if value < 1:
        raise ValueError(f"{field_name} must be >= 1, got {value}")
    return value


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    """Atomically write ``data`` to ``dest`` via a same-directory temporary file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=dest.parent,
        prefix=f".{dest.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
        os.chmod(tmp_path, JOB_FILE_MODE)
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class WorkspaceLayout:
    """Canonical directory layout inside an OpenScientist ``job_dir``."""

    def __init__(self, workspace_dir: Path) -> None:
        self._workspace_dir = Path(workspace_dir)

    @property
    def workspace_dir(self) -> Path:
        return self._workspace_dir

    @property
    def events_path(self) -> Path:
        return self._workspace_dir / EVENTS_FILENAME

    @property
    def report_path(self) -> Path:
        return self._workspace_dir / LIVE_REPORT_FILENAME

    @property
    def stages_dir(self) -> Path:
        return self._workspace_dir / STAGES_DIRNAME

    @property
    def reports_dir(self) -> Path:
        return self.stages_dir / REPORTS_DIRNAME

    def report_version_path(self, version: int) -> Path:
        _validate_non_negative(version, "version")
        return self.reports_dir / f"report_v{version}.md"

    def stage_round_dir(self, plugin_name: str, revision_round: int) -> Path:
        validate_plugin_name(plugin_name)
        _validate_non_negative(revision_round, "revision_round")
        return self.stages_dir / plugin_name / f"round_{revision_round}"

    def stage_iteration_dir(self, plugin_name: str, iteration: int) -> Path:
        validate_plugin_name(plugin_name)
        _validate_positive(iteration, "iteration")
        return self.stages_dir / plugin_name / f"iter_{iteration}"

    def stage_dir_for(
        self,
        plugin_name: str,
        *,
        hook: HookName | None = None,
        revision_round: int = 0,
        iteration: int | None = None,
    ) -> Path:
        """Return the canonical stage directory for either an iteration- or round-scoped run."""
        if iteration is not None and hook in (None, "after_iteration"):
            return self.stage_iteration_dir(plugin_name, iteration)
        return self.stage_round_dir(plugin_name, revision_round)

    def stage_result_path(
        self,
        plugin_name: str,
        revision_round: int = 0,
        *,
        hook: HookName | None = None,
        iteration: int | None = None,
    ) -> Path:
        return (
            self.stage_dir_for(
                plugin_name,
                hook=hook,
                revision_round=revision_round,
                iteration=iteration,
            )
            / STAGE_RESULT_FILENAME
        )

    def relpath(self, path: Path) -> str:
        """Return a validated workspace-relative POSIX path, refusing escapes."""
        root = self._workspace_dir.resolve()
        candidate = path.resolve() if path.is_absolute() else (self._workspace_dir / path).resolve()
        if candidate == root or not candidate.is_relative_to(root):
            raise ValueError(f"path {path!r} escapes workspace {self._workspace_dir!r}")
        return validate_relative_path(candidate.relative_to(root).as_posix())

    def archive_report(self, version: int, *, source: Path | None = None) -> ArtifactRef:
        """Copy the live report to ``stages/reports/report_v{version}.md`` atomically."""
        dest = self.report_version_path(version)
        src = source if source is not None else self.report_path
        if src.is_symlink():
            raise ValueError(f"refusing to archive symlinked report: {src}")
        if not src.is_file():
            raise FileNotFoundError(f"report file not found: {src}")
        _atomic_write_bytes(dest, src.read_bytes())
        return ArtifactRef(
            path=self.relpath(dest),
            kind="report_version",
            label=f"Report v{version}",
            mime_type="text/markdown",
        )

    def write_stage_result(self, result: StageResult) -> Path:
        """Persist ``result`` atomically as ``stages/<plugin>/(round_<k>|iter_<n>)/result.json``."""
        dest = self.stage_result_path(
            result.plugin_name,
            result.revision_round,
            hook=result.hook,
            iteration=result.iteration,
        )
        payload = (result.model_dump_json(indent=2) + "\n").encode("utf-8")
        _atomic_write_bytes(dest, payload)
        return dest

    def load_stage_results(self) -> list[StageResult]:
        """Load all persisted ``result.json`` stage manifests sorted by round, iteration, and plugin."""
        if self.stages_dir.is_symlink() or not self.stages_dir.is_dir():
            return []

        results: list[StageResult] = []
        for plugin_entry in sorted(self.stages_dir.iterdir(), key=lambda p: p.name):
            if (
                plugin_entry.name == REPORTS_DIRNAME
                or plugin_entry.is_symlink()
                or not plugin_entry.is_dir()
            ):
                continue
            for entry in sorted(plugin_entry.iterdir(), key=lambda p: p.name):
                if (
                    entry.is_symlink()
                    or not entry.is_dir()
                    or (
                        _ROUND_DIR_RE.fullmatch(entry.name) is None
                        and _ITER_DIR_RE.fullmatch(entry.name) is None
                    )
                ):
                    continue
                result_file = entry / STAGE_RESULT_FILENAME
                if result_file.is_symlink() or not result_file.is_file():
                    continue
                results.append(StageResult.model_validate_json(result_file.read_text("utf-8")))

        results.sort(key=lambda item: (item.revision_round, item.iteration or 0, item.plugin_name))
        return results


def archive_report(workspace_dir: Path, version: int) -> ArtifactRef:
    """Archive ``workspace_dir/final_report.md`` as ``stages/reports/report_v{version}.md``."""
    return WorkspaceLayout(workspace_dir).archive_report(version)


def build_job_context(
    job_id: str,
    workspace_dir: Path,
    revision_round: int = 0,
    *,
    report_path: Path | None = None,
    knowledge_state_path: Path | None = None,
    stage_dir: Path | None = None,
    research_question: str = "",
    metadata: dict[str, Any] | None = None,
) -> JobContext:
    """Construct a ``JobContext`` aligned with ``WorkspaceLayout`` conventions."""
    layout = WorkspaceLayout(workspace_dir)
    return JobContext(
        job_id=job_id,
        workspace_dir=layout.workspace_dir,
        revision_round=revision_round,
        report_path=report_path if report_path is not None else layout.report_path,
        knowledge_state_path=knowledge_state_path,
        stage_dir=stage_dir,
        research_question=research_question,
        metadata=dict(metadata) if metadata is not None else {},
    )
