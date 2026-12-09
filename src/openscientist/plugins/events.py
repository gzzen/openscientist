"""Append-only JSONL event sink for job and plugin execution timelines."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from openscientist.plugins.contracts import HookName
from openscientist.plugins.workspace import WorkspaceLayout


class EventRecord(BaseModel):
    """Single timeline entry persisted as one JSON line in ``events.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    seq: int = Field(ge=1)
    ts: datetime
    job_id: str = Field(min_length=1)
    event: str = Field(min_length=1)
    hook: HookName | None = None
    plugin: str | None = None
    revision_round: int | None = Field(default=None, ge=0)
    data: dict[str, Any] = Field(default_factory=dict)


def _read_events_file(events_path: Path, *, after_seq: int = 0) -> list[EventRecord]:
    if events_path.is_symlink():
        raise ValueError(f"refusing to read symlinked event log: {events_path}")
    if not events_path.exists():
        return []
    records: list[EventRecord] = []
    with events_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = EventRecord.model_validate_json(stripped)
            if record.seq > after_seq:
                records.append(record)
    return records


def read_events(workspace_dir: Path, *, after_seq: int = 0) -> list[EventRecord]:
    """Read persisted events from ``workspace_dir/events.jsonl`` with ``seq > after_seq``."""
    return _read_events_file(WorkspaceLayout(workspace_dir).events_path, after_seq=after_seq)


class EventSink:
    """Thread-safe append-only writer and reader for ``workspace_dir/events.jsonl``."""

    def __init__(self, workspace_dir: Path, job_id: str) -> None:
        if not job_id:
            raise ValueError("job_id must not be empty")
        self._layout = WorkspaceLayout(workspace_dir)
        self._job_id = job_id
        self._lock = threading.Lock()
        existing = _read_events_file(self._layout.events_path)
        self._next_seq = (max(record.seq for record in existing) + 1) if existing else 1

    @property
    def events_path(self) -> Path:
        return self._layout.events_path

    @property
    def job_id(self) -> str:
        return self._job_id

    def emit(
        self,
        event: str,
        *,
        hook: HookName | None = None,
        plugin: str | None = None,
        revision_round: int | None = None,
        data: dict[str, Any] | None = None,
    ) -> EventRecord:
        """Append a single event line to ``events.jsonl`` and flush immediately."""
        with self._lock:
            if self.events_path.is_symlink():
                raise ValueError(f"refusing to write symlinked event log: {self.events_path}")
            record = EventRecord(
                seq=self._next_seq,
                ts=datetime.now(UTC),
                job_id=self._job_id,
                event=event,
                hook=hook,
                plugin=plugin,
                revision_round=revision_round,
                data=dict(data) if data is not None else {},
            )
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(record.model_dump_json() + "\n")
                handle.flush()
            self._next_seq += 1
            return record

    def read_events(self, *, after_seq: int = 0) -> list[EventRecord]:
        """Return all recorded events with ``seq > after_seq``."""
        with self._lock:
            return _read_events_file(self.events_path, after_seq=after_seq)
