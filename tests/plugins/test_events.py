"""Tests for openscientist.plugins.events."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from openscientist.plugins.events import EventRecord, EventSink, read_events


def test_event_sink_emits_monotonic_ndjson_and_reads_back(tmp_path: Path) -> None:
    sink = EventSink(tmp_path, job_id="job-1")
    assert sink.job_id == "job-1"
    assert sink.events_path == tmp_path / "events.jsonl"
    assert sink.read_events() == []

    first = sink.emit("job_started", data={"max_iterations": 5})
    second = sink.emit(
        "stage_started",
        hook="after_report",
        plugin="review_agent",
        revision_round=0,
        data={"stage_dir": "stages/review_agent/round_0"},
    )

    assert first.seq == 1
    assert second.seq == 2
    assert first.ts.tzinfo is not None

    lines = sink.events_path.read_text("utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["seq"] == 1
    assert json.loads(lines[1])["plugin"] == "review_agent"

    all_events = sink.read_events()
    assert all_events == [first, second]
    assert sink.read_events(after_seq=1) == [second]
    assert read_events(tmp_path, after_seq=1) == [second]
    assert read_events(tmp_path, after_seq=2) == []


def test_event_sink_resumes_sequence_across_instances(tmp_path: Path) -> None:
    sink_a = EventSink(tmp_path, job_id="job-resume")
    sink_a.emit("job_started")
    sink_a.emit("report_archived", revision_round=0)

    sink_b = EventSink(tmp_path, job_id="job-resume")
    third = sink_b.emit("job_completed", revision_round=0)
    assert third.seq == 3
    assert [e.seq for e in read_events(tmp_path)] == [1, 2, 3]


def test_event_sink_concurrent_emits_produce_valid_unique_sequences(tmp_path: Path) -> None:
    sink = EventSink(tmp_path, job_id="job-concurrent")

    def _worker(idx: int) -> EventRecord:
        return sink.emit("tick", data={"idx": idx})

    with ThreadPoolExecutor(max_workers=8) as pool:
        emitted = list(pool.map(_worker, range(40)))

    assert sorted(r.seq for r in emitted) == list(range(1, 41))
    persisted = read_events(tmp_path)
    assert len(persisted) == 40
    assert [r.seq for r in persisted] == list(range(1, 41))


def test_event_sink_rejects_empty_job_id_and_symlink(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="job_id must not be empty"):
        EventSink(tmp_path, job_id="")

    outside = tmp_path.parent / f"{tmp_path.name}_events_outside.jsonl"
    outside.write_text("", encoding="utf-8")
    try:
        (tmp_path / "events.jsonl").symlink_to(outside)
        with pytest.raises(ValueError, match="symlinked event log"):
            EventSink(tmp_path, job_id="job-sym")
        with pytest.raises(ValueError, match="symlinked event log"):
            read_events(tmp_path)
    finally:
        outside.unlink(missing_ok=True)
