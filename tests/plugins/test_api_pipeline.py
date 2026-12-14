"""Tests for Milestone 4 headless pipeline API, SSE events, stages, and artifact endpoints."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from openscientist.api.auth import get_current_user_from_api_key
from openscientist.api.endpoints import job_pipeline, jobs
from openscientist.api.router import api_router
from openscientist.database.models import Job, User
from openscientist.database.rls import set_current_user, use_app_role
from openscientist.database.session import get_session, thread_safe_user_session
from openscientist.knowledge_state import KnowledgeState
from openscientist.plugins import (
    BUILTIN_PLUGINS,
    BUILTIN_PROFILES,
    ArtifactRef,
    EventSink,
    HookName,
    JobContext,
    PipelineConfig,
    PluginConfigError,
    StageResult,
    WorkspaceLayout,
    archive_report,
    dump_pipeline_toml,
    install_job_pipeline_config,
    load_pipeline_config,
    resolve_api_pipeline_config,
)


def _build_app(db_session: AsyncSession, user: User) -> FastAPI:
    app = FastAPI()

    async def override_get_session():
        await use_app_role(db_session)
        await set_current_user(db_session, user.id)
        yield db_session

    async def override_get_user() -> User:
        return user

    app.dependency_overrides[get_session] = override_get_session
    app.dependency_overrides[get_current_user_from_api_key] = override_get_user
    app.include_router(api_router)
    return app


@pytest_asyncio.fixture
async def api_users(db_session: AsyncSession) -> tuple[User, User]:
    owner = User(
        email=f"m4-owner-{uuid.uuid4().hex[:10]}@example.com",
        name="M4 Owner",
        is_approved=True,
    )
    other = User(
        email=f"m4-other-{uuid.uuid4().hex[:10]}@example.com",
        name="M4 Other",
        is_approved=True,
    )
    db_session.add_all([owner, other])
    await db_session.commit()
    await db_session.refresh(owner)
    await db_session.refresh(other)
    return owner, other


def _parse_sse_frames(body: str) -> list[dict[str, str]]:
    frames: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in body.splitlines():
        if not line:
            if current:
                frames.append(current)
                current = {}
            continue
        if line.startswith(":"):
            continue
        key, _, value = line.partition(":")
        current[key.strip()] = value.lstrip()
    if current:
        frames.append(current)
    return frames


# ── Profiles & TOML serialization tests ──


@pytest.mark.parametrize(
    "profile", ["stock", "review", "strict_review", "interactive", "interactive_review"]
)
def test_builtin_profiles_round_trip_through_toml(tmp_path: Path, profile: str) -> None:
    cfg = resolve_api_pipeline_config(profile=profile)
    assert cfg is not None
    toml_text = dump_pipeline_toml(cfg)
    dest = tmp_path / "pipeline.toml"
    dest.write_text(toml_text, encoding="utf-8")
    reloaded = load_pipeline_config(path=dest, missing_ok=False)
    assert reloaded == cfg


def test_resolve_api_pipeline_config_merges_and_enforces_security_bounds(tmp_path: Path) -> None:
    assert resolve_api_pipeline_config() is None

    merged = resolve_api_pipeline_config(
        profile="review",
        overrides={
            "pipeline": {"max_revision_rounds": 3},
            "plugins": [
                {
                    "name": "review_agent",
                    "enabled": True,
                    "config": {"model": "deepseek-v4-pro", "temperature": 0.0},
                }
            ],
        },
    )
    assert merged is not None
    assert merged.pipeline.max_revision_rounds == 3
    assert merged.pipeline.max_revision_iterations == 2
    assert merged.plugins[0].config["rubric"] == "standard"
    assert merged.plugins[0].config["model"] == "deepseek-v4-pro"

    dest = install_job_pipeline_config(tmp_path, config=merged)
    assert dest == tmp_path / "pipeline.toml"
    assert load_pipeline_config(workspace_dir=tmp_path) == merged

    # Security rejections
    with pytest.raises(PluginConfigError, match="unknown pipeline_profile"):
        resolve_api_pipeline_config(profile="nonexistent")

    with pytest.raises(PluginConfigError, match="custom 'target'"):
        resolve_api_pipeline_config(
            overrides={"plugins": [{"name": "review_agent", "target": "os:system"}]}
        )

    with pytest.raises(PluginConfigError, match="allowed built-in plugin"):
        resolve_api_pipeline_config(overrides={"plugins": [{"name": "arbitrary_plugin"}]})

    with pytest.raises(PluginConfigError, match="cannot be set via the API"):
        resolve_api_pipeline_config(
            overrides={
                "plugins": [
                    {
                        "name": "review_agent",
                        "config": {"base_url": "http://169.254.169.254"},
                    }
                ]
            }
        )

    with pytest.raises(PluginConfigError, match="cannot be set via the API"):
        resolve_api_pipeline_config(
            overrides={
                "plugins": [
                    {
                        "name": "review_agent",
                        "config": {"api_key_env": "OPENSCIENTIST_SECRET_KEY"},
                    }
                ]
            }
        )

    with pytest.raises(PluginConfigError, match="max_revision_rounds"):
        resolve_api_pipeline_config(overrides={"pipeline": {"max_revision_rounds": 99}})


# ── POST /api/v1/jobs with pipeline_profile & pipeline_config ──


@pytest.mark.asyncio
async def test_post_jobs_accepts_pipeline_profile_and_config_and_rejects_unsafe(
    db_session: AsyncSession,
    api_users: tuple[User, User],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, _ = api_users
    captured_configs: list[PipelineConfig | None] = []

    async def fake_create_job(**kwargs: Any) -> None:
        job_id = kwargs["job_id"]
        pipeline_cfg = kwargs.get("pipeline_config")
        captured_configs.append(pipeline_cfg)
        job_dir = tmp_path / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        install_job_pipeline_config(job_dir, config=pipeline_cfg)
        job = Job(
            id=uuid.UUID(job_id),
            owner_id=owner.id,
            research_question=kwargs["research_question"],
            status="pending",
            max_iterations=kwargs["max_iterations"],
            current_iteration=0,
        )
        db_session.add(job)
        await db_session.commit()

    fake_manager = MagicMock()
    fake_manager.create_job = fake_create_job
    monkeypatch.setattr(jobs, "_get_job_manager", lambda: fake_manager)

    app = _build_app(db_session, owner)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/jobs",
            json={
                "research_question": "Does X regulate Y?",
                "pipeline_profile": "strict_review",
                "pipeline_config": {
                    "plugins": [
                        {
                            "name": "review_agent",
                            "config": {"model": "deepseek-v4-pro"},
                        }
                    ]
                },
            },
        )
        assert resp.status_code == 201, resp.text
        created_id = resp.json()["id"]
        persisted = load_pipeline_config(workspace_dir=tmp_path / created_id)
        assert persisted.pipeline.max_revision_rounds == 2
        assert persisted.plugins[0].name == "review_agent"
        assert persisted.plugins[0].enabled is True
        assert persisted.plugins[0].config["rubric"] == "strict"
        assert persisted.plugins[0].config["model"] == "deepseek-v4-pro"

        # Multipart form submission with JSON pipeline_config string
        mp_resp = await client.post(
            "/api/v1/jobs",
            data={
                "research_question": "Multipart pipeline override?",
                "pipeline_profile": "review",
                "pipeline_config": json.dumps({"pipeline": {"max_revision_rounds": 2}}),
            },
        )
        assert mp_resp.status_code == 201, mp_resp.text
        mp_cfg = load_pipeline_config(workspace_dir=tmp_path / mp_resp.json()["id"])
        assert mp_cfg.pipeline.max_revision_rounds == 2
        assert mp_cfg.plugins[0].config["rubric"] == "standard"

        # Unsafe target override is rejected with 400
        bad_resp = await client.post(
            "/api/v1/jobs",
            json={
                "research_question": "Unsafe?",
                "pipeline_config": {
                    "plugins": [{"name": "review_agent", "target": "os:system"}],
                },
            },
        )
        assert bad_resp.status_code == 400
        assert "target" in bad_resp.json()["detail"]


# ── GET /api/v1/jobs/{id}/events (SSE) ──


@pytest.mark.asyncio
async def test_sse_events_streams_backlog_resumes_with_last_event_id_and_enforces_auth(
    db_session: AsyncSession,
    api_users: tuple[User, User],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, other = api_users
    job = Job(
        owner_id=owner.id,
        research_question="SSE test job",
        status="completed",
        max_iterations=2,
        current_iteration=2,
    )
    db_session.add(job)
    await db_session.commit()
    await db_session.refresh(job)

    job_dir = tmp_path / str(job.id)
    job_dir.mkdir(parents=True, exist_ok=True)
    sink = EventSink(job_dir, job_id=str(job.id))
    sink.emit("job_started", data={"max_iterations": 2})
    sink.emit("stage_started", hook="after_report", plugin="review_agent", revision_round=0)
    sink.emit("job_completed", revision_round=0, data={"status": "completed"})

    monkeypatch.setattr(job_pipeline, "_get_jobs_dir", lambda: tmp_path)

    owner_app = _build_app(db_session, owner)
    async with AsyncClient(
        transport=ASGITransport(app=owner_app), base_url="http://test"
    ) as client:
        resp = await client.get(f"/api/v1/jobs/{job.id}/events")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        frames = _parse_sse_frames(resp.text)
        assert [(f["id"], f["event"]) for f in frames] == [
            ("1", "job_started"),
            ("2", "stage_started"),
            ("3", "job_completed"),
        ]
        assert json.loads(frames[1]["data"])["plugin"] == "review_agent"

        # Reconnect with Last-Event-ID resumes strictly after seq=2
        resume_resp = await client.get(
            f"/api/v1/jobs/{job.id}/events",
            headers={"Last-Event-ID": "2"},
        )
        assert resume_resp.status_code == 200
        resumed = _parse_sse_frames(resume_resp.text)
        assert [(f["id"], f["event"]) for f in resumed] == [("3", "job_completed")]

        # Invalid Last-Event-ID returns 400
        bad_hdr = await client.get(
            f"/api/v1/jobs/{job.id}/events",
            headers={"Last-Event-ID": "not-an-int"},
        )
        assert bad_hdr.status_code == 400

    # Other user cannot read private job events
    other_app = _build_app(db_session, other)
    async with AsyncClient(
        transport=ASGITransport(app=other_app), base_url="http://test"
    ) as client:
        denied = await client.get(f"/api/v1/jobs/{job.id}/events")
        assert denied.status_code == 404


@pytest.mark.asyncio
async def test_sse_events_live_tails_active_job_until_terminal_event(
    db_session: AsyncSession,
    api_users: tuple[User, User],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, _ = api_users
    job = Job(
        owner_id=owner.id,
        research_question="Live SSE job",
        status="running",
        max_iterations=1,
        current_iteration=1,
    )
    db_session.add(job)
    await db_session.commit()
    await db_session.refresh(job)

    job_dir = tmp_path / str(job.id)
    job_dir.mkdir(parents=True, exist_ok=True)
    sink = EventSink(job_dir, job_id=str(job.id))
    sink.emit("job_started")

    monkeypatch.setattr(job_pipeline, "_get_jobs_dir", lambda: tmp_path)
    monkeypatch.setattr(job_pipeline, "SSE_POLL_INTERVAL_SECONDS", 0.02)

    async def writer() -> None:
        await asyncio.sleep(0.05)
        sink.emit("stage_completed", hook="after_report", plugin="review_agent", revision_round=0)
        await asyncio.sleep(0.05)
        sink.emit("job_completed", revision_round=0)

    owner_app = _build_app(db_session, owner)
    async with AsyncClient(
        transport=ASGITransport(app=owner_app), base_url="http://test"
    ) as client:
        writer_task = asyncio.create_task(writer())
        resp = await client.get(f"/api/v1/jobs/{job.id}/events")
        await writer_task

    assert resp.status_code == 200
    frames = _parse_sse_frames(resp.text)
    assert [(f["id"], f["event"]) for f in frames] == [
        ("1", "job_started"),
        ("2", "stage_completed"),
        ("3", "job_completed"),
    ]


# ── GET /api/v1/jobs/{id}/stages & GET /api/v1/jobs/{id}/artifacts/{rel_path} ──


@pytest.mark.asyncio
async def test_stages_and_artifacts_endpoints_serve_manifests_and_enforce_security(
    db_session: AsyncSession,
    api_users: tuple[User, User],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, other = api_users
    job = Job(
        owner_id=owner.id,
        research_question="Stages & artifacts job",
        status="completed",
        max_iterations=2,
        current_iteration=2,
        is_public=True,
    )
    db_session.add(job)
    await db_session.commit()
    await db_session.refresh(job)

    job_dir = tmp_path / str(job.id)
    job_dir.mkdir(parents=True, exist_ok=True)
    layout = WorkspaceLayout(job_dir)

    # Create archived v0, revised v1, review critique, stage manifests, plot, and private upload.
    (job_dir / "final_report.md").write_text("# Report v0\n", encoding="utf-8")
    archive_report(job_dir, version=0)
    (job_dir / "final_report.md").write_text("# Report v1\n", encoding="utf-8")
    archive_report(job_dir, version=1)

    r0_dir = layout.stage_round_dir("review_agent", 0)
    r0_dir.mkdir(parents=True, exist_ok=True)
    critique = r0_dir / "review_critique.md"
    critique.write_text("# Critique\n\nCheck H2.\n", encoding="utf-8")
    layout.write_stage_result(
        StageResult(
            plugin_name="review_agent",
            hook="after_report",
            revision_round=0,
            status="revise",
            summary="Check H2.",
            target_hypotheses=["H2"],
            artifacts=[
                ArtifactRef(
                    path="stages/review_agent/round_0/review_critique.md",
                    kind="markdown_review",
                    label="Review Critique",
                    mime_type="text/markdown",
                )
            ],
        )
    )
    layout.write_stage_result(
        StageResult(
            plugin_name="review_agent",
            hook="after_report",
            revision_round=1,
            status="pass",
            summary="All issues addressed.",
        )
    )

    plots_dir = job_dir / "plots"
    plots_dir.mkdir()
    (plots_dir / "fig1.png").write_bytes(b"\x89PNG\r\n\x1a\nfake-png")

    data_dir = job_dir / "data"
    data_dir.mkdir()
    (data_dir / "upload.csv").write_text("x,y\n1,2\n", encoding="utf-8")

    # Plant internal excluded file and an escaping symlink.
    (job_dir / ".codex").mkdir()
    (job_dir / ".codex" / "config.toml").write_text("secret = 1\n", encoding="utf-8")
    outside_secret = tmp_path / "host_secret.txt"
    outside_secret.write_text("TOP_SECRET", encoding="utf-8")
    (job_dir / "leak.md").symlink_to(outside_secret)

    monkeypatch.setattr(job_pipeline, "_get_jobs_dir", lambda: tmp_path)

    owner_app = _build_app(db_session, owner)
    async with AsyncClient(
        transport=ASGITransport(app=owner_app), base_url="http://test"
    ) as client:
        stages_resp = await client.get(f"/api/v1/jobs/{job.id}/stages")
        assert stages_resp.status_code == 200
        body = stages_resp.json()
        assert body["job_id"] == str(job.id)
        assert body["live_report_path"] == "final_report.md"
        assert [v["version"] for v in body["report_versions"]] == [0, 1]
        assert [v["path"] for v in body["report_versions"]] == [
            "stages/reports/report_v0.md",
            "stages/reports/report_v1.md",
        ]
        assert [r["revision_round"] for r in body["rounds"]] == [0, 1]
        assert body["rounds"][0]["stages"][0]["status"] == "revise"
        assert body["rounds"][0]["stages"][0]["target_hypotheses"] == ["H2"]
        assert body["rounds"][1]["stages"][0]["status"] == "pass"

        # Fetch markdown review, archived reports, and PNG plot
        md_resp = await client.get(
            f"/api/v1/jobs/{job.id}/artifacts/stages/review_agent/round_0/review_critique.md"
        )
        assert md_resp.status_code == 200
        assert md_resp.headers["content-type"].startswith("text/markdown")
        assert "Check H2." in md_resp.text

        v0_resp = await client.get(f"/api/v1/jobs/{job.id}/artifacts/stages/reports/report_v0.md")
        v1_resp = await client.get(f"/api/v1/jobs/{job.id}/artifacts/stages/reports/report_v1.md")
        assert v0_resp.status_code == 200 and "# Report v0" in v0_resp.text
        assert v1_resp.status_code == 200 and "# Report v1" in v1_resp.text

        plot_resp = await client.get(f"/api/v1/jobs/{job.id}/artifacts/plots/fig1.png")
        assert plot_resp.status_code == 200
        assert plot_resp.headers["content-type"] == "image/png"
        assert plot_resp.content.startswith(b"\x89PNG")

        # Owner can download uploaded data
        owner_data = await client.get(f"/api/v1/jobs/{job.id}/artifacts/data/upload.csv")
        assert owner_data.status_code == 200

        # Excluded internals, symlinks, and traversal all return 404
        assert (
            await client.get(f"/api/v1/jobs/{job.id}/artifacts/.codex/config.toml")
        ).status_code == 404
        assert (await client.get(f"/api/v1/jobs/{job.id}/artifacts/leak.md")).status_code == 404
        assert (
            await client.get(f"/api/v1/jobs/{job.id}/artifacts/stages/../../host_secret.txt")
        ).status_code == 404

    # Public reader sees stages + review critiques + report versions, but NOT owner uploads
    public_app = _build_app(db_session, other)
    async with AsyncClient(
        transport=ASGITransport(app=public_app), base_url="http://test"
    ) as client:
        assert (await client.get(f"/api/v1/jobs/{job.id}/stages")).status_code == 200
        assert (
            await client.get(
                f"/api/v1/jobs/{job.id}/artifacts/stages/review_agent/round_0/review_critique.md"
            )
        ).status_code == 200
        assert (
            await client.get(f"/api/v1/jobs/{job.id}/artifacts/stages/reports/report_v0.md")
        ).status_code == 200
        assert (
            await client.get(f"/api/v1/jobs/{job.id}/artifacts/data/upload.csv")
        ).status_code == 404


@pytest.mark.asyncio
async def test_fetch_job_status_uses_app_role_and_enforces_rls(
    test_engine: AsyncEngine,
) -> None:
    """SSE status polling must switch to openscientist_app and enforce RLS."""
    async with AsyncSession(test_engine, expire_on_commit=False) as session:
        owner = User(
            email=f"sse-owner-{uuid.uuid4().hex[:10]}@example.com",
            name="SSE Owner",
            is_approved=True,
        )
        stranger = User(
            email=f"sse-stranger-{uuid.uuid4().hex[:10]}@example.com",
            name="SSE Stranger",
            is_approved=True,
        )
        session.add_all([owner, stranger])
        await session.flush()
        job = Job(
            owner_id=owner.id,
            research_question="SSE RLS status poll test",
            status="running",
        )
        session.add(job)
        await session.commit()

    try:
        assert await job_pipeline._fetch_job_status(job.id, owner.id) == "running"
        assert await job_pipeline._fetch_job_status(job.id, stranger.id) is None
    finally:
        async with test_engine.begin() as conn:
            await conn.execute(text("DELETE FROM jobs WHERE id = :id"), {"id": job.id})
            await conn.execute(
                text("DELETE FROM users WHERE id = ANY(:ids)"),
                {"ids": [owner.id, stranger.id]},
            )


@pytest.mark.asyncio
async def test_sse_emits_ephemeral_knowledge_updated_on_snapshot_diff(
    test_engine: AsyncEngine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SSE emits ephemeral knowledge_updated frames (without id) when KnowledgeState/plots change."""
    async with AsyncSession(test_engine, expire_on_commit=False) as session:
        owner = User(
            email=f"sse-ks-owner-{uuid.uuid4().hex[:10]}@example.com",
            name="SSE KS Owner",
            is_approved=True,
        )
        stranger = User(
            email=f"sse-ks-stranger-{uuid.uuid4().hex[:10]}@example.com",
            name="SSE KS Stranger",
            is_approved=True,
        )
        session.add_all([owner, stranger])
        await session.flush()
        job = Job(
            owner_id=owner.id,
            research_question="Live knowledge update SSE test",
            status="running",
            max_iterations=2,
            current_iteration=1,
        )
        session.add(job)
        await session.commit()

    job_dir = tmp_path / str(job.id)
    (job_dir / "provenance").mkdir(parents=True, exist_ok=True)
    sink = EventSink(job_dir, job_id=str(job.id))
    sink.emit("job_started")

    monkeypatch.setattr(job_pipeline, "_get_jobs_dir", lambda: tmp_path)
    monkeypatch.setattr(job_pipeline, "SSE_POLL_INTERVAL_SECONDS", 0.02)
    monkeypatch.setattr(job_pipeline, "SSE_DB_STATUS_CHECK_SECONDS", 0.05)

    # RLS check on _fetch_live_snapshot directly
    try:
        owner_snap = await job_pipeline._fetch_live_snapshot(job.id, owner.id, job_dir)
        assert owner_snap is not None
        assert owner_snap.status == "running"
        assert await job_pipeline._fetch_live_snapshot(job.id, stranger.id, job_dir) is None

        app = FastAPI()

        async def override_get_session():
            async with thread_safe_user_session(owner.id) as user_session:
                yield user_session

        async def override_get_user() -> User:
            return owner

        app.dependency_overrides[get_session] = override_get_session
        app.dependency_overrides[get_current_user_from_api_key] = override_get_user
        app.include_router(api_router)

        async def mutator() -> None:
            await asyncio.sleep(0.08)
            async with AsyncSession(test_engine, expire_on_commit=False) as writer_session:
                ks = await KnowledgeState.load_from_database(str(job.id), writer_session)
                ks.add_hypothesis("H1 live hypothesis")
                ks.add_finding("F1 live finding", "p < 0.01")
                ks.log_analysis(action="execute_code", description="Live run", output="42")
                ks.set_agent_status("Running live analysis")
                await ks.save_to_database(str(job.id), writer_session)
            (job_dir / "provenance" / "live_plot.png").write_bytes(b"\x89PNG\r\n\x1a\n")

            await asyncio.sleep(0.12)
            async with test_engine.begin() as conn:
                await conn.execute(
                    text("UPDATE jobs SET status = 'completed' WHERE id = :id"),
                    {"id": job.id},
                )
            sink.emit("job_completed", data={"status": "completed"})

        task = asyncio.create_task(mutator())
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(f"/api/v1/jobs/{job.id}/events")
        await task

        assert resp.status_code == 200, resp.text
        frames = _parse_sse_frames(resp.text)

        # Durable events keep monotonic integer IDs
        durable = [f for f in frames if f.get("event") != "knowledge_updated"]
        assert [(f["id"], f["event"]) for f in durable] == [
            ("1", "job_started"),
            ("2", "job_completed"),
        ]

        # Ephemeral knowledge_updated frames omit 'id' and report changed sections + counts
        ks_frames = [f for f in frames if f.get("event") == "knowledge_updated"]
        assert len(ks_frames) >= 1
        assert all("id" not in f for f in ks_frames)
        last_ks_payload = json.loads(ks_frames[-1]["data"])
        all_changed = {
            section for f in ks_frames for section in json.loads(f["data"]).get("changed", [])
        }
        assert {"hypotheses", "findings", "actions", "visualizations", "agent_status"}.issubset(
            all_changed
        )
        assert last_ks_payload["counts"]["hypotheses"] == 1
        assert last_ks_payload["counts"]["findings"] == 1
        assert last_ks_payload["counts"]["actions"] == 1
        assert last_ks_payload["counts"]["visualizations"] == 1
    finally:
        async with test_engine.begin() as conn:
            await conn.execute(text("DELETE FROM jobs WHERE id = :id"), {"id": job.id})
            await conn.execute(
                text("DELETE FROM users WHERE id = ANY(:ids)"),
                {"ids": [owner.id, stranger.id]},
            )


def test_feedback_timeout_settings_round_trip_and_api_cap() -> None:
    cfg = resolve_api_pipeline_config(
        overrides={
            "pipeline": {
                "feedback_timeout_seconds": 1800,
                "on_feedback_timeout": "finish",
            }
        }
    )
    assert cfg is not None
    assert cfg.pipeline.feedback_timeout_seconds == 1800
    assert cfg.pipeline.on_feedback_timeout == "finish"

    toml_text = dump_pipeline_toml(cfg)
    assert "feedback_timeout_seconds = 1800" in toml_text
    assert 'on_feedback_timeout = "finish"' in toml_text

    with pytest.raises(PluginConfigError, match="feedback_timeout_seconds"):
        resolve_api_pipeline_config(overrides={"pipeline": {"feedback_timeout_seconds": 999_999}})

    with pytest.raises(PluginConfigError, match="base_url"):
        resolve_api_pipeline_config(
            profile="interactive",
            overrides={
                "plugins": [
                    {"name": "iteration_summary", "config": {"base_url": "http://169.254.169.254"}}
                ]
            },
        )


@pytest.mark.asyncio
async def test_stages_endpoint_loads_iter_and_round_manifests(
    db_session: AsyncSession,
    api_users: tuple[User, User],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, _ = api_users
    job = Job(
        owner_id=owner.id,
        research_question="Iter + round stages",
        status="completed",
        max_iterations=2,
        current_iteration=2,
    )
    db_session.add(job)
    await db_session.commit()
    await db_session.refresh(job)

    job_dir = tmp_path / str(job.id)
    layout = WorkspaceLayout(job_dir)
    layout.write_stage_result(
        StageResult(
            plugin_name="iteration_summary",
            hook="after_iteration",
            revision_round=0,
            iteration=1,
            status="pass",
            summary="Iter 1 summary",
        )
    )
    layout.write_stage_result(
        StageResult(
            plugin_name="iteration_summary",
            hook="after_iteration",
            revision_round=0,
            iteration=2,
            status="pass",
            summary="Iter 2 summary",
        )
    )
    layout.write_stage_result(
        StageResult(
            plugin_name="review_agent",
            hook="after_report",
            revision_round=0,
            status="pass",
            summary="Approved",
        )
    )

    monkeypatch.setattr(job_pipeline, "_get_jobs_dir", lambda: tmp_path)
    app = _build_app(db_session, owner)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(f"/api/v1/jobs/{job.id}/stages")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert [(s["plugin_name"], s["iteration"], s["summary"]) for s in body["stages"]] == [
            ("review_agent", None, "Approved"),
            ("iteration_summary", 1, "Iter 1 summary"),
            ("iteration_summary", 2, "Iter 2 summary"),
        ]


# ── Pipeline Profiles discovery endpoints ──


@pytest.mark.asyncio
async def test_pipeline_profiles_endpoints_require_auth() -> None:
    app = FastAPI()
    app.include_router(api_router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        list_resp = await client.get("/api/v1/pipeline/profiles")
        assert list_resp.status_code == 401

        detail_resp = await client.get("/api/v1/pipeline/profiles/review")
        assert detail_resp.status_code == 401


@pytest.mark.asyncio
async def test_pipeline_profiles_list_and_detail_endpoints(
    db_session: AsyncSession,
    api_users: tuple[User, User],
) -> None:
    owner, _ = api_users
    app = _build_app(db_session, owner)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/pipeline/profiles")
        assert resp.status_code == 200, resp.text
        body = resp.json()

        expected_names = ["stock", "review", "strict_review", "interactive", "interactive_review"]
        assert body["total"] == len(expected_names)
        assert [p["name"] for p in body["profiles"]] == expected_names

        for profile in body["profiles"]:
            assert profile["label"]
            assert profile["description"]
            for plugin_entry in profile["config"]["plugins"]:
                assert "target" not in plugin_entry

            # Every advertised profile config must round-trip cleanly through API validation.
            resolved = resolve_api_pipeline_config(overrides=profile["config"])
            assert resolved == BUILTIN_PROFILES[profile["name"]]()

        # Single-profile lookup (including case normalization)
        review_resp = await client.get("/api/v1/pipeline/profiles/review")
        assert review_resp.status_code == 200, review_resp.text
        review_body = review_resp.json()
        assert review_body["name"] == "review"
        assert review_body["label"] == "Review"
        assert review_body["config"]["pipeline"]["max_revision_rounds"] == 1
        assert review_body["config"]["plugins"][0]["name"] == "review_agent"
        assert review_body["config"]["plugins"][0]["config"] == {"rubric": "standard"}

        upper_resp = await client.get("/api/v1/pipeline/profiles/STRICT_REVIEW")
        assert upper_resp.status_code == 200, upper_resp.text
        assert upper_resp.json()["name"] == "strict_review"

        missing_resp = await client.get("/api/v1/pipeline/profiles/nonexistent")
        assert missing_resp.status_code == 404


@pytest.mark.asyncio
async def test_pipeline_profiles_endpoint_discovers_newly_registered_profile(
    db_session: AsyncSession,
    api_users: tuple[User, User],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _custom_fast_profile() -> PipelineConfig:
        """Fast single-round preset for smoke testing."""
        return PipelineConfig()

    monkeypatch.setitem(BUILTIN_PROFILES, "custom_fast", _custom_fast_profile)

    owner, _ = api_users
    app = _build_app(db_session, owner)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        list_resp = await client.get("/api/v1/pipeline/profiles")
        assert list_resp.status_code == 200, list_resp.text
        body = list_resp.json()
        assert body["total"] == 6
        names = [p["name"] for p in body["profiles"]]
        assert "custom_fast" in names

        detail_resp = await client.get("/api/v1/pipeline/profiles/custom_fast")
        assert detail_resp.status_code == 200, detail_resp.text
        detail = detail_resp.json()
        assert detail["name"] == "custom_fast"
        assert detail["label"] == "Custom Fast"
        assert detail["description"] == "Fast single-round preset for smoke testing."
        assert detail["config"]["plugins"] == []


# ── Pipeline Plugins discovery endpoints & dynamic validation ──


@pytest.mark.asyncio
async def test_pipeline_plugins_endpoints_require_auth() -> None:
    app = FastAPI()
    app.include_router(api_router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        list_resp = await client.get("/api/v1/pipeline/plugins")
        assert list_resp.status_code == 401

        detail_resp = await client.get("/api/v1/pipeline/plugins/review_agent")
        assert detail_resp.status_code == 401


@pytest.mark.asyncio
async def test_pipeline_plugins_list_and_detail_endpoints(
    db_session: AsyncSession,
    api_users: tuple[User, User],
) -> None:
    owner, _ = api_users
    app = _build_app(db_session, owner)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/pipeline/plugins")
        assert resp.status_code == 200, resp.text
        body = resp.json()

        assert body["total"] == 2
        assert [p["name"] for p in body["plugins"]] == ["iteration_summary", "review_agent"]

        by_name = {p["name"]: p for p in body["plugins"]}
        assert by_name["iteration_summary"]["display_name"] == "Iteration Summary"
        assert by_name["iteration_summary"]["hooks"] == ["after_iteration"]
        assert by_name["review_agent"]["display_name"] == "Review Agent"
        assert by_name["review_agent"]["hooks"] == ["after_report"]

        for plugin in body["plugins"]:
            assert plugin["description"]
            schema = plugin["config_schema"]
            assert schema["type"] == "object"
            props = schema["properties"]
            assert "base_url" not in props
            assert "api_key_env" not in props
            assert "base_url" not in schema.get("required", [])
            assert "api_key_env" not in schema.get("required", [])

        assert set(by_name["review_agent"]["config_schema"]["properties"]["rubric"]["enum"]) == {
            "strict",
            "standard",
        }
        assert set(by_name["iteration_summary"]["config_schema"]["properties"]["mode"]["enum"]) == {
            "llm",
            "deterministic",
        }

        detail_resp = await client.get("/api/v1/pipeline/plugins/review_agent")
        assert detail_resp.status_code == 200, detail_resp.text
        assert detail_resp.json() == by_name["review_agent"]

        missing_resp = await client.get("/api/v1/pipeline/plugins/nonexistent")
        assert missing_resp.status_code == 404


@pytest.mark.asyncio
async def test_newly_registered_builtin_plugin_auto_discovers_and_validates(
    db_session: AsyncSession,
    api_users: tuple[User, User],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _CitationCheckConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")

        strict: bool = True
        min_sources: int = Field(default=2, ge=1)
        api_key_env: str | None = None
        host_secret_path: str

    class _CitationCheckPlugin:
        name = "citation_check"
        display_name: ClassVar[str] = "Citation Check"
        description: ClassVar[str] = "Verifies citations in the final report."
        hooks: tuple[HookName, ...] = ("after_report",)
        config_model: ClassVar[type[BaseModel]] = _CitationCheckConfig
        api_forbidden_config_keys: ClassVar[frozenset[str]] = frozenset({"host_secret_path"})

        async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
            return StageResult(plugin_name=self.name, hook=hook, status="pass")

    class _ZeroConfigPlugin:
        """Marks completed jobs with a verification banner."""

        name = "zero_config_marker"
        hooks: tuple[HookName, ...] = ("on_job_complete",)

        async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
            return StageResult(plugin_name=self.name, hook=hook, status="pass")

    monkeypatch.setitem(BUILTIN_PLUGINS, _CitationCheckPlugin.name, _CitationCheckPlugin)
    monkeypatch.setitem(BUILTIN_PLUGINS, _ZeroConfigPlugin.name, _ZeroConfigPlugin)

    owner, _ = api_users
    app = _build_app(db_session, owner)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        list_resp = await client.get("/api/v1/pipeline/plugins")
        assert list_resp.status_code == 200, list_resp.text
        body = list_resp.json()
        assert body["total"] == 4
        by_name = {p["name"]: p for p in body["plugins"]}
        assert "citation_check" in by_name
        assert "zero_config_marker" in by_name

        # Forbidden keys (both default api_key_env and custom host_secret_path) stripped from
        # properties and required.
        cite_schema = by_name["citation_check"]["config_schema"]
        assert "strict" in cite_schema["properties"]
        assert "min_sources" in cite_schema["properties"]
        assert "api_key_env" not in cite_schema["properties"]
        assert "host_secret_path" not in cite_schema["properties"]
        assert "required" not in cite_schema

        # Fallback metadata & empty schema for zero-config plugin.
        zero_resp = await client.get("/api/v1/pipeline/plugins/zero_config_marker")
        assert zero_resp.status_code == 200, zero_resp.text
        zero = zero_resp.json()
        assert zero["display_name"] == "Zero Config Marker"
        assert zero["description"] == "Marks completed jobs with a verification banner."
        assert zero["hooks"] == ["on_job_complete"]
        assert zero["config_schema"] == {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

    # Generic API validation enforces Pydantic schema & forbidden keys automatically.
    class _OptionalSecretConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")

        strict: bool = True
        min_sources: int = Field(default=2, ge=1)
        api_key_env: str | None = None
        host_secret_path: str | None = None

    monkeypatch.setattr(_CitationCheckPlugin, "config_model", _OptionalSecretConfig)

    valid = resolve_api_pipeline_config(
        overrides={
            "plugins": [
                {"name": "citation_check", "config": {"strict": False, "min_sources": 3}},
                {"name": "zero_config_marker"},
            ]
        }
    )
    assert valid is not None
    assert [p.name for p in valid.plugins] == ["citation_check", "zero_config_marker"]

    with pytest.raises(PluginConfigError, match="invalid citation_check config"):
        resolve_api_pipeline_config(
            overrides={"plugins": [{"name": "citation_check", "config": {"min_sources": 0}}]}
        )

    with pytest.raises(PluginConfigError, match="cannot be set via the API"):
        resolve_api_pipeline_config(
            overrides={
                "plugins": [{"name": "citation_check", "config": {"api_key_env": "SECRET_KEY"}}]
            }
        )

    with pytest.raises(PluginConfigError, match="cannot be set via the API"):
        resolve_api_pipeline_config(
            overrides={
                "plugins": [
                    {"name": "citation_check", "config": {"host_secret_path": "/etc/passwd"}}
                ]
            }
        )

    with pytest.raises(PluginConfigError, match="does not accept config overrides"):
        resolve_api_pipeline_config(
            overrides={"plugins": [{"name": "zero_config_marker", "config": {"unexpected": True}}]}
        )


# ── Pipeline Schema discovery endpoint ──


@pytest.mark.asyncio
async def test_pipeline_schema_endpoint_requires_auth() -> None:
    app = FastAPI()
    app.include_router(api_router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/pipeline/schema")
        assert resp.status_code == 401


@pytest.mark.asyncio
async def test_pipeline_schema_endpoint_enforces_api_caps_and_omits_target(
    db_session: AsyncSession,
    api_users: tuple[User, User],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, _ = api_users
    app = _build_app(db_session, owner)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/pipeline/schema")
        assert resp.status_code == 200, resp.text
        body = resp.json()

        settings_schema = body["pipeline_settings_schema"]
        assert settings_schema["type"] == "object"
        assert settings_schema["additionalProperties"] is False
        s_props = settings_schema["properties"]
        assert s_props["max_revision_rounds"]["minimum"] == 0
        assert s_props["max_revision_rounds"]["maximum"] == 5
        assert s_props["max_revision_iterations"]["minimum"] == 1
        assert s_props["max_revision_iterations"]["maximum"] == 5
        assert s_props["feedback_timeout_seconds"]["minimum"] == 10
        assert s_props["feedback_timeout_seconds"]["maximum"] == 7200
        assert s_props["on_feedback_timeout"]["enum"] == ["continue", "finish", "cancel"]
        for prop in s_props.values():
            assert prop["description"]

        entry_schema = body["plugin_entry_schema"]
        assert entry_schema["type"] == "object"
        assert entry_schema["additionalProperties"] is False
        e_props = entry_schema["properties"]
        assert "target" not in e_props
        assert "target" not in entry_schema.get("required", [])
        assert e_props["name"]["enum"] == ["iteration_summary", "review_agent"]
        assert entry_schema["required"] == ["name"]
        for field in ("name", "enabled", "hooks", "on_error", "timeout_seconds", "config"):
            assert field in e_props
            assert e_props[field]["description"]

        # Newly registered built-in plugins automatically appear in plugin_entry_schema.
        class _DynamicPlugin:
            name = "dynamic_checker"
            hooks: tuple[HookName, ...] = ("after_report",)

            async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
                return StageResult(plugin_name=self.name, hook=hook, status="pass")

        monkeypatch.setitem(BUILTIN_PLUGINS, _DynamicPlugin.name, _DynamicPlugin)
        updated_resp = await client.get("/api/v1/pipeline/schema")
        assert updated_resp.status_code == 200, updated_resp.text
        updated_enum = updated_resp.json()["plugin_entry_schema"]["properties"]["name"]["enum"]
        assert updated_enum == ["dynamic_checker", "iteration_summary", "review_agent"]
