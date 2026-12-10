"""End-to-end tests for the flexible conversational co-investigation loop."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from openscientist.api.auth import get_current_user_from_api_key
from openscientist.api.endpoints import job_feedback, job_pipeline
from openscientist.api.router import api_router
from openscientist.database.models import FeedbackHistory, Job, User
from openscientist.database.rls import set_current_user, use_app_role
from openscientist.database.session import get_session
from openscientist.knowledge_state import KnowledgeState
from openscientist.orchestrator import discovery
from openscientist.orchestrator import iteration as iteration_mod
from openscientist.orchestrator.discovery import run_discovery_async
from openscientist.plugins import (
    ArtifactRef,
    HookName,
    JobContext,
    PluginRunner,
    StageResult,
    WorkspaceLayout,
    dump_pipeline_toml,
    read_events,
    resolve_api_pipeline_config,
)
from tests.plugins.conftest import FakeDiscoveryExecutor, JobTestEnv, patch_orchestrator_io

_PNG_BYTES = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"


async def _wait_for_db_status(
    engine: AsyncEngine, job_id: str, expected: str, *, timeout: float = 10.0
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        async with engine.connect() as conn:
            status = (
                await conn.execute(
                    text("SELECT status FROM jobs WHERE id = :id"), {"id": UUID(job_id)}
                )
            ).scalar_one()
        if status == expected:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach status={expected!r} within {timeout}s")


class _PlottingCoinvestigateExecutor(FakeDiscoveryExecutor):
    """Fake executor that records findings + provenance plots on each discovery iteration."""

    def __init__(self, job_id: str, job_dir: Any) -> None:
        super().__init__(job_id, job_dir)
        self.discovery_turns = 0

    async def run_iteration(self, prompt: str, *, reset_session: bool = False) -> Any:
        if (
            "final_report.md" not in prompt
            and "set_consensus_answer" not in prompt
            and "# Revision Round" not in prompt
        ):
            self.discovery_turns += 1
            iter_num = self.discovery_turns
            prov = self._job_dir / "provenance"
            prov.mkdir(parents=True, exist_ok=True)
            (prov / f"iter{iter_num}_plot.png").write_bytes(_PNG_BYTES)
            (prov / f"iter{iter_num}_plot.json").write_text(
                json.dumps({"iteration": iter_num, "description": f"Plot for iter {iter_num}"}),
                encoding="utf-8",
            )
            ks = await KnowledgeState.load_from_database(self._job_id)
            ks.add_finding(f"Finding from iter {iter_num}", f"Evidence {iter_num}")
            ks.add_iteration_summary(
                iter_num, f"Completed iter {iter_num}.", strapline=f"Iter {iter_num} recap"
            )
            await ks.save_to_database(self._job_id)
        return await super().run_iteration(prompt, reset_session=reset_session)


class _StubIterationSummaryPlugin:
    """Lightweight after_iteration plugin so feedback-api tests stay independent of summary-plugin."""

    name = "iteration_summary"
    hooks: tuple[HookName, ...] = ("after_iteration",)

    async def run(self, hook: HookName, ctx: JobContext) -> StageResult:
        iter_num = int(ctx.metadata.get("iteration", 1))
        assert ctx.stage_dir is not None
        summary_file = ctx.stage_dir / f"summary_iter_{iter_num}.md"
        summary_file.write_text(f"# Iteration {iter_num} Summary\n", encoding="utf-8")
        return StageResult(
            status="pass",
            summary=f"Iter {iter_num} recap",
            artifacts=[
                ArtifactRef(
                    path=f"stages/iteration_summary/round_0/summary_iter_{iter_num}.md",
                    kind="markdown_review",
                    label=f"Iteration {iter_num} Summary",
                ),
                ArtifactRef(
                    path=f"provenance/iter{iter_num}_plot.png",
                    kind="plot",
                    label=f"Plot {iter_num}",
                ),
            ],
            metadata={
                "iteration": iter_num,
                "ready_to_conclude": iter_num >= 2,
                "completion_confidence": "medium" if iter_num >= 2 else "low",
                "completion_reason": "Ready after iter 2" if iter_num >= 2 else "Early phase",
                "suggested_next_steps": ["Check age stratification"],
            },
        )


@pytest.mark.asyncio
async def test_coinvestigate_flexible_extend_and_finish_with_feedback(
    make_job_env: Any,
    test_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Starts at max_iterations=1, pauses, extends to 2 with feedback, then finishes with closing guidance."""
    env: JobTestEnv = await make_job_env(max_iterations=1, investigation_mode="coinvestigate")
    (env.job_dir / "pipeline.toml").write_text(
        """
[pipeline]
max_revision_rounds = 0

[[plugins]]
name = "iteration_summary"
hooks = ["after_iteration"]
on_error = "abort"
""",
        encoding="utf-8",
    )

    real_from_workspace = PluginRunner.from_workspace

    def _from_workspace_with_stub(workspace_dir: Any, job_id: str, **kwargs: Any) -> PluginRunner:
        return real_from_workspace(
            workspace_dir,
            job_id,
            builtins={"iteration_summary": _StubIterationSummaryPlugin},
            **kwargs,
        )

    monkeypatch.setattr(PluginRunner, "from_workspace", staticmethod(_from_workspace_with_stub))

    executor = _PlottingCoinvestigateExecutor(env.job_id, env.job_dir)
    patch_orchestrator_io(monkeypatch, executor)
    monkeypatch.setattr(iteration_mod, "FEEDBACK_POLL_INTERVAL_SECONDS", 0.02)

    async def scientist_driver() -> None:
        # Turn 1 pause: verify awaiting_feedback event metadata, then extend & continue
        await _wait_for_db_status(test_engine, env.job_id, "awaiting_feedback")
        events_after_1 = read_events(env.job_dir)
        awaiting_1 = [e for e in events_after_1 if e.event == "awaiting_feedback"]
        assert len(awaiting_1) == 1
        assert awaiting_1[0].data["summary"] == "Iter 1 recap"
        assert awaiting_1[0].data["visualizations"] == ["provenance/iter1_plot.png"]
        assert awaiting_1[0].data["ready_to_conclude"] is False
        assert awaiting_1[0].data["suggested_next_steps"] == ["Check age stratification"]

        async with AsyncSession(test_engine) as session:
            session.add(
                FeedbackHistory(
                    job_id=UUID(env.job_id),
                    iteration=1,
                    feedback_type="user_feedback",
                    feedback_text="Stratify by age group next.",
                )
            )
            await session.execute(
                text("UPDATE jobs SET max_iterations = 2, status = 'running' WHERE id = :id"),
                {"id": UUID(env.job_id)},
            )
            await session.commit()

        # Turn 2 pause: wait for second awaiting_feedback event, then signal finish
        while len([e for e in read_events(env.job_dir) if e.event == "awaiting_feedback"]) < 2:
            await asyncio.sleep(0.02)
        await _wait_for_db_status(test_engine, env.job_id, "awaiting_feedback")

        awaiting_2 = [e for e in read_events(env.job_dir) if e.event == "awaiting_feedback"][-1]
        assert awaiting_2.data["ready_to_conclude"] is True
        assert awaiting_2.data["visualizations"] == ["provenance/iter2_plot.png"]

        async with AsyncSession(test_engine) as session:
            session.add(
                FeedbackHistory(
                    job_id=UUID(env.job_id),
                    iteration=2,
                    feedback_type="finish",
                    feedback_text="Highlight the age stratification in the executive summary.",
                )
            )
            await session.execute(
                text("UPDATE jobs SET status = 'generating_report' WHERE id = :id"),
                {"id": UUID(env.job_id)},
            )
            await session.commit()

    driver_task = asyncio.create_task(scientist_driver())
    result = await run_discovery_async(env.job_dir)
    await driver_task

    assert result["status"] == "completed"
    status, _, current_iteration = await env.db_status()
    assert status == "completed"
    assert current_iteration == 2
    assert executor.discovery_turns == 2

    # Iteration 2 prompt received the scientist's feedback & open-ended framing
    iter2_prompts = [p for p, _ in executor.turns if "# Iteration 2 (Co-Investigation Mode)" in p]
    assert len(iter2_prompts) == 1
    assert "Stratify by age group next." in iter2_prompts[0]

    # Report prompt received the closing guidance
    report_prompts = [p for p, _ in executor.turns if "final_report.md" in p]
    assert len(report_prompts) == 1
    assert "Highlight the age stratification in the executive summary." in report_prompts[0]

    event_names = [e.event for e in read_events(env.job_dir)]
    assert event_names.count("awaiting_feedback") == 2
    assert event_names.count("feedback_received") == 2
    assert event_names[-1] == "job_completed"


@pytest.mark.asyncio
async def test_coinvestigate_early_finish_after_iteration_one(
    make_job_env: Any,
    test_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With max_iterations=5, scientist finishing after iteration 1 stops discovery immediately."""
    env: JobTestEnv = await make_job_env(max_iterations=5, investigation_mode="coinvestigate")
    executor = _PlottingCoinvestigateExecutor(env.job_id, env.job_dir)
    patch_orchestrator_io(monkeypatch, executor)
    monkeypatch.setattr(iteration_mod, "FEEDBACK_POLL_INTERVAL_SECONDS", 0.02)

    async def finish_after_first() -> None:
        await _wait_for_db_status(test_engine, env.job_id, "awaiting_feedback")
        async with test_engine.begin() as conn:
            await conn.execute(
                text("UPDATE jobs SET status = 'generating_report' WHERE id = :id"),
                {"id": UUID(env.job_id)},
            )

    driver = asyncio.create_task(finish_after_first())
    result = await run_discovery_async(env.job_dir)
    await driver

    assert result["status"] == "completed"
    assert executor.discovery_turns == 1
    assert (env.job_dir / "final_report.md").is_file()


@pytest.mark.asyncio
async def test_coinvestigate_timeout_policies_finish_and_cancel(
    make_job_env: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify on_feedback_timeout='finish' generates report and 'cancel' stops the job."""

    async def instant_timeout(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"outcome": "timeout", "feedback_text": None}

    real_from_workspace = PluginRunner.from_workspace

    def _patch_timeout_policy(policy: str) -> None:
        def _build(workspace_dir: Any, job_id: str, **kwargs: Any) -> PluginRunner:
            runner = real_from_workspace(workspace_dir, job_id, **kwargs)
            runner._config = SimpleNamespace(
                pipeline=SimpleNamespace(
                    max_revision_rounds=runner.settings.max_revision_rounds,
                    max_revision_iterations=runner.settings.max_revision_iterations,
                    default_timeout_seconds=runner.settings.default_timeout_seconds,
                    feedback_timeout_seconds=10,
                    on_feedback_timeout=policy,
                ),
                plugins=runner._config.plugins,
            )  # type: ignore[assignment]
            return runner

        monkeypatch.setattr(PluginRunner, "from_workspace", staticmethod(_build))

    # Case 1: on_feedback_timeout = "finish"
    env_fin: JobTestEnv = await make_job_env(max_iterations=5, investigation_mode="coinvestigate")
    exec_fin = _PlottingCoinvestigateExecutor(env_fin.job_id, env_fin.job_dir)
    patch_orchestrator_io(monkeypatch, exec_fin)
    _patch_timeout_policy("finish")
    monkeypatch.setattr(discovery, "wait_for_feedback_or_timeout", instant_timeout)

    res_fin = await run_discovery_async(env_fin.job_dir)
    assert res_fin["status"] == "completed"
    assert exec_fin.discovery_turns == 1
    fb_events = [e for e in read_events(env_fin.job_dir) if e.event == "feedback_received"]
    assert len(fb_events) == 1
    assert fb_events[0].data["outcome"] == "finish"
    assert fb_events[0].data["raw_outcome"] == "timeout"

    # Case 2: on_feedback_timeout = "cancel"
    env_can: JobTestEnv = await make_job_env(max_iterations=5, investigation_mode="coinvestigate")
    exec_can = _PlottingCoinvestigateExecutor(env_can.job_id, env_can.job_dir)
    patch_orchestrator_io(monkeypatch, exec_can)
    _patch_timeout_policy("cancel")
    monkeypatch.setattr(discovery, "wait_for_feedback_or_timeout", instant_timeout)

    res_can = await run_discovery_async(env_can.job_dir)
    assert res_can["status"] == "cancelled"
    assert exec_can.discovery_turns == 1


@pytest.mark.asyncio
async def test_merged_interactive_profile_with_real_iteration_summary_and_feedback_api(
    make_job_env: Any,
    test_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full merged test: real interactive profile + real IterationSummaryPlugin + real POST /feedback + GET /stages."""
    env: JobTestEnv = await make_job_env(max_iterations=1, investigation_mode="coinvestigate")

    cfg = resolve_api_pipeline_config(
        profile="interactive",
        overrides={
            "pipeline": {"feedback_timeout_seconds": 30, "on_feedback_timeout": "continue"},
            "plugins": [{"name": "iteration_summary", "config": {"mode": "deterministic"}}],
        },
    )
    assert cfg is not None
    (env.job_dir / "pipeline.toml").write_text(dump_pipeline_toml(cfg), encoding="utf-8")

    async with AsyncSession(test_engine, expire_on_commit=False) as session:
        job_row = (
            await session.execute(select(Job).where(Job.id == UUID(env.job_id)))
        ).scalar_one()
        owner = (
            await session.execute(select(User).where(User.id == job_row.owner_id))
        ).scalar_one()

    app = FastAPI()

    async def override_get_session() -> AsyncGenerator[AsyncSession, None]:
        async with AsyncSession(test_engine, expire_on_commit=False) as user_session:
            await use_app_role(user_session)
            await set_current_user(user_session, owner.id)
            yield user_session

    async def override_get_user() -> User:
        return owner

    app.dependency_overrides[get_session] = override_get_session
    app.dependency_overrides[get_current_user_from_api_key] = override_get_user
    app.include_router(api_router)

    async def _web_admin_settings() -> SimpleNamespace:
        async with test_engine.connect() as conn:
            cap = (
                await conn.execute(text("SELECT max_iterations FROM admin_settings"))
            ).scalar_one()
        return SimpleNamespace(max_iterations=int(cap))

    monkeypatch.setattr(job_feedback, "current_admin_settings", _web_admin_settings)
    monkeypatch.setattr(job_pipeline, "_get_jobs_dir", lambda: env.job_dir.parent)
    executor = _PlottingCoinvestigateExecutor(env.job_id, env.job_dir)
    patch_orchestrator_io(monkeypatch, executor)
    monkeypatch.setattr(iteration_mod, "FEEDBACK_POLL_INTERVAL_SECONDS", 0.02)

    async def api_client_driver() -> None:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Pause 1: inspect awaiting_feedback + fetch iter_1 summary via /artifacts + continue via POST /feedback
            await _wait_for_db_status(test_engine, env.job_id, "awaiting_feedback")
            awaiting_1 = [e for e in read_events(env.job_dir) if e.event == "awaiting_feedback"][-1]
            assert (
                awaiting_1.data["summary_artifact"] == "stages/iteration_summary/iter_1/summary.md"
            )
            assert awaiting_1.data["visualizations"] == ["provenance/iter1_plot.png"]

            summary_resp = await client.get(
                f"/api/v1/jobs/{env.job_id}/artifacts/stages/iteration_summary/iter_1/summary.md"
            )
            assert summary_resp.status_code == 200
            assert "![Iter1 Plot](provenance/iter1_plot.png)" in summary_resp.text

            cont_resp = await client.post(
                f"/api/v1/jobs/{env.job_id}/feedback",
                json={"action": "continue", "feedback": "Validate subgroup interaction next."},
            )
            assert cont_resp.status_code == 200, cont_resp.text
            assert cont_resp.json()["max_iterations"] == 2
            assert cont_resp.json()["status"] == "running"

            # Pause 2: wait for iter_2 summary manifest, then finish via POST /feedback
            while not (
                env.job_dir / "stages" / "iteration_summary" / "iter_2" / "summary.md"
            ).is_file():
                await asyncio.sleep(0.02)
            await _wait_for_db_status(test_engine, env.job_id, "awaiting_feedback")

            stages_resp = await client.get(f"/api/v1/jobs/{env.job_id}/stages")
            assert stages_resp.status_code == 200
            stage_items = stages_resp.json()["stages"]
            assert [(s["plugin_name"], s["iteration"]) for s in stage_items] == [
                ("iteration_summary", 1),
                ("iteration_summary", 2),
            ]

            fin_resp = await client.post(
                f"/api/v1/jobs/{env.job_id}/feedback",
                json={"action": "finish", "feedback": "Summarize subgroup validation clearly."},
            )
            assert fin_resp.status_code == 200, fin_resp.text
            assert fin_resp.json()["status"] == "generating_report"

    driver = asyncio.create_task(api_client_driver())
    result = await run_discovery_async(env.job_dir)
    await driver

    assert result["status"] == "completed"
    assert executor.discovery_turns == 2
    assert any("Validate subgroup interaction next." in p for p, _ in executor.turns)
    assert any(
        "final_report.md" in p and "Summarize subgroup validation clearly." in p
        for p, _ in executor.turns
    )
    loaded = WorkspaceLayout(env.job_dir).load_stage_results()
    assert [(r.plugin_name, r.iteration, r.status) for r in loaded] == [
        ("iteration_summary", 1, "pass"),
        ("iteration_summary", 2, "pass"),
    ]
