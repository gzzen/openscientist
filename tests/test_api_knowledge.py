"""Integration and RLS tests for GET /api/v1/jobs/{id}/knowledge and /actions."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from openscientist.api.auth import get_current_user_from_api_key
from openscientist.api.endpoints import job_knowledge, job_pipeline
from openscientist.api.router import api_router
from openscientist.database.models import Job, User
from openscientist.database.rls import set_current_user, use_app_role
from openscientist.database.session import get_session
from openscientist.knowledge_state import KnowledgeState

_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
    b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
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
async def knowledge_users(db_session: AsyncSession) -> tuple[User, User]:
    owner = User(
        email=f"ks-owner-{uuid.uuid4().hex[:10]}@example.com",
        name="KS Owner",
        is_approved=True,
    )
    other = User(
        email=f"ks-other-{uuid.uuid4().hex[:10]}@example.com",
        name="KS Other",
        is_approved=True,
    )
    db_session.add_all([owner, other])
    await db_session.commit()
    await db_session.refresh(owner)
    await db_session.refresh(other)
    return owner, other


async def _seed_rich_job(
    db_session: AsyncSession,
    owner: User,
    jobs_dir: Path,
    *,
    is_public: bool = False,
) -> Job:
    job = Job(
        owner_id=owner.id,
        research_question="Does treatment X reduce biomarker Y?",
        status="completed",
        max_iterations=2,
        current_iteration=2,
        is_public=is_public,
    )
    db_session.add(job)
    await db_session.commit()
    await db_session.refresh(job)

    ks = KnowledgeState(str(job.id), job.research_question, max_iterations=2)
    ks.set_data_summary({"files": ["cohort.csv"], "file_type": "csv", "file_size_mb": 1.25})
    ks.set_agent_status("Completed analysis")

    # Iteration 1
    ks.data["iteration"] = 1
    h1 = ks.add_hypothesis("Treatment X lowers Y by >20%")
    ks.update_hypothesis(h1, {"status": "supported", "result": {"p_value": 0.002}})
    ks.add_literature(
        pmid="12345678",
        title="Biomarker Y modulation by X",
        abstract="Treatment X consistently lowers biomarker Y in clinical cohorts.",
        search_query="treatment X biomarker Y",
    )
    ks.log_analysis(
        action="search_pubmed",
        query="treatment X biomarker Y",
        results_count=1,
        description="Searched PubMed for treatment X and biomarker Y",
    )
    ks.log_analysis(
        action="execute_code",
        code="print('iter1 analysis')",
        description="Baseline comparison",
        output="SENSITIVE_DATASET_ROW_001: mean_diff=-24.3, p=0.002",
        success=True,
        execution_time=1.45,
        plots=["provenance/plot_iter1.png"],
    )
    ks.add_finding(
        title="Significant reduction in Y",
        evidence="Mean difference -24.3% (p=0.002)",
        supporting_hypotheses=[h1],
        literature_support=["12345678"],
        plots=["provenance/plot_iter1.png"],
        citations=[{"pmid": "12345678", "snippet": "lowers biomarker Y in clinical cohorts"}],
    )
    ks.add_iteration_summary(
        1,
        "Tested baseline hypothesis and confirmed primary effect.",
        strapline="Primary effect confirmed",
    )
    ks.add_feedback("Check subgroup by age in iteration 2.", after_iteration=1)

    # Iteration 2
    ks.data["iteration"] = 2
    h2 = ks.add_hypothesis("Effect is stronger in older patients")
    ks.log_analysis(
        action="add_hypothesis",
        hypothesis_id=h2,
        statement="Effect is stronger in older patients",
        description="Proposed age subgroup hypothesis",
    )
    ks.log_analysis(
        action="execute_code",
        code="print('short')",
        description="Subgroup sensitivity check",
        output="ok",
        success=True,
        execution_time=0.32,
        plots=["provenance/plot_iter2.png"],
    )
    ks.add_finding(
        title="Consistent effect across age strata",
        evidence="Interaction p=0.41",
        supporting_hypotheses=[h2],
    )
    ks.add_iteration_summary(
        2,
        "Verified effect consistency across age subgroups.",
        strapline="Subgroup sensitivity checked",
    )
    await ks.save_to_database(str(job.id), db_session)

    # Provenance plots + planted symlink outside workspace
    job_dir = jobs_dir / str(job.id)
    prov_dir = job_dir / "provenance"
    prov_dir.mkdir(parents=True, exist_ok=True)
    (prov_dir / "plot_iter1.png").write_bytes(_PNG_BYTES)
    (prov_dir / "plot_iter1.json").write_text(
        json.dumps(
            {
                "iteration": 1,
                "description": "Distribution of biomarker Y by arm",
                "code": "plt.boxplot(df)",
            }
        ),
        encoding="utf-8",
    )
    (prov_dir / "plot_iter2.png").write_bytes(_PNG_BYTES)
    (prov_dir / "plot_iter2.json").write_text(
        json.dumps({"iteration": 2, "description": "Subgroup forest plot"}),
        encoding="utf-8",
    )
    outside = jobs_dir / "outside_secret.png"
    outside.write_bytes(_PNG_BYTES)
    (prov_dir / "symlink_escape.png").symlink_to(outside)

    return job


@pytest.mark.asyncio
async def test_get_job_knowledge_returns_all_ui_sections_and_supports_filtering(
    db_session: AsyncSession,
    knowledge_users: tuple[User, User],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, _ = knowledge_users
    job = await _seed_rich_job(db_session, owner, tmp_path)

    monkeypatch.setattr(job_knowledge, "_get_jobs_dir", lambda: tmp_path)
    monkeypatch.setattr(job_pipeline, "_get_jobs_dir", lambda: tmp_path)

    app = _build_app(db_session, owner)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(f"/api/v1/jobs/{job.id}/knowledge")
        assert resp.status_code == 200, resp.text
        body = resp.json()

        assert body["job_id"] == str(job.id)
        assert body["status"] == "completed"
        assert body["current_iteration"] == 2
        assert body["agent_status"] == "Completed analysis"
        assert body["data_summary"]["files"] == ["cohort.csv"]

        # Summary
        assert [(s["iteration"], s["strapline"]) for s in body["iteration_summaries"]] == [
            (1, "Primary effect confirmed"),
            (2, "Subgroup sensitivity checked"),
        ]
        # Hypotheses
        assert len(body["hypotheses"]) == 2
        assert body["hypotheses"][0]["status"] == "supported"
        # Findings
        assert len(body["findings"]) == 2
        assert body["findings"][0]["citations"][0]["validation_status"] == "verified"
        # Literature & literature searches
        assert len(body["literature"]) == 1
        assert body["literature"][0]["pmid"] == "12345678"
        assert len(body["literature_searches"]) == 1
        assert body["literature_searches"][0]["query"] == "treatment X biomarker Y"
        assert body["literature_searches"][0]["results_count"] == 1
        # Feedback
        assert len(body["feedback_history"]) == 1
        assert body["feedback_history"][0]["after_iteration"] == 1
        # Action counts (actions omitted by default)
        assert body["actions"] is None
        assert body["action_counts"]["1"] == {"execute_code": 1, "search_pubmed": 1}
        assert body["action_counts"]["2"] == {"add_hypothesis": 1, "execute_code": 1}

        # Visualizations (symlink ignored; artifact_url downloadable)
        viz = body["visualizations"]
        assert [v["filename"] for v in viz] == ["plot_iter1.png", "plot_iter2.png"]
        assert viz[0]["iteration"] == 1
        assert viz[0]["title"] == "Plot Iter1"
        assert viz[0]["code"] == "plt.boxplot(df)"
        dl = await client.get(viz[0]["artifact_url"])
        assert dl.status_code == 200
        assert dl.content.startswith(b"\x89PNG")

        # Iteration filter + include_actions with output truncation
        iter1_resp = await client.get(
            f"/api/v1/jobs/{job.id}/knowledge",
            params={"iteration": 1, "include_actions": "true", "output_chars": 15},
        )
        assert iter1_resp.status_code == 200
        iter1 = iter1_resp.json()
        assert len(iter1["iteration_summaries"]) == 1
        assert len(iter1["hypotheses"]) == 1
        assert len(iter1["findings"]) == 1
        assert len(iter1["literature"]) == 1
        assert len(iter1["visualizations"]) == 1
        assert iter1["visualizations"][0]["filename"] == "plot_iter1.png"
        assert len(iter1["actions"]) == 2
        exec_action = next(a for a in iter1["actions"] if a["action"] == "execute_code")
        assert exec_action["output"] == "SENSITIVE_DATAS"
        assert exec_action["output_truncated"] is True


@pytest.mark.asyncio
async def test_get_job_actions_supports_pagination_filters_and_truncation(
    db_session: AsyncSession,
    knowledge_users: tuple[User, User],
    tmp_path: Path,
) -> None:
    owner, _ = knowledge_users
    job = await _seed_rich_job(db_session, owner, tmp_path)

    app = _build_app(db_session, owner)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Full list with pagination
        page1 = await client.get(f"/api/v1/jobs/{job.id}/actions", params={"limit": 2, "offset": 0})
        assert page1.status_code == 200
        p1 = page1.json()
        assert p1["total"] == 4
        assert len(p1["actions"]) == 2

        page2 = await client.get(f"/api/v1/jobs/{job.id}/actions", params={"limit": 2, "offset": 2})
        assert page2.status_code == 200
        p2 = page2.json()
        assert p2["total"] == 4
        assert len(p2["actions"]) == 2

        # Filter by action_type + truncation flag
        execs = await client.get(
            f"/api/v1/jobs/{job.id}/actions",
            params={"action_type": "execute_code", "output_chars": 10},
        )
        assert execs.status_code == 200
        ex = execs.json()
        assert ex["total"] == 2
        assert ex["actions"][0]["iteration"] == 1
        assert ex["actions"][0]["output"] == "SENSITIVE_"
        assert ex["actions"][0]["output_truncated"] is True
        assert ex["actions"][1]["iteration"] == 2
        assert ex["actions"][1]["output"] == "ok"
        assert ex["actions"][1]["output_truncated"] is False

        # output_chars=0 omits output completely
        no_out = await client.get(
            f"/api/v1/jobs/{job.id}/actions",
            params={"action_type": "execute_code", "output_chars": 0},
        )
        assert no_out.status_code == 200
        assert all(
            a["output"] is None and not a["output_truncated"] for a in no_out.json()["actions"]
        )


@pytest.mark.asyncio
async def test_knowledge_and_actions_enforce_private_and_public_rls(
    db_session: AsyncSession,
    knowledge_users: tuple[User, User],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, other = knowledge_users
    private_job = await _seed_rich_job(db_session, owner, tmp_path, is_public=False)
    public_job = await _seed_rich_job(db_session, owner, tmp_path, is_public=True)

    monkeypatch.setattr(job_knowledge, "_get_jobs_dir", lambda: tmp_path)

    other_app = _build_app(db_session, other)
    async with AsyncClient(
        transport=ASGITransport(app=other_app), base_url="http://test"
    ) as client:
        # Private job is invisible (404)
        assert (await client.get(f"/api/v1/jobs/{private_job.id}/knowledge")).status_code == 404
        assert (await client.get(f"/api/v1/jobs/{private_job.id}/actions")).status_code == 404

        # Public job exposes structured discovery data + plots...
        pub_ks = await client.get(
            f"/api/v1/jobs/{public_job.id}/knowledge",
            params={"include_actions": "true"},
        )
        assert pub_ks.status_code == 200, pub_ks.text
        ks_body = pub_ks.json()
        assert len(ks_body["hypotheses"]) == 2
        assert len(ks_body["findings"]) == 2
        assert len(ks_body["literature"]) == 1
        assert len(ks_body["visualizations"]) == 2
        # ...while PostgreSQL RLS withholds raw execution output from public readers
        assert len(ks_body["actions"]) == 4
        assert all(a["output"] is None for a in ks_body["actions"])

        pub_actions = await client.get(
            f"/api/v1/jobs/{public_job.id}/actions",
            params={"action_type": "execute_code"},
        )
        assert pub_actions.status_code == 200
        actions_body = pub_actions.json()
        assert actions_body["total"] == 2
        assert all(a["output"] is None for a in actions_body["actions"])
