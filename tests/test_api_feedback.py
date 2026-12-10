"""Integration and RLS tests for POST /api/v1/jobs/{job_id}/feedback."""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from openscientist.api.auth import get_current_user_from_api_key
from openscientist.api.router import api_router
from openscientist.database.models import FeedbackHistory, IterationSummary, Job, JobShare, User
from openscientist.database.session import get_session, thread_safe_user_session


@dataclass(frozen=True)
class _FeedbackCast:
    owner: User
    editor: User
    viewer: User
    stranger: User


def _build_app(user: User) -> FastAPI:
    """Mount the real API router running every query as ``user`` under ``openscientist_app`` RLS."""
    app = FastAPI()

    async def override_get_session() -> AsyncGenerator[AsyncSession, None]:
        async with thread_safe_user_session(user.id) as session:
            yield session

    async def override_get_user() -> User:
        return user

    app.dependency_overrides[get_session] = override_get_session
    app.dependency_overrides[get_current_user_from_api_key] = override_get_user
    app.include_router(api_router)
    return app


@pytest_asyncio.fixture
async def feedback_cast(test_engine: AsyncEngine) -> AsyncGenerator[_FeedbackCast, None]:
    """Committed users so real multi-connection RLS + admin max_iterations updates are exercised."""
    async with AsyncSession(test_engine, expire_on_commit=False) as session:
        owner = User(
            email=f"fb-owner-{uuid.uuid4().hex[:10]}@example.com",
            name="FB Owner",
            is_approved=True,
        )
        editor = User(
            email=f"fb-editor-{uuid.uuid4().hex[:10]}@example.com",
            name="FB Editor",
            is_approved=True,
        )
        viewer = User(
            email=f"fb-viewer-{uuid.uuid4().hex[:10]}@example.com",
            name="FB Viewer",
            is_approved=True,
        )
        stranger = User(
            email=f"fb-stranger-{uuid.uuid4().hex[:10]}@example.com",
            name="FB Stranger",
            is_approved=True,
        )
        session.add_all([owner, editor, viewer, stranger])
        await session.commit()
    try:
        yield _FeedbackCast(owner=owner, editor=editor, viewer=viewer, stranger=stranger)
    finally:
        ids = [owner.id, editor.id, viewer.id, stranger.id]
        async with test_engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM jobs WHERE owner_id = ANY(:ids)"),
                {"ids": ids},
            )
            await conn.execute(
                text("DELETE FROM users WHERE id = ANY(:ids)"),
                {"ids": ids},
            )


@pytest.mark.asyncio
async def test_feedback_continue_records_feedback_and_extends_max_iterations(
    test_engine: AsyncEngine,
    feedback_cast: _FeedbackCast,
) -> None:
    """Tests both pre-incremented pause and horizon extension up to the admin cap."""
    async with AsyncSession(test_engine, expire_on_commit=False) as session:
        # Job 1: pre-incremented (iter 1 done, current_iteration=2, max_iterations=5)
        job1 = Job(
            owner_id=feedback_cast.owner.id,
            research_question="Q1",
            investigation_mode="coinvestigate",
            status="awaiting_feedback",
            current_iteration=2,
            max_iterations=5,
        )
        # Job 2: at horizon (iter 2 done with summary, current_iteration=2, max_iterations=2)
        job2 = Job(
            owner_id=feedback_cast.owner.id,
            research_question="Q2",
            investigation_mode="coinvestigate",
            status="awaiting_feedback",
            current_iteration=2,
            max_iterations=2,
        )
        session.add_all([job1, job2])
        await session.flush()
        session.add(
            IterationSummary(
                job_id=job2.id,
                iteration=2,
                summary_text="Iter 2 complete.",
                strapline="Iter 2",
            )
        )
        await session.commit()

    app = _build_app(feedback_cast.owner)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Job 1: pre-incremented resolves completed_iter=1 without extending max_iterations
        r1 = await client.post(
            f"/api/v1/jobs/{job1.id}/feedback",
            json={"action": "continue", "feedback": "Check confounders next."},
        )
        assert r1.status_code == 200, r1.text
        b1 = r1.json()
        assert b1 == {
            "job_id": str(job1.id),
            "status": "running",
            "iteration": 1,
            "action": "continue",
            "max_iterations": 5,
            "feedback_recorded": True,
        }

        # Second call returns 409 Conflict because job is now running
        r1_again = await client.post(
            f"/api/v1/jobs/{job1.id}/feedback",
            json={"action": "continue"},
        )
        assert r1_again.status_code == 409

        # Job 2: at horizon extends max_iterations from 2 -> 4 via extra_iterations=2
        r2 = await client.post(
            f"/api/v1/jobs/{job2.id}/feedback",
            json={"action": "continue", "feedback": "Dig deeper.", "extra_iterations": 2},
        )
        assert r2.status_code == 200, r2.text
        b2 = r2.json()
        assert b2["status"] == "running"
        assert b2["iteration"] == 2
        assert b2["max_iterations"] == 4
        assert b2["feedback_recorded"] is True

    # Verify DB state directly
    async with AsyncSession(test_engine) as verify:
        fb1 = (
            await verify.execute(select(FeedbackHistory).where(FeedbackHistory.job_id == job1.id))
        ).scalar_one()
        assert fb1.iteration == 1
        assert fb1.feedback_type == "user_feedback"
        assert fb1.feedback_text == "Check confounders next."

        db_job2 = (await verify.execute(select(Job).where(Job.id == job2.id))).scalar_one()
        assert db_job2.status == "running"
        assert db_job2.max_iterations == 4


@pytest.mark.asyncio
async def test_feedback_finish_and_admin_cap_guard(
    test_engine: AsyncEngine,
    feedback_cast: _FeedbackCast,
) -> None:
    """action='finish' moves to generating_report; continue at admin cap returns 400."""
    async with AsyncSession(test_engine, expire_on_commit=False) as session:
        admin_cap = (
            await session.execute(text("SELECT max_iterations FROM admin_settings"))
        ).scalar_one()
        capped_job = Job(
            owner_id=feedback_cast.owner.id,
            research_question="Capped Q",
            investigation_mode="coinvestigate",
            status="awaiting_feedback",
            current_iteration=int(admin_cap),
            max_iterations=int(admin_cap),
        )
        session.add(capped_job)
        await session.flush()
        session.add(
            IterationSummary(
                job_id=capped_job.id,
                iteration=int(admin_cap),
                summary_text="Final iter summary",
                strapline="Done",
            )
        )
        await session.commit()

    app = _build_app(feedback_cast.owner)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Cannot continue past admin cap
        blocked = await client.post(
            f"/api/v1/jobs/{capped_job.id}/feedback",
            json={"action": "continue", "feedback": "One more?"},
        )
        assert blocked.status_code == 400
        assert "administrator limit" in blocked.json()["detail"]

        # Can always finish with closing guidance
        fin = await client.post(
            f"/api/v1/jobs/{capped_job.id}/feedback",
            json={"action": "finish", "feedback": "Focus executive summary on H1."},
        )
        assert fin.status_code == 200, fin.text
        body = fin.json()
        assert body["status"] == "generating_report"
        assert body["action"] == "finish"
        assert body["feedback_recorded"] is True

    async with AsyncSession(test_engine) as verify:
        fb = (
            await verify.execute(
                select(FeedbackHistory).where(FeedbackHistory.job_id == capped_job.id)
            )
        ).scalar_one()
        assert fb.feedback_type == "finish"
        assert fb.feedback_text == "Focus executive summary on H1."


@pytest.mark.asyncio
async def test_feedback_enforces_owner_edit_share_view_share_and_public_rls(
    test_engine: AsyncEngine,
    feedback_cast: _FeedbackCast,
) -> None:
    """Private non-owner gets 404, public/view-only gets 403, edit share gets 200."""
    async with AsyncSession(test_engine, expire_on_commit=False) as session:
        private_job = Job(
            owner_id=feedback_cast.owner.id,
            research_question="Private Q",
            investigation_mode="coinvestigate",
            status="awaiting_feedback",
            current_iteration=1,
            max_iterations=3,
            is_public=False,
        )
        public_job = Job(
            owner_id=feedback_cast.owner.id,
            research_question="Public Q",
            investigation_mode="coinvestigate",
            status="awaiting_feedback",
            current_iteration=1,
            max_iterations=3,
            is_public=True,
        )
        session.add_all([private_job, public_job])
        await session.flush()
        session.add_all(
            [
                JobShare(
                    job_id=private_job.id,
                    shared_with_user_id=feedback_cast.viewer.id,
                    permission_level="view",
                ),
                JobShare(
                    job_id=private_job.id,
                    shared_with_user_id=feedback_cast.editor.id,
                    permission_level="edit",
                ),
            ]
        )
        await session.commit()

    # Stranger cannot see private job (404), cannot edit public job (403)
    stranger_app = _build_app(feedback_cast.stranger)
    async with AsyncClient(
        transport=ASGITransport(app=stranger_app), base_url="http://test"
    ) as client:
        assert (
            await client.post(f"/api/v1/jobs/{private_job.id}/feedback", json={"action": "finish"})
        ).status_code == 404
        assert (
            await client.post(f"/api/v1/jobs/{public_job.id}/feedback", json={"action": "finish"})
        ).status_code == 403

    # View-only share gets 403
    viewer_app = _build_app(feedback_cast.viewer)
    async with AsyncClient(
        transport=ASGITransport(app=viewer_app), base_url="http://test"
    ) as client:
        assert (
            await client.post(
                f"/api/v1/jobs/{private_job.id}/feedback", json={"action": "continue"}
            )
        ).status_code == 403

    # Edit share succeeds (200)
    editor_app = _build_app(feedback_cast.editor)
    async with AsyncClient(
        transport=ASGITransport(app=editor_app), base_url="http://test"
    ) as client:
        resp = await client.post(
            f"/api/v1/jobs/{private_job.id}/feedback",
            json={"action": "continue", "feedback": "Shared editor guidance"},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "running"
        assert resp.json()["feedback_recorded"] is True
