from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from openscientist.database.models import Job
from openscientist.database.models.finding import Finding
from openscientist.database.models.hypothesis import Hypothesis
from openscientist.knowledge_state import KnowledgeState


async def test_review_history_and_stable_ids_survive_postgres(
    db_session: AsyncSession,
) -> None:
    job = Job(
        research_question="Does review revise evidence?",
        status="reviewing",
        use_hypotheses=True,
        peer_review_enabled=True,
        current_iteration=3,
    )
    db_session.add(job)
    await db_session.commit()
    await db_session.refresh(job)

    ks = KnowledgeState(str(job.id), job.research_question, job.max_iterations)
    ks.data["iteration"] = 3
    hypothesis_id = ks.add_hypothesis("X changes Y")
    finding_id = ks.add_finding("Observed Y", "before evidence")
    await ks.save_to_database(str(job.id), session=db_session)

    loaded = await KnowledgeState.load_from_database(str(job.id), session=db_session)
    loaded.revise_hypothesis(
        hypothesis_id,
        {"status": "supported", "result": {"summary": "corrected test"}},
        issue_id="I001",
        evidence="The control group was restored.",
    )
    loaded.revise_finding(
        finding_id,
        evidence="after evidence",
        interpretation="corrected interpretation",
        issue_id="I001",
        change_evidence="The analysis was rerun with the recorded grouping.",
    )
    loaded.record_review_issue(
        issue_id="I002",
        title="Missing positive control",
        evidence="No positive control is reported.",
    )
    await loaded.save_to_database(str(job.id), session=db_session)

    reloaded = await KnowledgeState.load_from_database(str(job.id), session=db_session)
    hypothesis = next(h for h in reloaded.data["hypotheses"] if h["id"] == hypothesis_id)
    finding = next(f for f in reloaded.data["findings"] if f["id"] == finding_id)
    issue_finding = next(f for f in reloaded.data["findings"] if f.get("review_issue_id") == "I002")

    assert hypothesis["review_history"][0]["previous_state"]["status"] == "pending"
    assert hypothesis["review_history"][0]["new_state"]["status"] == "supported"
    assert finding["title"] == "Observed Y"
    assert finding["evidence"] == "after evidence"
    assert finding["review_history"][0]["issue_id"] == "I001"
    assert issue_finding["finding_type"] == "review_issue"
    assert issue_finding["review_issue_status"] == "unresolved"

    hypothesis_row = (
        await db_session.execute(select(Hypothesis).where(Hypothesis.job_id == job.id))
    ).scalar_one()
    finding_row = (
        await db_session.execute(
            select(Finding).where(Finding.job_id == job.id, Finding.text == "Observed Y")
        )
    ).scalar_one()
    assert hypothesis_row.supporting_evidence is not None
    assert hypothesis_row.supporting_evidence["review_history"]
    assert finding_row.data is not None
    assert finding_row.data["review_history"]
