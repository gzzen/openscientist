from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from openscientist.agent.base import IterationResult, TurnOutcome
from openscientist.database.models import Job
from openscientist.exec_broker_client import BudgetCheck
from openscientist.job.repository import set_job_status
from openscientist.job.types import JobStatus
from openscientist.job_manager import JobManager
from openscientist.knowledge_state import KnowledgeState
from openscientist.orchestrator.discovery import run_discovery_async
from openscientist.peer_review.artifacts import (
    FINAL_REVIEW,
    PRE_REVIEW_REPORT,
    RETRIEVED_LITERATURE,
    REVIEW_RESULT,
    REVIEW_SUMMARY,
    SESSION_PATH,
    STRUCTURED_SUMMARY,
    load_session,
    read_artifact,
)
from openscientist.peer_review.models import (
    CriterionCoverage,
    IssueSeverity,
    ReviewDecision,
    ReviewIssue,
    ReviewResult,
)
from openscientist.peer_review.session import apply_review_result

_TARGET = re.compile(r"Write only `([^`]+)`")


class _ScriptedAgent:
    """The external model boundary: deterministic turns over real tools/files."""

    file_write_tool = "apply_patch"

    def __init__(self, job_id: str, job_dir: Path, role: str) -> None:
        self.job_id = job_id
        self.job_dir = job_dir
        self.role = role
        self.model_profile = SimpleNamespace(context_window_tokens=131_072)

    def apply_runtime_environment(self) -> None:
        return None

    def prompt_fragments(self) -> SimpleNamespace:
        return SimpleNamespace(mcp_tool_prefix="")

    async def prepare_job_workspace(self, *, use_hypotheses: bool = False) -> None:
        return None

    async def warm_model_profile(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    async def run_iteration(self, prompt: str, *, reset_session: bool = False) -> IterationResult:
        del reset_session
        if self.role == "discovery":
            if "Begin autonomous discovery" in prompt:
                ks = await KnowledgeState.load_from_database(self.job_id)
                hypothesis_id = ks.add_hypothesis("Treatment changes metabolite Y")
                ks.add_literature(
                    "1234567",
                    "Treatment changes metabolite Y",
                    "Treatment increased metabolite Y in the controlled cohort.",
                )
                ks.update_hypothesis(
                    hypothesis_id,
                    {
                        "status": "supported",
                        "result": {
                            "summary": "Treatment increased Y",
                            "p_value": "p=0.01",
                        },
                    },
                )
                finding_id = ks.add_finding(
                    "Metabolite Y increases",
                    "before evidence: 2.1-fold increase",
                    supporting_hypotheses=[hypothesis_id],
                )
                for finding in ks.data["findings"]:
                    if finding["id"] == finding_id:
                        finding["biological_interpretation"] = "Initial interpretation"
                await ks.save_to_database(self.job_id)
                return self._success("Discovery recorded H001 and F001.")

            if "set_consensus_answer" in prompt:
                ks = await KnowledgeState.load_from_database(self.job_id)
                if ks.data.get("review_history"):
                    answer = "After review, treatment changes metabolite Y."
                else:
                    answer = "Treatment changes metabolite Y."
                ks.data["consensus_answer"] = answer
                await ks.save_to_database(self.job_id)
                return self._success(answer)

            if "All iterations are complete" in prompt or "Your previous turn did NOT" in prompt:
                session = (
                    load_session(self.job_dir) if (self.job_dir / SESSION_PATH).exists() else None
                )
                if session is not None and session.decision is not None:
                    report = (
                        "# Revised Report\n\nH001 changed after review; "
                        "the positive-control limitation remains.\n"
                    )
                else:
                    report = "# Pre-review Report\n\nInitial claim.\n"
                (self.job_dir / "final_report.md").write_text(report, encoding="utf-8")
                return self._success("Report written.")

        if self.role in ("review", "revision"):
            target = _TARGET.search(prompt)
            if target:
                relative = target.group(1)
                content = self._artifact_content(relative, prompt)
                if relative == FINAL_REVIEW:
                    self._submit_review()
                return self._success(content)

        if "Revision turn" in prompt:
            await self._revision()
            return self._success("R1 revised H001 and F001 and closed I001 and I002.")

        if "Deterministic Review Facts" in prompt:
            return self._success("Review revised H001 using PMID:1234567.")

        raise AssertionError(f"unscripted turn for role={self.role}: {prompt[:300]}")

    @staticmethod
    def _success(output: str) -> IterationResult:
        return IterationResult(
            outcome=TurnOutcome.COMPLETED,
            output=output,
            tool_calls=1,
            transcript=[],
        )

    @staticmethod
    def _markdown(title: str, output: str) -> str:
        return f"# {title}\n\n## Method\nDeterministic turn.\n\n## Output\n{output}\n\n## Provenance\nPMID:1234567\n"

    def _artifact_content(self, relative: str, prompt: str) -> str:
        if "05_qa_" in relative:
            pair_match = re.search(
                r"with exactly\s+(\d+)\s+Q&A pairs|Pairs:\*\*\s+(\d+)",
                prompt,
            )
            assert pair_match is not None
            pair_count = int(pair_match.group(1) or pair_match.group(2))
            pairs = "\n\n".join(
                f"### Q{index}\nDoes the claim hold?\n\n### A{index}\n"
                "Verified against PMID:1234567.\n\n"
                "=== Query Agent (probing) ===\nquestion\n=== END Query Agent ===\n"
                "=== Answer Generator (verifying) ===\nanswer\n=== END Answer Generator ==="
                for index in range(1, pair_count + 1)
            )
            return (
                "# Criterion Q&A\n\n## Method\n- **Mode:** `self-reflection`\n\n"
                f"## Output\n{pairs}\n\n## Provenance\nPMID:1234567\n"
            )
        if relative == FINAL_REVIEW:
            return self._markdown("Final Review", "Weak accept after evidence review.")
        if relative == STRUCTURED_SUMMARY:
            return self._markdown("Structured Summary", "Claims, method and evidence.")
        title = Path(relative).stem.replace("_", " ").title()
        return self._markdown(title, "Evidence-backed review artifact.")

    def _submit_review(self) -> None:
        job_dir = self.job_dir
        session = load_session(job_dir)
        result = ReviewResult(
            decision=ReviewDecision.WEAK_ACCEPT,
            confidence=4,
            criteria_coverage={
                criterion.slug: CriterionCoverage.COVERED for criterion in session.qa_criteria
            },
            issues=[
                ReviewIssue(
                    id="I001",
                    severity=IssueSeverity.HIGH,
                    criterion="technical-soundness",
                    source_artifact=STRUCTURED_SUMMARY,
                    evidence="The initial evidence lacked the corrected grouping.",
                    hypothesis_id="H001",
                    finding_id="F001",
                ),
                ReviewIssue(
                    id="I002",
                    severity=IssueSeverity.MEDIUM,
                    criterion="reproducibility",
                    source_artifact=RETRIEVED_LITERATURE,
                    evidence="A positive-control limitation remains.",
                ),
            ],
        )
        apply_review_result(job_dir, session, result)

    async def _revision(self) -> None:
        ks = await KnowledgeState.load_from_database(self.job_id)
        ks.revise_hypothesis(
            "H001",
            {
                "status": "supported",
                "result": {"summary": "Corrected grouping still supports H001"},
            },
            issue_id="I001",
            evidence="The analysis used the recorded group labels.",
        )
        ks.revise_finding(
            "F001",
            evidence="after evidence: 2.0-fold increase",
            interpretation="Corrected interpretation",
            issue_id="I001",
            change_evidence="Reran with the recorded grouping.",
        )
        ks.record_review_issue(
            issue_id="I002",
            title="Positive-control limitation",
            evidence="No positive control is reported.",
        )
        ks.set_review_issue_status(
            "I002",
            "resolved",
            resolution="Revision reported the limitation.",
        )
        await ks.save_to_database(self.job_id)

        job_dir = self.job_dir
        session = load_session(job_dir)
        for issue_id in ("I001", "I002"):
            issue = next(item for item in session.issues if item.id == issue_id)
            from openscientist.peer_review.models import IssueStatus
            from openscientist.peer_review.session import replace_issue

            issue.status = IssueStatus.RESOLVED
            issue.resolution = "Revision recorded the limitation."
            replace_issue(job_dir, session, issue)


@pytest.mark.asyncio
async def test_peer_reviewed_job_runs_real_orchestration_and_filesystem(
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    job_id = str(uuid4())
    manager = JobManager(jobs_dir=tmp_path)
    await manager.create_job(
        job_id=job_id,
        research_question="Does treatment change metabolite Y?",
        data_files=[],
        max_iterations=1,
        use_hypotheses=True,
        auto_start=False,
        owner_id=None,
        peer_review_enabled=True,
        peer_review_literature_rounds=1,
        peer_review_qa_pairs_per_criterion=1,
        peer_review_iterations=2,
    )
    await set_job_status(
        job_id,
        JobStatus.RUNNING,
        allowed_from={JobStatus.PENDING},
    )
    job_dir = tmp_path / job_id

    scripted = _ScriptedAgent(job_id, job_dir, "discovery")

    def build_agent(*_args, **_kwargs):
        return scripted

    def review_agent(_prompt: str, _job_dir: Path, role: str):
        return _ScriptedAgent(job_id, _job_dir, role)

    async def budget_allows(*, job_id: str) -> BudgetCheck:
        del job_id
        return BudgetCheck(True, None, None)

    with (
        patch(
            "openscientist.orchestrator.discovery._build_agent_executor",
            side_effect=build_agent,
        ),
        patch(
            "openscientist.peer_review.orchestrator._review_agent",
            side_effect=review_agent,
        ),
        patch(
            "openscientist.peer_review.summary._review_agent",
            side_effect=review_agent,
        ),
        patch(
            "openscientist.peer_review.orchestrator.ask_budget",
            side_effect=budget_allows,
        ),
        patch(
            "openscientist.orchestrator.report._try_generate_report_pdf",
            new_callable=AsyncMock,
        ) as render_outputs,
    ):
        result = await run_discovery_async(job_dir)

    assert result["status"] == "completed"
    assert (
        job_dir.joinpath(PRE_REVIEW_REPORT)
        .read_text(encoding="utf-8")
        .startswith("# Pre-review Report")
    )
    assert job_dir.joinpath(FINAL_REVIEW).exists()
    assert job_dir.joinpath(REVIEW_RESULT).exists()
    assert job_dir.joinpath(REVIEW_SUMMARY).exists()
    summary = read_artifact(job_dir, REVIEW_SUMMARY)
    assert "Weak Accept" in summary
    assert "H001" in summary
    assert "Positive-control limitation" in summary
    assert read_artifact(job_dir, STRUCTURED_SUMMARY).startswith("# Structured Summary")
    assert render_outputs.await_count == 1

    final = KnowledgeState.load_from_database  # keep the real loader in the assertion path
    ks = await final(job_id)
    assert ks.data["iteration"] == 1
    assert ks.data["hypotheses"][0]["review_history"]
    assert ks.data["findings"][0]["evidence"].startswith("after evidence")
    assert len(ks.data["findings"]) == 2
    assert ks.data["findings"][1]["finding_type"] == "review_issue"

    job = (await db_session.execute(select(Job).where(Job.id == job_id))).scalar_one()
    assert job.status == "completed"
    assert job.max_iterations == 1
    await manager.delete_job(job_id)
