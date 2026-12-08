from __future__ import annotations

import pytest

from openscientist.knowledge_state import KnowledgeState
from openscientist.peer_review.orchestrator import PeerReviewRunError
from openscientist.peer_review.summary import validate_narrative


def test_hypothesis_and_finding_revisions_retain_history() -> None:
    ks = KnowledgeState("job", "Question?", 3)
    hypothesis_id = ks.add_hypothesis("X causes Y")
    finding_id = ks.add_finding("Y rises", "before evidence")
    ks.revise_hypothesis(
        hypothesis_id,
        {"status": "supported", "result": {"summary": "tested"}},
        issue_id="I001",
        evidence="new analysis",
    )
    ks.revise_finding(
        finding_id,
        evidence="after evidence",
        interpretation="revised interpretation",
        issue_id="I001",
        change_evidence="recomputed with the correct grouping",
    )

    hypothesis = ks.data["hypotheses"][0]
    finding = ks.data["findings"][0]

    assert hypothesis["review_history"][0]["previous_state"]["status"] == "pending"
    assert hypothesis["review_history"][0]["new_state"]["status"] == "supported"
    assert finding["id"] == finding_id
    assert finding["title"] == "Y rises"
    assert finding["review_history"][0]["previous_state"]["evidence"] == "before evidence"


def test_unmapped_issue_creates_one_unresolved_finding() -> None:
    ks = KnowledgeState("job", "Question?", 3)
    first = ks.record_review_issue(
        issue_id="I001",
        title="Control omission",
        evidence="The only control was excluded.",
    )
    second = ks.record_review_issue(
        issue_id="I001",
        title="Control omission",
        evidence="The only control was excluded.",
    )
    assert first == second
    assert len(ks.data["hypotheses"]) == 0
    assert len(ks.data["findings"]) == 1
    assert ks.data["findings"][0]["finding_type"] == "review_issue"
    assert ks.data["findings"][0]["review_issue_status"] == "unresolved"
    assert ks.confirmed_findings == []


def test_review_narrative_rejects_unknown_hypothesis() -> None:
    with pytest.raises(PeerReviewRunError, match="unknown hypothesis"):
        validate_narrative(
            "H999 changed result.",
            allowed_hypothesis_ids={"H001"},
            allowed_pmids={"1234567"},
        )


def test_review_narrative_rejects_unknown_citation() -> None:
    with pytest.raises(ValueError, match="unknown citations"):
        validate_narrative(
            "Evidence from PMID:9999999.",
            allowed_hypothesis_ids={"H001"},
            allowed_pmids={"1234567"},
        )
