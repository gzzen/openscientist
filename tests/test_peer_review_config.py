from __future__ import annotations

import pytest
from pydantic import ValidationError

from openscientist.api.endpoints.jobs import JobCreate


def test_peer_review_requires_hypothesis_tracking() -> None:
    with pytest.raises(ValidationError, match="requires use_hypotheses"):
        JobCreate.model_validate(
            {
                "research_question": "Question?",
                "peer_review_enabled": True,
                "use_hypotheses": False,
            }
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("peer_review_literature_rounds", 0),
        ("peer_review_literature_rounds", 4),
        ("peer_review_qa_pairs_per_criterion", 0),
        ("peer_review_qa_pairs_per_criterion", 6),
        ("peer_review_iterations", 0),
        ("peer_review_iterations", 6),
    ],
)
def test_peer_review_configuration_ranges_are_enforced(field: str, value: int) -> None:
    payload = {
        "research_question": "Question?",
        "use_hypotheses": True,
        "peer_review_enabled": True,
        field: value,
    }
    with pytest.raises(ValidationError):
        JobCreate.model_validate(payload)
