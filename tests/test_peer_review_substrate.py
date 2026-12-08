from __future__ import annotations

from pathlib import Path

import pytest

from openscientist.job_files import ensure_job_directory
from openscientist.knowledge_state import KnowledgeState
from openscientist.peer_review.artifacts import (
    LITERATURE_ROUNDS,
    SESSION_PATH,
    STRUCTURED_SUMMARY,
    PeerReviewArtifactError,
    ensure_review_layout,
    first_incomplete_phase,
    load_session,
    qa_artifact,
    save_session,
    validate_qa_artifact,
    write_artifact,
)
from openscientist.peer_review.models import PhaseStatus, ReviewPhaseName
from openscientist.peer_review.session import (
    begin_phase,
    complete_phase,
    initialize_review,
)


def _ks() -> KnowledgeState:
    ks = KnowledgeState("job", "Does X change Y?", 4)
    hypothesis_id = ks.add_hypothesis("X changes Y")
    finding_id = ks.add_finding("Observed change", "p=0.01")
    ks.update_hypothesis(hypothesis_id, {"status": "supported"})
    assert finding_id == "F001"
    ks.data["consensus_answer"] = "X changes Y."
    return ks


def test_session_round_trip_preserves_configuration_and_baseline(tmp_path: Path) -> None:
    ks = _ks()
    session = initialize_review(
        tmp_path,
        literature_rounds=2,
        qa_pairs_per_criterion=4,
        max_revisions=3,
        ks=ks,
    )
    save_session(tmp_path, session)

    loaded = load_session(tmp_path)

    assert loaded.configuration.literature_rounds == 2
    assert loaded.qa_pairs_per_criterion == 4
    assert loaded.baseline.hypotheses == ks.data["hypotheses"]
    assert loaded.baseline.findings == ks.data["findings"]
    assert loaded.phases[ReviewPhaseName.ONBOARDING].status is PhaseStatus.COMPLETED
    assert loaded.resume_from is ReviewPhaseName.SUMMARY


def test_first_incomplete_phase_skips_completed_artifacts(tmp_path: Path) -> None:
    session = initialize_review(
        tmp_path,
        literature_rounds=1,
        qa_pairs_per_criterion=2,
        max_revisions=3,
        ks=_ks(),
    )
    begin_phase(session, ReviewPhaseName.SUMMARY)
    write_artifact(
        tmp_path,
        STRUCTURED_SUMMARY,
        "# Structured Summary\n\n## Method\nM\n\n## Output\nO\n\n## Provenance\nP\n",
    )
    complete_phase(
        tmp_path,
        session,
        ReviewPhaseName.SUMMARY,
        notes="done",
        artifacts=[STRUCTURED_SUMMARY],
    )

    assert first_incomplete_phase(tmp_path, load_session(tmp_path)) is ReviewPhaseName.LITERATURE


def test_missing_or_corrupt_session_fails_safely(tmp_path: Path) -> None:
    ensure_review_layout(tmp_path)
    with pytest.raises(PeerReviewArtifactError, match="missing"):
        load_session(tmp_path)
    write_artifact(tmp_path, SESSION_PATH, "{not json")
    with pytest.raises(PeerReviewArtifactError, match="malformed"):
        load_session(tmp_path)


def test_symlinked_artifact_is_refused(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    ensure_review_layout(tmp_path)
    outside = tmp_path_factory.mktemp("outside") / "secret.md"
    outside.write_text("secret", encoding="utf-8")
    target = tmp_path / STRUCTURED_SUMMARY
    target.symlink_to(outside)
    with pytest.raises(PeerReviewArtifactError, match="missing, unsafe"):
        from openscientist.peer_review.artifacts import read_artifact

        read_artifact(tmp_path, STRUCTURED_SUMMARY)
    assert outside.read_text(encoding="utf-8") == "secret"


def test_symlinked_review_directory_is_refused(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    outside = tmp_path_factory.mktemp("outside")
    (tmp_path / ".brain").symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError):
        ensure_job_directory(tmp_path, ".brain/raw")


def test_qa_artifact_requires_exact_pair_count_and_mode() -> None:
    content = """# Q&A — Technical Soundness

## Method
- **Mode:** `self-reflection`

## Output
### Q1
Q?
### A1
A.
### Q2
Q?
### A2
A.

## Provenance
None outside artifacts.
"""
    validate_qa_artifact(content, 2, qa_artifact("technical-soundness"))
    with pytest.raises(PeerReviewArtifactError, match="exactly"):
        validate_qa_artifact(content, 3, qa_artifact("technical-soundness"))


def test_literature_artifacts_use_scholarpeer_names() -> None:
    assert [Path(path).name for path in LITERATURE_ROUNDS] == [
        "02a_literature_round1.md",
        "02b_literature_round2.md",
        "02c_literature_round3.md",
    ]
