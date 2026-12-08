"""Typed review state shared by the orchestrator, tools server and web app."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ReviewPhaseName(StrEnum):
    """ScholarPeer-compatible review phases."""

    ONBOARDING = "onboarding"
    SUMMARY = "summary"
    LITERATURE = "literature"
    HISTORIAN = "historian"
    BASELINE_SCOUT = "baseline_scout"
    QA = "qa"
    REVIEW = "review"


REVIEW_PHASE_ORDER: tuple[ReviewPhaseName, ...] = (
    ReviewPhaseName.ONBOARDING,
    ReviewPhaseName.SUMMARY,
    ReviewPhaseName.LITERATURE,
    ReviewPhaseName.HISTORIAN,
    ReviewPhaseName.BASELINE_SCOUT,
    ReviewPhaseName.QA,
    ReviewPhaseName.REVIEW,
)


class PhaseStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    SKIPPED = "skipped"


class ReviewDecision(StrEnum):
    ACCEPT = "accept"
    WEAK_ACCEPT = "weak_accept"
    BORDERLINE = "borderline"
    WEAK_REJECT = "weak_reject"
    REJECT = "reject"

    @classmethod
    def parse(cls, value: str) -> ReviewDecision:
        normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
        return cls(normalized)


class IssueSeverity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class IssueStatus(StrEnum):
    OPEN = "open"
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    NOT_APPLICABLE = "not_applicable"


class CriterionCoverage(StrEnum):
    COVERED = "covered"
    PARTIAL = "partial"
    NOT_COVERED = "not_covered"


class Criterion(BaseModel):
    """One generic review dimension inherited from ScholarPeer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slug: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    label: str = Field(min_length=1)
    definition: str = Field(min_length=1)


GENERIC_CRITERIA: tuple[Criterion, ...] = (
    Criterion(
        slug="novelty",
        label="Novelty & Originality",
        definition=(
            "Does the work present a substantively new idea, framing, dataset, or analysis "
            "that is not already established in prior work?"
        ),
    ),
    Criterion(
        slug="technical-soundness",
        label="Technical Soundness",
        definition=(
            "Are the methods correct and claims supported by adequate evidence, baselines, "
            "ablations and justified statistical inference?"
        ),
    ),
    Criterion(
        slug="clarity",
        label="Clarity & Presentation",
        definition=(
            "Are the research question, methods, evidence and limitations clear enough for a "
            "competent reader in the field to evaluate and reproduce the work?"
        ),
    ),
    Criterion(
        slug="significance",
        label="Significance & Impact",
        definition=(
            "Does the work address an important problem and materially advance understanding, "
            "practice, or future research?"
        ),
    ),
    Criterion(
        slug="reproducibility",
        label="Reproducibility",
        definition=(
            "Are data, code, parameters, provenance and compute requirements disclosed well "
            "enough to reproduce the reported results?"
        ),
    ),
)


class ReviewConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    literature_rounds: int = Field(default=1, ge=1, le=3)
    qa_pairs_per_criterion: int = Field(default=2, ge=1, le=5)
    max_revisions: int = Field(default=3, ge=1, le=5)


class PhaseState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: PhaseStatus = PhaseStatus.PENDING
    started_at: datetime | None = None
    completed_at: datetime | None = None
    notes: str = ""
    skip_reason: str = ""
    rounds_completed: int = Field(default=0, ge=0, le=3)
    criteria_progress: dict[str, PhaseStatus] = Field(default_factory=dict)

    def begin(self, now: datetime | None = None) -> None:
        self.status = PhaseStatus.IN_PROGRESS
        self.started_at = now or datetime.now(UTC)

    def complete(self, notes: str = "", now: datetime | None = None) -> None:
        timestamp = now or datetime.now(UTC)
        if self.started_at is None:
            self.started_at = timestamp
        self.status = PhaseStatus.COMPLETED
        self.completed_at = timestamp
        self.notes = notes


class BaselineSnapshot(BaseModel):
    """The analysis state immediately before review changed it."""

    model_config = ConfigDict(extra="forbid")

    hypotheses: list[dict[str, Any]] = Field(default_factory=list)
    findings: list[dict[str, Any]] = Field(default_factory=list)
    consensus_answer: str | None = None
    captured_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ReviewIssue(BaseModel):
    """One actionable concern in the structured review result."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{1,31}$")
    severity: IssueSeverity
    criterion: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    source_artifact: str = Field(min_length=1, max_length=500)
    evidence: str = Field(min_length=1, max_length=20_000)
    hypothesis_id: str | None = Field(default=None, pattern=r"^H\d{3,}$")
    finding_id: str | None = Field(default=None, pattern=r"^F\d{3,}$")
    status: IssueStatus = IssueStatus.OPEN
    resolution: str = ""
    resolved_at: datetime | None = None
    revised_at: datetime | None = None


class ReviewResult(BaseModel):
    """Validated output of the final review stage."""

    model_config = ConfigDict(extra="forbid")

    decision: ReviewDecision
    confidence: int = Field(ge=1, le=5)
    criteria_coverage: dict[str, CriterionCoverage]
    issues: list[ReviewIssue] = Field(default_factory=list)

    @field_validator("decision", mode="before")
    @classmethod
    def _normalize_decision(cls, value: object) -> object:
        return ReviewDecision.parse(str(value)) if isinstance(value, str) else value

    @model_validator(mode="after")
    def _unique_issue_ids(self) -> ReviewResult:
        ids = [issue.id for issue in self.issues]
        if len(ids) != len(set(ids)):
            raise ValueError("review issue ids must be unique")
        return self


class RevisionTurnRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    iteration: int = Field(ge=1, le=5)
    opened_issue_ids: list[str] = Field(default_factory=list)
    closed_issue_ids: list[str] = Field(default_factory=list)
    changed_hypothesis_ids: list[str] = Field(default_factory=list)
    changed_finding_ids: list[str] = Field(default_factory=list)
    made_progress: bool
    summary_path: str
    transcript_path: str
    completed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RevisionProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revisions_completed: int = Field(default=0, ge=0, le=5)
    max_revisions: int = Field(default=3, ge=1, le=5)
    stable_stop: bool = False
    exhausted: bool = False
    turns: list[RevisionTurnRecord] = Field(default_factory=list)


class PeerReviewSession(BaseModel):
    """Single source of truth for one job's review and revision state."""

    model_config = ConfigDict(extra="forbid")

    protocol: Literal["OpenScholarPeer"] = "OpenScholarPeer"
    version: Literal["2.0"] = "2.0"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    configuration: ReviewConfiguration
    qa_criteria: list[Criterion] = Field(default_factory=lambda: list(GENERIC_CRITERIA))
    qa_pairs_per_criterion: int = Field(default=2, ge=1, le=5)
    phases: dict[ReviewPhaseName, PhaseState] = Field(
        default_factory=lambda: {phase: PhaseState() for phase in REVIEW_PHASE_ORDER}
    )
    decision: ReviewDecision | None = None
    confidence: int | None = Field(default=None, ge=1, le=5)
    issues: list[ReviewIssue] = Field(default_factory=list)
    revision_progress: RevisionProgress = Field(default_factory=RevisionProgress)
    completed_artifacts: list[str] = Field(default_factory=list)
    baseline: BaselineSnapshot
    resume_from: ReviewPhaseName | Literal["completed"] = ReviewPhaseName.ONBOARDING
    notes: str = ""

    @model_validator(mode="after")
    def _consistent_configuration(self) -> PeerReviewSession:
        if self.qa_pairs_per_criterion != self.configuration.qa_pairs_per_criterion:
            self.qa_pairs_per_criterion = self.configuration.qa_pairs_per_criterion
        if self.revision_progress.max_revisions != self.configuration.max_revisions:
            self.revision_progress.max_revisions = self.configuration.max_revisions
        return self

    def mark_artifact(self, relative: str) -> None:
        if relative not in self.completed_artifacts:
            self.completed_artifacts.append(relative)
        self.updated_at = datetime.now(UTC)

    def open_issues(self) -> list[ReviewIssue]:
        return [issue for issue in self.issues if issue.status is IssueStatus.OPEN]
