"""Decision, citation, trace, and letter schemas."""

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field

from vericlaim.schemas.claim import ErrorState
from vericlaim.schemas.evidence_store import EvidenceStore


class DecisionType(str, Enum):
    COVERED = "covered"
    NOT_COVERED = "not_covered"
    UNDETERMINED = "undetermined"


class RouteType(str, Enum):
    AUTOMATIC = "automatic"
    HUMAN_REVIEW = "human_review"
    FRAUD_REVIEW = "fraud_review"


class FraudRiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class RetrievedClause(BaseModel):
    clause_id: str
    title: str
    text: str
    score: float = Field(default=0.0, ge=0.0)
    matched_evidence_ids: list[str] = Field(default_factory=list)


class SettlementLetter(BaseModel):
    subject: str
    recipient_role: str = "policyholder"
    body: str
    cited_evidence_ids: list[str] = Field(default_factory=list)
    cited_clauses: list[str] = Field(default_factory=list)


class StageTrace(BaseModel):
    stage: str
    status: str  # ok | warning | error | skipped
    duration_ms: float
    detail: str = ""
    error_state: ErrorState | None = None


class DecisionResult(BaseModel):
    """Output decision format matching RESULTS_EXPECTATIONS.md."""

    claim_id: str
    decision: DecisionType
    route: RouteType
    fraud_score: float = Field(..., ge=0.0, le=1.0)
    fraud_risk: FraudRiskLevel = FraudRiskLevel.LOW
    fraud_signals: list[str] = Field(default_factory=list)
    eligible_amount_eur: float | None = None
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    needs_human_review: bool = False
    explanation: str
    error_states: list[ErrorState] = Field(default_factory=list)


class ClaimProcessingResult(BaseModel):
    """Full end-to-end processing artifact returned by the orchestrator and API."""

    decision: DecisionResult
    evidence_store: EvidenceStore
    retrieved_clauses: list[RetrievedClause] = Field(default_factory=list)
    letter: SettlementLetter | None = None
    traces: list[StageTrace] = Field(default_factory=list)
    total_duration_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    blind_arbiter_verified: bool = True
    domain_classification: dict[str, Any] = Field(default_factory=dict)
    human_review_resolution: dict[str, Any] | None = None
