"""Input schemas for incoming claims, attachments, policies, and error states."""

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field, field_validator


class ErrorState(str, Enum):
    """Minimum observable error states specified in ARCHITECTURE.md."""

    INVALID_INPUT = "invalid_input"
    LOW_QUALITY = "low_quality"
    EXTRACTION_FAILED = "extraction_failed"
    CITATION_INVALID = "citation_invalid"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


class IncidentInput(BaseModel):
    date: str
    type: str = "collision"
    location: str | None = None
    description: str
    estimated_amount_eur: float | None = Field(default=None, ge=0)


class AttachmentInput(BaseModel):
    type: str | None = None
    path: str


class PolicyRecord(BaseModel):
    policy_id: str
    product: str = "auto-standard"
    effective_from: str = "2026-01-01"
    effective_to: str = "2026-12-31"
    coverage: list[str] = Field(default_factory=lambda: ["collision_damage"])
    deductible_eur: float = Field(default=300.0, ge=0)

    @field_validator("coverage", mode="before")
    @classmethod
    def _coerce_coverage_list(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        return list(value)


class ClaimInput(BaseModel):
    """Normalized claim dossier accepted by the deterministic orchestrator."""

    claim_id: str = Field(..., min_length=1)
    domain: str = "auto"
    declared_at: str | None = None
    reported_by: str = "policyholder"
    incident: IncidentInput
    policy: PolicyRecord
    attachments: list[AttachmentInput] = Field(default_factory=list)
    base_dir: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
