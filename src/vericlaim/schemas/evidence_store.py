"""Typed EvidenceStore schema strictly enforcing contracts/evidence-store.schema.json."""

import json
from enum import Enum
from pathlib import Path
from typing import Any
import jsonschema
from pydantic import BaseModel, Field, field_validator


class SourceType(str, Enum):
    FORM = "form"
    IMAGE = "image"
    PDF = "pdf"
    AUDIO = "audio"
    CONTRACT = "contract"


class ConsistencyStatus(str, Enum):
    CONSISTENT = "consistent"
    AMBIGUOUS = "ambiguous"
    INCONSISTENT = "inconsistent"


class EvidenceItem(BaseModel):
    evidence_id: str = Field(..., pattern=r"^ev-[a-z0-9-]+$")
    source_type: SourceType
    source_ref: str | None = None
    claim: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    attributes: dict[str, Any] = Field(default_factory=dict)

    @field_validator("evidence_id")
    @classmethod
    def check_evidence_id(cls, value: str) -> str:
        if not value.startswith("ev-"):
            raise ValueError("evidence_id must start with 'ev-'")
        return value


class FraudAssessment(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0)
    signals: list[str] = Field(default_factory=list)
    model_details: dict[str, Any] = Field(default_factory=dict)


class ConsistencyReport(BaseModel):
    status: ConsistencyStatus
    issues: list[str] = Field(default_factory=list)


class EvidenceStore(BaseModel):
    """Typed boundary between specialist agents and the blind arbiter."""

    claim_id: str
    domain: str = Field(default="auto", pattern=r"^auto$")
    evidences: list[EvidenceItem] = Field(default_factory=list)
    fraud: FraudAssessment = Field(
        default_factory=lambda: FraudAssessment(score=0.0, signals=[])
    )
    consistency: ConsistencyReport = Field(
        default_factory=lambda: ConsistencyReport(status=ConsistencyStatus.CONSISTENT, issues=[])
    )

    def evidence_ids(self) -> set[str]:
        return {item.evidence_id for item in self.evidences}

    def get(self, evidence_id: str) -> EvidenceItem | None:
        for item in self.evidences:
            if item.evidence_id == evidence_id:
                return item
        return None

    def to_contract_dict(self) -> dict[str, Any]:
        """Export strictly matching contracts/evidence-store.schema.json."""
        return {
            "claim_id": self.claim_id,
            "domain": self.domain,
            "evidences": [
                {
                    "evidence_id": ev.evidence_id,
                    "source_type": ev.source_type.value,
                    **({"source_ref": ev.source_ref} if ev.source_ref is not None else {}),
                    "claim": ev.claim,
                    "confidence": round(float(ev.confidence), 4),
                    "attributes": ev.attributes,
                }
                for ev in self.evidences
            ],
            "fraud": {
                "score": round(float(self.fraud.score), 4),
                "signals": list(self.fraud.signals),
            },
            "consistency": {
                "status": self.consistency.status.value,
                "issues": list(self.consistency.issues),
            },
        }

    def validate_against_json_schema(self, schema_path: Path) -> None:
        """Validate serialized EvidenceStore against the official JSON Schema."""
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        jsonschema.validate(instance=self.to_contract_dict(), schema=schema)
