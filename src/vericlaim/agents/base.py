"""Common agent output structures."""

from dataclasses import dataclass, field

from vericlaim.schemas.claim import ErrorState
from vericlaim.schemas.evidence_store import EvidenceItem


@dataclass
class SpecialistOutput:
    agent_name: str
    evidences: list[EvidenceItem] = field(default_factory=list)
    error_states: list[ErrorState] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    estimated_cost_usd: float = 0.0
