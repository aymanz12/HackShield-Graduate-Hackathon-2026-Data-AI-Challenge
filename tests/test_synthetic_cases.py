"""Automated tests for data/sample-claim and data/synthetic-dataset (CLM-SYN-001..004)."""

from vericlaim.agents.blind_arbiter import validate_citations
from vericlaim.config import settings
from vericlaim.evaluation.dataset_loader import load_sample_claim, load_synthetic_claims
from vericlaim.orchestrator.pipeline import VeriClaimOrchestrator


def test_sample_demo_claim() -> None:
    orch = VeriClaimOrchestrator()
    res = orch.process_claim_sync(load_sample_claim())

    res.evidence_store.validate_against_json_schema(settings.schema_path)
    assert res.decision.claim_id == "CLM-DEMO-001"
    assert res.decision.decision.value == "covered"
    assert res.decision.route.value == "automatic"
    assert res.decision.eligible_amount_eur == 1550
    assert res.decision.fraud_score < 0.30
    assert "C-01" in res.decision.citations
    assert "C-05" in res.decision.citations


def test_synthetic_dataset_four_cases() -> None:
    orch = VeriClaimOrchestrator()
    claims, expected = load_synthetic_claims()
    valid_clause_ids = orch.contract_reasoner.valid_clause_ids()

    assert len(claims) == 4

    for claim in claims:
        res = orch.process_claim_sync(claim)
        exp = expected[claim.claim_id]

        # 1. Strict JSON Schema validation of EvidenceStore
        res.evidence_store.validate_against_json_schema(settings.schema_path)

        # 2. Expected decision & route
        assert res.decision.decision.value == exp["coverage_decision"], claim.claim_id
        assert res.decision.route.value == exp["route"], claim.claim_id

        # 3. Required citations & zero invalid citations
        for req_c in exp["required_citations"]:
            assert req_c in res.decision.citations, f"{claim.claim_id} missing {req_c}"
        _, invalid = validate_citations(res.decision.citations, res.evidence_store, valid_clause_ids)
        assert invalid == [], f"{claim.claim_id} invalid citations: {invalid}"

        if claim.claim_id == "CLM-SYN-001":
            assert res.decision.eligible_amount_eur == 1550
            assert res.decision.fraud_risk.value == "low"
        elif claim.claim_id == "CLM-SYN-002":
            assert res.decision.needs_human_review is True
            assert res.decision.fraud_risk.value == "unknown"
        elif claim.claim_id == "CLM-SYN-003":
            assert res.decision.needs_human_review is True
            assert res.decision.fraud_risk.value == "high"
            assert "sans accusation" in res.decision.explanation.lower()
        elif claim.claim_id == "CLM-SYN-004":
            assert res.decision.eligible_amount_eur == 0.0
            assert res.decision.fraud_risk.value == "low"
