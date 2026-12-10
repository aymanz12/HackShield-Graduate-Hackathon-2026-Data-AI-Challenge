"""Tests for Blind Arbiter isolation, Citation Guard, prompt-injection defense, and VehiDE parser."""

import json
from pathlib import Path
import tempfile

from vericlaim.agents.blind_arbiter import BlindArbiter
from vericlaim.integrations.vehide_adapter import VehideDatasetAdapter
from vericlaim.orchestrator.pipeline import VeriClaimOrchestrator
from vericlaim.schemas.claim import AttachmentInput, ClaimInput, ErrorState, IncidentInput, PolicyRecord


def test_blind_arbiter_runs_without_raw_files() -> None:
    """Prove the Blind Arbiter succeeds even after all raw attachment files are deleted."""
    orch = VeriClaimOrchestrator()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        quote = tmp / "quote.txt"
        quote.write_text("Montant total TTC: 1850 EUR\nDate du devis: 2026-11-18\nZone: portiere avant gauche\n", encoding="utf-8")
        svg = tmp / "damage-left-side.svg"
        svg.write_text(
            '<svg xmlns="http://www.w3.org/2000/svg"><text>DOMMAGE LATERAL portiere avant gauche</text>'
            '<rect fill="#dc4b4b" width="10" height="10"/></svg>',
            encoding="utf-8",
        )
        claim = ClaimInput(
            claim_id="CLM-BLIND-001",
            incident=IncidentInput(date="2026-11-17", type="collision", description="Choc lateral.", estimated_amount_eur=1850),
            policy=PolicyRecord(policy_id="POL-B1", coverage=["collision_damage"], deductible_eur=300),
            attachments=[AttachmentInput(path="quote.txt"), AttachmentInput(path="damage-left-side.svg")],
            base_dir=str(tmp),
        )
        res = orch.process_claim_sync(claim)

        # Delete raw files completely before calling BlindArbiter directly
        quote.unlink()
        svg.unlink()
        assert not quote.exists() and not svg.exists()

        arbiter = BlindArbiter()
        blind_decision = arbiter.arbitrate(
            store=res.evidence_store,
            retrieved_clauses=res.retrieved_clauses,
            valid_clause_ids=orch.contract_reasoner.valid_clause_ids(),
            error_states=[],
        )
        assert blind_decision.decision.value == "covered"
        assert blind_decision.eligible_amount_eur == 1550


def test_citation_guard_rejects_fabricated_ids() -> None:
    orch = VeriClaimOrchestrator()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        quote = tmp / "quote.txt"
        quote.write_text("Montant total TTC: 1500 EUR\nDate du devis: 2026-11-18\n", encoding="utf-8")
        claim = ClaimInput(
            claim_id="CLM-CIT-001",
            incident=IncidentInput(date="2026-11-17", type="collision", description="Choc.", estimated_amount_eur=1500),
            policy=PolicyRecord(policy_id="POL-C1", coverage=["collision_damage"], deductible_eur=300),
            attachments=[AttachmentInput(path="quote.txt")],
            base_dir=str(tmp),
        )
        res = orch.process_claim_sync(claim)

        arbiter = BlindArbiter()
        guarded = arbiter.arbitrate(
            store=res.evidence_store,
            retrieved_clauses=res.retrieved_clauses,
            valid_clause_ids=orch.contract_reasoner.valid_clause_ids(),
            error_states=[],
            proposed_extra_citations=["ev-invented-hallucination", "C-999"],
        )
        assert ErrorState.CITATION_INVALID in guarded.error_states
        assert guarded.needs_human_review is True
        assert "ev-invented-hallucination" not in guarded.citations
        assert "C-999" not in guarded.citations


def test_vehide_via_json_adapter() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        via_sample = {
            "_via_img_metadata": {
                "car_001.jpg12345": {
                    "filename": "car_001.jpg",
                    "regions": [
                        {
                            "shape_attributes": {"name": "polygon", "all_points_x": [10, 110, 110, 10], "all_points_y": [20, 20, 70, 70]},
                            "region_attributes": {"class": "mat_dent"},
                        }
                    ],
                }
            }
        }
        via_file = tmp / "0Val_via_annos.json"
        via_file.write_text(json.dumps(via_sample), encoding="utf-8")
        (tmp / "image").mkdir()

        adapter = VehideDatasetAdapter(tmp)
        assert adapter.is_available() is True
        parsed = adapter.parse_via_file(via_file)
        assert len(parsed) == 1
        assert parsed[0].filename == "car_001.jpg"
        assert parsed[0].damage_classes == ["mat_dent"]
        assert parsed[0].total_area_px == 5000.0
