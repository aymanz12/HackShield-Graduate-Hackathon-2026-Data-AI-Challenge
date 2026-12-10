"""Loaders for data/sample-claim and data/synthetic-dataset."""

import json
from pathlib import Path
from typing import Any

from vericlaim.config import settings
from vericlaim.schemas.claim import AttachmentInput, ClaimInput, IncidentInput, PolicyRecord


def load_sample_claim(root: Path | None = None) -> ClaimInput:
    project_root = root or settings.project_root
    sample_dir = project_root / "data" / "sample-claim"
    raw = json.loads((sample_dir / "claim.json").read_text(encoding="utf-8"))
    return ClaimInput(
        claim_id=raw["claim_id"],
        domain=raw.get("domain", "auto"),
        declared_at=raw.get("declared_at"),
        incident=IncidentInput(**raw["incident"]),
        policy=PolicyRecord(**raw["policy"]),
        attachments=[AttachmentInput(**a) for a in raw.get("attachments", [])],
        base_dir=str(sample_dir),
    )


def load_synthetic_claims(root: Path | None = None) -> tuple[list[ClaimInput], dict[str, dict[str, Any]]]:
    project_root = root or settings.project_root
    syn_dir = project_root / "data" / "synthetic-dataset"
    claims_raw = json.loads((syn_dir / "claims.json").read_text(encoding="utf-8"))
    policies_raw = json.loads((syn_dir / "policies.json").read_text(encoding="utf-8"))
    expected_raw = json.loads((syn_dir / "expected-results.json").read_text(encoding="utf-8"))

    policies_by_id = {p["policy_id"]: PolicyRecord(**p) for p in policies_raw}
    expected_by_id = {e["claim_id"]: e for e in expected_raw}

    claims: list[ClaimInput] = []
    for raw in claims_raw:
        inc_dict = dict(raw["incident"])
        if "estimated_amount_eur" not in inc_dict and "estimated_amount_eur" in raw:
            inc_dict["estimated_amount_eur"] = raw["estimated_amount_eur"]
        policy = policies_by_id[raw["policy_id"]]
        attachments = [AttachmentInput(path=p) for p in raw.get("attachments", [])]
        claims.append(
            ClaimInput(
                claim_id=raw["claim_id"],
                domain="auto",
                reported_by=raw.get("reported_by", "policyholder"),
                incident=IncidentInput(**inc_dict),
                policy=policy,
                attachments=attachments,
                base_dir=str(syn_dir),
            )
        )
    return claims, expected_by_id
