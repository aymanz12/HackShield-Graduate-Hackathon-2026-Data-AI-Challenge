"""FastAPI REST API & Demo Portal for VeriClaim (Team COGNIXALPHA)."""

from pathlib import Path
import tempfile
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from vericlaim.config import settings
from vericlaim.evaluation.dataset_loader import load_sample_claim, load_synthetic_claims
from vericlaim.orchestrator.pipeline import VeriClaimOrchestrator
from vericlaim.schemas.claim import AttachmentInput, ClaimInput, IncidentInput, PolicyRecord
from vericlaim.schemas.decision import ClaimProcessingResult


app = FastAPI(
    title="VeriClaim API - Team COGNIXALPHA",
    description="Multimodal Auto Insurance Claim Triage, Explainable Fraud Scoring, and Blind Arbitration.",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

orchestrator = VeriClaimOrchestrator()
PROCESSED_STORE: dict[str, ClaimProcessingResult] = {}


class ReviewActionRequest(BaseModel):
    reviewer_name: str
    resolution: str  # approved | rejected | escalated_to_siu
    notes: str = ""


@app.get("/", response_class=HTMLResponse)
async def root_portal() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "team": "COGNIXALPHA",
        "llm_configured": settings.has_llm,
        "vehide_available": orchestrator.image_agent.vehide.is_available(),
    }


@app.get("/api/claims/presets")
async def list_presets() -> dict[str, Any]:
    sample = load_sample_claim()
    synthetic, expected = load_synthetic_claims()
    return {
        "sample": sample.model_dump(),
        "synthetic": [c.model_dump() for c in synthetic],
        "expected": expected,
    }


@app.post("/api/claims/process", response_model=ClaimProcessingResult)
async def process_claim_json(claim: ClaimInput) -> ClaimProcessingResult:
    result = orchestrator.process_claim_sync(claim)
    PROCESSED_STORE[claim.claim_id] = result
    return result


@app.post("/api/claims/run-preset/{claim_id}", response_model=ClaimProcessingResult)
async def run_preset_claim(claim_id: str) -> ClaimProcessingResult:
    sample = load_sample_claim()
    synthetic, _ = load_synthetic_claims()
    all_claims = {c.claim_id: c for c in [sample, *synthetic]}
    if claim_id not in all_claims:
        raise HTTPException(status_code=404, detail=f"Unknown preset claim_id: {claim_id}")
    result = orchestrator.process_claim_sync(all_claims[claim_id])
    PROCESSED_STORE[claim_id] = result
    return result


@app.post("/api/claims/upload", response_model=ClaimProcessingResult)
async def upload_and_process_claim(
    claim_id: str = Form(...),
    incident_date: str = Form(...),
    incident_type: str = Form("collision"),
    description: str = Form(...),
    estimated_amount_eur: float = Form(...),
    policy_id: str = Form("POL-CUSTOM-001"),
    coverage: str = Form("collision_damage"),
    deductible_eur: float = Form(300.0),
    files: list[UploadFile] = File(default=[]),
) -> ClaimProcessingResult:
    """Client portal endpoint allowing real image/PDF/TXT uploads into temporary workspace."""
    with tempfile.TemporaryDirectory(prefix="vericlaim_upload_") as tmpdir:
        tmp_path = Path(tmpdir)
        attachments: list[AttachmentInput] = []
        for f in files:
            if not f.filename:
                continue
            safe_name = Path(f.filename).name
            dest = tmp_path / safe_name
            dest.write_bytes(await f.read())
            attachments.append(AttachmentInput(path=safe_name))

        claim = ClaimInput(
            claim_id=claim_id,
            domain="auto",
            incident=IncidentInput(
                date=incident_date,
                type=incident_type,
                description=description,
                estimated_amount_eur=estimated_amount_eur,
            ),
            policy=PolicyRecord(
                policy_id=policy_id,
                coverage=[c.strip() for c in coverage.split(",") if c.strip()],
                deductible_eur=deductible_eur,
            ),
            attachments=attachments,
            base_dir=str(tmp_path),
        )
        result = orchestrator.process_claim_sync(claim)
        PROCESSED_STORE[claim_id] = result
        return result


@app.get("/api/review-queue")
async def get_review_queue() -> list[dict[str, Any]]:
    queue = []
    for cid, res in PROCESSED_STORE.items():
        if res.decision.needs_human_review or res.human_review_resolution is not None:
            queue.append(
                {
                    "claim_id": cid,
                    "route": res.decision.route.value,
                    "fraud_score": res.decision.fraud_score,
                    "fraud_risk": res.decision.fraud_risk.value,
                    "explanation": res.decision.explanation,
                    "citations": res.decision.citations,
                    "resolved": res.human_review_resolution is not None,
                    "resolution": res.human_review_resolution,
                }
            )
    return queue


@app.post("/api/review-queue/{claim_id}/resolve")
async def resolve_review_item(claim_id: str, req: ReviewActionRequest) -> dict[str, Any]:
    if claim_id not in PROCESSED_STORE:
        raise HTTPException(status_code=404, detail=f"Claim '{claim_id}' not found in session store.")
    res = PROCESSED_STORE[claim_id]
    res.human_review_resolution = {
        "reviewer_name": req.reviewer_name,
        "resolution": req.resolution,
        "notes": req.notes,
    }
    return {"status": "resolved", "claim_id": claim_id, "resolution": res.human_review_resolution}


@app.get("/api/evaluation/run-all")
async def run_evaluation_endpoint() -> dict[str, Any]:
    from vericlaim.evaluation.benchmark import run_full_benchmark_sync

    return run_full_benchmark_sync(save_artifacts=False)
