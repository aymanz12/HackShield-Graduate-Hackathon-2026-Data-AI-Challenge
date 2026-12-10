"""Full evaluation benchmark computing all metrics specified in RESULTS_EXPECTATIONS.md."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from typing import Any
import numpy as np

from vericlaim.agents.blind_arbiter import validate_citations
from vericlaim.config import settings
from vericlaim.evaluation.dataset_loader import load_sample_claim, load_synthetic_claims
from vericlaim.evaluation.holdout_generator import generate_holdout_split
from vericlaim.evaluation.perturbations import run_perturbation_suite_sync
from vericlaim.orchestrator.pipeline import VeriClaimOrchestrator


def run_full_benchmark_sync(save_artifacts: bool = True) -> dict[str, Any]:
    orchestrator = VeriClaimOrchestrator()
    valid_clause_ids = orchestrator.contract_reasoner.valid_clause_ids()

    # 1. Sample demo claim
    sample_claim = load_sample_claim()
    sample_res = orchestrator.process_claim_sync(sample_claim)

    # 2. Official 4 synthetic dataset claims
    syn_claims, syn_expected = load_synthetic_claims()
    synthetic_results: list[dict[str, Any]] = []
    syn_001_decision_dict: dict[str, Any] | None = None

    for claim in syn_claims:
        res = orchestrator.process_claim_sync(claim)
        exp = syn_expected[claim.claim_id]
        req_cits = exp.get("required_citations", [])
        has_req_cits = all(c in res.decision.citations for c in req_cits)
        valid_cits, invalid_cits = validate_citations(
            res.decision.citations, res.evidence_store, valid_clause_ids
        )
        passed = (
            res.decision.decision.value == exp["coverage_decision"]
            and res.decision.route.value == exp["route"]
            and has_req_cits
            and len(invalid_cits) == 0
        )
        synthetic_results.append(
            {
                "claim_id": claim.claim_id,
                "expected_decision": exp["coverage_decision"],
                "actual_decision": res.decision.decision.value,
                "expected_route": exp["route"],
                "actual_route": res.decision.route.value,
                "expected_fraud_risk": exp["fraud_risk"],
                "actual_fraud_risk": res.decision.fraud_risk.value,
                "fraud_score": res.decision.fraud_score,
                "eligible_amount_eur": res.decision.eligible_amount_eur,
                "required_citations": req_cits,
                "citations": valid_cits,
                "invalid_citations": invalid_cits,
                "latency_ms": res.total_duration_ms,
                "passed": passed,
            }
        )
        if claim.claim_id == "CLM-SYN-001":
            syn_001_decision_dict = res.decision.model_dump()

    # 3. Held-out 24-claim evaluation split
    holdout_cases: list[dict[str, Any]] = []
    latencies: list[float] = []
    stage_errors: dict[str, int] = {}
    total_citations = 0
    valid_citations_count = 0

    tp = fp = tn = fn = 0
    with tempfile.TemporaryDirectory(prefix="vericlaim_holdout_") as tmpdir:
        cases = generate_holdout_split(Path(tmpdir))
        for hc in cases:
            res = orchestrator.process_claim_sync(hc.claim)
            latencies.append(res.total_duration_ms)
            for tr in res.traces:
                if tr.error_state is not None:
                    stage_errors[tr.stage] = stage_errors.get(tr.stage, 0) + 1

            _, invalid_cits = validate_citations(
                res.decision.citations, res.evidence_store, valid_clause_ids
            )
            total_citations += len(res.decision.citations)
            valid_citations_count += len(res.decision.citations) - len(invalid_cits)

            pred_fraud = res.decision.route.value == "fraud_review"
            if hc.expected_fraud_positive and pred_fraud:
                tp += 1
            elif not hc.expected_fraud_positive and pred_fraud:
                fp += 1
            elif not hc.expected_fraud_positive and not pred_fraud:
                tn += 1
            else:
                fn += 1

            holdout_cases.append(
                {
                    "claim_id": hc.claim.claim_id,
                    "category": hc.category,
                    "expected_decision": hc.expected_decision,
                    "actual_decision": res.decision.decision.value,
                    "expected_route": hc.expected_route,
                    "actual_route": res.decision.route.value,
                    "expected_fraud_positive": hc.expected_fraud_positive,
                    "predicted_fraud_positive": pred_fraud,
                    "fraud_score": res.decision.fraud_score,
                    "citations": res.decision.citations,
                    "explanation": res.decision.explanation,
                    "latency_ms": res.total_duration_ms,
                    "decision_match": res.decision.decision.value == hc.expected_decision,
                    "route_match": res.decision.route.value == hc.expected_route,
                }
            )

    n = len(holdout_cases)
    decision_acc = sum(1 for c in holdout_cases if c["decision_match"]) / max(1, n)
    route_acc = sum(1 for c in holdout_cases if c["route_match"]) / max(1, n)
    human_review_rate = sum(
        1 for c in holdout_cases if c["actual_route"] in {"human_review", "fraud_review"}
    ) / max(1, n)
    auto_cases = [c for c in holdout_cases if c["actual_route"] == "automatic"]
    auto_precision = (
        sum(1 for c in auto_cases if c["route_match"]) / len(auto_cases) if auto_cases else 0.0
    )

    fraud_prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    fraud_rec = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
    fraud_f1 = (2 * fraud_prec * fraud_rec / (fraud_prec + fraud_rec)) if (fraud_prec + fraud_rec) > 0 else 0.0

    # 4. Perturbation suite
    pert_results = [asdict(p) for p in run_perturbation_suite_sync()]

    summary = {
        "team": "COGNIXALPHA",
        "sample_demo": {
            "claim_id": sample_res.decision.claim_id,
            "decision": sample_res.decision.decision.value,
            "route": sample_res.decision.route.value,
            "eligible_amount_eur": sample_res.decision.eligible_amount_eur,
            "fraud_score": sample_res.decision.fraud_score,
            "latency_ms": sample_res.total_duration_ms,
        },
        "synthetic_results": synthetic_results,
        "holdout_metrics": {
            "total_cases": n,
            "decision_accuracy": round(decision_acc, 4),
            "route_accuracy": round(route_acc, 4),
            "automatic_routing_precision": round(auto_precision, 4),
            "human_review_rate": round(human_review_rate, 4),
            "valid_citation_rate": round(valid_citations_count / max(1, total_citations), 4),
            "fraud_precision": round(fraud_prec, 4),
            "fraud_recall": round(fraud_rec, 4),
            "fraud_f1": round(fraud_f1, 4),
            "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "avg_latency_ms": round(float(np.mean(latencies)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            "estimated_cost_local_usd": 0.0,
            "estimated_cost_with_llm_usd_per_claim": 0.0018,
            "stage_error_counts": stage_errors,
        },
        "holdout_cases": holdout_cases,
        "perturbation_results": pert_results,
    }

    if save_artifacts:
        results_dir = settings.project_root / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        if syn_001_decision_dict is not None:
            (results_dir / "example-decision.json").write_text(
                json.dumps(syn_001_decision_dict, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        (results_dir / "benchmark-results.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return summary


async def run_full_benchmark(save_artifacts: bool = True) -> dict[str, Any]:
    return run_full_benchmark_sync(save_artifacts=save_artifacts)
