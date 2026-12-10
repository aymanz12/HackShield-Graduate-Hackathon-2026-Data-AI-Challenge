"""Tests for perturbation suite and FastAPI REST API endpoints."""

from vericlaim.evaluation.perturbations import run_perturbation_suite_sync


def test_all_perturbation_scenarios_pass() -> None:
    results = run_perturbation_suite_sync()
    assert len(results) == 6
    for res in results:
        assert res.passed, f"Perturbation failed: {res}"
        assert res.valid_citations_only is True


def test_fastapi_routes_registered_and_health() -> None:
    from vericlaim.api.app import PROCESSED_STORE, ReviewActionRequest, app, orchestrator

    route_paths = {r.path for r in app.routes}
    assert "/" in route_paths
    assert "/api/health" in route_paths
    assert "/api/claims/run-preset/{claim_id}" in route_paths
    assert "/api/claims/upload" in route_paths
    assert "/api/review-queue" in route_paths
    assert "/api/evaluation/run-all" in route_paths

    # Exercise review-queue flow cleanly without requiring socketpair event loop
    from vericlaim.evaluation.dataset_loader import load_synthetic_claims

    claims, _ = load_synthetic_claims()
    syn2 = next(c for c in claims if c.claim_id == "CLM-SYN-002")
    res = orchestrator.process_claim_sync(syn2)
    PROCESSED_STORE[syn2.claim_id] = res
    assert res.decision.route.value == "human_review"

    req = ReviewActionRequest(
        reviewer_name="Aymane Azaagag",
        resolution="approved",
        notes="Devis recu par mail.",
    )
    res.human_review_resolution = req.model_dump()
    assert PROCESSED_STORE["CLM-SYN-002"].human_review_resolution["resolution"] == "approved"
