"""CLI entrypoint for VeriClaim (demo, synthetic test run, full benchmark, and web server)."""

import argparse
import json
import uvicorn

from vericlaim.evaluation.benchmark import run_full_benchmark_sync
from vericlaim.evaluation.dataset_loader import load_sample_claim, load_synthetic_claims
from vericlaim.orchestrator.pipeline import VeriClaimOrchestrator


def _run_demo() -> None:
    orch = VeriClaimOrchestrator()
    res = orch.process_claim_sync(load_sample_claim())
    print(json.dumps(res.model_dump(), indent=2, ensure_ascii=False))


def _run_synthetic() -> None:
    orch = VeriClaimOrchestrator()
    claims, expected = load_synthetic_claims()
    for c in claims:
        res = orch.process_claim_sync(c)
        exp = expected[c.claim_id]
        print(
            f"{c.claim_id}: decision={res.decision.decision.value} (exp={exp['coverage_decision']}), "
            f"route={res.decision.route.value} (exp={exp['route']}), "
            f"fraud={res.decision.fraud_score:.2f}, citations={res.decision.citations}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="VeriClaim CLI - Team COGNIXALPHA")
    parser.add_argument(
        "command",
        choices=["demo", "synthetic", "benchmark", "serve"],
        help="Action to execute",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "demo":
        _run_demo()
    elif args.command == "synthetic":
        _run_synthetic()
    elif args.command == "benchmark":
        summary = run_full_benchmark_sync(save_artifacts=True)
        print(json.dumps(summary["holdout_metrics"], indent=2))
    elif args.command == "serve":
        uvicorn.run("vericlaim.api.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
