"""Deterministic orchestrator enforcing EvidenceStore schema and Blind Arbiter isolation."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from vericlaim.agents.audio_agent import AudioAgent
from vericlaim.agents.base import SpecialistOutput
from vericlaim.agents.blind_arbiter import BlindArbiter
from vericlaim.agents.consistency_auditor import ConsistencyAuditor
from vericlaim.agents.contract_rag import ContractReasoner
from vericlaim.agents.document_agent import DocumentAgent
from vericlaim.agents.form_agent import FormAgent
from vericlaim.agents.fraud_aggregator import FraudAggregator
from vericlaim.agents.image_agent import ImageDamageAgent
from vericlaim.agents.letter_generator import LetterGenerator
from vericlaim.config import settings
from vericlaim.ingestion.classifier import DomainClassifier
from vericlaim.ingestion.validator import ValidationOutcome, validate_claim_dossier
from vericlaim.schemas.claim import ClaimInput, ErrorState
from vericlaim.schemas.decision import ClaimProcessingResult, StageTrace
from vericlaim.schemas.evidence_store import EvidenceStore


class VeriClaimOrchestrator:
    """Code-driven deterministic pipeline (no LLM controls routing or error transitions)."""

    def __init__(self, contract_path: Path | None = None) -> None:
        self.classifier = DomainClassifier()
        self.form_agent = FormAgent()
        self.image_agent = ImageDamageAgent()
        self.document_agent = DocumentAgent()
        self.audio_agent = AudioAgent()
        self.consistency_auditor = ConsistencyAuditor()
        self.fraud_aggregator = FraudAggregator()
        self.contract_reasoner = ContractReasoner(contract_path=contract_path)
        self.blind_arbiter = BlindArbiter()
        self.letter_generator = LetterGenerator()

    def _run_ingestion_and_classification(
        self, claim: ClaimInput
    ) -> tuple[ValidationOutcome, dict[str, object], list[StageTrace], list[ErrorState]]:
        traces: list[StageTrace] = []
        error_states: list[ErrorState] = []

        t0 = time.perf_counter()
        validation = validate_claim_dossier(claim)
        for es in validation.error_states:
            if es not in error_states:
                error_states.append(es)
        traces.append(
            StageTrace(
                stage="validation",
                status="ok" if validation.valid and not validation.warnings else "warning",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail="; ".join(validation.errors + validation.warnings) or "Dossier valide.",
                error_state=validation.error_states[0] if validation.error_states else None,
            )
        )

        t0 = time.perf_counter()
        domain_cls = self.classifier.classify(claim)
        if not domain_cls["in_scope_auto"]:
            if ErrorState.INVALID_INPUT not in error_states:
                error_states.append(ErrorState.INVALID_INPUT)
        traces.append(
            StageTrace(
                stage="domain_classification",
                status="ok" if domain_cls["in_scope_auto"] else "warning",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=f"predicted={domain_cls['predicted_domain']} (in_scope={domain_cls['in_scope_auto']})",
                error_state=None if domain_cls["in_scope_auto"] else ErrorState.INVALID_INPUT,
            )
        )
        return validation, domain_cls, traces, error_states

    def _finalize_after_specialists(
        self,
        claim: ClaimInput,
        specialist_outputs: list[SpecialistOutput],
        specialists_ms: float,
        domain_cls: dict[str, object],
        traces: list[StageTrace],
        error_states: list[ErrorState],
        t_start: float,
    ) -> ClaimProcessingResult:
        total_cost = 0.0
        evidences = []
        for out in specialist_outputs:
            evidences.extend(out.evidences)
            total_cost += out.estimated_cost_usd
            for es in out.error_states:
                if es not in error_states:
                    error_states.append(es)
            traces.append(
                StageTrace(
                    stage=out.agent_name,
                    status="ok" if not out.error_states else "warning",
                    duration_ms=round(specialists_ms, 2),
                    detail=f"{len(out.evidences)} preuve(s). " + " ".join(out.notes),
                    error_state=out.error_states[0] if out.error_states else None,
                )
            )

        store = EvidenceStore(claim_id=claim.claim_id, domain="auto", evidences=evidences)

        t0 = time.perf_counter()
        store.consistency = self.consistency_auditor.audit(store, error_states)
        traces.append(
            StageTrace(
                stage="consistency_auditor",
                status="ok" if store.consistency.status.value == "consistent" else "warning",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=f"status={store.consistency.status.value}; issues={len(store.consistency.issues)}",
            )
        )

        t0 = time.perf_counter()
        store.fraud = self.fraud_aggregator.evaluate(store)
        traces.append(
            StageTrace(
                stage="fraud_aggregator",
                status="ok",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=f"score={store.fraud.score:.3f}; signals={len(store.fraud.signals)}",
            )
        )

        t0 = time.perf_counter()
        store.validate_against_json_schema(settings.schema_path)
        traces.append(
            StageTrace(
                stage="evidence_store_schema_check",
                status="ok",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=f"Validated against {settings.schema_path.name} ({len(store.evidences)} evidences).",
            )
        )

        t0 = time.perf_counter()
        retrieved_clauses = self.contract_reasoner.retrieve(store, top_k=5)
        valid_clause_ids = self.contract_reasoner.valid_clause_ids()
        traces.append(
            StageTrace(
                stage="contract_rag",
                status="ok",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=f"Retrieved {len(retrieved_clauses)} clauses: {[c.clause_id for c in retrieved_clauses]}",
            )
        )

        t0 = time.perf_counter()
        decision = self.blind_arbiter.arbitrate(
            store=store,
            retrieved_clauses=retrieved_clauses,
            valid_clause_ids=valid_clause_ids,
            error_states=error_states,
        )
        traces.append(
            StageTrace(
                stage="blind_arbiter",
                status="ok" if ErrorState.CITATION_INVALID not in decision.error_states else "error",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=f"decision={decision.decision.value}, route={decision.route.value}, citations={decision.citations}",
                error_state=ErrorState.CITATION_INVALID if ErrorState.CITATION_INVALID in decision.error_states else None,
            )
        )

        t0 = time.perf_counter()
        letter = self.letter_generator.generate(decision)
        traces.append(
            StageTrace(
                stage="letter_generator",
                status="ok",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=f"Generated letter for '{letter.recipient_role}'.",
            )
        )

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return ClaimProcessingResult(
            decision=decision,
            evidence_store=store,
            retrieved_clauses=retrieved_clauses,
            letter=letter,
            traces=traces,
            total_duration_ms=total_ms,
            estimated_cost_usd=round(total_cost, 6),
            blind_arbiter_verified=True,
            domain_classification=domain_cls,
        )

    def process_claim_sync(self, claim: ClaimInput) -> ClaimProcessingResult:
        """Parallel ThreadPool execution path (works without event-loop socketpair)."""
        t_start = time.perf_counter()
        validation, domain_cls, traces, error_states = self._run_ingestion_and_classification(claim)

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            f_form = pool.submit(self.form_agent.run_sync, claim)
            f_img = pool.submit(self.image_agent.run_sync, validation.attachments)
            f_doc = pool.submit(self.document_agent.run_sync, validation.attachments)
            f_aud = pool.submit(self.audio_agent.run_sync, validation.attachments)
            specialist_outputs = [f_form.result(), f_img.result(), f_doc.result(), f_aud.result()]
        specialists_ms = (time.perf_counter() - t0) * 1000

        return self._finalize_after_specialists(
            claim=claim,
            specialist_outputs=specialist_outputs,
            specialists_ms=specialists_ms,
            domain_cls=domain_cls,
            traces=traces,
            error_states=error_states,
            t_start=t_start,
        )

    async def process_claim(self, claim: ClaimInput) -> ClaimProcessingResult:
        """Asyncio execution path for FastAPI endpoints."""
        t_start = time.perf_counter()
        validation, domain_cls, traces, error_states = self._run_ingestion_and_classification(claim)

        t0 = time.perf_counter()
        specialist_outputs = list(
            await asyncio.gather(
                self.form_agent.run(claim),
                self.image_agent.run(validation.attachments),
                self.document_agent.run(validation.attachments),
                self.audio_agent.run(validation.attachments),
            )
        )
        specialists_ms = (time.perf_counter() - t0) * 1000

        return self._finalize_after_specialists(
            claim=claim,
            specialist_outputs=specialist_outputs,
            specialists_ms=specialists_ms,
            domain_cls=domain_cls,
            traces=traces,
            error_states=error_states,
            t_start=t_start,
        )
