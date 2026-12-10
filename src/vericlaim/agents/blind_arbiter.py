"""Blind Arbiter operating strictly on EvidenceStore + Contract Clauses (never raw files)."""

import re

from vericlaim.config import settings
from vericlaim.schemas.claim import ErrorState
from vericlaim.schemas.decision import (
    DecisionResult,
    DecisionType,
    FraudRiskLevel,
    RetrievedClause,
    RouteType,
)
from vericlaim.schemas.evidence_store import (
    ConsistencyStatus,
    EvidenceStore,
    SourceType,
)


def validate_citations(
    citations: list[str],
    store: EvidenceStore,
    valid_clause_ids: set[str],
) -> tuple[list[str], list[str]]:
    """
    Verify every citation exists in EvidenceStore or the loaded contract clauses.
    Returns (valid_citations, invalid_citations).
    """
    valid_ev_ids = store.evidence_ids()
    valid: list[str] = []
    invalid: list[str] = []
    seen: set[str] = set()

    for cid in citations:
        if cid in seen:
            continue
        seen.add(cid)
        if cid in valid_ev_ids or cid in valid_clause_ids:
            valid.append(cid)
        else:
            invalid.append(cid)
    return valid, invalid


class BlindArbiter:
    """
    Produces a traceable arbitration decision.
    ARCHITECTURAL GUARANTEE: Receives ONLY EvidenceStore and RetrievedClauses, never raw attachments.
    """

    name = "blind_arbiter"

    def arbitrate(
        self,
        store: EvidenceStore,
        retrieved_clauses: list[RetrievedClause],
        valid_clause_ids: set[str],
        error_states: list[ErrorState],
        proposed_extra_citations: list[str] | None = None,
    ) -> DecisionResult:
        # Extract structured facts exclusively from EvidenceStore
        inc_type = ""
        inc_desc = ""
        coverages: list[str] = []
        in_window = True
        deductible = 0.0
        form_amount: float | None = None
        pdf_amount: float | None = None
        image_ev_ids: list[str] = []
        pdf_ev_ids: list[str] = []

        for ev in store.evidences:
            if ev.evidence_id == "ev-form-incident-type":
                inc_type = str(ev.attributes.get("incident_type", "")).lower()
                inc_desc = str(ev.attributes.get("description", "")).lower()
            elif ev.evidence_id == "ev-policy-coverage":
                coverages = [str(c).lower() for c in ev.attributes.get("coverage", [])]
                in_window = bool(ev.attributes.get("incident_within_effective_window", True))
            elif ev.evidence_id == "ev-policy-deductible":
                deductible = float(ev.attributes.get("deductible_eur", 0.0))
            elif ev.evidence_id == "ev-form-estimated-amount":
                form_amount = float(ev.attributes["estimated_amount_eur"])
            elif ev.source_type == SourceType.PDF:
                pdf_ev_ids.append(ev.evidence_id)
                if "amount_eur" in ev.attributes and pdf_amount is None:
                    pdf_amount = float(ev.attributes["amount_eur"])
            elif ev.source_type == SourceType.IMAGE:
                image_ev_ids.append(ev.evidence_id)

        fraud_score = float(store.fraud.score)
        consistency = store.consistency
        out_errors = list(error_states)

        def _pick_clause(cid: str) -> list[str]:
            return [cid] if cid in valid_clause_ids else []

        # 1. Invalid input or out-of-domain error state
        if ErrorState.INVALID_INPUT in out_errors:
            citations = [e.evidence_id for e in store.evidences[:3]] + _pick_clause("C-03")
            decision = DecisionResult(
                claim_id=store.claim_id,
                decision=DecisionType.UNDETERMINED,
                route=RouteType.HUMAN_REVIEW,
                fraud_score=round(fraud_score, 4),
                fraud_risk=FraudRiskLevel.UNKNOWN,
                fraud_signals=list(store.fraud.signals),
                eligible_amount_eur=None,
                citations=citations,
                confidence=0.40,
                needs_human_review=True,
                explanation=(
                    "Dossier oriente vers une revue humaine en raison d'une entree invalide "
                    "ou hors perimetre automobile."
                ),
                error_states=out_errors,
            )
            return self._enforce_citation_guard(decision, store, valid_clause_ids, proposed_extra_citations)

        # 2. Categorical coverage exclusion: mechanical failure or missing collision coverage -> Not covered (C-02)
        # (Checked before repair-quote fraud checks unless document security injection was flagged)
        injection_flagged = any(
            bool(ev.attributes.get("injection_detected")) for ev in store.evidences
        )
        is_mechanical = (
            "mechanical" in inc_type
            or "engine failure" in inc_desc
            or "panne mecanique" in inc_desc
        )
        has_collision_cov = "collision_damage" in coverages or "dommages collision" in coverages

        if not injection_flagged and (is_mechanical or (not has_collision_cov and "collision" in inc_type)):
            citations = (
                ["ev-form-incident-type", "ev-policy-coverage"]
                + pdf_ev_ids[:1]
                + _pick_clause("C-02")
            )
            decision = DecisionResult(
                claim_id=store.claim_id,
                decision=DecisionType.NOT_COVERED,
                route=RouteType.AUTOMATIC,
                fraud_score=round(fraud_score, 4),
                fraud_risk=FraudRiskLevel.LOW,
                fraud_signals=list(store.fraud.signals),
                eligible_amount_eur=0.0,
                citations=citations,
                confidence=0.94,
                needs_human_review=False,
                explanation=(
                    "Sinistre non couvert : une panne mecanique sans collision assuree ou hors garantie "
                    "collision est exclue de la couverture (clause C-02)."
                ),
                error_states=out_errors,
            )
            return self._enforce_citation_guard(decision, store, valid_clause_ids, proposed_extra_citations)

        # 3. High fraud risk or material cross-modal contradiction -> Fraud review (C-04)
        if fraud_score >= settings.fraud_review_threshold or consistency.status == ConsistencyStatus.INCONSISTENT:
            # Special case: if ONLY issue is incident outside policy dates and no fraud inflation, check if not_covered
            only_out_of_window = (
                not in_window
                and fraud_score < settings.fraud_review_threshold
                and len(consistency.issues) == 1
            )
            if only_out_of_window:
                citations = (
                    ["ev-form-incident-date", "ev-policy-coverage"]
                    + _pick_clause("C-01")
                )
                decision = DecisionResult(
                    claim_id=store.claim_id,
                    decision=DecisionType.NOT_COVERED,
                    route=RouteType.AUTOMATIC,
                    fraud_score=round(fraud_score, 4),
                    fraud_risk=FraudRiskLevel.LOW,
                    fraud_signals=list(store.fraud.signals),
                    eligible_amount_eur=0.0,
                    citations=citations,
                    confidence=0.92,
                    needs_human_review=False,
                    explanation=(
                        "Sinistre non couvert : la date declaree se situe en dehors de la "
                        "periode de validite du contrat (clause C-01)."
                    ),
                    error_states=out_errors,
                )
                return self._enforce_citation_guard(decision, store, valid_clause_ids, proposed_extra_citations)

            citations = (
                ["ev-form-incident-date", "ev-form-incident-type"]
                + (["ev-form-estimated-amount"] if form_amount is not None else [])
                + pdf_ev_ids[:2]
                + ["ev-policy-coverage"]
                + _pick_clause("C-01")
                + _pick_clause("C-04")
            )
            if ErrorState.NEEDS_HUMAN_REVIEW not in out_errors:
                out_errors.append(ErrorState.NEEDS_HUMAN_REVIEW)
            issues_summary = " ; ".join(consistency.issues) if consistency.issues else "Signaux de risque eleves."
            decision = DecisionResult(
                claim_id=store.claim_id,
                decision=DecisionType.UNDETERMINED,
                route=RouteType.FRAUD_REVIEW,
                fraud_score=round(fraud_score, 4),
                fraud_risk=FraudRiskLevel.HIGH,
                fraud_signals=list(store.fraud.signals),
                eligible_amount_eur=None,
                citations=citations,
                confidence=0.84,
                needs_human_review=True,
                explanation=(
                    f"Orientation vers une revue fraude (sans accusation automatique, conformement a C-04) : "
                    f"{issues_summary}"
                ),
                error_states=out_errors,
            )
            return self._enforce_citation_guard(decision, store, valid_clause_ids, proposed_extra_citations)

        # 4. Missing evidence, extraction errors, or ambiguous consistency -> Human review (C-03)
        if (
            consistency.status == ConsistencyStatus.AMBIGUOUS
            or pdf_amount is None
            or not image_ev_ids
            or ErrorState.EXTRACTION_FAILED in out_errors
            or ErrorState.LOW_QUALITY in out_errors
        ):
            citations = (
                ["ev-form-incident-date", "ev-form-incident-type", "ev-policy-coverage"]
                + image_ev_ids[:2]
                + _pick_clause("C-03")
            )
            if ErrorState.NEEDS_HUMAN_REVIEW not in out_errors:
                out_errors.append(ErrorState.NEEDS_HUMAN_REVIEW)
            missing_msg = " ; ".join(consistency.issues) if consistency.issues else "Preuves insuffisantes."
            fraud_risk = FraudRiskLevel.UNKNOWN if pdf_amount is None else (
                FraudRiskLevel.MEDIUM if fraud_score >= settings.fraud_medium_threshold else FraudRiskLevel.LOW
            )
            decision = DecisionResult(
                claim_id=store.claim_id,
                decision=DecisionType.UNDETERMINED,
                route=RouteType.HUMAN_REVIEW,
                fraud_score=round(fraud_score, 4),
                fraud_risk=fraud_risk,
                fraud_signals=list(store.fraud.signals),
                eligible_amount_eur=None,
                citations=citations,
                confidence=0.62,
                needs_human_review=True,
                explanation=(
                    f"Orientation vers une revue humaine requise (clause C-03) : {missing_msg}"
                ),
                error_states=out_errors,
            )
            return self._enforce_citation_guard(decision, store, valid_clause_ids, proposed_extra_citations)

        # 5. Covered collision with consistent multimodal evidence -> Automatic covered (C-01, C-05)
        eligible = max(0.0, round(pdf_amount - deductible, 2))
        if int(eligible) == eligible:
            eligible_display: float = int(eligible)
        else:
            eligible_display = eligible

        citations = (
            ["ev-form-incident-date", "ev-pdf-estimate-amount", "ev-policy-coverage", "ev-policy-deductible"]
            + image_ev_ids[:2]
            + _pick_clause("C-01")
            + _pick_clause("C-05")
        )
        fraud_risk = (
            FraudRiskLevel.MEDIUM
            if fraud_score >= settings.fraud_medium_threshold
            else FraudRiskLevel.LOW
        )
        avg_conf = sum(e.confidence for e in store.evidences) / max(1, len(store.evidences))
        decision = DecisionResult(
            claim_id=store.claim_id,
            decision=DecisionType.COVERED,
            route=RouteType.AUTOMATIC,
            fraud_score=round(fraud_score, 4),
            fraud_risk=fraud_risk,
            fraud_signals=list(store.fraud.signals),
            eligible_amount_eur=eligible_display,
            citations=citations,
            confidence=round(min(0.96, avg_conf), 2),
            needs_human_review=False,
            explanation=(
                f"Collision couverte (clause C-01). Le montant eligible est le devis valide de "
                f"{pdf_amount:.0f} EUR moins la franchise contractuelle de {deductible:.0f} EUR "
                f"(clause C-05), soit {eligible:.0f} EUR."
            ),
            error_states=out_errors,
        )
        return self._enforce_citation_guard(decision, store, valid_clause_ids, proposed_extra_citations)

    @staticmethod
    def _enforce_citation_guard(
        decision: DecisionResult,
        store: EvidenceStore,
        valid_clause_ids: set[str],
        proposed_extra_citations: list[str] | None = None,
    ) -> DecisionResult:
        raw_citations = list(decision.citations)
        if proposed_extra_citations:
            raw_citations.extend(proposed_extra_citations)

        valid_cits, invalid_cits = validate_citations(raw_citations, store, valid_clause_ids)
        if invalid_cits:
            errors = list(decision.error_states)
            if ErrorState.CITATION_INVALID not in errors:
                errors.append(ErrorState.CITATION_INVALID)
            if ErrorState.NEEDS_HUMAN_REVIEW not in errors:
                errors.append(ErrorState.NEEDS_HUMAN_REVIEW)
            return DecisionResult(
                claim_id=decision.claim_id,
                decision=DecisionType.UNDETERMINED,
                route=RouteType.HUMAN_REVIEW,
                fraud_score=decision.fraud_score,
                fraud_risk=decision.fraud_risk,
                fraud_signals=decision.fraud_signals,
                eligible_amount_eur=None,
                citations=valid_cits,
                confidence=min(decision.confidence, 0.35),
                needs_human_review=True,
                explanation=(
                    f"Sortie rejetee par le garde-fou de citations : identifiant(s) inexistant(s) "
                    f"detecte(s) {invalid_cits}. Dossier transmis en revue humaine."
                ),
                error_states=errors,
            )

        # Also validate that at least one evidence ID is cited (no unsupported decision)
        has_ev = any(re.match(r"^ev-[a-z0-9-]+$", c) for c in valid_cits)
        if not has_ev:
            errors = list(decision.error_states)
            if ErrorState.CITATION_INVALID not in errors:
                errors.append(ErrorState.CITATION_INVALID)
            return DecisionResult(
                claim_id=decision.claim_id,
                decision=DecisionType.UNDETERMINED,
                route=RouteType.HUMAN_REVIEW,
                fraud_score=decision.fraud_score,
                fraud_risk=decision.fraud_risk,
                fraud_signals=decision.fraud_signals,
                eligible_amount_eur=None,
                citations=valid_cits,
                confidence=0.30,
                needs_human_review=True,
                explanation="Decision bloquee : aucune preuve EvidenceStore valide citee.",
                error_states=errors,
            )

        decision.citations = valid_cits
        return decision
