"""Traceable settlement / review letter generator grounded in verified citations."""

from vericlaim.schemas.decision import DecisionResult, DecisionType, RouteType, SettlementLetter


class LetterGenerator:
    """Produces an auditable draft letter citing only validated evidence and contract clauses."""

    name = "letter_generator"

    def generate(self, decision: DecisionResult) -> SettlementLetter:
        ev_cits = [c for c in decision.citations if c.startswith("ev-")]
        clause_cits = [c for c in decision.citations if c.startswith("C-")]

        if decision.decision == DecisionType.COVERED:
            subject = f"[VeriClaim] Proposition de reglement - Dossier {decision.claim_id}"
            body = (
                f"Bonjour,\n\n"
                f"Suite a l'analyse multimodale de votre dossier {decision.claim_id}, "
                f"votre sinistre est couvert.\n"
                f"Montant net eligible apres application de la franchise : "
                f"{decision.eligible_amount_eur:.0f} EUR.\n\n"
                f"Justification : {decision.explanation}\n"
                f"Clauses appliquees : {', '.join(clause_cits) or 'N/A'}\n"
                f"Preuves verifiees : {', '.join(ev_cits)}\n\n"
                f"Cordialement,\nVeriClaim Mutual (Prototype COGNIXALPHA)"
            )
            role = "policyholder"
        elif decision.decision == DecisionType.NOT_COVERED:
            subject = f"[VeriClaim] Notification de non-couverture - Dossier {decision.claim_id}"
            body = (
                f"Bonjour,\n\n"
                f"Apres examen de votre dossier {decision.claim_id}, la garantie demandee "
                f"ne peut pas etre retenue.\n\n"
                f"Justification : {decision.explanation}\n"
                f"Clauses appliquees : {', '.join(clause_cits) or 'N/A'}\n"
                f"Preuves verifiees : {', '.join(ev_cits)}\n\n"
                f"Cordialement,\nVeriClaim Mutual (Prototype COGNIXALPHA)"
            )
            role = "policyholder"
        elif decision.route == RouteType.FRAUD_REVIEW:
            subject = f"[INTERNE - REVUE FRAUDE] Dossier {decision.claim_id}"
            signals_txt = "\n- ".join(decision.fraud_signals) if decision.fraud_signals else "Aucun"
            body = (
                f"Note interne au gestionnaire specialise :\n\n"
                f"Le dossier {decision.claim_id} necessite une verification approfondie "
                f"(score de risque indicatif : {decision.fraud_score:.2f}).\n"
                f"Signaux releves (non constitutifs d'une preuve de fraude) :\n- {signals_txt}\n\n"
                f"Clauses de reference : {', '.join(clause_cits) or 'N/A'}\n"
                f"Preuves citees : {', '.join(ev_cits)}"
            )
            role = "fraud_analyst"
        else:
            subject = f"[VeriClaim] Dossier {decision.claim_id} transmis en revue humaine"
            body = (
                f"Bonjour,\n\n"
                f"Votre dossier {decision.claim_id} a ete transmis a un gestionnaire humain "
                f"pour verification complementaire.\n\n"
                f"Motif : {decision.explanation}\n"
                f"Clauses de reference : {', '.join(clause_cits) or 'N/A'}\n"
                f"Preuves disponibles : {', '.join(ev_cits)}\n\n"
                f"Cordialement,\nVeriClaim Mutual (Prototype COGNIXALPHA)"
            )
            role = "human_reviewer"

        return SettlementLetter(
            subject=subject,
            recipient_role=role,
            body=body,
            cited_evidence_ids=ev_cits,
            cited_clauses=clause_cits,
        )
