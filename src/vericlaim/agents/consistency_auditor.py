"""Cross-modal Consistency Auditor operating exclusively on EvidenceStore."""

from datetime import date

from vericlaim.schemas.claim import ErrorState
from vericlaim.schemas.evidence_store import (
    ConsistencyReport,
    ConsistencyStatus,
    EvidenceStore,
    SourceType,
)


class ConsistencyAuditor:
    """Detects cross-modal contradictions, temporal anomalies, and missing evidence."""

    name = "consistency_auditor"

    def audit(
        self,
        store: EvidenceStore,
        extraction_errors: list[ErrorState],
    ) -> ConsistencyReport:
        issues: list[str] = []
        inconsistent = False
        ambiguous = False

        inc_date_str: str | None = None
        inc_type: str = ""
        inc_desc: str = ""
        form_amount: float | None = None
        pdf_amount: float | None = None
        pdf_date_str: str | None = None
        pdf_zone: str | None = None
        in_policy_window: bool | None = None
        image_evs = []
        pdf_evs = []
        injection_found = False

        for ev in store.evidences:
            if ev.evidence_id == "ev-form-incident-date":
                inc_date_str = ev.attributes.get("incident_date")
            elif ev.evidence_id == "ev-form-incident-type":
                inc_type = str(ev.attributes.get("incident_type", "")).lower()
                inc_desc = str(ev.attributes.get("description", "")).lower()
            elif ev.evidence_id == "ev-form-estimated-amount":
                form_amount = ev.attributes.get("estimated_amount_eur")
            elif ev.evidence_id == "ev-policy-coverage":
                in_policy_window = ev.attributes.get("incident_within_effective_window")

            if ev.source_type == SourceType.PDF:
                pdf_evs.append(ev)
                if "amount_eur" in ev.attributes and pdf_amount is None:
                    pdf_amount = float(ev.attributes["amount_eur"])
                if "document_date" in ev.attributes and pdf_date_str is None:
                    pdf_date_str = str(ev.attributes["document_date"])
                if "zone" in ev.attributes and pdf_zone is None:
                    pdf_zone = str(ev.attributes["zone"]).lower()
                if ev.attributes.get("injection_detected"):
                    injection_found = True

            if ev.source_type == SourceType.IMAGE:
                image_evs.append(ev)

        if injection_found:
            inconsistent = True
            issues.append("Alerte securite : tentative d'injection d'instructions detectee dans un document.")

        if in_policy_window is False:
            inconsistent = True
            issues.append("La date du sinistre est en dehors de la periode de validite du contrat.")

        # Temporal check: repair estimate cannot predate the incident
        if inc_date_str and pdf_date_str:
            try:
                d_inc = date.fromisoformat(inc_date_str)
                d_pdf = date.fromisoformat(pdf_date_str)
                if d_pdf < d_inc:
                    inconsistent = True
                    issues.append(
                        f"Incoherence temporelle : le devis de reparation ({pdf_date_str}) est "
                        f"anterieur a la date du sinistre declare ({inc_date_str})."
                    )
            except ValueError:
                ambiguous = True
                issues.append("Format de date invalide lors du recoupement formulaire/devis.")

        # Amount discrepancy check
        if form_amount is not None and pdf_amount is not None and max(form_amount, pdf_amount) > 0:
            diff_ratio = abs(form_amount - pdf_amount) / max(form_amount, pdf_amount)
            if diff_ratio > 0.20:
                inconsistent = True
                issues.append(
                    f"Ecart de montant important : {form_amount:.0f} EUR declares dans le formulaire "
                    f"contre {pdf_amount:.0f} EUR sur le devis ({diff_ratio * 100:.0f}% d'ecart)."
                )

        # Missing evidence checks for collision claims
        is_collision = "collision" in inc_type
        has_pdf_amount = pdf_amount is not None
        if is_collision and not has_pdf_amount:
            ambiguous = True
            issues.append(
                "Piece justificative manquante : aucun devis de reparation chiffre n'est disponible "
                "pour verifier le montant declare."
            )

        if is_collision and not image_evs:
            ambiguous = True
            issues.append("Aucune image de dommage exploitable n'a pu etre analysee.")

        # Visual contradiction: collision claim with image(s) showing zero damage on claimed zone
        if is_collision and image_evs:
            any_damage = any(bool(ev.attributes.get("damage_detected")) for ev in image_evs)
            if not any_damage:
                ambiguous = True
                issues.append(
                    "Les images fournies ne confirment pas de dommage visible correspondant au choc declare "
                    f"('{inc_desc[:80]}')."
                )

        # Zone alignment check when both damaged image and PDF zone exist
        damaged_zones = [
            str(ev.attributes.get("zone", "")).lower()
            for ev in image_evs
            if ev.attributes.get("damage_detected")
        ]
        if pdf_zone and damaged_zones:
            # Check loose lexical overlap on side/front/rear/door/bumper
            overlap = any(
                any(tok in pdf_zone for tok in dz.split() if len(tok) > 3)
                for dz in damaged_zones
            )
            if not overlap:
                ambiguous = True
                issues.append(
                    f"Zone du devis ('{pdf_zone}') potentiellement differente des dommages visibles ({damaged_zones})."
                )

        if extraction_errors:
            ambiguous = True
            issues.append(
                "Erreur(s) technique(s) sur une ou plusieurs pieces : "
                + ", ".join(e.value for e in extraction_errors)
            )

        if inconsistent:
            status = ConsistencyStatus.INCONSISTENT
        elif ambiguous:
            status = ConsistencyStatus.AMBIGUOUS
        else:
            status = ConsistencyStatus.CONSISTENT

        return ConsistencyReport(status=status, issues=issues)
