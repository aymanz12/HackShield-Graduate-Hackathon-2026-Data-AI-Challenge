"""Explainable Fraud Aggregator combining deterministic signals and calibrated tabular ML."""

from datetime import date
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from vericlaim.schemas.evidence_store import (
    ConsistencyStatus,
    EvidenceStore,
    FraudAssessment,
    SourceType,
)


def _train_synthetic_fnol_model() -> GradientBoostingClassifier:
    """
    Train a lightweight deterministic tabular fraud-risk model on synthetic FNOL feature patterns.
    Features:
      0: estimate_predates_incident (0/1)
      1: amount_diff_ratio (0..1)
      2: high_amount_norm (min(1, amount/10000))
      3: missing_pdf_estimate (0/1)
      4: no_visual_damage_on_collision (0/1)
      5: early_policy_claim (<45 days: 1, <185 days: 0.4, else 0)
      6: injection_detected (0/1)
    """
    rng = np.random.default_rng(42)
    X_rows = []
    y_rows = []

    # Low-risk legitimate collision profiles
    for _ in range(80):
        X_rows.append([0, float(rng.uniform(0.0, 0.08)), float(rng.uniform(0.05, 0.35)), 0, 0, 0.0, 0])
        y_rows.append(0)
    # Missing-doc ambiguous profiles (NOT fraud by themselves!)
    for _ in range(40):
        X_rows.append([0, 0.0, float(rng.uniform(0.15, 0.45)), 1, float(rng.choice([0, 1])), 0.0, 0])
        y_rows.append(0)
    # Fraud-review profiles: temporal contradictions + amount inflation + early policy
    for _ in range(60):
        X_rows.append([
            float(rng.choice([0, 1], p=[0.25, 0.75])),
            float(rng.uniform(0.35, 0.90)),
            float(rng.uniform(0.50, 1.0)),
            0,
            float(rng.choice([0, 1], p=[0.7, 0.3])),
            float(rng.choice([0.4, 1.0])),
            0,
        ])
        y_rows.append(1)
    # Injection / tampering profiles
    for _ in range(20):
        X_rows.append([0, float(rng.uniform(0.0, 0.5)), 0.4, 0, 0, 0.0, 1])
        y_rows.append(1)

    model = GradientBoostingClassifier(n_estimators=40, max_depth=3, random_state=42)
    model.fit(np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int32))
    return model


class FraudAggregator:
    """Computes an explainable fraud-risk score in [0, 1] from EvidenceStore only."""

    name = "fraud_aggregator"

    def __init__(self) -> None:
        self._model = _train_synthetic_fnol_model()

    def evaluate(self, store: EvidenceStore) -> FraudAssessment:
        signals: list[str] = []
        rule_score = 0.05

        inc_date_str: str | None = None
        eff_from_str: str | None = None
        inc_type = ""
        form_amount: float | None = None
        pdf_amount: float | None = None
        pdf_date_str: str | None = None
        injection_detected = False
        image_evs = []

        for ev in store.evidences:
            if ev.evidence_id == "ev-form-incident-date":
                inc_date_str = ev.attributes.get("incident_date")
            elif ev.evidence_id == "ev-form-incident-type":
                inc_type = str(ev.attributes.get("incident_type", "")).lower()
            elif ev.evidence_id == "ev-form-estimated-amount":
                form_amount = ev.attributes.get("estimated_amount_eur")
            elif ev.evidence_id == "ev-policy-coverage":
                eff_from_str = ev.attributes.get("effective_from")
            elif ev.source_type == SourceType.PDF:
                if "amount_eur" in ev.attributes and pdf_amount is None:
                    pdf_amount = float(ev.attributes["amount_eur"])
                if "document_date" in ev.attributes and pdf_date_str is None:
                    pdf_date_str = str(ev.attributes["document_date"])
                if ev.attributes.get("injection_detected"):
                    injection_detected = True
            elif ev.source_type == SourceType.IMAGE:
                image_evs.append(ev)

        is_collision = "collision" in inc_type
        is_mechanical = "mechanical" in inc_type

        f_predates = 0.0
        if is_collision and inc_date_str and pdf_date_str:
            try:
                if date.fromisoformat(pdf_date_str) < date.fromisoformat(inc_date_str):
                    f_predates = 1.0
                    rule_score += 0.36
                    signals.append(
                        f"Devis date ({pdf_date_str}) anterieur a la date du sinistre ({inc_date_str})."
                    )
            except ValueError:
                pass

        f_amount_diff = 0.0
        if is_collision and form_amount is not None and pdf_amount is not None and max(form_amount, pdf_amount) > 0:
            f_amount_diff = abs(form_amount - pdf_amount) / max(form_amount, pdf_amount)
            if f_amount_diff >= 0.50:
                rule_score += 0.34
                signals.append(
                    f"Ecart majeur entre montant declare ({form_amount:.0f} EUR) et devis ({pdf_amount:.0f} EUR)."
                )
            elif f_amount_diff > 0.20:
                rule_score += 0.18
                signals.append(
                    f"Ecart modere entre montant declare ({form_amount:.0f} EUR) et devis ({pdf_amount:.0f} EUR)."
                )

        ref_amount = float(form_amount if form_amount is not None else (pdf_amount or 0.0))
        f_high_amount = min(1.0, ref_amount / 10000.0) if is_collision else 0.0
        if is_collision and ref_amount >= 7500.0:
            rule_score += 0.10
            signals.append(f"Montant declare eleve ({ref_amount:.0f} EUR).")
        f_missing_pdf = 1.0 if (is_collision and pdf_amount is None) else 0.0
        f_no_visual_damage = 0.0
        if is_collision and image_evs and not any(e.attributes.get("damage_detected") for e in image_evs):
            f_no_visual_damage = 1.0
            if f_missing_pdf == 0.0:
                rule_score += 0.14
                signals.append("Absence de dommage visible sur les photos malgre un choc declare.")

        f_early_policy = 0.0
        if inc_date_str and eff_from_str:
            try:
                days_since_start = (date.fromisoformat(inc_date_str) - date.fromisoformat(eff_from_str)).days
                if 0 <= days_since_start <= 45:
                    f_early_policy = 1.0
                    rule_score += 0.14
                    signals.append(f"Sinistre declare tot apres prise d'effet ({days_since_start} jours).")
                elif 0 <= days_since_start <= 185 and (f_predates > 0 or f_amount_diff > 0.20):
                    f_early_policy = 0.4
                    rule_score += 0.05
                    signals.append(f"Contrat recent ({days_since_start} jours) combine a une anomalie documentaire.")
            except ValueError:
                pass

        f_injection = 1.0 if injection_detected else 0.0
        if injection_detected:
            rule_score += 0.38
            signals.append("Tentative d'alteration / injection d'instructions dans un justificatif.")

        features = np.array(
            [[f_predates, f_amount_diff, f_high_amount, f_missing_pdf, f_no_visual_damage, f_early_policy, f_injection]],
            dtype=np.float32,
        )
        ml_prob = float(self._model.predict_proba(features)[0][1])

        # Blend deterministic domain rules and calibrated gradient boosting score
        final_score = float(np.clip(0.68 * min(1.0, rule_score) + 0.32 * ml_prob, 0.0, 1.0))

        # Per Clause C-03, missing evidence without material contradictions does not imply fraud
        if f_missing_pdf == 1.0 and f_predates == 0.0 and f_amount_diff == 0.0 and not injection_detected:
            final_score = min(final_score, 0.25)
            signals.append("Pieces incompletes : absence de justificatif chiffre (ne constitue pas un indice de fraude).")

        if not signals and store.consistency.status == ConsistencyStatus.CONSISTENT:
            signals.append("Aucune incoherence temporelle ou financiere majeure detectee.")

        return FraudAssessment(
            score=round(final_score, 4),
            signals=signals,
            model_details={
                "rule_score": round(min(1.0, rule_score), 4),
                "ml_gbdt_prob": round(ml_prob, 4),
                "blend_weights": {"rules": 0.68, "gbdt": 0.32},
            },
        )
