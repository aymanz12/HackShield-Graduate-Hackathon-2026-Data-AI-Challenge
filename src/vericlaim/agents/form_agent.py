"""Form & policy metadata extraction agent."""

from datetime import date

from vericlaim.agents.base import SpecialistOutput
from vericlaim.schemas.claim import ClaimInput
from vericlaim.schemas.evidence_store import EvidenceItem, SourceType


class FormAgent:
    """Extracts structured evidence items from the incoming claim form and policy record."""

    name = "form_agent"

    def run_sync(self, claim: ClaimInput) -> SpecialistOutput:
        evidences: list[EvidenceItem] = []

        evidences.append(
            EvidenceItem(
                evidence_id="ev-form-incident-date",
                source_type=SourceType.FORM,
                source_ref="claim.json#/incident/date",
                claim=f"La date du sinistre declaree est le {claim.incident.date}.",
                confidence=1.0,
                attributes={"incident_date": claim.incident.date},
            )
        )

        evidences.append(
            EvidenceItem(
                evidence_id="ev-form-incident-type",
                source_type=SourceType.FORM,
                source_ref="claim.json#/incident/type",
                claim=(
                    f"Type de sinistre declare : '{claim.incident.type}'. "
                    f"Description : {claim.incident.description}"
                ),
                confidence=0.98,
                attributes={
                    "incident_type": claim.incident.type,
                    "description": claim.incident.description,
                    "location": claim.incident.location,
                },
            )
        )

        if claim.incident.estimated_amount_eur is not None:
            evidences.append(
                EvidenceItem(
                    evidence_id="ev-form-estimated-amount",
                    source_type=SourceType.FORM,
                    source_ref="claim.json#/incident/estimated_amount_eur",
                    claim=(
                        f"Le montant estime declare dans le formulaire est de "
                        f"{claim.incident.estimated_amount_eur:.0f} EUR."
                    ),
                    confidence=0.98,
                    attributes={"estimated_amount_eur": claim.incident.estimated_amount_eur},
                )
            )

        # Policy coverage & window check
        in_window = False
        try:
            inc_d = date.fromisoformat(claim.incident.date)
            eff_from = date.fromisoformat(claim.policy.effective_from)
            eff_to = date.fromisoformat(claim.policy.effective_to)
            in_window = eff_from <= inc_d <= eff_to
        except ValueError:
            in_window = False

        coverages_str = ", ".join(claim.policy.coverage)
        evidences.append(
            EvidenceItem(
                evidence_id="ev-policy-coverage",
                source_type=SourceType.CONTRACT,
                source_ref=f"policy:{claim.policy.policy_id}#coverage",
                claim=(
                    f"Police {claim.policy.policy_id} ({claim.policy.product}) : "
                    f"garanties actives [{coverages_str}], validite du "
                    f"{claim.policy.effective_from} au {claim.policy.effective_to} "
                    f"(sinistre dans la periode : {'oui' if in_window else 'non'})."
                ),
                confidence=0.99,
                attributes={
                    "policy_id": claim.policy.policy_id,
                    "product": claim.policy.product,
                    "coverage": claim.policy.coverage,
                    "effective_from": claim.policy.effective_from,
                    "effective_to": claim.policy.effective_to,
                    "incident_within_effective_window": in_window,
                },
            )
        )

        evidences.append(
            EvidenceItem(
                evidence_id="ev-policy-deductible",
                source_type=SourceType.CONTRACT,
                source_ref=f"policy:{claim.policy.policy_id}#deductible_eur",
                claim=f"La franchise contractuelle applicable est de {claim.policy.deductible_eur:.0f} EUR.",
                confidence=1.0,
                attributes={"deductible_eur": claim.policy.deductible_eur},
            )
        )

        return SpecialistOutput(agent_name=self.name, evidences=evidences)

    async def run(self, claim: ClaimInput) -> SpecialistOutput:
        return self.run_sync(claim)
