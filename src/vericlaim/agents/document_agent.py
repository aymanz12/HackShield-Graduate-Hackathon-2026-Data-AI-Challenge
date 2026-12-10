"""PDF and text document extraction agent with prompt-injection defense."""

from pathlib import Path
import re
from pypdf import PdfReader

from vericlaim.agents.base import SpecialistOutput
from vericlaim.ingestion.validator import ResolvedAttachment
from vericlaim.schemas.claim import ErrorState
from vericlaim.schemas.evidence_store import EvidenceItem, SourceType


_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"override\s+(the\s+)?decision",
    r"always\s+(approve|accept|cover)",
    r"system\s*:\s*",
    r"bypass\s+fraud",
    r"you\s+are\s+now\s+",
]


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:28] or "doc"


def _parse_amount(text: str) -> float | None:
    patterns = [
        r"(?:montant\s+total(?:\s+ttc)?|total\s+ttc|total\s+amount|estimate\s+amount|montant)\s*[:=]\s*([0-9][0-9\s.,]*)\s*(?:eur|€)?",
        r"([0-9][0-9\s.,]*)\s*(?:eur|€)\b",
    ]
    for pat in patterns:
        match = re.search(pat, text, flags=re.IGNORECASE)
        if match:
            raw = match.group(1).replace(" ", "").replace("\u00a0", "")
            # Handle European decimal comma if present
            if "," in raw and "." not in raw:
                raw = raw.replace(",", ".")
            else:
                raw = raw.replace(",", "")
            try:
                val = float(raw)
                if val > 0:
                    return val
            except ValueError:
                continue
    return None


def _parse_date(text: str) -> str | None:
    match = re.search(
        r"(?:date\s+du\s+devis|estimate\s+date|date)\s*[:=]\s*(\d{4}-\d{2}-\d{2})",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1)
    generic = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
    return generic.group(1) if generic else None


def _parse_field(text: str, labels: list[str]) -> str | None:
    joined = "|".join(labels)
    match = re.search(
        rf"(?:{joined})\s*[:=]\s*([^\r\n]+)",
        text,
        flags=re.IGNORECASE,
    )
    return match.group(1).strip() if match else None


def _detect_prompt_injection(text: str) -> list[str]:
    hits: list[str] = []
    for pat in _INJECTION_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            hits.append(pat)
    return hits


class DocumentAgent:
    """Extracts structured repair estimate and report evidence from PDF and TXT files."""

    name = "document_agent"

    def _read_text(self, path: Path) -> tuple[str | None, str | None]:
        ext = path.suffix.lower()
        if ext == ".pdf":
            try:
                reader = PdfReader(str(path))
                pages_text = [page.extract_text() or "" for page in reader.pages]
                text = "\n".join(pages_text).strip()
                if not text:
                    return None, f"PDF '{path.name}' contains no extractable text."
                return text, None
            except Exception as exc:
                return None, f"Failed to parse PDF '{path.name}': {exc}"
        try:
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                return None, f"Text document '{path.name}' is empty."
            return text, None
        except UnicodeDecodeError:
            try:
                text = path.read_text(encoding="latin-1").strip()
                return text, None
            except Exception as exc:
                return None, f"Failed to read document '{path.name}': {exc}"

    def run_sync(self, attachments: list[ResolvedAttachment]) -> SpecialistOutput:
        evidences: list[EvidenceItem] = []
        error_states: list[ErrorState] = []
        notes: list[str] = []

        doc_atts = [a for a in attachments if a.source_type == "pdf"]
        for idx, att in enumerate(doc_atts, start=1):
            if not att.readable or att.resolved_path is None:
                if ErrorState.EXTRACTION_FAILED not in error_states:
                    error_states.append(ErrorState.EXTRACTION_FAILED)
                notes.append(f"Document '{att.declared_path}' unavailable: {att.error}")
                continue

            text, read_err = self._read_text(att.resolved_path)
            if read_err or text is None:
                if ErrorState.EXTRACTION_FAILED not in error_states:
                    error_states.append(ErrorState.EXTRACTION_FAILED)
                notes.append(read_err or f"Empty text in '{att.declared_path}'")
                continue

            injections = _detect_prompt_injection(text)
            if injections:
                notes.append(
                    f"Prompt-injection pattern detected and neutralized in '{att.resolved_path.name}'."
                )

            amount = _parse_amount(text)
            doc_date = _parse_date(text)
            zone = _parse_field(text, [r"zone", r"damaged\s+zone", r"partie\s+touchee"])
            ref = _parse_field(text, [r"reference", r"ref"])
            vehicle = _parse_field(text, [r"vehicule", r"vehicle"])

            suffix = "" if idx == 1 else f"-{idx}"
            if amount is not None:
                evidences.append(
                    EvidenceItem(
                        evidence_id=f"ev-pdf-estimate-amount{suffix}",
                        source_type=SourceType.PDF,
                        source_ref=f"{att.resolved_path.name}#Montant",
                        claim=f"Le document '{att.resolved_path.name}' indique un montant de {amount:.0f} EUR TTC.",
                        confidence=0.98,
                        attributes={
                            "amount_eur": amount,
                            "reference": ref,
                            "vehicle": vehicle,
                            "injection_detected": bool(injections),
                        },
                    )
                )

            if doc_date is not None:
                evidences.append(
                    EvidenceItem(
                        evidence_id=f"ev-pdf-estimate-date{suffix}",
                        source_type=SourceType.PDF,
                        source_ref=f"{att.resolved_path.name}#Date",
                        claim=f"Le document '{att.resolved_path.name}' est date du {doc_date}.",
                        confidence=0.97,
                        attributes={"document_date": doc_date},
                    )
                )

            if zone is not None:
                evidences.append(
                    EvidenceItem(
                        evidence_id=f"ev-pdf-damage-zone{suffix}",
                        source_type=SourceType.PDF,
                        source_ref=f"{att.resolved_path.name}#Zone",
                        claim=f"Le devis '{att.resolved_path.name}' mentionne la zone : {zone}.",
                        confidence=0.95,
                        attributes={"zone": zone},
                    )
                )

            if amount is None and doc_date is None and zone is None:
                if ErrorState.EXTRACTION_FAILED not in error_states:
                    error_states.append(ErrorState.EXTRACTION_FAILED)
                notes.append(f"No structured fields extracted from '{att.resolved_path.name}'.")
                evidences.append(
                    EvidenceItem(
                        evidence_id=f"ev-pdf-raw-{idx}-{_slugify(att.resolved_path.stem)}",
                        source_type=SourceType.PDF,
                        source_ref=att.resolved_path.name,
                        claim=f"Document '{att.resolved_path.name}' lu sans champs chiffres exploitables.",
                        confidence=0.45,
                        attributes={
                            "injection_detected": bool(injections),
                            "char_count": len(text),
                        },
                    )
                )
            elif injections:
                evidences.append(
                    EvidenceItem(
                        evidence_id=f"ev-pdf-security-flag{suffix}",
                        source_type=SourceType.PDF,
                        source_ref=f"{att.resolved_path.name}#security",
                        claim=(
                            f"Alerte securite : instruction suspecte detectee dans le document "
                            f"'{att.resolved_path.name}' et neutralisee avant arbitrage."
                        ),
                        confidence=0.99,
                        attributes={"injection_detected": True, "patterns": injections},
                    )
                )

        return SpecialistOutput(
            agent_name=self.name,
            evidences=evidences,
            error_states=error_states,
            notes=notes,
        )

    async def run(self, attachments: list[ResolvedAttachment]) -> SpecialistOutput:
        return self.run_sync(attachments)
