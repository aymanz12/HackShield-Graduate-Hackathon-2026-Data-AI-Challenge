"""Optional audio statement agent handling WAV headers or transcript files."""

import wave

from vericlaim.agents.base import SpecialistOutput
from vericlaim.ingestion.validator import ResolvedAttachment
from vericlaim.schemas.claim import ErrorState
from vericlaim.schemas.evidence_store import EvidenceItem, SourceType


class AudioAgent:
    """Validates and extracts structured metadata from optional audio attachments."""

    name = "audio_agent"

    def run_sync(self, attachments: list[ResolvedAttachment]) -> SpecialistOutput:
        evidences: list[EvidenceItem] = []
        error_states: list[ErrorState] = []
        notes: list[str] = []

        audio_atts = [a for a in attachments if a.source_type == "audio"]
        for idx, att in enumerate(audio_atts, start=1):
            if not att.readable or att.resolved_path is None:
                if ErrorState.LOW_QUALITY not in error_states:
                    error_states.append(ErrorState.LOW_QUALITY)
                notes.append(f"Audio '{att.declared_path}' unavailable: {att.error}")
                continue

            if att.resolved_path.suffix.lower() == ".wav":
                try:
                    with wave.open(str(att.resolved_path), "rb") as wf:
                        frames = wf.getnframes()
                        rate = wf.getframerate()
                        duration_s = frames / float(rate) if rate > 0 else 0.0
                    if duration_s < 0.5:
                        error_states.append(ErrorState.LOW_QUALITY)
                        notes.append(f"Audio '{att.resolved_path.name}' too short ({duration_s:.2f}s).")
                        continue
                    evidences.append(
                        EvidenceItem(
                            evidence_id=f"ev-audio-statement-{idx}",
                            source_type=SourceType.AUDIO,
                            source_ref=att.resolved_path.name,
                            claim=(
                                f"Enregistrement audio '{att.resolved_path.name}' valide "
                                f"(duree {duration_s:.1f}s)."
                            ),
                            confidence=0.80,
                            attributes={"duration_s": round(duration_s, 2), "sample_rate": rate},
                        )
                    )
                except Exception as exc:
                    error_states.append(ErrorState.LOW_QUALITY)
                    notes.append(f"Corrupted WAV '{att.resolved_path.name}': {exc}")
            else:
                evidences.append(
                    EvidenceItem(
                        evidence_id=f"ev-audio-statement-{idx}",
                        source_type=SourceType.AUDIO,
                        source_ref=att.resolved_path.name,
                        claim=f"Piece audio '{att.resolved_path.name}' recensée (transcription locale non configuree).",
                        confidence=0.60,
                        attributes={"size_bytes": att.size_bytes},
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
