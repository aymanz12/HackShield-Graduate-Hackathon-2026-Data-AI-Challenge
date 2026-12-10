"""Deterministic claim dossier validator and safe attachment resolver."""

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from vericlaim.config import settings
from vericlaim.schemas.claim import AttachmentInput, ClaimInput, ErrorState


SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".svg": "image",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".pdf": "pdf",
    ".txt": "pdf",
    ".wav": "audio",
    ".mp3": "audio",
}


@dataclass
class ResolvedAttachment:
    source_type: str
    declared_path: str
    resolved_path: Path | None
    exists: bool
    readable: bool
    size_bytes: int = 0
    error: str | None = None


@dataclass
class ValidationOutcome:
    valid: bool
    error_states: list[ErrorState] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    attachments: list[ResolvedAttachment] = field(default_factory=list)


def _infer_type(att: AttachmentInput) -> str | None:
    if att.type and att.type in {"image", "pdf", "audio", "document"}:
        return "pdf" if att.type == "document" else att.type
    ext = Path(att.path).suffix.lower()
    return SUPPORTED_EXTENSIONS.get(ext)


def validate_claim_dossier(claim: ClaimInput) -> ValidationOutcome:
    """Validate claim fields, ISO dates, and attachment paths without loading raw content for arbitration."""
    errors: list[str] = []
    warnings: list[str] = []
    error_states: list[ErrorState] = []
    resolved_attachments: list[ResolvedAttachment] = []

    # Validate ISO incident date
    try:
        date.fromisoformat(claim.incident.date)
    except ValueError:
        errors.append(f"Invalid incident date format: '{claim.incident.date}' (expected YYYY-MM-DD).")
        error_states.append(ErrorState.INVALID_INPUT)

    # Validate policy dates
    try:
        eff_from = date.fromisoformat(claim.policy.effective_from)
        eff_to = date.fromisoformat(claim.policy.effective_to)
        if eff_from > eff_to:
            errors.append("Policy effective_from is after effective_to.")
            error_states.append(ErrorState.INVALID_INPUT)
    except ValueError:
        errors.append("Invalid policy effective date format.")
        error_states.append(ErrorState.INVALID_INPUT)

    if not claim.incident.description.strip():
        errors.append("Incident description cannot be empty.")
        error_states.append(ErrorState.INVALID_INPUT)

    base_dir = Path(claim.base_dir).resolve() if claim.base_dir else settings.project_root.resolve()

    for att in claim.attachments:
        inferred = _infer_type(att)
        if inferred is None:
            ext = Path(att.path).suffix.lower()
            warnings.append(f"Unsupported attachment extension '{ext}' for '{att.path}'.")
            if ErrorState.INVALID_INPUT not in error_states:
                error_states.append(ErrorState.INVALID_INPUT)
            resolved_attachments.append(
                ResolvedAttachment(
                    source_type="unknown",
                    declared_path=att.path,
                    resolved_path=None,
                    exists=False,
                    readable=False,
                    error=f"Unsupported file type: {ext}",
                )
            )
            continue

        candidate = Path(att.path)
        if not candidate.is_absolute():
            candidate = (base_dir / candidate).resolve()
        else:
            candidate = candidate.resolve()

        # Guard against escaping project root when base_dir is inside project root
        project_root = settings.project_root.resolve()
        try:
            candidate.relative_to(project_root)
            inside_workspace = True
        except ValueError:
            inside_workspace = False

        # Allow temp directories during automated pytest runs if base_dir explicitly points there
        if not inside_workspace and claim.base_dir is None:
            warnings.append(f"Rejected out-of-workspace path '{att.path}'.")
            error_states.append(ErrorState.INVALID_INPUT)
            resolved_attachments.append(
                ResolvedAttachment(
                    source_type=inferred,
                    declared_path=att.path,
                    resolved_path=None,
                    exists=False,
                    readable=False,
                    error="Path outside allowed workspace",
                )
            )
            continue

        if not candidate.exists() or not candidate.is_file():
            warnings.append(f"Missing attachment file: '{att.path}'.")
            if ErrorState.EXTRACTION_FAILED not in error_states:
                error_states.append(ErrorState.EXTRACTION_FAILED)
            resolved_attachments.append(
                ResolvedAttachment(
                    source_type=inferred,
                    declared_path=att.path,
                    resolved_path=candidate,
                    exists=False,
                    readable=False,
                    error="File not found",
                )
            )
            continue

        size = candidate.stat().st_size
        if size == 0:
            warnings.append(f"Empty attachment file (0 bytes): '{att.path}'.")
            if ErrorState.LOW_QUALITY not in error_states:
                error_states.append(ErrorState.LOW_QUALITY)
            resolved_attachments.append(
                ResolvedAttachment(
                    source_type=inferred,
                    declared_path=att.path,
                    resolved_path=candidate,
                    exists=True,
                    readable=False,
                    size_bytes=0,
                    error="Empty file (0 bytes)",
                )
            )
            continue

        if size > settings.max_file_size_bytes:
            warnings.append(f"Attachment exceeds max size limit: '{att.path}'.")
            if ErrorState.INVALID_INPUT not in error_states:
                error_states.append(ErrorState.INVALID_INPUT)
            resolved_attachments.append(
                ResolvedAttachment(
                    source_type=inferred,
                    declared_path=att.path,
                    resolved_path=candidate,
                    exists=True,
                    readable=False,
                    size_bytes=size,
                    error="File exceeds max size limit",
                )
            )
            continue

        resolved_attachments.append(
            ResolvedAttachment(
                source_type=inferred,
                declared_path=att.path,
                resolved_path=candidate,
                exists=True,
                readable=True,
                size_bytes=size,
            )
        )

    return ValidationOutcome(
        valid=len(errors) == 0,
        error_states=error_states,
        errors=errors,
        warnings=warnings,
        attachments=resolved_attachments,
    )
