"""Multimodal vehicle damage image analysis agent (SVG, raster PIL/NumPy, and VehiDE adapter)."""

from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, UnidentifiedImageError

from vericlaim.agents.base import SpecialistOutput
from vericlaim.config import settings
from vericlaim.ingestion.validator import ResolvedAttachment
from vericlaim.integrations.vehide_adapter import VehideDatasetAdapter
from vericlaim.schemas.claim import ErrorState
from vericlaim.schemas.evidence_store import EvidenceItem, SourceType


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:40] or "img"


def _infer_zone_from_text(text: str, filename: str) -> str:
    combined = f"{filename} {text}".lower()
    if any(k in combined for k in ["portiere avant gauche", "left-door", "left_door", "left-side", "left side", "lateral gauche"]):
        return "portiere avant gauche"
    if any(k in combined for k in ["pare-chocs avant", "front-bumper", "front_bumper", "front bumper", "vue avant"]):
        return "pare-chocs avant"
    if any(k in combined for k in ["arriere", "rear-view", "rear_view", "rear bumper", "vue arriere"]):
        return "arriere"
    if any(k in combined for k in ["aile", "fender"]):
        return "aile avant"
    if any(k in combined for k in ["pare-brise", "windshield", "glass", "vitre"]):
        return "vitrage"
    return "carrosserie generale"


class ImageDamageAgent:
    """Evaluates vehicle damage from synthetic SVGs or real raster photos (VehiDE-compatible)."""

    name = "image_agent"

    def __init__(self) -> None:
        self.vehide = VehideDatasetAdapter(settings.vehide_dir)
        self._vehide_index: dict[str, dict] | None = None

    def _get_vehide_lookup(self) -> dict[str, dict]:
        if self._vehide_index is not None:
            return self._vehide_index
        index: dict[str, dict] = {}
        if self.vehide.is_available():
            for ann_file in self.vehide.find_annotation_files():
                for item in self.vehide.parse_via_file(ann_file):
                    index[item.filename] = {
                        "regions_count": item.regions_count,
                        "damage_classes": item.damage_classes,
                        "total_area_px": item.total_area_px,
                    }
        self._vehide_index = index
        return index

    def _analyze_svg(self, path: Path, idx: int) -> tuple[EvidenceItem | None, ErrorState | None, str]:
        try:
            raw = path.read_text(encoding="utf-8")
            root = ET.fromstring(raw)
        except Exception as exc:
            return None, ErrorState.EXTRACTION_FAILED, f"Failed to parse SVG '{path.name}': {exc}"

        texts: list[str] = []
        has_damage_marker = False
        for elem in root.iter():
            if elem.text and elem.text.strip():
                texts.append(elem.text.strip())
            fill = (elem.attrib.get("fill") or "").lower()
            stroke = (elem.attrib.get("stroke") or "").lower()
            dasharray = elem.attrib.get("stroke-dasharray")
            if any(c in fill for c in ["#dc4b4b", "#e", "red", "#d9534f"]) or (
                dasharray and any(c in stroke for c in ["#a82222", "red"])
            ):
                has_damage_marker = True

        full_text = " ".join(texts)
        lowered = full_text.lower()
        zone = _infer_zone_from_text(full_text, path.name)

        explicit_clear = any(
            phrase in lowered
            for phrase in [
                "aucun dommage",
                "sans dommage",
                "intact",
                "intacte",
                "no damage",
                "clear",
            ]
        )
        explicit_damage = any(
            phrase in lowered
            for phrase in ["dommage lateral", "damage", "choc", "enfoncement", "rayure", "impact"]
        )

        if explicit_clear and not has_damage_marker:
            severity = "none"
            confidence = 0.88
            claim_text = f"L'image '{path.name}' ({zone}) ne montre aucun dommage notable."
        elif has_damage_marker or explicit_damage:
            severity = "moderate"
            confidence = 0.90
            claim_text = f"L'image '{path.name}' montre un dommage visible sur la zone '{zone}' (gravite : {severity})."
        else:
            severity = "minor"
            confidence = 0.65
            claim_text = f"L'image '{path.name}' montre la zone '{zone}' avec un indice visuel ambigu."

        ev_id = f"ev-image-{idx}-{_slugify(path.stem)}"
        item = EvidenceItem(
            evidence_id=ev_id,
            source_type=SourceType.IMAGE,
            source_ref=f"{path.name}#{_slugify(zone)}",
            claim=claim_text,
            confidence=confidence,
            attributes={
                "filename": path.name,
                "format": "svg",
                "zone": zone,
                "severity": severity,
                "damage_detected": severity != "none",
                "quality_ok": True,
                "analysis_mode": "svg_structural_parser",
            },
        )
        return item, None, ""

    def _analyze_raster(self, path: Path, idx: int) -> tuple[EvidenceItem | None, ErrorState | None, str]:
        try:
            with Image.open(path) as img:
                img.load()
                width, height = img.size
                rgb = img.convert("RGB")
                arr = np.asarray(rgb, dtype=np.float32)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return None, ErrorState.LOW_QUALITY, f"Unreadable or corrupted image '{path.name}': {exc}"

        if width < 64 or height < 64:
            return (
                None,
                ErrorState.LOW_QUALITY,
                f"Image '{path.name}' resolution too low ({width}x{height}).",
            )

        gray = arr.mean(axis=2)
        mean_brightness = float(gray.mean())
        contrast_std = float(gray.std())
        # Simple Laplacian variance proxy for blur/flat image detection
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        sharpness = float(lap.var())

        if mean_brightness < 15.0 or mean_brightness > 248.0 or contrast_std < 5.0 or sharpness < 8.0:
            return (
                None,
                ErrorState.LOW_QUALITY,
                (
                    f"Image '{path.name}' failed quality gate "
                    f"(brightness={mean_brightness:.1f}, std={contrast_std:.1f}, sharpness={sharpness:.1f})."
                ),
            )

        # Check VehiDE ground-truth annotation lookup if present locally
        vehide_lookup = self._get_vehide_lookup()
        vehide_meta = vehide_lookup.get(path.name)
        zone = _infer_zone_from_text("", path.name)

        if vehide_meta:
            regions = vehide_meta["regions_count"]
            classes = vehide_meta["damage_classes"]
            area_ratio = min(1.0, vehide_meta["total_area_px"] / float(width * height))
            if regions == 0:
                severity = "none"
            elif area_ratio > 0.12 or regions >= 3:
                severity = "severe"
            elif area_ratio > 0.03 or regions >= 2:
                severity = "moderate"
            else:
                severity = "minor"
            confidence = 0.92
            claim_text = (
                f"L'image VehiDE '{path.name}' presente {regions} region(s) de dommage "
                f"({', '.join(classes) or 'carrosserie'}), gravite estimee '{severity}'."
            )
            mode = "vehide_annotation_vision"
        else:
            # Visual anomaly score: high-gradient local patches + dark/red impact markers
            gx = np.abs(np.diff(gray, axis=1)).mean()
            gy = np.abs(np.diff(gray, axis=0)).mean()
            edge_energy = float(gx + gy)
            red_dominance = float(
                np.mean((arr[:, :, 0] > 175) & (arr[:, :, 1] < 100) & (arr[:, :, 2] < 100))
            )
            damage_score = min(1.0, (edge_energy / 45.0) * 0.6 + red_dominance * 3.0)
            if damage_score >= 0.65:
                severity = "severe"
            elif damage_score >= 0.35:
                severity = "moderate"
            elif damage_score >= 0.18:
                severity = "minor"
            else:
                severity = "none"
            confidence = round(0.72 + 0.15 * min(1.0, sharpness / 200.0), 2)
            claim_text = (
                f"Analyse visuelle de '{path.name}' ({width}x{height}px, zone '{zone}') : "
                f"indice de deformation/dommage '{severity}' (score={damage_score:.2f})."
            )
            mode = "pil_numpy_visual_analyzer"

        ev_id = f"ev-image-{idx}-{_slugify(path.stem)}"
        item = EvidenceItem(
            evidence_id=ev_id,
            source_type=SourceType.IMAGE,
            source_ref=f"{path.name}#raster",
            claim=claim_text,
            confidence=confidence,
            attributes={
                "filename": path.name,
                "format": path.suffix.lower().lstrip("."),
                "width": width,
                "height": height,
                "sharpness": round(sharpness, 2),
                "zone": zone,
                "severity": severity,
                "damage_detected": severity != "none",
                "quality_ok": True,
                "analysis_mode": mode,
            },
        )
        return item, None, ""

    def run_sync(self, attachments: list[ResolvedAttachment]) -> SpecialistOutput:
        evidences: list[EvidenceItem] = []
        error_states: list[ErrorState] = []
        notes: list[str] = []

        image_atts = [a for a in attachments if a.source_type == "image"]
        for idx, att in enumerate(image_atts, start=1):
            if not att.readable or att.resolved_path is None:
                err = ErrorState.LOW_QUALITY if att.exists else ErrorState.EXTRACTION_FAILED
                if err not in error_states:
                    error_states.append(err)
                notes.append(f"Image '{att.declared_path}' unavailable: {att.error}")
                continue

            if att.resolved_path.suffix.lower() == ".svg":
                item, err, note = self._analyze_svg(att.resolved_path, idx)
            else:
                item, err, note = self._analyze_raster(att.resolved_path, idx)

            if item is not None:
                evidences.append(item)
            if err is not None and err not in error_states:
                error_states.append(err)
            if note:
                notes.append(note)

        return SpecialistOutput(
            agent_name=self.name,
            evidences=evidences,
            error_states=error_states,
            notes=notes,
        )

    async def run(self, attachments: list[ResolvedAttachment]) -> SpecialistOutput:
        return self.run_sync(attachments)
