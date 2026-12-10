"""Adapter for VehiDE dataset (VGG Image Annotator JSON format) in data/vehide/."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass
class VehideAnnotationSummary:
    filename: str
    regions_count: int
    damage_classes: list[str]
    total_area_px: float
    bboxes: list[dict[str, float]]


class VehideDatasetAdapter:
    """Loads VehiDE VIA JSON annotations when locally downloaded in data/vehide/."""

    def __init__(self, vehide_dir: Path) -> None:
        self.vehide_dir = vehide_dir

    def is_available(self) -> bool:
        return (self.vehide_dir / "image").exists() and any(
            self.vehide_dir.glob("*via_annos.json")
        )

    def find_annotation_files(self) -> list[Path]:
        return sorted(self.vehide_dir.glob("*via_annos.json"))

    @staticmethod
    def _polygon_area(xs: list[float], ys: list[float]) -> float:
        if len(xs) < 3 or len(xs) != len(ys):
            return 0.0
        area = 0.0
        n = len(xs)
        for i in range(n):
            j = (i + 1) % n
            area += xs[i] * ys[j] - xs[j] * ys[i]
        return abs(area) / 2.0

    def parse_via_file(
        self, json_path: Path, limit: int | None = None
    ) -> list[VehideAnnotationSummary]:
        """Parse VIA JSON file into structured damage region summaries."""
        raw: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
        entries = raw.get("_via_img_metadata", raw)
        results: list[VehideAnnotationSummary] = []

        for _, entry in entries.items():
            if not isinstance(entry, dict) or "filename" not in entry:
                continue
            regions = entry.get("regions", [])
            classes: list[str] = []
            bboxes: list[dict[str, float]] = []
            total_area = 0.0

            for reg in regions:
                shape = reg.get("shape_attributes", {})
                attrs = reg.get("region_attributes", {})
                label = (
                    attrs.get("class")
                    or attrs.get("damage")
                    or attrs.get("label")
                    or attrs.get("name")
                    or "vehicle_damage"
                )
                classes.append(str(label))
                xs = [float(v) for v in shape.get("all_points_x", [])]
                ys = [float(v) for v in shape.get("all_points_y", [])]
                if xs and ys:
                    total_area += self._polygon_area(xs, ys)
                    bboxes.append(
                        {
                            "x_min": min(xs),
                            "y_min": min(ys),
                            "x_max": max(xs),
                            "y_max": max(ys),
                        }
                    )

            results.append(
                VehideAnnotationSummary(
                    filename=str(entry["filename"]),
                    regions_count=len(regions),
                    damage_classes=sorted(set(classes)),
                    total_area_px=round(total_area, 2),
                    bboxes=bboxes,
                )
            )
            if limit is not None and len(results) >= limit:
                break
        return results
