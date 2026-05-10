from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from models import BBox


class CoordinateTrustMap:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or os.getenv("DIGITIZER_TRUST_MAP", "outputs/trust_map.json"))
        self._data: dict[str, Any] = {}
        if self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))

    def page(self, page_id: int | str) -> dict[str, Any]:
        return self._data.setdefault(str(page_id), {"regions": []})

    def trust_for(self, page_id: int, bbox: BBox) -> float:
        regions = self.page(page_id)["regions"]
        for region in regions:
            if _iou(tuple(region["bbox"]), bbox) > 0.35:
                return float(region.get("trust", 0.5))
        return 0.72

    def update_region(self, page_id: int, bbox: BBox, *, delta: float, reason: str) -> None:
        page = self.page(page_id)
        regions = page["regions"]
        for region in regions:
            if _iou(tuple(region["bbox"]), bbox) > 0.35:
                region["trust"] = max(0.05, min(0.99, float(region.get("trust", 0.5)) + delta))
                region.setdefault("history", []).append(reason)
                self.save()
                return
        regions.append({"bbox": list(bbox), "trust": max(0.05, min(0.99, 0.72 + delta)), "history": [reason]})
        self.save()

    def export(self) -> dict[str, Any]:
        return self._data

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")


def _iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0
