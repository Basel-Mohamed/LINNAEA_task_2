from __future__ import annotations

from models import BBox, DigitizedField, GraphViolation, RecoveryAction
from trust_map import CoordinateTrustMap

# ---------------------------------------------------------------------------
# Recovery constants
# ---------------------------------------------------------------------------

#: Amount (in PDF points) to expand a violation bbox in each direction
#: when planning a recovery action.
BBOX_EXPANSION_PT = 36.0

#: Trust delta applied to a region when a graph violation is detected.
VIOLATION_TRUST_DELTA = -0.18

#: Trust delta applied when a human submits a correction.
HUMAN_CORRECTION_TRUST_DELTA = 0.12

RECOVERY_STRATEGIES = [
    "vertical_then_horizontal_segmentation",
    "horizontal_then_vertical_segmentation",
    "crop_3x3_region_secondary_vlm",
]


class SelfHealingRegistry:
    def __init__(self, trust_map: CoordinateTrustMap) -> None:
        self.trust_map = trust_map

    def plan(self, violations: list[GraphViolation], fields: list[DigitizedField]) -> list[RecoveryAction]:
        by_id = {field.id: field for field in fields}
        actions: list[RecoveryAction] = []
        for idx, violation in enumerate(violations):
            affected = [by_id[field_id] for field_id in violation.field_ids if field_id in by_id]
            if not affected:
                continue
            page = affected[0].page
            bbox = _union_bbox([field.bbox for field in affected])
            expanded = _expand_bbox(bbox, amount=BBOX_EXPANSION_PT)
            strategy = RECOVERY_STRATEGIES[idx % len(RECOVERY_STRATEGIES)]
            reason = f"{violation.rule}: {violation.message}"
            actions.append(RecoveryAction(strategy, page, expanded, reason, [field.id for field in affected]))
            self.trust_map.update_region(page, expanded, delta=VIOLATION_TRUST_DELTA, reason=reason)
        return actions

    def apply_human_correction(self, page: int, bbox: BBox, corrected_value: str) -> None:
        self.trust_map.update_region(page, bbox, delta=HUMAN_CORRECTION_TRUST_DELTA, reason=f"human_correction:{corrected_value}")


def targeted_3x3_neighborhood(seed_fields: list[DigitizedField], all_fields: list[DigitizedField]) -> list[DigitizedField]:
    rows = {field.row for field in seed_fields if field.row is not None}
    cols = {field.col for field in seed_fields if field.col is not None}
    pages = {field.page for field in seed_fields}
    if not rows and not cols:
        return seed_fields
    return [
        field
        for field in all_fields
        if field.page in pages
        and (field.row is None or not rows or min(abs(field.row - row) for row in rows) <= 1)
        and (field.col is None or not cols or min(abs(field.col - col) for col in cols) <= 1)
    ]


def _union_bbox(bboxes: list[BBox]) -> BBox:
    return (
        min(bbox[0] for bbox in bboxes),
        min(bbox[1] for bbox in bboxes),
        max(bbox[2] for bbox in bboxes),
        max(bbox[3] for bbox in bboxes),
    )


def _expand_bbox(bbox: BBox, amount: float) -> BBox:
    x1, y1, x2, y2 = bbox
    return (max(0.0, x1 - amount), max(0.0, y1 - amount), x2 + amount, y2 + amount)
