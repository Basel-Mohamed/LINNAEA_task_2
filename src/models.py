from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

BBox = tuple[float, float, float, float]
FieldKind = Literal["text", "formula", "diagram", "cell", "stamp", "crossed_out"]


@dataclass(slots=True)
class DigitizedField:
    id: str
    page: int
    kind: FieldKind
    text: str
    bbox: BBox
    engine: str
    confidence: float
    reading_order: int
    latex: str | None = None
    diagram_type: str | None = None
    labels: list[str] = field(default_factory=list)
    description: str | None = None
    row: int | None = None
    col: int | None = None
    flags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        payload = {
            "id": self.id,
            "page": self.page,
            "kind": self.kind,
            "text": self.text,
            "bbox": list(self.bbox),
            "engine": self.engine,
            "confidence": round(self.confidence, 4),
            "reading_order": self.reading_order,
            "neighbor_relationships": self.metadata.get("neighbor_relationships", {}),
        }
        optional = {
            "latex": self.latex,
            "diagram_type": self.diagram_type,
            "labels": self.labels or None,
            "description": self.description,
            "row": self.row,
            "col": self.col,
            "flags": self.flags or None,
        }
        payload.update({k: v for k, v in optional.items() if v is not None})
        return payload


@dataclass(slots=True)
class ReadingOrderHypothesis:
    probability: float
    grid: list[list[str]]
    coordinate_map: dict[str, list[float]]

    def as_json(self) -> dict[str, Any]:
        return {
            "probability": round(self.probability, 4),
            "grid": self.grid,
            "coordinate_map": self.coordinate_map,
        }


@dataclass(slots=True)
class GraphViolation:
    rule: str
    message: str
    field_ids: list[str]
    severity: Literal["low", "medium", "high"] = "medium"

    def as_json(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "message": self.message,
            "field_ids": self.field_ids,
            "severity": self.severity,
        }


@dataclass(slots=True)
class RecoveryAction:
    strategy: str
    page: int
    bbox: BBox
    reason: str
    affected_field_ids: list[str]

    def as_json(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "page": self.page,
            "bbox": list(self.bbox),
            "reason": self.reason,
            "affected_field_ids": self.affected_field_ids,
        }


@dataclass(slots=True)
class DigitizationResult:
    fields: list[DigitizedField]
    hypotheses: list[ReadingOrderHypothesis]
    violations: list[GraphViolation]
    recovery_actions: list[RecoveryAction]
    trust_map: dict[str, Any]
    graph_schema: dict[str, Any]
    cypher_equivalent: list[str]
    review: dict[str, Any] = field(default_factory=dict)
    models_used: dict[str, Any] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {
            "fields": [field.as_json() for field in self.fields],
            "hypotheses": [hyp.as_json() for hyp in self.hypotheses],
            "violations": [violation.as_json() for violation in self.violations],
            "recovery_actions": [action.as_json() for action in self.recovery_actions],
            "review": self.review,
            "models_used": self.models_used,
            "trust_map": self.trust_map,
            "graph_schema": self.graph_schema,
            "cypher_equivalent": self.cypher_equivalent,
        }
