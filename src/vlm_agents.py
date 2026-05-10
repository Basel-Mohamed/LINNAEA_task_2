"""VLM agent layer.

VlmAgent.enrich() now accepts an optional ``image_paths`` list (one PNG per
PDF page).  When Ollama is available and the model is multimodal, the images
are forwarded to the model so it can cross-check the OCR output against the
actual visual content of the document — essential for handwritten notes.
"""

from __future__ import annotations

import os
from typing import Any

import requests

from models import DigitizedField
from ollama_client import OllamaClient


class VlmAgent:
    def __init__(
        self,
        role: str,
        model_env: str,
        default_model: str,
        client: OllamaClient | None = None,
    ) -> None:
        self.role = role
        self.model = os.getenv(model_env, default_model)
        self.client = client or OllamaClient()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enrich(
        self,
        fields: list[DigitizedField],
        context: str = "",
        image_paths: list[str] | None = None,
    ) -> list[DigitizedField]:
        """Enrich fields with VLM output.

        Parameters
        ----------
        fields:
            Fields to enrich (mutated in-place and returned).
        context:
            Graph-RAG context string (neighbour info for ambiguous fields).
        image_paths:
            One PNG path per PDF page.  Forwarded to Ollama so a multimodal
            model can see the actual document instead of relying on OCR text.
        """
        if not self.client.is_available():
            return self._fallback(fields)

        prompt = _prompt(self.role, fields, context)
        try:
            data = self.client.generate_json(
                model=self.model,
                prompt=prompt,
                image_paths=image_paths,   # ← images now wired through
            )
        except requests.RequestException as exc:
            fields = self._fallback(fields)
            for field in fields:
                field.metadata.setdefault("vlm_warnings", []).append(
                    f"{self.model}: {exc}"
                )
            return fields

        updates = {
            item.get("id"): item
            for item in data.get("fields", [])
            if isinstance(item, dict)
        }
        for field in fields:
            self._apply_update(field, updates.get(field.id, {}))
            field.metadata.setdefault("vlm_models", []).append(self.model)

        return fields

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fallback(self, fields: list[DigitizedField]) -> list[DigitizedField]:
        """Deterministic enrichment when Ollama is offline."""
        for field in fields:
            if field.kind == "formula" and not field.latex:
                field.latex = _rough_latex(field.text)
            if field.kind == "diagram":
                field.diagram_type = _diagram_type(field.text)
                field.labels = _diagram_labels(field.text)
                field.description = (
                    field.description
                    or f"Diagram-like region mentioning: {field.text[:120]}"
                )
            field.metadata.setdefault("vlm_models", []).append(
                f"{self.model}:offline_fallback"
            )
        return fields

    def _apply_update(self, field: DigitizedField, update: dict[str, Any]) -> None:
        field.latex = update.get("latex") or field.latex
        field.diagram_type = update.get("diagram_type") or field.diagram_type
        field.description = update.get("description") or field.description
        labels = update.get("labels")
        if isinstance(labels, list):
            field.labels = [str(label) for label in labels]
        if isinstance(update.get("confidence"), int | float):
            field.confidence = max(0.01, min(0.99, float(update["confidence"])))


# ---------------------------------------------------------------------------
# Reviewer agent
# ---------------------------------------------------------------------------

class ReviewerAgent(VlmAgent):
    def review(
        self,
        fields: list[DigitizedField],
        violations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        deterministic = self._deterministic_review(fields, violations)
        if not self.client.is_available():
            deterministic["reviewer_model"] = f"{self.model}:offline_fallback"
            return deterministic

        prompt = _review_prompt(fields, violations, deterministic)
        try:
            data = self.client.generate_json(model=self.model, prompt=prompt)
        except requests.RequestException as exc:
            deterministic["reviewer_model"] = f"{self.model}:offline_fallback"
            deterministic["reviewer_warning"] = str(exc)
            return deterministic

        accepted = data.get("accepted", deterministic["accepted"])
        affected = data.get("affected_field_ids", deterministic["affected_field_ids"])
        if not isinstance(affected, list):
            affected = deterministic["affected_field_ids"]
        return {
            "accepted": bool(accepted),
            "feedback": str(data.get("feedback", deterministic["feedback"])),
            "affected_field_ids": [str(fid) for fid in affected],
            "reviewer_model": self.model,
        }

    def _deterministic_review(
        self,
        fields: list[DigitizedField],
        violations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if violations:
            return {
                "accepted": False,
                "feedback": "Graph validation found spatial or numeric inconsistencies.",
                "affected_field_ids": sorted(
                    {fid for v in violations for fid in v.get("field_ids", [])}
                ),
            }
        low_conf = [f.id for f in fields if f.confidence < 0.45]
        return {
            "accepted": not low_conf,
            "feedback": (
                "Low-confidence fields require targeted review." if low_conf else "Accepted."
            ),
            "affected_field_ids": low_conf,
        }


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _prompt(role: str, fields: list[DigitizedField], context: str) -> str:
    compact = [
        {
            "id": f.id,
            "kind": f.kind,
            "text": f.text,
            "bbox": f.bbox,
            "page": f.page,
        }
        for f in fields[:80]
    ]
    return (
        f"You are the {role} in a medical-note digitization pipeline. "
        "Return JSON with a 'fields' array. Preserve ids. Add latex for formulas, "
        "diagram_type/labels/description for diagrams, and confidence when useful. "
        "For diagrams do NOT OCR the drawing — instead describe the geometric figure, "
        "its type (right_triangle, circle, axis_system…), and visible labels (A, B, x, y…). "
        f"Graph/RAG context: {context}\nFields: {compact}"
    )


def _review_prompt(
    fields: list[DigitizedField],
    violations: list[dict[str, Any]],
    deterministic_review: dict[str, Any],
) -> str:
    compact_fields = [
        {
            "id": f.id,
            "page": f.page,
            "kind": f.kind,
            "text": f.text,
            "bbox": f.bbox,
            "confidence": round(f.confidence, 4),
            "neighbors": f.metadata.get("neighbor_relationships", {}),
        }
        for f in fields[:120]
    ]
    return (
        "You are the final reviewer in an OCR -> VLM -> VLM -> reviewer digitization workflow. "
        "Decide whether the extraction should be accepted or targeted re-extraction is needed. "
        "Return strict JSON with keys: accepted (boolean), feedback (string), "
        "affected_field_ids (array of field ids). Prefer targeted feedback; do not request full-page retry. "
        f"Deterministic pre-check: {deterministic_review}\n"
        f"Graph violations: {violations}\n"
        f"Fields: {compact_fields}"
    )


# ---------------------------------------------------------------------------
# Offline fallback helpers
# ---------------------------------------------------------------------------

def _rough_latex(text: str) -> str:
    return (
        text.replace("^2", "^{2}")
        .replace("^3", "^{3}")
        .replace("*", r"\cdot ")
        .replace("sqrt", r"\sqrt")
    )


def _diagram_type(text: str) -> str:
    lower = text.lower()
    for name in ("right triangle", "triangle", "circle", "axis", "line", "rectangle"):
        if name in lower:
            return name
    return "unknown_geometric_figure"


def _diagram_labels(text: str) -> list[str]:
    return [lbl for lbl in ("x", "y", "axis", "A", "B", "C", "O", "r") if lbl in text]