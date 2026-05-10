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

# ---------------------------------------------------------------------------
# VLM agent constants
# ---------------------------------------------------------------------------

#: Confidence floor / ceiling applied to VLM-returned scores.
VLM_CONFIDENCE_FLOOR = 0.01
VLM_CONFIDENCE_CEILING = 0.99

#: Maximum fields sent to the primary/secondary VLM prompt.
PROMPT_FIELD_LIMIT = 80

#: Maximum fields sent to the reviewer prompt.
REVIEW_FIELD_LIMIT = 120

#: Confidence threshold below which a field is flagged for review.
LOW_CONFIDENCE_THRESHOLD = 0.45

#: Maximum characters from a diagram's text used in the fallback description.
DESCRIPTION_TRUNCATION = 120

#: Fallback Y-axis increment when generating synthetic bboxes (points).
FALLBACK_BBOX_Y_INCREMENT = 60.0

#: Fallback width of a synthetic bbox (points).
FALLBACK_BBOX_WIDTH = 500.0

#: Fallback height of a synthetic bbox (points).
FALLBACK_BBOX_HEIGHT = 50.0

#: Default confidence score for VLM extraction if missing.
DEFAULT_VLM_EXTRACTION_CONFIDENCE = 0.70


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
                image_paths=image_paths,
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

    def extract_from_images(
        self,
        image_paths: list[str],
        page_offset: int = 1,
    ) -> list[DigitizedField]:
        """Extract fields directly from images when OCR returns nothing.

        This is the critical fallback path: when PaddleOCR is unavailable
        (e.g. Windows OneDNN crash), the VLM reads the image and produces
        the initial set of DigitizedFields that the rest of the pipeline
        can enrich, validate, and review.

        Parameters
        ----------
        image_paths:
            One image path per page.
        page_offset:
            Page number to start counting from (default 1).

        Returns
        -------
        list[DigitizedField]:
            Fields extracted by the VLM.  If Ollama is offline, returns an
            empty list.
        """
        if not self.client.is_available():
            return []

        all_fields: list[DigitizedField] = []
        for page_idx, img_path in enumerate(image_paths, start=page_offset):
            try:
                data = self.client.generate_json(
                    model=self.model,
                    prompt=_extraction_prompt(),
                    image_paths=[img_path],
                )
            except requests.RequestException:
                continue

            raw_fields = data.get("fields", [])
            if not isinstance(raw_fields, list):
                continue

            for order, item in enumerate(raw_fields):
                if not isinstance(item, dict):
                    continue
                text = str(item.get("text", "")).strip()
                if not text:
                    continue

                kind = str(item.get("kind", "text"))
                if kind not in ("text", "formula", "diagram", "cell", "stamp", "crossed_out"):
                    kind = _classify_vlm(text)

                # Parse bbox — VLM may return approximate pixel coords or
                # normalised values; clamp to reasonable range.
                raw_bbox = item.get("bbox", [])
                if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
                    try:
                        bbox = tuple(float(v) for v in raw_bbox)
                    except (ValueError, TypeError):
                        bbox = (0.0, order * FALLBACK_BBOX_Y_INCREMENT, FALLBACK_BBOX_WIDTH, order * FALLBACK_BBOX_Y_INCREMENT + FALLBACK_BBOX_HEIGHT)
                else:
                    bbox = (0.0, order * FALLBACK_BBOX_Y_INCREMENT, FALLBACK_BBOX_WIDTH, order * FALLBACK_BBOX_Y_INCREMENT + FALLBACK_BBOX_HEIGHT)

                row = item.get("row", order)
                col = item.get("col")
                confidence = float(item.get("confidence", DEFAULT_VLM_EXTRACTION_CONFIDENCE))
                confidence = max(VLM_CONFIDENCE_FLOOR, min(VLM_CONFIDENCE_CEILING, confidence))

                fld = DigitizedField(
                    id=f"p{page_idx}_f{len(all_fields)}",
                    page=page_idx,
                    kind=kind,
                    text=text,
                    bbox=bbox,
                    engine=f"vlm_extract:{self.model}",
                    confidence=confidence,
                    reading_order=len(all_fields),
                    row=row,
                    col=col,
                    latex=item.get("latex"),
                    diagram_type=item.get("diagram_type"),
                    labels=item.get("labels", []),
                    description=item.get("description"),
                )
                fld.metadata["vlm_models"] = [self.model]
                fld.metadata["extraction_source"] = "vlm_fallback"
                all_fields.append(fld)

        return all_fields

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
                    or f"Diagram-like region mentioning: {field.text[:DESCRIPTION_TRUNCATION]}"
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
            field.confidence = max(VLM_CONFIDENCE_FLOOR, min(VLM_CONFIDENCE_CEILING, float(update["confidence"])))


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
        low_conf = [f.id for f in fields if f.confidence < LOW_CONFIDENCE_THRESHOLD]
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
        for f in fields[:PROMPT_FIELD_LIMIT]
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
        for f in fields[:REVIEW_FIELD_LIMIT]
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


def _extraction_prompt() -> str:
    """Prompt sent to the VLM for full-page extraction (OCR fallback)."""
    return (
        "You are a document-digitization assistant. Look at this image carefully. "
        "It contains handwritten or printed text, mathematical formulas, and possibly diagrams.\n\n"
        "Extract EVERY visible item and return strict JSON with a single key 'fields' "
        "containing an array of objects. For EACH item include:\n"
        "- \"text\": the exact text as written (use ^ for superscripts, e.g. a^2)\n"
        "- \"kind\": one of \"formula\", \"text\", \"diagram\", \"cell\"\n"
        "- \"latex\": LaTeX representation (for formulas only, e.g. \"a^{2} + b^{2}\")\n"
        "- \"bbox\": [x1, y1, x2, y2] approximate pixel coordinates of the bounding box\n"
        "- \"confidence\": your confidence 0.0 to 1.0\n"
        "- \"row\": the line number (0-indexed from top)\n\n"
        "For diagrams: set kind to \"diagram\", add \"diagram_type\" (e.g. \"right_triangle\"), "
        "\"labels\" (array of visible labels), and \"description\" (what the diagram shows). "
        "Do NOT OCR diagrams as text.\n\n"
        "Preserve the reading order: top to bottom, left to right.\n"
        "Return ONLY valid JSON, no markdown fences, no explanation."
    )


def _classify_vlm(text: str) -> str:
    """Simple classifier for text returned by VLM extraction."""
    import re
    if re.search(r"[=+\-*/^]|\\frac|\\sum|\\int", text) and re.search(r"\d|[a-zA-Z]", text):
        return "formula"
    if re.fullmatch(r"[\d.,xX/% \-]+", text.strip()):
        return "cell"
    return "text"