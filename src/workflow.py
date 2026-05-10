"""End-to-end digitization pipeline.

Stage order
-----------
1. OcrEngine.extract_with_images()  – PaddleOCR → fields + per-page PNGs
2. primary_vlm.enrich()             – first-pass VLM enrichment (with images)
3. DocumentGraph + graph_rag_context – build spatial graph, find ambiguous fields
4. secondary_vlm.enrich()           – cross-check VLM (with images + RAG context)
5. Platt calibration                – fuse OCR/VLM/spatial/trust signals
6. DocumentGraph.validate()         – graph-based impossibility rules
7. ReviewerAgent.review()           – accept or flag for targeted re-extraction
8. (if rejected) secondary_vlm re-run on 3×3 neighbourhood + self-healing
"""

from __future__ import annotations

import os
from pathlib import Path

from confidence import PlattCalibrator
from graph_rag import CYPHER_EQUIVALENT, GRAPH_SCHEMA, DocumentGraph, graph_rag_context
from models import DigitizationResult, DigitizedField, ReadingOrderHypothesis
from ocr import OcrEngine
from recovery import SelfHealingRegistry, targeted_3x3_neighborhood
from trust_map import CoordinateTrustMap
from vlm_agents import ReviewerAgent, VlmAgent

# ---------------------------------------------------------------------------
# Pipeline tuning constants
# ---------------------------------------------------------------------------

#: VLM agreement score when >= 2 models agree vs. a single model.
VLM_AGREEMENT_MULTI = 0.82
VLM_AGREEMENT_SINGLE = 0.55

#: Spatial consistency score for ambiguous vs. non-ambiguous fields.
SPATIAL_CONSISTENCY_AMBIGUOUS = 0.55
SPATIAL_CONSISTENCY_CLEAR = 0.85

#: Maximum distance (PDF points) between two field centres to be
#: considered spatially ambiguous (could belong to either column).
AMBIGUITY_OVERLAP_PT = 22

#: Maximum number of ambiguous field ids passed to RAG context.
MAX_RAG_AMBIGUOUS_IDS = 5

#: Reading-order hypothesis probabilities (row-first vs. column-first).
HYPOTHESIS_ROW_FIRST_PROB = 0.72
HYPOTHESIS_COL_FIRST_PROB = 0.28


class DigitizationWorkflow:
    def __init__(
        self,
        *,
        ocr_engine: OcrEngine | None = None,
        trust_map: CoordinateTrustMap | None = None,
    ) -> None:
        self.ocr_engine = ocr_engine or OcrEngine()
        self.trust_map = trust_map or CoordinateTrustMap()
        self.calibrator = PlattCalibrator()
        # Default models: override via env-vars for easy swapping.
        self.primary_vlm = VlmAgent(
            "primary_vlm_digitizer", "PRIMARY_VLM_MODEL", "gemma4:e4b"
        )
        self.secondary_vlm = VlmAgent(
            "secondary_vlm_cross_checker", "SECONDARY_VLM_MODEL", "glm-ocr:bf16"
        )
        self.reviewer = ReviewerAgent(
            "reviewer", "REVIEWER_MODEL", "deepseek-ocr:latest"
        )
        self.self_healing = SelfHealingRegistry(self.trust_map)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, pdf_path: str | Path) -> DigitizationResult:
        # Stage 1: OCR -- get fields AND per-page image paths.
        fields, page_images = self.ocr_engine.extract_with_images(pdf_path)

        # Stage 1b: VLM fallback -- if OCR returned nothing (e.g. PaddleOCR
        # runtime crash on Windows), use the VLM to extract fields directly
        # from the page images.  This is the critical fallback path.
        if not fields and page_images:
            fields = self.primary_vlm.extract_from_images(page_images)

        # Stage 2: Primary VLM -- pass page images so the model can see the doc.
        fields = self.primary_vlm.enrich(fields, image_paths=page_images)

        # Stage 3: Build spatial graph, identify ambiguous fields for RAG context.
        graph = DocumentGraph(fields)
        ambiguous_ids = [f.id for f in fields if _is_ambiguous(f, fields)]
        context = graph_rag_context(graph, ambiguous_ids[:MAX_RAG_AMBIGUOUS_IDS]) if ambiguous_ids else ""

        # Stage 4: Secondary VLM — cross-check with graph context + images.
        fields = self.secondary_vlm.enrich(fields, context=context, image_paths=page_images)

        # Stage 5: Calibrate confidence scores.
        self._calibrate(fields)

        # Stage 6: Re-build graph after enrichment and run validation rules.
        graph = DocumentGraph(fields)
        violations = graph.validate()
        hypotheses = build_reading_order_hypotheses(fields)

        # Stage 7: Reviewer decision.
        review = self.reviewer.review(fields, [v.as_json() for v in violations])

        # Stage 8: Targeted re-extraction on rejected fields.
        recovery_actions = []
        if not review["accepted"]:
            affected = [f for f in fields if f.id in review.get("affected_field_ids", [])]
            targeted = targeted_3x3_neighborhood(affected, fields) if affected else fields
            retry_context = graph_rag_context(graph, [f.id for f in targeted])
            # Pass images again so the secondary VLM has full visual context.
            self.secondary_vlm.enrich(
                targeted, context=retry_context, image_paths=page_images
            )
            recovery_actions = self.self_healing.plan(violations, fields)

        # Clean up temporary page images.
        _cleanup(page_images)

        return DigitizationResult(
            fields=fields,
            hypotheses=hypotheses,
            violations=violations,
            recovery_actions=recovery_actions,
            review=review,
            models_used={
                "ocr_engine": self.ocr_engine.name,
                "primary_vlm": self.primary_vlm.model,
                "secondary_vlm": self.secondary_vlm.model,
                "reviewer": self.reviewer.model,
            },
            trust_map=self.trust_map.export(),
            graph_schema=GRAPH_SCHEMA,
            cypher_equivalent=CYPHER_EQUIVALENT,
        )

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def _calibrate(self, fields: list[DigitizedField]) -> None:
        for field in fields:
            vlm_agreement = (
                VLM_AGREEMENT_MULTI if len(field.metadata.get("vlm_models", [])) >= 2 else VLM_AGREEMENT_SINGLE
            )
            spatial_consistency = SPATIAL_CONSISTENCY_AMBIGUOUS if _is_ambiguous(field, fields) else SPATIAL_CONSISTENCY_CLEAR
            trust = self.trust_map.trust_for(field.page, field.bbox)
            field.confidence = self.calibrator.from_signals(
                ocr_confidence=field.confidence,
                vlm_agreement=vlm_agreement,
                spatial_consistency=spatial_consistency,
                trust=trust,
            )


# ---------------------------------------------------------------------------
# Reading-order hypothesis builder
# ---------------------------------------------------------------------------

def build_reading_order_hypotheses(
    fields: list[DigitizedField],
) -> list[ReadingOrderHypothesis]:
    """Return two hypotheses when reading order is ambiguous (column overlap)."""
    ambiguous = [f for f in fields if _is_ambiguous(f, fields)]
    if not ambiguous:
        return []

    page_fields = sorted(
        [f for f in fields if f.page == ambiguous[0].page],
        key=lambda f: (f.bbox[1], f.bbox[0]),
    )

    # Hypothesis A: row-first (natural text flow).
    by_row: dict[int, list[str]] = {}
    for f in page_fields:
        by_row.setdefault(f.row or 0, []).append(f.id)
    grid_a = list(by_row.values())

    # Hypothesis B: column-first (medical table convention).
    grid_b = [
        [f.id for f in sorted(page_fields, key=lambda item: (item.bbox[0], item.bbox[1]))]
    ]

    coordinate_map = {f.id: list(f.bbox) for f in page_fields}

    return [
        ReadingOrderHypothesis(HYPOTHESIS_ROW_FIRST_PROB, grid_a, coordinate_map),
        ReadingOrderHypothesis(HYPOTHESIS_COL_FIRST_PROB, grid_b, coordinate_map),
    ]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_ambiguous(field: DigitizedField, fields: list[DigitizedField]) -> bool:
    """A field is ambiguous when its centre-x overlaps another field in the same row."""
    if field.col is None:
        return False
    cx = (field.bbox[0] + field.bbox[2]) / 2
    same_row = [
        c for c in fields
        if c.page == field.page and c.row == field.row and c.id != field.id
    ]
    return any(abs(cx - (c.bbox[0] + c.bbox[2]) / 2) < AMBIGUITY_OVERLAP_PT for c in same_row)


def _cleanup(paths: list[str]) -> None:
    """Delete temporary page images; ignore errors (they live in /tmp anyway)."""
    for p in paths:
        try:
            Path(p).unlink(missing_ok=True)
        except Exception:
            pass