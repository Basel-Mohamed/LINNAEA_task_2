"""Visual pipeline demo test.

Runs the full digitization pipeline step-by-step and prints the output of
every stage.  Uses synthetic fields (realistic medical-note data) so the
test is fast and deterministic -- does NOT import ocr.py (avoids PaddleOCR
init which may hang on some systems).

Usage:
    env\\Scripts\\python.exe -m pytest tests/test_visual_pipeline_demo.py -s
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from confidence import PlattCalibrator
from graph_rag import CYPHER_EQUIVALENT, GRAPH_SCHEMA, DocumentGraph, graph_rag_context
from models import DigitizedField
from recovery import RECOVERY_STRATEGIES, SelfHealingRegistry, targeted_3x3_neighborhood
from trust_map import CoordinateTrustMap


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

OUTPUT_DIR = ROOT / "outputs" / "demo_run"


def _sep(title: str) -> None:
    print(f"\n{'='*72}")
    print(f"  {title}")
    print(f"{'='*72}\n")


def _pretty(obj) -> str:
    return json.dumps(obj, indent=2, default=str)


def _is_ambiguous(field: DigitizedField, fields: list[DigitizedField]) -> bool:
    """Inline copy of workflow._is_ambiguous to avoid importing ocr.py."""
    if field.col is None:
        return False
    cx = (field.bbox[0] + field.bbox[2]) / 2
    same_row = [
        c for c in fields
        if c.page == field.page and c.row == field.row and c.id != field.id
    ]
    return any(abs(cx - (c.bbox[0] + c.bbox[2]) / 2) < 22 for c in same_row)


def _build_reading_order_hypotheses(
    fields: list[DigitizedField],
) -> list[dict]:
    """Inline hypothesis builder (avoids importing workflow -> ocr)."""
    from models import ReadingOrderHypothesis

    ambiguous = [f for f in fields if _is_ambiguous(f, fields)]
    if not ambiguous:
        return []

    page_fields = sorted(
        [f for f in fields if f.page == ambiguous[0].page],
        key=lambda f: (f.bbox[1], f.bbox[0]),
    )

    by_row: dict[int, list[str]] = {}
    for f in page_fields:
        by_row.setdefault(f.row or 0, []).append(f.id)
    grid_a = list(by_row.values())

    grid_b = [
        [f.id for f in sorted(page_fields, key=lambda item: (item.bbox[0], item.bbox[1]))]
    ]

    coordinate_map = {f.id: list(f.bbox) for f in page_fields}

    return [
        ReadingOrderHypothesis(0.72, grid_a, coordinate_map),
        ReadingOrderHypothesis(0.28, grid_b, coordinate_map),
    ]


def _deterministic_vlm_enrich(
    fields: list[DigitizedField], model_name: str,
) -> list[DigitizedField]:
    """Simulate VLM enrichment without importing vlm_agents (avoids ollama connect)."""
    for field in fields:
        if field.kind == "formula" and not field.latex:
            field.latex = (
                field.text
                .replace("^2", "^{2}")
                .replace("^3", "^{3}")
                .replace("*", r"\cdot ")
                .replace("sqrt", r"\sqrt")
            )
        if field.kind == "diagram":
            lower = field.text.lower()
            for name in ("right triangle", "triangle", "circle", "axis", "line", "rectangle"):
                if name in lower:
                    field.diagram_type = name
                    break
            else:
                field.diagram_type = "unknown_geometric_figure"
            field.labels = [lbl for lbl in ("x", "y", "axis", "A", "B", "C", "O", "r")
                           if lbl in field.text]
            field.description = (
                field.description
                or f"Diagram-like region mentioning: {field.text[:120]}"
            )
        field.metadata.setdefault("vlm_models", []).append(
            f"{model_name}:offline_fallback"
        )
    return fields


def _deterministic_review(
    fields: list[DigitizedField],
    violations: list[dict],
) -> dict:
    """Simulate reviewer decision without importing vlm_agents."""
    if violations:
        return {
            "accepted": False,
            "feedback": "Graph validation found spatial or numeric inconsistencies.",
            "affected_field_ids": sorted(
                {fid for v in violations for fid in v.get("field_ids", [])}
            ),
            "reviewer_model": "deepseek-ocr:latest:offline_fallback",
        }
    low_conf = [f.id for f in fields if f.confidence < 0.45]
    return {
        "accepted": not low_conf,
        "feedback": (
            "Low-confidence fields require targeted review." if low_conf else "Accepted."
        ),
        "affected_field_ids": low_conf,
        "reviewer_model": "deepseek-ocr:latest:offline_fallback",
    }


def _synthetic_fields() -> list[DigitizedField]:
    """Create realistic synthetic fields that trigger every pipeline feature."""
    return [
        DigitizedField("p1_f0", 1, "formula", "x^2 + y^2 = r^2",
                        (50, 40, 200, 70), "paddleocr_vlm", 0.88, 0,
                        row=1, col=0),
        DigitizedField("p1_f1", 1, "formula", "E = mc^2",
                        (50, 80, 200, 110), "paddleocr_vlm", 0.91, 1,
                        row=3, col=0),
        DigitizedField("p1_f2", 1, "diagram", "right triangle with axis labels A B C",
                        (220, 40, 400, 200), "paddleocr_vlm", 0.72, 2,
                        row=1, col=3),
        DigitizedField("p1_f3", 1, "cell", "42",
                        (420, 40, 480, 70), "paddleocr_vlm", 0.93, 3,
                        row=1, col=7),
        DigitizedField("p1_f4", 1, "cell", "38",
                        (420, 80, 480, 110), "paddleocr_vlm", 0.90, 4,
                        row=3, col=7),  # monotonic violation: 42 > 38
        DigitizedField("p1_f5", 1, "cell", "5000",
                        (490, 40, 560, 70), "paddleocr_vlm", 0.85, 5,
                        row=1, col=8),
        DigitizedField("p1_f6", 1, "cell", "3",
                        (490, 80, 560, 110), "paddleocr_vlm", 0.87, 6,
                        row=3, col=8),  # >10x jump: 5000 vs 3
        DigitizedField("p1_f7", 1, "text", "Patient Name: John Doe",
                        (50, 10, 300, 35), "paddleocr_vlm", 0.95, 7,
                        row=0, col=0),
        DigitizedField("p1_f8", 1, "stamp", "APPROVED stamp overlay",
                        (150, 120, 350, 200), "paddleocr_vlm", 0.60, 8,
                        row=5, col=2,
                        flags=["overlapping_stamp"]),
        DigitizedField("p1_f9", 1, "crossed_out", "~~Aspirin 500mg~~",
                        (50, 220, 250, 250), "paddleocr_vlm", 0.55, 9,
                        row=9, col=0,
                        flags=["crossed_out"]),
        # Ambiguous fields: similar x-center in same row
        DigitizedField("p1_f10", 1, "cell", "100",
                        (50, 260, 110, 290), "paddleocr_vlm", 0.80, 10,
                        row=10, col=0),
        DigitizedField("p1_f11", 1, "cell", "101",
                        (60, 260, 120, 290), "paddleocr_vlm", 0.78, 11,
                        row=10, col=1),
    ]


# ---------------------------------------------------------------------------
# The single demo test
# ---------------------------------------------------------------------------

class TestVisualPipelineDemo:
    """Run every pipeline stage and print intermediate output."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path: Path):
        self.output_dir = OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.trust_map = CoordinateTrustMap(tmp_path / "trust_map.json")

    def test_full_pipeline_demo(self):

        # == STAGE 1: OCR Extraction ======================================
        _sep("STAGE 1 -- OCR Extraction (PaddleOCR)")
        fields = _synthetic_fields()

        print("Engine            : paddleocr_vlm")
        print("NOTE              : Using synthetic fields for fast demo.")
        print("                    Real OCR runs via POST /digitize endpoint.")
        print(f"Fields            : {len(fields)}")
        print(f"\nAll extracted fields:")
        for f in fields:
            print(f"  {f.id:>10}  kind={f.kind:<12}  conf={f.confidence:.4f}"
                  f"  row={f.row}  col={f.col}  bbox={f.bbox}"
                  f"  text={f.text!r}")
            if f.flags:
                print(f"             flags={f.flags}")

        # == STAGE 2: Primary VLM Enrichment ==============================
        _sep("STAGE 2 -- Primary VLM Enrichment")
        fields = _deterministic_vlm_enrich(fields, "gemma4:e4b")

        print("Model             : gemma4:e4b (offline fallback)")
        formulas = [f for f in fields if f.kind == "formula"]
        diagrams = [f for f in fields if f.kind == "diagram"]
        print(f"\nFormulas enriched : {len(formulas)}")
        for f in formulas:
            print(f"  {f.id}  text={f.text!r}")
            print(f"          latex={f.latex!r}")
        print(f"\nDiagrams enriched : {len(diagrams)}")
        for f in diagrams:
            print(f"  {f.id}  type={f.diagram_type!r}")
            print(f"          labels={f.labels}")
            print(f"          description={f.description!r}")
        print(f"\nVLM models used   : {fields[0].metadata.get('vlm_models', [])}")

        # == STAGE 3: Document Graph + RAG Context ========================
        _sep("STAGE 3 -- Document Graph + RAG Context")
        graph = DocumentGraph(fields)
        ambiguous_ids = [f.id for f in fields if _is_ambiguous(f, fields)]
        context = graph_rag_context(graph, ambiguous_ids[:5]) if ambiguous_ids else ""

        print(f"Graph nodes       : {graph.graph.number_of_nodes()}")
        print(f"Graph edges       : {graph.graph.number_of_edges()}")
        print(f"Ambiguous fields  : {ambiguous_ids}")
        print(f"\nGraph Schema:")
        print(_pretty(GRAPH_SCHEMA))
        print(f"\nCypher-equivalent queries:")
        for q in CYPHER_EQUIVALENT:
            print(f"  {q}")
        print(f"\nNeighbor relationships:")
        for f in fields:
            nb = f.metadata.get("neighbor_relationships", {})
            if nb:
                print(f"  {f.id}: {nb}")
        if context:
            print(f"\nRAG context for ambiguous fields:\n{context}")

        # == STAGE 4: Secondary VLM Cross-Check ===========================
        _sep("STAGE 4 -- Secondary VLM Cross-Check")
        fields = _deterministic_vlm_enrich(fields, "glm-ocr:bf16")

        print("Model             : glm-ocr:bf16 (offline fallback)")
        print(f"VLM models used   : {fields[0].metadata.get('vlm_models', [])}")

        # == STAGE 5: Platt Confidence Calibration ========================
        _sep("STAGE 5 -- Platt Confidence Calibration")
        calibrator = PlattCalibrator()
        print(f"Platt parameters  : a={calibrator.a}, b={calibrator.b}")
        print(f"Signal weights    : OCR=0.35, VLM=0.25, Spatial=0.25, Trust=0.15")
        print(f"\n{'ID':>10}  {'Before':>8}  {'After':>8}  {'VLM_Agr':>8}  {'Spatial':>8}  {'Trust':>8}")
        print(f"{'-'*10}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}")

        for field in fields:
            before = field.confidence
            vlm_agreement = 0.82 if len(field.metadata.get("vlm_models", [])) >= 2 else 0.55
            spatial_consistency = 0.55 if _is_ambiguous(field, fields) else 0.85
            trust = self.trust_map.trust_for(field.page, field.bbox)
            field.confidence = calibrator.from_signals(
                ocr_confidence=before,
                vlm_agreement=vlm_agreement,
                spatial_consistency=spatial_consistency,
                trust=trust,
            )
            print(f"{field.id:>10}  {before:8.4f}  {field.confidence:8.4f}"
                  f"  {vlm_agreement:8.2f}  {spatial_consistency:8.2f}  {trust:8.2f}")

        # == STAGE 6: Graph Validation (Impossibility Detection) ==========
        _sep("STAGE 6 -- Graph Validation (Impossibility Detection)")
        graph = DocumentGraph(fields)
        violations = graph.validate()

        print(f"Violations found  : {len(violations)}")
        for v in violations:
            print(f"  [{v.severity:>6}] {v.rule}")
            print(f"           {v.message}")
            print(f"           fields: {v.field_ids}")

        hypotheses = _build_reading_order_hypotheses(fields)
        print(f"\nReading-order hypotheses: {len(hypotheses)}")
        for h in hypotheses:
            print(f"  probability={h.probability:.4f}  grid_rows={len(h.grid)}"
                  f"  coordinate_map_size={len(h.coordinate_map)}")

        # == STAGE 7: Reviewer Agent Decision =============================
        _sep("STAGE 7 -- Reviewer Agent Decision")
        review = _deterministic_review(fields, [v.as_json() for v in violations])

        print(f"Model             : {review['reviewer_model']}")
        print(f"Accepted          : {review['accepted']}")
        print(f"Feedback          : {review['feedback']}")
        print(f"Affected fields   : {review.get('affected_field_ids', [])}")

        # == STAGE 8: Self-Healing Recovery ================================
        _sep("STAGE 8 -- Self-Healing Recovery")
        print(f"Recovery strategies: {RECOVERY_STRATEGIES}")

        recovery_actions = []
        if not review["accepted"]:
            affected_fields = [f for f in fields if f.id in review.get("affected_field_ids", [])]
            targeted = targeted_3x3_neighborhood(affected_fields, fields) if affected_fields else fields
            print(f"\nTargeted 3x3 neighborhood: {[f.id for f in targeted]}")

            retry_context = graph_rag_context(graph, [f.id for f in targeted])
            _deterministic_vlm_enrich(targeted, "glm-ocr:bf16")

            registry = SelfHealingRegistry(self.trust_map)
            recovery_actions = registry.plan(violations, fields)
            print(f"\nRecovery actions planned: {len(recovery_actions)}")
            for a in recovery_actions:
                print(f"  strategy : {a.strategy}")
                print(f"  page     : {a.page}")
                print(f"  bbox     : {a.bbox}")
                print(f"  reason   : {a.reason}")
                print(f"  fields   : {a.affected_field_ids}")
                print()
        else:
            print("  Reviewer accepted -- no recovery needed.")

        # == Trust Map -- Final State ======================================
        _sep("TRUST MAP -- Final State")
        trust_data = self.trust_map.export()
        if trust_data:
            print(_pretty(trust_data))
        else:
            print("  (empty -- no violations triggered updates)")

        # == Final JSON Output =============================================
        _sep("FINAL OUTPUT -- Complete Digitization JSON")

        result = {
            "fields": [f.as_json() for f in fields],
            "hypotheses": [h.as_json() for h in hypotheses],
            "violations": [v.as_json() for v in violations],
            "recovery_actions": [a.as_json() for a in recovery_actions],
            "review": review,
            "models_used": {
                "ocr_engine": "paddleocr_vlm",
                "primary_vlm": "gemma4:e4b",
                "secondary_vlm": "glm-ocr:bf16",
                "reviewer": "deepseek-ocr:latest",
            },
            "trust_map": trust_data,
            "graph_schema": GRAPH_SCHEMA,
            "cypher_equivalent": CYPHER_EQUIVALENT,
        }

        output_path = self.output_dir / "result.json"
        output_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"Full JSON saved to: {output_path}")
        print(f"Total fields      : {len(fields)}")
        print(f"Total violations  : {len(violations)}")
        print(f"Total hypotheses  : {len(hypotheses)}")
        print(f"Total recovery    : {len(recovery_actions)}")

        print(f"\nSample field JSON (first 2):")
        for f in fields[:2]:
            print(_pretty(f.as_json()))

        # == Assertions ====================================================
        assert len(result["fields"]) >= 1, "Must produce at least 1 field"
        assert all("bbox" in f for f in result["fields"]), "Every field needs bbox"
        assert all("confidence" in f for f in result["fields"]), "Every field needs confidence"
        assert all("neighbor_relationships" in f for f in result["fields"]), "Every field needs neighbors"
        assert isinstance(result["graph_schema"], dict)
        assert len(result["cypher_equivalent"]) == 3
        assert "accepted" in result["review"]
        assert isinstance(result["trust_map"], dict)
        assert len(violations) >= 1, "Synthetic data should trigger at least 1 violation"
        assert len(recovery_actions) >= 1, "Recovery should be planned for violations"
