"""
Five required tests targeting the specific challenges of the document:
  1. Overlapping stamp detection via flags
  2. Crossed-out medication detection
  3. Misaligned column → graph violation
  4. Reading order ambiguity → multiple hypotheses with probabilities
  5. Trust map update after human correction via POST /correct
"""

from __future__ import annotations

from src.graph_rag import DocumentGraph
from src.models import DigitizedField, GraphViolation
from src.recovery import SelfHealingRegistry
from src.trust_map import CoordinateTrustMap
from src.workflow import build_reading_order_hypotheses


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_field(
    id_: str,
    text: str,
    row: int,
    col: int | None,
    x: float,
    y: float,
    *,
    kind: str = "cell",
    page: int = 1,
) -> DigitizedField:
    return DigitizedField(
        id=id_,
        page=page,
        kind=kind,
        text=text,
        bbox=(x, y, x + 50, y + 18),
        engine="test",
        confidence=0.8,
        reading_order=0,
        row=row,
        col=col,
    )


# ---------------------------------------------------------------------------
# Test 1 – Overlapping stamp detection via flags
# ---------------------------------------------------------------------------

def test_overlapping_stamp_is_detected_via_flags():
    """A field whose text contains 'stamp' must receive the overlapping_stamp flag
    and its kind must be 'stamp'.  This simulates a doctor's rubber stamp that
    partially overlays handwritten text on the original document."""
    from ocr import _classify, _flags

    text = "APPROVED STAMP over patient data"
    assert _classify(text) == "stamp"
    assert "overlapping_stamp" in _flags(text)


def test_stamp_field_serialises_flag_to_json():
    """overlapping_stamp flag must survive the as_json() round-trip so the
    API caller can see which fields were obscured by a stamp."""
    f = make_field("s1", "APPROVED STAMP region", 0, None, 10, 10, kind="stamp")
    f.flags.append("overlapping_stamp")
    payload = f.as_json()
    assert payload["kind"] == "stamp"
    assert "overlapping_stamp" in payload["flags"]


# ---------------------------------------------------------------------------
# Test 2 – Crossed-out medication detection
# ---------------------------------------------------------------------------

def test_crossed_out_medication_is_detected_via_flags():
    """A line like '~~Aspirin 500mg~~' (markdown strikethrough convention used
    in some EHR exports) must be classified as crossed_out and flagged."""
    from ocr import _classify, _flags

    text = "~~Aspirin 500mg~~"
    assert _classify(text) == "crossed_out"
    assert "crossed_out" in _flags(text)


def test_crossed_out_field_kind_and_flag_in_json():
    """crossed_out kind and flag must appear in the JSON output so downstream
    systems know to ignore or flag the medication for pharmacist review."""
    f = make_field("m1", "~~Metformin 1g~~", 0, None, 10, 10, kind="crossed_out")
    f.flags.append("crossed_out")
    payload = f.as_json()
    assert payload["kind"] == "crossed_out"
    assert "crossed_out" in payload["flags"]


# ---------------------------------------------------------------------------
# Test 3 – Misaligned columns trigger a graph violation
# ---------------------------------------------------------------------------

def test_misaligned_columns_produce_row_width_violation():
    """When a page has more than 12 columns in the same row (common when OCR
    mis-segments a multi-column table), the graph must emit a row_width
    violation so the self-healing registry can schedule re-extraction."""
    fields = [
        make_field(f"f{i}", str(i * 10), row=0, col=i, x=float(i * 44), y=10.0)
        for i in range(13)           # 13 columns — one more than the 12-col limit
    ]
    violations = DocumentGraph(fields).validate()
    assert any(v.rule == "row_width" for v in violations), (
        "Expected a row_width violation for a row with 13 columns"
    )


def test_misaligned_numeric_column_triggers_monotonic_violation():
    """Patient ages in the same column must be increasing (clinic convention).
    A non-monotonic sequence (e.g. 40 → 20) must be flagged so the reviewer
    can decide whether a value was OCR'd in the wrong column."""
    fields = [
        make_field("age1", "40", row=0, col=0, x=10.0, y=10.0),
        make_field("age2", "20", row=1, col=0, x=10.0, y=40.0),
    ]
    violations = DocumentGraph(fields).validate()
    assert any(v.rule == "monotonic_column" for v in violations)


# ---------------------------------------------------------------------------
# Test 4 – Ambiguous reading order → multiple hypotheses with probabilities
# ---------------------------------------------------------------------------

def test_ambiguous_reading_order_produces_two_hypotheses():
    """When two fields in the same row have overlapping centre-x coordinates
    the digitizer cannot determine which column they belong to.  It must emit
    exactly two reading-order hypotheses, and the first must have higher
    probability than the second."""
    # Place two fields close together horizontally so centre-x delta < 22 px.
    fields = [
        make_field("a", "1", row=0, col=0, x=10.0, y=10.0),
        make_field("b", "2", row=0, col=1, x=22.0, y=10.0),   # Δcx ≈ 18 < 22
        make_field("c", "3", row=1, col=0, x=10.0, y=40.0),
    ]
    hypotheses = build_reading_order_hypotheses(fields)
    assert len(hypotheses) == 2, "Expected exactly two hypotheses for ambiguous fields"
    assert hypotheses[0].probability > hypotheses[1].probability
    assert abs(hypotheses[0].probability + hypotheses[1].probability - 1.0) < 1e-6


def test_unambiguous_fields_produce_no_hypotheses():
    """When every field has a clearly distinct column, no hypotheses are needed."""
    fields = [
        make_field("a", "1", row=0, col=0, x=10.0,  y=10.0),
        make_field("b", "2", row=0, col=1, x=200.0, y=10.0),  # Δcx >> 22
    ]
    hypotheses = build_reading_order_hypotheses(fields)
    assert hypotheses == []


# ---------------------------------------------------------------------------
# Test 5 – Trust map update after human correction (POST /correct equivalent)
# ---------------------------------------------------------------------------

def test_human_correction_raises_trust_score(tmp_path):
    """Submitting a human correction via SelfHealingRegistry.apply_human_correction
    (the logic behind POST /correct) must increase the trust score for that
    bbox region above the default 0.72 baseline."""
    trust_map = CoordinateTrustMap(tmp_path / "trust.json")
    registry = SelfHealingRegistry(trust_map)

    page = 1
    bbox = (50.0, 100.0, 200.0, 120.0)

    # Simulate a violation that first lowers trust for the region.
    f = make_field("x1", "bad_value", row=0, col=0, x=50.0, y=100.0)
    violation = GraphViolation("monotonic_column", "out of order", ["x1"])
    registry.plan([violation], [f])

    trust_after_violation = trust_map.trust_for(page, bbox)

    # Human submits the correct value → trust should recover.
    registry.apply_human_correction(page, bbox, corrected_value="42")
    trust_after_correction = trust_map.trust_for(page, bbox)

    assert trust_after_correction > trust_after_violation, (
        "Human correction should raise trust above the post-violation level"
    )


def test_trust_map_persists_to_disk(tmp_path):
    """Trust updates must survive a round-trip through JSON so future runs
    of the pipeline benefit from historical correction data."""
    trust_path = tmp_path / "trust.json"
    tm = CoordinateTrustMap(trust_path)
    tm.update_region(1, (10.0, 20.0, 100.0, 40.0), delta=0.10, reason="test")
    tm.save()

    tm2 = CoordinateTrustMap(trust_path)
    score = tm2.trust_for(1, (10.0, 20.0, 100.0, 40.0))
    assert score > 0.72, "Persisted trust score should be above default"
