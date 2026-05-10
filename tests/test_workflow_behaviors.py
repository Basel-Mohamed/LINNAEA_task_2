from src.models import DigitizedField, GraphViolation
from src.recovery import SelfHealingRegistry, targeted_3x3_neighborhood
from src.trust_map import CoordinateTrustMap
from src.workflow import build_reading_order_hypotheses


def field(id_: str, row: int, col: int, x: float, y: float, text: str = "1") -> DigitizedField:
    return DigitizedField(
        id=id_,
        page=1,
        kind="cell",
        text=text,
        bbox=(x, y, x + 16, y + 10),
        engine="test",
        confidence=0.7,
        reading_order=row * 10 + col,
        row=row,
        col=col,
    )


def test_misaligned_columns_emit_multiple_reading_order_hypotheses():
    fields = [field("a", 0, 0, 10, 10), field("b", 0, 1, 24, 10), field("c", 1, 0, 10, 30)]

    hypotheses = build_reading_order_hypotheses(fields)

    assert len(hypotheses) == 2
    assert hypotheses[0].probability > hypotheses[1].probability


def test_targeted_reextract_uses_3x3_neighborhood():
    all_fields = [field(f"r{r}c{c}", r, c, c * 20, r * 20) for r in range(4) for c in range(4)]
    seed = [next(item for item in all_fields if item.id == "r2c2")]

    neighborhood = targeted_3x3_neighborhood(seed, all_fields)

    assert {item.id for item in neighborhood} == {
        "r1c1",
        "r1c2",
        "r1c3",
        "r2c1",
        "r2c2",
        "r2c3",
        "r3c1",
        "r3c2",
        "r3c3",
    }


def test_self_healing_updates_coordinate_trust_map(tmp_path):
    trust_map = CoordinateTrustMap(tmp_path / "trust.json")
    registry = SelfHealingRegistry(trust_map)
    fields = [field("bad", 0, 0, 10, 10)]
    violation = GraphViolation("monotonic_column", "bad order", ["bad"])

    actions = registry.plan([violation], fields)

    assert actions
    assert trust_map.export()["1"]["regions"][0]["trust"] < 0.72


def test_crossed_out_med_flag_can_be_represented():
    item = field("med", 0, 0, 10, 10, "~~Aspirin~~")
    item.kind = "crossed_out"
    item.flags.append("crossed_out")

    payload = item.as_json()

    assert payload["kind"] == "crossed_out"
    assert "crossed_out" in payload["flags"]


def test_overlapping_stamp_flag_can_be_represented():
    item = field("stamp", 0, 0, 10, 10, "APPROVED STAMP overlaps text")
    item.kind = "stamp"
    item.flags.append("overlapping_stamp")

    payload = item.as_json()

    assert payload["kind"] == "stamp"
    assert "overlapping_stamp" in payload["flags"]
