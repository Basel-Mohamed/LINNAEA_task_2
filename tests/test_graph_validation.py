from src.graph_rag import DocumentGraph
from src.models import DigitizedField


def field(id_: str, text: str, row: int, col: int, x: float, y: float) -> DigitizedField:
    return DigitizedField(
        id=id_,
        page=1,
        kind="cell",
        text=text,
        bbox=(x, y, x + 20, y + 12),
        engine="test",
        confidence=0.8,
        reading_order=row * 10 + col,
        row=row,
        col=col,
    )


def test_row_cannot_have_more_than_12_columns():
    fields = [field(f"f{i}", str(i), 0, i, i * 24, 10) for i in range(13)]

    violations = DocumentGraph(fields).validate()

    assert any(violation.rule == "row_width" for violation in violations)


def test_numbers_in_same_column_must_be_monotonic():
    fields = [field("age1", "40", 0, 0, 10, 10), field("age2", "20", 1, 0, 10, 40)]

    violations = DocumentGraph(fields).validate()

    assert any(violation.rule == "monotonic_column" for violation in violations)


def test_adjacent_cells_cannot_jump_more_than_10x_without_separator():
    fields = [field("a", "2", 0, 0, 10, 10), field("b", "500", 0, 1, 42, 10)]

    violations = DocumentGraph(fields).validate()

    assert any(violation.rule == "adjacent_10x_jump" for violation in violations)


def test_separator_allows_large_adjacent_jump():
    left = field("a", "2", 0, 0, 10, 10)
    left.flags.append("separator_after")
    fields = [left, field("b", "500", 0, 1, 42, 10)]

    violations = DocumentGraph(fields).validate()

    assert not any(violation.rule == "adjacent_10x_jump" for violation in violations)


def test_neighbor_relationships_are_exported():
    fields = [field("a", "1", 0, 0, 10, 10), field("b", "2", 0, 1, 42, 10)]

    DocumentGraph(fields)

    assert fields[0].metadata["neighbor_relationships"]["right"] == "b"
