from __future__ import annotations

import math

import networkx as nx

from models import DigitizedField, GraphViolation

# ---------------------------------------------------------------------------
# Graph validation constants
# ---------------------------------------------------------------------------

#: Maximum vertical distance (in PDF points) between bbox centres for two
#: fields to be considered in the same row.
SAME_ROW_TOLERANCE_PT = 18

#: Maximum horizontal distance (in PDF points) between bbox centres for two
#: fields to be considered in the same column.
SAME_COL_TOLERANCE_PT = 42

#: Maximum allowed columns per row (from the assignment spec).
MAX_ROW_COLUMNS = 12

#: Adjacent cells differing by more than this factor trigger a violation.
ADJACENT_JUMP_FACTOR = 10

#: Default graph neighbourhood radius used for RAG context retrieval.
RAG_NEIGHBOURHOOD_RADIUS = 2


GRAPH_SCHEMA = {
    "nodes": {
        "Document": ["id"],
        "Page": ["page_number", "width", "height"],
        "Field": ["id", "kind", "text", "bbox", "confidence", "row", "col"],
    },
    "relationships": {
        "HAS_PAGE": "Document -> Page",
        "HAS_FIELD": "Page -> Field",
        "LEFT_OF": "Field -> Field",
        "RIGHT_OF": "Field -> Field",
        "ABOVE": "Field -> Field",
        "BELOW": "Field -> Field",
        "ADJACENT_TO": "Field -> Field",
    },
}

CYPHER_EQUIVALENT = [
    "MATCH (r:Row)-[:HAS_FIELD]->(f:Field) WITH r, count(f) AS cols WHERE cols > 12 RETURN r, cols",
    "MATCH (a:Field)-[:BELOW*]->(b:Field) WHERE a.col = b.col AND toFloat(a.text) > toFloat(b.text) RETURN a,b",
    "MATCH (a:Field)-[:ADJACENT_TO]->(b:Field) WHERE abs(toFloat(a.text)/toFloat(b.text)) > 10 AND NOT (a)-[:SEPARATED_FROM]-(b) RETURN a,b",
]


class DocumentGraph:
    def __init__(self, fields: list[DigitizedField]) -> None:
        self.fields = fields
        self.graph = nx.DiGraph()
        self._build()

    def _build(self) -> None:
        self.graph.add_node("doc", type="Document", id="doc")
        for field in self.fields:
            page_id = f"page:{field.page}"
            self.graph.add_node(page_id, type="Page", page=field.page)
            self.graph.add_edge("doc", page_id, type="HAS_PAGE")
            self.graph.add_node(field.id, type="Field", field=field)
            self.graph.add_edge(page_id, field.id, type="HAS_FIELD")

        for field in self.fields:
            neighbors = self._neighbors(field)
            field.metadata["neighbor_relationships"] = {key: value.id for key, value in neighbors.items() if value}
            for relation, neighbor in neighbors.items():
                if neighbor:
                    self.graph.add_edge(field.id, neighbor.id, type=relation.upper())
                    self.graph.add_edge(field.id, neighbor.id, type="ADJACENT_TO")

    def _neighbors(self, field: DigitizedField) -> dict[str, DigitizedField | None]:
        same_page = [candidate for candidate in self.fields if candidate.page == field.page and candidate.id != field.id]
        return {
            "left": _closest(field, same_page, lambda f, c: _same_row(f, c) and c.bbox[2] <= f.bbox[0]),
            "right": _closest(field, same_page, lambda f, c: _same_row(f, c) and c.bbox[0] >= f.bbox[2]),
            "above": _closest(field, same_page, lambda f, c: _same_col(f, c) and c.bbox[3] <= f.bbox[1]),
            "below": _closest(field, same_page, lambda f, c: _same_col(f, c) and c.bbox[1] >= f.bbox[3]),
        }

    def retrieve_neighborhood(self, field_ids: list[str], radius: int = 1) -> list[DigitizedField]:
        selected: dict[str, DigitizedField] = {}
        for field_id in field_ids:
            if field_id not in self.graph:
                continue
            node_ids = nx.single_source_shortest_path_length(self.graph.to_undirected(), field_id, cutoff=radius).keys()
            for node_id in node_ids:
                data = self.graph.nodes[node_id]
                if data.get("type") == "Field":
                    selected[node_id] = data["field"]
        return sorted(selected.values(), key=lambda field: (field.page, field.reading_order))

    def validate(self) -> list[GraphViolation]:
        return [
            *self._row_width_violations(),
            *self._monotonic_column_violations(),
            *self._adjacent_jump_violations(),
        ]

    def _row_width_violations(self) -> list[GraphViolation]:
        by_page_row: dict[tuple[int, int], list[DigitizedField]] = {}
        for field in self.fields:
            if field.row is not None:
                by_page_row.setdefault((field.page, field.row), []).append(field)
        violations = []
        for (_, _), row_fields in by_page_row.items():
            if len(row_fields) > MAX_ROW_COLUMNS:
                violations.append(GraphViolation("row_width", f"A row cannot have more than {MAX_ROW_COLUMNS} columns.", [f.id for f in row_fields], "high"))
        return violations

    def _monotonic_column_violations(self) -> list[GraphViolation]:
        by_page_col: dict[tuple[int, int], list[DigitizedField]] = {}
        for field in self.fields:
            if field.col is not None and _number(field.text) is not None:
                by_page_col.setdefault((field.page, field.col), []).append(field)
        violations = []
        for (_, _), col_fields in by_page_col.items():
            ordered = sorted(col_fields, key=lambda field: field.bbox[1])
            for prev, current in zip(ordered, ordered[1:]):
                if _number(prev.text) is not None and _number(current.text) is not None and _number(prev.text) > _number(current.text):
                    violations.append(GraphViolation("monotonic_column", "Numbers in the same column are not monotonic.", [prev.id, current.id], "medium"))
        return violations

    def _adjacent_jump_violations(self) -> list[GraphViolation]:
        violations = []
        for left, right in self.graph.edges:
            edge_type = self.graph.edges[left, right].get("type")
            if edge_type not in {"RIGHT", "ADJACENT_TO"}:
                continue
            a = self.graph.nodes[left].get("field")
            b = self.graph.nodes[right].get("field")
            if not a or not b:
                continue
            av, bv = _number(a.text), _number(b.text)
            if av is None or bv is None or av == 0 or bv == 0:
                continue
            if max(abs(av / bv), abs(bv / av)) > ADJACENT_JUMP_FACTOR and not _has_separator_between(a, b):
                violations.append(GraphViolation("adjacent_10x_jump", "Adjacent cells differ by more than 10x without a separator.", [a.id, b.id], "medium"))
        return violations


def graph_rag_context(graph: DocumentGraph, field_ids: list[str]) -> str:
    fields = graph.retrieve_neighborhood(field_ids, radius=RAG_NEIGHBOURHOOD_RADIUS)
    return "\n".join(f"{field.id}: page={field.page} bbox={field.bbox} text={field.text}" for field in fields)


def _closest(
    field: DigitizedField,
    candidates: list[DigitizedField],
    predicate,
) -> DigitizedField | None:
    valid = [candidate for candidate in candidates if predicate(field, candidate)]
    if not valid:
        return None
    return min(valid, key=lambda candidate: _distance(field.bbox, candidate.bbox))


def _same_row(a: DigitizedField, b: DigitizedField) -> bool:
    return abs(((a.bbox[1] + a.bbox[3]) / 2) - ((b.bbox[1] + b.bbox[3]) / 2)) < SAME_ROW_TOLERANCE_PT


def _same_col(a: DigitizedField, b: DigitizedField) -> bool:
    return abs(((a.bbox[0] + a.bbox[2]) / 2) - ((b.bbox[0] + b.bbox[2]) / 2)) < SAME_COL_TOLERANCE_PT


def _distance(a, b) -> float:
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return math.hypot(ax - bx, ay - by)


def _number(value: str) -> float | None:
    cleaned = value.replace(",", "").replace("%", "").strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _has_separator_between(a: DigitizedField, b: DigitizedField) -> bool:
    return (
        "separator_after" in a.flags
        or "separator_before" in a.flags
        or "separator_after" in b.flags
        or "separator_before" in b.flags
    )
