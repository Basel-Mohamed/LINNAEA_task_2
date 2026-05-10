from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

from confidence import PlattCalibrator
from graph_rag import DocumentGraph, graph_rag_context
from models import DigitizedField
from ocr import OcrEngine, PAGE_HEIGHT_PT, PAGE_WIDTH_PT
from recovery import SelfHealingRegistry, targeted_3x3_neighborhood
from trust_map import CoordinateTrustMap
from vlm_agents import ReviewerAgent, VlmAgent
from workflow import MAX_RAG_AMBIGUOUS_IDS, _cleanup, _is_ambiguous, build_reading_order_hypotheses


def run_visual_flow(
    image_path: str | Path,
    output_dir: str | Path = "outputs/e2e_visual",
) -> list[Path]:
    """Run the digitization flow for one image and save annotated stage images."""
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trust_map = CoordinateTrustMap(output_dir / "trust_map.json")
    ocr_engine = OcrEngine()
    fields, page_images = ocr_engine.extract_with_images(image_path)
    written: list[Path] = []

    try:
        written.extend(_write_stage(page_images, output_dir, "00_input", fields=[]))
        written.extend(_write_stage(page_images, output_dir, "01_ocr", fields=fields))

        primary_vlm = VlmAgent("primary_vlm_digitizer", "PRIMARY_VLM_MODEL", "gemma4:e4b")
        fields = primary_vlm.enrich(fields, image_paths=page_images)
        written.extend(_write_stage(page_images, output_dir, "02_primary_vlm", fields=fields))

        graph = DocumentGraph(fields)
        ambiguous_ids = [field.id for field in fields if _is_ambiguous(field, fields)]
        context = graph_rag_context(graph, ambiguous_ids[:MAX_RAG_AMBIGUOUS_IDS]) if ambiguous_ids else ""
        written.extend(_write_stage(page_images, output_dir, "03_graph_rag", fields=fields))

        secondary_vlm = VlmAgent(
            "secondary_vlm_cross_checker",
            "SECONDARY_VLM_MODEL",
            "glm-ocr:bf16",
        )
        fields = secondary_vlm.enrich(fields, context=context, image_paths=page_images)
        written.extend(_write_stage(page_images, output_dir, "04_secondary_vlm", fields=fields))

        _calibrate(fields, trust_map)
        graph = DocumentGraph(fields)
        violations = graph.validate()
        hypotheses = build_reading_order_hypotheses(fields)
        written.extend(
            _write_stage(
                page_images,
                output_dir,
                "05_confidence_validation",
                fields=fields,
                highlighted_ids={field_id for item in violations for field_id in item.field_ids},
            )
        )

        reviewer = ReviewerAgent("reviewer", "REVIEWER_MODEL", "deepseek-ocr:latest")
        review = reviewer.review(fields, [violation.as_json() for violation in violations])
        recovery_actions = []
        highlighted_ids = set(review.get("affected_field_ids", []))
        if not review["accepted"]:
            affected = [field for field in fields if field.id in highlighted_ids]
            targeted = targeted_3x3_neighborhood(affected, fields) if affected else fields
            secondary_vlm.enrich(
                targeted,
                context=graph_rag_context(graph, [field.id for field in targeted]),
                image_paths=page_images,
            )
            recovery_actions = SelfHealingRegistry(trust_map).plan(violations, fields)

        written.extend(
            _write_stage(
                page_images,
                output_dir,
                "06_reviewer_recovery",
                fields=fields,
                highlighted_ids=highlighted_ids,
            )
        )

        summary_path = output_dir / "summary.json"
        summary_path.write_text(
            json.dumps(
                {
                    "input": str(image_path),
                    "stage_images": [str(path) for path in written],
                    "fields": [field.as_json() for field in fields],
                    "hypotheses": [item.as_json() for item in hypotheses],
                    "violations": [item.as_json() for item in violations],
                    "recovery_actions": [item.as_json() for item in recovery_actions],
                    "review": review,
                    "trust_map": trust_map.export(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        written.append(summary_path)
        return written
    finally:
        _cleanup(page_images)


def _write_stage(
    page_images: list[str],
    output_dir: Path,
    stage: str,
    *,
    fields: list[DigitizedField],
    highlighted_ids: Iterable[str] = (),
) -> list[Path]:
    highlighted = set(highlighted_ids)
    written: list[Path] = []
    for page_number, page_image in enumerate(page_images, start=1):
        with Image.open(page_image) as image:
            annotated = image.convert("RGB")
        page_fields = [field for field in fields if field.page == page_number]
        _draw_stage(annotated, stage, page_fields, highlighted)
        out = output_dir / f"{stage}_page{page_number}.png"
        annotated.save(out)
        written.append(out)
    return written


def _draw_stage(
    image: Image.Image,
    stage: str,
    fields: list[DigitizedField],
    highlighted_ids: set[str],
) -> None:
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 34), fill=(255, 255, 255))
    draw.text((10, 10), stage, fill=(0, 0, 0))

    for field in fields:
        color = _field_color(field, field.id in highlighted_ids)
        box = _to_pixels(field.bbox, image.width, image.height)
        draw.rectangle(box, outline=color, width=3)
        label = f"{field.id} {field.kind} {field.confidence:.2f}"
        draw.rectangle((box[0], max(0, box[1] - 16), box[0] + min(260, len(label) * 7), box[1]), fill=color)
        draw.text((box[0] + 2, max(0, box[1] - 15)), label, fill=(255, 255, 255))


def _field_color(field: DigitizedField, highlighted: bool) -> tuple[int, int, int]:
    if highlighted:
        return (220, 20, 60)
    return {
        "cell": (20, 120, 210),
        "text": (30, 150, 85),
        "formula": (130, 80, 200),
        "diagram": (230, 130, 20),
        "stamp": (190, 40, 40),
        "crossed_out": (95, 95, 95),
    }.get(field.kind, (20, 120, 210))


def _to_pixels(
    bbox: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    return (
        int(x1 * image_width / PAGE_WIDTH_PT),
        int(y1 * image_height / PAGE_HEIGHT_PT),
        int(x2 * image_width / PAGE_WIDTH_PT),
        int(y2 * image_height / PAGE_HEIGHT_PT),
    )


def _calibrate(fields: list[DigitizedField], trust_map: CoordinateTrustMap) -> None:
    from workflow import (  # noqa: PLC0415
        SPATIAL_CONSISTENCY_AMBIGUOUS,
        SPATIAL_CONSISTENCY_CLEAR,
        VLM_AGREEMENT_MULTI,
        VLM_AGREEMENT_SINGLE,
    )

    calibrator = PlattCalibrator()
    for field in fields:
        vlm_agreement = VLM_AGREEMENT_MULTI if len(field.metadata.get("vlm_models", [])) >= 2 else VLM_AGREEMENT_SINGLE
        spatial_consistency = SPATIAL_CONSISTENCY_AMBIGUOUS if _is_ambiguous(field, fields) else SPATIAL_CONSISTENCY_CLEAR
        field.confidence = calibrator.from_signals(
            ocr_confidence=field.confidence,
            vlm_agreement=vlm_agreement,
            spatial_consistency=spatial_consistency,
            trust=trust_map.trust_for(field.page, field.bbox),
        )
