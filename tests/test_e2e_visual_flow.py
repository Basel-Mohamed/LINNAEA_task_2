from __future__ import annotations

import os
from pathlib import Path

import pytest

from visual_flow import run_visual_flow


@pytest.mark.e2e
def test_visual_flow_accepts_image_path_and_writes_stage_images(tmp_path):
    image_path = "D:\\Linnea-task-2\\data\\30.jpg"
    if not image_path:
        pytest.skip("Set E2E_IMAGE_PATH to run the visual e2e test.")

    written = run_visual_flow(image_path, tmp_path / "visual_flow")

    stage_names = {Path(path).name for path in written}
    assert "00_input_page1.png" in stage_names
    assert "01_ocr_page1.png" in stage_names
    assert "02_primary_vlm_page1.png" in stage_names
    assert "03_graph_rag_page1.png" in stage_names
    assert "04_secondary_vlm_page1.png" in stage_names
    assert "05_confidence_validation_page1.png" in stage_names
    assert "06_reviewer_recovery_page1.png" in stage_names
    assert "summary.json" in stage_names
