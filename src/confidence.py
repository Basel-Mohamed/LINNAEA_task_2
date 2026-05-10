from __future__ import annotations

import math


class PlattCalibrator:
    """Small Platt-style sigmoid calibrator with conservative defaults."""

    def __init__(self, a: float = 1.35, b: float = -0.45) -> None:
        self.a = a
        self.b = b

    def calibrate(self, raw_score: float) -> float:
        clipped = max(0.0, min(1.0, raw_score))
        logit_input = self.a * (clipped * 2.0 - 1.0) + self.b
        return 1.0 / (1.0 + math.exp(-logit_input))

    def from_signals(
        self,
        *,
        ocr_confidence: float,
        vlm_agreement: float,
        spatial_consistency: float,
        trust: float,
    ) -> float:
        raw = (
            0.35 * ocr_confidence
            + 0.25 * vlm_agreement
            + 0.25 * spatial_consistency
            + 0.15 * trust
        )
        return self.calibrate(raw)
