from __future__ import annotations

import math


# ---------------------------------------------------------------------------
# Calibration constants
# ---------------------------------------------------------------------------

#: Default Platt sigmoid parameters (a * x + b inside the logit).
DEFAULT_PLATT_A = 1.35
DEFAULT_PLATT_B = -0.45

#: Signal fusion weights for the multi-source calibrator.  Must sum to 1.0.
W_OCR = 0.35
W_VLM = 0.25
W_SPATIAL = 0.25
W_TRUST = 0.15


class PlattCalibrator:
    """Small Platt-style sigmoid calibrator with conservative defaults."""

    def __init__(self, a: float = DEFAULT_PLATT_A, b: float = DEFAULT_PLATT_B) -> None:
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
            W_OCR * ocr_confidence
            + W_VLM * vlm_agreement
            + W_SPATIAL * spatial_consistency
            + W_TRUST * trust
        )
        return self.calibrate(raw)
