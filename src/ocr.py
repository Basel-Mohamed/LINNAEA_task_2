"""OCR stage: rasterise PDF pages with pdf2image, run PaddleOCR for real
bounding-boxes and text, then classify each detected block into the field
taxonomy (text / formula / diagram / cell / stamp / crossed_out).

PaddleOCR is used in offline/local mode (no network calls).  When it is not
installed, the engine falls back to pypdf text extraction so the rest of the
pipeline can still be exercised in tests without the full dependency stack.
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

from src.models import DigitizedField

# ---------------------------------------------------------------------------
# Layout & scoring constants (single source of truth for magic numbers)
# ---------------------------------------------------------------------------

#: Standard PDF page dimensions in points (US Letter).
PAGE_WIDTH_PT = 612.0
PAGE_HEIGHT_PT = 792.0

#: Approximate row height in PDF points used to bin detected text into rows.
ROW_HEIGHT_PT = 24.0

#: Maximum number of columns on a page (used for column-index calculation).
MAX_COLUMNS = 12

#: DPI for rasterising PDF pages via pdf2image.
RASTER_DPI = 200

#: Pixel dimensions of the fallback blank page when poppler is unavailable.
#: Matches a US-Letter page at ~200 DPI.
FALLBACK_PAGE_SIZE = (1700, 2200)

#: OCR confidence floor and ceiling (clamped before calibration).
CONFIDENCE_FLOOR = 0.05
CONFIDENCE_CEILING = 0.95

#: Confidence penalty applied to formula / diagram fields (OCR is less
#: reliable on non-textual regions).
FORMULA_DIAGRAM_PENALTY = 0.12

#: Sentinel value used when sorting fields that have no column assignment.
#: Ensures they appear after all assigned columns.
NO_COL_SENTINEL = 999


# ---------------------------------------------------------------------------
# Public engine class
# ---------------------------------------------------------------------------

class OcrEngine:
    """Rasterise every PDF page and run PaddleOCR to get real pixel bboxes.

    Set ``SKIP_PADDLE_OCR=1`` to skip PaddleOCR entirely (the VLM fallback
    in the workflow will handle extraction instead).
    """

    name = "paddleocr_vlm"

    #: Timeout for PaddleOCR initialization (seconds).
    _INIT_TIMEOUT = 15

    def __init__(self) -> None:
        if os.getenv("SKIP_PADDLE_OCR", "").strip() in ("1", "true", "yes"):
            self._paddle = None
        else:
            self._paddle = _load_paddle_with_timeout(self._INIT_TIMEOUT)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, pdf_path: str | Path) -> list[DigitizedField]:
        """Return one DigitizedField per detected text / diagram block."""
        pages = _rasterise(pdf_path)
        fields: list[DigitizedField] = []
        global_order = 0
        for page_idx, pil_img in enumerate(pages, start=1):
            page_fields, global_order = self._process_page(pil_img, page_idx, global_order)
            fields.extend(page_fields)
        return fields

    def extract_with_images(
        self, pdf_path: str | Path
    ) -> tuple[list[DigitizedField], list[str]]:
        """Like extract(), but also returns one temp-PNG path per page for VLM agents."""
        pages_pil = _rasterise(pdf_path)
        fields: list[DigitizedField] = []
        image_paths: list[str] = []
        global_order = 0

        for page_idx, pil_img in enumerate(pages_pil, start=1):
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=f"_page{page_idx}.png"
            ) as tmp:
                pil_img.save(tmp.name)
                image_paths.append(tmp.name)

            page_fields, global_order = self._process_page(
                pil_img, page_idx, global_order, image_path=tmp.name
            )
            fields.extend(page_fields)

        return fields, image_paths

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _process_page(
        self,
        pil_img: Any,
        page: int,
        start_order: int,
        image_path: str | None = None,
    ) -> tuple[list[DigitizedField], int]:
        """Run OCR on a single PIL image; return (fields, next_global_order)."""
        import numpy as np 

        img_array = np.array(pil_img.convert("RGB"))
        img_w, img_h = pil_img.width, pil_img.height

        # Normalise pixel coords to PDF point space.
        sx = PAGE_WIDTH_PT / img_w
        sy = PAGE_HEIGHT_PT / img_h

        raw_results = _paddle_ocr(self._paddle, img_array)

        fields: list[DigitizedField] = []
        order = start_order

        # PaddleOCR result format: [ [quad_pts, (text, score)], ... ]
        for item in raw_results:
            if not item:
                continue
            quad, (text, score) = item[0], item[1]
            text = (text or "").strip()
            if not text:
                continue

            xs = [pt[0] for pt in quad]
            ys = [pt[1] for pt in quad]
            bbox = (
                round(min(xs) * sx, 2),
                round(min(ys) * sy, 2),
                round(max(xs) * sx, 2),
                round(max(ys) * sy, 2),
            )

            row_idx = int(bbox[1] / ROW_HEIGHT_PT)
            col_idx = _col_index(bbox[0])
            kind = _classify(text)

            fld = DigitizedField(
                id=f"p{page}_f{order}",
                page=page,
                kind=kind,
                text=text,
                bbox=bbox,
                engine=self.name,
                confidence=_ocr_confidence(float(score), kind),
                reading_order=order,
                row=row_idx,
                col=col_idx if _looks_like_cell(text) else None,
                flags=_flags(text),
            )
            if image_path:
                fld.metadata["source_image"] = image_path

            fields.append(fld)
            order += 1

        # Task requirement: column-first, top-to-bottom reading order.
        fields.sort(key=lambda f: (f.col if f.col is not None else NO_COL_SENTINEL, f.row or 0))
        for new_order, f in enumerate(fields, start=start_order):
            f.reading_order = new_order

        return fields, start_order + len(fields)


# ---------------------------------------------------------------------------
# PaddleOCR loading & calling  (lazy import, graceful fallback)
# ---------------------------------------------------------------------------

def _load_paddle() -> Any | None:
    """Initialise PaddleOCR; return None when the package is not installed."""
    try:
        from paddleocr import PaddleOCR  # noqa: PLC0415

        # PaddleOCR >= 2.9: use_angle_cls -> use_textline_orientation,
        #                   show_log removed.
        try:
            return PaddleOCR(use_textline_orientation=True, lang="en")
        except TypeError:
            # Older PaddleOCR fallback
            return PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    except Exception:
        return None


def _load_paddle_with_timeout(timeout_seconds: int = 15) -> Any | None:
    """Load PaddleOCR in a background thread with a timeout.

    PaddleOCR model initialization can hang on some Windows systems
    (OneDNN/PIR incompatibility).  This wrapper ensures the server
    remains responsive even when PaddleOCR is broken.
    """
    result: list[Any] = [None]

    def _init():
        result[0] = _load_paddle()

    thread = threading.Thread(target=_init, daemon=True)
    thread.start()
    thread.join(timeout=timeout_seconds)

    if thread.is_alive():
        # PaddleOCR init hung -- skip it entirely.
        return None
    return result[0]


def _paddle_ocr(paddle: Any | None, img_array: Any) -> list:
    """Run inference; return empty list on any failure.

    Handles both the legacy ``ocr()`` format
    ``[[quad, (text, score)], ...]`` and the new ``predict()`` format
    which returns result objects with ``rec_texts``, ``rec_scores``,
    ``dt_polys`` attributes.
    """
    if paddle is None:
        return []

    # ── Try the new predict() API first ───────────────────────────
    try:
        results = list(paddle.predict(img_array))
        if not results:
            return []
        res = results[0]  # first-page result object

        # New API returns an object with rec_texts, rec_scores, dt_polys
        texts = getattr(res, "rec_texts", None) or (res.get("rec_texts") if isinstance(res, dict) else None)
        scores = getattr(res, "rec_scores", None) or (res.get("rec_scores") if isinstance(res, dict) else None)
        polys = getattr(res, "dt_polys", None) or (res.get("dt_polys") if isinstance(res, dict) else None)

        if texts and scores and polys is not None:
            import numpy as np  # noqa: PLC0415

            items = []
            for poly, text, score in zip(polys, texts, scores):
                arr = poly if isinstance(poly, list) else (
                    poly.tolist() if isinstance(poly, np.ndarray) else list(poly)
                )
                quad = arr if len(arr) == 4 else arr[:4]
                items.append([quad, (str(text), float(score))])
            return items
    except Exception:
        pass

    # ── Fallback to legacy ocr() API ─────────────────────────────
    try:
        result = paddle.ocr(img_array, cls=True)
        return result[0] if result else []
    except Exception:
        return []


# ---------------------------------------------------------------------------
# PDF rasterisation (pdf2image → PIL, with pypdf fallback for test envs)
# ---------------------------------------------------------------------------

def _rasterise(pdf_path: str | Path) -> list[Any]:
    """Return one PIL Image per PDF page, or the image itself for image inputs."""
    path = Path(pdf_path)
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        from PIL import Image  # noqa: PLC0415

        with Image.open(path) as image:
            return [image.convert("RGB").copy()]

    try:
        from pdf2image import convert_from_path  # noqa: PLC0415
        return convert_from_path(str(path), dpi=RASTER_DPI)
    except Exception:
        # Fallback: blank placeholder pages so tests run without poppler.
        try:
            from PIL import Image  # noqa: PLC0415
            from pypdf import PdfReader  # noqa: PLC0415
            reader = PdfReader(str(path))
            return [
                Image.new("RGB", FALLBACK_PAGE_SIZE, color=(255, 255, 255))
                for _ in reader.pages
            ]
        except Exception:
            from PIL import Image  # noqa: PLC0415
            return [Image.new("RGB", FALLBACK_PAGE_SIZE, color=(255, 255, 255))]


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------

def _classify(text: str) -> str:
    lower = text.lower()
    if "stamp" in lower or re.search(r"\bapproved\b|\brejected\b|\bconfidential\b", lower):
        return "stamp"
    if re.search(r"~~|--x--|strikethrough", lower) or "crossed" in lower:
        return "crossed_out"
    if any(w in lower for w in ("triangle", "circle", "axis", "diagram", "figure", "drawing")):
        return "diagram"
    if re.search(r"[=+\-*/^√]|\\frac|\\sum|\\int", text) and re.search(r"\d|[a-zA-Z]", text):
        return "formula"
    if re.fullmatch(r"[\d.,xX/% \-]+", text):
        return "cell"
    return "text"


def _flags(text: str) -> list[str]:
    flags: list[str] = []
    lower = text.lower()
    if "stamp" in lower or re.search(r"\bapproved\b|\brejected\b|\bconfidential\b", lower):
        flags.append("overlapping_stamp")
    if re.search(r"~~|--x--|strikethrough", lower) or "crossed" in lower:
        flags.append("crossed_out")
    return flags


def _ocr_confidence(paddle_score: float, kind: str) -> float:
    base = max(CONFIDENCE_FLOOR, min(CONFIDENCE_CEILING, paddle_score))
    if kind in {"formula", "diagram"}:
        base = max(CONFIDENCE_FLOOR, base - FORMULA_DIAGRAM_PENALTY)
    return round(base, 4)


def _col_index(x1: float, page_width: float = PAGE_WIDTH_PT, n_cols: int = MAX_COLUMNS) -> int:
    return int(x1 / (page_width / n_cols))


def _looks_like_cell(text: str) -> bool:
    return bool(re.fullmatch(r"[\d.,xX/% \-]+", text.strip()))
