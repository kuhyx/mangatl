"""Vision adapters: balloon detection, Japanese OCR, and text erasure.

Re-exports the three adapters from their own modules. Every model runs on
onnxruntime's CPU kernels; ``numpy``, ``cv2`` and ``onnxruntime`` are imported
inside the method that needs them (via :func:`mangatl.adapters.require`), so
the import graph stays light and the test suite can inject fakes.
"""

from __future__ import annotations

from mangatl.adapters.detect import MIN_REGION_SIDE, Detection, YoloBubbleDetector
from mangatl.adapters.inpaint import (
    INK_LUMINANCE,
    INPAINT_MAX_SIDE,
    INPAINT_MIN_SIDE,
    INPAINT_PAD_MULTIPLE,
    MASK_DILATE,
    MASK_THRESHOLD,
    POLYGON_INSET,
    AotInpainter,
    _fit_for_inpaint,
)
from mangatl.adapters.ocr import MangaOcr

__all__ = [
    "INK_LUMINANCE",
    "INPAINT_MAX_SIDE",
    "INPAINT_MIN_SIDE",
    "INPAINT_PAD_MULTIPLE",
    "MASK_DILATE",
    "MASK_THRESHOLD",
    "MIN_REGION_SIDE",
    "POLYGON_INSET",
    "AotInpainter",
    "Detection",
    "MangaOcr",
    "YoloBubbleDetector",
    "_fit_for_inpaint",
]
