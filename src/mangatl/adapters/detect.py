"""Balloon detection via a YOLOv8 segmentation model on onnxruntime.

The numpy/cv2 inference lives in :mod:`mangatl.adapters.yolo_seg`, imported
only when a page is first detected, so this module (and the unit tests) need
none of the ``[ml]`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mangatl.adapters import require
from mangatl.domain.models import MIN_POLYGON_POINTS, Box, RegionKind, TextRegion

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mangatl.config import Settings
    from mangatl.domain.models import Page

MIN_REGION_SIDE = 6


@dataclass(frozen=True)
class Detection:
    """One detected balloon, in page pixel coordinates.

    ``polygon`` is the mask outline; empty when the model gave no mask.
    """

    xyxy: tuple[float, float, float, float]
    conf: float
    polygon: tuple[tuple[float, float], ...] = ()


class YoloBubbleDetector:
    """Balloon and text-block detection via a YOLO segmentation model.

    Works with any YOLOv8-seg ONNX export (input ``images``, outputs
    detections and mask prototypes). The recommended weights are
    ``kitsumed/yolov8m_seg-speech-bubble``'s ``model_dynamic.onnx`` (GPL-3.0),
    which returns masks rather than boxes, so the typesetter can fit text to
    the real balloon outline instead of a rectangle.
    """

    def __init__(self, settings: Settings, model: Any | None = None) -> None:
        """Build the detector.

        Args:
            settings: Runtime configuration.
            model: Optional pre-loaded model, mainly for tests: a callable
                taking the page path and returning :class:`Detection` s.
        """
        self._settings = settings
        self._model = model

    def _ensure_model(self) -> Any:
        """Load the ONNX model on first use."""
        if self._model is None:
            require("onnxruntime")  # name the real gap first, not numpy or cv2
            from mangatl.adapters.yolo_seg import load_yolo_seg

            self._model = load_yolo_seg(self._settings.detector_weights)
        return self._model

    def _to_region(
        self,
        index: int,
        xyxy: Sequence[float],
        conf: float,
        page: Page,
        polygon: Sequence[Sequence[float]] = (),
    ) -> TextRegion | None:
        """Convert one raw detection into a domain region, or drop it."""
        # float() first: numpy scalars and plain floats both convert.
        x1, y1, x2, y2 = (round(float(v)) for v in xyxy[:4])
        x1 = max(0, min(x1, page.width - 1))
        y1 = max(0, min(y1, page.height - 1))
        x2 = max(x1 + 1, min(x2, page.width))
        y2 = max(y1 + 1, min(y2, page.height))
        box = Box(x1, y1, x2, y2)
        if box.width < MIN_REGION_SIDE or box.height < MIN_REGION_SIDE:
            return None
        points = tuple(
            (
                max(0, min(round(float(p[0])), page.width)),
                max(0, min(round(float(p[1])), page.height)),
            )
            for p in polygon
        )
        return TextRegion(
            id=f"r{index:03d}",
            box=box,
            kind=RegionKind.BUBBLE,
            confidence=max(0.0, min(1.0, float(conf))),
            polygon=points if len(points) >= MIN_POLYGON_POINTS else (),
        )

    def detect(self, image_path: Path, page: Page) -> list[TextRegion]:
        """Detect text regions on ``image_path``.

        Args:
            image_path: Page image.
            page: Page metadata used to clamp coordinates.

        Returns:
            Detected regions, tiny detections dropped.

        The checkpoint is a *segmentation* model, so each detection carries a
        mask as well as a box. Keeping the mask matters: erasing a bounding box
        wipes the balloon outline and any artwork sharing its corners, whereas
        filling the polygon touches only the balloon interior.
        """
        model = self._ensure_model()
        regions: list[TextRegion] = []
        for index, det in enumerate(model(image_path)):
            region = self._to_region(index, det.xyxy, det.conf, page, det.polygon)
            if region is not None:
                regions.append(region)
        return regions
