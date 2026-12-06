"""Tests for the detector and OCR adapters.

The numpy/onnxruntime halves (:mod:`mangatl.adapters.yolo_seg` and
:mod:`mangatl.adapters.manga_ocr_onnx`) are covered in ``tests/integration``.
Here the adapters get fake models, or fake modules in ``sys.modules``, so
nothing needs the ``[ml]`` extra.
"""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING

import pytest

from mangatl.adapters.detect import Detection, YoloBubbleDetector
from mangatl.adapters.ocr import MangaOcr
from mangatl.domain.models import Box, Page

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from PIL import Image

    from mangatl.config import Settings

PAGE = Page(id="p", width=400, height=600)


class _ScalarLike:
    """A stand-in for a numpy scalar: supports ``float()`` but not ``round()``."""

    def __init__(self, value: float) -> None:
        """Build the fixture."""
        self._value = value

    def __float__(self) -> float:
        """Convert to float, the only numeric protocol relied on."""
        return self._value


def _model(*detections: Detection) -> object:
    """A fake loaded model: returns the given detections for any page."""

    def _run(image_path: Path) -> Sequence[Detection]:
        del image_path
        return detections

    return _run


def _fake_module(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: object) -> None:
    """Install a fake module, plus a fake onnxruntime the loaders require."""
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))


class TestYoloBubbleDetector:
    """Detection, clamping and filtering."""

    def test_detect_maps_and_clamps(self, settings: Settings, page_image: Path) -> None:
        """Detect maps and clamps."""
        model = _model(Detection((10.4, 20.6, 120.0, 140.0), 0.91))
        regions = YoloBubbleDetector(settings, model=model).detect(page_image, PAGE)
        assert len(regions) == 1
        assert regions[0].id == "r000"
        assert regions[0].box == Box(10, 21, 120, 140)
        assert regions[0].confidence == pytest.approx(0.91)

    def test_detect_drops_tiny_regions(self, settings: Settings, page_image: Path) -> None:
        """Detect drops tiny regions, keeping the index of the survivors."""
        model = _model(Detection((10, 10, 13, 13), 0.9), Detection((0, 0, 100, 100), 0.5))
        regions = YoloBubbleDetector(settings, model=model).detect(page_image, PAGE)
        assert [r.id for r in regions] == ["r001"]

    def test_detect_clamps_out_of_bounds(self, settings: Settings, page_image: Path) -> None:
        """Detect clamps out of bounds."""
        model = _model(Detection((-50, -50, 9999, 9999), 1.5))
        regions = YoloBubbleDetector(settings, model=model).detect(page_image, PAGE)
        assert regions[0].box == Box(0, 0, 400, 600)
        assert regions[0].confidence == pytest.approx(1.0)

    def test_detect_clamps_inverted_box(self, settings: Settings, page_image: Path) -> None:
        """An inverted box collapses below the minimum size and is dropped."""
        model = _model(Detection((300, 300, 10, 10), 0.4))
        assert YoloBubbleDetector(settings, model=model).detect(page_image, PAGE) == []

    def test_lazy_model_load(
        self, settings: Settings, page_image: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The ONNX model is loaded from the configured path on first use, once."""
        loaded: list[Path] = []

        def _load(path: Path) -> object:
            loaded.append(path)
            return _model()

        _fake_module(monkeypatch, "mangatl.adapters.yolo_seg", load_yolo_seg=_load)
        detector = YoloBubbleDetector(settings)
        assert detector.detect(page_image, PAGE) == []
        assert detector.detect(page_image, PAGE) == []
        assert loaded == [settings.detector_weights]

    def test_accepts_scalar_like_coordinates(self, settings: Settings, page_image: Path) -> None:
        """Coordinates that only support ``float()`` must still convert.

        Regression: the original backend returned 0-dim tensors, which have no
        ``__round__``; detection crashed on the first real page while the
        suite stayed green, because the fake used plain floats.
        """
        xyxy = (_ScalarLike(10.4), _ScalarLike(20.6), _ScalarLike(90.2), _ScalarLike(80.8))
        model = _model(Detection(xyxy, 0.9))  # type: ignore[arg-type]
        regions = YoloBubbleDetector(settings, model=model).detect(page_image, PAGE)
        assert [(r.box.x1, r.box.y1, r.box.x2, r.box.y2) for r in regions] == [(10, 21, 90, 81)]

    def test_segmentation_masks_become_polygons(self, settings: Settings, page_image: Path) -> None:
        """A segmentation result keeps its outline, not just its box.

        Regression: the masks were discarded, so erasure could only paint
        rectangles, wiping balloon borders and neighbouring artwork.
        """
        outline = ((20.4, 20.6), (90, 20), (90, 90), (20, 90))
        model = _model(Detection((10, 10, 100, 100), 0.9, outline))
        regions = YoloBubbleDetector(settings, model=model).detect(page_image, PAGE)
        assert regions[0].polygon == ((20, 21), (90, 20), (90, 90), (20, 90))

    def test_missing_masks_degrade_to_boxes(self, settings: Settings, page_image: Path) -> None:
        """A detection without an outline still works, with an empty polygon."""
        model = _model(Detection((10, 10, 100, 100), 0.9))
        regions = YoloBubbleDetector(settings, model=model).detect(page_image, PAGE)
        assert regions[0].polygon == ()

    def test_degenerate_mask_is_discarded(self, settings: Settings, page_image: Path) -> None:
        """An outline with too few points falls back to the box."""
        model = _model(Detection((10, 10, 100, 100), 0.9, ((20, 20), (90, 90))))
        regions = YoloBubbleDetector(settings, model=model).detect(page_image, PAGE)
        assert regions[0].polygon == ()


class TestMangaOcr:
    """OCR cropping and lazy engine loading."""

    def test_read_crops_and_strips(self, settings: Settings, page_image: Path) -> None:
        """The box is padded by 4px, cropped, and the text stripped."""
        seen: list[tuple[int, int]] = []

        def engine(image: Image.Image) -> str:
            seen.append(image.size)
            return "  こんにちは  "

        ocr = MangaOcr(settings, engine=engine)
        assert ocr.read(page_image, Box(40, 40, 160, 140)) == "こんにちは"
        assert seen == [(128, 108)]

    def test_read_clamps_padding_at_edges(self, settings: Settings, page_image: Path) -> None:
        """Padding never reaches outside the page."""
        ocr = MangaOcr(settings, engine=lambda _img: "あ")
        assert ocr.read(page_image, Box(0, 0, 20, 20)) == "あ"

    def test_lazy_engine_load(
        self, settings: Settings, page_image: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The engine is loaded from the configured model directory, once."""
        built: list[Path] = []

        def _load(model_dir: Path) -> object:
            built.append(model_dir)
            return lambda _image: "テスト"

        _fake_module(monkeypatch, "mangatl.adapters.manga_ocr_onnx", load_manga_ocr=_load)
        ocr = MangaOcr(settings)
        assert ocr.read(page_image, Box(10, 10, 60, 60)) == "テスト"
        assert ocr.read(page_image, Box(10, 10, 60, 60)) == "テスト"
        assert built == [settings.ocr_model]
