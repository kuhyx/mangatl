"""Tests for the AOT inpainter adapter: routing, masks and flat fill.

The generator itself runs on onnxruntime and is covered against the real
library in ``tests/integration/test_aot.py``; nothing here needs numpy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PIL import Image, ImageDraw

from mangatl.adapters.inpaint import (
    INPAINT_MAX_SIDE,
    INPAINT_MIN_SIDE,
    INPAINT_PAD_MULTIPLE,
    AotInpainter,
    _fit_for_inpaint,
)
from mangatl.domain.models import Box, RegionKind, TextRegion

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from mangatl.config import Settings


def _region(box: Box, polygon: tuple[tuple[int, int], ...] = ()) -> TextRegion:
    """Build a minimal region for the erasure tests.

    Args:
        box: Bounding box.
        polygon: Optional balloon outline.

    Returns:
        A translatable region.
    """
    return TextRegion(id="r000", box=box, kind=RegionKind.BUBBLE, polygon=polygon)


class TestAotInpainter:
    """Text erasure with and without weights present."""

    def test_flat_fill_when_no_weights(
        self,
        settings: Settings,
        page_image: Path,
        tmp_path: Path,
    ) -> None:
        """Flat fill when no weights."""
        out = tmp_path / "clean.png"
        AotInpainter(settings).erase(page_image, [_region(Box(40, 40, 160, 140))], out)
        with Image.open(out) as img:
            assert img.getpixel((100, 100)) == (20, 20, 20)

    def test_polygon_fill_spares_the_corners(
        self,
        settings: Settings,
        tmp_path: Path,
    ) -> None:
        """A masked region fills its outline, not its bounding box.

        Regression: the detector discarded the segmentation masks, so erasure
        painted the whole rectangle — wiping the balloon border and any
        artwork that merely shared the box. Here the corner pixel must survive
        while the centre is erased.
        """
        # Grey artwork everywhere; only the diamond-shaped "balloon" is white.
        # A box-shaped fill would sample white and paint the whole rectangle,
        # destroying the grey at the corners.
        source = tmp_path / "page.png"
        img = Image.new("RGB", (100, 100), (128, 128, 128))
        for x in range(20, 80):
            for y in range(20, 80):
                # A wide diamond: white dominates its own bounding box, as a
                # real balloon interior does, with grey artwork at the corners.
                if abs(x - 50) * 3 + abs(y - 50) * 3 <= 100:
                    img.putpixel((x, y), (255, 255, 255))
        img.save(source)

        diamond = ((50, 21), (79, 50), (50, 79), (21, 50))
        region = _region(Box(20, 20, 80, 80), polygon=diamond)
        out = tmp_path / "clean.png"
        AotInpainter(settings).erase(source, [region], out)

        with Image.open(out) as cleaned:
            assert cleaned.getpixel((50, 50)) == (255, 255, 255)
            # Outside the diamond but inside the bounding box: still artwork.
            assert cleaned.getpixel((23, 23)) == (128, 128, 128)

    def test_fill_ignores_text_and_uses_the_background(
        self,
        settings: Settings,
        tmp_path: Path,
    ) -> None:
        """The fill is the balloon's background, not whatever a probe landed on.

        Regression: the colour was sampled from the single centre pixel. When
        that pixel fell on a glyph stroke the whole balloon was flooded with
        ink — a solid black bubble in the rendered page.
        """
        source = tmp_path / "page.png"
        img = Image.new("RGB", (60, 60), (255, 255, 255))
        # A black glyph sitting exactly under the centre probe.
        for x in range(25, 36):
            for y in range(25, 36):
                img.putpixel((x, y), (0, 0, 0))
        img.save(source)

        out = tmp_path / "clean.png"
        AotInpainter(settings).erase(source, [_region(Box(10, 10, 50, 50))], out)
        with Image.open(out) as cleaned:
            assert cleaned.getpixel((30, 30)) == (255, 255, 255)

    def test_smallest_possible_region(
        self,
        settings: Settings,
        page_image: Path,
        tmp_path: Path,
    ) -> None:
        """A 1x1 region is the smallest ``Box`` allows and must still work."""
        out = tmp_path / "clean.png"
        assert AotInpainter(settings).erase(page_image, [_region(Box(5, 5, 6, 6))], out) == out

    def test_flat_fill_with_no_boxes(
        self,
        settings: Settings,
        page_image: Path,
        tmp_path: Path,
    ) -> None:
        """Flat fill with no boxes."""
        out = tmp_path / "clean.png"
        assert AotInpainter(settings).erase(page_image, [], out) == out

    def test_loads_weights_once_then_generates_each_page(
        self,
        settings: Settings,
        page_image: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With weights on disk the generator is loaded lazily, exactly once.

        The network itself needs onnxruntime and is covered against the real
        library in ``tests/integration``; here only the routing is under test,
        so the loader and the generative fill are replaced.
        """
        settings.inpaint_weights.parent.mkdir(parents=True, exist_ok=True)
        settings.inpaint_weights.write_bytes(b"")
        loaded: list[Path] = []
        filled: list[Path] = []

        def _load(weights: Path) -> object:
            loaded.append(weights)
            return object()

        def _fill(self: AotInpainter, image_path: Path, regions: object, out_path: Path) -> Path:
            del self, image_path, regions
            filled.append(out_path)
            return out_path

        monkeypatch.setattr("mangatl.adapters.aot.load_aot_inpainter", _load)
        monkeypatch.setattr(AotInpainter, "_generative_fill", _fill)

        inpainter = AotInpainter(settings)
        region = _region(Box(40, 40, 160, 140))
        first = tmp_path / "first.png"
        second = tmp_path / "second.png"
        assert inpainter.erase(page_image, [region], first) == first
        assert inpainter.erase(page_image, [region], second) == second

        assert loaded == [settings.inpaint_weights]
        assert filled == [first, second]

    def test_mask_covers_glyphs_not_the_whole_balloon(
        self,
        settings: Settings,
    ) -> None:
        """The generative mask selects ink, not the region.

        Regression: masking the whole balloon asked the network to hallucinate
        an entire balloon rather than erase lettering, which measured worse
        than a flat fill. Only dark pixels inside the region may be masked.
        """
        page = Image.new("RGB", (60, 60), (255, 255, 255))
        for x in range(25, 36):
            for y in range(25, 36):
                page.putpixel((x, y), (0, 0, 0))
        region = _region(Box(10, 10, 50, 50))
        mask = AotInpainter(settings)._mask_image(page, [region], page.size)
        assert mask.getpixel((30, 30)) == 255
        # Inside the region but not ink: must be left for the original page.
        assert mask.getpixel((14, 14)) == 0

    def test_mask_spares_the_balloon_outline(
        self,
        settings: Settings,
    ) -> None:
        """The outline is ink too, and must not be erased with the lettering.

        Regression: masking every dark pixel inside the balloon polygon took
        the balloon's own border with it, which measured worse than a flat
        fill. The polygon is inset before the ink is selected.
        """
        page = Image.new("RGB", (400, 400), (255, 255, 255))
        draw = ImageDraw.Draw(page)
        outline = ((200, 60), (340, 200), (200, 340), (60, 200))
        draw.polygon(outline, outline=(0, 0, 0), width=6)
        draw.rectangle((170, 170, 230, 230), fill=(0, 0, 0))

        region = _region(Box(60, 60, 341, 341), polygon=outline)
        mask = AotInpainter(settings)._mask_image(page, [region], page.size)
        # Lettering is masked...
        assert mask.getpixel((200, 200)) == 255
        # ...but the balloon's own border is not.
        assert mask.getpixel((200, 62)) == 0

    def test_mask_falls_back_to_the_box_without_a_polygon(
        self,
        settings: Settings,
    ) -> None:
        """A region with no outline still masks the ink inside its box."""
        page = Image.new("RGB", (40, 40), (255, 255, 255))
        page.putpixel((20, 20), (0, 0, 0))
        mask = AotInpainter(settings)._mask_image(page, [_region(Box(5, 5, 35, 35))], page.size)
        assert mask.getpixel((20, 20)) == 255


class TestFitForInpaint:
    """Sizing an image for the generator."""

    def test_shrinks_an_oversized_page(self) -> None:
        """A page longer than the working size is scaled down."""
        fitted = _fit_for_inpaint(Image.new("RGB", (2048, 1024)))
        assert max(fitted.size) == INPAINT_MAX_SIDE
        assert fitted.size == (1024, 512)

    def test_rounds_down_to_a_multiple_of_eight(self) -> None:
        """The three stride-2 stages need both sides divisible by 8."""
        fitted = _fit_for_inpaint(Image.new("RGB", (1001, 667)))
        assert fitted.size[0] % INPAINT_PAD_MULTIPLE == 0
        assert fitted.size[1] % INPAINT_PAD_MULTIPLE == 0

    def test_leaves_an_already_valid_size_alone(self) -> None:
        """No resample when the size already fits: resizing costs sharpness."""
        image = Image.new("RGB", (640, 320))
        assert _fit_for_inpaint(image) is image

    def test_scales_a_tiny_crop_up(self) -> None:
        """Below the minimum the widest dilation exceeds the feature map.

        Regression: a small page raised ``Padding size should be less than the
        corresponding input dimension`` instead of being erased.
        """
        fitted = _fit_for_inpaint(Image.new("RGB", (32, 32)))
        assert min(fitted.size) >= INPAINT_MIN_SIDE
