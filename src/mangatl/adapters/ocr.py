"""Japanese OCR via manga-ocr, run on onnxruntime.

The numpy beam search lives in :mod:`mangatl.adapters.manga_ocr_onnx`,
imported only when a region is first read, so this module (and the unit
tests) need none of the ``[ml]`` extra.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mangatl.adapters import require
from mangatl.domain.models import Box

if TYPE_CHECKING:
    from pathlib import Path

    from mangatl.config import Settings


class MangaOcr:
    """Japanese manga OCR via ``kha-white/manga-ocr-base`` (ONNX export).

    Purpose-built for the job: it handles vertical text, furigana, text over
    artwork and decorative fonts, and reads multi-line regions in a single
    forward pass. It is ~444 MB and Apache-2.0, so it is both small and
    genuinely redistributable.
    """

    def __init__(self, settings: Settings, engine: Any | None = None) -> None:
        """Build the OCR adapter.

        Args:
            settings: Runtime configuration.
            engine: Optional pre-loaded engine, mainly for tests: a callable
                taking an RGB ``PIL.Image`` and returning the text.
        """
        self._settings = settings
        self._engine = engine

    def _ensure_engine(self) -> Any:
        """Load the OCR model on first use."""
        if self._engine is None:
            require("onnxruntime")  # name the real gap first, not numpy
            from mangatl.adapters.manga_ocr_onnx import load_manga_ocr

            self._engine = load_manga_ocr(self._settings.ocr_model)
        return self._engine

    def read(self, image_path: Path, box: Box) -> str:
        """Recognise the text inside ``box``.

        Args:
            image_path: Page image.
            box: Crop rectangle. Padded slightly, because manga-ocr is more
                accurate with a little margin around the glyphs.

        Returns:
            The recognised string, stripped.
        """
        from PIL import Image

        engine = self._ensure_engine()
        with Image.open(image_path) as img:
            padded = box.pad(4, bounds=Box(0, 0, img.width, img.height))
            crop = img.convert("RGB").crop((padded.x1, padded.y1, padded.x2, padded.y2))
        return str(engine(crop)).strip()
