"""Tests for ``scripts/fetch_models.py``.

Held to the same 100% branch bar as the package. ``huggingface_hub`` is not
installed in CI, so every test injects a fake into ``sys.modules`` in the same
style :mod:`tests.test_adapters` uses for the ML adapters.
"""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING

import fetch_models
import pytest

if TYPE_CHECKING:
    from pathlib import Path


class FakeHub:
    """A stand-in for ``huggingface_hub`` that records what was requested."""

    def __init__(self, cache: Path) -> None:
        """Build the fixture."""
        self.calls: list[tuple[str, ...]] = []
        self.revisions: list[str | None] = []
        self._cache = cache

    def hf_hub_download(self, repo: str, filename: str, revision: str | None = None) -> str:
        """Pretend to fetch one file, returning a real path on disk."""
        self.calls.append(("download", repo, filename))
        self.revisions.append(revision)
        blob = self._cache / filename
        blob.write_bytes(b"weights")
        return str(blob)

    def snapshot_download(self, repo: str) -> str:
        """Pretend to fetch a whole repo."""
        self.calls.append(("snapshot", repo))
        return str(self._cache)

    def as_module(self) -> types.ModuleType:
        """Expose the fake with a module's shape, for ``sys.modules``."""
        module = types.ModuleType("huggingface_hub")
        module.hf_hub_download = self.hf_hub_download  # type: ignore[attr-defined]
        module.snapshot_download = self.snapshot_download  # type: ignore[attr-defined]
        return module


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeHub:
    """Install a fake ``huggingface_hub`` and return it.

    Args:
        monkeypatch: Pytest patcher.
        tmp_path: Temporary directory backing the fake downloads.

    Returns:
        The fake, with ``calls`` recording what was requested.
    """
    cache = tmp_path / "cached"
    cache.mkdir()
    fake = FakeHub(cache)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake.as_module())
    return fake


OCR_CALLS = [
    ("download", "mayocream/manga-ocr-onnx", "encoder_model.onnx"),
    ("download", "mayocream/manga-ocr-onnx", "decoder_model.onnx"),
    ("download", "mayocream/manga-ocr-onnx", "vocab.txt"),
]


class TestFetchOcr:
    """The manga-ocr ONNX export."""

    def test_places_the_three_files(self, hub: FakeHub, tmp_path: Path) -> None:
        """Encoder, decoder and vocab land in ``manga-ocr/``, at the pinned commit."""
        fetch_models.fetch_ocr(tmp_path / "models")
        assert hub.calls == OCR_CALLS
        assert hub.revisions == [fetch_models.OCR_REVISION] * 3
        assert (tmp_path / "models" / "manga-ocr" / "vocab.txt").read_bytes() == b"weights"

    def test_is_idempotent(self, hub: FakeHub, tmp_path: Path) -> None:
        """Files already present are not downloaded again."""
        fetch_models.fetch_ocr(tmp_path / "models")
        fetch_models.fetch_ocr(tmp_path / "models")
        assert hub.calls == OCR_CALLS


class TestFetchDetector:
    """The bubble-segmentation weights."""

    def test_downloads_and_places_the_file(self, hub: FakeHub, tmp_path: Path) -> None:
        """The pinned ONNX export lands at ``bubble-seg.onnx``."""
        models = tmp_path / "models"
        models.mkdir()
        fetch_models.fetch_detector(models)
        assert (models / "bubble-seg.onnx").read_bytes() == b"weights"
        assert hub.calls == [
            ("download", "kitsumed/yolov8m_seg-speech-bubble", "model_dynamic.onnx")
        ]
        assert hub.revisions == [fetch_models.DETECTOR_REVISION]

    def test_is_idempotent(self, hub: FakeHub, tmp_path: Path) -> None:
        """An existing checkpoint is left alone and nothing is downloaded."""
        models = tmp_path / "models"
        models.mkdir()
        (models / "bubble-seg.onnx").write_bytes(b"already here")
        fetch_models.fetch_detector(models)
        assert (models / "bubble-seg.onnx").read_bytes() == b"already here"
        assert hub.calls == []


class TestFetchInpainter:
    """The AOT-GAN inpainting weights."""

    def test_downloads_and_places_the_file(self, hub: FakeHub, tmp_path: Path) -> None:
        """The checkpoint lands under the name the config expects."""
        models = tmp_path / "models"
        models.mkdir()
        fetch_models.fetch_inpainter(models)
        assert (models / "aot-inpainting.safetensors").read_bytes() == b"weights"
        assert hub.calls == [("download", "mayocream/aot-inpainting", "model.safetensors")]

    def test_is_idempotent(self, hub: FakeHub, tmp_path: Path) -> None:
        """Existing weights are not re-downloaded."""
        models = tmp_path / "models"
        models.mkdir()
        (models / "aot-inpainting.safetensors").write_bytes(b"already here")
        fetch_models.fetch_inpainter(models)
        assert hub.calls == []


class TestFetchGguf:
    """The GGUF translation checkpoint."""

    def test_downloads_and_places_the_file(self, hub: FakeHub, tmp_path: Path) -> None:
        """The GGUF lands under its own name."""
        models = tmp_path / "models"
        models.mkdir()
        fetch_models.fetch_gguf(models, "Qwen/Qwen3-14B-GGUF", "Q5.gguf")
        assert (models / "Q5.gguf").read_bytes() == b"weights"
        assert hub.calls == [("download", "Qwen/Qwen3-14B-GGUF", "Q5.gguf")]

    def test_is_idempotent(self, hub: FakeHub, tmp_path: Path) -> None:
        """An existing GGUF is not re-downloaded."""
        models = tmp_path / "models"
        models.mkdir()
        (models / "Q5.gguf").write_bytes(b"already here")
        fetch_models.fetch_gguf(models, "Qwen/Qwen3-14B-GGUF", "Q5.gguf")
        assert hub.calls == []


class TestMain:
    """Argument dispatch."""

    def test_ocr_subcommand(self, hub: FakeHub, tmp_path: Path) -> None:
        """``ocr`` fetches the ONNX export into the models directory."""
        assert fetch_models.main(["ocr", str(tmp_path)]) == 0
        assert hub.calls == OCR_CALLS

    def test_detector_subcommand(self, hub: FakeHub, tmp_path: Path) -> None:
        """``detector`` writes the checkpoint."""
        assert fetch_models.main(["detector", str(tmp_path)]) == 0
        assert (tmp_path / "bubble-seg.onnx").exists()
        assert hub.calls == [
            ("download", "kitsumed/yolov8m_seg-speech-bubble", "model_dynamic.onnx")
        ]

    def test_gguf_subcommand(self, hub: FakeHub, tmp_path: Path) -> None:
        """``gguf`` writes the named file."""
        assert fetch_models.main(["gguf", str(tmp_path), "repo/id", "m.gguf"]) == 0
        assert (tmp_path / "m.gguf").exists()
        assert hub.calls == [("download", "repo/id", "m.gguf")]

    def test_inpainter_subcommand(self, hub: FakeHub, tmp_path: Path) -> None:
        """``inpainter`` writes the AOT weights."""
        assert fetch_models.main(["inpainter", str(tmp_path)]) == 0
        assert (tmp_path / "aot-inpainting.safetensors").exists()
        assert hub.calls == [("download", "mayocream/aot-inpainting", "model.safetensors")]

    def test_requires_a_subcommand(self) -> None:
        """No subcommand is a usage error, not a traceback."""
        with pytest.raises(SystemExit):
            fetch_models.main([])
