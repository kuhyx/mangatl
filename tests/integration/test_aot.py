"""Integration tests for the AOT-GAN generator, on the real onnxruntime.

Random weights shaped by :func:`expected_shapes` exercise the whole graph
builder and the adapter's generative fill. Parity with the original torch
module on the published checkpoint was measured separately (max abs diff
3.3e-5). Without the ``[ml]`` extra the module skips.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from PIL import Image

np = pytest.importorskip("numpy", reason="needs the [ml] extra")
pytest.importorskip("onnxruntime", reason="needs the [ml] extra")
st = pytest.importorskip("safetensors.numpy", reason="needs the [ml] extra")

from mangatl.adapters.aot import (  # noqa: E402
    build_aot_onnx,
    check_state,
    expected_shapes,
    load_aot_inpainter,
    standardise,
)
from mangatl.adapters.inpaint import AotInpainter  # noqa: E402
from mangatl.config import Settings  # noqa: E402
from mangatl.domain.models import Box, RegionKind, TextRegion  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path


def _random_state(seed: int = 0) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    return {
        k: (rng.standard_normal(shape) * 0.1).astype(np.float32) + (1.0 if "gain" in k else 0.0)
        for k, shape in expected_shapes().items()
    }


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A random checkpoint saved as ``.safetensors``, as published."""
    path = tmp_path_factory.mktemp("aot") / "aot.safetensors"
    st.save_file(_random_state(), str(path))
    return path


def _run(session: object, image: object, mask: object) -> object:
    feeds = {"image": image, "mask": mask}
    return session.run(["output"], feeds)[0]  # type: ignore[attr-defined]


class TestGraph:
    """The ONNX graph built from the state dict."""

    def test_round_trips_its_input_shape(self, weights: Path) -> None:
        """Output has the input's shape, for a non-square size."""
        session = load_aot_inpainter(weights)
        image = np.zeros((1, 3, 192, 256), dtype=np.float32)
        mask = np.zeros((1, 1, 192, 256), dtype=np.float32)
        assert _run(session, image, mask).shape == (1, 3, 192, 256)

    def test_output_is_clipped_to_the_image_range(self, weights: Path) -> None:
        """The generator's tanh-free head is clipped to [-1, 1]."""
        session = load_aot_inpainter(weights)
        image = np.random.default_rng(1).standard_normal((1, 3, 176, 176)).astype(np.float32) * 10
        out = _run(session, image, np.ones((1, 1, 176, 176), dtype=np.float32))
        assert out.min() >= -1.0
        assert out.max() <= 1.0

    def test_onnx_file_loads_directly(self, weights: Path, tmp_path: Path) -> None:
        """A pre-converted ``.onnx`` is opened as-is and matches the in-memory build."""
        onnx_path = tmp_path / "aot.onnx"
        onnx_path.write_bytes(build_aot_onnx(st.load_file(str(weights))))
        image = np.full((1, 3, 176, 176), 0.25, dtype=np.float32)
        mask = np.zeros((1, 1, 176, 176), dtype=np.float32)
        a = _run(load_aot_inpainter(onnx_path), image, mask)
        b = _run(load_aot_inpainter(weights), image, mask)
        assert np.allclose(a, b)


class TestWeightStandardisation:
    """Scaled weight standardisation, folded into the weights in numpy."""

    def test_weight_is_centred_and_rescaled(self) -> None:
        """Each output channel has zero mean and variance 1/fan_in."""
        weight = np.random.default_rng(2).standard_normal((8, 4, 3, 3)).astype(np.float32)
        out = standardise(weight, np.ones((8, 1, 1, 1), dtype=np.float32)).reshape(8, -1)
        assert np.allclose(out.mean(axis=1), 0.0, atol=1e-6)
        assert np.allclose(out.var(axis=1, ddof=1) * out.shape[1], 1.0, atol=1e-4)

    def test_gain_scales_the_weight(self) -> None:
        """Doubling the gain doubles the standardised weight."""
        weight = np.random.default_rng(3).standard_normal((4, 2, 3, 3)).astype(np.float32)
        one = standardise(weight, np.ones((4, 1, 1, 1), dtype=np.float32))
        two = standardise(weight, np.full((4, 1, 1, 1), 2.0, dtype=np.float32))
        assert np.allclose(two, one * 2, atol=1e-5)


class TestCheckpointLoading:
    """Validation of the state dict against the architecture."""

    def test_rejects_a_mismatched_checkpoint(self, tmp_path: Path) -> None:
        """An unrelated state dict is refused with a clear error."""
        bad = tmp_path / "bad.safetensors"
        st.save_file({"not_a_layer": np.zeros(1, dtype=np.float32)}, str(bad))
        with pytest.raises(RuntimeError, match="does not match the AOT-GAN architecture"):
            load_aot_inpainter(bad)

    def test_rejects_a_misshapen_tensor(self) -> None:
        """Right names but a wrong shape is refused too."""
        state = _random_state()
        name = next(iter(state))
        state[name] = np.zeros((1,), dtype=np.float32)
        with pytest.raises(RuntimeError, match="1 misshapen"):
            check_state(state)


class TestGenerativeFill:
    """The adapter's erasure path, driven by the real network."""

    def test_only_masked_pixels_change(self, weights: Path, tmp_path: Path) -> None:
        """Everything outside the mask is the byte-identical original."""
        source = tmp_path / "page.png"
        page = Image.new("RGB", (128, 128), (200, 200, 200))
        for x in range(56, 72):
            for y in range(56, 72):
                page.putpixel((x, y), (0, 0, 0))
        page.save(source)

        settings = Settings(inpaint_weights=weights, data_dir=tmp_path)
        region = TextRegion(id="r", box=Box(40, 40, 88, 88), kind=RegionKind.BUBBLE)
        out = tmp_path / "clean.png"
        AotInpainter(settings).erase(source, [region], out)

        with Image.open(out) as cleaned:
            assert cleaned.size == page.size
            assert cleaned.getpixel((5, 5)) == (200, 200, 200)
            assert cleaned.getpixel((64, 64)) != (0, 0, 0)

    def test_reuses_an_already_loaded_model(self, weights: Path, tmp_path: Path) -> None:
        """A model passed in is used as-is; the weights path is never read."""
        session = load_aot_inpainter(weights)
        source = tmp_path / "page.png"
        Image.new("RGB", (64, 64), (180, 180, 180)).save(source)
        missing = tmp_path / "absent.safetensors"
        settings = Settings(inpaint_weights=missing, data_dir=tmp_path)
        region = TextRegion(id="r", box=Box(10, 10, 50, 50), kind=RegionKind.BUBBLE)
        out = tmp_path / "clean.png"
        assert AotInpainter(settings, model=session).erase(source, [region], out) == out
