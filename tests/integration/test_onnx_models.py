"""Integration tests for the YOLOv8-seg and manga-ocr ONNX pipelines.

Tiny synthetic ONNX models, built with ``onnx.helper``, stand in for the real
checkpoints so the numpy pre/post-processing and beam search run end to end
on the real onnxruntime. Parity with ultralytics and manga-ocr on the real
checkpoints was measured separately. Without the ``[ml]`` extra this skips.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from PIL import Image

np = pytest.importorskip("numpy", reason="needs the [ml] extra")
onnx = pytest.importorskip("onnx", reason="needs the [ml] extra")
pytest.importorskip("onnxruntime", reason="needs the [ml] extra")
pytest.importorskip("cv2", reason="needs the [ml] extra")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from mangatl.adapters.manga_ocr_onnx import (  # noqa: E402
    IMAGE_SIZE,
    _resize_axis,
    load_manga_ocr,
    post_process,
    preprocess,
)
from mangatl.adapters.yolo_seg import letterbox, load_yolo_seg  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path


def _const_model(path: Path, inp: tuple[str, list[object]], outs: dict[str, object]) -> None:
    """Save a model whose outputs are constants (plus 0 * mean(input))."""
    name, shape = inp
    nodes = [
        helper.make_node("ReduceMean", [name], ["m"], keepdims=0),
        helper.make_node("Mul", ["m", "zero"], ["z"]),
    ]
    inits = [numpy_helper.from_array(np.zeros((), np.float32), "zero")]
    for out, value in outs.items():
        inits.append(numpy_helper.from_array(value.astype(np.float32), f"{out}_c"))
        nodes.append(helper.make_node("Add", [f"{out}_c", "z"], [out]))
    graph = helper.make_graph(
        nodes,
        "g",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info(o, TensorProto.FLOAT, None) for o in outs],
        inits,
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))


class TestYoloSeg:
    """Letterbox, NMS, masks and outlines."""

    def test_letterbox_pads_to_the_stride(self) -> None:
        """A 1200x1700 page becomes 480x640 with the padding split evenly."""
        image, gain_x, gain_y, left, top = letterbox(np.zeros((1700, 1200, 3), np.uint8))
        assert image.shape == (640, 480, 3)
        assert (left, top) == (14, 0)
        assert gain_y == pytest.approx(640 / 1700)
        assert gain_x == pytest.approx(452 / 1200)

    def test_detects_suppresses_and_traces(self, tmp_path: Path) -> None:
        """One box survives NMS and the threshold, with a traced outline."""
        preds = np.zeros((1, 37, 3), np.float32)
        # cx, cy, w, h, score; then 32 mask coefficients.
        preds[0, :5, 0] = (320, 320, 200, 100, 0.9)
        preds[0, :5, 1] = (322, 321, 200, 100, 0.8)  # overlaps the first: suppressed
        preds[0, :5, 2] = (100, 100, 50, 50, 0.1)  # below the confidence threshold
        preds[0, 5, :] = 1.0
        protos = np.full((1, 32, 160, 160), -1.0, np.float32)
        protos[0, 0, 70:90, 60:100] = 1.0  # page rows 280-359, columns 240-399
        model = tmp_path / "seg.onnx"
        _const_model(model, ("images", [1, 3, "h", "w"]), {"output0": preds, "output1": protos})
        page = tmp_path / "page.png"
        Image.new("RGB", (640, 640), "white").save(page)

        (det,) = load_yolo_seg(model)(page)
        assert det.xyxy == pytest.approx((220, 270, 420, 370))
        assert det.conf == pytest.approx(0.9)
        xs = [p[0] for p in det.polygon]
        ys = [p[1] for p in det.polygon]
        assert min(xs) == pytest.approx(240, abs=2)
        assert max(xs) == pytest.approx(399, abs=2)
        assert min(ys) == pytest.approx(280, abs=2)
        assert max(ys) == pytest.approx(359, abs=2)


VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "あ", "い", "A", "ｶﾞ", "…"]


def _ocr_dir(tmp_path: Path, table: object) -> Path:
    """An encoder of zeros and a decoder whose logits depend on the last token."""
    model_dir = tmp_path / "ocr"
    model_dir.mkdir()
    _const_model(
        model_dir / "encoder_model.onnx",
        ("pixel_values", [1, 3, 224, 224]),
        {"last_hidden_state": np.zeros((1, 197, 8))},
    )
    nodes = [
        helper.make_node("Gather", ["table", "input_ids"], ["g"]),
        helper.make_node("ReduceMean", ["encoder_hidden_states"], ["m"], keepdims=0),
        helper.make_node("Add", ["g", "m"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "dec",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "l"]),
            helper.make_tensor_value_info("encoder_hidden_states", TensorProto.FLOAT, None),
        ],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.asarray(table, np.float32), "table")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(model_dir / "decoder_model.onnx"))
    # The published vocab.txt has CRLF line endings.
    (model_dir / "vocab.txt").write_bytes("\r\n".join(VOCAB).encode() + b"\r\n")
    return model_dir


class TestMangaOcrOnnx:
    """Beam search and post-processing against a scripted decoder."""

    def test_follows_the_scripted_tokens_to_eos(self, tmp_path: Path) -> None:
        """[CLS] -> あ -> い -> A -> [SEP] decodes to full-width text."""
        table = np.full((len(VOCAB), len(VOCAB)), -10.0)
        for src, dst in ((2, 5), (5, 6), (6, 7), (7, 3)):
            table[src, dst] = 10.0
        engine = load_manga_ocr(_ocr_dir(tmp_path, table))
        assert engine(Image.new("RGB", (50, 80), "white")) == "あいＡ"

    def test_no_repeated_trigrams(self, tmp_path: Path) -> None:
        """A decoder that always wants あ must vary once a 3-gram would repeat."""
        table = np.full((len(VOCAB), len(VOCAB)), -10.0)
        table[:, 5] = 10.0  # always あ
        table[:, 6] = 5.0  # then い
        table[:, 3] = 4.0  # then stop
        engine = load_manga_ocr(_ocr_dir(tmp_path, table))
        text = engine(Image.new("RGB", (50, 80), "white"))
        assert text.startswith("ああい")
        seq = ["[CLS]", *text]  # the start token counts towards the n-grams
        grams = [tuple(seq[i : i + 3]) for i in range(len(seq) - 2)]
        assert len(grams) == len(set(grams))

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("あ い", "あい"),
            ("…", "．．．"),  # noqa: RUF001 -- full-width stops are the output
            ("・・", "．．"),  # noqa: RUF001 -- as above
            ("A1!", "Ａ１！"),  # noqa: RUF001 -- the full-width forms are the point
            ("ｶﾞｷﾞ", "ガギ"),
            ("ｱﾞ", "アﾞ"),
        ],
    )
    def test_post_process_matches_manga_ocr(self, raw: str, expected: str) -> None:
        """Whitespace, ellipses, dots, and jaconv.h2z(ascii, digit)."""
        assert post_process(raw) == expected


class TestPreprocess:
    """transformers 5's ViTImageProcessor resize: torchvision's, not Pillow's."""

    def test_resize_rounds_like_torch_not_pillow(self) -> None:
        """The int16 weights of torch round this row's 4th pixel to 103; Pillow gives 102."""
        row = np.array([[(i * 97 + 31) % 256 for i in range(15)]], dtype=np.uint8)
        assert _resize_axis(row, 11, 1).ravel().tolist() == [
            62, 179, 115, 103, 60, 153, 80, 191, 118, 96, 78,
        ]  # fmt: skip

    def test_upscale_and_identity(self) -> None:
        """Upscaling interpolates; a matching size passes through unchanged."""
        row = np.array([[0, 255]], dtype=np.uint8)
        assert _resize_axis(row, 4, 1).ravel().tolist() == [0, 64, 191, 255]
        assert _resize_axis(row, 2, 1) is row

    def test_pixel_values_are_grey_normalised_224(self) -> None:
        """Greyscale copied to three channels, scaled to [-1, 1]."""
        values = preprocess(Image.new("RGB", (30, 500), (255, 255, 255)))
        assert values.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
        assert values.dtype == np.float32
        assert np.allclose(values, 1.0)
