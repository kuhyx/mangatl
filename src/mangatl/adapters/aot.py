"""AOT-GAN inpainting generator, built as an ONNX graph and run on onnxruntime.

A port of the generator from ``zyddnys/manga-image-translator`` (GPL-3.0,
compatible with this project's AGPL-3.0-or-later), matching the checkpoint
published as ``mayocream/aot-inpainting`` (MIT). That checkpoint ships a raw
``model.safetensors`` state dict and no code, so the network has to exist here
for the weights to be usable at all.

The design is AOT-GAN (Zeng et al., "Aggregated Contextual Transformations for
High-Resolution Image Inpainting"): an encoder, ten aggregated-contextual-
transformation blocks that fuse four dilation rates, and a decoder. Every
encoder/decoder convolution is a *gated* convolution built on scaled weight
standardisation, so each carries a ``gain`` alongside its weight.

No torch: the state dict is read with ``safetensors.numpy``, the weight
standardisation is folded into the weights once in numpy, and the network is
emitted as an ONNX graph with ``onnx.helper`` and executed by onnxruntime's
CPU (MLAS) kernels. Everything heavy is imported lazily by the caller.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mangatl.adapters import cpu_session, require

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

# The published checkpoint's fixed hyper-parameters: the shapes it was trained with.
BASE_CHANNELS = 32
NUM_BLOCKS = 10
DILATION_RATES = (2, 4, 8, 16)
PAD_MULTIPLE = 8
WS_EPS = 1e-4
GATE_SCALE = 1.8
LAYER_NORM_SCALE = 5.0
# relu(x) * this keeps the variance stable in a normaliser-free net.
RELU_NF_GAIN = 1.7139588594436646
OPSET = 17
# (prefix, in, out, kernel, stride, transposed) for every gated layer, in order.
_B = BASE_CHANNELS
GATED_LAYERS = (
    ("head.0", 4, _B, 3, 1, False),
    ("head.2", _B, _B * 2, 4, 2, False),
    ("head.4", _B * 2, _B * 4, 4, 2, False),
    ("tail.0", _B * 4, _B * 4, 3, 1, False),
    ("tail.2", _B * 4, _B * 4, 3, 1, False),
    ("tail.4", _B * 4, _B * 2, 4, 2, True),
    ("tail.6", _B * 2, _B, 4, 2, True),
    ("tail.8", _B, 3, 3, 1, False),
)


def expected_shapes() -> dict[str, tuple[int, ...]]:
    """Return every tensor name the checkpoint must hold, with its shape."""
    shapes: dict[str, tuple[int, ...]] = {}
    for prefix, cin, cout, kernel, _stride, transposed in GATED_LAYERS:
        weight = (cin, cout, kernel, kernel) if transposed else (cout, cin, kernel, kernel)
        for branch in ("conv", "conv_gate"):
            shapes[f"{prefix}.{branch}.weight"] = weight
            shapes[f"{prefix}.{branch}.bias"] = (cout,)
            shapes[f"{prefix}.{branch}.gain"] = (weight[0], 1, 1, 1)
    dim = _B * 4
    for block in range(NUM_BLOCKS):
        for index in range(len(DILATION_RATES)):
            shapes[f"body_conv.{block}.block{index:02d}.1.weight"] = (
                dim // len(DILATION_RATES),
                dim,
                3,
                3,
            )
            shapes[f"body_conv.{block}.block{index:02d}.1.bias"] = (dim // len(DILATION_RATES),)
        for name in ("fuse", "gate"):
            shapes[f"body_conv.{block}.{name}.1.weight"] = (dim, dim, 3, 3)
            shapes[f"body_conv.{block}.{name}.1.bias"] = (dim,)
    return shapes


def standardise(weight: Any, gain: Any) -> Any:
    """Apply scaled weight standardisation, as the checkpoint's convs do at runtime.

    Each leading-dim slice is centred and scaled by ``1/sqrt(var * fan_in)``
    (unbiased variance, as ``torch.var_mean``), then multiplied by ``gain``.
    For a transposed conv the leading dim is the *input* channel, matching
    the ``gain`` shape the checkpoint carries.
    """
    np = require("numpy")
    flat = weight.reshape(weight.shape[0], -1).astype(np.float32)
    mean = flat.mean(axis=1, keepdims=True)
    var = flat.var(axis=1, ddof=1, keepdims=True)
    scale = 1.0 / np.sqrt(np.maximum(var * flat.shape[1], WS_EPS)) * gain.reshape(-1, 1)
    return (flat * scale - mean * scale).reshape(weight.shape).astype(np.float32)


def check_state(state: Mapping[str, Any]) -> None:
    """Raise if ``state`` does not match the architecture exactly.

    Raises:
        RuntimeError: On a missing, unexpected or wrongly-shaped tensor.
    """
    expected = expected_shapes()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    misshapen = sorted(
        k for k in set(expected) & set(state) if tuple(state[k].shape) != expected[k]
    )
    if missing or unexpected or misshapen:
        msg = (
            f"checkpoint does not match the AOT-GAN architecture: {len(missing)} missing, "
            f"{len(unexpected)} unexpected, {len(misshapen)} misshapen tensors (first missing: "
            f"{missing[:3]}, first unexpected: {unexpected[:3]}, first misshapen: {misshapen[:3]})"
        )
        raise RuntimeError(msg)


class _Graph:
    """Accumulates ONNX nodes and initialisers with unique names."""

    def __init__(self) -> None:
        self.onnx = require("onnx", extra="ml")
        self.np = require("numpy")
        self.nodes: list[Any] = []
        self.inits: list[Any] = []
        self._count = 0

    def name(self, hint: str) -> str:
        self._count += 1
        return f"{hint}_{self._count}"

    def const(self, value: Any, hint: str = "c") -> str:
        name = self.name(hint)
        array = self.np.asarray(value)
        array = array.astype(self.np.int64 if array.dtype.kind == "i" else self.np.float32)
        self.inits.append(self.onnx.numpy_helper.from_array(array, name))
        return name

    def op(self, op_type: str, *inputs: str, **attrs: Any) -> str:
        out = self.name(op_type.lower())
        self.nodes.append(self.onnx.helper.make_node(op_type, list(inputs), [out], **attrs))
        return out

    def reflect(self, x: str, pad: int) -> str:
        return self.op("Pad", x, self.const([0, 0, pad, pad, 0, 0, pad, pad]), mode="reflect")

    def scale(self, x: str, factor: float) -> str:
        return self.op("Mul", x, self.const(factor))


def _gated(g: _Graph, state: Mapping[str, Any], layer: tuple[Any, ...], x: str) -> str:
    """Emit one gated (transposed) conv: ``conv(x) * sigmoid(gate(x)) * 1.8``."""
    prefix, _cin, _cout, kernel, stride, transposed = layer
    outs = []
    if not transposed:
        x = g.reflect(x, (kernel - 1) // 2)
    for branch in ("conv", "conv_gate"):
        w = g.const(
            standardise(state[f"{prefix}.{branch}.weight"], state[f"{prefix}.{branch}.gain"])
        )
        b = g.const(state[f"{prefix}.{branch}.bias"])
        if transposed:
            pad = (kernel - 1) // 2
            outs.append(g.op("ConvTranspose", x, w, b, strides=[stride] * 2, pads=[pad] * 4))
        else:
            outs.append(g.op("Conv", x, w, b, strides=[stride] * 2))
    return g.scale(g.op("Mul", outs[0], g.op("Sigmoid", outs[1])), GATE_SCALE)


def _relu_nf(g: _Graph, x: str) -> str:
    return g.scale(g.op("Relu", x), RELU_NF_GAIN)


def _conv(g: _Graph, state: Mapping[str, Any], prefix: str, x: str, dilation: int) -> str:
    w, b = g.const(state[f"{prefix}.weight"]), g.const(state[f"{prefix}.bias"])
    return g.op("Conv", g.reflect(x, dilation), w, b, dilations=[dilation] * 2)


def _spatial_norm(g: _Graph, x: str) -> str:
    """``5 * (2 * (x - mean) / std - 1)`` per channel, std unbiased (``torch.std``)."""
    mean = g.op("ReduceMean", x, axes=[2, 3], keepdims=1)
    centred = g.op("Sub", x, mean)
    biased = g.op("ReduceMean", g.op("Mul", centred, centred), axes=[2, 3], keepdims=1)
    hw = g.op("Slice", g.op("Shape", x), g.const([2]), g.const([4]))
    count = g.op("Cast", g.op("ReduceProd", hw, keepdims=0), to=1)
    unbias = g.op("Div", count, g.op("Sub", count, g.const(1.0)))
    std = g.op("Add", g.op("Sqrt", g.op("Mul", biased, unbias)), g.const(1e-9))
    normed = g.op("Sub", g.scale(g.op("Div", centred, std), 2.0), g.const(1.0))
    return g.scale(normed, LAYER_NORM_SCALE)


def _aot_block(g: _Graph, state: Mapping[str, Any], block: int, x: str) -> str:
    prefix = f"body_conv.{block}"
    branches = [
        g.op("Relu", _conv(g, state, f"{prefix}.block{index:02d}.1", x, rate))
        for index, rate in enumerate(DILATION_RATES)
    ]
    fused = _conv(g, state, f"{prefix}.fuse.1", g.op("Concat", *branches, axis=1), 1)
    mask = g.op("Sigmoid", _spatial_norm(g, _conv(g, state, f"{prefix}.gate.1", x, 1)))
    keep = g.op("Mul", x, g.op("Sub", g.const(1.0), mask))
    return g.op("Add", keep, g.op("Mul", fused, mask))


def build_aot_onnx(state: Mapping[str, Any]) -> bytes:
    """Emit the generator as a serialised ONNX model.

    Args:
        state: The checkpoint's state dict as numpy arrays.

    Returns:
        A model taking ``image`` ``(N, 3, H, W)`` in ``[-1, 1]`` (holes already
        zeroed) and ``mask`` ``(N, 1, H, W)`` in ``{0, 1}``, returning
        ``output`` clipped to ``[-1, 1]``.
    """
    check_state(state)
    g = _Graph()
    x = g.op("Concat", "mask", "image", axis=1)
    for index, layer in enumerate(GATED_LAYERS[:3]):
        x = _gated(g, state, layer, x)
        x = _relu_nf(g, x) if index < 2 else x  # noqa: PLR2004 -- no activation after head.4
    for block in range(NUM_BLOCKS):
        x = _aot_block(g, state, block, x)
    for layer in GATED_LAYERS[3:7]:
        x = _relu_nf(g, _gated(g, state, layer, x))
    x = _gated(g, state, GATED_LAYERS[7], x)
    g.nodes.append(g.onnx.helper.make_node("Clip", [x, g.const(-1.0), g.const(1.0)], ["output"]))
    helper, tp = g.onnx.helper, g.onnx.TensorProto
    graph = helper.make_graph(
        g.nodes,
        "aot_generator",
        [
            helper.make_tensor_value_info("image", tp.FLOAT, ["N", 3, "H", "W"]),
            helper.make_tensor_value_info("mask", tp.FLOAT, ["N", 1, "H", "W"]),
        ],
        [helper.make_tensor_value_info("output", tp.FLOAT, ["N", 3, "H", "W"])],
        initializer=g.inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = 8
    g.onnx.checker.check_model(model)
    return bytes(model.SerializeToString())


def load_aot_inpainter(weights: Path) -> Any:
    """Load the generator as an onnxruntime session.

    Args:
        weights: A ``.safetensors`` state dict (converted in memory) or an
            already-converted ``.onnx`` model.

    Returns:
        An ``onnxruntime.InferenceSession`` on the CPU provider.

    Raises:
        RuntimeError: If the checkpoint does not match the architecture.
    """
    if weights.suffix == ".onnx":
        return cpu_session(str(weights))
    state = require("safetensors.numpy", extra="ml").load_file(str(weights))
    return cpu_session(build_aot_onnx(state))
