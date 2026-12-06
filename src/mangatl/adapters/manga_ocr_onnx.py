"""manga-ocr on onnxruntime, with numpy beam search.

Replaces the ``manga-ocr`` package (and with it torch and transformers) by
running ``mayocream/manga-ocr-onnx`` (Apache-2.0), an optimum export of
``kha-white/manga-ocr-base``: a ViT encoder and a BERT decoder without a KV
cache. Everything else is reproduced here so the output matches
``manga_ocr.MangaOcr`` on transformers 5.23:

* preprocessing: greyscale, torchvision's antialiased bilinear resize to 224x224,
  ``(x / 255 - 0.5) / 0.5``;
* decoding: ``generate()``'s beam search with the checkpoint's generation
  config (4 beams, no repeated 3-grams, length penalty 2.0, early stopping,
  max length 300);
* post-processing: manga-ocr's ``post_process``, including ``jaconv.h2z``.

This module imports numpy at the top, so it is itself imported lazily.
"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, Any

from mangatl.adapters import cpu_session, require

np = require("numpy")

if TYPE_CHECKING:
    from pathlib import Path

IMAGE_SIZE = 224
NUM_BEAMS = 4
START_ID = 2
EOS_ID = 3
PAD_ID = 0
# [PAD] [UNK] [CLS] [SEP] [MASK]: dropped by decode(skip_special_tokens=True).
SPECIAL_IDS = frozenset(range(5))
NO_REPEAT_NGRAM = 3
LENGTH_PENALTY = 2.0
MAX_LENGTH = 300
# torch's int16 weights never use more than Pillow's 22 fractional bits.
MAX_WEIGHT_BITS = 22
NEG_INF = -1.0e9
ENCODER_FILE = "encoder_model.onnx"
DECODER_FILE = "decoder_model.onnx"
VOCAB_FILE = "vocab.txt"

# jaconv.h2z(kana=True): the voiced pairs it composes, then single characters
# (the stand-alone voicing marks it leaves alone).
_HALF_KANA = re.compile("[ｳｶ-ﾄﾊ-ﾎ]ﾞ|[ﾊ-ﾎ]ﾟ|[｡-ﾝ]")
_ASCII_TO_FULL = {c: c + 0xFEE0 for c in range(0x21, 0x7F)} | {0x20: 0x3000}


def post_process(text: str) -> str:
    """manga-ocr's ``post_process``, with ``jaconv.h2z(ascii, digit)`` inlined."""
    text = "".join(text.split())
    text = text.replace("…", "...")
    text = re.sub("[・.]{2,}", lambda m: (m.end() - m.start()) * ".", text)
    text = _HALF_KANA.sub(lambda m: unicodedata.normalize("NFKC", m.group()), text)
    return text.translate(_ASCII_TO_FULL)


def _aa_weights(in_size: int, out_size: int) -> tuple[Any, int]:
    """Fixed-point weights of torch's uint8 antialiased bilinear resize.

    Same filter and taps as Pillow, but torch scales the weights to int16 with
    a precision chosen from the largest weight (Pillow always uses 22 bits),
    which changes the rounding of about one pixel in ten by one level.
    """
    scale = in_size / out_size
    support = max(scale, 1.0)
    inv = 1.0 / scale if scale >= 1.0 else 1.0
    weights = np.zeros((out_size, in_size))
    for i in range(out_size):
        center = scale * (i + 0.5)
        lo = max(int(center - support + 0.5), 0)
        hi = min(int(center + support + 0.5), in_size)
        taps = np.maximum(1.0 - np.abs((np.arange(lo, hi) - center + 0.5) * inv), 0.0)
        if taps.sum() != 0.0:
            weights[i, lo:hi] = taps / taps.sum()
    precision = 0
    while (
        precision < MAX_WEIGHT_BITS and int(0.5 + weights.max() * (1 << (precision + 1))) < 1 << 15
    ):
        precision += 1
    scaled = weights * (1 << precision)
    return np.trunc(scaled + np.where(scaled < 0, -0.5, 0.5)).astype(np.int64), precision


def _resize_axis(pixels: Any, out_size: int, axis: int) -> Any:
    in_size = pixels.shape[axis]
    if in_size == out_size:
        return pixels
    weights, precision = _aa_weights(in_size, out_size)
    moved = np.moveaxis(pixels.astype(np.int64), axis, 0)
    acc = np.tensordot(weights, moved, axes=1) + (1 << (precision - 1))
    return np.moveaxis(np.clip(acc >> precision, 0, 255), 0, axis).astype(np.uint8)


def preprocess(image: Any) -> Any:
    """A PIL image to ``pixel_values`` (1, 3, 224, 224), as ViTImageProcessor.

    transformers 5 resizes with torchvision (``antialias=True`` on uint8), so
    the resize is that kernel, horizontal pass first, not Pillow's.
    """
    grey = np.asarray(image.convert("L"), dtype=np.uint8)
    grey = _resize_axis(_resize_axis(grey, IMAGE_SIZE, 1), IMAGE_SIZE, 0)
    pixels = grey.astype(np.float32) * np.float32(1 / 255)
    plane = (pixels - np.float32(0.5)) / np.float32(0.5)
    return np.repeat(plane[None, None], 3, axis=1)


def _log_softmax(logits: Any) -> Any:
    shifted = logits - logits.max(-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))


def _ban_repeats(seqs: Any, log_probs: Any) -> None:
    """NoRepeatNGramLogitsProcessor: forbid completing a 3-gram seen before."""
    n = NO_REPEAT_NGRAM
    cur_len = seqs.shape[1]
    if cur_len + 1 < n:
        return
    for row, seq in enumerate(seqs.tolist()):
        prefix = tuple(seq[cur_len - n + 1 :])
        for start in range(cur_len - n + 1):
            if tuple(seq[start : start + n - 1]) == prefix:
                log_probs[row, seq[start + n - 1]] = -np.inf


def _topk(values: Any, k: int) -> Any:
    """Indices of the k largest values, largest first."""
    part = np.argpartition(-values, k - 1)[:k]
    return part[np.argsort(-values[part], kind="stable")]


def beam_search(decoder: Any, hidden: Any) -> list[int]:
    """Transformers' ``_beam_search`` for one image, early_stopping=True.

    Args:
        decoder: Callable ``(input_ids, encoder_hidden_states) -> logits``.
        hidden: Encoder output, (1, seq, dim).

    Returns:
        The best hypothesis, start token included.
    """
    keep = 2 * NUM_BEAMS  # max(2, 1 + n_eos) * num_beams
    hidden = np.repeat(hidden, NUM_BEAMS, axis=0)
    running = np.full((NUM_BEAMS, 1), START_ID, dtype=np.int64)
    running_scores = np.array([0.0] + [NEG_INF] * (NUM_BEAMS - 1), dtype=np.float32)
    finished: list[tuple[float, list[int]]] = []
    while True:
        cur_len = running.shape[1]
        logits = decoder(running, hidden)[:, -1, :].astype(np.float32)
        log_probs = _log_softmax(logits)
        _ban_repeats(running, log_probs)
        vocab = log_probs.shape[1]
        flat = (log_probs + running_scores[:, None]).reshape(-1)
        top = _topk(flat, keep)
        top_scores, beams, tokens = flat[top], top // vocab, top % vocab
        seqs = np.concatenate([running[beams], tokens[:, None]], axis=1)
        stops = (tokens == EOS_ID) | (cur_len + 1 >= MAX_LENGTH)
        # Running beams: the best candidates that did not stop.
        alive_scores = (top_scores + stops * np.float32(NEG_INF)).astype(np.float32)
        alive = _topk(alive_scores, NUM_BEAMS)
        # Finished: stopping candidates ranked in the top num_beams, scored
        # by length (generated tokens, eos included) ** length_penalty.
        if len(finished) < NUM_BEAMS:
            norm = top_scores / float(cur_len) ** LENGTH_PENALTY
            finished.extend(
                (float(norm[rank]), seqs[rank].tolist()) for rank in range(NUM_BEAMS) if stops[rank]
            )
            finished.sort(key=lambda item: -item[0])
            del finished[NUM_BEAMS:]
        running, running_scores = seqs[alive], alive_scores[alive]
        if len(finished) >= NUM_BEAMS or stops.all():
            break
    return max(finished, key=lambda item: item[0])[1] if finished else running[0].tolist()


class OnnxMangaOcr:
    """``engine(pil_image) -> str``, like ``manga_ocr.MangaOcr``."""

    def __init__(self, encoder: Any, decoder: Any, vocab: list[str]) -> None:
        """Wrap the two onnxruntime sessions and the vocabulary."""
        self._encoder = encoder
        self._decoder = decoder
        self._vocab = vocab

    def _decode_step(self, input_ids: Any, hidden: Any) -> Any:
        (logits,) = self._decoder.run(
            ["logits"], {"input_ids": input_ids, "encoder_hidden_states": hidden}
        )
        return logits

    def __call__(self, image: Any) -> str:
        """Recognise the text in a PIL image."""
        (hidden,) = self._encoder.run(["last_hidden_state"], {"pixel_values": preprocess(image)})
        ids = beam_search(self._decode_step, hidden)
        tokens = [self._vocab[i] for i in ids if i not in SPECIAL_IDS]
        return post_process(" ".join(tokens).replace(" ##", "").strip())


def load_manga_ocr(model_dir: Path) -> OnnxMangaOcr:
    """Open the encoder and decoder in ``model_dir`` on the CPU provider."""
    vocab = (model_dir / VOCAB_FILE).read_text(encoding="utf-8").splitlines()
    return OnnxMangaOcr(
        cpu_session(str(model_dir / ENCODER_FILE)),
        cpu_session(str(model_dir / DECODER_FILE)),
        vocab,
    )
