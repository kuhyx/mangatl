#!/usr/bin/env python3
"""Download the model weights mangatl needs, idempotently.

Lives in its own file rather than inside a shell heredoc so that ruff and mypy
actually see it. Each subcommand is a no-op when its target already exists, so
the installer can re-run freely.

Usage:
    fetch_models.py ocr <models-dir>
    fetch_models.py detector <models-dir>
    fetch_models.py inpainter <models-dir>
    fetch_models.py gguf <models-dir> <repo> <filename>
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# ONNX exports, pinned: the ml extra runs on onnxruntime, with no torch.
OCR_REPO = "mayocream/manga-ocr-onnx"  # Apache-2.0 export of kha-white/manga-ocr-base
OCR_REVISION = "24b12778d85800835e2ca409236de281b8ab7b9f"
OCR_FILES = ("encoder_model.onnx", "decoder_model.onnx", "vocab.txt")
DETECTOR_REPO = "kitsumed/yolov8m_seg-speech-bubble"  # GPL-3.0
DETECTOR_REVISION = "72da69887f170d64734b14f3f0fc9e41762d01e0"


def _download(repo: str, filename: str, revision: str | None = None) -> Path:
    """Fetch one file from the Hub and return its cached path.

    Args:
        repo: Hub repository id.
        filename: File to pull from that repository.
        revision: Commit to pin, or ``None`` for the default branch.

    Returns:
        Path to the cached file.
    """
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, revision=revision))


def fetch_ocr(models_dir: Path) -> None:
    """Place manga-ocr's ONNX encoder, decoder and vocab in ``models_dir/manga-ocr``.

    Args:
        models_dir: Parent of the ``manga-ocr`` directory.
    """
    dst = models_dir / "manga-ocr"
    dst.mkdir(parents=True, exist_ok=True)
    for name in OCR_FILES:
        if not (dst / name).exists():
            shutil.copy(_download(OCR_REPO, name, OCR_REVISION), dst / name)
            print(f"  -> {dst / name}")  # noqa: T201


def fetch_inpainter(models_dir: Path) -> None:
    """Place the AOT-GAN inpainting weights in ``models_dir``.

    Args:
        models_dir: Destination directory for ``aot-inpainting.safetensors``.
    """
    dst = models_dir / "aot-inpainting.safetensors"
    if dst.exists():
        return
    shutil.copy(_download("mayocream/aot-inpainting", "model.safetensors"), dst)
    print(f"  -> {dst}")  # noqa: T201


def fetch_detector(models_dir: Path) -> None:
    """Place the speech-bubble segmentation weights in ``models_dir``.

    Args:
        models_dir: Destination directory for ``bubble-seg.onnx``.
    """
    dst = models_dir / "bubble-seg.onnx"
    if dst.exists():
        return
    shutil.copy(_download(DETECTOR_REPO, "model_dynamic.onnx", DETECTOR_REVISION), dst)
    print(f"  -> {dst}")  # noqa: T201


def fetch_gguf(models_dir: Path, repo: str, name: str) -> None:
    """Place a GGUF checkpoint in ``models_dir``.

    Args:
        models_dir: Destination directory.
        repo: Hub repository id.
        name: GGUF filename within that repository.
    """
    dst = models_dir / name
    if dst.exists():
        return
    shutil.copy(_download(repo, name), dst)
    print(f"  -> {dst}")  # noqa: T201


def main(argv: list[str] | None = None) -> int:
    """Dispatch a subcommand.

    Args:
        argv: Argument vector, defaulting to ``sys.argv[1:]``.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ocr = sub.add_parser("ocr", help="fetch the manga-ocr ONNX export")
    ocr.add_argument("models_dir", type=Path)

    detector = sub.add_parser("detector", help="fetch bubble segmentation weights")
    detector.add_argument("models_dir", type=Path)

    inpainter = sub.add_parser("inpainter", help="fetch AOT-GAN inpainting weights")
    inpainter.add_argument("models_dir", type=Path)

    gguf = sub.add_parser("gguf", help="fetch a GGUF checkpoint")
    gguf.add_argument("models_dir", type=Path)
    gguf.add_argument("repo")
    gguf.add_argument("name")

    args = parser.parse_args(argv)
    if args.command == "ocr":
        fetch_ocr(args.models_dir)
    elif args.command == "detector":
        fetch_detector(args.models_dir)
    elif args.command == "inpainter":
        fetch_inpainter(args.models_dir)
    else:
        fetch_gguf(args.models_dir, args.repo, args.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
