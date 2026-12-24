"""Tests for scripts/check_foss_ml.sh, the no-torch/no-MKL gate.

Each test hands the script a fake interpreter that prints a site-packages
path and a list of distribution names, as the script's importlib.metadata
probe does, so no real environment is needed.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHECK = ROOT / "scripts" / "check_foss_ml.sh"


def _run(tmp_path: Path, names: list[str], *, ok: bool = True) -> subprocess.CompletedProcess[str]:
    site = tmp_path / "site-packages"
    site.mkdir(exist_ok=True)
    listing = "\n".join([str(site), *names])
    python = tmp_path / "python"
    body = f"cat <<'EOF'\n{listing}\nEOF\n" if ok else "exit 1\n"
    python.write_text(f"#!/usr/bin/env bash\n{body}")
    python.chmod(0o755)
    return subprocess.run(  # noqa: S603 -- fixed repo script, test-owned args
        ["/usr/bin/bash", str(CHECK), str(python)], capture_output=True, text=True, check=False
    )


pytestmark = pytest.mark.skipif(shutil.which("nm") is None, reason="needs binutils nm")


def test_onnxruntime_set_passes(tmp_path: Path) -> None:
    """The ml extra as it now stands is clean."""
    names = ["onnxruntime", "onnx", "numpy", "opencv-python-headless", "safetensors"]
    result = _run(tmp_path, names)
    assert result.returncode == 0, result.stderr
    assert "ok:" in result.stdout


@pytest.mark.parametrize(
    "name",
    [
        "torch",
        "torchvision",
        "torchaudio",
        "triton",
        "ultralytics",
        "nvidia-cublas-cu12",
        "nvidia_ml_py",
        "cuda-bindings",
        "Torch",
    ],
)
def test_banned_distribution_fails(tmp_path: Path, name: str) -> None:
    """Every banned name, in any spelling, fails the gate."""
    result = _run(tmp_path, ["numpy", name])
    assert result.returncode == 1
    assert "non-FOSS" in result.stderr


def test_broken_interpreter_fails_closed(tmp_path: Path) -> None:
    """An interpreter that cannot run is an error, not a pass."""
    assert _run(tmp_path, [], ok=False).returncode == 2


def test_installer_and_nightly_use_the_gate() -> None:
    """install-arch.sh and the nightly run use this gate and fetch no torch."""
    installer = (ROOT / "scripts" / "install-arch.sh").read_text()
    nightly = (ROOT / "scripts" / "nightly.sh").read_text()
    for text in (installer, nightly):
        assert "check_foss_ml.sh" in text
        assert "download.pytorch.org" not in text
