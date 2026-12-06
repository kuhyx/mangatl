#!/usr/bin/env bash
#
# Fail if a Python environment holds proprietary ML binaries.
#
#   scripts/check_foss_ml.sh [PYTHON]
#
# PYTHON defaults to the app venv's interpreter. Exit 0 when the environment
# is clean; exit 1 and list every offender otherwise. Two checks:
#   - banned distributions: torch, torchvision, torchaudio and triton (every
#     x86_64 torch wheel, the CPU ones included, statically links Intel's
#     proprietary MKL), any nvidia-* or cuda-* wheel, and ultralytics (it
#     requires torch). The ml extra runs everything on onnxruntime instead.
#   - an `nm -D` scan of every shared object under site-packages for `mkl_`
#     symbols, so MKL arriving through some other wheel is caught too.
# Distributions are listed via importlib.metadata: uv-built venvs have no pip.

set -euo pipefail

readonly PYTHON="${1:-$HOME/.local/share/mangatl/venv/bin/python}"

die() { printf 'check_foss_ml: %s\n' "$*" >&2; exit 2; }

main() {
  local listing site name so offenders=()
  listing="$("$PYTHON" -c '
import importlib.metadata as m, sysconfig
print(sysconfig.get_paths()["purelib"])
for d in m.distributions():
    print(d.metadata["Name"])
' 2>/dev/null)" || die "cannot run '$PYTHON'"
  command -v nm >/dev/null || die "nm (binutils) is required for the MKL scan"
  site="$(head -n1 <<<"$listing")"
  while IFS= read -r name; do
    # Compare normalised names: lowercase, _ and . as -.
    name="${name,,}"
    name="${name//[_.]/-}"
    case "$name" in
      torch | torchvision | torchaudio | triton | ultralytics | nvidia-* | cuda-*)
        offenders+=("$name") ;;
    esac
  done < <(tail -n +2 <<<"$listing")
  while IFS= read -r -d '' so; do
    # No grep -q: an early exit would SIGPIPE nm and, under pipefail, read as
    # "no match" on exactly the big libraries that matter.
    if nm -D --defined-only "$so" 2>/dev/null | grep ' mkl_' >/dev/null; then
      offenders+=("MKL symbols: ${so#"$site"/}")
    fi
  done < <(find "$site" -name '*.so*' -type f -print0)
  if ((${#offenders[@]})); then
    printf 'non-FOSS ML binaries in %s:\n' "$PYTHON" >&2
    printf '  %s\n' "${offenders[@]}" >&2
    exit 1
  fi
  printf 'ok: %s has no torch, CUDA or MKL\n' "$PYTHON"
}

main "$@"
