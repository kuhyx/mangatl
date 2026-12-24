#!/bin/bash
# The nightly checks on kuhy's PC (todoImplementer nightly.py). Every check runs,
# also after a red one; the red ones are named at the end.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

red=()
check() { # check <name> <command...>; exit 75 means the build queue is busy
    local name=$1 rc
    shift
    echo "== $name"
    while :; do
        rc=0
        "$@" || rc=$?
        ((rc == 75)) || break
    done
    ((rc == 0)) || red+=("$name")
}

check format uv run --frozen ruff format --check .
check unit env COVERAGE_FILE=.coverage.unit uv run --frozen python -m pytest
# A second venv with the ML extra (onnxruntime on the CPU), under the ignored build/.
# Python 3.14: the newest one onnxruntime has a wheel for.
check ml-venv env UV_PROJECT_ENVIRONMENT=build/venv-ml uv sync --python 3.14 --frozen --extra ml
check foss-ml bash scripts/check_foss_ml.sh build/venv-ml/bin/python
check integration env COVERAGE_FILE=.coverage.integration build/venv-ml/bin/python -m pytest \
    tests/integration --override-ini=testpaths=tests/integration

if ((${#red[@]})); then
    echo "nightly: red: ${red[*]}" >&2
    exit 1
fi
echo "nightly: all green"
