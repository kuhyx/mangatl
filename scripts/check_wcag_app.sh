#!/bin/bash
# The app's own page (src/mangatl/web) holds WCAG 2.2 AAA. It starts the app with
# no models and an empty data folder, and hands the address to the shared gate.
set -euo pipefail
cd "$(dirname "$0")/.."

readonly PORT="${MANGATL_WCAG_PORT:-18765}"
data="$(mktemp -d)"
server=""
trap '[[ -z "$server" ]] || kill "$server" 2>/dev/null; rm -rf "$data"' EXIT

# uv waits its turn for the build lock: that is done before the clock below runs.
[[ -x .venv/bin/python ]] || uv sync --frozen --quiet
.venv/bin/python - "$data" "$PORT" <<'PY' &
import sys
from pathlib import Path

import uvicorn

from mangatl.config import Settings
from mangatl.web.app import create_app

# The page needs no model: only a translation would ask the pipeline.
app = create_app(Settings(data_dir=Path(sys.argv[1])), pipeline=object())
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
PY
server=$!

for _ in $(seq 100); do
    curl -sf "http://127.0.0.1:$PORT/" >/dev/null && break
    kill -0 "$server"
    sleep 0.2
done
"${UTILS_ROOT:-$HOME/src/utils}/scripts/check_wcag.sh" --url "http://127.0.0.1:$PORT" --pages /
