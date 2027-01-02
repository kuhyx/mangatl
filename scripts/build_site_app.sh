#!/bin/bash
# Build the browser version for https://kuhy.duckdns.org/apps/mangatl/.
# A static page plus the parts of the package it runs in Pyodide; no server.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
out=build/site
rm -rf "$out"
mkdir -p "$out" build/fonts
cp site/{index.html,style.css,app.js,worker.js,sample.png,sample.json,OFL.txt} "$out"
# The shared look of every control (@kuhyx/web-ui, web_ui-v0.16.0).
cp src/mangatl/web/vendor/web-ui/*.{css,js} "$out"

# Comic Neue (SIL OFL 1.1), pinned by checksum.
font=build/fonts/ComicNeue-Bold.ttf
[[ -f $font ]] || curl -fsSL --retry 3 -o "$font" \
    https://github.com/google/fonts/raw/main/ofl/comicneue/ComicNeue-Bold.ttf
echo "3e7e5fccfd7e0788f317b43312151c1bd5cf058c9697a8d83eac3939050bd61e  $font" | sha256sum --check --quiet
cp "$font" "$out"

python3 - "$out/mangatl.zip" <<'PY'
import sys
import zipfile
from pathlib import Path

parts = (
    "__init__.py", "adapters/__init__.py", "adapters/inpaint.py", "adapters/typeset.py",
    "browser/__init__.py", "browser/bridge.py", "browser/detect.py",
    "domain/__init__.py", "domain/geometry.py", "domain/models.py", "domain/reading_order.py",
    "quality/__init__.py", "quality/prompt.py",
)
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as archive:
    for part in parts:
        archive.write(Path("src/mangatl") / part, f"mangatl/{part}")
PY
