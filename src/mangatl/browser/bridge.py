"""What the page calls: regions travel as JSON, pictures as bytes.

Ordering, the prompt, the answer parser, the text erasure and the lettering are
the ones the command line tool uses.
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image

from mangatl.adapters.inpaint import AotInpainter
from mangatl.adapters.typeset import PillowTypesetter
from mangatl.browser.detect import find_bubbles
from mangatl.domain.models import Box, GlossaryEntry, TextRegion
from mangatl.domain.reading_order import order_regions
from mangatl.quality.prompt import (
    SYSTEM_PROMPT,
    build_translation_prompt,
    parse_lines_response,
)


def _regions(blob: str) -> list[TextRegion]:
    return [
        TextRegion(
            id=item["id"],
            box=Box(*item["box"]),
            polygon=tuple((x, y) for x, y in item.get("polygon", [])),
            source_text=item.get("source", ""),
            target_text=item.get("target", ""),
        )
        for item in json.loads(blob)
    ]


def _dump(regions: list[TextRegion]) -> str:
    return json.dumps(
        [
            {
                "id": r.id,
                "box": [r.box.x1, r.box.y1, r.box.x2, r.box.y2],
                "polygon": r.polygon,
                "source": r.source_text,
                "target": r.target_text,
            }
            for r in regions
        ],
        ensure_ascii=False,
    )


def order(blob: str) -> str:
    """Put the regions into manga reading order."""
    return _dump(order_regions(_regions(blob)))


def detect(data: bytes) -> str:
    """Find balloons on the page, in reading order."""
    with Image.open(io.BytesIO(data)) as image:
        found = find_bubbles(image)
    regions = [
        TextRegion(id=f"d{index}", box=Box(*box), polygon=tuple(points))
        for index, (box, points) in enumerate(found)
    ]
    return _dump(order_regions(regions))


def _glossary(text: str) -> list[GlossaryEntry]:
    """Read ``source = target`` lines; anything else is ignored."""
    entries = []
    for line in text.splitlines():
        source, _, target = line.partition("=")
        if source.strip() and target.strip():
            entries.append(GlossaryEntry(source.strip(), target.strip()))
    return entries


def prompt(blob: str, glossary: str = "", context: str = "[]") -> str:
    """The text to paste into a chatbot.

    With every Japanese line typed in, this is the tool's own prompt. With some
    missing, the chatbot is asked to read them from the numbered picture.
    """
    regions = _regions(blob)
    entries = _glossary(glossary)
    previous = json.loads(context)
    missing = not all(r.is_translatable for r in regions)
    lines = [
        r.source_text.strip() or f"(read it from box {number} on the picture)"
        for number, r in enumerate(regions, 1)
    ]
    body = build_translation_prompt(lines, context=previous, glossary=entries)
    if not missing:
        return f"{SYSTEM_PROMPT}\n{body}"
    rules = SYSTEM_PROMPT.split("Output contract:")[0]
    body = body.rsplit("Reply with", 1)[0]
    return (
        f"{rules}The attached picture is the page, with its text areas framed and numbered.\n"
        "Line 0 below is box 1, line 1 is box 2, and so on.\n\n"
        f"{body}"
        'Reply with a JSON object {"lines": [{"source": "<Japanese>", "target": "<English>"}]}\n'
        f"holding exactly {len(lines)} entries in box order, and nothing else."
    )


def apply(answer: str, blob: str) -> str:
    """Put the chatbot's pasted answer into the regions.

    Raises:
        ValueError: If the answer holds no usable ``lines`` array, or one of
            the wrong length.
    """
    regions = _regions(blob)
    try:
        parse_lines_response(answer, len(regions))  # the tool's own checks
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
    items: list[Any] = json.loads(answer[answer.find("{") : answer.rfind("}") + 1])["lines"]
    if len(items) != len(regions):
        msg = f"the answer has {len(items)} lines, the page has {len(regions)} boxes"
        raise ValueError(msg)
    done = []
    for region, item in zip(regions, items, strict=True):
        source, target = region.source_text, item
        if isinstance(item, dict):
            source = str(item.get("source") or source)
            target = item.get("target") or ""
        done.append(
            TextRegion(
                id=region.id,
                box=region.box,
                polygon=region.polygon,
                source_text=source,
                target_text=str(target),
            )
        )
    return _dump(done)


def render(data: bytes, blob: str, font: str) -> bytes:
    """Erase the lettering under every translated region and set the English."""
    regions = [r for r in _regions(blob) if r.target_text.strip()]
    settings: Any = SimpleNamespace(inpaint_weights=Path("/no-model"))  # flat fill
    with tempfile.TemporaryDirectory() as folder:
        page, clean, done = (Path(folder) / n for n in ("page.png", "clean.png", "done.png"))
        page.write_bytes(data)
        AotInpainter(settings).erase(page, regions, clean)
        PillowTypesetter(Path(font)).render(clean, regions, done)
        return done.read_bytes()
