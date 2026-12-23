"""The browser version's Python side: the balloon finder and the JSON bridge."""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING

import pytest
from PIL import Image, ImageDraw, ImageFont

from mangatl.browser import bridge
from mangatl.browser.detect import find_bubbles

if TYPE_CHECKING:
    from pathlib import Path


def _page() -> Image.Image:
    """A grey page with two outlined white balloons holding some ink."""
    page = Image.new("RGB", (800, 600), (150, 150, 150))
    draw = ImageDraw.Draw(page)
    for left in (80, 480):
        draw.ellipse((left, 100, left + 220, 380), fill="white", outline="black", width=5)
        draw.rectangle((left + 90, 180, left + 130, 300), fill="black")
    return page


def _png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def _regions(*sources: str) -> str:
    return json.dumps(
        [
            {
                "id": f"r{i}",
                "box": [10, 10 + i * 100, 90, 90 + i * 100],
                "polygon": [],
                "source": source,
                "target": "",
            }
            for i, source in enumerate(sources)
        ]
    )


def test_find_bubbles_finds_outlined_balloons_only() -> None:
    """Two outlined balloons are found, an empty page has none."""
    found = find_bubbles(_page())
    assert len(found) == 2
    for (box, outline), left in zip(sorted(found), (80, 480), strict=True):
        assert abs(box[0] - left) < 15
        assert abs(box[2] - (left + 220)) < 15
        assert len(outline) >= 16
    assert find_bubbles(Image.new("RGB", (300, 300), "white")) == []


def test_detect_returns_regions_in_manga_order() -> None:
    """The right balloon comes first."""
    regions = json.loads(bridge.detect(_png(_page())))
    assert [r["box"][0] > 400 for r in regions] == [True, False]


def test_order_reads_right_to_left() -> None:
    """Regions moved by hand are sorted right to left again."""
    regions = json.loads(_regions("a", "b"))
    regions[0]["box"], regions[1]["box"] = [10, 10, 90, 90], [200, 10, 290, 90]
    assert [r["id"] for r in json.loads(bridge.order(json.dumps(regions)))] == ["r1", "r0"]


def test_prompt_with_every_line_typed_is_the_tools_own() -> None:
    """With all lines typed the prompt carries lines, glossary and context."""
    text = bridge.prompt(_regions("猫"), "猫 = cat\nnonsense", '["Earlier line"]')
    assert text.startswith(bridge.SYSTEM_PROMPT)
    assert "猫" in text
    assert "cat" in text
    assert "Earlier line" in text


def test_prompt_with_a_missing_line_asks_to_read_the_picture() -> None:
    """An untyped line is asked for from the picture."""
    text = bridge.prompt(_regions("猫", ""))
    assert "read it from box 2" in text
    assert '"source"' in text
    assert "exactly 2 entries" in text


def test_apply_takes_strings_and_pairs() -> None:
    """An answer may hold plain strings or source and target pairs."""
    answer = 'Sure!\n```json\n{"lines": ["One", {"source": "二", "target": "Two"}]}\n```'
    done = json.loads(bridge.apply(answer, _regions("一", "")))
    assert [(r["source"], r["target"]) for r in done] == [("一", "One"), ("二", "Two")]


@pytest.mark.parametrize("answer", ["no json here", '{"lines": ["only one"]}', '{"lines": 3}'])
def test_apply_rejects_unusable_answers(answer: str) -> None:
    """An answer that does not fit the page is refused."""
    with pytest.raises(ValueError, match=r"."):
        bridge.apply(answer, _regions("一", "二"))


def test_render_letters_translated_regions(tmp_path: Path) -> None:
    """Only the translated region changes on the rendered page."""
    font = tmp_path / "font.ttf"
    font.write_bytes(ImageFont.load_default(20).path.getvalue())
    regions = json.loads(bridge.detect(_png(_page())))
    regions[0]["target"] = "HELLO"
    page = _png(_page())
    out = Image.open(io.BytesIO(bridge.render(page, json.dumps(regions), str(font))))
    assert out.size == (800, 600)
    before = _page()
    x1, y1, x2, y2 = regions[0]["box"]
    assert (
        out.convert("RGB").crop((x1, y1, x2, y2)).tobytes()
        != before.crop((x1, y1, x2, y2)).tobytes()
    )
    x1, y1, x2, y2 = regions[1]["box"]
    assert (
        out.convert("RGB").crop((x1, y1, x2, y2)).tobytes()
        == before.crop((x1, y1, x2, y2)).tobytes()
    )


def test_flat_light_grey_is_not_paper() -> None:
    """A pale face or sky with ink on it is not taken for a balloon."""
    page = _page()
    draw = ImageDraw.Draw(page)
    draw.ellipse((300, 420, 440, 580), fill=(238, 238, 238), outline="black", width=5)
    draw.ellipse((350, 480, 390, 520), fill="black")

    assert len(find_bubbles(page)) == 2


def test_yellowed_scan_still_has_its_balloons() -> None:
    """The paper level follows the page's own white."""
    page = _page().point(lambda value: value * 225 // 255)

    assert len(find_bubbles(page)) == 2
