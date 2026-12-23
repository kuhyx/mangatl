"""Draw the invented sample page: ``python site/draw_sample.py <japanese-font>``.

Writes ``sample.png`` and ``sample.json`` next to this file. The art and the
lines are made up for this project; the lettering was drawn with Noto Sans JP
(SIL OFL 1.1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
INK = (20, 20, 20)
BUBBLES = (
    # centre, half size, columns (right to left), English
    ((610, 190), (105, 135), ("やっと", "着いたね！"), "We finally made it!"),
    ((190, 200), (100, 130), ("この灯台、", "まだ動くの？"), "Does this lighthouse still work?"),
    ((590, 590), (115, 130), ("たぶん。", "鍵があればね。"), "Probably. If we had the key."),
    ((200, 900), (125, 130), ("鍵なら", "猫が持ってる！"), "The cat has the key!"),
)


def cat(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    """A sitting cat with a key in its mouth."""
    draw.ellipse((x - 55, y - 10, x + 55, y + 100), fill=INK)
    draw.ellipse((x - 45, y - 70, x + 45, y + 10), fill=INK)
    for side in (-1, 1):
        draw.polygon(
            [(x + side * 42, y - 40), (x + side * 38, y - 98), (x + side * 8, y - 64)], fill=INK
        )
        draw.ellipse((x + side * 18 - 8, y - 42, x + side * 18 + 8, y - 24), fill=(235, 235, 235))
    draw.line((x - 34, y - 4, x + 44, y - 4), fill=(170, 170, 170), width=7)
    draw.ellipse((x + 40, y - 16, x + 66, y + 10), outline=(170, 170, 170), width=7)
    draw.arc((x + 20, y + 20, x + 120, y + 110), 300, 120, fill=INK, width=14)


def person(draw: ImageDraw.ImageDraw, x: int, y: int, tone: int) -> None:
    """A simple head and shoulders."""
    draw.pieslice(
        (x - 90, y + 40, x + 90, y + 260), 180, 360, fill=(tone,) * 3, outline=INK, width=4
    )
    draw.ellipse((x - 48, y - 50, x + 48, y + 55), fill=(225, 225, 225), outline=INK, width=4)
    draw.pieslice((x - 56, y - 66, x + 56, y + 30), 180, 360, fill=INK)
    for side in (-1, 1):
        draw.ellipse((x + side * 18 - 5, y, x + side * 18 + 5, y + 12), fill=INK)
    draw.arc((x - 16, y + 14, x + 16, y + 36), 20, 160, fill=INK, width=3)


def main() -> None:
    """Draw the page and write the regions that go with it."""
    page = Image.new("RGB", (800, 1100), "white")
    draw = ImageDraw.Draw(page)
    for box, tone in (
        ((24, 24, 776, 400), 205),
        ((24, 420, 776, 740), 165),
        ((24, 760, 776, 1076), 225),
    ):
        draw.rectangle(box, fill=(tone,) * 3, outline=INK, width=6)
    # A lighthouse on the sea behind the first panel.
    draw.rectangle((30, 320, 770, 394), fill=(150, 150, 150))
    draw.polygon(
        [(370, 340), (388, 130), (424, 130), (442, 340)], fill="white", outline=INK, width=4
    )
    draw.rectangle((382, 96, 430, 130), fill=(245, 245, 245), outline=INK, width=4)
    draw.polygon([(376, 96), (406, 68), (436, 96)], fill=INK)
    for y in (190, 260):
        draw.rectangle((382, y, 431, y + 28), fill=INK)
    person(draw, 180, 530, 90)
    person(draw, 350, 570, 240)
    cat(draw, 560, 920)

    font = ImageFont.truetype(sys.argv[1], 30)
    regions = []
    for number, ((cx, cy), (rx, ry), columns, english) in enumerate(BUBBLES):
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill="white", outline=INK, width=5)
        tall = max(len(c) for c in columns) * 32
        for index, column in enumerate(columns):
            x = cx + (len(columns) - 1) * 24 - index * 48
            for row, char in enumerate(column):
                at = (x, cy - tall // 2 + row * 32 + 16)
                if char in "、。":  # sits top right in vertical text
                    at = (at[0] + 16, at[1] - 16)
                draw.text(at, char, font=font, fill=INK, anchor="mm")
        outline = [
            (round(cx + (rx - 6) * c), round(cy + (ry - 6) * s))
            for c, s in ((1, 0), (0.87, 0.5), (0.5, 0.87), (0, 1), (-0.5, 0.87), (-0.87, 0.5),
                         (-1, 0), (-0.87, -0.5), (-0.5, -0.87), (0, -1), (0.5, -0.87), (0.87, -0.5))
        ]  # fmt: skip
        regions.append(
            {
                "id": f"s{number}",
                "box": [cx - rx + 6, cy - ry + 6, cx + rx - 6, cy + ry - 6],
                "polygon": outline,
                "source": "".join(columns),
                "target": english,
            }
        )
    page.save(HERE / "sample.png", optimize=True)
    (HERE / "sample.json").write_text(
        json.dumps(regions, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
