"""A light balloon finder for the browser, where the YOLO model cannot run.

It looks for enclosed light areas holding some ink. That finds the ordinary
white balloon with a closed outline; lettering on artwork, open balloons and
dark balloons have to be marked by hand.
"""

from __future__ import annotations

from typing import Any

WORK_SIDE = 600
"""Long side the page is scaled to before searching."""
LIGHT = 200
"""Lowest luminance that can ever count as balloon paper."""
BELOW_WHITE = 12
"""How far under the page's own white a pixel still counts as balloon paper."""
MIN_AREA = 0.004
MAX_AREA = 0.25
MIN_PAPER = 0.5
MAX_PAPER = 0.985
MIN_SOLIDITY = 0.55
MIN_SIDE = 16
OUTLINE_ROWS = 16
"""Points per side of the returned outline."""

Point = tuple[int, int]


def _component(light: bytearray, width: int, start: int) -> tuple[list[int], bool]:
    """Flood one light area, clearing it, and say whether it reaches the edge."""
    pixels = [start]
    light[start] = 0
    edge = False
    total = len(light)
    for index in pixels:  # grows while it is walked
        x = index % width
        if x in (0, width - 1) or index < width or index >= total - width:
            edge = True
        for near in (
            index - 1 if x else -1,
            index + 1 if x < width - 1 else -1,
            index - width,
            index + width,
        ):
            if 0 <= near < total and light[near]:
                light[near] = 0
                pixels.append(near)
    return pixels, edge


def _outline(pixels: list[int], width: int) -> tuple[list[Point], int]:
    """Row-by-row outline of a component, and the area that outline encloses."""
    rows: dict[int, tuple[int, int]] = {}
    for index in pixels:
        y, x = divmod(index, width)
        low, high = rows.get(y, (x, x))
        rows[y] = (min(low, x), max(high, x))
    ys = sorted(rows)
    enclosed = sum(high - low + 1 for low, high in rows.values())
    step = max(1, len(ys) // OUTLINE_ROWS)
    picked = sorted({*ys[::step], ys[-1]})
    left = [(rows[y][0], y) for y in picked]
    right = [(rows[y][1] + 1, y) for y in reversed(picked)]
    return left + right, enclosed


def _paper_level(grey: Any) -> int:
    """Luminance from which a pixel is paper here, judged by the page's white.

    Flat light greys (skies, faces, clothes) stay below it, while a yellowed
    scan still has its balloons found.
    """
    histogram = grey.histogram()
    brightest, seen = 255, histogram[255]
    while seen < sum(histogram) / 100:
        brightest -= 1
        seen += histogram[brightest]
    return max(LIGHT, brightest - BELOW_WHITE)


def find_bubbles(image: Any) -> list[tuple[tuple[int, int, int, int], list[Point]]]:
    """Find balloons on a page.

    Args:
        image: A Pillow image of the page.

    Returns:
        ``(box, outline)`` pairs in the page's own pixel coordinates.
    """
    grey = image.convert("L")
    scale = max(1.0, max(grey.size) / WORK_SIDE)
    width, height = round(grey.width / scale), round(grey.height / scale)
    small = grey.resize((width, height))
    level = _paper_level(grey)
    light = bytearray(1 if value >= level else 0 for value in small.tobytes())
    page_area = width * height
    found: list[tuple[tuple[int, int, int, int], list[Point]]] = []
    for start in range(page_area):
        if not light[start]:
            continue
        pixels, edge = _component(light, width, start)
        if edge or not MIN_AREA * page_area <= len(pixels) <= MAX_AREA * page_area:
            continue
        outline, enclosed = _outline(pixels, width)
        xs = [x for x, _ in outline]
        ys = [y for _, y in outline]
        box_w, box_h = max(xs) - min(xs), max(ys) - min(ys) + 1
        if min(box_w, box_h) < MIN_SIDE:
            continue
        paper = len(pixels) / enclosed
        if not MIN_PAPER <= paper <= MAX_PAPER or enclosed / (box_w * box_h) < MIN_SOLIDITY:
            continue
        points = [
            (min(grey.width, round(x * scale)), min(grey.height, round(y * scale)))
            for x, y in outline
        ]
        box = (
            min(x for x, _ in points),
            min(y for _, y in points),
            max(x for x, _ in points),
            min(grey.height, max(y for _, y in points) + 1),
        )
        found.append((box, points))
    return found
