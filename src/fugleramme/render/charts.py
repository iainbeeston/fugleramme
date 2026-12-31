"""Test charts for an e-ink panel: pages of known dots to show on the glass and photograph.

`settings.panel_chart` puts one on the panel in place of the page, exactly as it is here:
no dither touches it.

- `mixes`: every pair of inks as a one-pixel checkerboard. What half of each looks like,
  against the plain average of the two the dithers count on.
- `bleed`: half an ink and half white, in squares of 1, 2, 4 and 8 pixels. All four hold
  the same ink, so where they differ in tone the dots are running into each other.
- `ramps`: each ink on white, from none to all of it in tenths. How tone builds up.
- `compare-<n>`: the reference page (`render/reference.py`) at half size through four of
  the dithers (`dither.DITHERS`), the standard one always top left, to see side by side
  in the same light.

The inks' own colors are Pimoroni's and not for these to question: the charts ask how
dots of them blend.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .dither import DEFAULT_DITHER, DITHERS, dither, page_of
from .inks import blue_noise

# The panel's inks, by the index a page names them with.
INKS = ("black", "white", "yellow", "red", "blue", "green")
BLACK, WHITE = 0, 1

# A patch's dots: an ink index per pixel for a patch of this height and width.
Fill = Callable[[int, int], np.ndarray]
Rows = list[list[tuple[str, Fill]]]
Box = tuple[int, int, int, int]  # top, left, bottom, right
# A page in full color at a size (width, height).
Draw = Callable[[tuple[int, int]], Image.Image]

_EDGE = 0.03  # of the page's shorter side, round the grid
_GAP = 0.12  # of a cell, between patches across
_LABEL = 0.22  # of a cell's height, under its patch


def checker(first: int, second: int, cell: int) -> Fill:
    """Half of each ink, in squares `cell` pixels a side."""

    def fill(height: int, width: int) -> np.ndarray:
        ys, xs = np.mgrid[0:height, 0:width] // cell
        return np.where((ys + xs) % 2 == 0, first, second).astype(np.uint8)

    return fill


def cover(ink: int, share: float) -> Fill:
    """That share of the pixels in `ink`, the rest white, spread as evenly as blue noise
    spreads them."""

    def fill(height: int, width: int) -> np.ndarray:
        noise = blue_noise()
        level = noise[np.ix_(np.arange(height) % len(noise), np.arange(width) % len(noise))]
        return np.where(level < share, ink, WHITE).astype(np.uint8)

    return fill


def layout(size: tuple[int, int], rows: Rows) -> list[tuple[str, Box]]:
    """Where each patch goes on a page of `size` (width, height): a grid with room under
    every patch for its label."""
    width, height = size
    edge = round(min(size) * _EDGE)
    across = (width - 2 * edge) / max(len(row) for row in rows)
    down = (height - 2 * edge) / len(rows)
    wide, tall = round(across * (1 - _GAP)), round(down * (1 - _LABEL))
    corners = [
        (label, round(edge + y * down), round(edge + (x + _GAP / 2) * across))
        for y, row in enumerate(rows)
        for x, (label, _) in enumerate(row)
    ]
    return [(label, (top, left, top + tall, left + wide)) for label, top, left in corners]


def sheet(size: tuple[int, int], rows: Rows) -> np.ndarray:
    """The chart as an ink index per pixel: white, each patch outlined and filled, its
    label under it in black. Nothing is dithered but what a fill dithers itself."""
    boxes = layout(size, rows)
    (top, left, bottom, right) = boxes[0][1]
    longest = max(len(label) for label, _ in boxes)
    band = (bottom - top) * _LABEL / (1 - _LABEL)  # what `layout` left under a patch
    font = ImageFont.load_default(max(8, min((right - left) / (0.6 * longest), band * 0.55)))
    text = Image.new("L", size, 255)
    draw = ImageDraw.Draw(text)
    for label, (top, left, bottom, right) in boxes:
        draw.rectangle((left - 2, top - 2, right + 1, bottom + 1), outline=0, width=2)
        draw.text((left, bottom + 4), label, fill=0, font=font)
    dots = np.where(np.asarray(text) < 128, BLACK, WHITE).astype(np.uint8)
    fills = [fill for row in rows for _, fill in row]
    for (_, (top, left, bottom, right)), fill in zip(boxes, fills, strict=True):
        dots[top:bottom, left:right] = fill(bottom - top, right - left)
    return dots


_COLORED = [ink for ink in range(len(INKS)) if ink != WHITE]
_PAIRS = list(combinations(range(len(INKS)), 2))
# The patches of each chart, by its key.
PATCHES: dict[str, Rows] = {
    "mixes": [
        [(f"{INKS[a]} + {INKS[b]}", checker(a, b, 1)) for a, b in _PAIRS[at : at + 5]]
        for at in range(0, len(_PAIRS), 5)
    ],
    "bleed": [
        [(f"{INKS[ink]} {cell} px", checker(ink, WHITE, cell)) for cell in (1, 2, 4, 8)]
        for ink in _COLORED
    ],
    "ramps": [
        [(f"{INKS[ink]} {tenth * 10}%", cover(ink, tenth / 10)) for tenth in range(11)]
        for ink in _COLORED
    ],
}


def _quartets() -> list[list[str]]:
    """The dithers four at a time, the standard one first in each."""
    others = [key for key in DITHERS if key != DEFAULT_DITHER]
    return [[DEFAULT_DITHER, *others[at : at + 3]] for at in range(0, len(others), 3)]


def compared(size: tuple[int, int], draw: Draw) -> list[tuple[list[str], Image.Image]]:
    """The dithers four to a page: the keys, and the page with `draw`'s half-size page
    in each quarter through one of them, under its name."""
    width, height = size[0] // 2, size[1] // 2
    half = draw((width, height))
    tall = max(8, height // 24)
    font = ImageFont.load_default(tall)
    pages = []
    for keys in _quartets():
        dots = np.full((size[1], size[0]), WHITE, np.uint8)
        names = Image.new("L", size, 255)
        for spot, key in enumerate(keys):
            left, top = spot % 2 * width, spot // 2 * height
            dots[top : top + height, left : left + width] = np.asarray(dither(half, key))
            dots[top : top + tall + 8, left : left + width] = WHITE
            ImageDraw.Draw(names).text((left + 4, top + 2), DITHERS[key][0], fill=0, font=font)
        dots[np.asarray(names) < 128] = BLACK
        pages.append((keys, page_of(dots)))
    return pages


def _short(label: str) -> str:
    return label.removeprefix("Experimental: ")


# Every chart the admin offers (`settings.panel_chart`), against its label.
CHARTS: dict[str, str] = {
    "mixes": "Ink mixes",
    "bleed": "Ink bleed",
    "ramps": "Ink ramps",
    **{
        f"compare-{at}": "Side by side: " + " / ".join(_short(DITHERS[key][0]) for key in keys)
        for at, keys in enumerate(_quartets(), 1)
    },
}


def chart(key: str, size: tuple[int, int], draw: Draw) -> Image.Image:
    """The chart as the page the panel takes. `draw` is the reference page at a size,
    in full color, for the comparisons."""
    if key in PATCHES:
        return page_of(sheet(size, PATCHES[key]))
    return compared(size, draw)[int(key.rpartition("-")[2]) - 1][1]
