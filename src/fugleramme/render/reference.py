"""The reference page: the same known colors every time, to judge a dither by.

A collage shows whatever was heard, mostly paper and browns. This page holds what a way
of dithering has to get right, where it can be looked for: every grey, every hue from
black through vivid to white, lines a pixel wide, small text, and six birds picked to
span the colors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .collage import render_collage
from .page import INK, NO_MARGIN, PANEL_INK, Edges, blank

# Red, blue and orange, green, yellow, white, black.
BIRDS = (
    "Pyrrhula pyrrhula",
    "Alcedo atthis",
    "Picus viridis",
    "Oriolus oriolus",
    "Cygnus olor",
    "Corvus corax",
)

Box = tuple[int, int, int, int]  # left, top, right, bottom

# Down the page, each band's share of the height.
_BANDS = {"greys": 0.07, "shades": 0.17, "tints": 0.17, "detail": 0.07, "birds": 0.52}
_GAP = 0.015  # of the height, between bands
_PANGRAM = "Sphinx of black quartz, judge my vow 0123456789"


def bands(window: Box) -> dict[str, Box]:
    """Where each band goes inside `window`: the full width, stacked with a gap."""
    left, top, right, bottom = window
    gap = max(1, round((bottom - top) * _GAP))
    room = bottom - top - gap * (len(_BANDS) - 1)
    ends = np.rint(np.cumsum(list(_BANDS.values())) * room).astype(int)
    starts = [0, *ends[:-1]]
    return {
        name: (left, top + at * gap + int(start), right, top + at * gap + int(end))
        for at, (name, start, end) in enumerate(zip(_BANDS, starts, ends, strict=True))
    }


def _greys(width: int, height: int) -> Image.Image:
    ramp = np.rint(np.linspace(0, 255, width)).astype(np.uint8)
    return Image.fromarray(np.tile(ramp, (height, 1))).convert("RGB")


def _hues(width: int, height: int, fading: str) -> Image.Image:
    """Every hue across; down, `fading` ("shade" or "tint") runs from none of it to all,
    or back: black to vivid for shades, vivid to white for tints."""
    hue = np.tile((np.arange(width) * 256 // width).astype(np.uint8), (height, 1))
    ramp = np.tile(np.rint(np.linspace(0, 255, height)).astype(np.uint8)[:, None], (1, width))
    full = np.full((height, width), 255, np.uint8)
    channels = (hue, full, ramp) if fading == "shade" else (hue, 255 - ramp, full)
    return Image.fromarray(np.stack(channels, axis=2), "HSV").convert("RGB")


def _detail(width: int, height: int) -> Image.Image:
    """A mask of what is ink: lines one, two and three pixels wide, each as far apart as
    it is wide, then text at two sizes."""
    mask = Image.new("1", (width, height), 0)
    third = width // 6
    xs = np.arange(third)
    lines = np.concatenate([xs % (2 * wide) < wide for wide in (1, 2, 3)])
    mask.paste(Image.fromarray(np.tile(lines, (height, 1))), (0, 0))
    draw = ImageDraw.Draw(mask)
    small = max(8, round(height * 0.34))
    draw.text((width // 2, 0), _PANGRAM, fill=1, font=ImageFont.load_default(small))
    large = ImageFont.load_default(max(8, round(height * 0.5)))
    draw.text((width // 2, small + 1), _PANGRAM, fill=1, font=large)
    return mask


def render_reference(
    entries: list[tuple[str, Path | None]],
    resolution: tuple[int, int],
    textured: bool,
    margin: Edges = NO_MARGIN,
) -> Image.Image:
    """The page, inside `margin`: `entries` are the birds (`BIRDS`, with the artwork each
    wears), drawn as a collage of their own under the charts."""
    page = blank(resolution, textured)
    boxes = bands(margin.window(resolution))

    def size(name: str) -> tuple[int, int]:
        left, top, right, bottom = boxes[name]
        return right - left, bottom - top

    page.paste(_greys(*size("greys")), boxes["greys"][:2])
    page.paste(_hues(*size("shades"), "shade"), boxes["shades"][:2])
    page.paste(_hues(*size("tints"), "tint"), boxes["tints"][:2])
    # Exact black on the panel, as a label's ink is, so only the dither can speckle it.
    page.paste(INK if textured else PANEL_INK, boxes["detail"][:2], _detail(*size("detail")))
    drawn: list[tuple[str, Path | None]] = [
        (name, path) for name, path in entries if path is not None
    ]
    if drawn:
        birds = render_collage(drawn, size("birds"), textured=textured, margin=NO_MARGIN)
        page.paste(birds, boxes["birds"][:2])
    return page
