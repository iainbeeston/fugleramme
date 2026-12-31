"""Panel color reduction.

The Inky Impression (Spectra 6) shows only 6 colors. The kiosk collage is full
color; for the panel it is reduced here rather than in the driver, because
`inky.set_image` re-dithers anything that is not already a 6-color "P" image -
dithering an already-dithered image smears it. Handing it a "P" image with
exactly 6 palette entries makes it skip its own dither and just remap indices,
so this module owns the reduction and the saved frame matches the glass.

Index order below is the driver's (`inky.inky_el133uf1`), which the remap
depends on. The palette is a blend of the driver's two: the "desaturated" set is
what it writes, the "saturated" set is nearer what the panel actually shows, so
dithering against the blend measures color distance in roughly panel space.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import numpy as np
from PIL import Image

from . import inks
from .paper import PANEL_PAPER, _reach

# Driver index order: black, white, yellow, red, blue, green.
_DESATURATED = [(0, 0, 0), (255, 255, 255), (255, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 0)]
_SATURATED = [(0, 0, 0), (161, 164, 165), (208, 190, 71), (156, 72, 75), (61, 59, 94), (58, 91, 70)]

BLACK = 0  # the index, for painting straight onto a dithered page

# Matches the inky default. Raising it dithers against duller targets, which
# spreads more ink; the blend must stay nearest-neighbour to _DESATURATED or the
# driver's remap will land on the wrong color.
SATURATION = 0.5

_LIFT = np.array([0.887, 0.906, 0.950])
_PIVOT = 182
_CONTRAST = 1.15
_FADE = 4
_HALO = 12
_HALO_REACH = 32
# `_pop` goes through the page this many rows at a time: in float64 a row is eight times its size.
_BAND = 64

PALETTE_6 = [
    tuple(int(s * SATURATION + d * (1.0 - SATURATION)) for s, d in zip(sat, desat, strict=True))
    for sat, desat in zip(_SATURATED, _DESATURATED, strict=True)
]


def _palette_image() -> Image.Image:
    pal = Image.new("P", (1, 1))
    flat: list[int] = []
    for colour in PALETTE_6:
        flat += list(colour)
    # Pad with black, already index 0, so the palette still reads as 6 unique colors.
    flat += [0, 0, 0] * (256 - len(PALETTE_6))
    pal.putpalette(flat)
    return pal


def _boost(rgb: np.ndarray, lift: np.ndarray | float, contrast: float) -> np.ndarray:
    return _PIVOT + (rgb * lift - _PIVOT) * contrast


# What `_LIFT` is without its darkening, and for the plates' own cream, which is the
# panel paper's: `_LIFT` makes a grey of the web's paper, which has half as much of it.
_CAST = np.mean(PANEL_PAPER) / np.array(PANEL_PAPER)


def _pop(image: Image.Image, lift: np.ndarray = _LIFT, contrast: float = _CONTRAST) -> Image.Image:
    """Darken the birds so pale plumage takes ink. The paper and the halos keep
    their tone, or the halos would ring the birds."""
    rgb = np.asarray(image.convert("RGB"))
    paper = np.array(PANEL_PAPER, np.float64)
    bands = [slice(top, top + _BAND) for top in range(0, rgb.shape[0], _BAND)]
    # A channel at a time, here and below: across an axis of three numpy works pixel by pixel.
    dist = np.concatenate(
        [np.sqrt(sum((rgb[rows, :, c] - paper[c]) ** 2 for c in range(3))) for rows in bands]
    )
    halo = _reach(dist <= 1, dist <= _HALO, _HALO_REACH) > 0
    out = np.empty_like(rgb)
    back = paper - _boost(paper, lift, contrast)
    for rows in bands:
        keep = np.maximum(np.exp(-dist[rows] / _FADE), halo[rows])
        for c in range(3):
            boosted = _boost(rgb[rows, :, c], lift[c], contrast)
            out[rows, :, c] = np.clip(np.rint(boosted + keep * back[c]), 0, 255)
    return Image.fromarray(out)


# A linear page and the inks' linear colors to an ink index per pixel.
Reduce = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _classic(image: Image.Image) -> Image.Image:
    return _pop(image).quantize(palette=_palette_image(), dither=Image.Dither.FLOYDSTEINBERG)


@functools.cache
def _paper_mix() -> np.ndarray:
    """The linear color `_classic` makes of bare paper: its own mix of inks, measured, so
    an experimental page keeps the paper the frame has."""
    bare = Image.new("RGB", (256, 256), PANEL_PAPER)
    share = np.bincount(np.asarray(_classic(bare)).ravel(), minlength=6) / 256**2
    return (share @ inks.linear(np.array(_SATURATED))).astype(np.float32)


def _inked(image: Image.Image, reduce: Reduce, highlights: float, colors: float) -> Image.Image:
    """The page halftoned as a printer would (`inks`): against the inks' own colors
    (`_SATURATED`), not a blend with the driver's pure ones, and in linear light. What
    `_classic`'s palette calls white comes out white, so both expose a page alike, and the
    paper comes out as the mix `_classic` gives it. `highlights` and `colors` are
    `inks.prepared`'s knees.

    Without `_pop`'s darkening (`_plain`): that makes up for `_classic` laying ink by
    level, which comes out lighter than the page. This is true to its light already."""
    return page_of(reduce(_true(_plain(image), highlights, colors), _own()))


def _plain(image: Image.Image) -> np.ndarray:
    """The page with the cream taken out of the birds and nothing darkened: `_pop` with
    only its cast, so the paper and the halos keep theirs as they do there."""
    return np.asarray(_pop(image, _CAST, 1.0))


def _own() -> np.ndarray:
    return inks.linear(np.array(_SATURATED))


def _held() -> tuple[np.ndarray, np.ndarray, float]:
    return np.array(PANEL_PAPER, np.float32), _paper_mix(), float(_FADE)


def _true(rgb: np.ndarray, highlights: float = 1.0, colors: float = 1.0) -> np.ndarray:
    """The linear page that is true to `rgb`'s light and color (`inks.prepared`)."""
    white = np.array(PALETTE_6[1], np.float32)
    return inks.prepared(rgb, _own(), white, _held(), highlights, colors)


# The inks (black, white, yellow, red, blue, green) each corner of the RGB cube is made of
# (`inks.CORNERS`): its own where there is one, and the two either side where there is not.
_SWATCHES = np.array(
    [
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0.5, 0.5],  # cyan
        [0, 0, 0, 0.5, 0.5, 0],  # magenta
        [0, 0, 1, 0, 0, 0],
    ],
    np.float32,
)


def _strong(rgb: np.ndarray, tone: inks.Space = inks.same) -> np.ndarray:
    """The linear page with each of `rgb`'s colors as the inks nearest it in kind
    (`inks.vivid`)."""
    white = np.array(PALETTE_6[1], np.float32)
    return inks.vivid(rgb, _SWATCHES @ _own(), white, _held(), tone)


def _vivid(image: Image.Image, popped: bool) -> Image.Image:
    """As much ink as `_classic` lays for a color it can make, which keeps the page as
    bright and as vivid as its, dithered in linear light against the inks' own colors.
    It lays ink by level as `_classic` does, so `popped` runs `_pop` first as it does."""
    rgb = np.asarray(_pop(image)) if popped else _plain(image)
    return page_of(inks.diffuse(_strong(rgb), _own()))


def _vivid_true(image: Image.Image) -> Image.Image:
    """`_vivid`'s colors with ink laid by light, not by level: a grey comes out true to
    the page's light, and a color as light as that much of its ink is."""
    return page_of(inks.diffuse(_strong(_plain(image), inks.linear), _own()))


def _blend(image: Image.Image) -> Image.Image:
    """Half way from the page that is true (`_true`) to the one that is vivid."""
    rgb = _plain(image)
    return page_of(inks.diffuse((_true(rgb) + _strong(rgb)) / 2, _own()))


def _perceptual(page: np.ndarray, own: np.ndarray) -> np.ndarray:
    return inks.diffuse(page, own, inks.oklab)


def _builtin(page: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Pillow's Floyd-Steinberg on the linear page: far quicker than `inks.diffuse`, at 8
    bits a channel and with no ink held exact."""

    def levels(light: np.ndarray) -> np.ndarray:
        return np.rint(light * 255).astype(np.uint8)

    palette = Image.new("P", (1, 1))
    palette.putpalette(levels(own).tobytes())
    dots = Image.fromarray(levels(page)).quantize(
        palette=palette, dither=Image.Dither.FLOYDSTEINBERG
    )
    return np.asarray(dots)


# Where easing in starts (`inks.squeeze`), as a share of the way to the limit. A guess.
_KNEE = 0.7


def _experiment(
    reduce: Reduce, highlights: float = 1.0, colors: float = 1.0
) -> Callable[[Image.Image], Image.Image]:
    return lambda image: _inked(image, reduce, highlights, colors)


DEFAULT_DITHER = "classic"
# How a page becomes six colors (`settings.panel_dither`): the admin's label and the
# reduction. All but the first are candidates to compare on the glass. Only the ones that
# lay ink by level darken the birds (`_pop`), and "not darkened" is one of those without.
DITHERS: dict[str, tuple[str, Callable[[Image.Image], Image.Image]]] = {
    DEFAULT_DITHER: ("Standard", _classic),
    "linear": ("Experimental: linear light", _experiment(inks.diffuse)),
    "oklab": ("Experimental: perceptual", _experiment(_perceptual)),
    "blue-noise": ("Experimental: blue noise", _experiment(inks.ordered)),
    "linear-fast": ("Experimental: linear light, fast", _experiment(_builtin)),
    "linear-soft-colors": (
        "Experimental: linear light, soft colors",
        _experiment(inks.diffuse, colors=_KNEE),
    ),
    "linear-soft-highlights": (
        "Experimental: linear light, soft highlights",
        _experiment(inks.diffuse, highlights=_KNEE),
    ),
    "linear-soft": (
        "Experimental: linear light, soft colors and highlights",
        _experiment(inks.diffuse, highlights=_KNEE, colors=_KNEE),
    ),
    "vivid": ("Experimental: vivid", lambda image: _vivid(image, True)),
    "vivid-plain": ("Experimental: vivid, not darkened", lambda image: _vivid(image, False)),
    "vivid-true": ("Experimental: vivid, true tones", _vivid_true),
    "blend": ("Experimental: half vivid, half linear light", _blend),
}


def dither(image: Image.Image, method: str = DEFAULT_DITHER) -> Image.Image:
    """Quantize an RGB image to the 6-color panel palette (returns mode "P")."""
    return DITHERS[method][1](image)


def page_of(dots: np.ndarray) -> Image.Image:
    """An ink index per pixel, shape (h, w), as the page the panel takes: what `dither`
    returns."""
    page = Image.fromarray(dots.astype(np.uint8), "P")
    page.putpalette(_palette_image().getpalette() or [])
    return page


def proof(dithered: Image.Image) -> Image.Image:
    """A dithered page with its dots in the inks' own colors (`_SATURATED`): how the glass
    is expected to look, for judging a dither on a screen."""
    shown = dithered.copy()
    shown.putpalette([level for ink in _SATURATED for level in ink])
    return shown


def monochrome(image: Image.Image) -> Image.Image:
    """A black and white page onto the panel palette as it is, undithered: the setup screen's
    QR code stops scanning once it is smeared."""
    return image.convert("RGB").quantize(palette=_palette_image(), dither=Image.Dither.NONE)
