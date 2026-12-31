"""Halftoning for a handful of fixed inks, in the terms a printer would use.

Dots of ink mix in the eye as light does, so everything here is linear light, not the
gamma-encoded numbers of an image file. A page can only show what lies between its inks
(their convex hull, the gamut), so a color is first brought inside it, toward the grey
of its own lightness, and only then turned into dots. Asking the dots for a color they
cannot make leaves an error that never settles and smears across the page.

Pure functions of arrays: which inks, and what counts as white, is the caller's. Colors
are linear RGB, shape (n, 3) or (h, w, 3), unless a name says sRGB.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from itertools import combinations

import numpy as np

# Rec. 709 luminance of linear RGB.
_LUMINANCE = np.array([0.2126, 0.7152, 0.0722], np.float32)
# Floyd-Steinberg's weights for the pixel to the right and the three below, as
# (diagonals of `x + 2y` ahead, rows down, share of the error).
_KERNEL = ((1, 0, 7 / 16), (1, 1, 3 / 16), (2, 1, 5 / 16), (3, 1, 1 / 16))
# Rows of a page handled at a time where a whole page of temporaries would be too much.
_BAND = 64
# How near a color has to be to an ink to count as that ink itself.
_EXACT = 1e-6
_TILE = 256  # px, the blue noise's repeat
# A color this little outside a face is on it: float noise along an edge of the gamut
# must not read as a step out of it.
_EDGE = 1e-5
# The lightest grey a fully vivid color is brought toward, as a share of the white ink's
# luminance. At the white ink itself the gamut is a point with no color in it, so a vivid
# color as bright as that would come out white. A guess.
_CEILING = 0.7

Space = Callable[[np.ndarray], np.ndarray]


def linear(srgb: np.ndarray) -> np.ndarray:
    """sRGB levels, 0 to 255, as linear light, 0 to 1."""
    c = np.asarray(srgb, np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def oklab(rgb: np.ndarray) -> np.ndarray:
    """Linear RGB in OKLab (Ottosson, 2020), where equal distances look equally different."""
    lms = rgb @ np.array(
        [
            [0.4122214708, 0.2119034982, 0.0883024619],
            [0.5363325363, 0.6806995451, 0.2817188376],
            [0.0514459929, 0.1073969566, 0.6299787005],
        ],
        np.float32,
    )
    return np.cbrt(lms) @ np.array(
        [
            [0.2104542553, 1.9779984951, 0.0259040371],
            [0.7936177850, -2.4285922050, 0.7827717662],
            [-0.0040720468, 0.4505937099, -0.8086757660],
        ],
        np.float32,
    )


def same(rgb: np.ndarray) -> np.ndarray:
    """Linear RGB as it is: the space the dots themselves mix in."""
    return rgb


def faces(inks: np.ndarray) -> list[tuple[tuple[int, int, int], np.ndarray, float]]:
    """The triangles of the inks' gamut: three ink indices each, with the outward normal
    and offset of its plane, so `normal @ color <= offset` for a color inside."""
    found = []
    points = inks.astype(np.float64)
    for i, j, k in combinations(range(len(points)), 3):
        normal = np.cross(points[j] - points[i], points[k] - points[i])
        normal /= np.linalg.norm(normal)
        side = points @ normal - points[i] @ normal
        above, below = (side > 1e-9).any(), (side < -1e-9).any()
        if above and below:
            continue  # inks on both sides: a cut through the gamut, not a face of it
        sign = -1.0 if above else 1.0
        found.append(((i, j, k), sign * normal, float(sign * (points[i] @ normal))))
    return found


def squeeze(far: np.ndarray, knee: float) -> np.ndarray:
    """How far out something is, where 1 is the limit, brought within it: as it is up to
    `knee`, and from there on eased in, never reaching 1 and never out of order. What a
    plain clip (a `knee` of 1) lands on the same spot stays told apart."""
    if knee >= 1:
        return np.minimum(far, 1)
    span = 1 - knee
    return np.where(far > knee, knee + span * np.tanh((far - knee) / span), far)


def fit(rgb: np.ndarray, inks: np.ndarray, white: np.ndarray, knee: float = 1.0) -> np.ndarray:
    """Colors, shape (n, 3), brought inside the inks' gamut, each toward the grey of its
    own luminance: it keeps its hue and its luminance, and gives up color. A bright one is
    brought toward a darker grey the more vivid it is, down to `_CEILING`, and gives up
    light as well: a bright grey still comes out as the white ink. By default only as much as it has to,
    which lands everything outside on the gamut's edge; a `knee` under 1 starts easing
    them in from that share of the way out to the edge (`squeeze`)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        against = rgb / white
        vivid = np.nan_to_num(1 - against.min(axis=1) / against.max(axis=1))
    ceiling = 1 - (1 - _CEILING) * np.clip(vivid, 0, 1)
    level = np.minimum(np.clip((rgb @ _LUMINANCE) / (white @ _LUMINANCE), 0, 1), ceiling)
    grey = level[:, None] * white
    away = rgb - grey
    far = np.zeros(len(rgb), np.float32)  # 1 at the edge of the gamut, on the way from grey
    # A face at a time: a flat array each, where all eight at once is a slow reduction.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _, face, offset in faces(inks):
            normal = face.astype(np.float32)
            reach = away @ normal
            room = np.maximum(np.float32(offset) - grey @ normal, 0)  # the grey is inside
            np.maximum(far, np.where(reach > _EDGE, reach / room, 0), out=far)
        share = np.where(far > 0, squeeze(far, knee) / far, 1)
    return (grey + share[:, None] * away).astype(np.float32)


def prepared(
    srgb: np.ndarray,
    inks: np.ndarray,
    white: np.ndarray,
    held: tuple[np.ndarray, np.ndarray, float],
    highlights: float = 1.0,
    colors: float = 1.0,
) -> np.ndarray:
    """An sRGB page, shape (h, w, 3), as the linear page the inks are to make.

    `white` is the sRGB level that is to come out as the white ink (index 1): the exposure.
    `held` is an sRGB color of the page, the linear color it must come out as, and how
    fast, in sRGB levels, that hold fades with distance from it - the paper, whose tone
    is not the birds' to move.

    Light past the white ink and color past the gamut are clipped, unless `highlights`
    or `colors` is a knee under 1 to ease them in from (`squeeze`)."""
    gain = inks[1] / linear(white)

    def exposed(levels: np.ndarray) -> np.ndarray:
        light = gain * linear(levels)
        if highlights >= 1:
            return light  # what is too bright is `fit`'s to bring in, color and all
        level = (light @ _LUMINANCE) / (inks[1] @ _LUMINANCE)
        with np.errstate(divide="ignore", invalid="ignore"):
            eased = np.where(level > highlights, squeeze(level, highlights) / level, 1)
        return light * np.expand_dims(eased, -1)

    return _each(srgb, held, lambda seen: fit(exposed(seen), inks, inks[1], colors))


def _each(
    srgb: np.ndarray,
    held: tuple[np.ndarray, np.ndarray, float],
    make: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """The linear page `make` makes of an sRGB one, shape (h, w, 3): `make` takes sRGB
    colors, shape (n, 3), to linear ones. What a pixel comes out as depends on its color
    alone, and a page of paper and plates has far fewer colors than pixels, so each is
    worked out once. `held` (see `prepared`) is kept whatever `make` does to colors."""
    at, target, fade = held
    red, green, blue = (srgb[:, :, c].astype(np.uint32).ravel() for c in range(3))
    packed, where = np.unique(red << 16 | green << 8 | blue, return_inverse=True)
    seen = np.stack([packed >> 16, packed >> 8 & 255, packed & 255], axis=1).astype(np.float32)
    near = np.exp(-np.linalg.norm(seen - at, axis=1) / fade)
    made = make(seen).astype(np.float32)
    return (made + near[:, None] * (target - made))[where].reshape(srgb.shape)


# The corners of the RGB cube, in the order `corners` splits a color over them: black,
# white, red, green, blue, cyan, magenta, yellow.
CORNERS = ((0, 0, 0), (1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0))


def corners(levels: np.ndarray) -> np.ndarray:
    """Colors as levels 0 to 1, shape (n, 3), as shares of the cube's `CORNERS`, shape
    (n, 8), that add up to each: black and white for its tone, the primary of its largest
    channel and the secondary of its two largest for its color. At most four a color."""
    low, high = levels.min(axis=1), levels.max(axis=1)
    middle = levels.sum(axis=1) - low - high
    shares = np.zeros((len(levels), len(CORNERS)), np.float32)
    shares[:, 0], shares[:, 1] = 1 - high, low
    each = np.arange(len(levels))
    shares[each, 2 + levels.argmax(axis=1)] += high - middle
    # The secondary is the one without the smallest channel: cyan has no red.
    shares[each, 5 + levels.argmin(axis=1)] += middle - low
    return shares


def vivid(
    srgb: np.ndarray,
    swatches: np.ndarray,
    white: np.ndarray,
    held: tuple[np.ndarray, np.ndarray, float],
    tone: Space = same,
) -> np.ndarray:
    """An sRGB page, shape (h, w, 3), as a linear page that keeps its color, where
    `prepared` keeps it true: what print software calls a saturation intent.

    Each color is split over the cube's corners (`corners`) by its sRGB levels, `white`
    (see `prepared`) being a level of 1, and is that mix of `swatches`: a linear color,
    one the inks can make, for each of `CORNERS`. A pure color comes out as its swatch
    whole, however far that is from it, and no color falls outside the gamut.

    By default the levels are shares of ink as they stand, which makes mid-tones lighter
    than the light they stand for. A `tone` of `linear` splits by light, which is true."""

    def split(seen: np.ndarray) -> np.ndarray:
        return corners(np.clip(tone(seen) / tone(white), 0, 1).astype(np.float32)) @ swatches

    return _each(srgb, held, split)


def _exact(page: np.ndarray, inks: np.ndarray) -> np.ndarray:
    """Which ink each pixel already is, or -1."""
    found = np.full(page.shape[:2], -1, np.int8)
    for index, ink in enumerate(inks):
        # One channel first: few pixels pass it, and the other two are only asked of those.
        near = np.abs(page[:, :, 0] - ink[0]) < _EXACT
        near[near] = (np.abs(page[near][:, 1:] - ink[1:]) < _EXACT).all(axis=1)
        found[near] = index
    return found


def diffuse(page: np.ndarray, inks: np.ndarray, space: Space = same) -> np.ndarray:
    """Each pixel as the index of the ink nearest it in `space`, its error handed on in
    linear light by Floyd-Steinberg. A pixel that is an ink already stays that ink and
    takes no error, or the dots round a line of text would speckle it: the dark inks lie
    close together.

    A pixel waits only on the one to its left and the three above it, so every pixel with
    the same `x + 2y` can be settled at once. That is one numpy step per diagonal, not one
    Python step per pixel.

    All four neighbors lie on the next three diagonals, the one to the right in the same
    row and the others a row down. So the error owed is kept by diagonal and row, four
    diagonals of it, and handing it on is four slices."""
    height, width = page.shape[:2]
    seen = space(inks)
    fixed = _exact(page, inks)
    out = np.empty((height, width), np.uint8)
    rows = np.arange(height)
    # A spare row takes what falls off the foot; off the sides it lands where no pixel is.
    owed = np.zeros((4, height + 1, 3), np.float32)
    for front in range(width + 2 * (height - 1)):
        top, foot = max(0, (front - width + 2) // 2), min(height - 1, front // 2) + 1
        ys = rows[top:foot]
        xs = front - 2 * ys
        now = front % 4
        want = page[ys, xs] + owed[now, top:foot]
        owed[now] = 0
        gap = space(want)[:, None, :] - seen
        gap *= gap
        pick = (gap[:, :, 0] + gap[:, :, 1] + gap[:, :, 2]).argmin(axis=1)
        held = fixed[ys, xs]
        pick = np.where(held >= 0, held, pick)
        out[ys, xs] = pick
        error = np.where((held >= 0)[:, None], 0, want - inks[pick])
        for ahead, down, weight in _KERNEL:
            owed[(now + ahead) % 4, top + down : foot + down] += error * np.float32(weight)
    return out


def mix(rgb: np.ndarray, inks: np.ndarray) -> np.ndarray:
    """Colors inside the gamut, shape (n, 3), as shares of the inks, shape (n, inks), that
    add up to each: at most four inks a color, the white and one face of the gamut."""
    away = rgb - inks[1]
    best = np.full(len(rgb), -np.inf, np.float32)
    fans = []
    for corners, _, _ in faces(inks):
        if 1 in corners:
            continue
        edges = (inks[list(corners)] - inks[1]).astype(np.float64)
        first, second, third = (away @ np.linalg.inv(edges).astype(np.float32)).T
        white = 1 - (first + second + third)
        inside = np.minimum(np.minimum(first, second), np.minimum(third, white))
        np.maximum(best, inside, out=best)
        fans.append((inside, dict(zip((1, *corners), (white, first, second, third), strict=True))))
    # By ink, so each is a flat array to add to. A color is its best tetrahedron's alone.
    shares = np.zeros((len(inks), len(rgb)), np.float32)
    taken = np.zeros(len(rgb), bool)
    for inside, weights in fans:
        mine = (inside == best) & ~taken
        taken |= mine
        for ink, weight in weights.items():
            shares[ink] += np.where(mine, np.maximum(weight, 0), 0)
    return (shares / shares.sum(axis=0)).T


@functools.cache
def blue_noise(size: int = _TILE) -> np.ndarray:
    """A square of thresholds, 0 to 1, each value once, with its energy in the high
    frequencies: neighbours differ, so the dots it places spread out instead of clumping.
    White noise shaped in frequency space, so it wraps and tiles, then ranked."""
    rng = np.random.default_rng(0)
    freq = np.hypot(*np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size)))
    shaped = np.fft.ifft2(np.fft.fft2(rng.normal(size=(size, size))) * freq).real
    rank = shaped.ravel().argsort().argsort().reshape(size, size)
    return ((rank + 0.5) / size**2).astype(np.float32)


def ordered(page: np.ndarray, inks: np.ndarray) -> np.ndarray:
    """Each pixel as an ink index, by threshold: its color's shares of the inks, stacked
    from the darkest ink up, against `blue_noise` at that pixel. No pixel affects another."""
    height, width = page.shape[:2]
    stack = np.argsort(inks @ _LUMINANCE)
    noise = blue_noise()
    level = noise[np.ix_(np.arange(height) % len(noise), np.arange(width) % len(noise))]
    out = np.empty((height, width), np.uint8)
    for top in range(0, height, _BAND):
        rows = page[top : top + _BAND]
        shares = mix(rows.reshape(-1, 3), inks)
        under = level[top : top + _BAND].ravel()
        filled = np.zeros(len(under), np.float32)
        chosen = np.zeros(len(under), np.uint8)
        for ink in stack[:-1]:
            filled += shares[:, ink]
            chosen += filled <= under
        out[top : top + len(rows)] = stack[chosen].reshape(len(rows), width)
    return out
