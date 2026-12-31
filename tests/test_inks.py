"""The printer's halftoning the experimental dithers are built from: each step on arrays
small enough to check by hand."""

from __future__ import annotations

import numpy as np
import pytest

from fugleramme.render import inks

# Black, white, yellow, red, blue, green: Pimoroni's measure of the Spectra 6 inks.
INKS = inks.linear(
    np.array(
        [[0, 0, 0], [161, 164, 165], [208, 190, 71], [156, 72, 75], [61, 59, 94], [58, 91, 70]]
    )
)
WHITE = INKS[1]
_FS = ((0, 1, 7 / 16), (1, -1, 3 / 16), (1, 0, 5 / 16), (1, 1, 1 / 16))


def _inside(rgb: np.ndarray, slack: float = 1e-5) -> np.ndarray:
    planes = inks.faces(INKS)
    return np.all([rgb @ normal <= offset + slack for _, normal, offset in planes], axis=0)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def _blend(*shares: float) -> np.ndarray:
    """A color made of the inks in these shares."""
    return (np.array(shares, np.float32) @ INKS).astype(np.float32)


def _plainly_diffused(page: np.ndarray) -> np.ndarray:
    """Floyd-Steinberg as it is written down: pixel by pixel, row by row."""
    work = page.astype(np.float32)
    height, width = work.shape[:2]
    out = np.empty((height, width), np.uint8)
    for y in range(height):
        for x in range(width):
            want = work[y, x].copy()
            out[y, x] = ((want - INKS) ** 2).sum(axis=1).argmin()
            for down, across, weight in _FS:
                if y + down < height and 0 <= x + across < width:
                    work[y + down, x + across] += (want - INKS[out[y, x]]) * np.float32(weight)
    return out


def test_linear_light_is_the_srgb_curve_undone():
    assert inks.linear(np.array([0, 255])) == pytest.approx([0, 1])
    assert inks.linear(np.array([10])) == pytest.approx([10 / 255 / 12.92])  # the toe
    assert inks.linear(np.array([188])) == pytest.approx([0.5029], abs=1e-4)  # half the light


def test_oklab_puts_white_at_full_lightness_with_no_color_and_black_at_none():
    assert inks.oklab(np.ones(3, np.float32)) == pytest.approx([1, 0, 0], abs=1e-3)
    assert inks.oklab(np.zeros(3, np.float32)) == pytest.approx([0, 0, 0], abs=1e-6)
    red = inks.oklab(np.array([1, 0, 0], np.float32))
    assert red == pytest.approx([0.628, 0.225, 0.126], abs=1e-3)  # Ottosson's own figures


def test_the_gamut_is_closed_and_holds_every_ink():
    planes = inks.faces(INKS)
    assert len(planes) == 8  # six corners, every one of them on the outside
    assert _inside(INKS).all() and _inside(INKS.mean(axis=0))
    assert not _inside(np.array([1.0, 0.0, 0.0]))  # a red no ink here can make
    assert {index for corners, _, _ in planes for index in corners} == set(range(6))


def test_a_color_the_inks_can_make_is_left_alone():
    made = np.array([_blend(0.2, 0.5, 0.1, 0.1, 0.05, 0.05), _blend(0, 0.96, 0.04, 0, 0, 0)])
    assert inks.fit(made, INKS, WHITE) == pytest.approx(made, abs=1e-6)
    assert inks.fit(INKS, INKS, WHITE) == pytest.approx(INKS, abs=1e-6)


def test_a_color_the_inks_cannot_make_gives_up_color_and_keeps_its_lightness():
    vivid = np.array([[0.30, 0.02, 0.02], [0.02, 0.20, 0.02], [0.02, 0.02, 0.30]], np.float32)
    assert not _inside(vivid).any()
    fitted = inks.fit(vivid, INKS, WHITE)
    assert _inside(fitted).all()
    assert _luminance(fitted) == pytest.approx(_luminance(vivid), abs=1e-6)
    # Toward its own grey and no further: still the same side of grey, channel by channel.
    grey = (_luminance(vivid) / _luminance(WHITE))[:, None] * WHITE
    assert (np.sign(fitted - grey) == np.sign(vivid - grey)).all()
    assert (np.abs(fitted - grey) < np.abs(vivid - grey)).all()


def test_nothing_comes_out_brighter_than_the_white_ink():
    bright = np.array([WHITE * 3, [0.9, 0.8, 0.5]], np.float32)
    fitted = inks.fit(bright, INKS, WHITE)
    assert _inside(fitted).all()
    assert fitted[0] == pytest.approx(WHITE, abs=1e-6)


def test_a_page_is_exposed_so_the_given_white_is_the_white_ink_and_the_paper_is_held():
    paper = np.array([233, 225, 202], np.float32)
    mix = _blend(0, 0.96, 0.04, 0, 0, 0)
    srgb = np.array([[[208, 209, 210], [233, 225, 202], [0, 0, 0], [104, 105, 105]]], np.uint8)
    page = inks.prepared(srgb, INKS, np.array([208, 209, 210], np.float32), (paper, mix, 4.0))
    assert page[0, 0] == pytest.approx(WHITE, abs=1e-4)  # but for the last of the paper's hold
    assert page[0, 1] == pytest.approx(mix, abs=1e-6)
    assert page[0, 2] == pytest.approx([0, 0, 0], abs=1e-6)
    # Half the level is about a fifth of the light: the scale is of light, not of levels.
    share = inks.linear(srgb[0, 3]) / inks.linear(srgb[0, 0])
    assert share == pytest.approx(0.22, abs=0.005)
    assert page[0, 3] == pytest.approx(WHITE * share, abs=1e-3)


def test_the_diagonal_sweep_is_floyd_steinberg_pixel_for_pixel():
    rng = np.random.default_rng(1)
    shares = rng.dirichlet(np.ones(6), size=(11, 17)).astype(np.float32)
    page = (shares @ INKS).astype(np.float32)
    assert (inks.diffuse(page, INKS) == _plainly_diffused(page)).all()
    tall = page.transpose(1, 0, 2)  # taller than wide: the sweep's other corner case
    assert (inks.diffuse(tall, INKS) == _plainly_diffused(tall)).all()


@pytest.mark.parametrize("space", [inks.same, inks.oklab])
def test_a_flat_color_diffuses_into_dots_that_average_back_to_it(space):
    color = _blend(0.1, 0.6, 0.1, 0.1, 0.05, 0.05)
    dots = inks.diffuse(np.tile(color, (96, 96, 1)), INKS, space)
    assert INKS[dots].reshape(-1, 3).mean(axis=0) == pytest.approx(color, abs=4e-3)


def test_a_pixel_that_is_an_ink_stays_that_ink_whatever_is_beside_it():
    page = np.tile(_blend(0.3, 0.3, 0, 0, 0.2, 0.2), (24, 24, 1))  # dark, so its error is too
    page[8:16, 8:16] = INKS[0]  # a block of text
    page[20, :] = INKS[3]
    dots = inks.diffuse(page, INKS)
    assert (dots[8:16, 8:16] == 0).all() and (dots[20] == 3).all()
    assert len(np.unique(dots)) > 2  # the rest is still dithered


def test_a_color_splits_into_shares_of_the_inks_that_add_up_to_it():
    rng = np.random.default_rng(2)
    made = (rng.dirichlet(np.ones(6), size=200).astype(np.float32) @ INKS).astype(np.float32)
    shares = inks.mix(made, INKS)
    assert (shares >= 0).all() and shares.sum(axis=1) == pytest.approx(1, abs=1e-5)
    assert shares @ INKS == pytest.approx(made, abs=1e-5)
    assert ((shares > 1e-6).sum(axis=1) <= 4).all()
    assert inks.mix(INKS, INKS) == pytest.approx(np.eye(6), abs=1e-5)


def test_the_blue_noise_is_every_threshold_once_and_quiet_at_low_frequencies():
    noise = inks.blue_noise()
    assert noise is inks.blue_noise()  # made once
    size = len(noise)
    assert noise.shape == (size, size) and 0 < noise.min() and noise.max() < 1
    assert len(np.unique(noise)) == size**2
    power = np.abs(np.fft.fft2(noise - noise.mean())) ** 2
    freq = np.hypot(*np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size)))
    assert power[(freq > 0) & (freq < 0.1)].mean() < 0.1 * power[freq > 0.3].mean()


def test_a_flat_color_thresholds_into_dots_that_average_back_to_it():
    color = _blend(0.1, 0.6, 0.1, 0.1, 0.05, 0.05)
    dots = inks.ordered(np.tile(color, (256, 256, 1)), INKS)
    assert INKS[dots].reshape(-1, 3).mean(axis=0) == pytest.approx(color, abs=1e-3)
    assert (inks.ordered(np.tile(INKS[0], (8, 8, 1)), INKS) == 0).all()


def test_thresholding_a_pixel_does_not_depend_on_its_neighbours():
    rng = np.random.default_rng(3)
    page = (rng.dirichlet(np.ones(6), size=(70, 40)).astype(np.float32) @ INKS).astype(np.float32)
    whole = inks.ordered(page, INKS)
    changed = page.copy()
    changed[:35] = INKS[2]
    assert (inks.ordered(changed, INKS)[35:] == whole[35:]).all()


def test_a_squeeze_leaves_what_is_under_the_knee_and_eases_the_rest_in_under_one():
    far = np.array([0, 0.3, 0.7, 0.9, 1.0, 1.5, 4.0, np.inf], np.float32)
    eased = inks.squeeze(far, 0.7)
    assert eased[:3] == pytest.approx(far[:3])
    assert (np.diff(eased[2:]) >= 0).all() and (np.diff(eased[2:6]) > 0).all()  # order kept
    assert (eased[3:] < far[3:]).all() and eased.max() == pytest.approx(1)
    assert eased[3] - eased[2] == pytest.approx(0.2, abs=0.04)  # no kink at the knee


def test_a_squeeze_with_its_knee_at_one_is_a_plain_clip():
    far = np.array([0, 0.5, 1, 1.5, np.inf], np.float32)
    assert inks.squeeze(far, 1.0) == pytest.approx([0, 0.5, 1, 1, 1])


def test_a_soft_fit_tells_apart_colors_a_hard_one_lands_on_the_same_spot():
    grey = WHITE * 0.3
    red = _blend(0, 0, 0, 1, 0, 0)
    toward = red - _luminance(red) / _luminance(WHITE) * WHITE  # redder, no lighter
    edge = np.abs(inks.fit((grey + toward * 9)[None], INKS, WHITE)[0] - grey).max()
    edge /= np.abs(toward).max()  # how much of `toward` the inks can make
    vivid = np.array([grey + toward * edge * past for past in (1.1, 1.4)], np.float32)
    assert not _inside(vivid, slack=0).any()
    hard = inks.fit(vivid, INKS, WHITE)
    soft = inks.fit(vivid, INKS, WHITE, knee=0.7)
    assert hard[0] == pytest.approx(hard[1], abs=1e-5)  # both on the gamut's edge
    assert np.abs(soft[1] - grey).max() > np.abs(soft[0] - grey).max() + 1e-3
    assert _inside(soft).all()
    assert _luminance(soft) == pytest.approx(_luminance(vivid), abs=1e-5)
    # A mild color, well inside, is not touched by either.
    mild = np.array([grey + toward * edge * 0.5], np.float32)
    assert inks.fit(mild, INKS, WHITE, knee=0.7) == pytest.approx(mild, abs=1e-6)


def test_a_page_s_highlights_can_be_eased_in_under_the_white_ink():
    paper = np.array([233, 225, 202], np.float32)
    mix = _blend(0, 0.96, 0.04, 0, 0, 0)
    white = np.array([208, 209, 210], np.float32)
    srgb = np.array([[[255, 255, 255], [225, 226, 227], [233, 225, 202], [90, 91, 91]]], np.uint8)
    hard = inks.prepared(srgb, INKS, white, (paper, mix, 4.0))
    soft = inks.prepared(srgb, INKS, white, (paper, mix, 4.0), highlights=0.7)
    assert _luminance(hard[0, 0]) == pytest.approx(_luminance(hard[0, 1]), abs=1e-4)  # both clipped
    assert _luminance(soft[0, 0]) > _luminance(soft[0, 1]) + 0.005  # still told apart
    assert _luminance(soft[0, 0]) <= _luminance(WHITE) + 1e-5
    assert soft[0, 2] == pytest.approx(mix, abs=1e-5)  # the paper is held all the same
    assert soft[0, 3] == pytest.approx(hard[0, 3], abs=1e-5)  # under the knee: as it was


def test_a_vivid_color_brighter_than_the_white_ink_keeps_color_and_gives_up_light():
    # Its own grey would be the white ink, the one point of the gamut with no color at all.
    yellow = np.array([[1.5, 1.5, 0.0]], np.float32)
    assert _luminance(yellow)[0] > _luminance(WHITE)
    fitted = inks.fit(yellow, INKS, WHITE)
    assert _inside(fitted).all()
    shares = inks.mix(fitted, INKS)[0]
    assert shares[1] < 0.7 and shares[2] + shares[5] > 0.3  # yellow and green, not white
    assert fitted[0, 2] < fitted[0, :2].min() - 0.05  # still yellow: little blue
    # A grey that bright has no color to keep, and is the white ink as before.
    assert inks.fit(WHITE[None] * 1.5, INKS, WHITE)[0] == pytest.approx(WHITE, abs=1e-5)


def test_a_page_s_bright_vivid_colors_are_not_exposed_away_to_white():
    paper = np.array([233, 225, 202], np.float32)
    held = (paper, _blend(0, 0.96, 0.04, 0, 0, 0), 4.0)
    srgb = np.array([[[255, 255, 0], [0, 255, 0], [0, 255, 255]]], np.uint8)
    page = inks.prepared(srgb, INKS, np.array([208, 209, 210], np.float32), held)
    assert (inks.mix(page[0], INKS)[:, 1] < 0.75).all()


def test_a_color_splits_over_the_corners_of_the_rgb_cube_it_lies_between():
    black, white, red, green, blue, cyan, magenta, yellow = np.eye(8)
    levels = np.array(inks.CORNERS, np.float32)
    assert inks.corners(levels) == pytest.approx(np.eye(8))  # a corner is itself
    split = inks.corners(
        np.array(
            [[0.5, 0.5, 0.5], [1, 0.5, 0], [0.5, 1, 1], [0.2, 0, 0.6], [0, 0.5, 0]], np.float32
        )
    )
    assert split[0] == pytest.approx((black + white) / 2)  # a grey: no color in it
    assert split[1] == pytest.approx((red + yellow) / 2)  # orange
    assert split[2] == pytest.approx((white + cyan) / 2)  # a pale cyan
    assert split[3] == pytest.approx(0.4 * black + 0.4 * blue + 0.2 * magenta)
    assert split[4] == pytest.approx((black + green) / 2)  # a dark green


def test_the_corners_a_color_splits_over_add_back_up_to_it():
    rng = np.random.default_rng(4)
    levels = rng.random((500, 3)).astype(np.float32)
    split = inks.corners(levels)
    assert (split >= 0).all() and split.sum(axis=1) == pytest.approx(1, abs=1e-6)
    assert ((split > 1e-6).sum(axis=1) <= 4).all()
    assert split @ np.array(inks.CORNERS, np.float32) == pytest.approx(levels, abs=1e-6)


def test_a_vivid_page_is_each_color_s_corners_in_the_swatches_given_for_them():
    swatches = np.array([INKS[0], INKS[1], INKS[3], INKS[5], INKS[4], INKS[4], INKS[3], INKS[2]])
    paper = np.array([233, 225, 202], np.float32)
    mix = _blend(0, 0.96, 0.04, 0, 0, 0)
    white = np.array([208, 209, 210], np.float32)
    srgb = np.array(
        [
            [
                [255, 255, 0],
                [104, 0, 0],
                [255, 255, 255],
                [208, 209, 210],
                [233, 225, 202],
                [0, 0, 0],
            ]
        ],
        np.uint8,
    )
    page = inks.vivid(srgb, swatches, white, (paper, mix, 4.0))
    assert page.shape == (1, 6, 3) and page.dtype == np.float32
    assert page[0, 0] == pytest.approx(INKS[2], abs=1e-6)  # pure yellow: the yellow swatch
    assert page[0, 1] == pytest.approx(INKS[3] / 2, abs=1e-6)  # half the level, half the red
    assert page[0, 2] == pytest.approx(WHITE, abs=1e-6)  # past the given white: white
    assert page[0, 3] == pytest.approx(WHITE, abs=1e-4)  # but for the last of the paper's hold
    assert page[0, 4] == pytest.approx(mix, abs=1e-6)  # the paper, held
    assert page[0, 5] == pytest.approx([0, 0, 0], abs=1e-9)
    assert _inside(page[0]).all()  # mixes of the inks: nothing to bring in


def test_a_vivid_page_can_split_a_color_by_its_light_and_not_its_level():
    swatches = np.array([INKS[0], INKS[1], INKS[3], INKS[5], INKS[4], INKS[4], INKS[3], INKS[2]])
    held = (np.array([233, 225, 202], np.float32), _blend(0, 0.96, 0.04, 0, 0, 0), 4.0)
    white = np.array([208, 209, 210], np.float32)
    srgb = np.array([[[104, 0, 0], [255, 255, 0], [104, 105, 105]]], np.uint8)
    page = inks.vivid(srgb, swatches, white, held, tone=inks.linear)
    share = inks.linear(np.array([104.0])) / inks.linear(np.array([208.0]))
    assert share == pytest.approx(0.215, abs=0.01)  # half the level is a fifth of the light
    assert page[0, 0] == pytest.approx(INKS[3] * share, abs=1e-5)
    assert page[0, 1] == pytest.approx(INKS[2], abs=1e-6)  # a pure color is its swatch still
    assert page[0, 2] == pytest.approx(WHITE * 0.22, abs=3e-3)
