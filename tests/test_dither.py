"""What the panel's dither lays for a flat color: the share of each ink, in the driver's
order (black, white, yellow, red, blue, green)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from fugleramme.render.dither import _fitted, dither
from fugleramme.render.paper import PANEL_PAPER

BLACK, WHITE, YELLOW, RED, BLUE, GREEN = range(6)


def _inks(color: tuple[int, int, int]) -> np.ndarray:
    dots = np.asarray(dither(Image.new("RGB", (64, 64), color)))
    return np.bincount(dots.ravel(), minlength=6) / dots.size


@pytest.mark.parametrize(
    ("color", "ink"),
    [
        ((0, 0, 0), BLACK),
        ((255, 255, 255), WHITE),
        ((255, 255, 0), YELLOW),
        ((255, 0, 0), RED),
        ((0, 0, 255), BLUE),
        ((0, 255, 0), GREEN),
    ],
)
def test_a_pure_color_with_an_ink_of_its_own_is_that_ink_whole(color, ink):
    assert _inks(color)[ink] == 1


def test_bare_paper_is_white_ink_with_a_little_yellow():
    assert _inks(PANEL_PAPER) == pytest.approx([0, 0.961, 0.039, 0, 0, 0], abs=0.005)


def test_a_grey_is_a_mix_of_every_color():
    assert _inks((128, 128, 128)) == pytest.approx([0.01, 0.18, 0.04, 0.19, 0.34, 0.25], abs=0.03)


def test_a_brown_is_red_and_green_with_no_yellow():
    assert _inks((150, 105, 60))[[RED, GREEN, YELLOW]] == pytest.approx([0.56, 0.35, 0], abs=0.03)


def test_green_artwork_is_mostly_the_green_ink():
    assert _inks((120, 145, 85))[GREEN] > 0.7


def test_a_pure_cyan_is_the_blue_and_the_green_ink_in_halves():
    """No ink is cyan, and a color stronger than any mix of the inks used to come out
    white."""
    assert _inks((0, 255, 255))[[BLUE, GREEN]] == pytest.approx([0.5, 0.5], abs=0.03)


def test_a_pure_magenta_is_the_red_and_the_blue_ink_in_halves():
    assert _inks((255, 0, 255))[[RED, BLUE]] == pytest.approx([0.5, 0.5], abs=0.03)


def test_a_pale_cyan_keeps_its_color():
    blue, green = _inks((128, 255, 255))[[BLUE, GREEN]]
    assert blue > 0.15 and green > 0.15


def test_the_paper_and_a_halo_s_tones_are_not_fitted():
    """A halo is levelled to within 12 levels of the paper, and rings its bird if its tone
    moves apart from the paper's."""
    tones = [(233, 225, 202), (237, 222, 210), (226, 218, 195), (233, 225, 190), (245, 225, 202)]
    page = Image.fromarray(np.array([tones], np.uint8))
    assert np.asarray(_fitted(page)).tolist() == [[list(tone) for tone in tones]]
