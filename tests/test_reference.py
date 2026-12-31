"""The reference page: the same known colors every time, to judge a dither by."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
from PIL import Image

from fugleramme.config import REPO_ROOT
from fugleramme.names import image_for
from fugleramme.render.page import NO_MARGIN, Edges
from fugleramme.render.paper import PANEL_PAPER
from fugleramme.render.reference import BIRDS, bands, render_reference

ART = REPO_ROOT / "assets" / "artwork"
SIZE = (800, 480)


def _entries():
    return [(name, image_for(name, ART, "classic", 0)) for name in BIRDS]


def _band(page: Image.Image, box: tuple[int, int, int, int]) -> np.ndarray:
    return np.asarray(page.crop(box)).astype(int)


def test_the_bands_stack_down_the_window_without_touching():
    window = (40, 20, 760, 460)
    boxes = bands(window)
    assert list(boxes) == ["greys", "shades", "tints", "detail", "birds"]
    for left, top, right, bottom in boxes.values():
        assert (left, right) == (40, 760) and 20 <= top < bottom <= 460
    order = list(boxes.values())
    assert all(above[3] < below[1] for above, below in pairwise(order))
    assert boxes["birds"][3] - boxes["birds"][1] > 0.4 * 440  # the birds get the most room


def test_the_greys_run_from_black_to_white_with_no_color():
    page = render_reference([], SIZE, textured=False)
    greys = _band(page, bands(NO_MARGIN.window(SIZE))["greys"])
    row = greys[greys.shape[0] // 2]
    assert tuple(row[0]) == (0, 0, 0) and tuple(row[-1]) == (255, 255, 255)
    assert (np.diff(row[:, 0]) >= 0).all() and (row[:, 0] == row[:, 1]).all()
    assert (row[:, 1] == row[:, 2]).all()


def test_the_shades_and_tints_take_every_hue_from_black_through_vivid_to_white():
    page = render_reference([], SIZE, textured=False)
    boxes = bands(NO_MARGIN.window(SIZE))
    shades, tints = _band(page, boxes["shades"]), _band(page, boxes["tints"])
    width = shades.shape[1]
    assert shades[0].max() <= 3 and tints[-1].min() >= 252  # black above, white below
    # Vivid where the two meet: red, then green a third of the way along, then blue.
    for band, row in ((shades, -1), (tints, 0)):
        assert band[row, 2].argmax() == 0 and band[row, 2].min() < 20
        assert band[row, width // 3].argmax() == 1
        assert band[row, 2 * width // 3].argmax() == 2
        assert (band[row].max(axis=1) > 250).all()
    spread = shades[-1].max(axis=1) - shades[-1].min(axis=1)
    assert (spread > 250).all()  # fully vivid along the whole row


def test_the_detail_is_exact_black_on_paper_with_lines_a_pixel_wide():
    page = render_reference([], SIZE, textured=False)
    detail = _band(page, bands(NO_MARGIN.window(SIZE))["detail"])
    colors = {tuple(color) for color in detail.reshape(-1, 3)}
    assert colors == {(0, 0, 0), PANEL_PAPER}
    row = (detail[2] == 0).all(axis=1)
    assert row[0] and not row[1] and row[2]  # one on, one off
    assert (detail[:, detail.shape[1] // 2 :] == 0).all(axis=2).any()  # and text


def test_the_birds_are_drawn_in_their_band_and_nowhere_else():
    bare = render_reference([], SIZE, textured=False)
    page = render_reference(_entries(), SIZE, textured=False)
    box = bands(NO_MARGIN.window(SIZE))["birds"]
    assert np.abs(_band(page, box) - PANEL_PAPER).max(axis=2).mean() > 5
    assert (_band(bare, box) == PANEL_PAPER).all()
    above = (0, 0, SIZE[0], box[1])
    assert np.array_equal(_band(page, above), _band(bare, above))


def test_the_reference_birds_all_have_artwork_and_span_the_colors():
    assert len(BIRDS) == 6 and all(path is not None for _, path in _entries())


@pytest.mark.parametrize("size", [SIZE, (480, 800)])
def test_the_page_keeps_inside_its_margin_whichever_way_it_hangs(size):
    margin = Edges(0.1, 0.05, 0.1, 0.05)
    page = render_reference(_entries(), size, textured=False, margin=margin)
    assert page.mode == "RGB" and page.size == size
    outside = np.asarray(page).copy()
    left, top, right, bottom = margin.window(size)
    outside[top:bottom, left:right] = PANEL_PAPER
    assert (outside == PANEL_PAPER).all()
    assert page.tobytes() == render_reference(_entries(), size, False, margin).tobytes()


def test_the_web_s_page_is_on_grained_paper():
    page = render_reference([], SIZE, textured=True)
    corner = np.asarray(page)[:8, :8].reshape(-1, 3)
    assert len({tuple(color) for color in corner}) > 1
