"""The panel's test charts: pages a panel is measured by, so each patch has to hold
exactly the dots its label says."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from fugleramme.render.charts import (
    CHARTS,
    INKS,
    PATCHES,
    chart,
    checker,
    compared,
    cover,
    layout,
    sheet,
)
from fugleramme.render.dither import DEFAULT_DITHER, DITHERS, dither
from fugleramme.render.paper import PANEL_PAPER

SIZE = (800, 480)


def _drawn(size: tuple[int, int]) -> Image.Image:
    """A stand-in for the reference page: paper with a ramp of color across it."""
    page = np.empty((size[1], size[0], 3), np.uint8)
    page[:] = PANEL_PAPER
    page[size[1] // 3 :, :, 0] = np.linspace(0, 255, size[0])
    return Image.fromarray(page)


def _patch(dots: np.ndarray, box: tuple[int, int, int, int], inset: int = 4) -> np.ndarray:
    top, left, bottom, right = box
    return dots[top + inset : bottom - inset, left + inset : right - inset]


def _shares(dots: np.ndarray) -> np.ndarray:
    return np.bincount(dots.ravel(), minlength=6) / dots.size


def test_the_inks_are_named_in_the_panel_s_own_order():
    assert INKS == ("black", "white", "yellow", "red", "blue", "green")


@pytest.mark.parametrize("cell", [1, 2, 4, 8])
def test_a_checker_is_half_of_each_ink_in_squares_of_its_cell(cell):
    dots = checker(0, 1, cell)(64, 64)
    assert _shares(dots)[:2] == pytest.approx([0.5, 0.5])
    assert (dots[:cell, :cell] == dots[0, 0]).all()
    assert dots[0, cell] != dots[0, 0] and dots[cell, 0] != dots[0, 0]
    assert dots[cell, cell] == dots[0, 0]


@pytest.mark.parametrize("share", [0, 0.1, 0.5, 0.9, 1])
def test_a_cover_is_that_share_of_the_ink_on_white_spread_evenly(share):
    dots = cover(4, share)(256, 256)
    assert _shares(dots)[4] == pytest.approx(share, abs=1e-4)
    assert set(np.unique(dots)) <= {1, 4}
    quarters = [dots[y : y + 128, x : x + 128] for y in (0, 128) for x in (0, 128)]
    assert [_shares(q)[4] for q in quarters] == pytest.approx([share] * 4, abs=0.02)


def test_the_layout_is_a_grid_of_patches_inside_the_page_that_do_not_touch():
    rows = [[("a", cover(0, 1)), ("b", cover(2, 1)), ("c", cover(3, 1))], [("d", cover(4, 1))]]
    boxes = layout(SIZE, rows)
    assert [label for label, _ in boxes] == ["a", "b", "c", "d"]
    for _, (top, left, bottom, right) in boxes:
        assert 0 < top < bottom < SIZE[1] and 0 < left < right < SIZE[0]
    (_, a), (_, b), (_, _c), (_, d) = boxes
    assert a[3] < b[1] and a[2] < d[0]  # a gap across and down, for the label
    assert (a[2] - a[0], a[3] - a[1]) == (b[2] - b[0], b[3] - b[1])  # one size of patch


def test_a_sheet_fills_each_patch_and_writes_its_label_in_black_on_white():
    rows = [[("yellow", cover(2, 1)), ("red", cover(3, 1))], [("half", checker(4, 5, 1))]]
    dots = sheet(SIZE, rows)
    assert dots.shape == (SIZE[1], SIZE[0]) and dots.dtype == np.uint8
    (_, yellow), (_, red), (_, half) = layout(SIZE, rows)
    assert (_patch(dots, yellow) == 2).all() and (_patch(dots, red) == 3).all()
    assert _shares(_patch(dots, half))[4:6] == pytest.approx([0.5, 0.5], abs=0.01)
    outside = dots.copy()
    for _, (top, left, bottom, right) in layout(SIZE, rows):
        outside[top:bottom, left:right] = 1
    assert set(np.unique(outside)) == {0, 1}  # labels and outlines, nothing dithered
    below = outside[yellow[2] + 3 : half[0] - 3, yellow[1] : yellow[3]]
    assert (below == 0).any()  # the label is there
    assert (outside[half[0] - 3] == 1).all()  # and stops short of the next row's patch


def test_the_charts_cover_the_inks_their_mixes_how_they_bleed_and_how_they_build_up():
    assert list(PATCHES) == ["mixes", "bleed", "ramps"]
    labels = {name: [label for row in rows for label, _ in row] for name, rows in PATCHES.items()}
    assert len(labels["mixes"]) == 15 and "black + white" in labels["mixes"]
    assert "blue + green" in labels["mixes"]
    assert labels["bleed"][:4] == ["black 1 px", "black 2 px", "black 4 px", "black 8 px"]
    assert len(labels["bleed"]) == 20 and not any("white" in label for label in labels["bleed"])
    assert labels["ramps"][:3] == ["black 0%", "black 10%", "black 20%"]
    assert len(labels["ramps"]) == 55 and labels["ramps"][-1] == "green 100%"


def test_a_ramp_s_patches_hold_the_share_of_ink_they_are_labelled_with():
    size = (1600, 1200)
    dots = sheet(size, PATCHES["ramps"])
    for label, box in layout(size, PATCHES["ramps"]):
        name, percent = label.split()
        inside = _patch(dots, box)
        assert _shares(inside)[INKS.index(name)] == pytest.approx(int(percent[:-1]) / 100, abs=0.02)


def test_the_dithers_are_compared_four_to_a_page_on_the_same_reference_page():
    pages = compared(SIZE, _drawn)
    experiments = [key for key in DITHERS if key != DEFAULT_DITHER]
    assert len(pages) == -(-len(experiments) // 3)  # three to a page beside the standard one
    shown = [key for keys, _ in pages for key in keys]
    assert [key for key in shown if key != DEFAULT_DITHER] == experiments
    for keys, page in pages:
        assert keys[0] == DEFAULT_DITHER and 2 <= len(keys) <= 4
        assert page.mode == "P" and page.size == SIZE and len(page.palette.colors) == 6
    # Every quarter is the same half-size reference page, each through its own dither.
    keys, page = pages[0]
    dots = np.asarray(page)
    half = _drawn((SIZE[0] // 2, SIZE[1] // 2))
    corners = [(0, 0), (SIZE[0] // 2, 0), (0, SIZE[1] // 2), (SIZE[0] // 2, SIZE[1] // 2)]
    for key, (left, top) in zip(keys, corners, strict=True):
        quarter = dots[top : top + SIZE[1] // 2, left : left + SIZE[0] // 2]
        own = np.asarray(dither(half, key))
        assert (quarter[60:] == own[60:]).all()  # under the strip its name is written on
        assert set(np.unique(quarter[:12])) <= {0, 1}  # the name, black on white


def test_the_table_offers_every_chart_and_comparison_under_a_label_that_says_what_is_on_it():
    pages = compared(SIZE, _drawn)
    assert list(CHARTS) == [*PATCHES, *(f"compare-{at}" for at in range(1, len(pages) + 1))]
    assert CHARTS["mixes"] == "Ink mixes" and CHARTS["ramps"] == "Ink ramps"
    assert CHARTS["compare-1"] == "Side by side: Standard / linear light / perceptual / blue noise"
    assert all(
        label.startswith("Side by side: Standard / ") for key, label in CHARTS.items() if "-" in key
    )


@pytest.mark.parametrize("key", list(CHARTS))
def test_every_chart_is_a_page_for_the_glass_at_the_size_asked(key):
    page = chart(key, SIZE, _drawn)
    assert page.mode == "P" and page.size == SIZE and len(page.palette.colors) == 6
    assert page.tobytes() == chart(key, SIZE, _drawn).tobytes()


def test_a_chart_is_its_patches_and_a_comparison_its_page():
    assert np.array_equal(np.asarray(chart("bleed", SIZE, _drawn)), sheet(SIZE, PATCHES["bleed"]))
    second = compared(SIZE, _drawn)[1][1]
    assert chart("compare-2", SIZE, _drawn).tobytes() == second.tobytes()
