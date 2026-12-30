"""The panel's tone: what `dither` makes of the birds before it reduces them, and
that the paper never moves with it."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from fugleramme.render.dither import _CONTRAST, _LIFT, _LUMA, _PIVOT, Tone, _pop, _toned, dither
from fugleramme.render.paper import PANEL_PAPER

_BIRD = (150, 110, 70)


def _page() -> Image.Image:
    """Bare panel paper with a block of one bird colour in the middle."""
    page = Image.new("RGB", (96, 96), PANEL_PAPER)
    page.paste(_BIRD, (32, 32, 64, 64))
    return page


def _bird(tone: Tone) -> tuple[int, ...]:
    return _pop(_page(), tone).getpixel((48, 48))


def _luma(rgb) -> float:
    return sum(weight * channel for weight, channel in zip(_LUMA, rgb, strict=True))


def test_the_default_tone_is_the_calibration_the_dither_always_had():
    lift, contrast = (0.887, 0.906, 0.950), 1.15
    expected = [_PIVOT + (value * lift[c] - _PIVOT) * contrast for c, value in enumerate(_BIRD)]
    assert _toned(_BIRD, Tone()) == pytest.approx(expected)


def test_the_default_tone_rounds_to_the_same_pixel_for_every_colour():
    """Saturation at 1 is arithmetic, not a skipped step, so its float dust must never
    reach a pixel: an updated frame has to dither the page it always did."""
    levels = np.arange(256, dtype=np.uint8)
    rgb = np.meshgrid(levels, levels, levels, indexing="ij")
    before = [_PIVOT + (channel * _LIFT[c] - _PIVOT) * _CONTRAST for c, channel in enumerate(rgb)]
    for toned, was in zip(_toned(rgb, Tone()), before, strict=True):
        assert (np.rint(toned) == np.rint(was)).all()


def test_brightness_scales_the_three_lifts_together():
    toned = _toned(_BIRD, Tone(brightness=1.2))
    expected = [_PIVOT + (v * (_LIFT[c] * 1.2) - _PIVOT) * _CONTRAST for c, v in enumerate(_BIRD)]
    assert toned == expected
    assert all(up > was for up, was in zip(toned, _toned(_BIRD, Tone()), strict=True))


def test_contrast_scales_the_dither_s_own_about_the_pivot():
    # A colour the lift brings to the pivot stays there, whatever the contrast.
    held = [_PIVOT / lift for lift in _LIFT]
    assert _toned(held, Tone(contrast=1.5)) == pytest.approx([_PIVOT] * 3)
    flat, steep = _toned(_BIRD, Tone()), _toned(_BIRD, Tone(contrast=1.5))
    assert all(abs(s - _PIVOT) > abs(f - _PIVOT) for s, f in zip(steep, flat, strict=True))
    assert steep[0] == _PIVOT + (_BIRD[0] * _LIFT[0] - _PIVOT) * (_CONTRAST * 1.5)


def test_saturation_spreads_a_colour_from_its_own_grey():
    plain = _toned(_BIRD, Tone())
    grey = _toned(_BIRD, Tone(saturation=0))
    assert grey == pytest.approx([_luma(plain)] * 3)
    vivid = _toned(_BIRD, Tone(saturation=1.5))
    assert max(vivid) - min(vivid) == pytest.approx(1.5 * (max(plain) - min(plain)))
    assert _luma(vivid) == pytest.approx(_luma(plain))


def test_a_grey_has_no_saturation_to_change():
    grey = [100 / lift for lift in _LIFT]  # neutral once lifted
    assert _toned(grey, Tone(saturation=1.5)) == pytest.approx(_toned(grey, Tone()))


def test_a_band_of_pixels_is_toned_as_each_pixel_would_be():
    tone = Tone(0.8, 1.3, 1.4)
    band = [np.full((2, 3), value, np.uint8) for value in _BIRD]
    for channel, alone in zip(_toned(band, tone), _toned(_BIRD, tone), strict=True):
        assert channel == pytest.approx(np.full((2, 3), alone))


@pytest.mark.parametrize(
    "tone",
    [Tone(), Tone(0.5, 0.5, 0.5), Tone(1.5, 1.5, 1.5), Tone(0.5, 1.5, 1.0), Tone(1.5, 0.5, 1.5)],
)
def test_the_paper_keeps_its_tone_whatever_the_birds_are_given(tone):
    popped = np.asarray(_pop(_page(), tone))
    assert (popped[:8] == PANEL_PAPER).all() and (popped[:, :8] == PANEL_PAPER).all()
    bare = Image.new("RGB", (96, 96), PANEL_PAPER)
    assert dither(bare, tone).tobytes() == dither(bare).tobytes()


def test_each_of_the_three_reaches_the_birds():
    plain = _bird(Tone())
    assert _bird(Tone(brightness=1.2)) > plain > _bird(Tone(brightness=0.8))
    assert _bird(Tone(contrast=1.3)) < plain  # darker than the pivot, so pushed down
    red, _green, blue = _bird(Tone(saturation=1.5))
    assert red - blue > plain[0] - plain[2]


def test_the_same_page_and_tone_dither_the_same():
    tone = Tone(0.9, 1.3, 1.2)
    assert dither(_page(), tone).tobytes() == dither(_page(), tone).tobytes()
    assert dither(_page()).tobytes() == dither(_page(), Tone()).tobytes()
    assert dither(_page(), tone).tobytes() != dither(_page()).tobytes()


def test_a_toned_page_is_still_the_six_colours_the_driver_passes_through():
    image = dither(_page(), Tone(1.5, 1.5, 1.5))
    assert image.mode == "P" and set(image.tobytes()) <= set(range(6))
