"""Every way the panel's page can become six colors (`dither.DITHERS`): what the glass
and the driver need of each, and what the experiments keep of the standard one."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from fugleramme.render.dither import DEFAULT_DITHER, DITHERS, dither, page_of, proof
from fugleramme.render.paper import PANEL_PAPER

# The driver's own six: what it maps a page's palette back to.
PURE = [(0, 0, 0), (255, 255, 255), (255, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 0)]
EXPERIMENTS = sorted(set(DITHERS) - {DEFAULT_DITHER})
# Through `inks`, at full precision. The "fast" ones go through Pillow at 8 bits a channel.
FINE = [method for method in EXPERIMENTS if "fast" not in method]
# These ease highlights in under the white ink, where the rest clip them to it.
EASED = ["linear-soft", "linear-soft-highlights"]


def _page() -> Image.Image:
    """Panel paper with a ramp of color, a white patch and a block of exact black."""
    y, x = np.mgrid[0:96, 0:128]
    page = np.empty((96, 128, 3), np.uint8)
    page[:] = PANEL_PAPER
    page[16:80, 16:112] = np.stack([x * 2, y * 2 + 30, 255 - x * 2], axis=2)[16:80, 16:112]
    page[24:40, 24:40] = 255
    page[56:72, 88:104] = 0
    return Image.fromarray(page)


def _shares(image: Image.Image) -> np.ndarray:
    return np.bincount(np.asarray(image).ravel(), minlength=6) / (image.width * image.height)


def test_the_default_is_the_standard_dither():
    assert DEFAULT_DITHER == "classic" and next(iter(DITHERS)) == DEFAULT_DITHER
    assert dither(_page()).tobytes() == dither(_page(), DEFAULT_DITHER).tobytes()


@pytest.mark.parametrize("method", sorted(DITHERS))
def test_every_dither_survives_the_driver_untouched(method):
    # As test_panel pins for the standard one: the driver re-dithers unless the image is
    # "P" with exactly 6 palette colors, and then only remaps them.
    image = dither(_page(), method)
    assert image.mode == "P" and len(image.palette.colors) == 6
    assert image.palette.colors == dither(_page()).palette.colors
    palette_image = Image.new("P", (1, 1))
    palette_image.putpalette(np.array(PURE, dtype=np.uint8).flatten().tobytes())
    remapped = image.convert("RGB").quantize(6, palette=palette_image, dither=Image.Dither.NONE)
    assert np.array_equal(np.asarray(remapped), np.asarray(image))


@pytest.mark.parametrize("method", EXPERIMENTS)
def test_an_experiment_gives_bare_paper_the_inks_the_standard_dither_does(method):
    bare = Image.new("RGB", (256, 256), PANEL_PAPER)
    # 8 bits round the paper's mix a little paler.
    slack = 0.006 if method in FINE else 0.012
    assert _shares(dither(bare, method)) == pytest.approx(_shares(dither(bare)), abs=slack)
    assert set(np.unique(np.asarray(dither(bare, method)))) == {1, 2}  # white and yellow


@pytest.mark.parametrize("method", FINE)
def test_an_experiment_keeps_exact_black_black_and_white_white(method):
    dots = np.asarray(dither(_page(), method))
    assert (dots[56:72, 88:104] == 0).all()  # a label's ink
    # Brighter than the white ink: all it can be.
    # But for the little blue that taking the cream out leaves in a white with none in it.
    assert (dots[26:38, 26:38] == 1).mean() >= 0.97


@pytest.mark.parametrize("method", EXPERIMENTS)
def test_an_experiment_is_the_same_page_every_time_and_uses_the_colors(method):
    first = dither(_page(), method)
    assert first.tobytes() == dither(_page(), method).tobytes()
    assert (_shares(first) > 0).all()  # a ramp through every hue reaches every ink


def test_the_experiments_differ_from_the_standard_dither_and_from_each_other():
    pages = {method: dither(_page(), method).tobytes() for method in DITHERS}
    assert len(set(pages.values())) == len(DITHERS)


def test_a_proof_is_the_same_dots_in_the_inks_own_colors():
    dotted = dither(_page(), "linear")
    shown = proof(dotted)
    assert shown.tobytes() == dotted.tobytes() and shown.mode == "P"
    assert shown.palette.colors != dotted.palette.colors
    # The panel's black is black, and its white the light grey of the glass.
    assert shown.convert("RGB").getpixel((90, 60)) == (0, 0, 0)
    assert shown.convert("RGB").getpixel((30, 30)) == (161, 164, 165)
    assert dotted.palette.colors == dither(_page(), "linear").palette.colors  # left as it was


def test_pillow_s_own_diffusion_of_the_linear_page_lands_where_ours_does(
    fast="linear-fast", ours="linear"
):
    """The same page and inks through Pillow's Floyd-Steinberg, at 8 bits a channel: other
    dots, the same color over any patch of them."""
    page = _page()
    theirs, mine = (np.asarray(proof(dither(page, key)).convert("RGB")) for key in (fast, ours))
    assert not np.array_equal(theirs, mine)

    def patches(dots: np.ndarray) -> np.ndarray:
        return dots.reshape(6, 16, 8, 16, 3).mean(axis=(1, 3))

    apart = np.abs(patches(theirs) - patches(mine))  # of 255
    assert apart.mean() < 3 and apart.max() < 20  # the most where it bleeds into the black block


def _tones(method: str) -> list[float]:
    """How light two bright patches come out, of 255, the second the brighter."""
    page = np.full((64, 128, 3), 240, np.uint8)
    page[:, 64:] = 255
    shown = np.asarray(proof(dither(Image.fromarray(page), method)).convert("L")).astype(float)
    return [shown[:, :64].mean(), shown[:, 64:].mean()]


def test_eased_highlights_keep_apart_two_tones_brighter_than_the_white_ink():
    clipped = _tones("linear")
    # One tone, the white ink, but for the blue that taking the cream out leaves in a grey.
    assert clipped[0] == pytest.approx(clipped[1], abs=5)
    assert _tones("linear-soft-colors") == clipped
    for method in EASED:
        dimmer, brighter = _tones(method)
        assert dimmer < brighter - 0.2 and brighter < clipped[1] and dimmer > 150


def _color_left(method: str) -> list[float]:
    """How far from grey two reds come out, in linear light, the second the more vivid:
    both past what the inks can make."""
    page = np.empty((64, 128, 3), np.uint8)
    page[:, :64], page[:, 64:] = (190, 90, 90), (215, 70, 70)
    shown = np.asarray(proof(dither(Image.fromarray(page), method)).convert("RGB")) / 255
    light = np.where(shown <= 0.04045, shown / 12.92, ((shown + 0.055) / 1.055) ** 2.4)
    spread = [light[:, :64].reshape(-1, 3).mean(axis=0), light[:, 64:].reshape(-1, 3).mean(axis=0)]
    return [float(color[0] - color[1:].mean()) for color in spread]


def test_eased_colors_give_up_a_little_everywhere_to_keep_vivid_colors_in_order():
    hard, soft = _color_left("linear"), _color_left("linear-soft-colors")
    assert soft[0] < hard[0] - 0.002 and soft[1] < hard[1] + 0.001  # less than a clip leaves
    # And the more vivid still the more vivid, by more than the clip left between them.
    assert soft[1] - soft[0] > 1.5 * (hard[1] - hard[0]) > 0
    assert _color_left("linear-soft-highlights") == pytest.approx(hard, abs=1e-6)
    assert _color_left("linear-soft") == pytest.approx(soft, abs=1e-6)


def test_ink_indices_become_the_page_the_panel_takes():
    dots = np.arange(6, dtype=np.uint8).reshape(2, 3)
    page = page_of(dots)
    assert page.mode == "P" and page.size == (3, 2)
    assert np.array_equal(np.asarray(page), dots)
    assert page.palette.colors == dither(_page()).palette.colors


@pytest.mark.parametrize("method", EXPERIMENTS)
def test_an_experiment_shows_a_bright_vivid_color_in_color(method):
    for color, ink in (((255, 255, 0), 2), ((0, 255, 0), 5)):
        shares = _shares(dither(Image.new("RGB", (64, 64), color), method))
        assert shares[1] < 0.8 and shares[ink] > 0.05


def _flat(color: tuple[int, int, int], method: str) -> np.ndarray:
    return _shares(dither(Image.new("RGB", (64, 64), color), method))


@pytest.mark.parametrize("method", ["vivid", "vivid-plain"])
def test_the_vivid_dither_gives_a_pure_color_its_ink_whole(method):
    for color, ink in (((255, 255, 0), 2), ((255, 0, 0), 3), ((0, 0, 255), 4), ((0, 255, 0), 5)):
        assert _flat(color, method)[ink] == 1
    assert _flat((0, 255, 255), method)[[4, 5]] == pytest.approx(
        [0.5, 0.5], abs=0.02
    )  # no cyan ink
    assert _flat((255, 0, 255), method)[[3, 4]] == pytest.approx([0.5, 0.5], abs=0.02)


def _seen(color: tuple[int, int, int], method: str) -> tuple[float, float]:
    """How light, against the white ink, and how colorful a flat color comes out: of the
    light its dots give off together, in the inks' own colors."""
    dots = np.asarray(proof(dither(Image.new("RGB", (64, 64), color), method)).convert("RGB")) / 255
    light = np.where(dots <= 0.04045, dots / 12.92, ((dots + 0.055) / 1.055) ** 2.4)
    mean = light.reshape(-1, 3).mean(axis=0)
    white = np.array([0.3564, 0.3712, 0.3763]) @ [0.2126, 0.7152, 0.0722]
    return float(mean @ [0.2126, 0.7152, 0.0722] / white), float(mean.max() - mean.min())


@pytest.mark.parametrize(
    "color",
    [(128, 0, 0), (200, 40, 40), (60, 60, 160), (230, 200, 40), (255, 160, 0), (255, 0, 0)]
    + [(250, 240, 200), (90, 140, 60), (40, 120, 130), (255, 255, 0), (0, 255, 0), (0, 0, 255)],
)
def test_the_vivid_dither_is_about_as_light_and_as_colorful_as_the_standard_one(color):
    light, colorful = _seen(color, "vivid")
    standard_light, standard_colorful = _seen(color, "classic")
    assert light >= standard_light - 0.04
    assert colorful >= standard_colorful - 0.03
    # Where the true-to-light dithers come out darker and duller, unless it is a dark
    # color to begin with.
    assert light >= _seen(color, "linear")[0] - 0.04 or standard_light < 0.3


def test_the_vivid_dither_keeps_a_grey_light_and_free_of_color():
    light, colorful = _seen((128, 128, 128), "vivid")
    assert light >= _seen((128, 128, 128), "classic")[0] and colorful < 0.02


def test_the_vivid_dither_is_no_duller_than_the_standard_one_across_every_hue():
    hue = np.tile(np.arange(256, dtype=np.uint8), (64, 1))
    full = np.full_like(hue, 255)
    page = Image.fromarray(np.stack([hue, full, full], axis=2), "HSV").convert("RGB")
    vivid, classic, linear = (_shares(dither(page, key)) for key in ("vivid", "classic", "linear"))
    colored = [2, 3, 4, 5]
    assert vivid[colored].sum() >= classic[colored].sum() - 0.02
    assert vivid[colored].sum() > linear[colored].sum() + 0.2  # where the others fall short
    assert (vivid[colored] > 0.1).all()  # and every ink has its part of the wheel


def test_the_table_is_the_standard_dither_and_the_experiments_in_the_admin_s_order():
    assert list(DITHERS) == [
        "classic",
        "linear",
        "oklab",
        "blue-noise",
        "linear-fast",
        "linear-soft-colors",
        "linear-soft-highlights",
        "linear-soft",
        "vivid",
        "vivid-plain",
        "vivid-true",
        "blend",
    ]
    assert DITHERS["vivid-true"][0] == "Experimental: vivid, true tones"
    assert DITHERS["blend"][0] == "Experimental: half vivid, half linear light"
    assert DITHERS["vivid-plain"][0] == "Experimental: vivid, not darkened"


def test_only_the_dithers_that_render_too_light_darken_the_birds_first(monkeypatch):
    """`_pop` darkens the birds to make up for a dither that lays ink by level, which
    comes out lighter than the page. One that is true to light has nothing to make up
    for, and would only be darkened twice."""
    from fugleramme.render import dither as module

    darkened: list[str] = []
    real = module._pop

    def spy(key: str):
        def pop(image, *lift_only):
            if not lift_only:
                darkened.append(key)
            return real(image, *lift_only)

        return pop

    for key in DITHERS:
        monkeypatch.setattr(module, "_pop", spy(key))
        dither(Image.new("RGB", (32, 32), (120, 90, 60)), key)
    assert darkened == ["classic", "vivid"]


NOT_DARKENED = [method for method in EXPERIMENTS if method != "vivid"]


@pytest.mark.parametrize("method", NOT_DARKENED)
def test_a_dither_that_does_not_darken_the_birds_still_takes_the_cream_out_of_them(method):
    """The plates are cream all through, and what takes it out of the birds is the same
    correction that darkens them: a pale bird is white, not yellowed."""
    # Eased highlights dim a white, and a dimmed white is made with a little yellow.
    assert _flat((250, 245, 225), method)[2] <= (0.025 if method in EASED else 0.006)
    assert _seen((250, 245, 225), method)[1] <= _seen((255, 255, 255), "vivid-plain")[1] + 1e-3
    light = _seen((128, 128, 128), method)[0]
    assert light > _seen((128, 128, 128), "vivid")[0] - 0.2  # and no darker for it


@pytest.mark.parametrize("method", NOT_DARKENED)
def test_a_halo_keeps_the_paper_s_cream_where_the_bird_inside_it_loses_its_own(method):
    """Or a bird would sit in a ring paler than the paper round it."""
    page = np.empty((96, 192, 3), np.uint8)
    page[:] = PANEL_PAPER
    page[:, 64:128] = (229, 220, 197)  # a halo: all but the paper's color, and touching it
    dots = np.asarray(dither(Image.fromarray(page), method))
    paper, halo = ((dots[:, columns] == 2).mean() for columns in (slice(8, 56), slice(72, 120)))
    assert halo >= paper - 0.01  # as much yellow in it as the paper has
    alone = _flat((229, 220, 197), method)[2]  # the same color as plumage, no paper by it
    assert alone < halo or halo == 0


def test_vivid_with_true_tones_keeps_the_ink_of_a_pure_color_and_the_light_of_a_tone():
    for color, ink in (((255, 255, 0), 2), ((255, 0, 0), 3), ((0, 0, 255), 4), ((0, 255, 0), 5)):
        assert _flat(color, "vivid-true")[ink] == 1
    grey = _seen((128, 128, 128), "vivid-true")[0]
    assert grey == pytest.approx(_seen((128, 128, 128), "linear")[0], abs=0.01)  # true to light
    for color in ((128, 128, 128), (128, 0, 0), (60, 60, 160)):
        # Darker than laying ink by level, and no darker than the dither that is true
        # to the color as well: a color's light is its ink's here, not its own.
        light = _seen(color, "vivid-true")[0]
        assert _seen(color, "linear")[0] - 0.01 <= light < _seen(color, "vivid-plain")[0] - 0.05


def test_the_blend_lies_between_vivid_and_linear_light():
    for color in ((255, 255, 0), (0, 255, 0), (230, 200, 40), (128, 0, 0), (90, 140, 60)):
        seen = [_seen(color, key) for key in ("linear", "blend", "vivid-plain")]
        for measure in (0, 1):  # how light, how colorful
            low, high = sorted((seen[0][measure], seen[2][measure]))
            assert low - 0.02 <= seen[1][measure] <= high + 0.02
    yellow = _flat((255, 255, 0), "blend")[2]
    assert _flat((255, 255, 0), "linear")[2] + 0.2 < yellow < 1


# The paper's own cream, a little darker: far enough from the paper not to be held as it.
CREAM = (210, 203, 182)


@pytest.mark.parametrize("method", NOT_DARKENED)
def test_a_dither_that_does_not_darken_takes_the_cream_of_the_plates_for_white(method):
    """A plate is as cream as the panel's paper, plumage and all: a white bird is that
    cream. Adapted to it, as a printer is to its paper, the bird comes out without color."""
    light, colorful = _seen(CREAM, method)
    assert colorful < _seen((255, 255, 255), "vivid-plain")[1]  # the white ink has more
    assert light > 0.6


def test_adapting_to_the_plates_leaves_a_yellow_bird_yellow():
    for method in NOT_DARKENED:
        assert _flat((235, 190, 40), method)[2] > 0.4
