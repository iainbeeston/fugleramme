"""The panel's test charts and the reference page, as files.

    uv run python tools/panel_charts.py out/ [--size 13.3]

The admin shows the same pages on a frame (Frame, Panel, Test chart; Display, Mode,
Reference page). This writes them without one: each chart of `render/charts.py` as
`chart-<key>.png`, the page the glass takes, beside a `proof-chart-<key>.png` of what the
frame expects it to look like; and the reference page, `reference.png` in full color and
`reference-<key>.png` through each way of dithering (`dither.DITHERS`).

Photograph each in even light, square on, with a sheet of white paper beside the glass.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from fugleramme.config import DEFAULT_PANEL_SIZE, PANEL_SIZES, REPO_ROOT
from fugleramme.names import image_for
from fugleramme.render.charts import CHARTS, chart
from fugleramme.render.dither import DITHERS, dither, proof
from fugleramme.render.reference import BIRDS, render_reference


def reference(size: tuple[int, int], textured: bool = False) -> Image.Image:
    """The reference page with the classic artwork: flat, as the panel's, or the web's."""
    art = REPO_ROOT / "assets" / "artwork"
    entries = [(name, image_for(name, art, "classic", 0)) for name in BIRDS]
    return render_reference(entries, size, textured)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="folder for the charts")
    parser.add_argument("--size", choices=list(PANEL_SIZES), default=DEFAULT_PANEL_SIZE)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    size = PANEL_SIZES[args.size]
    for key in CHARTS:
        page = chart(key, size, reference)
        page.save(args.out / f"chart-{key}.png")
        proof(page).save(args.out / f"proof-chart-{key}.png")
    reference(size, textured=True).save(args.out / "reference.png")
    for key in DITHERS:
        dither(reference(size), key).save(args.out / f"reference-{key}.png")


if __name__ == "__main__":
    main()
