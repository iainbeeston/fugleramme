"""`tools/panel_charts.py`: the charts and the reference page as files."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import panel_charts

from fugleramme.render.charts import CHARTS, chart
from fugleramme.render.dither import DITHERS

SIZE = (800, 480)


def test_every_chart_the_reference_page_and_their_proofs_are_written(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["panel_charts.py", str(tmp_path), "--size", "7.3"])
    panel_charts.main()
    for key in CHARTS:
        page = Image.open(tmp_path / f"chart-{key}.png")
        assert page.mode == "P" and page.size == SIZE
        assert np.array_equal(
            np.asarray(page), np.asarray(chart(key, SIZE, panel_charts.reference))
        )
        assert Image.open(tmp_path / f"proof-chart-{key}.png").size == SIZE
    assert Image.open(tmp_path / "reference.png").mode == "RGB"
    for key in DITHERS:
        assert Image.open(tmp_path / f"reference-{key}.png").size == SIZE
