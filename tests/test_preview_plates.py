"""`tools/preview_plates.py`: the sample pages a change to the dither is judged by."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

from fugleramme.config import DEFAULT_PANEL_SIZE, REPO_ROOT
from fugleramme.render.dither import DITHERS, proof

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import preview_plates

PLATE = REPO_ROOT / "assets" / "artwork" / "classic" / "birds" / "turdus-merula.webp"


def test_every_dither_gets_the_page_for_the_glass_and_a_proof_for_the_screen(tmp_path, monkeypatch):
    monkeypatch.setattr(preview_plates, "PANEL_SIZES", {DEFAULT_PANEL_SIZE: (320, 240)})
    monkeypatch.setattr(sys, "argv", ["preview_plates.py", str(tmp_path), str(PLATE)])
    preview_plates.main()

    standard = Image.open(tmp_path / "panel.png")
    assert Image.open(tmp_path / "panel-classic.png").tobytes() == standard.tobytes()
    for key in DITHERS:
        panel = Image.open(tmp_path / f"panel-{key}.png")
        shown = Image.open(tmp_path / f"proof-{key}.png")
        assert panel.mode == "P" and panel.size == (320, 240)
        assert shown.convert("RGB").tobytes() == proof(panel).convert("RGB").tobytes()
