"""Use the same Times New Roman family for labels, headings and math."""

import os
from pathlib import Path

from matplotlib import font_manager


def plot_fonts():
    directory = os.environ.get("FIGURE_FONT_DIR")
    if directory:
        for filename in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
            font_manager.fontManager.addfont(str(Path(directory) / filename))

    family = "Times New Roman"
    font_manager.findfont(family, fallback_to_default=False)
    return {
        "font.family": family,
        "mathtext.fontset": "custom",
        "mathtext.rm": family,
        "mathtext.it": family + ":italic",
        "mathtext.bf": family + ":bold",
    }
