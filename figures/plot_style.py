#!/usr/bin/env python3
"""
Figure style and output settings, and the names the figure scripts import.

Figures are written to $FHB_RESULTS/figures as PDF, TIFF (600 dpi, LZW) and PNG (600 dpi).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from config import (COLORS, GROUPS, GROUP_OF, MODEL_LIST as MODELS, NAMES, PARAMS, REF,
                    SEEDS, TEST_SETS)
from evaluation.metrics import (MCC_TARGETS, USDA_TARGETS, acc, detection_tests, fmt_p,
                                holm, load, paired_tests, per_seed_metrics, sig_symbol,
                                summarise)

WORK = C.RESULTS                      # where intermediate csv files are written
FIGDIR = C.RESULTS / "figures"

PUB_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.3, "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.0, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans",
    "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
}
MM = 1 / 25.4          # millimetres to inches, for figure sizes


def save(fig, name):
    """Write one figure as PDF, TIFF and PNG."""
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for ext, kw in [("pdf", {}),
                    ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}),
                    ("png", {"dpi": 600})]:
        fig.savefig(FIGDIR / f"{name}.{ext}", **kw)
    print("saved", FIGDIR / f"{name}.png")
