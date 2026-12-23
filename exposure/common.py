#!/usr/bin/env python3
"""
Shared settings of the exposure analysis (Figure S2, Table S7).

All of it uses RF-DETR Large, seed 0, and the counting pipeline of Section 2.5
(threshold 0.5, main spike closest to the image centre, spikelet centres inside it,
non-maximum suppression at IoU 0.7).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

import pandas as pd

OUT = C.RESULTS
CKPT = C.weights_path("rfdetr_large", 0)
USDA_JSON = OUT / "Large_seed0_USDA_labels"     # written by make_inputs_seed0.py
SETS = [("Natural", C.TESTSETS / "USDA_natural"),
        ("Black", C.TESTSETS / "USDA_black")]


def load_images():
    """The 53 natural- and 90 black-background USDA images, with their on-site scores."""
    rows = []
    for bg, d in SETS:
        g = pd.read_csv(d / "ground_truth.csv")
        for _, r in g.iterrows():
            p = d / r["File_name"]
            if p.exists():
                rows.append(dict(Background=bg, Image_Filename=r["File_name"], Path=str(p),
                                 GT_Total=r["Total spikelets"], GT_Infected=r["Infected Spikeletes"]))
    df = pd.DataFrame(rows)
    df["GT_Ratio"] = df.GT_Infected / df.GT_Total
    n = df.Background.value_counts().to_dict()
    assert n == {"Natural": 53, "Black": 90}, f"expected 53 natural and 90 black images, found {n}"
    return df


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    u = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / u if u > 0 else 0.0
