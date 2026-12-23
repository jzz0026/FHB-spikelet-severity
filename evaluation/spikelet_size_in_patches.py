#!/usr/bin/env python3
"""
Size of the annotated spikelets (healthy + infected) of the 74 validation images in units of the 16-pixel patches of
the RF-DETR backbone, at the input resolution of each RF-DETR variant (Discussion 4.6).
Labels: YOLO format (class cx cy w h, normalized) of $FHB_DATA/valid/labels;
classes 0 = infected spikelet, 2 = healthy spikelet (1 = main spike, excluded).
Output: $FHB_RESULTS/spikelet_size_in_patches.csv
"""
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

import numpy as np
import pandas as pd

LAB = C.DATA / "valid" / "labels"
PATCH = 16
ws, hs = [], []
for f in glob.glob(f"{LAB}/*.txt"):
    for line in open(f):
        c, cx, cy, w, h = line.split()[:5]
        if c in ("0", "2"):
            ws.append(float(w)); hs.append(float(h))
ws, hs = np.array(ws), np.array(hs)
rows = []
for name, res in (("Nano", 384), ("Small", 512), ("Medium", 576), ("Large", 704)):
    pw, ph = ws * res / PATCH, hs * res / PATCH
    short = np.minimum(pw, ph)
    rows.append(dict(Variant=f"RF-DETR {name}", Input_px=res, Grid=f"{res // PATCH}x{res // PATCH}", n_boxes=len(ws),
                     Median_w_px=np.median(ws * res), Median_h_px=np.median(hs * res),
                     Median_w_patches=np.median(pw), Median_h_patches=np.median(ph),
                     Median_short_side_patches=np.median(short),
                     Pct_short_side_lt1=100 * np.mean(short < 1), Pct_short_side_lt1_5=100 * np.mean(short < 1.5)))
out = pd.DataFrame(rows)
out.round(2).to_csv(C.RESULTS / "spikelet_size_in_patches.csv", index=False)
print(out.round(2).to_string(index=False))
