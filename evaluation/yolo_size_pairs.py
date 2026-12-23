#!/usr/bin/env python3
"""
Medium-size vs high-capacity model of each YOLO family (v8m/v8x, v9c/v9e, 11l/11x, 12l/12x, 26l/26x), infected ratio,
on the McConachie et al. and USDA natural-background images. Because models that miss main spikes are evaluated on
fewer images, both models of a pair are compared on the same images:
  - detection: % of images with a main spike (mean ± SD over seeds);
  - RMSE on the same images: within each seed, images scored by both models; mean ± SD over seeds;
  - paired test: per-image absolute errors averaged over the three runs, on the images scored by both models in all three
    runs; two-sided Wilcoxon signed-rank test, unadjusted.
Output: working/YOLO_size_pairs.csv (Table S5D, Results 3.3)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from metrics import load
from config import SEEDS
WORK = C.RESULTS

PAIRS = [("YOLOv8m", "YOLOv8x"), ("YOLOv9c", "YOLOv9e"), ("YOLO11l", "YOLO11x"), ("YOLO12l", "YOLO12x"),
         ("YOLO26l", "YOLO26x")]
rm = lambda x: float(np.sqrt(((x.Predicted_Ratio - x.GT_Ratio) ** 2).mean()))
rows = []
for ts in ("McC", "USDA_natural"):
    d = load(ts)
    for a, b in PAIRS:
        det = {m: [100 * d[(d.Model == m) & (d.Seed == s)].Valid.mean() for s in SEEDS] for m in (a, b)}
        ra, rb = [], []
        for s in SEEDS:
            A = d[(d.Model == a) & (d.Seed == s)].set_index("Key")
            B = d[(d.Model == b) & (d.Seed == s)].set_index("Key")
            k = A.index[A.Valid & B.loc[A.index].Valid]
            ra.append(rm(A.loc[k])); rb.append(rm(B.loc[k]))
        E = {}
        for m in (a, b):
            x = d[d.Model == m]
            e = (x.Predicted_Ratio - x.GT_Ratio).abs().where(x.Valid)
            E[m] = pd.DataFrame({"Seed": x.Seed.values, "Key": x.Key.values, "e": e.values}).pivot(
                index="Key", columns="Seed", values="e")
        k = E[a].index[E[a].notna().all(axis=1) & E[b].notna().all(axis=1)]
        ma, mb = E[a].loc[k].mean(axis=1), E[b].loc[k].mean(axis=1)
        rows.append(dict(Testset=ts, Medium=a, Large=b,
                         Det_medium_mean=np.mean(det[a]), Det_medium_SD=np.std(det[a], ddof=1),
                         Det_large_mean=np.mean(det[b]), Det_large_SD=np.std(det[b], ddof=1),
                         RMSE_same_medium_mean=np.mean(ra), RMSE_same_medium_SD=np.std(ra, ddof=1),
                         RMSE_same_large_mean=np.mean(rb), RMSE_same_large_SD=np.std(rb, ddof=1),
                         n_images_all_runs=len(k), MAE_medium=ma.mean(), MAE_large=mb.mean(),
                         p_Wilcoxon=wilcoxon(ma, mb).pvalue if (ma != mb).any() else 1.0))
out = pd.DataFrame(rows)
out.to_csv(WORK / "YOLO_size_pairs.csv", index=False)
print(out.round(4).to_string(index=False))
