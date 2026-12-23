import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
#!/usr/bin/env python3
"""
How evenly does each model's self-attention cover the individual spikelets of the main spike?

Data: the 74 validation images with human annotations (main-spike polygon, healthy and infected spikelet boxes) and
the attention maps already computed for Fig. S2 (FigS2_val74_attention_maps.npz; queries = tokens inside the
annotated main spike, self-attention excluded, averaged over heads and layers).

For each image and model, the map is upsampled to 704 x 704 and normalised to sum 1. For every annotated spikelet whose
box centre lies inside the main-spike polygon, the mean attention density inside its box is computed (d_i), expressed
relative to a uniform distribution over the image (1 = no preference).
Metrics per image:
  Coverage_effective  effective fraction of spikelets attended = exp(H) / N, where H is the Shannon entropy of
                      p_i = d_i / sum(d) (1 = all spikelets receive equal attention; 1/N = one spikelet only)
  Coverage_half       fraction of spikelets with density >= 0.5 x the mean spikelet density of that image
  Top20_share         share of the total spikelet attention held by the 20% most-attended spikelets
  Spikelet_density    median d_i (how strongly spikelets are attended, relative to uniform)
Outputs: FigS2_spikelet_coverage_per_image.csv, FigS2_spikelet_coverage_summary.csv,
         FigS2_spikelet_coverage_tests.csv (paired Wilcoxon vs RF-DETR Large, Holm)
"""
import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import compute_attention_metrics as M

ORDER = ["RF-DETR Nano", "RF-DETR Small", "RF-DETR Medium", "RF-DETR Large", "RT-DETR-L", "YOLOv10x", "YOLO11l",
         "YOLO12l", "YOLO26l", "YOLO11x", "YOLO12x", "YOLO26x", "YOLO11s"]
REF = "RF-DETR Large"
z = np.load(M.OUT / "FigS2_val74_attention_maps.npz")
imgs = sorted(glob.glob(str(M.DATA / "images/*.jpg")))
rows = []
for f in imgs:
    stem = Path(f).stem
    spike, core, poly, boxes, n_inf = M.load_annotation(M.DATA / "labels" / f"{stem}.txt")
    sp = []
    for c, cx, cy, w, h in boxes:
        if 0 <= int(cy) < M.S and 0 <= int(cx) < M.S and spike[int(cy), int(cx)]:
            x1, y1 = max(0, int(round(cx - w / 2))), max(0, int(round(cy - h / 2)))
            x2, y2 = min(M.S, int(round(cx + w / 2))), min(M.S, int(round(cy + h / 2)))
            if x2 > x1 and y2 > y1:
                sp.append((c, x1, y1, x2, y2))
    if len(sp) < 3:
        continue
    for name in ORDER:
        pix = M.to_pixels(z[f"{name}|{stem}"]) * M.S * M.S          # density relative to uniform
        d = np.array([pix[y1:y2, x1:x2].mean() for _, x1, y1, x2, y2 in sp])
        p = d / d.sum()
        H = -(p * np.log(p + 1e-12)).sum()
        k = max(1, int(np.ceil(0.2 * len(d))))
        rows.append(dict(Model=name, Image=stem, N_spikelets=len(d),
                         N_infected=sum(1 for s in sp if s[0] == 0),
                         Coverage_effective=float(np.exp(H) / len(d)),
                         Coverage_half=float((d >= 0.5 * d.mean()).mean()),
                         Top20_share=float(np.sort(p)[::-1][:k].sum()),
                         Spikelet_density=float(np.median(d))))
df = pd.DataFrame(rows)
df.to_csv(M.OUT / "FigS2_spikelet_coverage_per_image.csv", index=False)

metrics = ["Coverage_effective", "Coverage_half", "Top20_share", "Spikelet_density"]
summ = df.groupby("Model")[metrics].median().reindex(ORDER)
summ.insert(0, "n_images", df.groupby("Model").size().reindex(ORDER))
summ.to_csv(M.OUT / "FigS2_spikelet_coverage_summary.csv")
tests = []
for met in metrics:
    w = df.pivot(index="Image", columns="Model", values=met)
    sub = []
    for name in ORDER:
        if name == REF:
            continue
        diff = w[REF] - w[name]
        sub.append(dict(Metric=met, Comparison=f"{REF} vs {name}", Median_diff=float(diff.median()),
                        Images_ref_higher=int((diff > 0).sum()), n=int(diff.notna().sum()),
                        p=float(wilcoxon(w[REF], w[name]).pvalue)))
    ps = np.array([s["p"] for s in sub]); o = np.argsort(ps); m = len(ps)
    adj = np.minimum(1, np.maximum.accumulate([(m - i) * ps[j] for i, j in enumerate(o)]))
    for i, j in enumerate(o):
        sub[j]["p_Holm"] = float(adj[i])
    tests += sub
pd.DataFrame(tests).to_csv(M.OUT / "FigS2_spikelet_coverage_tests.csv", index=False)
with pd.option_context("display.width", 200):
    print(f"images: {df.Image.nunique()}, spikelets per image (median): {df.groupby('Image').N_spikelets.first().median():.0f}")
    print(summ.round(3).to_string())
    print(pd.DataFrame(tests).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
