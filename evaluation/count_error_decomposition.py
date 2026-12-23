#!/usr/bin/env python3
"""
USDA natural-background images (n = 53): decomposition of the counting errors of each model into healthy and infected
spikelets, to show why some models estimate the infected ratio almost as well as RF-DETR Large while their counts are
clearly less accurate (Results 3.2).

Per image: e_total = predicted - observed total; e_infected likewise; e_healthy = e_total - e_infected.
Per model and seed: RMSEs, biases, correlation of e_healthy and e_infected, % of images in which healthy and infected
spikelets were both undercounted (same-direction errors, which change the counts but largely cancel in the ratio).
Values are the mean and SD over seeds 0, 1 and 2 (Supplementary Table S5C).
Output: working/USDA_count_error_decomposition.csv (columns <metric>_mean, <metric>_SD)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import numpy as np
import pandas as pd
from metrics import load
from config import NAMES
WORK = C.RESULTS

d = load("USDA_natural")
d = d[d.Valid].copy()
d["eT"] = d.Predicted_Total_Spikelets - d.GT_Total
d["eI"] = d.Predicted_Infected_Spikelets - d.GT_Infected
d["eH"] = d.eT - d.eI
d["eR"] = d.Predicted_Ratio - d.GT_Ratio
rows = []
for (m, s), g in d.groupby(["Model", "Seed"]):
    rows.append(dict(Model=m, Seed=s, n=len(g),
                     RMSE_ratio=np.sqrt((g.eR ** 2).mean()), RMSE_total=np.sqrt((g.eT ** 2).mean()),
                     RMSE_infected=np.sqrt((g.eI ** 2).mean()), RMSE_healthy=np.sqrt((g.eH ** 2).mean()),
                     Bias_total=g.eT.mean(), Bias_infected=g.eI.mean(), Bias_healthy=g.eH.mean(),
                     r_healthy_infected=np.corrcoef(g.eH, g.eI)[0, 1],
                     Pct_both_undercounted=100 * ((g.eH < 0) & (g.eI < 0)).mean(),
                     Pct_opposite_sign=100 * (np.sign(g.eH) * np.sign(g.eI) < 0).mean()))
ps = pd.DataFrame(rows)
g = ps.drop(columns="Seed").groupby("Model")
out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_SD")).loc[NAMES]
out.round(4).to_csv(WORK / "USDA_count_error_decomposition.csv")
out = g.mean().loc[NAMES]
print(out.round(3).to_string())
