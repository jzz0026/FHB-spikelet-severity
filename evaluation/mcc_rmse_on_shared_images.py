#!/usr/bin/env python3
"""
McConachie et al. images: RMSE of the infected ratio of RF-DETR Large on the images scored by each other model.
Each model is evaluated on the images in which it detected a main spike, so models that miss many images are evaluated
on fewer (and, for RF-DETR Large too, easier) images. For each seed s: images scored by the model (seed s) and by
RF-DETR Large (seed s); RMSE of both on these images; mean and SD over the three seeds.
Also by DAI (7, 10, 14) on the same images.
Output: working/McC_Large_RMSE_on_model_images.csv (used in Table S4B and Results 3.3)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import numpy as np
import pandas as pd
from metrics import load
from config import NAMES, REF, SEEDS
WORK = C.RESULTS

d = load("McC")
rm = lambda x: float(np.sqrt(((x.Predicted_Ratio - x.GT_Ratio) ** 2).mean()))
rows = []
for m in NAMES:
    if m == REF:
        continue
    for s in SEEDS:
        a = d[(d.Model == m) & (d.Seed == s)].set_index("Key")
        b = d[(d.Model == REF) & (d.Seed == s)].set_index("Key")
        k = a.index[a.Valid & b.loc[a.index].Valid]
        r = dict(Model=m, Seed=s, n=len(k), RMSE_model=rm(a.loc[k]), RMSE_Large=rm(b.loc[k]))
        for dai in (7, 10, 14):   # same images, by days after inoculation
            kd = k[a.loc[k].DAI.values == dai]
            r[f"RMSE_model_{dai}DAI"], r[f"RMSE_Large_{dai}DAI"] = rm(a.loc[kd]), rm(b.loc[kd])
        rows.append(r)
ps = pd.DataFrame(rows)
g = ps.groupby("Model", sort=False)
out = g.mean(numeric_only=True).drop(columns="Seed").add_suffix("_mean").join(
    g.std(ddof=1, numeric_only=True).drop(columns="Seed").add_suffix("_SD"))
out.to_csv(WORK / "McC_Large_RMSE_on_model_images.csv")
ps.to_csv(WORK / "McC_Large_RMSE_on_model_images_per_seed.csv", index=False)
print(out.round(3).to_string())
