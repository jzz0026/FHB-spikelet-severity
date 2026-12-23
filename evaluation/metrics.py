#!/usr/bin/env python3
"""
Loading of the per-image predictions and the statistics reported in the manuscript.

Input: $FHB_RESULTS/seed<seed>/<model>_<testset>.csv, written by
prediction/predict_testsets.py for every model and seed.

Conventions (Section 2.7 of the manuscript)
  - An image counts as scored by a model when Status == "success" and all predicted
    values are present (USDA: total, infected and ratio; McConachie: ratio).
  - Per-seed metrics (r, RMSE, MAE, bias) are computed on the images that the model
    scored in that seed. Figures and tables report the mean +/- SD of the three values.
  - Main paired test: for each model against RF-DETR Large, on the images scored by both
    models in all three seeds, the per-image absolute error is averaged over the three
    seeds and compared with a two-sided Wilcoxon signed-rank test, Holm-corrected over
    the 16 comparisons within each variable and test set.
  - Per-seed paired tests: the same test within each seed, on the images scored by both
    models in that seed (Holm within seed). Reported as the number of seeds, of three,
    with an adjusted p below 0.05.
  - Main-spike detection: exact McNemar test per seed (Holm within seed).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon, binomtest

N_EXPECTED = {k: v[2] for k, v in C.TEST_SETS.items()}
USDA_TARGETS = [("Total", "GT_Total", "Predicted_Total_Spikelets"),
                ("Infected", "GT_Infected", "Predicted_Infected_Spikelets"),
                ("Ratio", "GT_Ratio", "Predicted_Ratio")]
MCC_TARGETS = [("Ratio", "GT_Ratio", "Predicted_Ratio")]


def load(testset):
    """Long table: Seed, Model, Key, ground truth, predictions, Valid (and DAI for McC)."""
    usda = testset.startswith("USDA")
    key = "Image_Filename" if usda else "Sample_Key"
    pcols = [p for _, _, p in (USDA_TARGETS if usda else MCC_TARGETS)]
    frames = []
    for s in C.SEEDS:
        for name, _, _, k in C.MODEL_LIST:
            d = pd.read_csv(C.RESULTS / f"seed{s}" / f"{k}_{testset}.csv")
            if not usda:
                d = d[d.Image_Filename.str.lower().str.endswith(".jpg")]
            assert len(d) == N_EXPECTED[testset] and d[key].is_unique, (s, name, testset, len(d))
            d = d.rename(columns={key: "Key"})
            d["Seed"], d["Model"] = s, name
            d["Valid"] = (d.Status == "success") & d[pcols].notna().all(axis=1)
            keep = ["Seed", "Model", "Key", "Valid", "GT_Ratio"] + pcols
            keep += ["GT_Total", "GT_Infected"] if usda else ["DAI"]
            frames.append(d[keep])
    return pd.concat(frames, ignore_index=True)


def acc(g, p):
    e = p - g
    r = float(pearsonr(g, p)[0]) if len(g) > 2 and g.nunique() > 1 and p.nunique() > 1 else np.nan
    return {"n": len(g), "r": r, "RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
            "Bias": float(np.mean(e))}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def per_seed_metrics(long, targets, by_dai=False):
    """One row per seed x model with <target>_<stat> columns (and <target>_<dai>DAI_<stat> for McC)."""
    rows = []
    for (s, m), d in long.groupby(["Seed", "Model"], sort=False):
        v = d[d.Valid]
        row = {"Seed": s, "Model": m, "n_total": len(d), "n_scored": len(v), "Scored_pct": 100 * d.Valid.mean()}
        for t, g, p in targets:
            for k, val in acc(v[g], v[p]).items():
                row[f"{t}_{k}"] = val
            if by_dai:
                for dai in (7, 10, 14):
                    vd = v[v.DAI == dai]
                    row[f"Detect_{dai}DAI_pct"] = 100 * d[d.DAI == dai].Valid.mean()
                    for k, val in acc(vd[g], vd[p]).items():
                        row[f"{t}_{dai}DAI_{k}"] = val
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(per_seed):
    """Mean and SD over seeds for every numeric column; index = model in display order."""
    num = per_seed.drop(columns=["Seed"]).groupby("Model")
    mean, sd = num.mean().loc[C.NAMES], num.std(ddof=1).loc[C.NAMES]
    return mean, sd


def _abs_err(long, model, p, g):
    d = long[long.Model == model]
    e = (d[p] - d[g]).abs().where(d.Valid)
    return pd.DataFrame({"Seed": d.Seed.values, "Key": d.Key.values, "e": e.values}).pivot(
        index="Key", columns="Seed", values="e")


def paired_tests(long, targets):
    """Seed-averaged and per-seed paired Wilcoxon tests of each model versus RF-DETR Large."""
    out = []
    for t, g, p in targets:
        R = _abs_err(long, C.REF, p, g)
        block = []
        for m in C.NAMES:
            if m == C.REF:
                continue
            O = _abs_err(long, m, p, g)
            idx = R.index[R.notna().all(axis=1)].intersection(O.index[O.notna().all(axis=1)])
            a_ref, a_oth = R.loc[idx].mean(axis=1), O.loc[idx].mean(axis=1)
            diff = a_oth - a_ref
            pv = wilcoxon(a_oth, a_ref).pvalue if (diff != 0).any() else 1.0
            row = {"Target": t, "Model": m, "n_images": len(idx), "MAE_model": a_oth.mean(),
                   "MAE_RFDETR_Large": a_ref.mean(), "Images_Large_better": int((diff > 0).sum()),
                   "Images_tie": int((diff == 0).sum()), "Images_Large_worse": int((diff < 0).sum()), "p": pv}
            for s in C.SEEDS:
                both = R.index[R[s].notna() & O.loc[R.index, s].notna()]
                a, b = O.loc[both, s], R.loc[both, s]
                row[f"seed{s}_n"] = len(both)
                row[f"seed{s}_MAE_model"], row[f"seed{s}_MAE_Large"] = a.mean(), b.mean()
                row[f"seed{s}_p"] = wilcoxon(a, b).pvalue if ((a - b) != 0).any() else 1.0
                row[f"seed{s}_dir"] = 1 if a.mean() > b.mean() else -1
            block.append(row)
        b = pd.DataFrame(block)
        b["p_Holm"] = holm(b.p)
        for s in C.SEEDS:
            b[f"seed{s}_p_Holm"] = holm(b[f"seed{s}_p"])
        sig = np.array([[(b[f"seed{s}_p_Holm"].iloc[i] < 0.05) * b[f"seed{s}_dir"].iloc[i] for s in C.SEEDS]
                        for i in range(len(b))])
        b["Seeds_Large_better"] = (sig == 1).sum(axis=1)
        b["Seeds_Large_worse"] = (sig == -1).sum(axis=1)
        b["Direction"] = np.where(b.MAE_model > b.MAE_RFDETR_Large, "Large lower error", "Large higher error")
        out.append(b)
    return pd.concat(out, ignore_index=True)


def detection_tests(long):
    """Per-seed exact McNemar test of main-spike detection, each model versus RF-DETR Large (McC)."""
    rows = []
    for s in C.SEEDS:
        ref = long[(long.Seed == s) & (long.Model == C.REF)].set_index("Key").Valid
        block = []
        for m in C.NAMES:
            if m == C.REF:
                continue
            o = long[(long.Seed == s) & (long.Model == m)].set_index("Key").Valid.loc[ref.index]
            b, c = int((ref & ~o).sum()), int((~ref & o).sum())
            block.append({"Seed": s, "Model": m, "Detected_Large_only": b, "Detected_model_only": c,
                          "p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0})
        block = pd.DataFrame(block)
        block["p_Holm"] = holm(block.p)
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def sig_symbol(row):
    """'*' = RF-DETR Large significantly lower error (seed-averaged test); '#' = significantly higher."""
    if row.p_Holm >= 0.05:
        return ""
    return "*" if row.MAE_model > row.MAE_RFDETR_Large else "#"


def fmt_p(p):
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"
