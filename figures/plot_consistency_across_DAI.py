#!/usr/bin/env python3
"""
Fig S4: ground-truth-free consistency of the predictions across disease progression (McConachie et al. images:
the same spikes photographed at 7, 10 and 14 DAI), three seeds.

a  Total spikelets of a spike do not change between days: mean within-spike SD of the predicted total over the three
   days. Each model is compared with RF-DETR Large on the spikes that both models scored on all three days in that
   seed (avoids the tiny 13-model common subset); value = mean over seeds, dots = seeds.
   (The % of spikes whose predicted infected count drops by >= 2 between days is computed and written to the CSV /
   Table S3 but not plotted: it is confounded by the under-estimation of infection of most baselines.)
   The change of the mean predicted total since 7 DAI (systematic drift) is written to FigS4_total_drift_*.csv /
   Table S3B but not plotted.
b  Mean signed error of the infected ratio (predicted - observed) at 7, 10 and 14 DAI (all images scored by the model;
   mean over seeds) - shows whether a model follows the observed increase in severity.
Outputs: $FHB_RESULTS/figures/FigS4.*; $FHB_RESULTS/FigS4_consistency_per_seed.csv, FigS4_consistency_3seeds.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import config as C
from plot_style import (SEEDS, MODELS, NAMES, COLORS, GROUPS, REF, WORK, PUB_RC, MM, save, load,
                          per_seed_metrics, summarise, MCC_TARGETS)

plt.rcParams.update(PUB_RC)


def heads(seed, key):
    x = pd.read_csv(C.RESULTS / f"seed{seed}" / f"{key}_McC.csv")
    x = x[(x.Status == "success") & x.Predicted_Ratio.notna() & x.Image_Filename.str.endswith(".jpg")].copy()
    x["hid"] = x.Sample_Key.str.replace(r"_\d+DAI$", "", regex=True)
    c = x.groupby("hid").DAI.nunique()
    x = x[x.hid.isin(c[c == 3].index)]
    t = x.pivot_table(index="hid", columns="DAI", values="Predicted_Total_Spikelets")
    i = x.pivot_table(index="hid", columns="DAI", values="Predicted_Infected_Spikelets")
    return t, i


def stats(t, i, idx):
    t, i = t.loc[idx], i.loc[idx]
    drop2 = ((i[10] - i[7]) <= -2) | ((i[14] - i[10]) <= -2)
    return t.std(axis=1).mean(), 100 * drop2.mean()


rows, drift_rows = [], []
for s in SEEDS:
    H = {n: heads(s, k) for n, _, _, k in MODELS}
    for n in NAMES:
        if n == REF:
            continue
        idx = H[n][0].index.intersection(H[REF][0].index)
        sd_m, dr_m = stats(*H[n], idx)
        sd_r, dr_r = stats(*H[REF], idx)
        rows.append(dict(Seed=s, Model=n, n_heads=len(idx), TotalSD_model=sd_m, TotalSD_Large=sd_r,
                         InfDrop2_model=dr_m, InfDrop2_Large=dr_r))
    for n in NAMES:   # drift of the mean predicted total, each model on its own spikes scored on all three days
        t = H[n][0]
        drift_rows.append(dict(Seed=s, Model=n, n_heads=len(t), **{f"Total_{d}DAI": t[d].mean() for d in (7, 10, 14)}))
ps = pd.DataFrame(rows)
ps.to_csv(WORK / "FigS4_consistency_per_seed.csv", index=False)
dr = pd.DataFrame(drift_rows)
for d in (10, 14):
    dr[f"Change_{d}DAI"] = dr[f"Total_{d}DAI"] - dr["Total_7DAI"]
dr.to_csv(WORK / "FigS4_total_drift_per_seed.csv", index=False)
drm = dr.drop(columns="Seed").groupby("Model").mean().loc[NAMES]
drs = dr.drop(columns="Seed").groupby("Model").std(ddof=1).loc[NAMES]
drm.add_suffix("_mean").join(drs.add_suffix("_SD")).to_csv(WORK / "FigS4_total_drift_3seeds.csv")
print(drm.round(2))
agg = ps.groupby("Model").agg(["mean", "std"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg = agg.loc[[n for n in NAMES if n != REF]]
agg.drop(columns=["Seed_mean", "Seed_std"]).to_csv(WORK / "FigS4_consistency_3seeds.csv")
print(agg[["n_heads_mean", "TotalSD_model_mean", "TotalSD_Large_mean", "InfDrop2_model_mean",
           "InfDrop2_Large_mean"]].round(3))

long = load("McC")
pm = per_seed_metrics(long, MCC_TARGETS, by_dai=True)
mean, _ = summarise(pm)
print(mean[["Ratio_7DAI_Bias", "Ratio_10DAI_Bias", "Ratio_14DAI_Bias"]].round(3))

others = [n for n in NAMES if n != REF]
col = dict(zip(NAMES, COLORS))
# Manuscript_5: panel "infected drop >= 2" removed from the figure (confounded by the under-estimation of infection of
# most baselines; values kept in Supplementary Table S3). Panels: a = within-spike SD of total, b = bias by DAI.
fig = plt.figure(figsize=(150 * MM, 88 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.1], wspace=0.45, left=0.17, right=0.98, top=0.82, bottom=0.13)
y = np.arange(len(others))[::-1]
ax = fig.add_subplot(gs[0])
key = "TotalSD"
for yi, n in zip(y, others):
    a, b = agg.loc[n, f"{key}_Large_mean"], agg.loc[n, f"{key}_model_mean"]
    ax.plot([a, b], [yi, yi], color="#BFC3C9", lw=1.1, zorder=1)
    ax.scatter(a, yi, s=18, facecolor="white", edgecolor="#202020", lw=0.8, zorder=3)
    ax.scatter(b, yi, s=18, color=col[n], edgecolor="white", lw=0.4, zorder=3)
    sv = ps[ps.Model == n][f"{key}_model"].values
    ax.scatter(sv, [yi - 0.28] * len(sv), s=2.5, color="#202020", lw=0, zorder=4)
ax.set_yticks(y)
ax.set_yticklabels(others)
ax.set_ylim(-0.8, len(others) - 0.4)
ax.set_xlim(0, None)
ax.set_xlabel("Within-spike SD of predicted total\nspikelets across 7–14 DAI", fontsize=6.5)
ax.tick_params(axis="y", length=0)
ax.xaxis.grid(True, color="#E5E7EB", lw=0.5)
ax.set_axisbelow(True)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
fig.text(0.012, 0.835, "a", fontsize=9, fontweight="bold")
ax = fig.add_subplot(gs[1])
xd = np.array([7, 10, 14])
for n, c in zip(NAMES, COLORS):
    v = [mean.loc[n, f"Ratio_{d}DAI_Bias"] for d in xd]
    lw, z = (1.6, 4) if n == REF else (0.8, 2)
    ax.plot(xd, v, color=c if n != REF else "#202020", lw=lw, marker="o", ms=2.5 if n != REF else 3.2, zorder=z,
            alpha=1 if n == REF or c != GROUPS["RF-DETR"][1] else 0.7)
ax.axhline(0, color="#8a8984", lw=0.6, ls=(0, (3, 2)))
ax.set_xticks(xd)
ax.set_xlabel("Days after inoculation", fontsize=6.5)
ax.set_ylabel("Mean signed error of infected ratio\n(predicted − observed)", fontsize=6.5)
ax.yaxis.grid(True, color="#E5E7EB", lw=0.5)
ax.set_axisbelow(True)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.text(-0.30, 1.03, "b", transform=ax.transAxes, fontsize=9, fontweight="bold")
handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#202020",
                  markersize=4, label="RF-DETR Large (a, same spikes)")]
handles += [Line2D([0], [0], marker="o", color="none", markerfacecolor=c, markeredgecolor="white", markersize=4,
                   label=lab) for lab, c in GROUPS.values()]
handles += [Line2D([0], [0], marker="o", color="none", markerfacecolor="#202020", markeredgewidth=0, markersize=2.2,
                   label="Individual runs (a)"),
            Line2D([0], [0], color="#202020", lw=1.6, marker="o", ms=3, label="RF-DETR Large (b)")]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6.0, bbox_to_anchor=(0.5, 0.999),
           columnspacing=1.0, handletextpad=0.3)
save(fig, "FigS4")   # Manuscript_6   # renumbered by first citation
