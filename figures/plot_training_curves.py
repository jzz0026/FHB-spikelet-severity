#!/usr/bin/env python3
"""
Validation mAP50:95 during training (300 epochs, no early stopping) for the 17 models and three seeds.
RF-DETR: val/ema_mAP_50_95 in $FHB_MODELS/seed<s>/<key>/metrics.csv (EMA weights, as used for the checkpoint);
Ultralytics: metrics/mAP50-95(B) in $FHB_MODELS/seed<s>/<key>/results.csv.
Marker = epoch of the checkpoint used (highest validation mAP50:95).
Outputs: $FHB_RESULTS/figures/FigS3.*; $FHB_RESULTS/FigS5_best_epochs.csv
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
from plot_style import SEEDS, MODELS, GROUPS, WORK, PUB_RC, MM, save

plt.rcParams.update(PUB_RC)
SEED_STYLE = {0: "-", 1: (0, (4, 1.5)), 2: (0, (1, 1))}


def curve(seed, key):
    """Validation mAP50:95 per epoch, from the training logs in $FHB_MODELS/seed<seed>/<key>/."""
    run = C.MODELS / f"seed{seed}" / key
    if key.startswith("rfdetr"):
        d = pd.read_csv(run / "metrics.csv")
        d = d[d["val/ema_mAP_50_95"].notna()].groupby("epoch")["val/ema_mAP_50_95"].last()
        return d.index.values + 1, d.values
    d = pd.read_csv(run / "results.csv")
    d.columns = d.columns.str.strip()
    return d.epoch.values, d["metrics/mAP50-95(B)"].values


rows = []
fig, axes = plt.subplots(4, 5, figsize=(180 * MM, 145 * MM), sharex=True, sharey=True)
for ax, (name, grp, _, key) in zip(axes.flat, MODELS):
    c = GROUPS[grp][1]
    for s in SEEDS:
        e, v = curve(s, key)
        i = int(np.nanargmax(v))
        rows.append(dict(Model=name, Seed=s, Epochs=int(e.max()), Best_epoch=int(e[i]), Best_mAP50_95=float(v[i]),
                         Last_mAP50_95=float(v[-1])))
        ax.plot(e, v, color=c, lw=0.6, ls=SEED_STYLE[s])
        ax.scatter(e[i], v[i], s=9, color=c, edgecolor="#202020", lw=0.4, zorder=4)
    ax.set_title(name, fontsize=6.6, fontweight="bold", pad=2)
    ax.set_ylim(0.55, 0.80)
    ax.set_xlim(0, 300)
    ax.set_xticks([0, 100, 200, 300])
    ax.yaxis.grid(True, color="#E5E7EB", lw=0.4)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
for ax in axes.flat[len(MODELS):]:
    ax.axis("off")
for ax in axes[:, 0]:
    ax.set_ylabel("Validation mAP50:95", fontsize=6.5)
for ax in axes[-1, :]:
    ax.set_xlabel("Epoch", fontsize=6.5)
for j in (2, 3, 4):
    axes[2, j].tick_params(labelbottom=True)
    axes[2, j].set_xlabel("Epoch", fontsize=6.5)
handles = [Line2D([0], [0], color="#52514e", lw=0.8, ls=SEED_STYLE[s], label=f"Seed {s}") for s in SEEDS]
handles.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="#9CA3AF", markeredgecolor="#202020",
                      markersize=3.5, label="Checkpoint used (best epoch)"))
axes[3, 3].legend(handles=handles, loc="center left", frameon=False, fontsize=6.3, bbox_to_anchor=(0.05, 0.5))
fig.subplots_adjust(left=0.07, right=0.99, top=0.96, bottom=0.06, hspace=0.38, wspace=0.12)
save(fig, "FigS3")   # renumbered by first citation
be = pd.DataFrame(rows)
be.to_csv(WORK / "FigS5_best_epochs.csv", index=False)
print(be.pivot(index="Model", columns="Seed", values="Best_epoch").loc[[m[0] for m in MODELS]])
