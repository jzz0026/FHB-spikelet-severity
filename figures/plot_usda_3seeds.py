#!/usr/bin/env python3
"""
Fig 4 (USDA natural background, n = 53) and Fig S4 (USDA black background, n = 90): 13 models, three seeds.

Layout as Manuscript_4 Fig 4 (2 x 3: Pearson r on top, RMSE below; total / infected / ratio).
  - marker / bar = mean of the three seeds; error bar = SD of the three seeds
  - value label = mean; '*' / '#' = per-image absolute error of the model significantly higher / lower than that of
    RF-DETR Large (seed-averaged paired Wilcoxon, Holm-adjusted P < 0.05; evaluation.metrics.paired_tests)
Outputs
  $FHB_RESULTS/figures/Fig4.{pdf,tiff,png}            $FHB_RESULTS/Fig4_metrics_3seeds_USDA_natural.csv, Fig4_paired_tests_3seeds_USDA_natural.csv
  $FHB_RESULTS/figures/FigS4.{pdf,tiff,png}           $FHB_RESULTS/FigS4_metrics_3seeds_USDA_black.csv,  FigS4_paired_tests_3seeds_USDA_black.csv
Run: python Fig4_plot_13models_USDA_3seeds.py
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
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from plot_style import (load, per_seed_metrics, summarise, paired_tests, sig_symbol, USDA_TARGETS, NAMES, COLORS,
                          GROUPS, REF, WORK, PUB_RC, MM, save, SEEDS)

plt.rcParams.update(PUB_RC)


OUTNAME = {"Fig4": "Fig2", "FigS2": "FigS1"}   # CSV names keep the old prefix


def run(testset, figname, n_img, r_lo):
    long = load(testset)
    ps = per_seed_metrics(long, USDA_TARGETS)
    mean, sd = summarise(ps)
    tests = paired_tests(long, USDA_TARGETS)
    tag = testset.replace("USDA_", "USDA_")
    ps.to_csv(WORK / f"{figname}_metrics_per_seed_{tag}.csv", index=False)
    out = mean.add_suffix("_mean").join(sd.add_suffix("_SD"))
    out.to_csv(WORK / f"{figname}_metrics_3seeds_{tag}.csv")
    tests.to_csv(WORK / f"{figname}_paired_tests_3seeds_{tag}.csv", index=False)
    print(f"\n=== {testset}")
    print(mean[["n_scored", "Total_r", "Total_RMSE", "Infected_r", "Infected_RMSE", "Ratio_r", "Ratio_RMSE"]].round(3))
    print(tests[["Target", "Model", "n_images", "MAE_model", "MAE_RFDETR_Large", "p_Holm", "Seeds_Large_better",
                 "Seeds_Large_worse"]].round(4).to_string(index=False))

    x = np.arange(len(NAMES))
    panels = [("Total_r", "Pearson's $r$", "Total spikelets", "{:.2f}"),
              ("Infected_r", "Pearson's $r$", "Infected spikelets", "{:.2f}"),
              ("Ratio_r", "Pearson's $r$", "Infected ratio", "{:.2f}"),
              ("Total_RMSE", "RMSE (spikelets)", "Total spikelets", "{:.2f}"),
              ("Infected_RMSE", "RMSE (spikelets)", "Infected spikelets", "{:.2f}"),
              ("Ratio_RMSE", "RMSE (ratio)", "Infected ratio", "{:.3f}")]
    fig, axes = plt.subplots(2, 3, figsize=(180 * MM, 122 * MM), sharex=True)
    R_TOP = 1.075
    for k, (ax, (col, ylab, title, fmt)) in enumerate(zip(axes.flat, panels)):
        vals = mean.loc[NAMES, col].values
        sdv = sd.loc[NAMES, col].values
        cap = 1.0 if col.endswith("_r") else np.inf
        yerr = np.vstack([sdv, np.minimum(sdv, cap - vals)])   # upper bar truncated at r = 1
        EB = dict(fmt="none", ecolor="#202020", elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=5)
        target = col.split("_")[0]
        if col.endswith("_r"):
            lo = r_lo
            ax.vlines(x, lo, vals - sdv, color="#E5E7EB", lw=0.6, zorder=2)
            ax.errorbar(x, vals, yerr=yerr, **EB)
            ax.scatter(x, vals, s=16, c=COLORS, edgecolors="white", linewidths=0.4, zorder=6)
            ax.set_ylim(lo, R_TOP)
            ax.set_yticks(np.round(np.arange(lo, 1.001, 0.1), 1))
            top, base = R_TOP, lo
            labs = [fmt.format(v) for v in vals]
        else:
            ax.bar(x, vals, width=0.72, color=COLORS, edgecolor="white", linewidth=0.4, zorder=3)
            ax.errorbar(x, vals, yerr=yerr, **EB)
            top, base = (vals + sdv).max() * 1.30, 0
            ax.set_ylim(0, top)
            tt = tests[tests.Target == target].set_index("Model")
            labs = [fmt.format(v) + ("" if m == REF else sig_symbol(tt.loc[m])) for m, v in zip(NAMES, vals)]
        span = top - base
        for xi, v, e, lab in zip(x, vals, sdv, labs):
            ax.text(xi, min(v + e, cap) + span * 0.03, lab, ha="center", va="bottom", fontsize=5.0, rotation=90,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.15, alpha=0.85), zorder=7)
        ax.axhline(mean.loc[REF, col], color="#202020", ls=(0, (3, 2)), lw=0.7, zorder=3)
        ax.set_xticks(x)
        ax.set_xlim(-0.6, len(NAMES) - 0.4)
        ax.set_ylabel(ylab, labelpad=2)
        if k < 3:
            ax.set_title(title, fontsize=7.5, fontweight="bold", pad=7)
            ax.tick_params(axis="x", length=0, labelbottom=False)
        else:
            ax.set_xticklabels(NAMES, rotation=90, ha="center", va="top")
            ax.tick_params(axis="x", pad=1, length=0)
            ax.get_xticklabels()[NAMES.index(REF)].set_fontweight("bold")
        ax.yaxis.grid(True, color="#E5E7EB", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(axis="y", pad=1.5)
        ax.text(-0.17, 1.04, "abcdef"[k], transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")

    handles = [Patch(facecolor=c, label=lab) for lab, c in GROUPS.values()]
    handles.append(Line2D([0], [0], marker="|", color="none", markeredgecolor="#202020", markersize=7,
                          markeredgewidth=0.7, label="± SD of three training runs"))
    handles.append(Line2D([0], [0], color="#202020", ls=(0, (3, 2)), lw=0.7, label="RF-DETR Large (mean)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6.3,
               handlelength=1.4, columnspacing=1.4, bbox_to_anchor=(0.5, 0.999))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.865, bottom=0.165, hspace=0.24, wspace=0.30)
    save(fig, OUTNAME.get(figname, figname))   # Manuscript_5 renumbering: USDA comparison is Figure 2
    plt.close(fig)
    return mean, sd, tests


if __name__ == "__main__":
    run("USDA_natural", "Fig4", 53, 0.6)
    run("USDA_black", "FigS2", 90, 0.3)
