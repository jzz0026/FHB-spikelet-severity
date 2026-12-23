#!/usr/bin/env python3
"""
Fig 5 and Fig S1: 13 models on the McConachie et al. single-spike images (n = 2,576; 7 / 10 / 14 DAI), three seeds.

Fig 5 (layout as Manuscript_4 Fig 5, 2 x 3)
  a main-spike detection (%), b Pearson r, c RMSE of the infected ratio (all DAI), d-f RMSE at 7 / 10 / 14 DAI.
  Each model is evaluated on the images in which it detected a main spike in that seed; marker / bar = mean of three
  seeds, error bar = SD of the three seeds. '*' / '#' in c: seed-averaged paired Wilcoxon versus RF-DETR Large (Holm P < 0.05).
Fig S1 (replaces the Manuscript_4 common-subset figure: only 245 images were scored by all 13 models in all 3 seeds)
  paired comparison of each model with RF-DETR Large on the images scored by both models in all three seeds:
  mean absolute error of the seed-averaged per-image error, model versus RF-DETR Large, with n and Holm P;
  right column: seeds (of 3) in which the per-seed test was significant.
Outputs: $FHB_RESULTS/figures/Fig5.*, FigS1.*; $FHB_RESULTS/Fig5_metrics_per_seed_McC.csv, Fig5_metrics_3seeds_McC.csv,
         Fig5_paired_tests_3seeds_McC.csv, Fig5_detection_tests_per_seed_McC.csv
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
from plot_style import (load, per_seed_metrics, summarise, paired_tests, detection_tests, sig_symbol, fmt_p,
                          MCC_TARGETS, NAMES, COLORS, GROUPS, REF, WORK, PUB_RC, MM, save, SEEDS, MODELS)

plt.rcParams.update(PUB_RC)
long = load("McC")
ps = per_seed_metrics(long, MCC_TARGETS, by_dai=True)
mean, sd = summarise(ps)
tests = paired_tests(long, MCC_TARGETS)
det = detection_tests(long)
ps.to_csv(WORK / "Fig5_metrics_per_seed_McC.csv", index=False)
mean.add_suffix("_mean").join(sd.add_suffix("_SD")).to_csv(WORK / "Fig5_metrics_3seeds_McC.csv")
tests.to_csv(WORK / "Fig5_paired_tests_3seeds_McC.csv", index=False)
det.to_csv(WORK / "Fig5_detection_tests_per_seed_McC.csv", index=False)
print(mean[["Scored_pct", "Ratio_r", "Ratio_RMSE", "Ratio_7DAI_RMSE", "Ratio_10DAI_RMSE", "Ratio_14DAI_RMSE"]].round(3))
print(sd[["Scored_pct", "Ratio_RMSE"]].round(3))
print(tests[["Model", "n_images", "MAE_model", "MAE_RFDETR_Large", "p_Holm", "Seeds_Large_better",
             "Seeds_Large_worse"]].round(4).to_string(index=False))
dsig = det.assign(s=(det.p_Holm < 0.05) * np.sign(det.Detected_Large_only - det.Detected_model_only)).groupby("Model").s
print("detection, seeds Large significantly higher / lower:\n",
      pd.DataFrame({"higher": dsig.apply(lambda v: (v > 0).sum()), "lower": dsig.apply(lambda v: (v < 0).sum())}))

x = np.arange(len(NAMES))
seedval = lambda col: np.array([[ps[(ps.Seed == s) & (ps.Model == m)][col].iloc[0] for s in SEEDS] for m in NAMES])
RMSE_COLS = ["Ratio_RMSE", "Ratio_7DAI_RMSE", "Ratio_10DAI_RMSE", "Ratio_14DAI_RMSE"]
RMSE_TOP = max((mean[c] + sd[c]).max() for c in RMSE_COLS) * 1.30
tt = tests.set_index("Model")
panels = [("Scored_pct", "Main spike detected (%)", "Main spike detection (n = 2,576)", "{:.1f}", "pct"),
          ("Ratio_r", "Pearson's $r$", "Infected ratio, all DAI", "{:.2f}", "dot"),
          ("Ratio_RMSE", "RMSE (ratio)", "Infected ratio, all DAI", "{:.3f}", "bar*"),
          ("Ratio_7DAI_RMSE", "RMSE (ratio)", "7 DAI", "{:.3f}", "bar"),
          ("Ratio_10DAI_RMSE", "RMSE (ratio)", "10 DAI", "{:.3f}", "bar"),
          ("Ratio_14DAI_RMSE", "RMSE (ratio)", "14 DAI", "{:.3f}", "bar")]
fig, axes = plt.subplots(2, 3, figsize=(180 * MM, 124 * MM), sharex=True)
for k, (ax, (col, ylab, title, fmt, kind)) in enumerate(zip(axes.flat, panels)):
    vals, sv = mean.loc[NAMES, col].values, seedval(col)
    sdv = sd.loc[NAMES, col].values
    cap = 100.0 if kind == "pct" else (1.0 if kind == "dot" else np.inf)
    yerr = np.vstack([sdv, np.minimum(sdv, cap - vals)])   # upper bar truncated at the possible maximum
    EB = dict(fmt="none", ecolor="#202020", elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=5)
    if kind == "dot":
        lo, top = 0.4, 1.075
        ax.vlines(x, lo, vals - sdv, color="#E5E7EB", lw=0.6, zorder=2)
        ax.errorbar(x, vals, yerr=yerr, **EB)
        ax.scatter(x, vals, s=16, c=COLORS, edgecolors="white", linewidths=0.4, zorder=6)
        ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    else:
        lo, top = 0, (135 if kind == "pct" else RMSE_TOP)
        ax.bar(x, vals, width=0.72, color=COLORS, edgecolor="white", linewidth=0.4, zorder=3)
        ax.errorbar(x, vals, yerr=yerr, **EB)
        if kind == "pct":
            ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(lo, top)
    labs = [fmt.format(v) + (sig_symbol(tt.loc[m]) if kind == "bar*" and m != REF else "") for m, v in zip(NAMES, vals)]
    for xi, v, e, lab in zip(x, vals, sdv, labs):
        ax.text(xi, min(v + e, cap) + (top - lo) * 0.03, lab, ha="center", va="bottom", fontsize=5.0, rotation=90,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.15, alpha=0.85), zorder=7)
    ax.axhline(mean.loc[REF, col], color="#202020", ls=(0, (3, 2)), lw=0.7, zorder=3)
    ax.set_xticks(x)
    ax.set_xlim(-0.6, len(NAMES) - 0.4)
    ax.set_ylabel(ylab, labelpad=2)
    ax.set_title(title, fontsize=7.2, fontweight="bold", pad=6)
    if k < 3:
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
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6.3, handlelength=1.4,
           columnspacing=1.4, bbox_to_anchor=(0.5, 0.999))
fig.subplots_adjust(left=0.065, right=0.99, top=0.865, bottom=0.16, hspace=0.30, wspace=0.30)
save(fig, "Fig3")   # Manuscript_5 renumbering: McC comparison is Figure 3
plt.close(fig)

# ------------------------------------------------------------------ Fig S1: paired comparison with RF-DETR Large
# a: main-spike detection on all 2,576 images (mean of three seeds; per-seed exact McNemar, Holm within seed)
# b: absolute error of the infected ratio on the images scored by both models in all three seeds
others = [m for m in NAMES if m != REF]
col_of = dict(zip(NAMES, COLORS))
dsg = det.assign(sig=(det.p_Holm < 0.05), up=det.Detected_Large_only > det.Detected_model_only)
fig = plt.figure(figsize=(180 * MM, 92 * MM))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.78, left=0.115, right=0.775, top=0.80, bottom=0.12)
y = np.arange(len(others))[::-1]


def seeds_txt(b, w):
    return " / ".join(([f"{b}/3"] if b else []) + ([f"{w}/3 rev."] if w else [])) or "0/3"


def dumbbell(ax, a_ref, a_mod, xlab, cols, xmax):
    for yi, m in zip(y, others):
        ax.plot([a_ref[m], a_mod[m]], [yi, yi], color="#BFC3C9", lw=1.2, zorder=1)
        ax.scatter(a_ref[m], yi, s=20, facecolor="white", edgecolor="#202020", lw=0.8, zorder=3)
        ax.scatter(a_mod[m], yi, s=20, color=col_of[m], edgecolor="white", lw=0.4, zorder=3)
        for xx, (_, val) in zip(cols[0], cols[1](m)):
            ax.text(xx, yi, val, transform=ax.get_yaxis_transform(), va="center", fontsize=5.8)
    for xx, lab in zip(cols[0], [h for h, _ in cols[1](others[0])]):
        ax.text(xx, len(others) - 0.3, lab, transform=ax.get_yaxis_transform(), va="bottom", fontsize=5.8,
                fontweight="bold")
    ax.set_yticks(y)
    ax.set_ylim(-0.7, len(others) - 0.3)
    ax.set_xlim(*xmax) if isinstance(xmax, tuple) else ax.set_xlim(0, xmax)
    ax.set_xlabel(xlab, fontsize=6.3)
    ax.xaxis.grid(True, color="#E5E7EB", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(axis="y", length=0)


ax = fig.add_subplot(gs[0])
dmean = mean.Scored_pct


def det_cols(m):
    g = dsg[dsg.Model == m]
    return [("Runs sig.", seeds_txt(int((g.sig & g.up).sum()), int((g.sig & ~g.up).sum())))]


dumbbell(ax, {m: dmean[REF] for m in others}, dmean, "Main spike detected (% of 2,576 images; mean of 3 runs)",
         ([1.03], det_cols), (20, 102))
ax.set_yticklabels(others)
ax.text(-0.42, 1.10, "a", transform=ax.transAxes, fontsize=9, fontweight="bold")
ax = fig.add_subplot(gs[1])


def err_cols(m):
    r = tt.loc[m]
    return [("Images", f"{int(r.n_images):,}"), ("$p$ (Holm)", fmt_p(r.p_Holm)),
            ("Runs sig.", seeds_txt(int(r.Seeds_Large_better), int(r.Seeds_Large_worse)))]


dumbbell(ax, tt.MAE_RFDETR_Large, tt.MAE_model, "Mean absolute error of the infected ratio\n(averaged over runs; images scored by both models)",
         ([1.03, 1.24, 1.47], err_cols), tt[["MAE_model", "MAE_RFDETR_Large"]].values.max() * 1.12)
ax.set_yticklabels([])
ax.text(-0.08, 1.10, "b", transform=ax.transAxes, fontsize=9, fontweight="bold")
handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#202020",
                  markersize=4.5, label="RF-DETR Large")]
handles += [Line2D([0], [0], marker="o", color="none", markerfacecolor=c, markeredgecolor="white", markersize=4.5,
                   label=lab) for lab, c in GROUPS.values()]
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=5.8, bbox_to_anchor=(0.5, 0.995),
           columnspacing=0.9, handletextpad=0.2)
save(fig, "Fig4")   # Manuscript_6: main-text Figure 4   # renumbered by first citation
