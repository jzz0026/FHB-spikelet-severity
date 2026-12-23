import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
#!/usr/bin/env python3
"""
Supplementary figure — the USDA black-background images (n = 90, excluded from the main results) are over-exposed,
and RF-DETR Large over-counts infected spikelets on them as the amount of bright, non-green tissue increases.

a  illustrative examples: USDA natural-background image (clipping closest to the group median) and the
   black-background image with the largest over-count of infected spikelets; clipped pixels (any RGB channel >= 250)
   in cyan; spikelets counted by RF-DETR Large (red = infected, green = healthy)
b  % clipped spikelet pixels, three datasets
c  per-image count error (predicted - observed) of total and infected spikelets, USDA natural vs black
d  signed severity error vs % bright non-green spikelet pixels (V >= 200 and a* > -8), with OLS fits

Inputs : FigS3_glare_per_image.csv (clipping), FigS3_color_hist_index.csv + FigS3_color_hist.npz (colour measure,
         counts), FigS3_threshold_sensitivity.csv, prediction JSONs; model prediction CSVs (Table S8)
Outputs: $FHB_RESULTS/figures/FigS2.{pdf,tiff,png}; $FHB_RESULTS/FigS3_stats.csv
"""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

W = C.RESULTS
WS = C.TESTSETS   # image folders
FIGDIR = C.RESULTS / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
JS = W / "Large_seed0_USDA_labels"
DS = [("USDA natural", "USDA natural background", "#2171B5"),
      ("McConachie et al.", "McConachie et al.", "#737373"),
      ("USDA black", "USDA black background", "#CB181D")]
COL = {k: c for k, _, c in DS}; LAB = {k: l for k, l, _ in DS}

# ------------------------------------------------------------------ data
clip = pd.read_csv(W / "FigS3_glare_per_image.csv")[["Dataset", "Image_Filename", "Clipped_pct"]].dropna()
idx = pd.read_csv(W / "FigS3_color_hist_index.csv")
H = np.load(W / "FigS3_color_hist.npz")
hv = H["hist_Va"]
vi, ai = np.searchsorted(H["V_edges"], 200), np.searchsorted(H["a_edges"], -8)
idx["BNG_pct"] = 100 * hv[:, vi:, ai:].sum((1, 2)) / hv.sum((1, 2))       # bright non-green tissue
idx["Err_pp"] = 100 * (idx.Pred_ratio - idx.GT_ratio)
idx["GT_pct"] = 100 * idx.GT_ratio
usda = idx[idx.Dataset.str.startswith("USDA")].copy()
usda["dTotal"] = usda.Pred_total - usda.GT_total
usda["dInfected"] = usda.Pred_infected - usda.GT_infected
sens = pd.read_csv(W / "FigS3_threshold_sensitivity.csv")
sens = sens[sens.Measure == "Bright non-green"]


def ols_adj(x, y, z):
    X = np.column_stack([np.ones(len(x)), x, z]); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b; df = len(y) - 3
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (r @ r) / df)
    return b[1], 2 * stats.t.sf(abs(b[1] / se[1]), df)


rows = []
for k, *_ in DS:
    c = clip[clip.Dataset == k].Clipped_pct
    s = idx[idx.Dataset == k]
    e = stats.linregress(s.BNG_pct, s.Err_pp)
    t = stats.t.ppf(0.975, len(s) - 2)
    a, ap = ols_adj(s.BNG_pct.values, s.Err_pp.values, s.GT_pct.values)
    ss = sens[sens.Dataset == k]
    r = dict(Dataset=k, n=len(s), Clipped_median=c.median(), Clipped_Q1=c.quantile(.25), Clipped_Q3=c.quantile(.75),
             BNG_median=s.BNG_pct.median(), Err_slope=e.slope, Err_slope_lo=e.slope - t * e.stderr,
             Err_slope_hi=e.slope + t * e.stderr, Err_r=e.rvalue, Err_P=e.pvalue,
             Err_slope_adjGT=a, Err_P_adjGT=ap,
             Sensitivity_sig_pos=f"{((ss.P < 0.05) & (ss.Slope > 0)).sum()}/{len(ss)}",
             Sensitivity_sig_pos_adjGT=f"{((ss.P_adjGT < 0.05) & (ss.Slope_adjGT > 0)).sum()}/{len(ss)}")
    if k.startswith("USDA"):
        u = usda[usda.Dataset == k]
        for q in ("dTotal", "dInfected"):
            r[f"{q}_mean"] = u[q].mean(); r[f"{q}_P_vs0"] = stats.wilcoxon(u[q]).pvalue
    rows.append(r)
st = pd.DataFrame(rows).set_index("Dataset")
bl = clip[clip.Dataset == "USDA black"].Clipped_pct
st["Clipped_P_vs_black"] = [stats.mannwhitneyu(bl, clip[clip.Dataset == k].Clipped_pct).pvalue
                            if k != "USDA black" else np.nan for k in st.index]
st.to_csv(W / "FigS3_stats.csv")

# ------------------------------------------------------------------ figure
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic",
})
fig = plt.figure(figsize=(180 * MM, 150 * MM))
outer = gridspec.GridSpec(2, 1, height_ratios=[1, 1], hspace=0.40, figure=fig, left=0.085, right=0.985, top=0.95,
                          bottom=0.10)
top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], width_ratios=[1, 1, 0.22, 1.25], wspace=0.08)
bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1, 1.6], wspace=0.32)
rng = np.random.default_rng(0)


def img_path(fn):
    for folder in ("USDA_natural", "USDA_black"):
        p = WS / folder / fn
        if p.exists():
            return p


def clean(ax):
    ax.grid(True, color="#E5E7EB", lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


# a: examples
cn = clip[clip.Dataset == "USDA natural"]
# example with clipping close to the group median (0.50% vs median 0.49%) and intermediate severity
# (9 of 14 spikelets infected), so that healthy and infected spikelets are both visible
ex_nat = "Pot_2_Entry_2_Rep_1_IMG_4697.jpg"
assert abs(cn.set_index("Image_Filename").loc[ex_nat, "Clipped_pct"] - cn.Clipped_pct.median()) < 0.05
ub = usda[usda.Dataset == "USDA black"].sort_values(["dInfected", "Image_Filename"], ascending=[False, True])
ex_blk = ub.iloc[0].Image_Filename
for j, (fn, k) in enumerate([(ex_nat, "USDA natural"), (ex_blk, "USDA black")]):
    js = json.load(open(JS / (Path(fn).stem + ".json")))
    ms = js["main_spike"]
    img = cv2.cvtColor(cv2.imread(str(img_path(fn))), cv2.COLOR_BGR2RGB)
    clipped = img.max(2) >= 250
    side = max(ms["height"], ms["width"]) * 1.08
    H_, W_ = img.shape[:2]
    sd = int(min(side, H_, W_))
    x0 = int(np.clip(ms["x"] - sd / 2, 0, W_ - sd)); y0 = int(np.clip(ms["y"] - sd / 2, 0, H_ - sd))
    crop = img[y0:y0 + sd, x0:x0 + sd].copy()
    cm = clipped[y0:y0 + sd, x0:x0 + sd]
    cm = cv2.dilate(cm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    crop[cm] = (0, 255, 255)
    s = 700 / sd
    crop = cv2.resize(crop, (700, 700), interpolation=cv2.INTER_AREA)
    ax = fig.add_subplot(top[0, j])
    ax.imshow(crop)
    for p in js["counted_spikelets"]:
        inf = p["class_name"] == "infected"
        ax.add_patch(Rectangle(((p["x"] - p["width"] / 2 - x0) * s, (p["y"] - p["height"] / 2 - y0) * s),
                               p["width"] * s, p["height"] * s, fill=False, lw=0.6 if inf else 0.4,
                               ec="#FF2D2D" if inf else "#7CFC00"))
    u = usda[usda.Image_Filename == fn].iloc[0]
    c = clip[clip.Image_Filename == fn].Clipped_pct.iloc[0]
    ax.text(0.03, 0.03, f"Observed: {u.GT_infected:.0f}/{u.GT_total:.0f} infected\n"
                        f"Predicted: {u.Pred_infected:.0f}/{u.Pred_total:.0f} infected\nClipped: {c:.1f}%",
            transform=ax.transAxes, fontsize=5.6, color="white", va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.6))
    ax.set_title(LAB[k], fontsize=6.5, color=COL[k], pad=3)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(COL[k]); sp.set_linewidth(1.0)
    if j == 0:
        ax.text(-0.1, 1.08, "a", transform=ax.transAxes, fontsize=9, fontweight="bold")

# b: clipping
ax = fig.add_subplot(top[0, 3])
for i, (k, lab, c) in enumerate(DS):
    v = clip[clip.Dataset == k].Clipped_pct.values
    big = len(v) > 300
    ax.scatter(i + rng.uniform(-0.25, 0.25, len(v)), v, s=2 if big else 4, color=c, alpha=0.18 if big else 0.6, lw=0)
    q1, md, q3 = np.percentile(v, [25, 50, 75])
    ax.vlines(i, q1, q3, color="#111827", lw=1.4, zorder=4)
    ax.scatter([i], [md], s=16, color="white", edgecolor="#111827", lw=0.8, zorder=5)
    ax.text(i + 0.32, md, f"{md:.1f}%", va="center", fontsize=6, zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax.set_xticks(range(3)); ax.set_xticklabels(["USDA\nnatural", "McConachie\net al.", "USDA\nblack"])
for t, (_, _, c) in zip(ax.get_xticklabels(), DS):
    t.set_color(c)
ax.tick_params(axis="x", length=0, pad=2)
ax.set_xlim(-0.6, 2.7); ax.set_ylim(0, np.percentile(clip.Clipped_pct, 99.8) * 1.05)
ax.set_ylabel("Clipped spikelet pixels (%)\n(any RGB channel ≥ 250)", labelpad=2)
clean(ax); ax.xaxis.grid(False)
ax.text(-0.27, 1.04, "b", transform=ax.transAxes, fontsize=9, fontweight="bold")

# c: count errors
ax = fig.add_subplot(bot[0, 0])
pos = {("USDA natural", "dTotal"): 0, ("USDA black", "dTotal"): 1, ("USDA natural", "dInfected"): 2.6,
       ("USDA black", "dInfected"): 3.6}
for (k, q), x in pos.items():
    v = usda[usda.Dataset == k][q].values
    ax.scatter(x + rng.uniform(-0.25, 0.25, len(v)) + rng.normal(0, 0, len(v)), v + rng.uniform(-0.15, 0.15, len(v)),
               s=4, color=COL[k], alpha=0.5, lw=0)
    m = v.mean(); ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    ax.errorbar(x, m, yerr=ci, fmt="o", color="#111827", mfc="white", ms=4, lw=1.2, capsize=0, zorder=5)
    p = st.loc[k, f"{q}_P_vs0"]
    lab = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    ax.text(x, 1.0, f"{m:+.2f}\n{lab}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=5.8)
ax.axhline(0, color="#9CA3AF", lw=0.6)
ax.set_xticks([0.5, 3.1]); ax.set_xticklabels(["Total spikelets", "Infected spikelets"])
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.6, 4.2)
ax.set_ylabel("Count error per spike\n(predicted − observed)", labelpad=2)
clean(ax); ax.xaxis.grid(False)
ax.text(-0.2, 1.13, "c", transform=ax.transAxes, fontsize=9, fontweight="bold")

# d: error vs bright non-green tissue
ax = fig.add_subplot(bot[0, 1])
xmax = np.percentile(idx.BNG_pct, 99.5)
for k, lab, c in DS:
    s = idx[idx.Dataset == k]
    big = len(s) > 300
    ax.scatter(s.BNG_pct, s.Err_pp, s=2.5 if big else 7, color=c, alpha=0.18 if big else 0.75, lw=0,
               zorder=1 if big else 3)
    e = stats.linregress(s.BNG_pct, s.Err_pp)
    xs = np.linspace(0, s.BNG_pct.quantile(0.99), 50)
    ax.plot(xs, e.intercept + e.slope * xs, color=c, lw=1.3, zorder=4)
ax.axhline(0, color="#9CA3AF", lw=0.6, zorder=0)
ax.set_xlim(0, xmax); ax.set_ylim(-45, 45)
ax.set_xlabel("Bright non-green spikelet pixels (%)  (V ≥ 200 and a* > −8)", labelpad=2)
ax.set_ylabel("Signed severity error\n(predicted − observed, %)", labelpad=2)


def fp(p):
    return "$p$ < 0.001" if p < 0.001 else (f"$p$ = {p:.3f}" if p < 0.01 else f"$p$ = {p:.2f}")


ax.text(0.98, 0.97, "\n".join(f"{LAB[k]}: slope {st.loc[k, 'Err_slope']:+.2f} "
                              f"[{st.loc[k, 'Err_slope_lo']:+.2f}, {st.loc[k, 'Err_slope_hi']:+.2f}], {fp(st.loc[k, 'Err_P'])}"
                              for k, *_ in DS),
        transform=ax.transAxes, ha="right", va="top", fontsize=5.7,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D1D5DB", lw=0.5))
clean(ax)
ax.text(-0.14, 1.13, "d", transform=ax.transAxes, fontsize=9, fontweight="bold")

handles = [Line2D([0], [0], marker="o", ls="", color=c, ms=4, label=l) for _, l, c in DS]
handles += [Line2D([0], [0], marker="s", ls="", color="#00FFFF", ms=4, label="Clipped pixels (a)"),
            Line2D([0], [0], color="#FF2D2D", lw=0.8, label="Predicted infected (a)"),
            Line2D([0], [0], color="#7CFC00", lw=0.8, label="Predicted healthy (a)")]
fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=6.0, bbox_to_anchor=(0.5, 0.0),
           columnspacing=0.9, handlelength=1.3)
for ext, kw in [("pdf", {}), ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}), ("png", {"dpi": 600})]:
    fig.savefig(FIGDIR / f"FigS2.{ext}", **kw)
print("examples:", ex_nat, ex_blk)
pd.set_option("display.width", 250)
print(st.T.to_string())
