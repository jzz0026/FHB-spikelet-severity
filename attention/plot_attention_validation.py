import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
#!/usr/bin/env python3
"""
Supplementary Fig. S2 — self-attention of 8 detectors on the 74 held-out validation images with human annotation
(main-spike polygon and spikelet boxes); replicates Fig. 6 without relying on RF-DETR-predicted boxes.

a  : three examples (25th/50th/75th percentile of the per-image difference in spike enrichment between
     RF-DETR Large and the mean of the five baselines); human annotation + attention maps.
b  : spike enrichment (attention share inside the main-spike polygon / polygon area share), 8 models.
c  : spikelet-to-spikelet affinity (spikelet queries; keys within 48 px excluded), 8 models.

Inputs  : $FHB_RESULTS/FigS2_val74_attention_metrics_per_image.csv, FigS2_val74_affinity_locality.csv, FigS2_val74_attention_maps.npz
Outputs : $FHB_RESULTS/FigS2.{pdf,tiff,png}; $FHB_RESULTS/FigS2_summary_stats_validation74.csv; FigS2_paired_tests_validation74.csv
"""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch, Polygon as MplPoly, Rectangle
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec

import compute_attention_metrics as M

WORK = M.OUT
OUTDIR = WORK / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)
REF = "RF-DETR Large"
MODELS = [  # name, group, grid
    ("RF-DETR Nano", "RF-DETR"), ("RF-DETR Small", "RF-DETR"), ("RF-DETR Medium", "RF-DETR"),
    ("RF-DETR Large", "RF-DETR"), ("RT-DETR-L", "Iso"), ("YOLOv10x", "Iso"), ("YOLO11l", "Iso"),
    ("YOLO12l", "Iso"), ("YOLO26l", "Iso"), ("YOLO11x", "Flagship"), ("YOLO12x", "Flagship"), ("YOLO26x", "Flagship"),
    ("YOLO11s", "Light"),
]
GROUPS = {"RF-DETR": ("RF-DETR", "#2166AC"),
          "Iso": ("Medium-size models", "#E08214"),
          "Flagship": ("High-capacity models", "#8073AC"),
          "Light": ("Small model", "#1B7837")}
COL = {n: GROUPS[g][1] for n, g in MODELS}
EX_MODELS = [m for m, _ in MODELS]
BASELINES = ["RT-DETR-L", "YOLOv10x", "YOLO11l", "YOLO12l", "YOLO26l", "YOLO11x", "YOLO12x", "YOLO26x", "YOLO11s"]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); c = 0
    for i, j in enumerate(o):
        c = max(c, (m - i) * p[j]); adj[j] = min(1, c)
    return adj


# ------------------------------------------------------------------ data
met = pd.read_csv(WORK / "FigS2_val74_attention_metrics_per_image.csv")
loc = pd.read_csv(WORK / "FigS2_val74_affinity_locality.csv")
loc = loc[(loc.Query == "core") & (loc.R_px == 48)].rename(columns={"SNR": "Affinity"})
d = met.merge(loc[["Model", "Image", "Affinity"]], on=["Model", "Image"])
cov = pd.read_csv(WORK / "FigS2_spikelet_coverage_per_image.csv")[["Model", "Image", "Coverage_effective"]]
d = d.merge(cov.rename(columns={"Coverage_effective": "Coverage"}), on=["Model", "Image"])
names = [m for m, _ in MODELS]
grid = d.groupby("Model").Grid.first()

summ, tests = [], []
for metric in ["Spike_enrichment", "Affinity", "Coverage"]:
    w = d.pivot(index="Image", columns="Model", values=metric)
    for n in names:
        v = w[n]
        summ.append(dict(Metric=metric, Model=n, Grid=f"{grid[n]}x{grid[n]}", n=len(v), Median=v.median(),
                         Q1=v.quantile(.25), Q3=v.quantile(.75), Mean=v.mean()))
    rows = []
    for n in names:
        if n == REF:
            continue
        x = w[REF] - w[n]
        rows.append(dict(Metric=metric, Comparison=f"{REF} vs {n}", Median_diff=x.median(),
                         Images_ref_higher=int((x > 0).sum()), n=len(x), p_Wilcoxon=wilcoxon(x).pvalue))
    for r, pa in zip(rows, holm([r["p_Wilcoxon"] for r in rows])):
        r["p_Holm"] = pa
        tests.append(r)
summ = pd.DataFrame(summ); tests = pd.DataFrame(tests)
summ.to_csv(WORK / "FigS2_summary_stats_validation74.csv", index=False)
tests.to_csv(WORK / "FigS2_paired_tests_validation74.csv", index=False)

# example selection (systematic): quartiles of RF-DETR Large minus mean baseline enrichment
w = d.pivot(index="Image", columns="Model", values="Spike_enrichment")
diff = (w[REF] - w[BASELINES].mean(1)).sort_values()
examples = [(diff - diff.quantile(q)).abs().idxmin() for q in (0.75, 0.5, 0.25)]
print("examples:", [(e, round(diff[e], 2)) for e in examples])
maps = np.load(WORK / "FigS2_val74_attention_maps.npz")

# ------------------------------------------------------------------ style
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.3, "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.0, "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic",
    "mathtext.bf": "Nimbus Sans:bold",
})
fig = plt.figure(figsize=(180 * MM, 235 * MM))
outer = gridspec.GridSpec(2, 1, height_ratios=[2.45, 1], hspace=0.09, figure=fig,
                          left=0.065, right=0.965, top=0.965, bottom=0.135)

# ------------------------------------------------------------------ a: examples
ncol = 7
PANELS_A = ["__img__"] + EX_MODELS          # 14 panels per example -> 2 rows of 7
ga = gridspec.GridSpecFromSubplotSpec(7, ncol + 2, subplot_spec=outer[0], wspace=0.03, hspace=0.04,
                                      height_ratios=[1, 1, 1, 0.22, 1, 1, 1], width_ratios=[1] * ncol + [0.06, 0.20])

NORM = LogNorm(vmin=1, vmax=16)
CMAP = plt.get_cmap("magma")


def crop_box(spike):
    ys, xs = np.where(spike)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    side = max(ys.max() - ys.min(), xs.max() - xs.min()) * 1.12
    side = min(max(side, 260), M.S)
    y0 = int(np.clip(cy - side / 2, 0, M.S - side)); x0 = int(np.clip(cx - side / 2, 0, M.S - side))
    return x0, y0, int(side)


for r, stem in enumerate(examples):
    spike, core, poly, boxes, n_inf = M.load_annotation(M.DATA / "labels" / f"{stem}.txt")
    img = cv2.cvtColor(cv2.imread(str(M.DATA / "images" / f"{stem}.jpg")), cv2.COLOR_BGR2RGB)
    x0, y0, sd = crop_box(spike)
    sl = (slice(y0, y0 + sd), slice(x0, x0 + sd))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray3 = np.repeat(gray[..., None], 3, 2) / 255.0
    for k_ in range(len(PANELS_A)):
        rr, c = divmod(k_, ncol)
        ax = fig.add_subplot(ga[r if rr == 0 else 4 + r, c])
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_linewidth(0.4); s_.set_color("#9CA3AF")
        if PANELS_A[k_] == "__img__":
            ax.imshow(img[sl])
            for cl, cx, cy, bw, bh in boxes:
                ax.add_patch(Rectangle((cx - bw / 2 - x0, cy - bh / 2 - y0), bw, bh, fill=False, lw=0.45,
                                       ec="#D7301F" if cl == 0 else "#7FFF7F"))
            ax.add_patch(MplPoly(poly - [x0, y0], closed=True, fill=False, lw=0.6, ec="white", ls=(0, (2, 1.5))))
            ax.text(0.03, 0.03, f"{len(boxes)} spikelets,\n{n_inf} infected", transform=ax.transAxes,
                    fontsize=4.2, linespacing=1.0, color="white", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
            if r == 0:
                ax.set_title("Image and\nannotation", fontsize=5.6, pad=3, linespacing=1.1)
        else:
            name = PANELS_A[k_]
            pix = M.to_pixels(maps[f"{name}|{stem}"]) * M.S * M.S   # density relative to uniform
            rgba = CMAP(NORM(np.clip(pix, NORM.vmin, NORM.vmax)))
            alpha = np.clip(np.log(np.clip(pix, 1, None)) / np.log(NORM.vmax), 0, 1)[..., None] * 0.9
            comp = gray3 * (1 - alpha) * 0.85 + rgba[..., :3] * alpha
            ax.imshow(comp[sl])
            ax.add_patch(MplPoly(poly - [x0, y0], closed=True, fill=False, lw=0.5, ec="white", ls=(0, (2, 1.5))))
            e = d[(d.Model == name) & (d.Image == stem)].Spike_enrichment.iloc[0]
            ax.text(0.97, 0.03, f"{e:.1f}×", transform=ax.transAxes, fontsize=5.6, color="white",
                    ha="right", va="bottom", fontweight="bold" if name == REF else "normal",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
            if r == 0:
                g = grid[name]
                ax.set_title(name + f"\n{g}×{g}", fontsize=5.4, pad=2, linespacing=1.1,
                             color=COL[name], fontweight="bold" if name == REF else "normal")
        if r == 0 and k_ == 0:
            AX_A = ax

cax = fig.add_subplot(ga[1:6, ncol])
sm = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
cb = fig.colorbar(sm, cax=cax)
cb.set_ticks([1, 2, 4, 8, 16]); cb.set_ticklabels(["1", "2", "4", "8", "16"])
cb.ax.tick_params(labelsize=5.6, width=0.5, length=2)
cb.outline.set_linewidth(0.4)
cb.set_label("Attention density (× uniform)", fontsize=6.3, labelpad=2)
cax_pos = cax.get_position()
cax.set_position([cax_pos.x0 + 0.004, cax_pos.y0 + cax_pos.height * 0.2, cax_pos.width * 0.8, cax_pos.height * 0.6])

# ------------------------------------------------------------------ b, c: distributions
gb = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.22)
PANELS = [("Spike_enrichment", "Spike enrichment\n(attention share / area share)", 1.0),
          ("Coverage", "Spikelet coverage\n(effective fraction of spikelets)", None)]
rng = np.random.default_rng(0)
x = np.arange(len(names))
for k, (metric, ylab, ref_line) in enumerate(PANELS):
    ax = fig.add_subplot(gb[0, k])
    w = d.pivot(index="Image", columns="Model", values=metric)[names]
    for i, n in enumerate(names):
        v = w[n].values
        ax.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=3.2, color=COL[n], alpha=0.45, lw=0, zorder=2)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.vlines(i, q1, q3, color="#111827", lw=1.3, zorder=4)
        ax.scatter([i], [med], s=16, color="white", edgecolor="#111827", lw=0.8, zorder=5)
    ax.axhline(w[REF].median(), color="#202020", ls=(0, (3, 2)), lw=0.7, zorder=3)
    if ref_line is not None:
        ax.axhline(ref_line, color="#9CA3AF", lw=0.6, zorder=1)
        ax.set_ylim(0, np.nanmax(w.values) * 1.04)
    else:   # coverage: 1 = all spikelets attended equally
        ax.set_ylim(np.floor(np.nanmin(w.values) * 20) / 20, 1.005)
    tt = tests[tests.Metric == metric].set_index("Comparison")
    for i, n in enumerate(names):
        if n == REF:
            continue
        p = tt.loc[f"{REF} vs {n}", "p_Holm"]
        lab = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        ax.text(i, 1.005, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=6 if lab != "n.s." else 5.4, clip_on=False)
    ax.set_xticks(x)
    SHORT = {"RT-DETR-L": "RT-DETR\nL", "YOLOv10x": "YOLO\nv10x", "YOLO11l": "YOLO\n11l", "YOLO11x": "YOLO\n11x", "YOLO11s": "YOLO\n11s"}
    ax.set_xticklabels([f"{n} ({grid[n]}×{grid[n]})" for n in names], fontsize=5.4, rotation=90)   # Manuscript_6: 13 models
    ax.get_xticklabels()[names.index(REF)].set_fontweight("bold")
    ax.tick_params(axis="x", length=0, pad=1)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylabel(ylab, labelpad=2)
    ax.yaxis.grid(True, color="#E5E7EB", lw=0.5, zorder=0); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    if k == 0: AX_B = ax
    else: AX_C = ax

# panel labels: a and b share one left x; c sits at the same offset from its axes as b; b and c share one y
LX = 0.008
pa, pb, pc = AX_A.get_position(), AX_B.get_position(), AX_C.get_position()
fig.text(LX, pa.y1 + 0.022, "a", fontsize=9, fontweight="bold", va="bottom")
yb = pb.y1 + 0.022
fig.text(LX, yb, "b", fontsize=9, fontweight="bold", va="bottom")
fig.text(pc.x0 - (pb.x0 - LX), yb, "c", fontsize=9, fontweight="bold", va="bottom")

handles = [Patch(facecolor=c, label=l) for l, c in GROUPS.values()]
handles += [Line2D([0], [0], marker="o", color="#111827", markerfacecolor="white", lw=1.3, ms=3.5,
                   label="Median and IQR"),
            Line2D([0], [0], color="#202020", ls=(0, (3, 2)), lw=0.7, label="RF-DETR Large median"),
            Line2D([0], [0], color="#9CA3AF", lw=0.6, label="No preference (1)")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.0, handlelength=1.4,
           columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))

for ext, kw in [("pdf", {}), ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}),
                ("png", {"dpi": 600})]:
    fig.savefig(OUTDIR / f"FigS5.{ext}", **kw)
print(summ.round(3).to_string(index=False))
print(tests.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
