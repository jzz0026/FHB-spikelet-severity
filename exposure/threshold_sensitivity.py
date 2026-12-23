import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
"""
Threshold sensitivity of the two colour measures of spikelet tissue (from FigS3_color_hist.npz):
  Bright non-green : % pixels with V >= v_thr and a* > a_thr         (v_thr 170-230, a_thr -16..0)
  Near-white       : % pixels with L* >= l_thr and chroma C* < c_thr  (l_thr 75-95, c_thr 6-14)
For every threshold pair and dataset: OLS slope of the signed severity error (predicted - observed, percentage points)
on the measure, its P value, the same slope adjusted for observed severity, and the dataset median of the measure.
Outputs: $FHB_RESULTS/FigS3_threshold_sensitivity.csv, $FHB_RESULTS/FigS3_threshold_sensitivity.png (exploratory)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = C.RESULTS
H = np.load(W / "FigS3_color_hist.npz")
idx = pd.read_csv(W / "FigS3_color_hist_index.csv")
idx["Err"] = 100 * (idx.Pred_ratio - idx.GT_ratio); idx["GT"] = 100 * idx.GT_ratio
tot = H["hist_Va"].sum((1, 2)).astype(float)
DS = ["USDA natural", "McConachie et al.", "USDA black"]


def measure(kind, t1, t2):
    if kind == "Bright non-green":
        hv = H["hist_Va"]; vi = np.searchsorted(H["V_edges"], t1); ai = np.searchsorted(H["a_edges"], t2)
        return 100 * hv[:, vi:, ai:].sum((1, 2)) / tot
    hl = H["hist_LC"]; li = np.searchsorted(H["L_edges"], t1); ci = np.searchsorted(H["C_edges"], t2)
    return 100 * hl[:, li:, :ci].sum((1, 2)) / tot


def adj_slope(x, y, z):
    X = np.column_stack([np.ones(len(x)), x, z]); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b; df = len(y) - 3
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (r @ r) / df)
    return b[1], 2 * stats.t.sf(abs(b[1] / se[1]), df)


GRIDS = {"Bright non-green": ([170, 185, 200, 215, 230], [-16, -12, -8, -4, 0]),
         "Near-white": ([75, 80, 85, 90, 95], [6, 8, 10, 12, 14])}
rows = []
for kind, (T1, T2) in GRIDS.items():
    for t1 in T1:
        for t2 in T2:
            idx["M"] = measure(kind, t1, t2)
            for ds in DS:
                s = idx[idx.Dataset == ds]
                if s.M.std() == 0:
                    continue
                e = stats.linregress(s.M, s.Err)
                a, ap = adj_slope(s.M.values, s.Err.values, s.GT.values)
                rows.append(dict(Measure=kind, T1=t1, T2=t2, Dataset=ds, n=len(s), Median=s.M.median(),
                                 Slope=e.slope, r=e.rvalue, P=e.pvalue, Slope_adjGT=a, P_adjGT=ap,
                                 r_with_GT=stats.pearsonr(s.M, s.GT)[0]))
res = pd.DataFrame(rows)
res.to_csv(W / "FigS3_threshold_sensitivity.csv", index=False)

# exploratory heat maps: signed -log10 P of the error slope, per measure x dataset
fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
for i, (kind, (T1, T2)) in enumerate(GRIDS.items()):
    for j, ds in enumerate(DS):
        s = res[(res.Measure == kind) & (res.Dataset == ds)].pivot(index="T1", columns="T2", values="P")
        sg = res[(res.Measure == kind) & (res.Dataset == ds)].pivot(index="T1", columns="T2", values="r")
        z = np.sign(sg) * -np.log10(s)
        ax = axes[i, j]
        im = ax.imshow(z.values, cmap="RdBu_r", vmin=-6, vmax=6, origin="lower")
        for (a, b), v in np.ndenumerate(sg.values):
            ax.text(b, a, f"{v:+.2f}", ha="center", va="center", fontsize=6.5,
                    fontweight="bold" if s.values[a, b] < 0.05 else "normal")
        ax.set_xticks(range(len(T2))); ax.set_xticklabels(T2); ax.set_yticks(range(len(T1))); ax.set_yticklabels(T1)
        ax.set_xlabel("a* >" if kind == "Bright non-green" else "C* <"); ax.set_ylabel("V ≥" if kind == "Bright non-green" else "L* ≥")
        ax.set_title(f"{kind} — {ds}", fontsize=8)
fig.colorbar(im, ax=axes, label="sign(r) × −log10 P (error ~ measure); numbers = r, bold P < 0.05", shrink=0.7)
fig.savefig(W / "FigS3_threshold_sensitivity.png", dpi=200, bbox_inches="tight")
pd.set_option("display.width", 220)
for kind in GRIDS:
    sub = res[res.Measure == kind]
    print(kind)
    print(sub.groupby("Dataset").apply(lambda g: pd.Series(dict(
        frac_sig_pos=((g.P < 0.05) & (g.Slope > 0)).mean(), frac_sig_pos_adj=((g.P_adjGT < 0.05) & (g.Slope_adjGT > 0)).mean(),
        median_r=g.r.median(), median_measure=g.Median.median(), r_with_GT=g.r_with_GT.median()))).round(2))
