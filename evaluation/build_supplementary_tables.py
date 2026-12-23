#!/usr/bin/env python3
"""
Supplementary tables (17 models, three seeds) -> $FHB_RESULTS/Supplementary_Tables_S1-S8.xlsx
  (renumbered by first citation in the text; earlier Manuscript_5 draft numbers in brackets)
  S1  [S1] Training settings (identical for the three seeds) and checkpoint epoch of every run           (Fig S3)
  S2  [S2] Every metric of every training run (per seed)
  S3  [S5] USDA natural background (n = 53): A metrics, B paired tests vs RF-DETR Large, C error decomposition (Fig 2)
  S4  [S6] McConachie et al. (n = 2,576): A main-spike detection; B infected-ratio accuracy, mean ± SD     (Fig 3)
  S5  [S7+S3] McConachie et al.: paired comparisons with RF-DETR Large: A detection, B absolute error,
      C consistency across 7, 10 and 14 DAI                                                             (Fig S4, S5)
  S6  [S8] USDA black background (n = 90): as S3 (A, B)                                                  (Fig S1)
  S7  [S4] Colour-threshold sensitivity of the over-exposure analysis (RF-DETR Large, seed 0)             (Fig S2)
  S8       Size of the annotated spikelets in backbone patches at the input resolution of each RF-DETR variant (Section 4)
Inputs: $FHB_RESULTS/Fig4_*, FigS2_* (USDA black), Fig5_*, FigS3_*, FigS4_*, FigS5_best_epochs.csv,
        training/training_settings_seed{0,1,2}.xlsx
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as _st
import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter

W = C.RESULTS
SETTINGS = C.REPO / "training"   # training_settings_seed<s>.xlsx: settings of the 13 models trained first
OUT = W / "Supplementary_Tables_S1-S8.xlsx"
ORDER = ["RF-DETR Nano", "RF-DETR Small", "RF-DETR Medium", "RF-DETR Large", "RT-DETR-L", "YOLOv8m",
         "YOLOv9c", "YOLOv10x", "YOLO11l", "YOLO12l", "YOLO26l", "YOLOv8x", "YOLOv9e", "YOLO11x", "YOLO12x", "YOLO26x",
         "YOLO11s"]
GROUP = dict(zip(ORDER, ["RF-DETR"] * 4 + ["Medium-size"] * 7 + ["High-capacity"] * 5
                 + ["Small"]))
NCMP = len(ORDER) - 1   # comparisons with RF-DETR Large
REF = "RF-DETR Large"

F = "Arial"
f_title, f_sec, f_head = Font(name=F, size=10, bold=True), Font(name=F, size=9, bold=True, italic=True), Font(name=F, size=9, bold=True)
f_body, f_bold, f_note = Font(name=F, size=9), Font(name=F, size=9, bold=True), Font(name=F, size=8)
thin = Side(style="thin", color="000000")
center = Alignment(horizontal="center", vertical="center", wrap_text=True)
left = Alignment(horizontal="left", vertical="center")
FMT = {"int": "#,##0", "r": "0.000", "e2": "0.00", "e3": "0.000", "pct": "0.0", "p": "0.0E+00", "txt": "@"}


class Sheet:
    def __init__(self, wb, name, title):
        self.ws = wb.create_sheet(name)
        self.ws.cell(1, 1, title).font = f_title
        self.row = 3

    def section(self, text):
        self.ws.cell(self.row, 1, text).font = f_sec
        self.row += 1

    def table(self, groups, cols, rows, bold_model=REF):
        ws, r0 = self.ws, self.row
        c = 1
        for g, span in groups:
            ws.cell(r0, c, g).font = f_head
            ws.cell(r0, c).alignment = center
            if span > 1:
                ws.merge_cells(start_row=r0, start_column=c, end_row=r0, end_column=c + span - 1)
            for k in range(span):
                ws.cell(r0, c + k).border = Border(top=thin, bottom=thin if g else None)
            c += span
        for j, (name, _) in enumerate(cols, start=1):
            cell = ws.cell(r0 + 1, j, name)
            cell.font, cell.alignment, cell.border = f_head, center, Border(bottom=thin)
        for i, vals in enumerate(rows):
            rr = r0 + 2 + i
            is_ref = bold_model is not None and bold_model in [str(v) for v in vals[:2]]
            for j, ((_, fmt), v) in enumerate(zip(cols, vals), start=1):
                cell = ws.cell(rr, j, None if (isinstance(v, float) and pd.isna(v)) else v)
                cell.font = f_bold if is_ref else f_body
                cell.alignment = left if j == 1 or fmt == "txt" else Alignment(horizontal="center")
                cell.number_format = FMT[fmt]
        last = r0 + 1 + len(rows)
        for j in range(1, len(cols) + 1):
            ws.cell(last, j).border = Border(bottom=thin)
        self.row = last + 2

    def notes(self, lines):
        for ln in lines:
            self.ws.cell(self.row, 1, ln).font = f_note
            self.row += 1

    def widths(self, w):
        for j, x in enumerate(w, start=1):
            self.ws.column_dimensions[get_column_letter(j)].width = x
        self.ws.sheet_view.showGridLines = False


def ms(m, s, d):
    return f"{m:.{d}f} ± {s:.{d}f}"


def fp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def seeds_txt(b, w):
    t = []
    if b:
        t.append(f"{b}/3 lower")
    if w:
        t.append(f"{w}/3 higher")
    return "; ".join(t) or "0/3"


wb = Workbook()
wb.remove(wb.active)
SEED_NOTE = ("Each model was trained three times (random seeds 0, 1 and 2; identical protocol). Values are mean ± SD of "
             "the three per-run values; each run is evaluated on the images it scored.")


# ------------------------------------------------------------------ S1 / S4 (USDA sets)
def usda_sheet(name, title, mfile, tfile, n_img, extra_notes, decomp=None):
    met = pd.read_csv(W / mfile, index_col=0)
    tst = pd.read_csv(W / tfile)
    sh = Sheet(wb, name, title)
    sh.section("A. Accuracy (mean ± SD over three runs)")
    cols = [("Model", "txt"), ("Images scored", "txt")]
    groups = [("", 2)]
    for t in ("Total spikelets", "Infected spikelets", "Infected ratio"):
        cols += [("r", "txt"), ("RMSE", "txt"), ("MAE", "txt"), ("Bias", "txt")]
        groups.append((t, 4))
    rows = []
    for m in ORDER:
        x = met.loc[m]
        r = [m, ms(x.n_scored_mean, x.n_scored_SD, 1)]
        for t, d in (("Total", 2), ("Infected", 2), ("Ratio", 3)):
            r += [ms(x[f"{t}_r_mean"], x[f"{t}_r_SD"], 3)] + [ms(x[f"{t}_{k}_mean"], x[f"{t}_{k}_SD"], d)
                                                              for k in ("RMSE", "MAE", "Bias")]
        rows.append(r)
    sh.table(groups, cols, rows)
    sh.section("B. Paired comparison of per-image absolute error with RF-DETR Large")
    cols = [("Target", "txt"), ("Model", "txt"), ("Images", "int"), ("MAE, model", "e3"), ("MAE, RF-DETR Large", "e3"),
            ("Lower error", "int"), ("Equal error", "int"), ("Higher error", "int"), ("p", "txt"), ("p (Holm)", "txt"),
            ("Runs with Holm p < 0.05", "txt")]
    rows = []
    for t in ("Total", "Infected", "Ratio"):
        for m in ORDER:
            if m == REF:
                continue
            x = tst[(tst.Target == t) & (tst.Model == m)].iloc[0]
            rows.append([t, m, int(x.n_images), x.MAE_model, x.MAE_RFDETR_Large, int(x.Images_Large_better),
                         int(x.Images_tie), int(x.Images_Large_worse),
                         "n.i." if x.n_images < 10 else fp(x.p), "n.i." if x.n_images < 10 else fp(x.p_Holm),
                         seeds_txt(int(x.Seeds_Large_better), int(x.Seeds_Large_worse))])
    sh.table([("", 5), ("Images in which RF-DETR Large had", 3), ("", 3)], cols, rows, bold_model=None)
    if decomp is not None:   # C: healthy / infected decomposition of the counting errors (USDA natural only)
        dc = pd.read_csv(W / decomp, index_col=0)
        sh.section("C. Decomposition of the counting errors into healthy and infected spikelets (mean ± SD over three runs)")
        cols = [("Model", "txt"), ("RMSE, infected ratio", "txt"), ("RMSE, total spikelets", "txt"),
                ("Both undercounted (% images)", "txt")]
        rows = []
        for m in ORDER:
            x = dc.loc[m]
            f = lambda k, d: ms(x[f"{k}_mean"], x[f"{k}_SD"], d)
            rows.append([m, f("RMSE_ratio", 3), f("RMSE_total", 2), f("Pct_both_undercounted", 1)])
        sh.table([("", 4)], cols, rows)
        extra_notes = extra_notes + [
            "C: error of healthy spikelets = total error − infected error. Both undercounted: % of images in which healthy "
            "and infected spikelets were both undercounted; such errors largely cancel in the ratio."]
    sh.notes([f"Values are mean ± SD over three training runs (seeds 0, 1 and 2), each evaluated on the images it scored. "
              f"Images scored: images (of {n_img}) with a detected main spike and valid counts. Observed values are manual "
              "counts per main spike; infected ratio = infected / total.",
              "r, Pearson correlation; RMSE, root-mean-square error; MAE, mean absolute error; Bias, mean signed error "
              "(predicted − observed); in spikelets (total, infected) or ratio units (infected ratio).",
              "B: per-image absolute errors averaged over the three runs, on the images scored by both models in all three "
              "runs (Section 2.7); MAE and the image columns refer to these run-averaged errors. p (Holm), Holm-adjusted over "
              f"the {NCMP} comparisons for each target. Runs with Holm p < 0.05: the same test within each run; 'lower' and "
              "'higher', RF-DETR Large had the lower or higher error."]
             + extra_notes)
    sh.widths([18, 15] + [13] * 12)


usda_sheet("Table S3", "Supplementary Table S3 | Performance of 17 detection models on greenhouse images with natural "
           "backgrounds (USDA set, n = 53), three training runs.", "Fig4_metrics_3seeds_USDA_natural.csv",
           "Fig4_paired_tests_3seeds_USDA_natural.csv", 53,
           [],
           decomp="USDA_count_error_decomposition.csv")
usda_sheet("Table S6", "Supplementary Table S6 | Performance of 17 detection models on the USDA greenhouse images taken "
           "against a black background (n = 90), three training runs.", "FigS2_metrics_3seeds_USDA_black.csv",
           "FigS2_paired_tests_3seeds_USDA_black.csv", 90,
           ["Images: 90 USDA greenhouse images photographed against a black cloth (2 September 2026: Google Pixel 9 Pro XL, "
            "n = 35, and iPhone 15 Pro, n = 36; 8 September 2026: iPhone 15 Pro, n = 19).",
            "n.i., not informative: one run of YOLO12x detected a main spike in only 3 of the 90 images, leaving 2 images "
            "scored by both models in all three runs; see the tests within individual runs (last column)."])

# ------------------------------------------------------------------ S2 (McC accuracy)
m5 = pd.read_csv(W / "Fig5_metrics_3seeds_McC.csv", index_col=0)
sh = Sheet(wb, "Table S4", "Supplementary Table S4 | Main spike detection and infected-ratio accuracy of 17 detection "
                           "models on single-spike images from the McConachie et al. dataset (n = 2,576), three training runs.")
sh.section("A. Main spike detection (%; mean ± SD over three runs)")
rows = [[m, ms(m5.loc[m, "Scored_pct_mean"], m5.loc[m, "Scored_pct_SD"], 1)] +
        [ms(m5.loc[m, f"Detect_{d}DAI_pct_mean"], m5.loc[m, f"Detect_{d}DAI_pct_SD"], 1) for d in (7, 10, 14)]
        for m in ORDER]
sh.table([("", 1), ("Detection rate (%)", 4)], [("Model", "txt"), ("All DAI", "txt"),
                                                 ("7 DAI", "txt"), ("10 DAI", "txt"), ("14 DAI", "txt")], rows)
sh.section("B. Infected-ratio accuracy on the images in which each model detected a main spike (mean ± SD)")
lg = pd.read_csv(W / "McC_Large_RMSE_on_model_images.csv", index_col=0)   # Manuscript_6
cols = [("Model", "txt"), ("Images", "txt"), ("r", "txt"), ("RMSE", "txt"),
        ("RMSE of RF-DETR Large on the same images", "txt"), ("MAE", "txt"), ("Bias", "txt"),
        ("RMSE, 7 DAI", "txt"), ("RMSE, 10 DAI", "txt"), ("RMSE, 14 DAI", "txt"),
        ("RMSE of RF-DETR Large on the same images, 7 DAI", "txt"), ("RMSE of RF-DETR Large on the same images, 10 DAI", "txt"),
        ("RMSE of RF-DETR Large on the same images, 14 DAI", "txt"), ("Bias, 7 DAI", "txt"),
        ("Bias, 10 DAI", "txt"), ("Bias, 14 DAI", "txt")]
rows = []
for m in ORDER:
    x = m5.loc[m]
    rows.append([m, ms(x.n_scored_mean, x.n_scored_SD, 0), ms(x.Ratio_r_mean, x.Ratio_r_SD, 3),
                 ms(x.Ratio_RMSE_mean, x.Ratio_RMSE_SD, 3),
                 "—" if m == REF else ms(lg.loc[m, "RMSE_Large_mean"], lg.loc[m, "RMSE_Large_SD"], 3)] +
                [ms(x[f"Ratio_{k}_mean"], x[f"Ratio_{k}_SD"], 3) for k in ("MAE", "Bias")] +
                [ms(x[f"Ratio_{d}DAI_RMSE_mean"], x[f"Ratio_{d}DAI_RMSE_SD"], 3) for d in (7, 10, 14)] +
                [("—" if m == REF else ms(lg.loc[m, f"RMSE_Large_{d}DAI_mean"], lg.loc[m, f"RMSE_Large_{d}DAI_SD"], 3))
                 for d in (7, 10, 14)] +
                [ms(x[f"Ratio_{d}DAI_Bias_mean"], x[f"Ratio_{d}DAI_Bias_SD"], 3) for d in (7, 10, 14)])
sh.table([("", 16)], cols, rows)
sh.notes(["Values are mean ± SD over three training runs (seeds 0, 1 and 2); each run is evaluated on the images in which it "
          "detected a main spike and returned a valid infected ratio (Detection). DAI, days after inoculation.",
          "Observed ratio = visually scored FHB severity (%) / 100; predicted ratio = predicted infected / predicted total "
          "spikelets on the main spike. r, Pearson correlation; RMSE, root-mean-square error; MAE, mean absolute error; "
          "Bias, mean signed error (predicted − observed); all in ratio units.",
          "RMSE of RF-DETR Large on the same images: within each run, on the images scored by both the model and RF-DETR "
          "Large (same seed). It is given because models that missed many main spikes were evaluated on fewer images, which "
          "were also easier for RF-DETR Large; on all images it scored, RF-DETR Large had an RMSE of 0.137 ± 0.008."])
sh.widths([18, 14, 14, 14, 16, 14, 14, 14, 14, 14, 16, 16, 16, 14, 14, 14])

# ------------------------------------------------------------------ S3 (McC paired)
t5 = pd.read_csv(W / "Fig5_paired_tests_3seeds_McC.csv")
dt = pd.read_csv(W / "Fig5_detection_tests_per_seed_McC.csv")
sh = Sheet(wb, "Table S5", "Supplementary Table S5 | Paired comparisons on the McConachie et al. dataset (A–C: each "
                           "model versus RF-DETR Large) and between the medium-size and high-capacity model of each YOLO "
                           "family (D), three training runs.")
sh.section("A. Main spike detection (exact McNemar test within each run)")
cols = [("Model", "txt")]
groups = [("", 1)]
for s in (0, 1, 2):
    cols += [("RF-DETR Large only", "int"), ("Comparison model only", "int"), ("p (Holm)", "txt")]
    groups.append((f"Seed {s}", 3))
rows = []
for m in ORDER:
    if m == REF:
        continue
    r = [m]
    for s in (0, 1, 2):
        x = dt[(dt.Seed == s) & (dt.Model == m)].iloc[0]
        r += [int(x.Detected_Large_only), int(x.Detected_model_only), fp(x.p_Holm)]
    rows.append(r)
sh.table(groups, cols, rows, bold_model=None)
sh.section("B. Absolute error of the infected ratio (Figure 4b)")
cols = [("Model", "txt"), ("Images", "int"), ("MAE, model", "e3"), ("MAE, RF-DETR Large", "e3"),
        ("Images, RF-DETR Large lower error", "int"), ("Images, RF-DETR Large higher error", "int"), ("p", "txt"),
        ("p (Holm)", "txt")]
groups = [("", 1), ("Run-averaged error", 7)]
for s in (0, 1, 2):
    cols += [("Images", "int"), ("MAE, model", "e3"), ("MAE, RF-DETR Large", "e3"), ("p (Holm)", "txt")]
    groups.append((f"Seed {s}", 4))
rows = []
for m in ORDER:
    if m == REF:
        continue
    x = t5[t5.Model == m].iloc[0]
    r = [m, int(x.n_images), x.MAE_model, x.MAE_RFDETR_Large, int(x.Images_Large_better), int(x.Images_Large_worse),
         fp(x.p), fp(x.p_Holm)]
    for s in (0, 1, 2):
        r += [int(x[f"seed{s}_n"]), x[f"seed{s}_MAE_model"], x[f"seed{s}_MAE_Large"], fp(x[f"seed{s}_p_Holm"])]
    rows.append(r)
sh.table(groups, cols, rows, bold_model=None)
sh.section("C. Consistency across 7, 10 and 14 DAI (spikes photographed on all three days)")
cs = pd.read_csv(W / "FigS4_consistency_3seeds.csv", index_col=0)
cols = [("Model", "txt"), ("Spikes", "txt"), ("Model", "txt"), ("RF-DETR Large", "txt"), ("Model", "txt"),
        ("RF-DETR Large", "txt")]
rows = [[m, ms(cs.loc[m, "n_heads_mean"], cs.loc[m, "n_heads_std"], 0),
         ms(cs.loc[m, "TotalSD_model_mean"], cs.loc[m, "TotalSD_model_std"], 2),
         ms(cs.loc[m, "TotalSD_Large_mean"], cs.loc[m, "TotalSD_Large_std"], 2),
         ms(cs.loc[m, "InfDrop2_model_mean"], cs.loc[m, "InfDrop2_model_std"], 1),
         ms(cs.loc[m, "InfDrop2_Large_mean"], cs.loc[m, "InfDrop2_Large_std"], 1)] for m in ORDER if m != REF]
sh.table([("", 2), ("Within-spike SD of predicted total", 2), ("Spikes with infected drop ≥ 2 (%)", 2)], cols, rows,
         bold_model=None)
# Manuscript_6: D, medium-size vs high-capacity YOLO models (YOLO_size_pairs.py)
sh.section("D. Medium-size versus high-capacity model of each YOLO family, infected ratio")
yp = pd.read_csv(W / "YOLO_size_pairs.csv")
cols = [("Test set", "txt"), ("Medium-size", "txt"), ("High-capacity", "txt"), ("Detected, medium (%)", "txt"),
        ("Detected, high-capacity (%)", "txt"), ("RMSE, medium (same images)", "txt"),
        ("RMSE, high-capacity (same images)", "txt"), ("Images (all runs)", "int"), ("MAE, medium", "e3"),
        ("MAE, high-capacity", "e3"), ("p", "txt")]
rows = [[{"McC": "McConachie et al.", "USDA_natural": "USDA natural"}[x.Testset], x.Medium, x.Large,
         ms(x.Det_medium_mean, x.Det_medium_SD, 1), ms(x.Det_large_mean, x.Det_large_SD, 1),
         ms(x.RMSE_same_medium_mean, x.RMSE_same_medium_SD, 3), ms(x.RMSE_same_large_mean, x.RMSE_same_large_SD, 3),
         int(x.n_images_all_runs), x.MAE_medium, x.MAE_large, fp(x.p_Wilcoxon)] for x in yp.itertuples()]
sh.table([("", 3), ("Main spike detected", 2), ("RMSE on the same images", 2), ("Paired test", 4)], cols, rows,
         bold_model=None)
sh.notes(["A: number of images in which only RF-DETR Large or only the comparison model detected a main spike; exact "
          f"McNemar test within each run, Holm-adjusted over {NCMP} comparisons.",
          "B: per-image absolute errors averaged over the three runs, on the images scored by both models in all three runs "
          f"(two-sided Wilcoxon signed-rank test, Holm-adjusted over {NCMP} comparisons); per run, the same test on the images "
          "scored by both models in that run. Models were compared pairwise because only 47 of the 2,576 images were scored "
          "by all 17 models in all three runs (Section 2.7).",
          "C: spikes scored by both models on all three days in a given run; mean ± SD over the three runs. Within-spike SD of "
          "the predicted total: lower is more consistent, because the true number does not change. Drops of ≥ 2 infected "
          "spikelets between consecutive days indicate inconsistent classification; because models that underestimate "
          "infection have fewer infected spikelets that can drop, this measure was compared only among models with a bias "
          "close to zero (Table S4).",
          "D: RMSE on the same images, within each run on the images scored by both models (mean ± SD over the three runs); "
          "paired test on the run-averaged absolute errors as in B, not adjusted for multiple comparisons. Detected, % of "
          "images with a main spike (McConachie et al., n = 2,576; USDA natural background, n = 53)."])
sh.widths([18] + [10] * 19)

# ------------------------------------------------------------------ S5 (colour thresholds; RF-DETR Large seed 0)
sens = pd.read_csv(W / "FigS3_threshold_sensitivity.csv")
sens = sens[sens.Measure == "Bright non-green"]
gl = pd.read_csv(W / "FigS3_glare_per_image.csv").dropna(subset=["Pred_ratio", "GT_ratio", "Clipped_pct"])
n_mcc = int((gl.Dataset == "McConachie et al.").sum())
DSS = [("USDA natural", "USDA natural background (n = 53)"), ("McConachie et al.", f"McConachie et al. (n = {n_mcc:,})"),
       ("USDA black", "USDA black background (n = 90)")]
sh = Sheet(wb, "Table S7", "Supplementary Table S7 | Relationship between the signed severity error of RF-DETR Large "
                           "(seed 0) and the percentage of bright, non-green spikelet pixels, across color thresholds.")
sh.section("A. Bright non-green pixels: V ≥ threshold and a* > threshold")
cols = [("V ≥", "int"), ("a* >", "int")]
for _ in DSS:
    cols += [("Slope", "e2"), ("p", "p"), ("Slope, adjusted", "e2"), ("p, adjusted", "p")]
rows = []
for (v, a_), g in sens.groupby(["T1", "T2"]):
    g = g.set_index("Dataset")
    r = [int(v), int(a_)]
    for k, _ in DSS:
        x = g.loc[k]
        r += [x.Slope, x.P, x.Slope_adjGT, x.P_adjGT]
    rows.append(r)
sh.table([("", 2)] + [(lab, 4) for _, lab in DSS], cols, rows, bold_model=None)
gl["Err"] = 100 * (gl.Pred_ratio - gl.GT_ratio)
sh.section("B. Clipped pixels (any RGB channel ≥ 250) as the predictor")
rows = []
for k, lab in DSS:
    g = gl[gl.Dataset == k]
    e = _st.linregress(g.Clipped_pct, g.Err)
    rows.append([lab, int(len(g)), e.slope, e.rvalue, e.pvalue])
sh.table([("", 5)], [("Dataset", "txt"), ("n", "int"), ("Slope", "e2"), ("r", "r"), ("p", "p")], rows, bold_model=None)
cnt = {k: (((sens.Dataset == k) & (sens.P < 0.05) & (sens.Slope > 0)).sum(), (sens.Dataset == k).sum()) for k, _ in DSS}
cnta = {k: (((sens.Dataset == k) & (sens.P_adjGT < 0.05) & (sens.Slope_adjGT > 0)).sum(), (sens.Dataset == k).sum())
        for k, _ in DSS}
sh.notes(["Analysis based on RF-DETR Large, seed 0 (the representative run shown in Figures 5 and 6). Region: union of the "
          "spikelet boxes counted by RF-DETR Large in each image. V, HSV brightness (0–255); a*, CIELAB green–red axis "
          "(negative = green). The thresholds used in Figure S2d are V ≥ 200 and a* > −8.",
          "Slope: ordinary least-squares slope of the signed error of the infected ratio (predicted − observed, percentage "
          "points) on the percentage of bright non-green pixels. Slope, adjusted: the same slope with observed severity as a covariate.",
          "Unadjusted slopes significantly positive (p < 0.05): " + "; ".join(f"{lab.split(' (')[0]} {cnt[k][0]}/{cnt[k][1]}"
                                                                        for k, lab in DSS) + " thresholds. Adjusted: "
          + "; ".join(f"{lab.split(' (')[0]} {cnta[k][0]}/{cnta[k][1]}" for k, lab in DSS) + ".",
          "B: the same unadjusted slope with the percentage of clipped pixels (any RGB channel ≥ 250) as the predictor; "
          "r, Pearson correlation."])
sh.widths([7, 7] + [8, 9, 9, 9] * 3)

# ------------------------------------------------------------------ S6 (training settings)
tabs = []
for s in (0, 1, 2):
    ws = openpyxl.load_workbook(SETTINGS / f"training_settings_seed{s}.xlsx").active
    rows_ = list(ws.iter_rows(min_row=3, max_row=16, values_only=True))
    tabs.append(pd.DataFrame(rows_[1:], columns=rows_[0]).set_index("Model"))
setcols = [c for c in tabs[0].columns if c != "Checkpoint used (epoch)"]
# YOLO12 / YOLO26 (training/ultralytics_config.yaml: settings of the YOLO11 model of the same size, i.e. the
# 'common' baseline settings; batch 8 (l) or 4 (x); 'auto' selected AdamW, lr 0.001429, as for the other YOLO models)
_be = pd.read_csv(W / "FigS5_best_epochs.csv")
for s in (0, 1, 2):
    for m, ref in [("YOLO12l", "YOLO11l"), ("YOLO26l", "YOLO11l"), ("YOLO12x", "YOLO11x"), ("YOLO26x", "YOLO11x")]:
        row = tabs[s].loc[ref].copy()
        row["Pretrained weights"] = m.lower() + ".pt"
        if m.startswith("YOLO26"):
            row["Loss weights"] = "box 7.5, class 0.5 (no DFL)"
        row["Checkpoint used (epoch)"] = int(_be[(_be.Seed == s) & (_be.Model == m)].Best_epoch.iloc[0])
        tabs[s].loc[m] = row
for s in (1, 2):
    assert tabs[s][setcols].astype(str).equals(tabs[0][setcols].astype(str)), f"settings differ in seed {s}"
notes0 = [r[0] for r in openpyxl.load_workbook(SETTINGS / "training_settings_seed0.xlsx").active
          .iter_rows(min_row=17, values_only=True) if r[0]]
be = pd.read_csv(W / "FigS5_best_epochs.csv")
sh = Sheet(wb, "Table S1", "Supplementary Table S1 | Training settings of the 17 detection models (identical for the "
                           "three training runs) and the checkpoint used in each run.")
cols = [(c, "txt") for c in ["Model"] + setcols] + [("Seed 0", "int"), ("Seed 1", "int"), ("Seed 2", "int")]
rows = []
for m in ORDER:
    x = tabs[0].loc[m]
    rows.append([m] + [x[c] if not isinstance(x[c], (int, float)) else str(x[c]) for c in setcols] +
                [int(tabs[s].loc[m, "Checkpoint used (epoch)"]) for s in (0, 1, 2)])
sh.table([("", len(setcols) + 1), ("Checkpoint used (epoch)", 3)], cols, rows, bold_model=None)
for s in (0, 1, 2):
    chk = be[be.Seed == s].set_index("Model").Best_epoch
    assert all(int(tabs[s].loc[m, "Checkpoint used (epoch)"]) == int(chk[m]) for m in ORDER), f"best epoch mismatch seed {s}"
notes0[0] = ("All models: 289 training images (523 after augmentation) and 74 validation images (704 × 704 px); 300 epochs without early stopping; "
             "one configuration per model (no selection between configurations or runs). Each model was trained three times "
             "with random seeds 0, 1 and 2 (same settings; the seed fixes weight initialisation of new layers, data order "
             "and augmentation).")
notes0 = [n.replace("the input size of the baselines", "the input size of the YOLO and RT-DETR models")
          .replace("Baselines: optimizer", "YOLO and RT-DETR models: optimizer")
          .replace("for all nine models", "for all 13 YOLO and RT-DETR models")
          .replace("Baseline augmentation", "Augmentation of the YOLO and RT-DETR models")
          .replace("not used for training or model selection", "not used for training or checkpoint selection") for n in notes0]
assert not any("aseline" in n for n in notes0)
notes0.insert(1, "Pretrained weights: the default checkpoints distributed with each framework (rfdetr 1.10.1, Ultralytics "
                 "8.4.163). The Ultralytics weights are pretrained on COCO; the RF-DETR weights combine a DINOv2 backbone with "
                 "a detector pretrained on Objects365 and COCO (Robinson et al., 2026). rf-detr-large-2026.pth is the default "
                 "RF-DETR Large checkpoint of rfdetr 1.10.1.")
# 2026-11-29: shortened notes (items already in the table body or Section 2.4 removed)
notes0 = [
    "All models were trained on the same 289 training images (523 after augmentation) and monitored on the same 74 "
    "validation images, with one configuration per model and three runs with random seeds 0, 1 and 2 (Section 2.4). "
    "The checkpoint used is the exponential-moving-average weights of the epoch with the highest validation mAP50:95.",
    "All settings are framework defaults except the number of epochs (default 100), early stopping (Ultralytics default "
    "patience 100; disabled here), the random seed for RF-DETR (default not fixed), the input size of the YOLO and "
    "RT-DETR models (default 640 px) and the batch size (limited by 10-GB GPU memory). rf-detr-large-2026.pth is the "
    "default RF-DETR Large checkpoint of rfdetr 1.10.1.",
    "YOLO and RT-DETR models: optimizer 'auto' selected AdamW with an initial learning rate of 0.002 × 5 / (4 + number "
    "of classes) = 0.001429 (β1 = 0.9, no warm-up bias learning rate) for all 13 models because the number of iterations "
    "at the nominal batch size of 64 is below 10,000; gradients were accumulated to the nominal batch size, with weight "
    "decay scaled accordingly. Augmentation (Ultralytics default): mosaic 1.0 (off for the last 10 epochs), horizontal "
    "flip 0.5, HSV jitter (0.015, 0.7, 0.4), translation 0.1, scale 0.5; mixed precision. RT-DETR-L uses its own DETR loss.",
    "RF-DETR: default rfdetr augmentation with multi-scale training; gradient clipping at 0.1; drop path 0; mixed precision.",
    "Software: PyTorch 2.5.1, CUDA 12.1.",
]
sh.notes(notes0)
sh.widths([16, 18, 20, 9, 12, 12, 22, 24, 10, 8, 10, 10, 8, 9, 24, 11, 10, 9, 8, 8, 8])


# ------------------------------------------------------------------ S8 (per seed)
sh = Sheet(wb, "Table S2", "Supplementary Table S2 | Test-set metrics of every training run (17 models × seeds 0, 1 and 2).")
pn = pd.read_csv(W / "Fig4_metrics_per_seed_USDA_natural.csv")
pb = pd.read_csv(W / "FigS2_metrics_per_seed_USDA_black.csv")
pm = pd.read_csv(W / "Fig5_metrics_per_seed_McC.csv")
cols = [("Model", "txt"), ("Seed", "int")]
groups = [("", 2)]
for lab in ("USDA natural (n = 53)", "USDA black (n = 90)"):
    cols += [("Images scored, n (%)", "txt"), ("Total RMSE", "e2"), ("Infected RMSE", "e2"), ("Ratio r", "r"),
             ("Ratio RMSE", "e3")]
    groups.append((lab, 5))
cols += [("Images scored, n (%)", "txt"), ("Ratio r", "r"), ("Ratio RMSE", "e3"), ("Ratio bias", "e3")]
npct = lambda n, tot: f"{int(n):,} ({100 * n / tot:.1f})"
groups.append(("McConachie et al. (n = 2,576)", 4))
rows = []
for m in ORDER:
    for s in (0, 1, 2):
        r = [m, s]
        for d, tot in ((pn, 53), (pb, 90)):
            x = d[(d.Model == m) & (d.Seed == s)].iloc[0]
            r += [npct(x.n_scored, tot), x.Total_RMSE, x.Infected_RMSE, x.Ratio_r, x.Ratio_RMSE]
        x = pm[(pm.Model == m) & (pm.Seed == s)].iloc[0]
        r += [npct(x.n_scored, 2576), x.Ratio_r, x.Ratio_RMSE, x.Ratio_Bias]
        rows.append(r)
sh.table(groups, cols, rows)
sh.notes(["Metrics as in Tables S3, S4 and S6, for each training run separately. Images scored: images in which the run "
          "detected a main spike and returned valid values, as number and percentage of the images in the test set."])
sh.widths([18, 6, 13, 9, 9, 9, 9, 13, 9, 9, 9, 9, 14, 9, 9, 9])

# ------------------------------------------------------------------ S8 (spikelet size in backbone patches)
sp = pd.read_csv(W / "spikelet_size_in_patches.csv")
sh = Sheet(wb, "Table S8", "Supplementary Table S8 | Size of the annotated spikelets of the validation images in units of the "
                           "16-pixel patches of the RF-DETR backbone, at the input resolution of each RF-DETR variant.")
cols = [("Model", "txt"), ("Input (px)", "int"), ("Patch grid", "txt"), ("Width (px)", "pct"), ("Height (px)", "pct"),
        ("Width (patches)", "e2"), ("Height (patches)", "e2"), ("Short side < 1 patch (%)", "pct"),
        ("Short side < 1.5 patches (%)", "pct")]
rows = [[r.Variant, int(r.Input_px), r.Grid.replace("x", " × "), r.Median_w_px, r.Median_h_px, r.Median_w_patches, r.Median_h_patches,
         r.Pct_short_side_lt1, r.Pct_short_side_lt1_5] for r in sp.itertuples()]
sh.table([("", 3), ("Median spikelet box", 4), ("Spikelets", 2)], cols, rows, bold_model=None)
sh.notes([f"Spikelet boxes: all {int(sp.n_boxes.iloc[0]):,} annotated healthy and infected spikelets of the 74 validation images "
          "(704 × 704 px), rescaled to the input resolution of each variant. All four RF-DETR variants use a patch size of "
          "16 px. Short side: the shorter of box width and height."])
sh.widths([18, 10, 10, 11, 11, 13, 13, 16, 18])

wb._sheets.sort(key=lambda ws: int(ws.title.split("S")[-1]))
wb.save(OUT)
print("saved", OUT)
