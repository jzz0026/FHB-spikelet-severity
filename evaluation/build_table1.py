#!/usr/bin/env python3
"""
Table 1 (17 models): box-level detection on the 74 validation images, three seeds.
Accuracy: mean ± SD over seeds 0, 1, 2 (box_level_accuracy_seed{0,1,2}.csv).
Cost (Params, GFLOPs, FPS): architecture-dependent only; all 17 models re-measured in one job (evaluation/box_level.py cost).
Output: $FHB_RESULTS/Table1.xlsx (sheet "Table 1") and Table1_detection_metrics_3seeds.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import json
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter

W = C.RESULTS
OUT = C.RESULTS / "Table1.xlsx"
ps = pd.concat([pd.read_csv(W / f"box_level_accuracy_seed{s}.csv") for s in (0, 1, 2)], ignore_index=True)
cost = pd.read_csv(W / "box_level_cost.csv").set_index("Model")   # all 17 models re-measured in one job
ORDER = ["RF-DETR Nano", "RF-DETR Small", "RF-DETR Medium", "RF-DETR Large", "RT-DETR-L", "YOLOv8m",
         "YOLOv9c", "YOLOv10x", "YOLO11l", "YOLO12l", "YOLO26l", "YOLOv8x", "YOLOv9e", "YOLO11x", "YOLO12x", "YOLO26x",
         "YOLO11s"]
GROUP = {"RF-DETR": "RF-DETR", "Iso": "Medium-size", "Flagship": "High-capacity",
         "Light": "Small"}
ACC = [("Precision (%)", "P"), ("Recall (%)", "R"), ("F1 score (%)", "F1"), ("Infected spikelet", "AP50_infected"),
       ("Healthy spikelet", "AP50_spikelet"), ("Main spike", "AP50_main_spike"), ("mAP50 (%)", "mAP50"),
       ("mAP50:95 (%)", "mAP50_95")]
mean = ps.groupby("Model")[[c for _, c in ACC]].mean().loc[ORDER] * 100
sd = ps.groupby("Model")[[c for _, c in ACC]].std(ddof=1).loc[ORDER] * 100
inp = ps.groupby("Model").Input.first()
assert (ps.groupby("Model").Input.nunique() == 1).all()
assert all(int(inp[m]) == int(cost.loc[m, "Input"]) for m in ORDER), "input size differs"
gt = json.load(open(W / "box_level_predictions" / "gt_coco.json"))   # written by box_level.py accuracy
cnt = pd.Series([a["category_id"] for a in gt["annotations"]]).value_counts()   # 1 infected, 2 main spike, 3 spikelet

F = "Arial"
f_title, f_head, f_body, f_bold, f_note = (Font(name=F, size=10, bold=True), Font(name=F, size=9, bold=True),
                                           Font(name=F, size=9), Font(name=F, size=9, bold=True), Font(name=F, size=8))
thin = Side(style="thin", color="000000")
center = Alignment(horizontal="center", vertical="center", wrap_text=True)
HEAD = ["Model", "Group", "Input (px)"] + [h for h, _ in ACC] + ["Params (M)", "GFLOPs", "FPS"]

wb = Workbook()
ws = wb.active
ws.title = "Table 1"
ws.cell(1, 1, "Table 1 | Detection performance and computational cost of the 17 models on the held-out validation "
              "images (n = 74). Accuracy is the mean ± SD of three training runs (seeds 0, 1 and 2).").font = f_title
r0 = 3
for j, h in enumerate(HEAD, start=1):
    if h in ("Infected spikelet", "Healthy spikelet", "Main spike"):
        c = ws.cell(r0 + 1, j, h)
        c.font, c.alignment, c.border = f_head, center, Border(bottom=thin)
        ws.cell(r0, j).border = Border(top=thin, bottom=thin)
    else:
        ws.cell(r0, j, h).font = f_head
        ws.cell(r0, j).alignment = center
        ws.merge_cells(start_row=r0, start_column=j, end_row=r0 + 1, end_column=j)
        ws.cell(r0, j).border = Border(top=thin, bottom=thin)
        ws.cell(r0 + 1, j).border = Border(bottom=thin)
ws.cell(r0, 7, "AP50 (%)").font = f_head
ws.cell(r0, 7).alignment = center
ws.merge_cells(start_row=r0, start_column=7, end_row=r0, end_column=9)

best = {c: mean[c].round(1).max() for _, c in ACC}
best_cost = {"Params_M": cost.loc[ORDER, "Params_M"].round(1).min(), "GFLOPs": cost.loc[ORDER, "GFLOPs"].round(1).min(),
             "FPS": cost.loc[ORDER, "FPS"].round(1).max()}
for i, m in enumerate(ORDER):
    rr = r0 + 2 + i
    vals = [m, GROUP[cost.loc[m, "Group"]], int(inp[m])]
    vals += [f"{mean.loc[m, c]:.1f} ± {sd.loc[m, c]:.1f}" for _, c in ACC]
    vals += [float(cost.loc[m, "Params_M"]), float(cost.loc[m, "GFLOPs"]), float(cost.loc[m, "FPS"])]
    bold = [False] * 3 + [round(mean.loc[m, c], 1) == best[c] for _, c in ACC] + \
           [round(cost.loc[m, k], 1) == best_cost[k] for k in ("Params_M", "GFLOPs", "FPS")]
    for j, (v, b) in enumerate(zip(vals, bold), start=1):
        cell = ws.cell(rr, j, v)
        cell.font = f_bold if b else f_body
        if isinstance(v, float):
            cell.number_format = "0.0"
        cell.alignment = Alignment(horizontal="left" if j <= 2 else "center")
last = r0 + 1 + len(ORDER)
for j in range(1, len(HEAD) + 1):
    ws.cell(last, j).border = Border(bottom=thin)
notes = [
    "Accuracy columns: mean ± SD over three training runs of each model (random seeds 0, 1 and 2; Section 2.4). "
    "Bold, best mean in each column (highest for accuracy and FPS, lowest for parameters and GFLOPs).",
    f"Validation images: 74 images ({cnt[1]} infected spikelets, {cnt[3]} healthy spikelets and {cnt[2]} main spikes); "
    "not used for training, but used to select checkpoints.",
    "AP50, average precision at IoU 0.5; mAP50 and mAP50:95, mean over the three classes. Precision, recall and F1: "
    "confidence ≥ 0.5 (the threshold used for spikelet counting) and IoU ≥ 0.5, macro-averaged over the three classes.",
    "Input, inference resolution. Params, GFLOPs and FPS depend only on the architecture and input size and are the same "
    "for the three runs. GFLOPs do not include operations without a registered counter (e.g. sampling in deformable "
    "attention). FPS: end-to-end prediction (including pre- and post-processing) at batch size 1 on one NVIDIA A100 GPU "
    "(Section 2.6).",
]
r = last + 2
for n in notes:
    ws.cell(r, 1, n).font = f_note
    r += 1
for j, w in enumerate([16, 21, 8] + [11] * 8 + [8, 8, 7], start=1):
    ws.column_dimensions[get_column_letter(j)].width = w
ws.row_dimensions[r0 + 1].height = 26
ws.sheet_view.showGridLines = False

# (the per-run sheet was dropped on 2026-11-20; per-run values remain in box_level_accuracy_seed{0,1,2}.csv)
wb.save(OUT)
mean.join(sd, rsuffix="_SD").round(2).to_csv(W / "Table1_detection_metrics_3seeds.csv")
print("saved", OUT)
print(pd.DataFrame({h: [f"{mean.loc[m, c]:.1f}±{sd.loc[m, c]:.1f}" for m in ORDER] for h, c in ACC}, index=ORDER))
