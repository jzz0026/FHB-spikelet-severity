import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
"""
Colour histograms of spikelet tissue, so that any colour threshold can be evaluated without re-reading images.

Region per image = union of spikelet boxes counted by RF-DETR Large (same as FigS3_compute_glare.py).
Pixels at half resolution, converted with float precision:
  hist_Va : 2-D histogram of HSV value V (0-255, bin 5) x CIELAB a* (-40..40, bin 2)
  hist_LC : 2-D histogram of CIELAB L* (0-100, bin 2) x chroma C* = sqrt(a*^2 + b*^2) (0-60, bin 2)
  hist_Lb : 2-D histogram of L* x b* (-20..60, bin 2)
Outputs (FHB_RESULTS): FigS3_color_hist.npz, FigS3_color_hist_index.csv, FigS3_spikelet_boxes.json
"""
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rfdetr import RFDETRLarge

import common as F
import compute_glare as G

OUT = F.OUT
V_E = np.arange(0, 260, 5); A_E = np.arange(-40, 42, 2)
L_E = np.arange(0, 102, 2); C_E = np.arange(0, 62, 2); B_E = np.arange(-20, 62, 2)


def hists(path, boxes):
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    h, w = im.shape[:2]
    m = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes:
        m[max(0, int(y1 / 2)):min(h, int(np.ceil(y2 / 2))), max(0, int(x1 / 2)):min(w, int(np.ceil(x2 / 2)))] = True
    v = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 2][m].astype(float)
    lab = cv2.cvtColor(im.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)[m]
    L, a, b = lab[:, 0], np.clip(lab[:, 1], -39.9, 41), lab[:, 2]
    C = np.clip(np.hypot(a, b), 0, 61.9)
    return (np.histogram2d(v, a, [V_E, A_E])[0].astype(np.int32),
            np.histogram2d(np.clip(L, 0, 100), C, [L_E, C_E])[0].astype(np.int32),
            np.histogram2d(np.clip(L, 0, 100), np.clip(b, -19.9, 61.9), [L_E, B_E])[0].astype(np.int32))


def main():
    idx, HV, HL, HB, allboxes = [], [], [], [], {}
    for r in F.load_images().itertuples():
        sp = json.load(open(G.USDA_JSON / (Path(r.Image_Filename).stem + ".json"))).get("counted_spikelets", [])
        boxes = [(p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2)
                 for p in sp]
        if not boxes:
            continue
        inf = sum(p["class_name"] == "infected" for p in sp)
        idx.append(dict(Dataset=f"USDA {r.Background.lower()}", Image_Filename=r.Image_Filename, GT_ratio=r.GT_Ratio,
                        Pred_ratio=inf / len(sp), GT_total=r.GT_Total, GT_infected=r.GT_Infected,
                        Pred_total=len(sp), Pred_infected=inf))
        allboxes[r.Image_Filename] = boxes
        a, b, c = hists(r.Path, boxes); HV.append(a); HL.append(b); HB.append(c)
    print("USDA", len(idx), flush=True)

    gt = pd.read_csv(G.MCC_GT)
    key = (gt["Isolate"].astype(str) + "_" + gt["Cultivar"].astype(str) + "_" + gt["Replication"].astype(str)
           + "_" + gt["Head"].astype(str) + "_" + gt["DAI"].astype(str) + "DAI")
    gt_map = dict(zip(key, gt["Severity"].astype(float) / 100))
    model = RFDETRLarge.from_checkpoint(str(F.CKPT), trust_checkpoint=True, device="cuda")
    cn = model.class_names
    names = list(cn) if isinstance(cn, (list, tuple)) else [cn[k] for k in sorted(cn)]
    for i, f in enumerate(sorted(glob.glob(str(G.MCC_DIR / "*.jpg")))):
        kept = G.predict_boxes(model, names, f)
        g = gt_map.get(Path(f).stem)
        if not kept or g is None:
            continue
        inf = sum(p["cls"] == "infected" for p in kept)
        boxes = [p["xyxy"] for p in kept]
        idx.append(dict(Dataset="McConachie et al.", Image_Filename=Path(f).name, GT_ratio=g, Pred_ratio=inf / len(kept),
                        Pred_total=len(kept), Pred_infected=inf))
        allboxes[Path(f).name] = boxes
        a, b, c = hists(f, boxes); HV.append(a); HL.append(b); HB.append(c)
        if i % 500 == 0:
            print(i, flush=True)
    pd.DataFrame(idx).to_csv(OUT / "FigS3_color_hist_index.csv", index=False)
    np.savez_compressed(OUT / "FigS3_color_hist.npz", hist_Va=np.stack(HV), hist_LC=np.stack(HL), hist_Lb=np.stack(HB),
                        V_edges=V_E, a_edges=A_E, L_edges=L_E, C_edges=C_E, b_edges=B_E)
    json.dump(allboxes, open(OUT / "FigS3_spikelet_boxes.json", "w"))
    print("saved", len(idx))


if __name__ == "__main__":
    main()
