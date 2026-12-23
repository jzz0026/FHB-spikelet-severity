import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
"""
Over-exposure and "de-greened glare" of spikelet tissue vs severity error, for the three image sets:
  USDA natural background (n = 53), USDA black background (n = 90), McConachie et al. single-spike images (jpg).

Region (identical rule for all sets): union of the spikelet boxes counted by RF-DETR Large
(seed 0; counting pipeline of Section 2.5: threshold 0.5, main spike closest to the image centre,
spikelet centres inside it, NMS IoU 0.7).  USDA boxes are read from the stored prediction JSONs; McConachie et al.
images are re-predicted here and checked against the stored predictions.
Per image (computed at half resolution):
  Overexposed_V200_pct  % region pixels with HSV V > 200
  Glare_pct             % region pixels with V > 200 and CIELAB a* > -8 (bright and not green)
  Clipped_pct           % region pixels with any RGB channel >= 250 (near-saturated highlights; full resolution)
  Clipped255_pct        % region pixels with any RGB channel = 255
Output: $FHB_RESULTS/FigS3_glare_per_image.csv
"""
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rfdetr import RFDETRLarge

import common as F

OUT = F.OUT
MCC_DIR = C.TESTSETS / "McConachie"
MCC_GT = MCC_DIR / "Final_Single_Head_Data.csv"
USDA_JSON = F.USDA_JSON
MCC_STORED = C.RESULTS / "seed0" / "rfdetr_large_McC.csv"


def region_stats(path, boxes):
    im = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_2)
    h, w = im.shape[:2]
    m = np.zeros((h, w), bool)
    for x1, y1, x2, y2 in boxes:
        m[max(0, int(y1 / 2)):min(h, int(np.ceil(y2 / 2))), max(0, int(x1 / 2)):min(w, int(np.ceil(x2 / 2)))] = True
    v = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 2][m].astype(float)
    a = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 1][m].astype(float) - 128
    # highlight clipping must be measured on the original (full-resolution) pixels
    full = cv2.imread(str(path))
    H, W = full.shape[:2]
    mf = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in boxes:
        mf[max(0, int(y1)):min(H, int(np.ceil(y2))), max(0, int(x1)):min(W, int(np.ceil(x2)))] = True
    mx = full[mf].max(1)
    return dict(Region_px=int(m.sum()), Overexposed_V200_pct=100 * (v > 200).mean(),
                Glare_pct=100 * ((v > 200) & (a > -8)).mean(),
                Clipped_pct=100 * (mx >= 250).mean(), Clipped255_pct=100 * (mx >= 255).mean())


def predict_boxes(model, names, path):
    img = cv2.imread(str(path))
    H, W = img.shape[:2]
    det = model.predict(str(path), threshold=0.5)
    preds = [dict(cls=names[int(c)], conf=float(s), xyxy=tuple(map(float, b)))
             for b, c, s in zip(det.xyxy, det.class_id, det.confidence) if int(c) < len(names)]
    spikes = [p for p in preds if p["cls"] == "main_spike"]
    if not spikes:
        return None
    ms = min(spikes, key=lambda p: (((p["xyxy"][0] + p["xyxy"][2]) / 2 - W / 2) / W) ** 2 +
                                   (((p["xyxy"][1] + p["xyxy"][3]) / 2 - H / 2) / H) ** 2)
    x1, y1, x2, y2 = ms["xyxy"]
    inside = [p for p in preds if p["cls"] in ("spikelet", "infected")
              and x1 <= (p["xyxy"][0] + p["xyxy"][2]) / 2 <= x2 and y1 <= (p["xyxy"][1] + p["xyxy"][3]) / 2 <= y2]
    kept = []
    for p in sorted(inside, key=lambda p: -p["conf"]):
        if all(F.iou(p["xyxy"], k["xyxy"]) <= 0.7 for k in kept):
            kept.append(p)
    return kept


def main():
    rows = []
    # ---- USDA (stored boxes)
    imgs = F.load_images()
    for r in imgs.itertuples():
        js = json.load(open(USDA_JSON / (Path(r.Image_Filename).stem + ".json")))
        sp = js.get("counted_spikelets", [])
        boxes = [(p["x"] - p["width"] / 2, p["y"] - p["height"] / 2, p["x"] + p["width"] / 2, p["y"] + p["height"] / 2)
                 for p in sp]
        if not boxes:
            continue
        tot = len(sp); inf = sum(p["class_name"] == "infected" for p in sp)
        rows.append(dict(Dataset=f"USDA {r.Background.lower()}", Image_Filename=r.Image_Filename,
                         GT_ratio=r.GT_Ratio, Pred_ratio=inf / tot, **region_stats(r.Path, boxes)))
    print("USDA done", len(rows), flush=True)

    # ---- McConachie et al. (re-predicted)
    gt = pd.read_csv(MCC_GT)
    key = (gt["Isolate"].astype(str) + "_" + gt["Cultivar"].astype(str) + "_" + gt["Replication"].astype(str)
           + "_" + gt["Head"].astype(str) + "_" + gt["DAI"].astype(str) + "DAI")   # = image stem (as in Fig. 3)
    gt_map = dict(zip(key, gt["Severity"].astype(float) / 100))
    model = RFDETRLarge.from_checkpoint(str(F.CKPT), trust_checkpoint=True, device="cuda")
    cn = model.class_names
    names = list(cn) if isinstance(cn, (list, tuple)) else [cn[k] for k in sorted(cn)]
    files = sorted(glob.glob(str(MCC_DIR / "*.jpg")))
    for i, f in enumerate(files):
        fn = Path(f).name
        kept = predict_boxes(model, names, f)
        g = gt_map.get(fn, gt_map.get(Path(f).stem))
        if not kept or g is None:
            rows.append(dict(Dataset="McConachie et al.", Image_Filename=fn, GT_ratio=g, Pred_ratio=np.nan))
            continue
        tot = len(kept); inf = sum(p["cls"] == "infected" for p in kept)
        rows.append(dict(Dataset="McConachie et al.", Image_Filename=fn, GT_ratio=g, Pred_ratio=inf / tot,
                         **region_stats(f, [p["xyxy"] for p in kept])))
        if i % 300 == 0:
            print(i, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "FigS3_glare_per_image.csv", index=False)

    st = pd.read_csv(MCC_STORED)
    st = st[st.Image_Filename.str.endswith(".jpg")].drop_duplicates("Image_Filename")
    chk = df[df.Dataset == "McConachie et al."].merge(st[["Image_Filename", "Predicted_Ratio"]], on="Image_Filename")
    ok = np.isclose(chk.Pred_ratio, chk.Predicted_Ratio) | (chk.Pred_ratio.isna() & chk.Predicted_Ratio.isna())
    print(f"McConachie re-prediction matches stored ratio for {ok.mean() * 100:.1f}% of {len(chk)} images")
    print(df.groupby("Dataset")[["Overexposed_V200_pct", "Glare_pct", "Clipped_pct", "Clipped255_pct"]].median().round(2))


if __name__ == "__main__":
    main()
