#!/usr/bin/env python3
"""Add the selected main-spike box (RF-DETR Large seed 0; threshold 0.5, closest to the image centre) to the
Large_seed0_USDA_labels/*.json files (needed by plot.py panel a)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import json
from pathlib import Path
from rfdetr import RFDETRLarge
import common as F

JD = F.USDA_JSON
model = RFDETRLarge.from_checkpoint(str(F.CKPT), trust_checkpoint=True, device="cuda")
cn = model.class_names
names = list(cn) if isinstance(cn, (list, tuple)) else [cn[k] for k in sorted(cn)]
import cv2
for r in F.load_images().itertuples():
    img = cv2.imread(str(r.Path)); H, W = img.shape[:2]
    det = model.predict(str(r.Path), threshold=0.5)
    best, bd = None, 1e9
    for b, c, s in zip(det.xyxy, det.class_id, det.confidence):
        if int(c) >= len(names) or names[int(c)] != "main_spike":
            continue
        d = (((b[0] + b[2]) / 2 - W / 2) / W) ** 2 + (((b[1] + b[3]) / 2 - H / 2) / H) ** 2
        if d < bd:
            best, bd = (b, float(s)), d
    f = JD / (Path(r.Image_Filename).stem + ".json")
    js = json.load(open(f))
    if best is not None:
        b, s = best
        js["main_spike"] = dict(x=float((b[0] + b[2]) / 2), y=float((b[1] + b[3]) / 2), width=float(b[2] - b[0]),
                                height=float(b[3] - b[1]), confidence=s, class_name="main_spike")
    json.dump(js, open(f, "w"))
print("done")
