#!/usr/bin/env python3
"""
Inputs for the Fig S3 scripts from RF-DETR Large seed 0:
  - Large_seed0_USDA143.csv      : the seed-0 predictions for the 53 natural + 90 black USDA images (one table)
  - Large_seed0_USDA_labels/*.json : per-image counted spikelets,
                                    produced with compute_glare.predict_boxes (threshold 0.5, main spike closest
                                    to the image centre, spikelet centres inside it, NMS IoU 0.7) and checked against
                                    the stored seed-0 counts.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import json
from pathlib import Path
import pandas as pd
from rfdetr import RFDETRLarge
import common as F
import compute_glare as G

S0 = C.RESULTS / "seed0"
st = pd.concat([pd.read_csv(S0 / "rfdetr_large_USDA_natural.csv"), pd.read_csv(S0 / "rfdetr_large_USDA_black.csv")])
assert len(st) == 143
st.to_csv(F.OUT / "Large_seed0_USDA143.csv", index=False)
JD = F.USDA_JSON
JD.mkdir(exist_ok=True)
model = RFDETRLarge.from_checkpoint(str(F.CKPT), trust_checkpoint=True, device="cuda")
cn = model.class_names
names = list(cn) if isinstance(cn, (list, tuple)) else [cn[k] for k in sorted(cn)]
same = 0
imgs = F.load_images()
for r in imgs.itertuples():
    kept = G.predict_boxes(model, names, r.Path) or []
    sp = [dict(x=(p["xyxy"][0] + p["xyxy"][2]) / 2, y=(p["xyxy"][1] + p["xyxy"][3]) / 2,
               width=p["xyxy"][2] - p["xyxy"][0], height=p["xyxy"][3] - p["xyxy"][1],
               confidence=float(p["conf"]), class_name=p["cls"]) for p in kept]
    json.dump({"model_id": "RF-DETR-Large_seed0", "counted_spikelets": sp},
              open(JD / (Path(r.Image_Filename).stem + ".json"), "w"))
    s = st[st.Image_Filename == r.Image_Filename].iloc[0]
    same += (len(sp) == s.Predicted_Total_Spikelets) and \
            (sum(p["class_name"] == "infected" for p in sp) == s.Predicted_Infected_Spikelets)
print(f"{len(imgs)} USDA images; counts identical to stored seed-0 predictions for {same}/{len(imgs)}")
