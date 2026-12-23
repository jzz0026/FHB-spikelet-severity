#!/usr/bin/env python3
"""
Train one Ultralytics model (YOLO or RT-DETR) with the shared default settings in
ultralytics_config.yaml. There is one configuration per model and no selection between
configurations.

Training: 300 epochs without early stopping, optimizer 'auto' (which selects AdamW with
an initial learning rate of 0.001429 for this dataset), input size 704 x 704.

Final model: weights/best.pt, the EMA weights of the epoch with the best Ultralytics
fitness on the 74 validation images. In Ultralytics 8.4.163 fitness is mAP50:95, the same
criterion used for RF-DETR.

Usage:   python train_ultralytics.py <model> <seed> [gpu]
Models:  rtdetr_l yolov8m yolov8x yolov9c yolov9e yolov10x yolo11s yolo11l yolo11x
         yolo12l yolo12x yolo26l yolo26x
Output:  $FHB_MODELS/seed<seed>/<model>/weights/best.pt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

import yaml
from ultralytics import RTDETR, YOLO

HERE = Path(__file__).resolve().parent

if len(sys.argv) < 3:
    sys.exit(__doc__)
model, seed = sys.argv[1], int(sys.argv[2])
gpu = sys.argv[3] if len(sys.argv) > 3 else "0"

cfg = yaml.safe_load(open(HERE / "ultralytics_config.yaml"))
if model not in cfg["models"]:
    sys.exit(f"model must be one of {', '.join(cfg['models'])}")
spec = cfg["models"][model]

kw = {**cfg["common"], "batch": spec["batch"], "seed": seed}
assert kw["epochs"] == C.EPOCHS and kw["patience"] == 0 and kw["optimizer"] == "auto", \
    "expected 300 epochs, no early stopping and optimizer auto"
assert not {"lr0", "momentum", "warmup_bias_lr"} & set(kw), \
    "lr0, momentum and warmup_bias_lr are set by optimizer=auto"

data = C.DATA / "data.yaml"
n_train = len(list((C.DATA / "train/images").glob("*")))
assert n_train == C.N_TRAIN, f"expected {C.N_TRAIN} training images, found {n_train} in {C.DATA}"

# Pretrained weights: use the local file if present, otherwise let Ultralytics download it
weights = C.PRETRAINED / spec["weights"]
weights = str(weights) if weights.exists() else spec["weights"]

kw.update(data=str(data), device=gpu, project=str(C.MODELS / f"seed{seed}"), name=model,
          exist_ok=True, plots=False, verbose=False)
print(f"{model} seed {seed}: pretrained weights {weights}\n{kw}", flush=True)

(RTDETR if spec["framework"] == "RTDETR" else YOLO)(weights).train(**kw)
print(f"done: {C.MODELS / f'seed{seed}' / model / 'weights/best.pt'}", flush=True)
