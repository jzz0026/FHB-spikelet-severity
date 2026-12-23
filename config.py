#!/usr/bin/env python3
"""
Paths and model definitions shared by all scripts in this repository.

All locations outside the repository are read from environment variables so that the
scripts run anywhere. Set them in your shell, or edit the defaults below.

  FHB_DATA      annotated training/validation set in YOLO format, with data.yaml
                (train/images, train/labels, valid/images, valid/labels)
  FHB_TESTSETS  folder holding the test images; see TEST_SETS below
  FHB_MODELS    folder where trained weights are written and read
  FHB_RESULTS   folder for per-image predictions and summary tables

Example:
  export FHB_DATA=~/fhb/Find-spikelet-and-wheat-spikelet
  export FHB_MODELS=~/fhb/models
  export FHB_RESULTS=~/fhb/results
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent


def _env(name, default):
    return Path(os.environ.get(name, default)).expanduser()


DATA = _env("FHB_DATA", REPO / "data")
TESTSETS = _env("FHB_TESTSETS", REPO / "testsets")
MODELS = _env("FHB_MODELS", REPO / "models")
RESULTS = _env("FHB_RESULTS", REPO / "results")

# Pretrained Ultralytics checkpoints (downloaded automatically if absent)
PRETRAINED = _env("FHB_PRETRAINED", MODELS / "pretrained")
# Validation images with the main spike annotated as a polygon, used only by the attention
# analysis (attention/). In the training dataset (FHB_DATA) the main spike of six of these
# 74 images is a bounding box, so the attention masks need this earlier export.
ATTENTION_VALID = _env("FHB_ATTENTION_VALID", DATA / "valid")

SEEDS = [0, 1, 2]
EPOCHS = 300
IMGSZ = 704          # input resolution of the Ultralytics models (RF-DETR uses its own default per size)
N_TRAIN = 523        # training images; the training scripts check this
N_VALID = 74         # validation images, used only to select the checkpoint

# Counting pipeline (Section 2.5 of the manuscript)
CONF = 0.5           # confidence threshold for all models
NMS_IOU = 0.5        # built-in non-maximum suppression of the Ultralytics models
SPIKELET_IOU = 0.7   # greedy non-maximum suppression applied to spikelets of all models

# NDSU visual scale (Stack and McMullen, 2011), used to map a ratio to the nearest class,
# as (ratio, percentage) pairs
NDSU = [(0.00, 0.0), (0.07, 7.0), (0.14, 14.0), (0.21, 21.0), (0.33, 33.0),
        (0.50, 50.0), (0.66, 66.0), (0.75, 75.0), (0.90, 90.0), (1.00, 100.0)]

# (display name, group, parameters in millions, file key)
MODEL_LIST = [
    ("RF-DETR Nano",   "RF-DETR",   30.15, "rfdetr_nano"),
    ("RF-DETR Small",  "RF-DETR",   31.80, "rfdetr_small"),
    ("RF-DETR Medium", "RF-DETR",   33.37, "rfdetr_medium"),
    ("RF-DETR Large",  "RF-DETR",   33.62, "rfdetr_large"),
    ("RT-DETR-L",      "Iso",       32.00, "rtdetr_l"),
    ("YOLOv8m",        "Iso",       25.90, "yolov8m"),
    ("YOLOv9c",        "Iso",       25.50, "yolov9c"),
    ("YOLOv10x",       "Iso",       31.66, "yolov10x"),
    ("YOLO11l",        "Iso",       25.37, "yolo11l"),
    ("YOLO12l",        "Iso",       26.45, "yolo12l"),
    ("YOLO26l",        "Iso",       26.30, "yolo26l"),
    ("YOLOv8x",        "Flagship",  68.16, "yolov8x"),
    ("YOLOv9e",        "Flagship",  58.15, "yolov9e"),
    ("YOLO11x",        "Flagship",  56.88, "yolo11x"),
    ("YOLO12x",        "Flagship",  59.22, "yolo12x"),
    ("YOLO26x",        "Flagship",  58.99, "yolo26x"),
    ("YOLO11s",        "Light",      9.46, "yolo11s"),
]
NAMES = [m[0] for m in MODEL_LIST]
KEY_OF = {m[0]: m[3] for m in MODEL_LIST}
NAME_OF = {m[3]: m[0] for m in MODEL_LIST}
PARAMS = {m[0]: m[2] for m in MODEL_LIST}
REF = "RF-DETR Large"          # model all others are compared with

GROUPS = {
    "RF-DETR":  ("RF-DETR (30–34 M)", "#2166AC"),
    "Iso":      ("Medium-size models (25–33 M)", "#E08214"),
    "Flagship": ("High-capacity models (57–68 M)", "#8073AC"),
    "Light":    ("Small model (9.4 M)", "#1B7837"),
}
COLORS = [GROUPS[m[1]][1] for m in MODEL_LIST]
GROUP_OF = {m[0]: GROUPS[m[1]][0] for m in MODEL_LIST}

# Test sets: key -> (sub-folder of FHB_TESTSETS, ground-truth csv, number of images)
TEST_SETS = {
    "USDA_natural": ("USDA_natural", "ground_truth.csv", 53),
    "USDA_black":   ("USDA_black",   "ground_truth.csv", 90),
    "McC":          ("McConachie",   "Final_Single_Head_Data.csv", 2576),
}

# Classes of the detector
CLASSES = ["main_spike", "spikelet", "infected"]


def rfdetr_class(key):
    """rfdetr class name for a model key, e.g. rfdetr_large -> RFDETRLarge."""
    return "RFDETR" + key.split("_")[1].capitalize()


def weights_path(key, seed):
    """Location of the trained weights of one model and seed."""
    if key.startswith("rfdetr"):
        return MODELS / f"seed{seed}" / key / "checkpoint_best_ema.pth"
    return MODELS / f"seed{seed}" / key / "weights" / "best.pt"
