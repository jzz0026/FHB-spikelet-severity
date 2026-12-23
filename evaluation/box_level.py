#!/usr/bin/env python3
"""
Box-level detection accuracy and computational cost of the detectors (Section 2.6, Table 1).

Accuracy is measured on the 74 validation images, the only images used to select a
checkpoint. One evaluator is used for all models.
  Predictions: confidence >= 0.001, at most 300 boxes per image (Ultralytics at 704 x 704
    with non-maximum suppression at IoU 0.7; RF-DETR at the native resolution of each size).
  Ground truth: the YOLO label files, with polygon rows converted to their bounding box.
  Reported: AP50 per class, mAP50 and mAP50:95 (COCO protocol, pycocotools, maxDets 100),
    and precision, recall and F1 at the operating point used for counting
    (confidence 0.5, IoU 0.5, greedy one-to-one matching), macro-averaged over the classes.

Cost is measured on one GPU with one CPU core, in FP32 and at batch size 1.
  Params: all parameters of the deployed network.
  GFLOPs: torch.utils.flop_counter at the inference resolution of the model. The counter
    does not count some operations, such as the sampling step in deformable attention, so
    the GFLOPs of the RF-DETR and RT-DETR models are slightly underestimated.
  FPS: end-to-end predict() on an in-memory image, including pre-processing and
    post-processing. After 20 warm-up calls, five runs of two passes over the 74 images
    are timed and the frames per second are averaged over the runs.

Usage
  python box_level.py accuracy <seed>   -> $FHB_RESULTS/box_level_accuracy_seed<seed>.csv
  python box_level.py cost <seed>       -> $FHB_RESULTS/box_level_cost.csv

Cost depends only on the architecture and the input size, so it needs to be run for one
seed only.
"""
import glob
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Order of the class ids in the label files; dataset ids 0, 1, 2 become COCO ids 1, 2, 3
CLASSES = ["infected", "main_spike", "spikelet"]
VALID = C.DATA / "valid"


def build_gt(images):
    """COCO ground truth from the YOLO label files, polygons converted to boxes."""
    imgs, anns, aid = [], [], 1
    for i, f in enumerate(images):
        h, w = cv2.imread(f).shape[:2]
        imgs.append(dict(id=i, file_name=Path(f).name, height=h, width=w))
        for line in open(VALID / "labels" / (Path(f).stem + ".txt")):
            v = line.split()
            c, xs = int(v[0]), np.array(v[1:], float)
            if len(xs) == 4:
                cx, cy, bw, bh = xs * [w, h, w, h]
                x1, y1 = cx - bw / 2, cy - bh / 2
            else:
                p = xs.reshape(-1, 2) * [w, h]
                x1, y1 = p.min(0)
                bw, bh = p.max(0) - p.min(0)
            anns.append(dict(id=aid, image_id=i, category_id=c + 1,
                             bbox=[float(x1), float(y1), float(bw), float(bh)],
                             area=float(bw * bh), iscrowd=0))
            aid += 1
    return dict(images=imgs, annotations=anns,
                categories=[dict(id=k + 1, name=n) for k, n in enumerate(CLASSES)])


class Wrapper:
    """One interface to RF-DETR and Ultralytics checkpoints for evaluation and timing."""

    def __init__(self, key, weights):
        self.rf = key.startswith("rfdetr")
        if self.rf:
            import rfdetr
            self.m = getattr(rfdetr, C.rfdetr_class(key)).from_checkpoint(
                str(weights), trust_checkpoint=True, device="cuda")
            cn = self.m.class_names
            self.names = list(cn) if isinstance(cn, (list, tuple)) else [cn[k] for k in sorted(cn)]
            self.res = self.m.model.resolution
            self.net = self.m.model.model
        else:
            from ultralytics import RTDETR, YOLO
            self.m = (RTDETR if key.startswith("rtdetr") else YOLO)(str(weights))
            self.names = [self.m.names[k] for k in sorted(self.m.names)]
            self.res = C.IMGSZ
            self.net = self.m.model

    def predict(self, img_bgr, conf):
        """Return boxes (N, 4) as xyxy, scores (N,) and dataset class ids (N,)."""
        if self.rf:
            det = self.m.predict(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), threshold=conf)
            xyxy, sc, cl = det.xyxy, det.confidence, det.class_id
        else:
            r = self.m.predict(img_bgr, imgsz=C.IMGSZ, conf=conf, iou=0.7, max_det=300,
                               verbose=False, device=0)[0]
            xyxy = r.boxes.xyxy.cpu().numpy()
            sc = r.boxes.conf.cpu().numpy()
            cl = r.boxes.cls.cpu().numpy()
        xyxy = np.asarray(xyxy, float).reshape(-1, 4)
        sc, cl = np.asarray(sc, float), np.asarray(cl, int)
        keep = cl < len(self.names)     # RF-DETR has one extra, untrained logit; drop it
        xyxy, sc, cl = xyxy[keep], sc[keep], cl[keep]
        cl = np.array([CLASSES.index(self.names[int(c)]) for c in cl], int)
        return xyxy, sc, cl

    def params(self):
        """Number of parameters in millions."""
        return sum(p.numel() for p in self.net.parameters()) / 1e6

    @torch.no_grad()
    def gflops(self):
        """GFLOPs at the inference resolution, counted on the CPU so the result is device-independent."""
        import copy
        net = copy.deepcopy(self.net).float().cpu().eval()
        for prm in net.parameters():
            prm.requires_grad_(False)
        fc = FlopCounterMode(display=False)
        with fc:
            net(torch.zeros(1, 3, self.res, self.res))
        return fc.get_total_flops() / 1e9


def iou_matrix(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def prf(gt, preds, conf=0.5, thr=0.5):
    """Precision, recall and F1 per class at the operating point used for counting."""
    tp, fp, fn = np.zeros(3), np.zeros(3), np.zeros(3)
    g_by = {}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        g_by.setdefault((a["image_id"], a["category_id"] - 1), []).append([x, y, x + w, y + h])
    p_by = {}
    for p in preds:
        if p["score"] < conf:
            continue
        x, y, w, h = p["bbox"]
        p_by.setdefault((p["image_id"], p["category_id"] - 1), []).append(
            ([x, y, x + w, y + h], p["score"]))
    for key in set(g_by) | set(p_by):
        _, c = key
        gb = np.array(g_by.get(key, []), float).reshape(-1, 4)
        pb = sorted(p_by.get(key, []), key=lambda t: -t[1])
        used = np.zeros(len(gb), bool)
        if len(gb):
            M = iou_matrix(np.array([b for b, _ in pb], float).reshape(-1, 4), gb) if pb \
                else np.zeros((0, len(gb)))
            for i in range(len(pb)):
                j = np.where((~used) & (M[i] >= thr))[0]
                if len(j):
                    used[j[np.argmax(M[i, j])]] = True
                    tp[c] += 1
                else:
                    fp[c] += 1
        else:
            fp[c] += len(pb)
        fn[c] += (~used).sum()
    P = tp / np.maximum(tp + fp, 1)
    R = tp / np.maximum(tp + fn, 1)
    F = 2 * P * R / np.maximum(P + R, 1e-9)
    return P, R, F


def accuracy(seed):
    images = sorted(glob.glob(str(VALID / "images/*.jpg")))
    assert len(images) == C.N_VALID, f"expected {C.N_VALID} validation images, found {len(images)}"
    pred_dir = C.RESULTS / "box_level_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    gt = build_gt(images)
    json.dump(gt, open(pred_dir / "gt_coco.json", "w"))
    coco_gt = COCO(str(pred_dir / "gt_coco.json"))
    arr = [cv2.imread(f) for f in images]

    rows = []
    for name, _, _, key in C.MODEL_LIST:
        weights = C.weights_path(key, seed)
        assert weights.exists(), f"missing weights {weights}"
        w = Wrapper(key, weights)
        preds = []
        for i, im in enumerate(arr):
            xyxy, sc, cl = w.predict(im, conf=0.001)
            for b, s, c in zip(xyxy, sc, cl):
                preds.append(dict(image_id=i, category_id=int(c) + 1, score=float(s),
                                  bbox=[float(b[0]), float(b[1]),
                                        float(b[2] - b[0]), float(b[3] - b[1])]))
        json.dump(preds, open(pred_dir / f"seed{seed}_{key}.json", "w"))

        E = COCOeval(coco_gt, coco_gt.loadRes(preds), "bbox")
        E.evaluate()
        E.accumulate()
        prec = E.eval["precision"]                    # [IoU, recall, class, area, maxDets]

        def ap(t_idx, k):
            p = prec[t_idx, :, k, 0, -1]
            return float(np.mean(p[p > -1])) if (p > -1).any() else np.nan

        ap50 = [ap(0, k) for k in range(3)]
        ap5095 = [float(np.mean([ap(t, k) for t in range(10)])) for k in range(3)]
        P, R, F = prf(gt, preds)
        rows.append(dict(
            Seed=seed, Model=name, Input=w.res, P=P.mean(), R=R.mean(), F1=F.mean(),
            AP50_infected=ap50[0], AP50_spikelet=ap50[2], AP50_main_spike=ap50[1],
            mAP50=float(np.nanmean(ap50)), mAP50_95=float(np.nanmean(ap5095)),
            **{f"P_{c}": P[k] for k, c in enumerate(CLASSES)},
            **{f"R_{c}": R[k] for k, c in enumerate(CLASSES)},
            **{f"F1_{c}": F[k] for k, c in enumerate(CLASSES)},
            **{f"AP50_95_{c}": ap5095[k] for k, c in enumerate(CLASSES)}))
        print(f"seed {seed} {name:15s} mAP50 {rows[-1]['mAP50']:.3f} "
              f"mAP50:95 {rows[-1]['mAP50_95']:.3f} F1 {rows[-1]['F1']:.3f}", flush=True)
        del w
        torch.cuda.empty_cache()

    out = C.RESULTS / f"box_level_accuracy_seed{seed}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written", out)


def cost(seed, n_runs=5, passes=2, warmup=20):
    images = sorted(glob.glob(str(VALID / "images/*.jpg")))
    arr = [cv2.imread(f) for f in images]
    print("GPU:", torch.cuda.get_device_name(0), "| torch threads:", torch.get_num_threads(),
          flush=True)

    rows = []
    for name, group, _, key in C.MODEL_LIST:
        weights = C.weights_path(key, seed)
        assert weights.exists(), f"missing weights {weights}"
        w = Wrapper(key, weights)
        params, gfl = w.params(), w.gflops()
        for i in range(warmup):
            w.predict(arr[i % len(arr)], conf=C.CONF)
        lat = []
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n = 0
            for _ in range(passes):
                for im in arr:
                    w.predict(im, conf=C.CONF)
                    n += 1
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) / n)
        fps = 1 / np.array(lat)
        rows.append(dict(Model=name, Group=C.GROUP_OF[name], Input=w.res, Params_M=params,
                         GFLOPs=gfl, Latency_ms=np.mean(lat) * 1000, FPS=fps.mean(),
                         FPS_SD=fps.std(ddof=1), FPS_CV_pct=100 * fps.std(ddof=1) / fps.mean()))
        print(f"{name:15s} Params {params:6.2f}M  GFLOPs {gfl:6.1f}  "
              f"FPS {fps.mean():6.1f} +/- {fps.std(ddof=1):.1f}", flush=True)
        del w
        torch.cuda.empty_cache()

    out = C.RESULTS / "box_level_cost.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("written", out)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("accuracy", "cost"):
        sys.exit(__doc__)
    (accuracy if sys.argv[1] == "accuracy" else cost)(int(sys.argv[2]))
