#!/usr/bin/env python3
"""
Score Fusarium head blight severity on smartphone photographs of single wheat spikes.

This is the counting pipeline of Section 2.5 of the manuscript. For every image it
reports the number of spikelets on the main spike, how many of them are infected, and
the infected spikelet ratio, which is the severity in the units of visual scoring.

Steps
  1. Detect main spikes, healthy spikelets and infected spikelets with the chosen model
     (confidence >= 0.5; Ultralytics models additionally use their built-in non-maximum
     suppression at IoU 0.5 and are run at 704 x 704 pixels).
  2. Select the detected main spike whose centre is closest to the centre of the image.
     An image without a detected main spike is reported as missing.
  3. Keep the spikelet detections whose box centre lies inside the selected main-spike box.
  4. Remove overlapping spikelet boxes by greedy non-maximum suppression at IoU 0.7,
     keeping the box with the higher confidence. This is applied to all models, because
     DETR-type models do not otherwise apply non-maximum suppression.
  5. severity = infected spikelets / total spikelets on the main spike.

Usage
  python count_spikelets.py --weights best.pt --images photo.jpg
  python count_spikelets.py --weights checkpoint_best_ema.pth --model rfdetr_large \
                            --images folder/ --out severity.csv

The model type is taken from the file name (.pt = Ultralytics, .pth = RF-DETR) unless
--model is given.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


def normalise_class(name):
    """Map a class name of the trained model to main_spike / spikelet / infected."""
    s = str(name).strip().lower()
    if "main" in s:
        return "main_spike"
    if "infect" in s:
        return "infected"
    if "spikelet" in s:
        return "spikelet"
    return s


def iou(a, b):
    """Intersection over union of two boxes given as (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def centre(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def nearest_ndsu(ratio):
    """Nearest class of the NDSU visual scale, for comparison with visual scores."""
    if ratio is None or (isinstance(ratio, float) and math.isnan(ratio)):
        return math.nan
    r = max(0.0, min(1.0, float(ratio)))
    return min(C.NDSU, key=lambda item: abs(item[0] - r))[1]


def count(detections, width, height):
    """
    Apply steps 2-5 to the detections of one image.

    detections: list of dicts with keys cls ('main_spike' / 'spikelet' / 'infected'),
                conf (float) and box ((x1, y1, x2, y2) in pixels).
    Returns a dict with the counts, the ratio and the status of the image.
    """
    spikes = [d for d in detections if d["cls"] == "main_spike"]
    if not spikes:
        return dict(total=math.nan, healthy=math.nan, infected=math.nan, ratio=math.nan,
                    ndsu=math.nan, main_spikes=0, main_spike_conf=math.nan,
                    status="no_main_spike")

    # 2. main spike closest to the image centre (distances scaled by the image size)
    def distance(d):
        cx, cy = centre(d["box"])
        return ((cx - width / 2) / width) ** 2 + ((cy - height / 2) / height) ** 2

    main = min(spikes, key=distance)
    x1, y1, x2, y2 = main["box"]

    # 3. spikelets whose centre lies inside the main-spike box
    inside = []
    for d in detections:
        if d["cls"] not in ("spikelet", "infected"):
            continue
        cx, cy = centre(d["box"])
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            inside.append(d)

    # 4. greedy non-maximum suppression, highest confidence first
    kept = []
    for d in sorted(inside, key=lambda d: -d["conf"]):
        if all(iou(d["box"], k["box"]) <= C.SPIKELET_IOU for k in kept):
            kept.append(d)

    # 5. severity
    total = len(kept)
    infected = sum(d["cls"] == "infected" for d in kept)
    ratio = infected / total if total else math.nan
    return dict(total=total, healthy=total - infected, infected=infected, ratio=ratio,
                ndsu=nearest_ndsu(ratio), main_spikes=len(spikes),
                main_spike_conf=main["conf"], status="success")


class Detector:
    """Wraps an RF-DETR or Ultralytics checkpoint and returns detections in one format."""

    def __init__(self, weights, kind=None):
        weights = Path(weights)
        if kind is None:
            kind = "rfdetr_large" if weights.suffix == ".pth" else "ultralytics"
        self.rfdetr = kind.startswith("rfdetr")
        if self.rfdetr:
            import rfdetr
            cls = C.rfdetr_class(kind) if kind.startswith("rfdetr_") else "RFDETRLarge"
            self.model = getattr(rfdetr, cls).from_checkpoint(
                str(weights), trust_checkpoint=True, device="cuda")
            names = self.model.class_names
            self.names = list(names) if isinstance(names, (list, tuple)) \
                else [names[k] for k in sorted(names)]
        else:
            import ultralytics
            cls = "RTDETR" if "rtdetr" in kind or "rtdetr" in weights.name.lower() else "YOLO"
            self.model = getattr(ultralytics, cls)(str(weights))

    def __call__(self, path):
        """Return (detections, width, height) for one image."""
        if self.rfdetr:
            from PIL import Image
            width, height = Image.open(path).size
            out = self.model.predict(str(path), threshold=C.CONF)
            det = [dict(cls=normalise_class(self.names[int(k)]), conf=float(s),
                        box=tuple(map(float, b)))
                   for b, k, s in zip(out.xyxy, out.class_id, out.confidence)
                   if int(k) < len(self.names)]
        else:
            r = self.model.predict(source=str(path), imgsz=C.IMGSZ, conf=C.CONF,
                                   iou=C.NMS_IOU, verbose=False)[0]
            height, width = r.orig_shape
            det = []
            if r.boxes is not None and len(r.boxes):
                for b, s, k in zip(r.boxes.xyxy.cpu().numpy(),
                                   r.boxes.conf.cpu().numpy(),
                                   r.boxes.cls.cpu().numpy()):
                    det.append(dict(cls=normalise_class(r.names.get(int(k), str(int(k)))),
                                    conf=float(s), box=tuple(map(float, b))))
        return det, width, height


def images_in(path):
    path = Path(path)
    if path.is_file():
        return [path]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in exts)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="trained checkpoint (.pt or .pth)")
    ap.add_argument("--images", required=True, help="image file or folder")
    ap.add_argument("--model", help="model key, e.g. rfdetr_large, yolo11l (default: from the file name)")
    ap.add_argument("--out", default="severity.csv", help="output csv (default: severity.csv)")
    args = ap.parse_args()

    import pandas as pd

    paths = images_in(args.images)
    if not paths:
        sys.exit(f"no images found in {args.images}")
    detector = Detector(args.weights, args.model)

    rows = []
    for i, path in enumerate(paths, 1):
        det, width, height = detector(path)
        rows.append({"image": path.name, **count(det, width, height)})
        if i % 50 == 0 or i == len(paths):
            print(f"{i}/{len(paths)}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    scored = out.status.eq("success").sum()
    print(f"\n{scored}/{len(out)} images scored, written to {args.out}")
    if scored:
        print(f"mean severity {100 * out.ratio.mean(skipna=True):.1f}%")


if __name__ == "__main__":
    main()
