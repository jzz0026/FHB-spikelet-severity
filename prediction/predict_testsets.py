#!/usr/bin/env python3
"""
Predict the test sets with one trained model, using the counting pipeline of Section 2.5
(counting/count_spikelets.py). None of these images is used for training or for selecting
a checkpoint.

Test sets (see config.TEST_SETS)
  USDA_natural  53 greenhouse images with a natural background, scored on site   (main USDA test set)
  USDA_black    90 greenhouse images against black cloth                         (Figure S3, Table S4)
  McC         2,576 single-spike images of McConachie et al. (2024) at 7, 10 and 14 DAI

Each test set folder under $FHB_TESTSETS holds the images and a ground-truth csv:
  USDA_natural/, USDA_black/   ground_truth.csv with the columns
                               File_name, Total spikelets, Infected Spikeletes
  McConachie/                  Final_Single_Head_Data.csv of the Dryad archive, with the
                               columns Isolate, Cultivar, Replication, Head, DAI, Severity

Usage:   python predict_testsets.py <model> <seed> [--testset USDA_natural]
Output:  $FHB_RESULTS/seed<seed>/<model>_<testset>.csv, one row per image
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
from counting.count_spikelets import Detector, count, nearest_ndsu

import pandas as pd


def load_usda(key):
    """Ground truth of one USDA test set: one row per image with counts and ratio."""
    folder, gt_file, n = C.TEST_SETS[key]
    d = C.TESTSETS / folder
    g = pd.read_csv(d / gt_file)
    g = g[[(d / f).exists() for f in g.File_name]]
    out = pd.DataFrame(dict(Image_Filename=g.File_name,
                            Path=[str(d / f) for f in g.File_name],
                            GT_Total=g["Total spikelets"],
                            GT_Infected=g["Infected Spikeletes"]))
    out["GT_Ratio"] = out.GT_Infected / out.GT_Total
    assert len(out) == n, f"{key}: expected {n} images, found {len(out)} in {d}"
    return out


def load_mcc():
    """Ground truth of the McConachie et al. (2024) images: severity only, no counts."""
    folder, gt_file, n = C.TEST_SETS["McC"]
    d = C.TESTSETS / folder
    g = pd.read_csv(d / gt_file)
    g["Sample_Key"] = (g.Isolate.astype(str) + "_" + g.Cultivar.astype(str) + "_"
                       + g.Replication.astype(str) + "_" + g.Head.astype(str) + "_"
                       + g.DAI.astype(str) + "DAI")
    g["GT_Ratio"] = g.Severity.astype(float) / 100
    files = sorted(d.glob("*.jpg"))
    assert len(files) == n, f"McC: expected {n} jpg images, found {len(files)} in {d}"
    out = pd.DataFrame(dict(Image_Filename=[f.name for f in files],
                            Path=[str(f) for f in files],
                            Sample_Key=[f.stem for f in files]))
    out = out.merge(g[["Sample_Key", "DAI", "GT_Ratio"]], on="Sample_Key", how="left")
    assert out.GT_Ratio.notna().all(), "some images have no severity in the ground-truth file"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="model key, e.g. rfdetr_large, yolo11l")
    ap.add_argument("seed", type=int, choices=C.SEEDS)
    ap.add_argument("--testset", choices=list(C.TEST_SETS), action="append",
                    help="predict only this test set (may be repeated; default: all)")
    args = ap.parse_args()

    if args.model not in C.NAME_OF:
        sys.exit(f"model must be one of {', '.join(C.NAME_OF)}")
    weights = C.weights_path(args.model, args.seed)
    if not weights.exists():
        sys.exit(f"missing weights {weights}")

    out_dir = C.RESULTS / f"seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = args.testset or list(C.TEST_SETS)
    sets = [(k, load_mcc() if k == "McC" else load_usda(k)) for k in wanted]

    print(f"[{time.strftime('%H:%M:%S')}] {args.model} seed {args.seed}: {weights}", flush=True)
    detector = Detector(weights, args.model)

    for key, df in sets:
        t0 = time.time()
        rows = []
        for path in df.Path:
            det, width, height = detector(path)
            rows.append(count(det, width, height))
        res = pd.DataFrame(rows).rename(columns={
            "total": "Predicted_Total_Spikelets", "healthy": "Predicted_Healthy_Spikelets",
            "infected": "Predicted_Infected_Spikelets", "ratio": "Predicted_Ratio",
            "ndsu": "Predicted_NDSU_Category", "main_spikes": "Main_Spike_Count",
            "main_spike_conf": "Main_Spike_Confidence", "status": "Status"})
        out = pd.concat([df.reset_index(drop=True), res], axis=1)
        out.insert(0, "Model", args.model)
        out.insert(1, "Seed", args.seed)
        out.to_csv(out_dir / f"{args.model}_{key}.csv", index=False)
        print(f"[{time.strftime('%H:%M:%S')}] {key}: {len(out)} images, main spike detected "
              f"{(out.Status == 'success').mean() * 100:.1f}%, {time.time() - t0:.0f} s",
              flush=True)

    print("done", flush=True)


if __name__ == "__main__":
    main()
