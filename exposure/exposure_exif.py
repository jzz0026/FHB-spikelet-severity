#!/usr/bin/env python3
"""
Exposure settings (EXIF) and clipping of the USDA test images by date and phone (Methods 2.3.1, Discussion 4.4).
EXIF: ExposureMode 0 = auto, ExposureProgram 2 = normal program, ExposureBiasValue = exposure compensation.
Clipping: Clipped_pct from FigS3_glare_per_image.csv (% spikelet-region pixels with any RGB channel >= 250).
Output: $FHB_RESULTS/usda_exposure_exif.csv
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C
import glob
import os
import pandas as pd
from PIL import Image, ExifTags
from pathlib import Path

WS = str(C.TESTSETS)
T = {v: k for k, v in ExifTags.TAGS.items()}
rows = []
for folder in ("USDA_natural", "USDA_black"):
    for f in sorted(glob.glob(f"{WS}/{folder}/*.jpg")):
        e = Image.open(f).getexif()
        sub = e.get_ifd(0x8769)
        y, m, d = str(sub.get(T["DateTimeOriginal"]) or e.get(T["DateTime"]))[:10].split(":")
        rows.append(dict(Image_Filename=os.path.basename(f), Date=f"{m}{d}{y}", Phone=e.get(T["Model"]),
                         ExposureMode=sub.get(T["ExposureMode"]), ExposureProgram=sub.get(T["ExposureProgram"]),
                         ExposureBias=float(sub.get(T["ExposureBiasValue"], 0)), ExposureTime_s=float(sub.get(T["ExposureTime"])),
                         ISO=sub.get(T["ISOSpeedRatings"])))
x = pd.DataFrame(rows)
W = C.RESULTS
g = pd.read_csv(W / "FigS3_glare_per_image.csv")
g = g[g.Dataset.str.startswith("USDA")][["Image_Filename", "Dataset", "Clipped_pct"]]
x = x.merge(g, on="Image_Filename", how="inner")
x.to_csv(W / "usda_exposure_exif.csv", index=False)
print(x.groupby(["Dataset", "Date", "Phone"]).agg(n=("Clipped_pct", "size"), Clipped_median=("Clipped_pct", "median"),
                                                  ExpTime_median=("ExposureTime_s", "median"), ISO_median=("ISO", "median"),
                                                  auto=("ExposureMode", lambda s: (s == 0).mean()),
                                                  bias=("ExposureBias", lambda s: s.abs().max())).round(4))
