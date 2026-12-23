#!/usr/bin/env python3
"""
Train one RF-DETR variant with the official default settings of the rfdetr library
(no dataset-specific tuning). The settings are identical for all four sizes.

Settings that differ from the library defaults (the same rule as for the Ultralytics models):
  epochs = 300, no early stopping, so every model runs its full learning-rate schedule
    (the step drop at epoch 100 is reached by all models).
  seed = 0, 1 or 2 (library default: not fixed), the same seeds as the Ultralytics models.
  Medium and Large: batch 2 with gradient accumulation 2, giving the library default
    effective batch of 4, to fit on a 10-GB GPU.

Everything else is the library default (rfdetr TrainConfig): learning rate 1e-4, encoder
learning rate 1.5e-4, layer decay 0.8, step schedule with lr_drop = 100, no warm-up,
weight decay 1e-4, drop path 0, cls_loss_coef 1.0, EMA 0.993, and the default input
resolution of each size (384, 512, 576 and 704 pixels).

Final model: checkpoint_best_ema.pth, the EMA weights of the epoch with the highest
mAP50:95 on the 74 validation images.

Usage:   python train_rfdetr.py <nano|small|medium|large> <seed>
Output:  $FHB_MODELS/seed<seed>/rfdetr_<size>/
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

from pytorch_lightning import seed_everything
import rfdetr

SIZES = {  # class name, batch size, gradient accumulation steps
    "nano":   ("RFDETRNano",   4, 1),
    "small":  ("RFDETRSmall",  4, 1),
    "medium": ("RFDETRMedium", 2, 2),
    "large":  ("RFDETRLarge",  2, 2),
}

if len(sys.argv) != 3:
    sys.exit(__doc__)
size, seed = sys.argv[1].lower(), int(sys.argv[2])
if size not in SIZES:
    sys.exit(f"size must be one of {', '.join(SIZES)}")
cls_name, batch, accum = SIZES[size]

out = C.MODELS / f"seed{seed}" / f"rfdetr_{size}"
out.mkdir(parents=True, exist_ok=True)

n_train = len(list((C.DATA / "train/images").glob("*")))
assert n_train == C.N_TRAIN, f"expected {C.N_TRAIN} training images, found {n_train} in {C.DATA}"
if (out / "DONE").exists():
    sys.exit(f"{out} already holds a finished model (DONE marker); remove the folder to retrain")

print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {cls_name}, {n_train} training images, "
      f"{C.EPOCHS} epochs, seed {seed} -> {out}", flush=True)

seed_everything(seed, workers=True)  # also covers model construction before fit starts
getattr(rfdetr, cls_name)().train(
    dataset_dir=str(C.DATA), output_dir=str(out), epochs=C.EPOCHS, early_stopping=False,
    seed=seed, batch_size=batch, grad_accum_steps=accum)

(out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] final model: {out / 'checkpoint_best_ema.pth'}",
      flush=True)
