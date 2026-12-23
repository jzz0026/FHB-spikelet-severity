# Spikelet-level Fusarium head blight severity from smartphone images

Code for the manuscript *Choosing an off-the-shelf detector for spikelet-level Fusarium
head blight severity in wheat* (Zhou et al.).

The pipeline detects every spikelet in a smartphone photograph of a wheat spike and
classifies it as healthy or infected, so that severity is reported as the percentage of
infected spikelets, the same measure that breeders record with the NDSU visual scale. No
detector is modified: all 17 models are used as distributed by their developers, with the
default settings of their frameworks.

## What is here

| Folder | Contents |
|---|---|
| `counting/` | the counting pipeline: from detections to a severity score |
| `training/` | training scripts and the full configuration of all 17 models |
| `prediction/` | prediction of the test sets with a trained model |
| `evaluation/` | accuracy metrics, statistical tests, box-level accuracy and computational cost |
| `figures/` | the figure scripts of the manuscript |
| `exposure/` | the exposure and background analysis of the supplementary material |
| `attention/` | the self-attention analysis of the supplementary material |
| `results/mcconachie/` | per-image predictions of all 17 models and 3 seeds on the external test set |

`config.py` holds the paths, the model list and the settings of the counting pipeline.

## Installation

```bash
git clone <this repository>
cd <this repository>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The versions in `requirements.txt` are the ones used for the manuscript. The Ultralytics
and rfdetr versions matter, because this study deliberately uses the default training
settings of each framework and those defaults change between releases.

## Scoring your own images

With a trained checkpoint:

```bash
python counting/count_spikelets.py --weights rfdetr_large.pth --images my_photos/ --out severity.csv
```

The output has one row per image with the number of spikelets on the main spike, how many
of them are infected, the infected spikelet ratio, and the nearest class of the NDSU
scale. Images in which no main spike is detected are reported with the status
`no_main_spike`.

Photographs should show a single spike near the centre of the frame. Check the exposure:
overexposed images, which automatic exposure can produce against a dark background, lead
to overestimated infection.

## Paths

The scripts read their locations from environment variables, so that nothing outside the
repository is hard-coded:

```bash
export FHB_DATA=~/fhb/Find-spikelet-and-wheat-spikelet   # training and validation images
export FHB_TESTSETS=~/fhb/testsets                       # test images and ground truth
export FHB_MODELS=~/fhb/models                           # trained weights and training logs
export FHB_RESULTS=~/fhb/results                         # predictions, tables and figures
export FHB_ATTENTION_VALID=~/fhb/valid_polygons          # attention analysis only, see below
```

`FHB_MODELS` holds one folder per seed and model, `seed<s>/<model key>/`, as written by
the training scripts: `checkpoint_best_ema.pth` and `metrics.csv` for RF-DETR,
`weights/best.pt` and `results.csv` for the Ultralytics models.

`FHB_DATA` is a dataset in YOLO format with `data.yaml`, `train/images`, `train/labels`,
`valid/images` and `valid/labels`, and three classes: `infected`, `main_spike`,
`spikelet`.

`FHB_TESTSETS` holds one folder per test set:

| Folder | Images | Ground truth |
|---|---|---|
| `USDA_natural/` | 53 greenhouse images, natural background | `ground_truth.csv` with `File_name`, `Total spikelets`, `Infected Spikeletes` |
| `USDA_black/` | 90 greenhouse images, black cloth | the same columns |
| `McConachie/` | 2,576 images of McConachie et al. (2024) | `Final_Single_Head_Data.csv` of the Dryad archive |

`FHB_ATTENTION_VALID` is the same 74 validation images and labels as `FHB_DATA/valid`,
but with the main spike annotated as a polygon. In the training dataset the main spike of
six of these images is a bounding box; the attention analysis needs the polygon to define
the spike region. If it is not set, `FHB_DATA/valid` is used, which changes the attention
metrics of those six images.

## Reproducing the results

```bash
# 1. train one model and seed (repeat for the 17 models and seeds 0, 1, 2)
python training/train_rfdetr.py large 0
python training/train_ultralytics.py yolo11l 0

# 2. predict the test sets
python prediction/predict_testsets.py rfdetr_large 0

# 3. box-level accuracy on the validation images, and computational cost
python evaluation/box_level.py accuracy 0
python evaluation/box_level.py cost 0

# 4. figures and tables
python figures/plot_mcconachie_3seeds.py
python figures/plot_usda_3seeds.py
python figures/plot_consistency_across_DAI.py
python figures/plot_training_curves.py
python evaluation/build_table1.py
python evaluation/build_supplementary_tables.py

# 5. supplementary analyses (RF-DETR Large and the attention models, seed 0)
python exposure/make_inputs_seed0.py && python exposure/add_main_spike_seed0.py
python exposure/compute_glare.py && python exposure/compute_color_hist.py
python exposure/threshold_sensitivity.py && python exposure/plot.py && python exposure/exposure_exif.py
python attention/compute_attention_metrics.py && python attention/compute_affinity_locality.py
python attention/spikelet_coverage.py && python attention/plot_attention_validation.py
python evaluation/count_error_decomposition.py
python evaluation/mcc_rmse_on_shared_images.py && python evaluation/yolo_size_pairs.py
python evaluation/spikelet_size_in_patches.py
```

Steps 1 to 3 and the exposure and attention scripts need a GPU. Step 4 needs the
per-image predictions of step 2, and `build_supplementary_tables.py` also needs the
outputs of step 5, so run it last.

Predictions are deterministic: re-running step 2 with the same weights gives the same
counts and confidences for every image. Frames per second (`box_level.py cost`) depend on
the hardware and on what else runs on the machine. Measure them in a dedicated job with
one GPU and one CPU core (see `training/slurm/` for a template); in a shared interactive
session the values are markedly lower.

The predictions on the external test set are included in `results/mcconachie/`, so the
analyses of those images can be reproduced without running any model:

```bash
export FHB_RESULTS=$PWD/results/mcconachie
python figures/plot_mcconachie_3seeds.py
```

This reproduces the published values for RF-DETR Large on the external test set
(r = 0.907, RMSE = 0.137, main spike detected in 97.8% of the images). The columns of
these files are described in `results/mcconachie/README.md`.

## Counting pipeline

`counting/count_spikelets.py` implements Section 2.5 of the manuscript and is applied
identically to all 17 models:

1. Keep detections with a confidence of at least 0.5. Ultralytics models additionally use
   their built-in non-maximum suppression at IoU 0.5 and run at 704 x 704 pixels.
2. Among the detected main spikes, select the one whose centre is closest to the centre of
   the image.
3. Keep the spikelet detections whose box centre lies inside that main-spike box.
4. Remove overlapping spikelet boxes by greedy non-maximum suppression at IoU 0.7, keeping
   the box with the higher confidence. This is applied to every model, because DETR-type
   models do not otherwise apply non-maximum suppression.
5. severity = infected spikelets / total spikelets on the main spike.

## Data

The images and annotations are not in this repository.

* The training, validation and USDA test images, their annotations (including the
  polygon version of the validation labels), and the on-site manual ratings are
  available from the corresponding author on reasonable request.
* The trained model weights are available from the corresponding author on reasonable
  request.
* The external test images are published by McConachie et al. (2024) and are available
  from Dryad: <https://doi.org/10.5061/dryad.tht76hf6g>.

## Licence

This repository is released under the GNU Affero General Public License v3.0, because it
builds on Ultralytics, which is AGPL-3.0. The rfdetr library is Apache-2.0.

## Citation

Zhou, J., et al. Choosing an off-the-shelf detector for spikelet-level Fusarium head
blight severity in wheat. (submitted)
