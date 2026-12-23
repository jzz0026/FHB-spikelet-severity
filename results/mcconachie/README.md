# Per-image predictions on the external test set

One file per model and seed, `<model>_McC.csv`, for all 17 models and the three
training runs (seeds 0, 1 and 2). The images are the 2,576 single-head images of
McConachie et al. (2024), which are publicly available from Dryad
(https://doi.org/10.5061/dryad.tht76hf6g). They were not used in training.

These files are the input of `figures/plot_mcconachie_3seeds.py`,
`figures/plot_consistency_across_DAI.py`, `evaluation/count_error_decomposition.py`,
`evaluation/mcc_rmse_on_shared_images.py` and `evaluation/yolo_size_pairs.py`, so the
statistics and figures of the manuscript can be reproduced without re-running the models.

## Columns

| Column | Meaning |
|---|---|
| `Model` | model key, as in `config.MODEL_LIST` |
| `Seed` | training run (0, 1 or 2) |
| `Image_Filename` | file name in the Dryad archive |
| `Sample_Key` | file name without the extension |
| `DAI` | days after inoculation (7, 10 or 14), parsed from the file name |
| `GT_Ratio` | observed infected spikelet ratio, from `Final_Single_Head_Data.csv` |
| `Predicted_Total_Spikelets` | spikelets counted on the main spike |
| `Predicted_Healthy_Spikelets` | of these, classified as healthy |
| `Predicted_Infected_Spikelets` | of these, classified as infected |
| `Predicted_Ratio` | infected / total |
| `Main_Spike_Count` | main spikes detected in the image, before the central one is selected |
| `Main_Spike_Confidence` | confidence of the selected main spike |
| `Mean_Confidence` | mean confidence of the retained spikelets |
| `Status` | `success`, or `no_main_spike` when no main spike was detected |
| `Predicted_NDSU_Category` | nearest class of the NDSU visual scale (0-100%) |

Rows with `Status` other than `success` have empty count columns and are excluded from
all metrics, which is why the number of images differs between models.
