# FCFM — code, trained weights, data and results

This package accompanies the manuscript

> **Landsat–MODIS flood mapping at 30 m using change-guided temporal fusion and height-constrained connectivity completion**
> Qu Jianhua, Yan Junjie, Qin Pin — manuscript in preparation (2026); the reference will be added here when the article is published.

FCFM (Fusion–Connectivity Flood Mapping) produces a 30 m water map for a target date from a
reference Landsat image, a reference and a target MODIS observation, and elevation data.
It has two stages:

1. **CT-FM** (Change-guided Temporal Fusion Model) corrects the reflectance predicted by a base
   spatiotemporal fusion model (STARFM → configuration **S**, FSDAF → configuration **F**) with
   a bounded correction driven by the MODIS reflectance change, and water is classified from the
   corrected reflectance (MNDWI > 0 outside predicted cloud).
2. **HCC** (Height-Constrained Connectivity completion) adds water pixels that the direct
   classification missed, using local elevation, slope and water connectivity.

Version 1.0 — 4 December 2026. Contact: Yan Junjie (yanjj@cma.gov.cn).

---

## 1. What is in the package

The package is distributed as four archives. Extract them into the same directory; each contains
the top-level folder `FCFM_release_v1.0/`.

| Archive | Content | Size |
|---|---|---|
| `FCFM_v1.0_part1_code_weights_results.zip` | code, trained weights, water maps, labels and masks, tables | about 8 MB |
| `FCFM_v1.0_part2_case_inputs.zip` | model inputs and evaluation data of the 27 inputs | about 2.1 GB |
| `FCFM_v1.0_part3_reflectance.zip` | fused six-band reflectance (CT-FM and comparison methods) of the nine labeled inputs | about 1.1 GB |
| `FCFM_v1.0_part4_training_samples.zip` | training and validation samples of CT-FM | about 0.3 GB |

Part 1 is the content of the GitHub repository https://github.com/qu10000/FCFM, whose root
corresponds to the folder `FCFM_release_v1.0/`. Parts 2–4 are attached to the release of that
repository: https://github.com/qu10000/FCFM/releases/tag/FCFM. To run the model from a clone of
the repository, extract parts 2–4 and copy their `data/` and `results/` folders into the clone.
`MANIFEST_sha256.csv` lists the SHA-256 checksum of each archive and of every file.

Part 1 alone is enough to inspect the code and to recompute the water-map accuracy of FCFM and
of the comparison methods whose water maps are included. Part 2 is needed to run the model
(`predict.py`, `verify.py`), parts 2 and 3 to recompute the reflectance error (RMSE6), and part 4
to retrain the model.

```
FCFM_release_v1.0/
├── code/                       part 1
│   ├── fcfm/                   model.py (CT-FM), cloud.py (cloud rule, water classification),
│   │                           hcc.py (connectivity completion), metrics.py, io.py
│   ├── predict.py              inference: CT-FM → cloud and water classification → HCC
│   ├── evaluate.py             accuracy assessment against the Landsat labels
│   ├── train.py                training of the four checkpoints
│   └── verify.py               checks that the code reproduces the archived products
├── weights/                    part 1   four checkpoints, weights.json, training histories
├── data/
│   ├── cases.csv               part 1   registry of the 27 inputs
│   ├── cases/<case_id>/        part 2   inputs.npz, terrain.npz, base_starfm.npy, base_fsdaf.npy,
│   │                                    grid.json, label.npz (labeled inputs only)
│   └── training/               part 4   train_*.npz, validation_*.npz, date_pairs.csv
└── results/
    ├── fcfm/<case_id>/         part 1   CT-S_states.tif, CT-F_states.tif (all 27 inputs)
    │                           part 3   CT-S_reflectance.npy, CT-F_reflectance.npy (nine labeled inputs)
    ├── comparison/<case_id>/   part 1   <method>_water.tif      part 3   <method>_reflectance.npy
    ├── labels/                 part 1   <case_id>_label.tif (nine labeled inputs)
    └── tables/                 part 1   CSV files behind Tables 2 and 4–11 and the numbers in the text
```

## 2. Quick start

Python 3.10 or later with `numpy`, `scipy`, `torch` (CPU version is sufficient) and `rasterio`:

```
pip install -r requirements.txt
cd FCFM_release_v1.0/code
python verify.py            # recompute all 27 inputs and compare with the archived products
python predict.py           # write reflectance and water maps to ../output/predict
python evaluate.py          # score the archived water maps -> ../output/scores.csv
python evaluate.py --pred ../output/predict --out ../output/my_scores.csv
python train.py             # retrain the four checkpoints -> ../output/weights
```

On two CPU cores, `predict.py` takes about three minutes for all 27 inputs and `train.py` takes
less than ten seconds per checkpoint. No GPU is needed; the network has 4,903 parameters.

## 3. Inputs (`data/`)

### 3.1 The 27 inputs

`data/cases.csv` lists every input with its MODIS product and dates, reference dates, label date,
grid and number of valid label pixels. Nine inputs have a Landsat label:

| `case_id` | Experiment | Target MODIS input | Landsat label | Valid label pixels | Paper |
|---|---|---|---|---|---|
| `poyang_composite_2020-08-05` | flood period (main) | 8-day composite, 4–11 Aug 2020 | 5 Aug 2020 | 474,782 | Tables 4, 5, 8, 11; Figs. 3–5 |
| `poyang_composite_2020-04-15` | stable period | 8-day composite, 14–21 Apr 2020 | 15 Apr 2020 | 479,532 | Table 6; Fig. 6 |
| `poyang_composite_2020-08-21` | long time series | 8-day composite, 20–27 Aug 2020 | 21 Aug 2020 | 479,532 | Table 7; Fig. 7 |
| `poyang_composite_2020-09-06` | long time series | 8-day composite, 5–12 Sep 2020 | 6 Sep 2020 | 479,484 | Table 7; Fig. 7 |
| `poyang_composite_2020-10-08` | long time series | 8-day composite, 7–14 Oct 2020 | 8 Oct 2020 | 476,244 | Table 7; Fig. 7 |
| `poyang_daily_2020-08-02` | daily input | daily, 2 Aug 2020 | 5 Aug 2020 | 474,782 | Table 8; Fig. 8 |
| `poyang_daily_Terra_2020-08-06` | daily input | daily, 6 Aug 2020 | 5 Aug 2020 | 474,782 | Table 8; Fig. 9 |
| `brazil_porto_alegre_composite_2024-05-08` | cross-basin | 8-day composite, 8–15 May 2024 | 8 May 2024 | 1,696,341 | Table 9; Fig. 10 |
| `sudan_khartoum_2020_composite_2020-09-02` | cross-basin | 8-day composite, 28 Aug–4 Sep 2020 | 2 Sep 2020 | 3,554,475 | Table 10; Fig. 11 |

The other 18 inputs (`poyang_series_2020-05-16` … `poyang_series_2020-10-31`, named after the
first day of the 8-day window) are the unlabeled windows of the long time series (Fig. 7).
Together with the four labeled Poyang composites of 4 August, 20 August, 5 September and
7 October they form the 22 windows of that experiment.

### 3.2 Files of one case (`data/cases/<case_id>/`)

All arrays are on the 30 m output grid of the study area (`grid.json`: CRS, affine transform,
shape). Six-band arrays have the band order **blue, green, red, NIR, SWIR1, SWIR2** and hold
surface reflectance as unitless `float32` values (nominally 0–1).

| File | Array | Shape, type | Meaning |
|---|---|---|---|
| `inputs.npz` | `roi` | (H, W) bool | study-area mask |
| | `reference_landsat` | (6, H, W) float32 | reference-date Landsat Collection 2 Level-2 surface reflectance |
| | `reference_modis` | (6, H, W) float32 | reference-date MODIS reflectance resampled to the 30 m grid, after the linear calibration described below |
| | `target_modis` | (6, H, W) float32 | target-date MODIS reflectance, same processing |
| | `qa_cloud` | (H, W) bool | cloud flag of the target MODIS observation (from the MODIS quality layer) on the 30 m grid |
| `terrain.npz` | `dem` | (H, W) float32 | elevation in metres, Copernicus GLO-30 registered to the 30 m grid |
| | `slope` | (H, W) float32 | terrain slope in degrees |
| `base_starfm.npy` | | (6, H, W) float32 | target-date reflectance predicted by STARFM (base of configuration S) |
| `base_fsdaf.npy` | | (6, H, W) float32 | target-date reflectance predicted by FSDAF (base of configuration F) |
| `label.npz` | `target_landsat` | (6, H, W) float32 | target-date Landsat reflectance (evaluation only) |
| | `valid` | (H, W) bool | evaluation mask: valid target Landsat observation inside the study area; for the label of 5 August 2020 it also excludes the visually identified cloud-shadow area (1,300 pixels) |
| | `reference_valid` | (H, W) bool | valid observation in the reference Landsat image |

**MODIS calibration.** `reference_modis` and `target_modis` are the arrays that were fed to the
models. Before use, each MODIS band was linearly adjusted to the reference Landsat image
(`value = slope × MODIS reflectance + offset`). The six slope–offset pairs were fitted once per
reference date between the reference MODIS observation and the reference Landsat image and were
applied to both MODIS observations; target-date Landsat data were not involved. The coefficients
of every case are recorded in `grid.json` (`modis_calibration`).

**Label definition.** Label water is `MNDWI > 0` in `target_landsat`
(MNDWI = (green − SWIR1) / (green + SWIR1)). The target Landsat image is never read by
`predict.py`.

### 3.3 Training samples (`data/training/`)

`train_starfm.npz` and `train_fsdaf.npz` each hold 288,000 pixel samples drawn from nine
Landsat–MODIS date pairs of 2017–2018 at Poyang Lake; `validation_*.npz` hold 72,000 samples
from three date pairs of 2019 (`date_pairs.csv`). The two configurations share the sampling
positions and differ only in the base fusion result.

| Array | Shape | Meaning |
|---|---|---|
| `features` | (N, 73) | input features (layout documented in `code/fcfm/model.py`) |
| `identity` | (N, 73) | features of the same pixel with target MODIS = reference MODIS and base = reference Landsat (identity samples) |
| `truth` | (N, 6) | target-date Landsat reflectance |
| `reference_truth` | (N, 6) | reference-date Landsat reflectance |
| `classes` | (N,) | 0 stable land, 1 land to water, 2 water to land, 3 stable water |
| `boundary` | (N,) | pixel within two pixels of the label water boundary |
| `case` | (N,) | index of the date pair (validation files only) |

## 4. Weights (`weights/`)

`CT-S_seed17.pt`, `CT-S_seed31.pt` (STARFM base) and `CT-F_seed17.pt`, `CT-F_seed31.pt` (FSDAF
base) are the four checkpoints used for every result in the paper. Each is a PyTorch dictionary
with the network parameters (`state_dict`), the feature normalisation (`mean`, `std`) and the
training record (`seed`, `step`, `water_weight`, `validation`). At inference the reflectance
predicted by the two seeds of a configuration is averaged. `weights.json` lists the selected
training step and the SHA-256 checksum of each file; `training_history/` holds the validation
record of each run (one entry every 200 steps).

## 5. Results (`results/`)

### 5.1 FCFM products — `results/fcfm/<case_id>/`

`CT-S_states.tif` and `CT-F_states.tif` are `uint8` GeoTIFFs (1 = true, 0 = false,
255 = outside the study area). Bands are identified by their description:

| Band | Meaning |
|---|---|
| `roi` | study area |
| `direct` | water map of **CT-FM (S)** / **CT-FM (F)**: direct classification of the fused reflectance |
| `cloud` | cloud identified from the fused reflectance |
| `final` | water map of **FCFM (S)** / **FCFM (F)**: after HCC |
| `added` | pixels added by HCC (`final` and not `direct`) |
| `lake_extra` | pixels added by the last HCC step (open-lake rule) |
| `evaluation`, `truth` | labeled inputs only: evaluation mask and label water |

`CT-S_reflectance.npy` / `CT-F_reflectance.npy` (part 3, nine labeled inputs) are the fused
six-band reflectance of CT-FM. HCC does not change the reflectance, so CT-FM and FCFM of the
same configuration share it. For the 18 unlabeled windows the reflectance can be regenerated
with `predict.py`.

### 5.2 Labels and masks — `results/labels/<case_id>_label.tif`

Bands: `label_water` (target Landsat MNDWI > 0), `valid` (evaluation mask), `reference_water`
(reference Landsat MNDWI > 0), `reference_valid`. Newly inundated pixels are those with
`valid`, `reference_valid`, not `reference_water`, and `label_water`.

### 5.3 Comparison methods — `results/comparison/<case_id>/`

`<method>_water.tif` (bands `water`, `cloud`) is the water map obtained with the same cloud rule
and MNDWI threshold as in the paper; `<method>_reflectance.npy` (part 3) is the fused reflectance.

| Key | Method in the paper | Provided for |
|---|---|---|
| `STARFM`, `FSDAF` | STARFM, FSDAF | nine labeled inputs (the reflectance is `data/cases/<case_id>/base_*.npy`, clipped to 0–1.2 before scoring) |
| `FSDAF2` | FSDAF 2.0* (local re-implementation) | nine labeled inputs |
| `STFDiff` | STFDiff | nine labeled inputs |
| `EDCSTFN` | EDCSTFN | nine labeled inputs |
| `FitFC` | Fit-FC (MNDWI threshold −0.175) | main experiment only |

The predictions of **SwinSTFM** for all inputs and of **Fit-FC** for the other eight inputs were
not archived as rasters; for these, only the scores are given (`results/tables/scores_all_methods.csv`,
column `provenance`).

### 5.4 Tables — `results/tables/`

| File | Supports |
|---|---|
| `scores_all_methods.csv` | every accuracy value of the nine labeled inputs: 4 FCFM products and 7 comparison methods; confusion counts, IoU, precision, recall, F1, RMSE6, newly-inundated metrics, HCC additions |
| `scores_recomputable.csv` | the subset of the above that `evaluate.py` recomputes from the rasters in this package (82 rows) |
| `table02_training_and_validation.csv` | Table 2 |
| `table04_flood_period_direct_classification.csv`, `table05_flood_period_errors.csv` | Tables 4 and 5 |
| `table06_stable_period.csv` | Table 6 |
| `table07_long_time_series_iou.csv` | Table 7 |
| `table08_daily_inputs_iou.csv` | Table 8 |
| `table09_brazil.csv`, `table10_sudan.csv` | Tables 9 and 10 |
| `table11_summary.csv`, `nine_inputs_iou_matrix.csv` | Table 11 and the per-input comparison behind it |
| `zero_threshold_iou_fitfc_swinstfm.csv` | comparison with the MNDWI threshold set to 0 for all methods (Section 5.6) |
| `hcc_pixel_counts_27_inputs.csv` | water pixels after each HCC stage for all 27 inputs |
| `sudan_modis_direct_and_mixed_pixel_analysis.json` | direct MODIS classification and the water-fraction groups of the Sudan case (Section 5.5.2) |

Values are stored unrounded. Column names: `new_n` number of newly inundated label pixels,
`new_hit` those mapped as water, `new_recall` = `new_hit`/`new_n`, `stable_land_fp` stable-land
pixels mapped as water, `new_iou` = `new_hit`/(`new_n` + `stable_land_fp`);
`hcc_added_correct` / `hcc_added_incorrect` / `hcc_added_unlabeled` pixels added by HCC whose
label is water / land / not valid.

### 5.5 Data behind the figures

| Figure | Data |
|---|---|
| 1 | `data/cases.csv`, `grid.json`, `label.npz` (`target_landsat`) of the three study areas |
| 3, 4 | `data/cases/poyang_composite_2020-08-05/`, `results/fcfm/…`, `results/comparison/…`, `results/labels/…` of the same case |
| 5 | bands `added`, `direct` of `results/fcfm/poyang_composite_2020-08-05/*_states.tif` with the label raster |
| 6 | case `poyang_composite_2020-04-15` |
| 7 | the 22 Poyang composite cases (`poyang_series_*`, `poyang_composite_2020-08-05/-08-21/-09-06/-10-08`) |
| 8, 9 | cases `poyang_daily_2020-08-02`, `poyang_daily_Terra_2020-08-06` |
| 10, 11 | cases `brazil_porto_alegre_composite_2024-05-08`, `sudan_khartoum_2020_composite_2020-09-02` |

Figure 2 is a workflow diagram.

## 6. Reproducibility

The code in `code/` is a self-contained, cleaned version of the scripts used for the paper. It
was checked against the archived products on a different platform (Linux, Python 3.10,
NumPy 2.2, SciPy 1.15, PyTorch 2.9.1 CPU, rasterio 1.4; the paper results were produced on
Windows with Python 3.12, NumPy 2.3, SciPy 1.16, PyTorch 2.9.1 CPU):

* **Inference.** For all 27 inputs and both configurations, every mask (direct water, cloud,
  final water, HCC additions) is identical to the archived product, and the fused reflectance
  differs by at most 4 × 10⁻⁷ (single-precision rounding).
* **Scores.** `evaluate.py` reproduces the archived confusion counts, RMSE6, newly-inundated
  metrics and HCC additions exactly (82 rows), and the CSV tables agree with all values of
  Tables 2 and 4–11 of the manuscript at the printed precision.
* **Training.** Retraining with `train.py` selects the same step as the published checkpoint in
  all four runs (1400 and 200 for S; 400 and 200 for F). Across platforms the validation score
  agrees within 2 × 10⁻⁴ and the parameters within about 2 × 10⁻³; bit-identical parameters are
  not expected on a different platform.

Run `python verify.py` to repeat the first two checks.

**Not included**

* The preprocessing from the original Landsat, MODIS and DEM products to the aligned arrays
  (reprojection and resampling, MODIS calibration, quality screening, slope computation).
* The implementations of the base fusion models (STARFM, FSDAF) and of the other comparison
  methods; their predictions are provided instead. To apply FCFM to a new scene, a STARFM or
  FSDAF prediction for the target date has to be supplied as `base_*.npy` (parameters in
  Section 3.1 of the paper).
* The native-grid analysis of the Sudan case (only its results are given, Section 5.4).

## 7. Data sources and terms of use

* Landsat 8 Collection 2 Level-2 surface reflectance: U.S. Geological Survey; public domain.
* MODIS MOD09A1 and MOD09GA surface reflectance: NASA; no restrictions on reuse.
* Copernicus DEM GLO-30: © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018,
  provided under COPERNICUS by the European Union and ESA; all rights reserved. The `dem` and
  `slope` arrays are derived from it.

**Licence of this package.** The code is released under the MIT License; the weights, data and
results are released under CC BY 4.0 (see `LICENSE.txt`).

## 8. How to cite

Qu, J., Yan, J., Qin, P., 2026. Landsat–MODIS flood mapping at 30 m using change-guided temporal
fusion and height-constrained connectivity completion. Manuscript in preparation.

The reference of the article will be added here when it is available.
