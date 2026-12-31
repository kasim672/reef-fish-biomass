# Model card

Status (2026-12-28): the biomass models were fitted and cross-validated on the survey table; performance figures are in the README (Section 7) and `results/summary_models/`. Spatial-CV skill is low (best R2 0.134). The detector baseline was trained and scored once on the test split (README Section 7.4, `results/summary_detector/`). This card describes intended use and known limits.

## Statistical models

| ID | Implementation | Input | Output | Parameters set in |
|---|---|---|---|---|
| `glm_lognormal` | scikit-learn `Ridge` after median imputation and standardisation | covariate table | ln biomass_kg_ha | `configs/model.yaml` |
| `glm_gamma` | `GammaRegressor`, log link, fitted on biomass | covariate table | ln of mean biomass | same |
| `spline_glm` | `SplineTransformer` (5 knots, cubic) plus `Ridge` | covariate table | ln biomass_kg_ha | same |
| `hgb` | `HistGradientBoostingRegressor` | covariate table, missing values allowed | ln biomass_kg_ha | same |
| `rf` | `RandomForestRegressor`, 500 trees | covariate table | ln biomass_kg_ha | same |

Intervals: split conformal around `rf` and quantile `hgb` (nominal 80 %). Training data: the site table (`data/derived/sites.csv`) joined to the covariate table: 1,376 sites with 10 covariates after the coverage rule (`results/model/design_summary.json`); one row per site is used by `load_sites(level="site")`.

All models run on CPU. The synthetic test run (300 sites, 4 covariates, 5 models, 3 CV schemes, 3 seeds, intervals and importance) took 2 min 33 s wall time and 261 MB peak memory. That figure measures run time only.

## Intended use

Comparing covariate sets and model families for predicting site-level reef fish biomass, measuring the gap between random and spatial cross-validation, and producing a prediction grid with intervals and flags for extrapolation, for research on survey-based biomass upscaling.

## Out-of-scope use

- Estimates of stock status, sustainable yield or fishing pressure.
- Total biomass of any area (no back-transformation bias correction exists).
- Productivity (planned only; see `docs/experimental_protocol.md`, Section 14).
- Prediction outside shallow tropical reefs, or for survey methods other than visual transects.
- Commercial use of derived biomass values (FishBase parameters are CC BY-NC 4.0).

## Factors that may affect performance

Training sites are 74 % Australian (1,022 of 1,376), and only 29 are in the Red Sea. Models may transfer poorly to Red Sea conditions (higher SST, low chlorophyll-a, different fish assemblages). Coordinates are rounded to 0.01 degrees. Covariates are climatologies, not survey-year values. Permutation importance is shared among correlated covariates.

## Uncertainty

Conformal intervals give average coverage over sites under exchangeability of the calibration set. Under spatial shift this need not hold. Coverage is measured by `intervals.csv` under spatial folds, and the grid intervals should be read only after that measurement. Intervals are not conditional on location.

## Detector

| Item | Value |
|---|---|
| Architecture | torchvision `fasterrcnn_resnet50_fpn_v2`, box head replaced for 2 classes (background, fish) |
| Initial weights | COCO weights (BSD-3-Clause per torchvision), `data/raw/weights/` |
| Data | Brackish detection dataset, mirror `moondream/brackish_underwater`, CC BY 4.0 per the mirror card (`docs/data_card.md`, section 6; the supplied splits share video sequences, so a sequence-level split is used) |
| Input | RGB image, resized to shorter side 640 px and longer side at most 1138 px |
| Output | boxes, scores, labels; fish count per image after non-maximum suppression at IoU 0.5 and score 0.5 |
| Training | 10 epochs, batch size 4, SGD lr 0.005 with cosine schedule, mixed precision, 3 trainable backbone stages (`configs/video.yaml`); run on 2026-12-28 and 2026-12-29 on an RTX 4060 8 GB, 2.9 h of logged training, resumed twice from checkpoints |
| Parameters | 43.3 M |
| Selected checkpoint | round 4 of 10, validation mAP@0.5 0.757 (1,243 images, 8 sequences) |
| Test result (scored once) | mAP@0.5 0.495; count MAE 0.628, RMSE 1.662, bias -0.469 fish per image (1,258 images, 8 sequences) |
| Metrics | mAP at IoU 0.5 (torchmetrics) and count MAE, RMSE and bias per image |
| Measured throughput (RTX 4060, random tensors, 720 x 1280, batch 4, mixed precision) | inference 23.2 images/s, 1.39 GB peak memory; training 9.63 images/s, 4.28 GB peak memory (`results/benchmarks/detector_throughput.json`, 10 inference and 14 training steps, random initial weights) |

Detection scores are in README Section 7.4; they come from one training seed. Intended use is a counting baseline for fixed-camera underwater video. The training domain is turbid temperate water with a fixed camera, and no coral reef video is involved, so reef counts are out of scope. The detector does not feed the biomass models. Counting per image is not MaxN per clip unless frames are grouped; `max_count_per_clip` supports the latter.

## Ethical and data considerations

The data are volunteer visual surveys under CC BY 4.0. Coordinates are rounded to 0.01 degrees as supplied by the source.
