# Methodology

No experiment has been run. This file describes what the code in `src/` does and what the protocol (`docs/experimental_protocol.md`) fixes. Numbers from synthetic test data are not results.

## 1. Biomass conversion

For each record (species, size class L in cm, count N) of a Method 1 transect:

    W = a * L^b                 W in g, L in cm (total length assumed)
    biomass_kg = N * W / 1000
    biomass_kg_ha = sum(biomass_kg over the transect) / 500 m2 * 10,000 m2/ha

`a` and `b` come from the FishBase `estimate` table (snapshot v25.04). Species without a pair take the genus median. Records with no genus match are excluded. The source's own biomass column implies a length of 1.0 to 1.2 times the size-class label depending on class; the recomputed column uses 1.0 (`docs/data_card.md`, section 5). Code: `src/surveys/lengthweight.py`, `src/surveys/load.py`. A transect has two 50 m x 5 m blocks (`configs/sites.yaml`). Transects of one site and date are averaged; `load_sites(level="site")` averages over dates.

## 2. Covariates

Defined in `docs/data_card.md`, section 2. They are long-term site descriptors sampled from bulk grids (`scripts/download_grids.py`, `src/covariates/grids.py`): MODIS monthly SST and chlorophyll-a at 0.125 degrees (every 5th month, 46 composites each, 2003 to 2021 and 2003 to 2022; a site on a masked cell takes the nearest valid cell within 30 km), GEBCO_2020 depth and rugosity at 0.025 degrees, distance to coast, WorldPop population and a gravity term, and Sentinel-2 summaries in a 1 km box for 34 sites. They are not matched to survey dates. The SST and chlorophyll-a windows (2003 to 2021 and 2003 to 2022) include dates after surveys made from 2008 onward, so the protocol rule "no covariate window ends after the survey date" is not met. This is recorded as a deviation in the protocol and in `docs/limitations.md`. Missing values are imputed with the training-fold median inside the model pipelines (`SimpleImputer`) or handled natively (`hgb`). `build_table` drops covariate columns with less than 70 % site coverage and constant columns. On the current table 10 covariates remain (the Sentinel-2 columns cover 34 of 1,376 sites and are dropped), with 4 missing values in total (`results/model/design_summary.json`).

## 3. Response

y = ln(biomass_kg_ha + offset), with offset 0. The site table has no zero values (minimum 4.6 kg/ha), so the offset is 0 and `build_table` raises if any value is not positive.

## 4. Models

All models are fitted on y (`src/model/models.py`, settings in `configs/model.yaml`).

| ID in code | Model |
|---|---|
| `glm_lognormal` | median imputation, standardisation, ridge regression (alpha 1.0) |
| `glm_gamma` | Gamma GLM with log link on biomass; prediction is the log of the mean |
| `spline_glm` | cubic spline basis per covariate (5 knots) plus ridge; additive model used in place of a GAM |
| `hgb` | scikit-learn histogram gradient boosting, 300 iterations, depth 4, learning rate 0.05 |
| `rf` | random forest, 500 trees, minimum leaf 3, max_features 0.5 |

`glm_lognormal` predicts the mean of y (the median of biomass); `glm_gamma` predicts the log of the mean biomass. Their log-scale errors differ in bias by construction.

## 5. Cross-validation

Code: `src/model/cv.py`.

- `random`: shuffled 5-fold over sites.
- `spatial_block`: square blocks of `cv.block_km` (100 km, provisional) on an equirectangular projection (the latitude of each site is used for the longitude scale); on the current table this gives 180 blocks with 1 to 44 sites (median 5) and 23 blocks with one site (with the default fixed block size); whole blocks are assigned to folds, balancing site counts greedily; an optional buffer removes training sites near test sites (`buffer_km`, 0 by default).
- `leave_region_out`: one fold per region label; without labels, 4 latitude quartiles of all sites. This is not a Red Sea holdout: Australia has 1,022 of 1,376 sites, so most folds are Australian. The Red Sea holdout (fit on the 1,347 sites outside the box 12 to 30 degrees N, 32 to 44 degrees E, predict the 29 sites inside it) is a separate option, `--red-sea-holdout` in `scripts/fit_models.py`, written to `red_sea_holdout.csv`. Its intervals come from a block bootstrap (below).

Seeds 0, 1, 2 (`cv.seeds`). Metrics are pooled out-of-fold RMSE, MAE and R2 on y. R2 uses the mean of the test targets; the protocol wording (training-fold mean) is amended in the deviation log.

The block side is 100 km by default, a placeholder. `cv.block_size_from: variogram_response` or `variogram_residual` sets it from the range of a spherical variogram model fitted by weighted least squares to the binned semivariance (`src/model/variogram.py`, `src/model/blocks.py`; lags up to `cv.variogram.max_km`, side = `cv.variogram.factor` x range, limited to 10 to 1,000 km; if the fit does not give a range below the largest lag, 100 km is kept with a warning). Residuals are those of an in-sample ridge regression on the covariates. The range has not been measured on the survey data.

**Metric intervals.** `bootstrap.n_boot` (1,000) block-bootstrap replicates resample whole spatial blocks with replacement and give 95 % percentile intervals of pooled RMSE, MAE and R2 (`src/model/bootstrap.py`; columns `rmse_lo`, `rmse_hi` and so on in `cv.csv`). The intervals describe the sampling of sites, not the variability of model fitting, and are unreliable with few blocks. In the Red Sea holdout the blocks are formed from the 29 test sites only.

## 6. Prediction intervals

Code: `src/model/intervals.py`. Nominal level 80 % (`alpha` 0.2).

- Split conformal: a random forest is fitted on part of the training data, and the calibration residuals (|y - prediction|) of a held-out part set a finite-sample corrected quantile. The calibration part can be whole spatial blocks (`calib_frac` 0.25).
- Quantile boosting: three `hgb` models at alpha/2, 0.5 and 1 - alpha/2.

Metrics: coverage and mean width on y, pooled over out-of-fold sites, under random and spatial-block folds. Intervals are marginal, not conditional on location.

## 7. Importance

Permutation importance of `rf` on held-out spatial folds, as the RMSE increase in ln-units (10 repeats). Correlated covariates share importance. Grouped importance and drop-group refits are planned and not implemented.

## 8. Upscaling grid

Code: `src/model/grid.py`, `scripts/make_prediction_grid.py`. Cells of 0.0125 degrees (about 1.4 km) with depth 0.5 to 30 m and within 40 km of the Saudi Arabian coast (Natural Earth admin-0, SAU), excluding cells nearer to another country. This depth rule is a proxy for reef habitat and includes sand and seagrass. A reef extent layer can be passed with `--reef-polygons`; none has been obtained. The grid has 14,118 cells (`data/derived/saudi_red_sea_grid_extent.csv.gz`, `figures/saudi_prediction_grid_extent.png`), built from GEBCO_2020 downloaded for the Red Sea (2.8 MB). Covariates for the grid cells are not built yet.

Each cell gets the `rf` prediction, the conformal interval, `pred_median_kg_ha` (exp of the prediction, a median) and `extrapolation_fraction`, the share of covariates outside the training range. Totals over cells need a bias correction that is not implemented, so no total biomass is computed.

## 9. Area of applicability

Code: `src/model/aoa.py`. The method follows Meyer and Pebesma (2021, Methods in Ecology and Evolution 12, 1620 to 1633, doi:10.1111/2041-210X.13650).

1. Covariates are standardised with the training mean and standard deviation and multiplied by weights. The weights are the permutation importance (RMSE increase, negative values set to 0) scaled to sum to the number of covariates.
2. The dissimilarity index (DI) of a location is the Euclidean distance to the nearest training site divided by the mean pairwise distance between training sites.
3. The DI of each training site is computed against the nearest training site in a different spatial-block cross-validation fold, so the threshold reflects distances over which the model was validated.
4. The threshold is the upper whisker of the training DI values (largest value not above Q3 + 1.5 x IQR). A location with DI above the threshold is outside the area of applicability.

`fit_and_predict_grid` adds `dissimilarity_index` and `inside_aoa` to the prediction table; `scripts/fit_models.py --grid` computes both and prints the share inside. A cell with a missing covariate has no DI and is reported as outside. `extrapolation_fraction` (univariate range check) is kept as a coarser second column. The weights come from the importance of the random forest and are applied to every model. Importance is not recomputed for other models.

## 10. Video baseline

Code: `src/video`, `configs/video.yaml`. Faster R-CNN ResNet-50 FPN v2 initialised from COCO weights, box head for one class (fish), fine-tuned on the Brackish training split (planned: 10 epochs, batch size 4, SGD lr 0.005, cosine schedule, mixed precision). Evaluation: mAP at IoU 0.5 (torchmetrics) and per-image count error, with detections at score 0.5 and non-maximum suppression at IoU 0.5. The detector does not provide inputs to the biomass models.

## 11. Productivity extension (planned, not implemented)

See `docs/experimental_protocol.md`, Section 14.
