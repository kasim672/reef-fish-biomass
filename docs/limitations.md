# Scope of the results

Results exist for the biomass models and the detector baseline (README Section 7). The limits below concern the data, the design, the code and, where noted, the results.

## Data

1. **Survey coverage.** 1,376 sites, of which 1,022 are in Australia. The Red Sea box holds 29 sites (30 site-date rows) from 2011, 2014, 2022 and 2025. Fold sizes in spatial cross-validation of the Red Sea alone would be about 6 sites.
2. **Covariate resolution.** SST and chlorophyll-a are sampled at 0.125 degrees from 46 monthly composites each (every 5th month), GEBCO at 0.025 degrees. Sites on masked cells take the nearest valid cell (median 5.4 km for SST, 6.1 km for chlorophyll-a, at most 22.9 km). Sentinel-2 summaries exist for 34 sites only and are not used by the models. Agreement with the earlier per-point extraction at 197 sites is high for SST (Spearman 0.96 to 0.99) and lower for GEBCO depth (0.60).
3. **Covariate timing.** SST (to 2021-10) and chlorophyll-a (to 2022-03) are climatologies, not matched to survey dates, and surveys run to 2026.
4. **Coordinates and depth.** Coordinates are rounded to 0.01 degrees (about 1 km). A site and its covariate cell can differ in habitat. GEBCO depth is negative at 180 sites (8 in the Red Sea) because the 0.025 degree cell is land; the survey depth in `sites.csv` is the better measure but is not a model input, because the models read only the covariate table. The only depth predictor is therefore the coarse GEBCO value.
5. **Biomass conversion.** Length-weight parameters are species-level, or genus medians. The length type is assumed to be total length. The recomputed biomass is on average 0.79 times the value supplied by the source because the source weights imply lengths of 1.0 to 1.2 times the size-class label (`docs/data_card.md`, section 5); why the source does this is unverified. Absolute kg/ha values depend on this convention.
6. **Method.** Visual census by volunteer divers: observer size estimation, avoidance of large and wary fish, cryptic species missed. Maximum site-date value is 71,427 kg/ha (schools).
7. **Licence.** FishBase parameters are CC BY-NC 4.0, so derived biomass is for non-commercial use.
8. **Population covariates** use country files, so cells in neighbouring countries are not counted; Red Sea sites near borders are affected.

## Design

1. **Spatial CV measures transfer to similar clustered sites,** not map accuracy at random reef locations (Wadoux et al. 2021, `Wadoux2021_spatial`). Clustered surveys can make block CV pessimistic or optimistic depending on the target.
2. **Block size is a placeholder** (100 km) until the variogram range is measured (`cv.block_size_from`). On the current table 23 of 180 blocks hold one site and block sizes range from 1 to 44 sites.
3. **Hyperparameters are fixed** across folds and seeds. Model differences below the noise of the fold splits are not interpretable.
4. **Area of applicability** (dissimilarity index, `docs/methodology.md` section 9) was applied to the grid with the model trained on all sites: 12.5 % of 14,118 cells are outside (threshold 0.221). Its threshold depends on the cross-validation folds and on importance weights from one model, and it measures dissimilarity of covariates, not prediction error.
5. **Importance** is split among correlated covariates and is not causal. Group importance (grouped permutation, drop-group, single-group) is implemented for `rf` only. The human-pressure group (distance to coast and two population terms) is correlated with depth and coast position, so a drop-group result for it can mix pressure with geography. The habitat group is empty because the Sentinel-2 columns are not in the model.
6. **Paired differences** are block-bootstrap intervals per seed. They describe the sampling of sites, not the variability of model fitting, and they are unreliable when blocks hold one or two sites (23 of 180 blocks hold one).
7. **Single-column treatment of dates.** `level="site"` averages over dates, which mixes years.
8. **Leave-region-out** uses latitude quartiles of all sites. Most folds are Australian. The separate Red Sea holdout has only 29 test sites in few blocks, so its block-bootstrap intervals are wide and approximate.
9. **Shared coordinates.** At the rounded 0.01 degree precision, 218 locations carry more than one site identifier (up to 5). Random cross-validation places such sites in different folds, which leaks spatial information; spatial-block folds keep them together because blocks are assigned by coordinate. Dates of one site are averaged into a single row, so one site never appears in two folds. Checked from `data/derived/sites.csv`.

## Grid

The reef mask is a depth and distance proxy that includes sand and seagrass and overstates reef area. Median predictions cannot be summed to totals. A map shows model output at sites where the model was never validated.

Grid covariates (`docs/data_card.md`, "Prediction grid covariates"): SST and chlorophyll-a are 0.125 degree values, so about 100 neighbouring 1.4 km cells share one value, and cells near the coast take the nearest valid cell (up to 29.9 km away for chlorophyll-a; 110 cells are more than 20 km away). GEBCO depth at 0.025 degrees is negative (land) in 709 of 14,118 cells. Population counts only Saudi Arabia, so cells near the borders miss people on the other side. Only 29 of the 1,376 training sites are in the Red Sea, and the covariate distributions differ (median population within 50 km is 60,046 for the cells and 140 for the sites), so most of the grid is extrapolation from other regions. Sentinel-2 habitat covariates are not available for the grid. The grid has now been predicted with `rf`. Of the cells outside the area of applicability, 983 lie south of 19 N (mostly the far south-east), 761 lie between 21 and 23 N and 14 lie between 23 and 25 N. Skill under spatial cross-validation is low (R2 0.134), so the map has little validated skill, and the conformal interval has one width for all cells and does not show where predictions are less reliable.

## Code

The grid covariates call the site functions. The tiled distance to coast was compared with the direct call on 60 real cells (maximum difference 0.0 km). `fit_models.py --grid` was run end to end on synthetic data and then on the real table. Tests use synthetic data; they check that the code behaves as designed, for example that spatial folds never split a block, and say nothing about reef fish. The grid code was tested on synthetic rasters and checked on five real points only.

## Video component

The detector is trained and tested on a brackish temperate-water dataset (Brackish, Danish strait, fixed cameras), so its scores describe that dataset. The supplied train, validation and test splits share sequences: every one of the 88 to 89 video sequences in each split also occurs in the training split (checked on the file names), so scores on the supplied splits are inflated by near-duplicate frames. `dataset.split_by: sequence` in `configs/video.yaml` (the default) assigns whole sequences to splits. Count error per image differs from MaxN per clip. The `fish` class merges `fish` and `small_fish`.

The detector result comes from one training seed and one dataset. Validation has 8 video sequences and test 8, so the scores rest on few sequences; test mAP@0.5 (0.495) is 26.2 percentage points below the validation value of the selected round (0.757). Count error is measured per image at one score threshold (0.5). Training was resumed twice from checkpoints, which is not bit-identical to an uninterrupted run.

## Productivity

Standing biomass is not productivity. Biomass and productivity can respond differently to exploitation (Morais et al. 2020, `Morais2020_human`). Any conclusion about reef fisheries needs a productivity analysis, which this repository does not contain.

## Results

1. **Low skill.** Under spatial block cross-validation the best model has R2 0.134 (0.048 to 0.207) and the ridge baseline 0.009 (-0.067 to 0.073). Differences between models are small relative to their intervals except between `rf` and the linear models.
2. **Reduced protocol.** 3 seeds (the protocol names 10), fixed hyperparameters, `spline_glm` as the GAM model, site covariates without habitat covariates, and the 80 % interval level. Hypothesis H3 could not be tested.
3. **Intervals of metrics.** The block-bootstrap intervals are per seed and averaged over 3 seeds; they describe site sampling, not model-fitting variation. H1 is decided on seed-level differences between schemes.
4. **Unstable models.** `spline_glm` has seed-to-seed RMSE of 1.00, 0.99 and 1.52 under spatial folds, and `glm_lognormal` and `spline_glm` have RMSE above 1.7 in leave-region-out. These are signs of extrapolation by linear and spline terms.
5. **Red Sea holdout.** 29 sites in 9 blocks; all five models have negative R2 and intervals that span about 0.8 ln-units in RMSE. It does not rank the models.
6. **Group importance** is from `rf` only; the three methods disagree on the order of groups.
7. **Grid model.** The grid model was trained on all sites, including the 29 Red Sea sites, so the area-of-applicability share is not an extrapolation share from non-Red Sea sites alone.
