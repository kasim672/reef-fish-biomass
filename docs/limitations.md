# Validity and limitations

This repository contains no results. The limits below concern the data, the design and the code.

## Data

1. **Survey coverage.** 1,376 sites, of which 1,022 are in Australia. The Red Sea box holds 29 sites (30 site-date rows) from 2011, 2014, 2022 and 2025. Fold sizes in spatial cross-validation of the Red Sea alone would be about 6 sites.
2. **Covariate resolution.** SST and chlorophyll-a are sampled at 0.125 degrees from 46 monthly composites each (every 5th month), GEBCO at 0.025 degrees. Sites on masked cells take the nearest valid cell (median 5.4 km for SST, 6.1 km for chlorophyll-a, at most 22.9 km). Sentinel-2 summaries exist for 34 sites only and are not used by the models. Agreement with the earlier per-point extraction at 197 sites is high for SST (Spearman 0.96 to 0.99) and lower for GEBCO depth (0.60).
3. **Covariate timing.** SST (to 2021-10) and chlorophyll-a (to 2022-03) are climatologies, not matched to survey dates, and surveys run to 2026.
4. **Coordinates and depth.** Coordinates are rounded to 0.01 degrees (about 1 km). A site and its covariate cell can differ in habitat. GEBCO depth is negative at 180 sites (8 in the Red Sea) because the 0.025 degree cell is land; the survey depth in `sites.csv` is the better measure but is not a model input, because the models read only the covariate table. The only depth predictor is therefore the coarse GEBCO value.
5. **Biomass conversion.** Length-weight parameters are species-level, or genus medians; the share of biomass resting on genus medians has not been measured. The length type is assumed to be total length. The recomputed biomass is on average 0.79 times the value supplied by the source because the source weights imply lengths of 1.0 to 1.2 times the size-class label (`docs/data_card.md`, section 5); why the source does this is unverified. Absolute kg/ha values depend on this convention.
6. **Method.** Visual census by volunteer divers: observer size estimation, avoidance of large and wary fish, cryptic species missed. Maximum site-date value is 71,427 kg/ha (schools).
7. **Licence.** FishBase parameters are CC BY-NC 4.0, so derived biomass is for non-commercial use.
8. **Population covariates** use country files, so cells in neighbouring countries are not counted; Red Sea sites near borders are affected.

## Design

1. **Spatial CV measures transfer to similar clustered sites,** not map accuracy at random reef locations (Wadoux et al. 2021, `Wadoux2021_spatial`). Clustered surveys can make block CV pessimistic or optimistic depending on the target.
2. **Block size is a placeholder** (100 km) until the variogram range is measured (`cv.block_size_from`). On the current table 23 of 180 blocks hold one site and block sizes range from 1 to 44 sites.
3. **Hyperparameters are fixed,** with no nested tuning. Model differences below the noise of the fold splits are not interpretable.
4. **Area of applicability** is implemented (dissimilarity index, `docs/methodology.md` section 9) and not yet applied to a grid. Its threshold depends on the cross-validation folds and on importance weights from one model, and it measures dissimilarity of covariates, not prediction error. The grid covariates are not built.
5. **Importance** is split among correlated covariates and is not causal.
6. **Single-column treatment of dates.** `level="site"` averages over dates, which mixes years.
7. **Leave-region-out** uses latitude quartiles of all sites. Most folds are Australian. The separate Red Sea holdout has only 29 test sites in few blocks, so its block-bootstrap intervals are wide and approximate.
8. **Shared coordinates.** At the rounded 0.01 degree precision, 218 locations carry more than one site identifier (up to 5). Random cross-validation places such sites in different folds, which leaks spatial information; spatial-block folds keep them together because blocks are assigned by coordinate. Dates of one site are averaged into a single row, so one site never appears in two folds. Checked from `data/derived/sites.csv`.

## Grid

The reef mask is a depth and distance proxy that includes sand and seagrass and overstates reef area. No bathymetry file has been downloaded for the grid. Median predictions cannot be summed to totals. A map shows model output at sites where the model was never validated.

## Code

Tests use synthetic data; they check that the code behaves as designed, for example that spatial folds never split a block, and say nothing about reef fish. The grid code was tested on synthetic rasters and checked on five real points only.

## Video component

The detector is trained and tested on a brackish temperate-water dataset (Brackish, Danish strait, fixed cameras), not on coral reef video, so its scores say nothing about reef counts. The supplied train, validation and test splits are not separated by sequence: every one of the 88 to 89 video sequences in each split also occurs in the training split (checked on the file names), so scores on the supplied splits are inflated by near-duplicate frames. `dataset.split_by: sequence` in `configs/video.yaml` (the default) assigns whole sequences to splits. Count error per image differs from MaxN per clip. The `fish` class merges `fish` and `small_fish`. No detector has been trained.

## Productivity

Standing biomass is not productivity. Biomass and productivity can respond differently to exploitation (Morais et al. 2020, `Morais2020_human`). Any conclusion about reef fisheries needs the planned extension.
