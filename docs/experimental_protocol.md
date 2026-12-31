# Experimental protocol (pre-registration)

Status: written before any model was fitted; a dated results note for the biomass models is in Section 15. The sections below were written before the site table was downloaded. On 2026-11-30 the site and covariate tables were built (no model fitted); the resulting changes are in the deviation log (Section 12), and no model has been trained. Any change after the first model fit is recorded in the deviation log at the end of this file with its date and reason.

Repository version at registration: Frozen at git tag protocol-v1 (the first commit of this repository).

## 1. Questions and hypotheses

Q1. Which satellite-derived habitat, oceanographic and seascape covariates, together with accessibility and human-pressure covariates, predict reef fish biomass at survey sites?
Q2. How well do predictions transfer to unsurveyed reefs under spatial cross-validation?
Q3. How much uncertainty does upscaling to a Red Sea reef prediction grid carry, and over what share of the grid is the model applicable?

Hypotheses. They are directional so that they can fail.

- H1. Out-of-fold RMSE on log biomass under spatial block cross-validation is larger than under random k-fold cross-validation for every model in Section 5.
- H2. A tree-based model (random forest or gradient boosting) has lower spatial-CV RMSE than the generalised linear baseline by at least 0.05 ln-units.
- H3. Human-pressure and accessibility covariates (group G1) contribute more to spatial-CV skill than the satellite habitat group (G3).
- H4. Nominal 80% prediction intervals from an unadjusted quantile model cover fewer than 75% of held-out sites under spatial cross-validation, and block-calibrated split-conformal intervals cover between 75% and 85%.
- H5. A non-trivial share of Red Sea grid cells lies outside the area of applicability when the model is trained on sites from outside the Red Sea (relevant only under the fallback in Section 3).

A hypothesis that is not supported is reported as not supported.

## 2. Data: surveys

Interface: `src.surveys.load` returns a DataFrame `sites` with columns `site_id, lat, lon, survey_date, depth_m, biomass_kg_ha, n_transects, source`.

Inclusion rules, fixed now:

1. Visual or video survey with fish counts by length class or individual length, over a stated transect area.
2. Coordinates with at most 1 km uncertainty, and a survey date.
3. Survey depth 0 to 30 m.
4. Only species with a length-weight parameter pair at species, genus or family level (Section 2.1).
5. Open access without login or request. A source that needs a login or a data request is deferred, not used.

Primary source: a Red Sea site-level table if one is open under rule 5. Whether such a table exists is UNVERIFIED at registration. Fallback: Reef Life Survey tropical coral reef sites (access route and licence UNVERIFIED; see literature review, Section 4), with the Red Sea held out as a region if any Red Sea sites exist. Under the fallback, Q3 describes extrapolation to the Red Sea and is reported as such.

Unit of analysis: site. Biomass is summed over fish and transects, divided by the surveyed area, and converted to kg/ha. If a site has several surveys, the survey nearest to the covariate window is used, and the choice is recorded.

Response: y = ln(biomass_kg_ha). Sites with zero biomass are excluded and counted. If more than 2% of sites have zero biomass, the response changes to ln(biomass_kg_ha + 1) and the change is entered in the deviation log.

### 2.1 Length-weight conversion

W = a L^b with W in g and L in cm. Parameter source: FishBase length-weight tables (version and access date recorded; access route UNVERIFIED). Fallback order: species median, then genus median, then family median. Species with none of the three are dropped. Sensitivity analysis: refit the best model without sites where more than 20% of biomass comes from fallback parameters. Length type conversions (total, fork, standard) follow the source table, and unconvertible rows are dropped and counted.

## 3. Data: covariates

Interface: `src.covariates.build` returns a DataFrame indexed by `site_id`, one column per covariate. Units are listed in `docs/data_card.md`. No covariate source may need a login.

| Group | Covariate | Unit | Window or buffer | Candidate source |
| --- | --- | --- | --- | --- |
| G2 ocean | SST mean, SD, maximum | degC | 5 years before survey | NOAA ERDDAP SST product (product to be named in data card) |
| G2 ocean | chlorophyll-a mean, SD | mg m^-3 | 5 years before survey | ocean-colour product via ERDDAP (Sathyendranath2019_an is one candidate) |
| G4 geomorphology | depth, slope | m, degrees | 1 cell | GEBCO grid (GEBCO2023; DOI verified 2026-11-30) |
| G1 human | distance to nearest coast | km | point | derived from a public coastline |
| G1 human | human population within 25 km and 100 km | persons | buffers | open gridded population product (to be named) |
| G1 human | travel time to nearest settlement or market | min | point | method of Maire2016_how; open layer UNVERIFIED |
| G3 habitat | median Sentinel-2 L2A reflectance, bands B2, B3, B4, B8 | unitless | 500 m and 2 km buffers | Microsoft Planetary Computer STAC (no login) |
| G3 habitat | standard deviation of B3 within buffer (texture proxy) | unitless | 500 m and 2 km buffers | same |

Rules: each covariate window ends at or before `survey_date`, so that no covariate uses information from after the survey. Cloud and glint masking follows the L2A scene classification layer, and the masking thresholds go in the data card. A covariate with more than 20% missing values is dropped and listed. Remaining missing values are imputed with the training-fold median inside each fold, never with the full-data median.

Single-pixel extraction at a site with 15 to 30 m coordinate error is not meaningful for 10 m habitat bands, so buffer statistics are the only habitat features.

## 4. Spatial cross-validation

1. Compute the empirical semivariogram range r of baseline-model residuals (M1, Section 5) from a fit on all sites. The range is used only to set the block size.
2. Build square blocks of side r. If r is smaller than 10 km, the block side is 10 km.
3. Assign blocks to 5 folds at random. Repeat with 10 different assignments (seeds 0 to 9). Report the mean and the spread over repeats.
4. Reference scheme: random 5-fold over sites with the same seeds, used only to measure optimism (H1).
5. Leave-region-out (for example Red Sea versus other regions) is run when region labels allow, as a harder transfer test.
6. Hyperparameter tuning uses an inner spatial block loop inside each training fold. The outer test fold is never used for tuning, feature selection or imputation.

A block grid is defined from site coordinates only, never from biomass.

## 5. Models

| ID | Model | Settings fixed now |
| --- | --- | --- |
| M0 | Training-fold mean of y | none |
| M0b | Linear model on depth only | none |
| M1 | Gaussian GLM on y | covariates standardised, ridge penalty chosen in the inner loop |
| M2 | GAM on y | penalised splines for continuous covariates, no latitude-longitude smooth (separate variant M2s adds one) |
| M3 | Random forest | 500 trees, minimum leaf size chosen from {3, 5, 10} in the inner loop |
| M4 | Gradient-boosted trees | learning rate from {0.03, 0.1}, depth from {2, 3, 4}, rounds by early stopping in the inner loop |

No other model families are added before the registered comparison is finished. Neural models are out of scope.

## 6. Metrics

Primary, on out-of-fold predictions of y:

- RMSE (ln-units) and R2. R2 = 1 minus the sum of squared errors divided by the sum of squares around the mean of the training fold, pooled over folds.
- Prediction-interval coverage at nominal 80% and 90% and mean interval width (ln-units).

Secondary: MAE of y, RMSE of biomass in kg/ha after back-transformation (with the smearing bias correction stated), and Spearman rank correlation.

Uncertainty about the metrics: paired block bootstrap over blocks (2,000 resamples) for differences between models.

### 6.1 Prediction intervals

- PI-a: quantile regression forest or quantile-loss gradient boosting at the 10th and 90th percentiles.
- PI-b: split-conformal residual intervals with the calibration set made of whole blocks held out from model fitting.
- PI-c: ensemble (bootstrap over blocks) standard deviation, reported as a spread and not as a coverage-calibrated interval.

Coverage is evaluated only on blocks unseen in both fitting and calibration.

## 7. Decision rules

- Model A is called better than model B when the mean difference in spatial-CV RMSE over the 10 repeats is at least 0.05 ln-units and the 95% block-bootstrap interval of the difference excludes 0. The 0.05 threshold is a choice made here, not an established standard.
- Intervals are called adequately calibrated when coverage lies within 5 percentage points of nominal.
- Covariate groups are assessed by refitting M3 and M4 without one group at a time (drop-group) and with one group alone (single-group), with the same folds. Permutation importance is reported per covariate under spatial CV and is not interpreted causally. Correlated covariates make single-covariate importance unreliable, so group-level results lead.
- If fewer than 100 sites remain after the inclusion rules, the tuning grids for M3 and M4 are reduced to one setting each, and the results are labelled as exploratory.

## 8. Upscaling

1. Prediction grid: reef cells (10 m to 1 km scale chosen to match covariate resolution) from an open reef extent layer to be named in the data card (the layer must be openly downloadable without login). Cells with no valid covariates are dropped.
2. Predict with the model chosen by Section 7 trained on all sites. Report the predicted median and the interval from PI-b.
3. Area of applicability (Meyer2021_predicting) computed on the covariates and importance weights of the final model. Report the share of cells inside and outside, and mask outside cells in the map.
4. Report total predicted biomass only for cells inside the area of applicability, with the interval aggregated by block bootstrap. Interval aggregation across cells assumes nothing about independence and is therefore computed by resampling blocks.
5. Do not claim stock status, sustainable yield or productivity from the map.

## 9. Underwater video baseline

The video component is separate from the biomass model and does not provide inputs to it.

- Dataset: a public fish video dataset. The DeepFish archive is 7.6 GB and exceeds the 3 GB download cap, so it is deferred. If no smaller open detection dataset is chosen, the component stays unevaluated and is reported as such.
- Interface: `src.video.registry` returns a detection dataset of (image, boxes, labels, meta).
- Splits: by video clip or habitat, never by frame, to avoid near-duplicate leakage.
- Metrics: mAP at IoU 0.5 and count MAE per image.
- Detector family and configuration are written in `configs/` before training and are not changed after looking at test results.
- Boxes derived from masks or points are labelled as derived, and the derivation rule is stated.

## 10. Reproducibility and reporting

- Random seeds: 0 to 9 for fold assignment, 0 to 2 for model initialisation where applicable.
- Every results file in `results/` stores the config, the data table hash, the package versions and the date.
- The table of sites, covariates and fold assignments is saved so a result can be rerun.
- All registered analyses are reported, including those that do not support a hypothesis. Unregistered analyses are labelled exploratory.
- Licence and citation of every dataset go in `docs/data_card.md`. A source with a non-commercial or share-alike clause is flagged there.

## 11. Known threats

- Survey sites are clustered and not a random sample of reefs, so skill at sites does not equal map accuracy (Wadoux2021_spatial).
- Length-weight parameters add error that is independent of the satellite covariates.
- Survey methods differ between programmes (transect size, observer effects, depth), which is partly confounded with region.
- Satellite habitat metrics at 10 m resolution are noisy over turbid or deep water.
- Human-pressure proxies measure fishing only indirectly.
- If the Red Sea has no open site table, the Red Sea result is extrapolation.

## 12. Deviation log

| Date | Change | Reason | Registered before or after first model fit |
| --- | --- | --- | --- |
| 2026-11-30 | Survey source fixed: Reef Life Survey and ATRC Method 1 records through AODN (CC BY 4.0, no login); this is the fallback of Section 2. 29 Red Sea sites exist, so Red Sea results are leave-region-out transfer and extrapolation. No open Red Sea table was found. | Source resolved before any model fit | Before |
| 2026-11-30 | Length-weight fallback is species, then genus median (FishBase `estimate` table v25.04). The family median step of Section 2.1 is not implemented; records with no genus match are dropped. | Implemented in `src/surveys/lengthweight.py` | Before |
| 2026-11-30 | Zero-biomass rule: the site table has no zero values (minimum 4.6 kg/ha), so the response is ln(biomass_kg_ha) with no offset. | Checked on `data/derived/sites.csv` | Before |
| 2026-11-30 | Covariates are climatologies sampled from bulk grids for all 1,376 sites (SST 2003 to 2021 and chlorophyll-a 2003 to 2022, 46 monthly composites each at 0.125 degrees; GEBCO_2020 at 0.025 degrees) and not 5-year windows before each survey. The rule in Section 3 that windows end before the survey date is not met for surveys before 2022. Sources: MODIS Aqua via NOAA ERDDAP, GEBCO_2020, WorldPop 2020 1 km, Natural Earth. Maximum SST, slope and travel time are not built. Sentinel-2 uses one 1 km box (not 500 m and 2 km buffers) and covers 34 sites, so it is dropped by the 70 % coverage rule and the models use 10 covariates. The missing-value cut-off in code is 30 %. | Time limit; server speed | Before |
| 2026-11-30 | Models implemented: `glm_lognormal` (M1), `spline_glm` (stand-in for M2, no smoothing-parameter selection), `rf` (M3), `hgb` (M4), plus `glm_gamma`. M0 and M0b are not implemented. Fixed hyperparameters in `configs/model.yaml`; the nested inner-loop tuning of Sections 4 to 5 is not implemented. | pygam would change scipy in the shared environment; time | Before |
| 2026-11-30 | Spatial CV: block side is fixed at 100 km (provisional) until the autocorrelation range is measured; seeds 0 to 2, not 0 to 9. The 10 km floor is retained as a lower bound for any later change. R2 uses the test-fold mean. | Compute time | Before |
| 2026-11-30 | Variogram helper (`src/model/variogram.py`, `src/model/blocks.py`) is implemented and tested on synthetic data. `cv.block_size_from` selects `fixed` (default, `cv.block_km`), `variogram_response` or `variogram_residual`. The residuals are in-sample residuals of a ridge regression on the covariates (not the baseline model M1 of Section 5). The range has not been measured on the survey data; 100 km stays in force until it is, and the chosen value must be written here before the first fit. | Implementation detail | Before |
| 2026-11-30 | Intervals: PI-a (quantile boosting, `hgb`) and PI-b (split conformal on `rf`, calibration set of whole blocks when groups are given) are implemented. PI-c (block-bootstrap ensemble spread) is not. | Scope | Before |
| 2026-11-30 | Area of applicability (Section 8, step 3) is implemented in `src/model/aoa.py` (Meyer and Pebesma 2021; weights from permutation importance; threshold from spatial-block CV folds, upper whisker of the training dissimilarity index) and the univariate `extrapolation_fraction` is kept as a second column. The block bootstrap (`src/model/bootstrap.py`) gives percentile intervals of pooled CV metrics and a paired difference function; the 2,000 resamples of Section 6 are set to `bootstrap.n_boot` = 1,000 in `configs/model.yaml`, and the paired difference is not yet written to the result tables. Drop-group analyses (Section 7) are not implemented. Grid reef mask is a depth and coast-distance proxy because no open reef extent layer was verified. | Scope | Before |
| 2026-11-30 | Video baseline (Section 9): DeepFish (7.6 GB archive) exceeds the download limit and is deferred. The Brackish detection dataset (0.54 GB, CC BY 4.0 on the mirror card) replaces it. It is a temperate brackish-water dataset with native boxes, so Section 9 boxes are not derived from masks. Detector: Faster R-CNN ResNet-50 FPN v2 from COCO weights, configuration fixed in `configs/video.yaml` before training. Splits are those of the mirror; separation by clip is unverified. | Download limit | Before |
| 2026-11-30 | Biomass target: the recomputed `biomass_kg_ha` (class label as total length, FishBase v25.04 parameters) is the primary response. The source's own column (`rls_biomass_kg_ha`, implied length 1.0 to 1.2 times the class label) is a registered sensitivity analysis: the model comparison is repeated with it and any change in model ranking is reported. | Mismatch investigated (`docs/data_card.md`, section 5) | Before |
| 2026-11-30 | Leave-region-out uses latitude quartiles of all sites. A Red Sea holdout (train on the other sites, test on the 29 Red Sea sites) is registered as the Q3 transfer test and is implemented (`cv.holdout.red_sea_box`, `scripts/fit_models.py --red-sea-holdout`; box 12 to 30 degrees N, 32 to 44 degrees E, which holds the 29 sites). It is a separate table and not one of the three CV schemes. | Scope | Before |
| 2026-11-30 | Prediction grid: 14,118 cells at 0.0125 degrees, 0.5 to 30 m GEBCO depth, within 40 km of Saudi land. Grid covariates are not built. | Scope | Before |
| 2026-12-01 | Grid covariates are built (`scripts/build_grid_covariates.py`, `data/derived/grid_covariates.csv.gz`) with the site functions: 12 columns, no Sentinel-2 columns because the models do not use them (34 of 1,376 sites). Experiment E4 can run once a model is fitted. | Needed for E4 | Before |
| 2026-12-01 | Paired block-bootstrap differences are written to `cv_paired_differences.csv` (every model pair, every scheme and seed, 95 % intervals, `bootstrap.n_boot` draws). Grouped permutation, drop-group and single-group importance are implemented for `rf` (`group_importance.csv`, groups in `configs/model.yaml`); M3 and M4 are not both covered. `fit_models.py` writes `run_metadata.json` (configuration, git commit, data hashes, seeds, package versions, UTC time). | Closes gaps of Sections 6, 7 and 11 | Before |
| 2026-12-28 | Spatial block size for the first fit: the documented default is kept, `cv.block_size_from: fixed` with `cv.block_km: 100.0`. The variogram options are not used. The choice was made before any model was fitted and before any test result existed; the dry run on the real table (`fit_models.py --dry-run`, no fitting) gives 180 blocks, 23 of them with one site. | Section 4 step 1 and the 2026-11-30 entry on the variogram helper leave the choice open until the first fit | Before |
| 2026-12-28 | Compute settings, no effect on results: `models.rf.n_jobs` is 8 (was 2) in `configs/model.yaml`, and `train.num_workers` is 4 (was 2) in `configs/video.yaml`. The code used to cap the worker count at 2; the config value is now used. Random forest trees are the same for 2 and 8 jobs (bit-identical per-tree predictions); the ensemble mean differs by at most 1e-12 because scikit-learn adds the tree outputs in thread order (observed about 3e-15, also between two runs with the same `n_jobs`). The detector data loader seeds its workers from (seed, epoch) and the batch order is a function of (seed, epoch); the datasets apply no augmentation and draw no random numbers, so batches do not depend on the worker count. Tests: `test_rf_predictions_identical_for_n_jobs_2_and_8`, `test_config_sets_rf_n_jobs_to_8_and_video_workers_to_4`, `test_loader_batches_identical_with_0_and_4_workers`, `test_worker_random_draws_repeat_between_two_runs_and_change_with_epoch` in `tests/test_parallel_reproducibility.py`. | Use the 16-core machine; same experiments | Before |
| 2026-12-28 | Sites with several surveys: the response is the mean biomass over all survey dates of a site, and the site keeps its latest survey date (`load_sites(level='site')` in `src/surveys/load.py`). Section 2 says the survey nearest to the covariate window is used; this rule is replaced because the covariates are long-term summaries (MODIS monthly SST and chlorophyll-a from 2003, GEBCO_2020 depth, WorldPop 2020) that do not match single survey dates. `survey_date` and the survey depth `depth_m_survey` are not predictors (`model.exclude` in `configs/model.yaml`). Of 1,376 sites, 730 have more than one survey date (2,877 survey rows). | Rule needed before the first fit; the covariate sources have no per-survey time window | Before |
| 2026-12-28 | Detector data loading after a memory failure, before any detector result: the first training attempt (02:39) was stopped by the kernel's out-of-memory killer before the first batch, because each of the 4 loader workers held a whole parquet row group (about 100 MB of image bytes, more as Python objects). The image bytes of each shard are now copied once, unchanged, to `data/cache/brackish/` with an (offset, length) index and read one image at a time (`dataset.cache_dir` in `configs/video.yaml`), and `train.num_workers` is 2 (this replaces the value 4 in the compute-settings entry above). Decoded images, boxes and labels are identical to reading the parquet cells (`tests/test_brackish_byte_cache.py`: synthetic shards, and 40 random real images per split). No effect on results. | Memory fix | Before (no detector result existed) |
| 2026-12-28 | Detector validation fix, before any detector result: the restarted run trained the first epoch, then stopped in the validation pass with 'Too many open files', because `evaluate_loader` kept the target tensors that the loader workers share through file descriptors (one per image). The targets are now copied before they are kept, and `scripts/run_all_experiments.sh` raises the open-file limit. Test: `tests/test_eval_file_handles.py`. Training resumes from the checkpoint at step 2,000 of the first epoch with `--resume`; batch order is a function of (seed, epoch), but GPU arithmetic is not bit-identical after a resume. | Crash fix | Before (no detector result existed) |

## 13. Provisional thresholds

The following values are choices and not literature values. They are provisional and may be changed before the first model fit on real data; any later change goes in Section 12.

| Threshold | Value | Status |
| --- | --- | --- |
| Minimum RMSE difference between models (H2, Section 7) | 0.05 ln-units | Provisional. With 1,376 sites in 180 blocks (23 with one site) differences can still be noisy; the block-bootstrap interval of a paired difference is written to `cv_paired_differences.csv` (one interval per seed, 1,000 draws instead of 2,000 resamples). |
| Interval calibration tolerance | 5 percentage points | Provisional |
| Minimum spatial block side | 10 km | Provisional; the default is 100 km until the variogram range is measured |
| Covariate missing-value cut-off | 20 % in the protocol; 30 % in code (`min_site_coverage` 0.7) | Provisional. The code value applies; the protocol value is amended to 30 % |
| Minimum number of sites | 100 | Provisional. The site table has 1,376 sites with covariates, so the full grids apply |

## 14. Productivity extension (planned, not started)

Everything above concerns standing biomass. Productivity is the mass of new tissue produced per unit area and time. Morais and Bellwood (2020) set out principles for estimating it on coral reefs (Morais2020_principles), and Morais, Connolly and Bellwood (2020) report that productivity and biomass respond differently to exploitation (Morais2020_human). The R package `rfishprod` (Morais_rfishprod, MIT licence per the package DESCRIPTION file) combines growth estimates with mortality rates at the individual level.

Planned work, to be registered in more detail before any fit:

1. Extend the transect table with individual sizes by species (the Method 1 records already hold species and size class) and compute productivity per transect with `rfishprod` or a re-implementation of its documented steps. This needs growth parameters per species (von Bertalanffy) and a mortality assumption. Whether the package can be run with the available inputs has not been checked.
2. Use productivity per hectare and day as a second response with the same covariates, models and spatial folds as the biomass model.
3. Question: do the covariates that predict biomass predict productivity, and does the biomass-productivity relation differ between the Red Sea sites and the others?
4. Hypothesis (directional, provisional): spatial-CV RMSE on ln productivity is not lower than on ln biomass for the same model. This is registered only as a placeholder.
5. Risks: growth parameters for many Red Sea species are imputed from related species; the transect method misses small and cryptic fish, which contribute much of the production on reefs; the maps would inherit the biomass map limits.

No productivity code, data or result exists in this repository.

## 15. Results note: biomass models (2026-12-28)

Step A of `scripts/run_all_experiments.sh` ran on 2026-12-28 from git commit `34beeda` (clean tree), after the last deviation-log entry above and before any result was read. It took 6 min 35 s on CPU (log timestamps 01:55:55 to 02:02:30). Summary tables: `results/summary_models/` (made by `scripts/summarise_models.py`); run tables: `results/e1_e4/`.

Check against the protocol. Done as registered: 1,376 sites and 10 covariates; models `glm_lognormal`, `glm_gamma`, `spline_glm`, `hgb`, `rf`; random, spatial-block (100 km, 180 blocks, 5 folds) and leave-region-out (latitude quartiles) schemes; Red Sea holdout (1,347 training and 29 test sites, 9 blocks); split-conformal and quantile intervals at 80 %; grouped permutation, drop-group and single-group importance for `rf`; area of applicability on the 14,118-cell grid. Differing from the protocol text, all already in the deviation log: 3 seeds instead of 10; no M0 or M0b; `spline_glm` instead of a penalised GAM; no nested tuning; no habitat (G3) covariates; no PI-c; 1,000 bootstrap draws instead of 2,000; intervals per seed, not pooled; only the 80 % interval level was run (the 90 % level of Section 6 was not); group importance for `rf` only. The block-bootstrap intervals below are the per-seed intervals averaged over seeds.

Decisions (rule quoted from Sections 1 and 7):

- H1, "Out-of-fold RMSE on log biomass under spatial block cross-validation is larger than under random k-fold cross-validation for every model": not supported. Spatial minus random RMSE: `rf` +0.087, `hgb` +0.102, `glm_lognormal` +0.035, `spline_glm` +0.285 (higher in all 3 seeds); `glm_gamma` -0.001 (SD over seeds 0.007; higher in 1 of 3 seeds). No paired block-bootstrap interval exists for this difference because out-of-fold predictions were not saved.
- H2, "A tree-based model has lower spatial-CV RMSE than the generalised linear baseline by at least 0.05 ln-units" with the Section 7 rule (mean difference at least 0.05 and the 95 % block-bootstrap interval excludes 0): supported for `rf`. `glm_lognormal` minus `rf` = 0.063 (0.017 to 0.119), the interval excludes 0 in all 3 seeds. Not met for `hgb`: 0.037 (-0.014 to 0.090). `rf` passes the 0.05 threshold by 0.013 ln-units on the mean; the seed 0 difference is 0.048, below the threshold (seeds 1 and 2: 0.073 and 0.068).
- H3, "Human-pressure and accessibility covariates (G1) contribute more to spatial-CV skill than the satellite habitat group (G3)": not testable, because G3 is not in the models. Exploratory, not decisive: grouped permutation ranks human pressure first (0.109 against 0.058 for ocean), drop-group ranks ocean first (0.034 against 0.021), single-group ranks geomorphology first (0.096).
- H4, "Nominal 80 % prediction intervals from an unadjusted quantile model cover fewer than 75 % ... and block-calibrated split-conformal intervals cover between 75 % and 85 %": supported. Quantile `hgb`: 66.9 % (seed range 66.1 to 67.9). Conformal `rf`: 79.7 % (76.2 to 82.8). By the tolerance rule (within 5 points of nominal) conformal is adequately calibrated and quantile boosting is not.
- H5, "A non-trivial share of Red Sea grid cells lies outside the area of applicability": supported, with the caveat that "non-trivial" has no numeric threshold. 1,765 of 14,118 cells (12.5 %) are outside. The model was trained on all 1,376 sites, including the 29 Red Sea sites, so this is not the fallback case of Section 3.

Q2 (transfer): spatial-CV skill is low. `rf` has RMSE 0.898 (0.842 to 0.958) and R2 0.134 (0.048 to 0.207), against 0.810 and 0.295 under random folds. `glm_lognormal` has R2 0.009 (-0.067 to 0.073). On the Red Sea holdout all five models have negative R2 and wide intervals (for example `rf`: RMSE 0.903, 0.399 to 1.176).

The conformal interval is the same width (2.16 ln-units) in every grid cell. No total biomass was computed.

## 16. Results note: detector baseline (2026-12-29)

Steps B1 and B2 of `scripts/run_all_experiments.sh` ran with the configuration in `configs/video.yaml`, which was not changed after training started. Training started on 2026-12-28 and resumed from checkpoints at round 1, step 2,000; round 3, step 1,500: the run log shows three attempts that ended early (exit status 137, 1 and 143). The first two were crashes fixed before any detector result existed (deviation log, 2026-12-28) and the third was a deliberate stop (SIGTERM) to pause the run, which then resumed from its last checkpoint; the first attempt had no checkpoint and restarted. Logged training time is 2.9 h (8 full rounds at a median 19.7 min; rounds 1 and 3 were resumed and log only the time after the resume).

Check against Section 9. Done as registered: the split is by video sequence (73 training, 8 validation and 8 test sequences; no sequence in two splits); the metrics are mAP at IoU 0.5 and count MAE per image; model selection used the validation split only (round 4, validation mAP@0.5 0.757); the test split was scored once. Section 9 registers no hypothesis for the detector.

Results: test mAP@0.5 0.495; count MAE 0.628, RMSE 1.662 and bias -0.469 fish per image on 1,258 test images. Validation mAP@0.5 was highest in round 4 (0.757); the 6 later rounds ranged from 0.696 to 0.720, so further rounds did not improve it on this split. The test mAP@0.5 is 26.2 percentage points below the validation value of the selected round. Selecting the best of 10 rounds on the validation split can account for at most a few points of this, because the 10 validation values span 0.696 to 0.757 (mean 0.722). Most of the gap therefore comes from something else. The likely cause is that the validation and test sets are different groups of 8 sequences, but no per-sequence scores were computed here, so this is not tested. The validation value overstates performance on new sequences. On the test images the detector misses fish on average (count bias -0.47 fish per image), and the count RMSE (1.66) is 2.6 times the MAE (0.63), which suggests a few images with large count errors (not checked image by image). One training seed was run, and resumed runs are not bit-identical to an uninterrupted run. The dataset is temperate brackish water with fixed cameras, so the result says nothing about coral reef video.
