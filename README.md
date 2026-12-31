# Reef fish biomass upscaling

[![tests](https://github.com/kasim672/reef-fish-biomass/actions/workflows/tests.yml/badge.svg)](https://github.com/kasim672/reef-fish-biomass/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![Status: results reported](https://img.shields.io/badge/status-results%20reported-green.svg)

This repository asks how well gridded and satellite-derived covariates predict reef fish biomass at survey sites, how well such predictions transfer to unsurveyed reefs under spatial cross-validation, and how much uncertainty a prediction grid for the Saudi Arabian Red Sea coast carries. Survey biomass comes from Reef Life Survey transects converted with FishBase length-weight parameters. The data pipeline, five statistical models, three cross-validation schemes and two interval methods are implemented and tested, and the biomass models have now been fitted under the pre-registered protocol. Skill is low. The best model, a random forest, reaches an RMSE of 0.898 ln-units (95 % interval 0.842 to 0.958) and an R2 of 0.134 (0.048 to 0.207) under spatial block cross-validation, against 0.810 and 0.295 under random cross-validation, so random folds overstate skill. A random forest beats the ridge baseline by 0.063 ln-units (interval 0.017 to 0.119). Split-conformal 80 % intervals cover 79.7 % of held-out sites under spatial folds; quantile-boosting intervals cover 66.9 %. On the Saudi Red Sea grid, 12.5 % of 14,118 cells lie outside the area of applicability. A separate fish detection and counting baseline for underwater images (Faster R-CNN on the Brackish dataset, split by video sequence) reaches a test mAP@0.5 of 0.495 and a count MAE of 0.63 fish per image, against 0.757 on the validation split, so its score depends strongly on which sequences are held out.

![Survey sites](figures/survey_sites_overview.png)

*Survey sites in the study table, 1,376 sites in 20 countries; the 29 Red Sea sites are red.*

## At a glance

| Item | Content |
|---|---|
| Research question | Which covariates predict reef fish biomass, how well does the prediction transfer to unsurveyed reefs, and how far can a Red Sea grid be trusted |
| Data | Reef Life Survey Method 1 transects: 2,877 site-date rows, 1,376 sites, 19 survey years; 29 sites in the Red Sea box; 10 covariates; 14,118-cell Saudi Red Sea prediction grid |
| Methods | 5 models (log-normal GLM, gamma GLM, spline GLM, histogram gradient boosting, random forest); random, spatial-block and leave-region-out cross-validation; Red Sea holdout; block-bootstrap intervals; conformal and quantile intervals; permutation and group importance; area of applicability |
| Status | All registered experiments run: biomass models (Sections 7.1 to 7.3) and detector baseline (Section 7.4) |
| Main result | Spatial-block CV, random forest: RMSE 0.898 ln-units (0.842 to 0.958), R2 0.134 (0.048 to 0.207); random CV overstates skill (R2 0.295). 12.5 % of grid cells are outside the area of applicability |
| Detector baseline | Test mAP@0.5 0.495 and count MAE 0.628 fish per image on 1,258 held-out images from 8 video sequences, against validation mAP@0.5 0.757 for the selected round (temperate brackish water, not reef video; Section 7.4) |
| Hypotheses | H1 not supported, H2 supported, H3 not testable, H4 supported, H5 supported (Section 7.3) |
| Hardware used | Tabular models: CPU only, 6 min 35 s measured for E1 to E4 on 16 cores (estimate was 12 min); detector: 2.9 h of logged training on an RTX 4060 8 GB (8 full rounds, median 19.7 min; rounds 1 and 3 were resumed and log only the time after the resume) |

## Overview video
[![Narrated overview: a map of the Saudi Red Sea prediction grid and the question the project asks](media/overview-poster.jpg)](https://cdn.jsdelivr.net/gh/kasim672/reef-fish-biomass@main/media/overview.mp4)

The video covers the survey data, the spatial cross-validation of the random forest, the area of applicability of the Red Sea prediction grid and the fish detector test. The file is also at [media/overview.mp4](media/overview.mp4).

<details><summary>Transcript</summary>

Can gridded and satellite layers predict fish biomass at unsurveyed reefs? How far can a Red Sea map be trusted?

There are 1,376 sites in 20 countries, 29 in the Red Sea. Covariates are map layers, such as sea temperature and depth.

A random forest predicts biomass. Test sites sit in separate 100 kilometre blocks.

With spatial blocks, R squared is 0.134. Random folds give 0.295, which overstates skill.

The area of applicability is where covariates resemble training sites. 12.5 percent of 14,118 grid cells lie outside.

A separate detector counts fish in video. On 1,258 held-out images, mean average precision is 0.495.

The detector was trained and tested on frames from a brackish-water video dataset.

</details>

## How it works, in pictures
![Flowchart: survey sites and 10 covariates feed a random forest, which is tested on spatial blocks and produces a Red Sea map with its area of applicability](media/flowchart.png)

Survey sites provide biomass in kg/ha. Ten covariates, map layers such as sea temperature and depth, describe each site. A random forest predicts biomass. The test sites sit in separate 100 km blocks. The fitted model predicts the Red Sea grid and marks the cells outside its area of applicability.

![The 1,376 survey sites in 20 countries, with the 29 Red Sea sites shown on the map](media/data.png)

The site counts come from the data section of `README.md`: 1,376 sites in 20 countries and 29 sites in the Red Sea box. The map is `figures/survey_sites_overview.png`, cropped to the Red Sea panel.

![Random forest R squared 0.134 under spatial-block cross-validation and 0.295 under random folds](media/key-result.png)

The numbers are in the cross-validation table in section 7.1 of `README.md` and in `results/summary_models/cv_metrics_ci.csv`: R squared 0.134 (0.048 to 0.207) and RMSE 0.898 ln-units under spatial blocks, R squared 0.295 under random folds. The map is `figures/spatial_cv_blocks.png`, cropped to the Red Sea panel.

The area-of-applicability picture is the right panel of `figures/results/prediction_map.png`, cropped. Cells inside the area of applicability are redrawn in grey. Red cells outside are unchanged.

## Contents

1. [Research questions](#1-research-questions-and-pre-registered-hypotheses)
2. [Motivation](#2-motivation)
3. [What this repository provides](#3-what-this-repository-provides)
4. [Data](#4-data)
5. [Methods](#5-methods)
6. [Experiments](#6-experiments)
7. [Results](#7-results)
8. [Scope of the results](#8-scope-of-the-results)
9. [Reproduce](#9-reproduce)
10. [Repository structure](#10-repository-structure)
11. [References and licences](#11-references-and-licences)
12. [Citation and licence](#12-citation-and-licence)

## Quick start

```
git clone https://github.com/kasim672/reef-fish-biomass.git
cd reef-fish-biomass
python -m venv .venv && source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/download_surveys.py                         # survey tables
python scripts/download_grids.py                           # SST, chlorophyll-a, GEBCO grids, about 213 MB
python scripts/build_covariates.py --bulk                  # sample grids at all sites
python -m pytest -q                                        # tests, no network or GPU needed
python scripts/fit_models.py --dry-run --out results/model # first experiment, dry run: design matrix and folds
python scripts/fit_models.py --out results/model           # E1 to E3, CPU
```

The PyTorch install is only needed for the detector baseline. Full command list: Section 9.

**Status (2026-12-29): results reported. The biomass models (E1 to E4) are in Sections 7.1 to 7.3 and the detector baseline (E5) in Section 7.4.**

## 1. Research questions and pre-registered hypotheses

- Q1. Which habitat, oceanographic, seascape and human-pressure covariates predict reef fish biomass at survey sites?
- Q2. How well do predictions transfer to unsurveyed reefs under spatial cross-validation?
- Q3. How much uncertainty does upscaling to a Red Sea prediction grid carry, and over what share of the grid is the model applicable?

Hypotheses H1 to H5 (spatial-CV error exceeds random-CV error for every model; tree models beat the linear baseline by at least 0.05 ln-units; human-pressure covariates contribute more than satellite habitat covariates; unadjusted quantile intervals under-cover and block-calibrated conformal intervals cover within 5 points of nominal; part of the grid lies outside the area of applicability) and the decision rules are in [docs/experimental_protocol.md](docs/experimental_protocol.md). The protocol has a deviation log that lists where the code differs from the text and a section of provisional thresholds.

## 2. Motivation

Reef fish biomass is surveyed at far fewer sites than there are reefs, so studies relate site biomass to socio-environmental covariates and use the fitted relations to compare reefs (MacNeil et al. 2015; Cinner et al. 2016; Maire et al. 2016 for travel time; Yeager et al. 2017 for covariate layers). Random cross-validation can overstate predictive skill when data are spatially structured (Roberts et al. 2017; Ploton et al. 2020), and Wadoux et al. (2021) argue that spatial cross-validation does not measure map accuracy either, so the inference target has to be stated. The area of applicability of a model can be estimated explicitly (Meyer and Pebesma 2021). Open Red Sea site data are scarce. Biomass also differs from productivity, and the two respond differently to exploitation (Morais et al. 2020). Full references are in [docs/literature_review.md](docs/literature_review.md) and [docs/references.bib](docs/references.bib).

## 3. What this repository provides

- `src/surveys`: download-to-table pipeline for Reef Life Survey Method 1 records, length-weight conversion to kg/ha.
- `src/covariates`: SST, chlorophyll-a, GEBCO depth and rugosity, distance to coast, WorldPop population, Sentinel-2 summaries per site; the same covariates for the 14,118 cells of the prediction grid (`scripts/build_grid_covariates.py`, `data/derived/grid_covariates.csv.gz`; no Sentinel-2 columns, because the models do not use them).
- `src/model`: five models, random, spatial-block and leave-region-out cross-validation, Red Sea holdout, block bootstrap intervals for CV metrics and paired block-bootstrap differences between models, semivariogram helper for the block size, split-conformal and quantile intervals, permutation importance and group importance (grouped permutation, drop-group, single-group), area of applicability, prediction grid, and a `run_metadata.json` per run (configuration, git commit, data hashes, seeds, package versions, time).
- `src/video`: Faster R-CNN detector with checkpoint resume, Brackish dataset registry with a sequence-level split, mAP at IoU 0.5 and count error.
- `docs/`: index ([docs/README.md](docs/README.md)), literature review, bibliography (51 entries), research plan, pre-registered protocol, data card, methodology, model card, limitations, reproducibility.
- `tests/`: 147 tests (8 of them for the detector reporting scripts); tests that need the downloaded data skip without it, and none needs the network or a GPU.

## 4. Data

| Item | Source | Licence | Version or date |
|---|---|---|---|
| Fish survey records | Reef Life Survey and ATRC Method 1, AODN WFS (`imos:ep_m1_public_data`) | CC BY 4.0 | downloaded 2026-11-30 |
| Length-weight parameters | FishBase `estimate` table, mirror `cboettig/fishbase` | CC BY-NC 4.0 | v25.04 |
| SST, chlorophyll-a | MODIS Aqua monthly, NOAA ERDDAP, every 5th month, 0.125 degrees | free use stated by server | 2003 to 2021 and 2003 to 2022 |
| Depth | GEBCO_2020 via ERDDAP, 0.025 degrees | GEBCO terms listed in data card, section 2 | 2020 |
| Population | WorldPop 2020 1 km country rasters | CC BY 4.0 | 2020 |
| Coast | Natural Earth 10 m | public domain | |
| Habitat | Sentinel-2 L2A via Planetary Computer | Copernicus open data | 2019 to 2024 |
| Detection images | Brackish dataset (Pedersen et al. 2019), mirror `moondream/brackish_underwater` | CC BY 4.0 per mirror card; original release not stated (UNVERIFIED) | 12,444 images |

Counts computed from `data/derived/sites.csv` and `covariates.csv`: 2,877 site-date rows, 1,376 sites, 5,417 transects, 19 survey years (2008 to 2026), 20 countries; 1,022 sites are in Australia. The Red Sea box holds 29 sites (30 rows): Egypt 13, Saudi Arabia 12, Israel 4. Ten covariates pass the model coverage rule for all 1,376 sites (SST, chlorophyll-a, GEBCO depth and rugosity, distance to coast, population; population is missing at 2 sites); Sentinel-2 summaries exist for 34 sites and are not used by the models. Biomass averaged over dates per site has median 812 kg/ha (range 4.6 to 36,072); per site-date row the median is 704 and the maximum 71,427. The recomputed biomass is on average 0.79 times the value supplied by the source, because the source weights imply lengths of 1.0 to 1.2 times the size-class label (data card, section 5). Both columns are kept. Brackish detection images as supplied: 9,967 train, 1,238 validation, 1,239 test. The supplied splits are at frame level: all 89 video sequences occur in train. The sequence-level split used here has 9,943, 1,243 and 1,258 images in 73, 8 and 8 sequences. Details: [docs/data_card.md](docs/data_card.md).

Prediction grid covariates (`data/derived/grid_covariates.csv.gz`, 0.77 MB): 14,118 cells, 12 columns built with the functions used for the sites, no missing values. Every cell lies inside the site range for SST, chlorophyll-a, GEBCO depth and rugosity, distance to coast and population within 50 km; 0.2 % of the cells lie outside it for the population gravity index (`results/data/grid_covariate_coverage.json`). The medians differ from the site medians (population within 50 km: 60,046 against 140 people). The GEBCO terms are not verified (data card, section 2).

![Survey sites](figures/survey_sites_overview.png)

*Figure 1. Survey sites in the study table; the 29 Red Sea sites are red. Made by `scripts/make_figures.py` from the derived tables; a data description, not a model result. Further data figures are in `figures/`.*

Other data figures, all made by `scripts/make_figures.py` from derived tables and the Brackish validation files (no model output):

![Biomass by region](figures/biomass_by_region.png)

*Figure 2. Site-level biomass (kg/ha, averaged over dates) by country.*

![Covariate coverage](figures/covariate_coverage.png)

*Figure 3. Share of the 1,376 sites with a value for each covariate; the models use the columns at or above the 0.7 coverage rule.*

![Covariate correlation](figures/covariate_correlation.png)

*Figure 4. Correlation between covariates and ln biomass across sites with complete covariates.*

![Spatial CV blocks](figures/spatial_cv_blocks.png)

*Figure 5. Spatial block cross-validation folds with the provisional 100 km block side, whole map and Red Sea inset.*

![Prediction grid extent](figures/saudi_prediction_grid_extent.png)

*Figure 6. Extent of the 14,118-cell prediction grid (0.5 to 30 m GEBCO depth, within 40 km of Saudi land); the depth proxy includes non-reef seabed.*

![Detection dataset sample](figures/detection_dataset_sample.png)

*Figure 7. Brackish validation images with ground-truth fish boxes (temperate brackish water).*

## 5. Methods

```mermaid
flowchart LR
    A[RLS Method 1 records] --> C[W = a L^b, kg/ha per site]
    B[FishBase a, b v25.04] --> C
    C --> E[site table]
    D[SST, chl-a, depth, coast, population, Sentinel-2] --> F[covariate table]
    E --> G[random / spatial-block / leave-region-out CV]
    F --> G
    G --> H[RMSE, R2, interval coverage, importance]
    G --> I[final model + conformal interval]
    J[depth and coast mask] --> K[prediction grid]
    K --> I
    I --> L[map with extrapolation flag]
```

Biomass: W = a L^b (g, cm), biomass_kg_ha = sum(N W / 1000) / 500 m2 x 10,000. Target: ln(biomass_kg_ha). Formulas, covariates and cross-validation design: [docs/methodology.md](docs/methodology.md).

| Model | Parameters | Input | Licence of implementation | Measured on RTX 4060 |
|---|---|---|---|---|
| Ridge on ln biomass (`glm_lognormal`) | 1 penalty | covariate table | BSD-3 (scikit-learn) | CPU |
| Gamma GLM (`glm_gamma`) | 1 penalty | covariate table | BSD-3 | CPU |
| Spline additive model (`spline_glm`) | 5 knots per covariate | covariate table | BSD-3 | CPU |
| Gradient boosting (`hgb`) | 300 iterations, depth 4 | covariate table | BSD-3 | CPU |
| Random forest (`rf`) | 500 trees | covariate table | BSD-3 | CPU |
| Faster R-CNN ResNet-50 FPN v2 (detector) | 43.3 M | RGB, 640 to 1138 px | BSD-3 (torchvision) | 23.2 images/s inference, 9.63 images/s training, batch 4, 720 x 1280, mixed precision, random tensors |

The tabular models were timed first on synthetic data (300 sites, 4 covariates: 2 min 33 s) and then on the real table: E1 to E4 and E1b took 6 min 35 s on CPU.

**Evaluation.** Pooled out-of-fold RMSE, MAE and R2 on ln biomass; 80 % interval coverage and mean width under random and spatial-block folds; permutation importance in RMSE increase; seeds 0 to 2. The detector uses mAP at IoU 0.5 and count MAE.

## 6. Experiments

E1 to E4 and E1b ran on 2026-12-28, and E5 on 2026-12-28 and 2026-12-29 (Section 7). Times in the last column are the estimates made before the run, with the measured time where there is one.

| Experiment | Question | Configuration | Time (RTX 4060 8 GB, 16 CPU cores) |
|---|---|---|---|
| E1 CV comparison | Q1, Q2, H1, H2 | 5 models x 3 schemes x 3 seeds, 1,376 sites, `configs/model.yaml` | Done. E1 to E4 and E1b ran together in 6 min 35 s on CPU (log timestamps 01:55:55 to 02:02:30); the pre-run estimate was about 12 min |
| E2 Intervals | H4 | conformal `rf`, quantile `hgb`, 80 % | Done; included in the 6 min 35 s |
| E3 Importance | H3 (partly) | permutation per covariate and per group, drop-group and single-group refits of `rf`, 10 repeats | Done; included in the 6 min 35 s |
| E4 Grid prediction | Q3, H5 | `rf` plus conformal and area of applicability on the 14,118-cell coastal grid | Done; included in the 6 min 35 s |
| E1b Red Sea holdout | Q2, Q3 | fit on 1,347 sites outside the box, predict 29 Red Sea sites, 5 models, `--red-sea-holdout` | Done; included in the 6 min 35 s |
| E5 Detector | video baseline | 10 epochs, batch 4, `configs/video.yaml` | Done. About 2.9 h of logged training over 10 rounds (median full round 19.7 min; rounds 1 and 3 were resumed and log only the time after the resume; the pre-run estimate from throughput was 17 min per round); results in Section 7.4 |
| E6 Productivity | extension | see protocol Section 14 | defined in the protocol |

## 7. Results

Run on 2026-12-28 with `scripts/run_all_experiments.sh` (step A), git commit `34beeda`, 1,376 sites, 10 covariates, 5 models, 5 folds, seeds 0 to 2, block side 100 km (180 blocks). Tables from the run are in `results/e1_e4/`; the summary tables below come from `scripts/summarise_models.py` and are in `results/summary_models/`, figures in `figures/results/`. Departures from the protocol text (3 seeds instead of 10, no nested tuning, no M0 or M0b baseline, `spline_glm` in place of a penalised GAM, covariate climatologies, no habitat group) are in the deviation log of [docs/experimental_protocol.md](docs/experimental_protocol.md). Intervals are 95 % block-bootstrap intervals computed per seed and averaged over the 3 seeds; they describe the sampling of sites and not the variation of model fitting.

### 7.1 Cross-validation

RMSE and R2 on ln biomass, pooled over out-of-fold predictions, mean over 3 seeds (95 % interval in brackets). R2 is relative to the mean of the test targets.

| Model | Random CV RMSE | Spatial-block CV RMSE | Spatial-block CV R2 | Random CV R2 | Leave-region-out RMSE |
|---|---|---|---|---|---|
| `glm_lognormal` | 0.926 (0.859 to 0.995) | 0.961 (0.879 to 1.051) | 0.009 (-0.067 to 0.073) | 0.080 (0.008 to 0.156) | 1.752 (1.025 to 2.722) |
| `glm_gamma` | 1.029 (0.949 to 1.115) | 1.028 (0.949 to 1.112) | -0.134 (-0.268 to -0.008) | -0.137 (-0.261 to -0.027) | 1.039 (0.959 to 1.126) |
| `spline_glm` | 0.888 (0.833 to 0.949) | 1.173 (0.917 to 1.523) | -0.543 (-1.688 to 0.047) | 0.153 (0.042 to 0.236) | 2.461 (1.064 to 4.124) |
| `hgb` | 0.822 (0.773 to 0.872) | 0.924 (0.869 to 0.983) | 0.083 (-0.013 to 0.157) | 0.274 (0.167 to 0.360) | 1.058 (0.973 to 1.146) |
| `rf` | 0.810 (0.761 to 0.861) | 0.898 (0.842 to 0.958) | 0.134 (0.048 to 0.207) | 0.295 (0.196 to 0.373) | 0.988 (0.916 to 1.063) |

![RMSE by model and scheme](figures/results/cv_rmse_ci.png)

*Figure 8. Out-of-fold RMSE by model and scheme. Made by `scripts/summarise_models.py`.*

- Skill under spatial block cross-validation is low. The best model, `rf`, explains 13 % of the variance of ln biomass (R2 0.134, 0.048 to 0.207). The ridge baseline `glm_lognormal` has an R2 of 0.009 (-0.067 to 0.073), which is indistinguishable from predicting the mean. `glm_gamma` has a negative R2 under every scheme. `spline_glm` is unstable under spatial folds: its RMSE is 1.00, 0.99 and 1.52 for seeds 0, 1 and 2 (SD 0.30).
- Random cross-validation is optimistic for four of five models. The RMSE rises from random to spatial folds by 0.087 ln-units for `rf` (SD over seeds 0.002), 0.102 for `hgb`, 0.035 for `glm_lognormal` and 0.285 for `spline_glm`. For `glm_gamma` it does not change (-0.001, SD 0.007). The R2 of `rf` falls from 0.295 to 0.134.
- Leave-region-out (latitude quartiles, mostly Australian folds) is harder still: RMSE 0.988 for `rf`, 1.058 for `hgb`, 1.752 for `glm_lognormal` and 2.461 for `spline_glm`; the two linear-type models extrapolate badly to the held-out latitude bands.

### 7.2 Model comparison, intervals, importance, Red Sea holdout, grid

**Paired differences** (RMSE of model A minus model B, spatial block CV; negative means A is better; interval from the same block draws, mean of the 3 per-seed intervals). `glm_lognormal` minus `rf`: +0.063 (0.017 to 0.119), the interval excludes 0 in all 3 seeds. `glm_lognormal` minus `hgb`: +0.037 (-0.014 to 0.090). `hgb` minus `rf`: +0.026 (0.007 to 0.048), excluded 0 in 2 of 3 seeds. All 30 pairs, by scheme, are in `results/summary_models/model_differences.csv`.

**Prediction intervals** (nominal 80 %, 3 seeds; only the 80 % level was run).

| Method | Scheme | Coverage, mean (range over seeds) | Mean width (ln-units) |
|---|---|---|---|
| split conformal on `rf` | spatial block | 79.7 % (76.2 to 82.8) | 2.18 |
| split conformal on `rf` | random | 80.4 % (79.6 to 80.8) | 2.03 |
| quantile `hgb` | spatial block | 66.9 % (66.1 to 67.9) | 1.66 |
| quantile `hgb` | random | 69.5 % (69.0 to 69.9) | 1.63 |

**Grouped covariate importance** (`rf`, spatial folds, RMSE change in ln-units, mean over 3 seeds). Grouped permutation: human pressure 0.109, ocean 0.058, geomorphology 0.002. Drop-group: ocean 0.034, human pressure 0.021, geomorphology 0.000. Single-group: geomorphology 0.096, human pressure 0.055, ocean 0.027. The three methods give different orders, so no group dominates. The habitat group (Sentinel-2) is absent from the models. Importance is not causal and the groups are correlated.

![Group importance](figures/results/group_importance.png)

*Figure 9. Grouped importance of `rf`.*

**Red Sea holdout** (train on 1,347 sites outside the Red Sea box, test on 29 Red Sea sites in 9 blocks).

| Model | RMSE (95 % CI) | R2 (95 % CI) |
|---|---|---|
| `glm_lognormal` | 0.910 (0.401 to 1.181) | -0.504 (-2.018 to 0.176) |
| `glm_gamma` | 0.779 (0.572 to 1.027) | -0.101 (-4.169 to 0.020) |
| `spline_glm` | 0.856 (0.356 to 1.118) | -0.330 (-1.603 to 0.414) |
| `hgb` | 1.000 (0.495 to 1.295) | -0.817 (-2.564 to 0.176) |
| `rf` | 0.903 (0.399 to 1.176) | -0.483 (-1.927 to 0.430) |

All five models have a negative R2 on the Red Sea sites and the intervals are wide (9 blocks). The data do not separate the models. This is transfer from mostly Australian sites, so it is extrapolation.

**Prediction grid and area of applicability.** The `rf` model trained on all 1,376 sites predicts the 14,118 cells. 12,353 cells (87.5 %) are inside the area of applicability and 1,765 (12.5 %) are outside (dissimilarity-index threshold 0.221). Of the 1,765 outside cells, 983 lie south of 19 N (897 of them south of 17 N, in the far south-east), 761 lie between 21 and 23 N on the central coast, and 14 lie between 23 and 25 N (Figure 10). Inside the area, the median predicted biomass has a 5th to 95th percentile range of 379 to 1,279 kg/ha (median 775). The 80 % split-conformal interval has the same width, 2.16 ln-units, in every cell, so the interval says nothing about where the prediction is worse; the dissimilarity index is the cell-level measure. No total biomass is computed, because no bias correction is implemented. Given a spatial-CV R2 of 0.13, the map shows model output with little validated skill and should not be used as an estimate of stock.

![Saudi Red Sea prediction map](figures/results/prediction_map.png)

*Figure 10. Predicted median biomass and dissimilarity index on the Saudi Red Sea grid; red crosses mark cells outside the area of applicability. The reef mask is a depth proxy that includes non-reef seabed.*

### 7.3 Hypothesis outcomes

Decision rules are quoted from [docs/experimental_protocol.md](docs/experimental_protocol.md), Sections 1 and 7. Numbers are from `results/summary_models/`.

| Hypothesis | Rule | Numbers | Outcome |
|---|---|---|---|
| H1 | Spatial-CV RMSE larger than random-CV RMSE for every model | Higher for `rf` (+0.087), `hgb` (+0.102), `glm_lognormal` (+0.035), `spline_glm` (+0.285) in all 3 seeds; `glm_gamma` -0.001 (SD 0.007), higher in 1 of 3 seeds | Not supported (fails for `glm_gamma`) |
| H2 | A tree model beats the GLM baseline by at least 0.05 ln-units in spatial-CV RMSE, with a 95 % interval excluding 0 | `rf`: 0.063 (0.017 to 0.119), all 3 seeds exclude 0; `hgb`: 0.037 (-0.014 to 0.090) | Supported for `rf`, not for `hgb`. The mean margin over 0.05 is small, and the difference is below 0.05 in seed 0 (0.048; seeds 1 and 2: 0.073 and 0.068) |
| H3 | Human-pressure group contributes more than the satellite habitat group | The habitat group is not in the models (Sentinel-2 covers 34 of 1,376 sites) | Not testable |
| H4 | Unadjusted quantile 80 % intervals cover under 75 % under spatial CV; block-calibrated conformal intervals cover 75 % to 85 % | Quantile `hgb` 66.9 %; conformal `rf` 79.7 % (seed range 76.2 to 82.8) | Supported |
| H5 | A non-trivial share of grid cells lies outside the area of applicability | 12.5 % (1,765 of 14,118) | Supported; the protocol gives no numeric threshold for "non-trivial", and the model was trained on all sites including the 29 Red Sea sites |

H1 is decided on seed-level differences. The scheme difference is summarised by its seed-level values.

### 7.4 Detector baseline (E5)

Steps B1 and B2 of `scripts/run_all_experiments.sh`, configuration `configs/video.yaml` (fixed before training). The detector was trained for 10 rounds (epochs) on 9,943 training images from 73 video sequences. The round with the highest validation mAP@0.5 on 1,243 images (8 sequences) was kept, and that checkpoint was scored once on the 1,258 test images (8 sequences). No video sequence occurs in two splits. Tables: `results/summary_detector/` (made by `scripts/summarise_detector.py`); test file: `results/detector/test_metrics.json`.

| Result | Value |
|---|---|
| Selected round | 4 of 10 (validation mAP@0.5 0.757) |
| Test mAP at IoU 0.5 | 0.495 (-26.2 percentage points relative to the validation value of the selected round) |
| Test count error per image, score 0.5 | MAE 0.628, RMSE 1.662, bias -0.469 fish (an average undercount of 0.47 fish per image) |
| Training time | 2.9 h logged on an RTX 4060 8 GB (8 full rounds, median 19.7 min; two resumed rounds log only the time after the resume) |

Validation results by round:

| Round | Mean training loss | Validation mAP@0.5 | Validation mAR@100 (IoU 0.5) | Validation count MAE | Validation count bias |
|---|---|---|---|---|---|
| 1 | 0.0780 | 0.739 | 0.783 | 0.549 | -0.139 |
| 2 | 0.0498 | 0.729 | 0.770 | 0.485 | -0.335 |
| 3 | 0.0398 | 0.740 | 0.769 | 0.474 | -0.364 |
| 4 | 0.0331 | 0.757 | 0.785 | 0.446 | -0.306 |
| 5 | 0.0281 | 0.716 | 0.742 | 0.532 | -0.435 |
| 6 | 0.0232 | 0.720 | 0.750 | 0.500 | -0.389 |
| 7 | 0.0189 | 0.696 | 0.726 | 0.549 | -0.459 |
| 8 | 0.0156 | 0.708 | 0.734 | 0.521 | -0.424 |
| 9 | 0.0130 | 0.710 | 0.733 | 0.515 | -0.414 |
| 10 | 0.0117 | 0.709 | 0.735 | 0.517 | -0.413 |

Validation mAP@0.5 was highest in round 4 (0.757); the 6 later rounds ranged from 0.696 to 0.720, so further rounds did not improve it on this split. The test mAP@0.5 is 26.2 percentage points below the validation value of the selected round. Selecting the best of 10 rounds on the validation split can account for at most a few points of this, because the 10 validation values span 0.696 to 0.757 (mean 0.722). Most of the gap therefore comes from something else. One possible cause is that the validation and test sets are different groups of 8 sequences; the scores are aggregated over all sequences in each split. The test value describes performance on the held-out sequences. On the test images the detector misses fish on average (count bias -0.47 fish per image), and the count RMSE (1.66) is 2.6 times the MAE (0.63), which suggests a few images with large count errors.

![Detector training curve](figures/results/detector_training_curve.png)

*Figure 11. Mean training loss and validation mAP@0.5 by round; the dashed line marks the selected round and the cross its single test-split score. Made by `scripts/summarise_detector.py`.*

![Example detections on test images](figures/results/detector_examples.png)

*Figure 12. Ground-truth boxes (green) and predictions with score at least 0.5 (orange, dashed) on six test images chosen with a fixed seed, drawn after the test evaluation. Made by `scripts/plot_detector_examples.py`; an illustration, not a further evaluation.*

Three run attempts ended early (exit status 137, 1 and 143 in the run log). The first two were crashes fixed before any detector result existed (deviation log, 2026-12-28); the third was a deliberate stop (SIGTERM) to pause the run, which then resumed from its last checkpoint. The first attempt had no checkpoint and restarted. Training resumed from checkpoints at round 1, step 2,000; round 3, step 1,500. Batch order is a function of seed and round, but GPU arithmetic after a resume differs from an uninterrupted run at the bit level, and one training seed was run. Section 9 of the protocol registers mAP at IoU 0.5 and count MAE per image, which are reported above. These numbers describe fish detection in turbid temperate brackish water with fixed cameras. The detector is a separate component, and the biomass models take other inputs.

## 8. Scope of the results

Results exist for all registered experiments (Section 7). The detector result is one training seed on one temperate brackish-water dataset, with 8 validation and 8 test sequences (Section 7.4). Spatial-CV skill is low (best R2 0.134) and the runs use 3 seeds, hyperparameters set without nested tuning, the covariates listed in Section 4 and a 100 km block size. The group-importance results come from `rf` only and disagree between methods. Conformal intervals have constant width. The training sites are mostly Australian and only 29 are in the Red Sea, so Red Sea results are transfer or extrapolation. Covariates are climatologies at 0.125 degrees for SST and chlorophyll-a, shared by all survey years. The recomputed biomass differs from the source value by a factor of 0.77 at the median. Leave-region-out uses latitude quartiles; the Red Sea holdout is a separate option with 29 test sites. Block size is 100 km. The grid covariates are built with the site functions, and 709 of 14,118 cells have a land GEBCO value at 0.025 degrees. The area of applicability was applied to the grid with importance weights from `rf`; it measures covariate dissimilarity. The grid mask is a depth proxy that includes non-reef seabed. The detector is trained on brackish temperate-water video. Details: [docs/limitations.md](docs/limitations.md).

## 9. Reproduce

```
python -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0     # CUDA wheel from https://download.pytorch.org/whl/cu128 for local GPU work
pip install -r requirements.txt

python scripts/download_surveys.py                                           # survey tables
python scripts/download_grids.py                                               # SST, chlorophyll-a, GEBCO grids (about 213 MB)
python scripts/build_covariates.py --bulk                                      # sample grids at all sites
python scripts/download_video_data.py

python -m pytest -q                                                            # tests, no network or GPU
python scripts/fit_models.py --dry-run --out results/model                     # design matrix and folds, no fitting
python scripts/fit_models.py --out results/model                               # E1 to E3
python scripts/fit_models.py --out results/model --red-sea-holdout             # E1 and E1b (Red Sea holdout)
python scripts/make_prediction_grid.py --elevation <elevation file> --countries <Natural Earth admin-0 zip> --out data/derived/saudi_red_sea_grid_extent.csv.gz   # grid cells
python scripts/build_grid_covariates.py                                        # grid covariates, from the local rasters
python scripts/fit_models.py --out results/model --grid data/derived/grid_covariates.csv.gz   # E1 to E4; writes grid_predictions.csv and run_metadata.json
python scripts/summarise_models.py --run-dir <run directory>                   # summary tables in results/summary_models, figures in figures/results
python scripts/train_detector.py --config configs/video.yaml --out-dir <output directory>   # E5; add --resume to continue from last.pt
python scripts/evaluate_detector.py --config configs/video.yaml --checkpoint <output directory>/best.pt --out results/detector/test_metrics.json   # E5 test split, once
python scripts/summarise_detector.py --detector-dir <output directory>          # detector tables in results/summary_detector, figure in figures/results
python scripts/plot_detector_examples.py --checkpoint <output directory>/best.pt   # example detections, after the test evaluation
bash scripts/run_all_experiments.sh                                             # all of the above in order; restartable; SMOKE=1 for a tiny test run
```

More detail: [docs/reproducibility.md](docs/reproducibility.md).

## 10. Repository structure

```
configs/    sites.yaml, covariates.yaml, model.yaml, video.yaml
data/       derived tables (sites.csv, covariates.csv, grid extent and grid covariates); raw data are git-ignored
docs/       literature review, plan, protocol, data card, methodology, model card, limitations, reproducibility
figures/    data figures (Figures 1 to 7), figures/results/ (result figures 8 to 12)
results/    benchmarks/ (measured throughput), data/ (covariate coverage summaries), e1_e4/ (run summaries), summary_models/ (summary tables), detector/ (test metrics), summary_detector/ (detector tables)
scripts/    download, covariate, biomass-column check, fitting, grid, detector and figure entry points
src/        surveys/, covariates/, model/, video/
tests/      pytest suite
```

## 11. References and licences

Literature: [docs/literature_review.md](docs/literature_review.md), [docs/references.bib](docs/references.bib). Data and model licences are in the table in Section 4 and in the data card. FishBase parameters are CC BY-NC 4.0, so `data/derived/sites.csv` is for non-commercial use. Cited here: MacNeil et al. 2015, Cinner et al. 2016, Maire et al. 2016, Yeager et al. 2017, Roberts et al. 2017, Ploton et al. 2020, Wadoux et al. 2021, Meyer and Pebesma 2021, Morais et al. 2020, Edgar and Stuart-Smith 2014.

## 12. Citation and licence

Citation: [CITATION.cff](CITATION.cff). Code licence: MIT ([LICENSE](LICENSE)). Data licences differ as listed above.
