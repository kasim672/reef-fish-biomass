# Reef fish biomass upscaling

[![tests](https://github.com/kasim672/reef-fish-biomass/actions/workflows/tests.yml/badge.svg)](https://github.com/kasim672/reef-fish-biomass/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![Status: pipeline and protocol, nothing fitted](https://img.shields.io/badge/status-pipeline%20and%20protocol%2C%20nothing%20fitted-orange.svg)

This repository asks how well gridded and satellite-derived covariates predict reef fish biomass at survey sites, how well such predictions transfer to unsurveyed reefs under spatial cross-validation, and how much uncertainty a prediction grid for the Saudi Arabian Red Sea coast carries. Survey biomass comes from Reef Life Survey transects converted with FishBase length-weight parameters. The data pipeline, five statistical models, three cross-validation schemes and two interval methods are implemented and tested. No model has been fitted to the survey data, so the repository reports no results; it reports the data and the pre-registered protocol. A separate fish detection and counting baseline for underwater images is also included.

![Survey sites](figures/survey_sites_overview.png)

*Survey sites in the study table, 1,376 sites in 20 countries; the 29 Red Sea sites are red.*

## At a glance

| Item | Content |
|---|---|
| Research question | Which covariates predict reef fish biomass, how well does the prediction transfer to unsurveyed reefs, and how far can a Red Sea grid be trusted |
| Data | Reef Life Survey Method 1 transects: 2,877 site-date rows, 1,376 sites, 19 survey years; 29 sites in the Red Sea box; 10 covariates; 14,118-cell Saudi Red Sea prediction grid |
| Methods | 5 models (log-normal GLM, gamma GLM, spline GLM, histogram gradient boosting, random forest); random, spatial-block and leave-region-out cross-validation; Red Sea holdout; block-bootstrap intervals; conformal and quantile intervals; permutation and group importance; area of applicability |
| Status | Pipeline, models, evaluation code and grid covariates implemented; 121 tests pass; no model fitted, no results |
| Hardware used | Tabular models on CPU (about 12 min estimated for E1, not measured on real data); the detector baseline needs a GPU, about 3 h on an 8 GB card (estimated) |

## Contents

1. [Research questions](#1-research-questions-and-pre-registered-hypotheses)
2. [Motivation](#2-motivation)
3. [What this repository provides](#3-what-this-repository-provides)
4. [Data](#4-data)
5. [Methods](#5-methods)
6. [Planned experiments](#6-planned-experiments)
7. [Validity and limitations](#7-validity-and-limitations)
8. [Reproduce](#8-reproduce)
9. [Repository structure](#9-repository-structure)
10. [References and licences](#10-references-and-licences)
11. [Citation and licence](#11-citation-and-licence)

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

The PyTorch install is only needed for the detector baseline. Full command list: Section 8.

**Status: data pipeline, models and evaluation code are implemented and tested, and the covariates of the Saudi Red Sea prediction grid are built, so experiment E4 (upscaling) is runnable once a model is fitted. Experiments have not been run yet, so no results are reported.**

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
- `tests/`: 121 tests on synthetic data; 2 skip without the Brackish files and COCO weights; none needs the network or a GPU.

## 4. Data

| Item | Source | Licence | Version or date |
|---|---|---|---|
| Fish survey records | Reef Life Survey and ATRC Method 1, AODN WFS (`imos:ep_m1_public_data`) | CC BY 4.0 | downloaded 2026-11-30 |
| Length-weight parameters | FishBase `estimate` table, mirror `cboettig/fishbase` | CC BY-NC 4.0 | v25.04 |
| SST, chlorophyll-a | MODIS Aqua monthly, NOAA ERDDAP, every 5th month, 0.125 degrees | free use stated by server | 2003 to 2021 and 2003 to 2022 |
| Depth | GEBCO_2020 via ERDDAP, 0.025 degrees | GEBCO terms, not read (data card, section 2) | 2020 |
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

*Figure 3. Share of the 1,376 sites with a value for each covariate; columns below the 0.7 coverage rule are not used by the models.*

![Covariate correlation](figures/covariate_correlation.png)

*Figure 4. Correlation between covariates and ln biomass across sites with complete covariates.*

![Spatial CV blocks](figures/spatial_cv_blocks.png)

*Figure 5. Spatial block cross-validation folds with the provisional 100 km block side, whole map and Red Sea inset.*

![Prediction grid extent](figures/saudi_prediction_grid_extent.png)

*Figure 6. Extent of the 14,118-cell prediction grid (0.5 to 30 m GEBCO depth, within 40 km of Saudi land); the depth proxy includes non-reef seabed.*

![Detection dataset sample](figures/detection_dataset_sample.png)

*Figure 7. Brackish validation images with ground-truth fish boxes (temperate brackish water, not coral reef).*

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
| Faster R-CNN ResNet-50 FPN v2 (detector) | not recorded here | RGB, 640 to 1138 px | BSD-3 (torchvision) | 23.2 images/s inference, 9.63 images/s training, batch 4, 720 x 1280, mixed precision, random tensors |

The tabular models were timed on synthetic data: 300 sites, 4 covariates, 5 models, 3 schemes, 3 seeds with intervals and importance took 2 min 33 s on CPU.

**Evaluation.** Pooled out-of-fold RMSE, MAE and R2 on ln biomass; 80 % interval coverage and mean width under random and spatial-block folds; permutation importance in RMSE increase; seeds 0 to 2. The detector uses mAP at IoU 0.5 and count MAE.

## 6. Planned experiments

All times are estimates and none has been run.

| Experiment | Question | Configuration | Estimated GPU time (RTX 4060 8 GB) and basis |
|---|---|---|---|
| E1 CV comparison | Q1, Q2, H1, H2 | 5 models x 3 schemes x 3 seeds, 1,376 sites, `configs/model.yaml` | 0 GPU; CPU about 12 min: 2 min 33 s for 300 synthetic sites x 1,376 / 300 = 11.7 min, assuming linear scaling (not measured on real data) |
| E2 Intervals | H4 | conformal `rf`, quantile `hgb`, 80 % | 0 GPU; included in E1 |
| E3 Importance | H3 (partly) | permutation per covariate and per group, drop-group and single-group refits of `rf`, 10 repeats | 0 GPU; included in E1. Group importance adds 2 refits of `rf` per covariate group and fold (drop-group and single-group); the added time is not measured |
| E4 Grid prediction | Q3, H5 | `rf` plus conformal and area of applicability on the 14,118-cell coastal grid | 0 GPU; runnable: grid covariates are built (`data/derived/grid_covariates.csv.gz`) and `fit_models.py --grid` was checked end to end on synthetic data only; time on real data not measured |
| E1b Red Sea holdout | Q2, Q3 | fit on 1,347 sites outside the box, predict 29 Red Sea sites, 5 models, `--red-sea-holdout` | 0 GPU; one fit per model, CPU, under 1 min (not measured) |
| E5 Detector | video baseline | 10 epochs, batch 4, `configs/video.yaml` | about 3 h: sequence-level split, 9,943 train images / 9.63 images/s = 1,033 s per epoch; 10 epochs = 172 min; validation 1,243 / 23.2 = 54 s per epoch, 9 min over 10 epochs; total about 181 min. Throughput was measured at 720 x 1280, so this is approximate |
| E6 Productivity | extension | see protocol Section 14 | planned, not implemented |

## 7. Validity and limitations

No results exist. The training sites are mostly Australian and only 29 are in the Red Sea, so Red Sea results are transfer or extrapolation. Covariates are coarse climatologies (0.125 degrees for SST and chlorophyll-a) not matched to survey years. The recomputed biomass differs from the source value by a factor of 0.77 at the median. Leave-region-out uses latitude quartiles; the Red Sea holdout is a separate option with 29 test sites. Block size is a provisional 100 km until the variogram range is measured. The grid covariates are built with the site functions but have no Sentinel-2 columns, and 709 of 14,118 cells have a land GEBCO value at 0.025 degrees. The area of applicability is implemented and has not been applied to the real survey table, because no model has been fitted. The grid mask is a depth proxy that includes non-reef seabed. The detector is trained on brackish temperate water, not reefs. Details: [docs/limitations.md](docs/limitations.md).

## 8. Reproduce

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
python scripts/train_detector.py --config configs/video.yaml --out-dir <output directory>   # E5; add --resume to continue from last.pt
bash scripts/run_all_experiments.sh                                             # all of the above in order; restartable; SMOKE=1 for a tiny test run
```

More detail: [docs/reproducibility.md](docs/reproducibility.md).

## 9. Repository structure

```
configs/    sites.yaml, covariates.yaml, model.yaml, video.yaml
data/       derived tables (sites.csv, covariates.csv, grid extent and grid covariates); raw data are git-ignored
docs/       literature review, plan, protocol, data card, methodology, model card, limitations, reproducibility
figures/    data figures (Figures 1 to 7)
results/    benchmarks/ (measured throughput), data/ (covariate coverage summaries)
scripts/    download, covariate, biomass-column check, fitting, grid, detector and figure entry points
src/        surveys/, covariates/, model/, video/
tests/      pytest suite
```

## 10. References and licences

Literature: [docs/literature_review.md](docs/literature_review.md), [docs/references.bib](docs/references.bib). Data and model licences are in the table in Section 4 and in the data card. FishBase parameters are CC BY-NC 4.0, so `data/derived/sites.csv` is for non-commercial use. Cited here: MacNeil et al. 2015, Cinner et al. 2016, Maire et al. 2016, Yeager et al. 2017, Roberts et al. 2017, Ploton et al. 2020, Wadoux et al. 2021, Meyer and Pebesma 2021, Morais et al. 2020, Edgar and Stuart-Smith 2014.

## 11. Citation and licence

Citation: [CITATION.cff](CITATION.cff). Code licence: MIT ([LICENSE](LICENSE)). Data licences differ as listed above.
