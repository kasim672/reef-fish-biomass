# Reproducibility

## Environment

Python 3.11. Install torch and torchvision separately from `requirements.txt` (the detector is not built, so the tabular code does not import them):

```
python -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0        # CUDA wheel locally; CPU wheel in CI
pip install -r requirements.txt
```

`requirements.txt` pins the versions used in development (pandas 3.1.0, numpy 2.4.6, scikit-learn 1.9.1, scipy 1.17.1, geopandas 1.2.0, rasterio 1.4.4, shapely 2.2.0, pyarrow 26.0.1, among others; the file is the reference). A GAM package (`pygam`) is not used because it would force a different scipy version.

## Data

Raw data are not in the repository. Commands from the repository root:

```
python scripts/download_surveys.py                                              # RLS records and FishBase tables; writes data/derived/sites.csv
python scripts/download_surveys.py --skip-download                              # rebuild sites.csv from raw files
python scripts/download_grids.py                       # 96 ERDDAP requests, 213 MB in data/raw/grids/, plus 2.8 MB Red Sea GEBCO; resumable
python scripts/build_covariates.py --bulk              # samples the grids at all sites and writes data/derived/covariates.csv
python scripts/investigate_biomass_columns.py          # biomass column comparison
python scripts/validate_grid_covariates.py             # coverage counts, writes results/data/covariate_coverage.json
python scripts/build_grid_covariates.py                # grid covariates from the same rasters, about 3 min; writes data/derived/grid_covariates.csv.gz and results/data/grid_covariate_coverage.json
python scripts/make_figures.py                         # figures/
```

Downloads use `src/common/download.py`, which streams to a `.part` file, enforces an optional size cap, checks the byte count and checksum when they are given, and renames the file only on success. Setting the environment variable `DOWNLOAD_LOG` to a file path makes it append one provenance line per download; without it nothing is logged. WorldPop 1 km country rasters (20 files, about 140 MB) were fetched from `https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/2020/<ISO3>/<iso3>_ppp_2020_1km_Aggregated.tif`. `download_grids.py` uses the same downloader with a 40 MB cap per request (each slice is about 2 MB). On the development machine the earlier version used `curl -4` because Python HTTP clients got connection resets from the NOAA CoastWatch server; if the current version meets such resets, retry or fetch the failing URLs with `curl -4`. The older per-point route (`build_covariates.py --sources erddap coast`) is slow (5 to 12 sites per minute) and is kept for checks; its values for 197 sites are in `data/derived/covariates_point_cache.csv`. Sentinel-2 summaries (`--sentinel`, about 2 min per site) exist for 34 sites.

Derived tables in `data/derived/` (`sites.csv`, `covariates.csv`, `covariates_units.csv`, the biomass column comparison, the grid extent) are committed when licences allow; `sites.csv` is non-commercial because of the FishBase parameters. Recomputing them gives the same biomass values if the FishBase snapshot is v25.04. The RLS records are a live service, so a later download can differ (the subset was downloaded on 2026-11-30).

## Tests

```
python -m pytest -q
```

Tests use synthetic tables, fake HTTP sessions and synthetic rasters; none needs the network. 121 tests: 121 passed in the development tree, where the Brackish files and COCO weights are present (`docs/test_output.txt`); in a clean copy of the public files 2 tests that need those files are skipped. Markers: `data` (needs downloaded files), `gpu`, `integration`. Output of the last run is in `docs/test_output.txt`.

## Experiments (not yet run)

```
python scripts/fit_models.py --synthetic                                      # code check on synthetic data, not a result
python scripts/fit_models.py --dry-run --out results/model     # design matrix, blocks, fold sizes; fits nothing
python scripts/fit_models.py --out results/model              # reads load_sites and covariates.csv
python scripts/fit_models.py --out results/model --red-sea-holdout   # adds red_sea_holdout.csv (fit outside the Red Sea box, predict its 29 sites)
python scripts/fit_models.py --out results/model --block-size-from variogram_residual   # block side from the variogram range
python scripts/make_prediction_grid.py --elevation data/raw/grids/redsea/gebco_redsea_stride3.nc \
    --countries data/external/ne_10m_admin_0_countries.zip --out data/derived/saudi_red_sea_grid_extent.csv.gz   # grid cells only
python scripts/build_grid_covariates.py                                       # grid covariates (E4 input)
python scripts/fit_models.py --dry-run --grid data/derived/grid_covariates.csv.gz   # checks that the grid has every model covariate; fits nothing
python scripts/fit_models.py --grid data/derived/grid_covariates.csv.gz --out results/model   # E1 to E4
```

`fit_models.py` writes `cv.csv` (with block-bootstrap interval columns), `intervals.csv`, `importance.csv`, with `--red-sea-holdout` `red_sea_holdout.csv` and, with `--grid`, `grid_predictions.csv` (with `dissimilarity_index` and `inside_aoa`). The protocol requires each results file to record the configuration, a hash of the data table, package versions and the date; `fit_models.py` writes the three tables and does not yet record these. This is a gap to close before the first run.

## Detector

```
python scripts/download_video_data.py                                                                    # Brackish parquet shards (0.54 GB) and COCO weights (0.18 GB)
python scripts/train_detector.py --config configs/video.yaml --out-dir <output directory>               # about 3 h on an RTX 4060 (estimate, see README)
python scripts/train_detector.py --config configs/video.yaml --out-dir <output directory> --resume      # continue from last.pt after an interruption
```

`last.pt` (model, optimiser, scheduler, scaler, position, log) is written every `train.checkpoint_every` steps (500 by default) and at each epoch end. A resumed run reads the same batches as an uninterrupted one because the batch order depends only on the seed and the epoch. Throughput on random tensors: `results/benchmarks/detector_throughput.json`. Detector seed: 0 (`configs/video.yaml`).

## Seeds

`cv.seeds` is [0, 1, 2] in `configs/model.yaml`. Models take the same seed. The random forest with `n_jobs` 2 is deterministic for a fixed seed.

## Known external issues

- `make_prediction_grid.py --covariates` still calls the slow per-point builder; use `scripts/build_grid_covariates.py` instead. It needs no network: it reads `data/raw/grids` (SST, chlorophyll-a, GEBCO), `data/raw/worldpop/sau_ppp_2020_1km.tif` and `data/raw/naturalearth`. No download was needed for it.
- The Natural Earth countries file (4.9 MB) for the grid is in `data/external/` (git-ignored); the land files for distance to coast are in `data/raw/naturalearth/`.
