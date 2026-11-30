#!/usr/bin/env python
"""Build the covariates of the prediction grid and a coverage summary.

    python scripts/build_grid_covariates.py [--grid data/derived/saudi_red_sea_grid_extent.csv.gz]
        [--out data/derived/grid_covariates.csv.gz] [--summary results/data/grid_covariate_coverage.json]

Uses the local rasters under data/raw (SST, chlorophyll-a, GEBCO, WorldPop, Natural Earth land) and the same
functions as scripts/build_covariates.py. Needs no network access.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.covariates.prediction_grid import build_grid_covariates, coverage_summary  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=str(ROOT / "data/derived/saudi_red_sea_grid_extent.csv.gz"))
    ap.add_argument("--out", default=str(ROOT / "data/derived/grid_covariates.csv.gz"))
    ap.add_argument("--summary", default=str(ROOT / "results/data/grid_covariate_coverage.json"))
    ap.add_argument("--site-covariates", default=str(ROOT / "data/derived/covariates.csv"))
    ap.add_argument("--limit", type=int, help="first N cells only (testing)")
    a = ap.parse_args(argv)
    grid = pd.read_csv(a.grid)
    if a.limit:
        grid = grid.head(a.limit)
    cov = build_grid_covariates(grid, ROOT)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cov.to_csv(a.out)
    summ = coverage_summary(cov, pd.read_csv(a.site_covariates, index_col="site_id"))
    Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(a.summary).write_text(json.dumps(summ, indent=1))
    print(f"{len(cov)} cells, {cov.shape[1]} covariates -> {a.out}")
    print(cov.isna().mean().round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
