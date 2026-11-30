"""Build the reef prediction grid along the Saudi Red Sea coast and, optionally, its covariates.

    python scripts/make_prediction_grid.py --elevation data/external/gebco2020_redsea_stride3.nc \\
        --countries data/external/ne_10m_admin_0_countries.zip --out data/processed/grid.csv.gz

With covariates (needs src/covariates/build.py and the column list of the fitted table):
    python scripts/make_prediction_grid.py ... --covariates data/processed/grid_covariates.csv.gz \\
        --columns-from data/processed/site_table.csv

See src/model/grid.py for the reef-mask rules and their limits.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.model.config import load_config  # noqa: E402
from src.model.grid import build_prediction_table, make_reef_grid  # noqa: E402
from src.model.workflow import resolve_covariate_builder  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "model.yaml"))
    ap.add_argument("--elevation", required=True, help="GEBCO-style elevation file (.nc or .tif), metres")
    ap.add_argument("--countries", required=True, help="Natural Earth admin-0 countries zip or shapefile")
    ap.add_argument("--reef-polygons", help="optional vector file of reef extent; intersected with the depth proxy")
    ap.add_argument("--step", type=int, default=1, help="subsample the elevation grid by this factor")
    ap.add_argument("--out", required=True, help="grid output (.csv or .csv.gz)")
    ap.add_argument("--covariates", help="write grid covariates here (.csv or .csv.gz)")
    ap.add_argument("--columns-from", help="CSV whose covariate columns define the model input")
    ap.add_argument("--reference-date", default="2023-06-15", help="date passed to the covariate builder")
    args = ap.parse_args(argv)

    g = load_config(args.config)["grid"]
    grid = make_reef_grid(args.elevation, args.countries, min_depth_m=g["min_depth_m"], max_depth_m=g["max_depth_m"],
                          max_distance_to_land_km=g["max_distance_to_land_km"], iso_a3=g["country_iso_a3"],
                          reef_polygons=args.reef_polygons, step=args.step)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(args.out, index=False)
    print(f"grid: {len(grid)} cells, mask source {grid['mask_source'].iloc[0] if len(grid) else 'n/a'} -> {args.out}")
    if args.covariates:
        if not args.columns_from:
            ap.error("--covariates needs --columns-from")
        cols = [c for c in pd.read_csv(args.columns_from, nrows=1).columns
                if c not in ("site_id", "lat", "lon", "biomass_kg_ha")]
        X, miss = build_prediction_table(grid, resolve_covariate_builder(), cols, args.reference_date)
        X.to_csv(args.covariates)
        print(f"covariates -> {args.covariates}; columns with >0 missing:\n{miss[miss > 0].round(3).to_string()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
