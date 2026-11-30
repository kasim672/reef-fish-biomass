"""Cross-validate the biomass models and write result tables.

Real data (needs the survey and covariate modules):
    python scripts/fit_models.py --config configs/model.yaml --out results/model

From a prepared CSV with site_id, lat, lon, biomass_kg_ha and one column per covariate:
    python scripts/fit_models.py --table data/processed/site_table.csv --out results/model

Smoke run on synthetic data (writes to a temporary directory, never to results/):
    python scripts/fit_models.py --synthetic --models glm_lognormal rf
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.model.config import load_config  # noqa: E402
from src.model.cv import assign_blocks  # noqa: E402
from src.model.metadata import run_metadata, write_metadata  # noqa: E402
from src.model.models import MODEL_NAMES  # noqa: E402
from src.model.blocks import resolve_block_km  # noqa: E402
from src.model.workflow import (build_aoa, build_table, fit_and_predict_grid,  # noqa: E402
                                run_experiment, run_red_sea_holdout, save_tables)


def _load_real(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    if args.table:
        t = pd.read_csv(args.table)
        sites = t[["site_id", "lat", "lon", "biomass_kg_ha"]]
        cov = t.drop(columns=["lat", "lon", "biomass_kg_ha"]).set_index("site_id")
        return sites, cov
    from src.covariates.build import load_covariates
    from src.surveys.load import load_sites
    return load_sites(level="site"), load_covariates()  # cached data/derived/covariates.csv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "model.yaml"))
    ap.add_argument("--table", help="CSV with site_id, lat, lon, biomass_kg_ha and covariate columns")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic data (smoke test only)")
    ap.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    ap.add_argument("--grid", help="grid covariate CSV (index column site_id) to predict, see make_prediction_grid.py")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--red-sea-holdout", action="store_true",
                    help="also fit on sites outside the Red Sea box and predict the sites inside it (cv.holdout in the config)")
    ap.add_argument("--block-size-from", choices=["fixed", "variogram_response", "variogram_residual"],
                    help="override cv.block_size_from")
    ap.add_argument("--dry-run", action="store_true", help="build the design matrix, blocks and fold sizes; fit nothing")
    ap.add_argument("--seeds", nargs="+", type=int, help="override cv.seeds")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.seeds:
        cfg["cv"]["seeds"] = args.seeds
    if args.block_size_from:
        cfg["cv"]["block_size_from"] = args.block_size_from
    if args.synthetic:
        from src.model.synthetic import make_synthetic_sites
        df = make_synthetic_sites(300, seed=0)
        if args.red_sea_holdout:  # synthetic strip lies inside the box: move all but 29 sites far outside it
            far = df.index[29:]
            df.loc[far, "lat"] = -20.0 + (df.loc[far, "lat"] - 16.5) / 10
            df.loc[far, "lon"] = 150.0 + (df.loc[far, "lon"] - 39.0) / 5
        sites = df[["site_id", "lat", "lon", "biomass_kg_ha"]]
        cov = df.set_index("site_id")[[c for c in df.columns if c.startswith("cov_")]]
        out = Path(args.out or tempfile.mkdtemp(prefix="reef_model_synthetic_"))
        cfg["cv"]["block_km"] = 150.0
    else:
        sites, cov = _load_real(args)
        out = Path(args.out or ROOT / "results" / "model")

    X, y, meta = build_table(sites, cov, cfg)
    print(f"{len(y)} sites, {X.shape[1]} covariates: {list(X.columns)}")
    if args.grid:  # fail before any fitting if the grid lacks a model covariate
        absent = [c for c in X.columns if c not in pd.read_csv(args.grid, nrows=0).columns]
        if absent:
            ap.error(f"--grid file lacks the model covariates {absent}")
        print(f"grid file has all {X.shape[1]} model covariates")
    if args.dry_run:
        import json

        from src.model.workflow import describe_design
        d = describe_design(X, y, meta, cfg)
        text = json.dumps(d, indent=1)
        print(text)
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / "design_summary.json").write_text(text)
        return 0
    tables = run_experiment(X, y, meta, cfg, tuple(args.models))
    block_km = resolve_block_km(cfg, X, y, meta)
    if args.red_sea_holdout:
        tables["red_sea_holdout"] = run_red_sea_holdout(X, y, meta, cfg, tuple(args.models))
    if args.grid:
        grid_X = pd.read_csv(args.grid, index_col="site_id")
        blocks = assign_blocks(meta["lat"].to_numpy(), meta["lon"].to_numpy(), block_km)
        aoa = None
        if cfg.get("aoa", {}).get("enabled", True):
            aoa = build_aoa(X, meta, tables["importance"], cfg["cv"]["n_splits"], block_km)
            print("AOA:", aoa.summary(grid_X[list(X.columns)]))
        tables["grid_predictions"] = fit_and_predict_grid(X, y, blocks, grid_X, cfg, aoa=aoa).reset_index()
    data = {"sites": ROOT / "data/derived/sites.csv", "covariates": ROOT / "data/derived/covariates.csv",
            "table": args.table, "grid": args.grid, "config": args.config}
    if args.synthetic:
        data = {"config": args.config}
    meta = run_metadata(cfg, ROOT, cfg["cv"]["seeds"], data, command=sys.argv if argv is None else ["fit_models.py", *argv],
                        extra={"synthetic": bool(args.synthetic), "n_sites": int(len(y)), "covariates": list(X.columns),
                               "models": list(args.models), "block_km": float(block_km)})
    for p in [*save_tables(tables, out), write_metadata(meta, out)]:
        print("wrote", p)
    print(tables["cv"].groupby(["model", "scheme"])[["rmse", "r2"]].mean().round(3).to_string())
    if args.synthetic:
        print("SYNTHETIC DATA: these numbers say nothing about reef fish.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
