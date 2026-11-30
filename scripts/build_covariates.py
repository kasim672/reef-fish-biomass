#!/usr/bin/env python
"""Extract covariates for every site and write data/derived/covariates.csv and covariates_units.csv.

    python scripts/build_covariates.py [--sources erddap coast population] [--sentinel] [--limit N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.covariates.build import build_covariates, read_config, units_table  # noqa: E402
from src.surveys.load import load_sites  # noqa: E402


def assemble(sites: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Join the (possibly partial) ERDDAP table with coast distance, population and Sentinel-2 metrics for all sites."""
    from src.covariates import build as cb, erddap

    erddap.CACHE_ONLY = True  # use only the responses cached under data/raw/erddap; no network access
    session = cb.make_session()
    rows = [cb._erddap_row(r, cfg, ROOT / "data" / "raw", session) for r in sites.itertuples(index=False)]
    ed = pd.DataFrame(rows).set_index("site_id")
    ed = ed.dropna(subset=["sst_mean_c", "chl_mean_mg_m3", "gebco_depth_m"], how="any")
    parts = [ed]
    parts.append(build_covariates(sites[sites["site_id"].isin(ed.index)], ROOT, sources=("coast", "population")))
    s2 = ROOT / "data" / "raw" / "s2_metrics.csv"
    if s2.exists():
        parts.append(pd.read_csv(s2, index_col="site_id"))
    out = pd.concat(parts, axis=1)
    out = out.loc[ed.index.intersection(out.index)]  # keep sites that have ERDDAP data
    out.index.name = "site_id"
    return out


def bulk_coast_population(sites: pd.DataFrame, cfg: dict, cache: Path) -> pd.DataFrame:
    """Distance to coast and population for all sites; cached because the raster reads take several minutes."""
    if cache.exists():
        return pd.read_csv(cache, index_col="site_id")
    cp = build_covariates(sites, ROOT, sources=("coast", "population"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cp.to_csv(cache)
    return cp


def assemble_bulk(sites: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Covariates for all sites: SST, chlorophyll-a and GEBCO sampled from the local grids, coast, population,
    and Sentinel-2 metrics for the subset in data/raw/s2_metrics.csv."""
    from src.covariates.grids import grid_covariates

    grids = grid_covariates(sites, ROOT, max_km=cfg.get("grids", {}).get("max_cell_distance_km", 30.0))
    cp = bulk_coast_population(sites, cfg, ROOT / "data" / "raw" / "coast_population.csv")
    parts = [grids, cp]
    s2 = ROOT / "data" / "raw" / "s2_metrics.csv"
    if s2.exists():
        parts.append(pd.read_csv(s2, index_col="site_id"))
    out = pd.concat(parts, axis=1).loc[grids.index]
    out.index.name = "site_id"
    return out


def write(cov: pd.DataFrame, cfg: dict, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cov.to_csv(out)
    units_table().to_csv(ROOT / cfg["units_output"], index=False)
    print(f"{len(cov)} sites, {cov.shape[1]} covariates -> {out}")
    print(cov.isna().mean().round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="*", default=["erddap", "coast", "population"])
    ap.add_argument("--sentinel", action="store_true", help="add Sentinel-2 metrics for the configured subset")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N sites (testing)")
    ap.add_argument("--deadline-min", type=float, default=None, help="stop ERDDAP extraction after this many minutes")
    ap.add_argument("--out", default=None, help="output CSV (default: the path in configs/covariates.yaml)")
    ap.add_argument("--assemble", action="store_true", help="combine data/raw/erddap_partial.csv, coast, population and data/raw/s2_metrics.csv")
    ap.add_argument("--bulk", action="store_true", help="sample the local grids (scripts/download_grids.py) at all sites")
    ap.add_argument("--reverse", action="store_true", help="process sites from the end of the priority list (second worker)")
    ap.add_argument("--merge", action="store_true", help="merge into the existing covariates.csv instead of overwriting")
    a = ap.parse_args()
    cfg = read_config()
    sites = load_sites(ROOT, level="site")
    if a.limit:
        sites = sites.head(a.limit)
    if a.bulk:
        write(assemble_bulk(sites, cfg), cfg, ROOT / (a.out or cfg["output"]))
        return
    if a.assemble:
        cov = assemble(sites, cfg)
        write(cov, cfg, ROOT / (a.out or cfg["output"]))
        return
    cov = build_covariates(sites, ROOT, sources=tuple(a.sources), sentinel=a.sentinel, reverse=a.reverse,
                           deadline=time.time() + 60 * a.deadline_min if a.deadline_min else None)
    out = ROOT / (a.out or cfg["output"])
    if a.merge and out.exists():
        old = pd.read_csv(out, index_col="site_id")
        cov = cov.combine_first(old)[list(dict.fromkeys(list(old.columns) + list(cov.columns)))]
    out.parent.mkdir(parents=True, exist_ok=True)
    cov.to_csv(out)
    units_table().to_csv(ROOT / cfg["units_output"], index=False)
    print(f"{len(cov)} sites, {cov.shape[1]} covariates -> {out}")
    print(cov.isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
