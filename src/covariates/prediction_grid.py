"""Covariates of the prediction grid, built with the same functions as the site covariates.

The grid cells are treated as sites: SST, chlorophyll-a and GEBCO come from `grids.grid_covariates`, population
from `build.population_covariates`, and distance to coast from `geo.distance_to_coast_km`. Only the land
polygons handed to the last function are pre-selected per tile, which gives the same distance (see
`tile_land`) and avoids reading all of the polygons for every cell. Sentinel-2 columns are not built for the
grid (docs/data_card.md): the models do not use them, because they cover 34 of 1,376 sites.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.covariates import build as cb
from src.covariates import geo, grids

GRID_COUNTRY = "Saudi Arabia"
# Columns of data/derived/covariates.csv that the grid reproduces, in that order.
GRID_COLUMNS = [c for c in cb.COVARIATE_UNITS if not c.startswith("s2_")]
SEARCH_DEG = 3.0  # search box of geo.distance_to_coast_km


def as_sites(grid: pd.DataFrame, country: str = GRID_COUNTRY) -> pd.DataFrame:
    """Grid cells in the layout of the site table (site_id, lat, lon, country)."""
    need = {"site_id", "lat", "lon"} - set(grid.columns)
    if need:
        raise ValueError(f"grid is missing columns {sorted(need)}")
    if grid["site_id"].duplicated().any():
        raise ValueError("grid has duplicated site_id values")
    out = grid[["site_id", "lat", "lon"]].copy()
    out["country"] = country
    return out.reset_index(drop=True)


def tile_land(land, lat: float, lon: float, tile_deg: float, search_deg: float = SEARCH_DEG):
    """Land polygons reduced to the tile with corner (lat, lon) and side `tile_deg`, enlarged by the search box of
    `geo.distance_to_coast_km` (`search_deg`) and by one more tile. Polygons are clipped to that window.

    A cell of the tile finds the same nearest land as with the full table as long as that land lies within
    `search_deg` of the cell: the clip edges are at least `search_deg` + `tile_deg` away in degrees from every cell of
    the tile, so a clip edge can only be the nearest feature when the true nearest land is farther than that.
    Grid cells lie within 40 km of land, far inside this limit."""
    from shapely.geometry import box

    m = search_deg + tile_deg
    window = box(lon - m, lat - m, lon + tile_deg + m, lat + tile_deg + m)
    sub = land[land.intersects(window)]
    return sub.set_geometry(sub.geometry.intersection(window))


def coast_distance_km(sites: pd.DataFrame, land, tile_deg: float = 1.0) -> pd.Series:
    """`geo.distance_to_coast_km` for every site, with the land table reduced once per tile of `tile_deg`."""
    lat, lon = sites["lat"].to_numpy(), sites["lon"].to_numpy()
    ti, tj = np.floor(lat / tile_deg).astype(int), np.floor(lon / tile_deg).astype(int)
    out = np.full(len(sites), np.nan)
    for key in sorted(set(zip(ti, tj))):
        idx = np.nonzero((ti == key[0]) & (tj == key[1]))[0]
        sub = tile_land(land, key[0] * tile_deg, key[1] * tile_deg, tile_deg)
        for k in idx:
            out[k] = geo.distance_to_coast_km(lat[k], lon[k], sub, SEARCH_DEG)
    return pd.Series(out, index=sites["site_id"].to_numpy(), name="dist_coast_km")


def build_grid_covariates(grid: pd.DataFrame, root: str | Path, cfg: dict | None = None) -> pd.DataFrame:
    """Covariate table of the grid cells, indexed by site_id, with the non-Sentinel-2 columns of the site table."""
    root = Path(root)
    cfg = cfg or cb.read_config(root / "configs" / "covariates.yaml")
    sites = as_sites(grid)
    gr = grids.grid_covariates(sites, root, max_km=cfg.get("grids", {}).get("max_cell_distance_km", 30.0))
    land = geo.load_land([root / p for p in cfg["land"]["files"]])
    coast = coast_distance_km(sites, land).to_frame()
    pop = cb.population_covariates(sites, cfg, root)
    out = pd.concat([gr, coast, pop], axis=1)[GRID_COLUMNS]
    out.index.name = "site_id"
    return out


def coverage_summary(grid_cov: pd.DataFrame, site_cov: pd.DataFrame) -> dict:
    """Missing share of each grid covariate and its range against the site covariates.

    `share_outside_site_range` is the share of non-missing grid cells outside [min, max] of the site values."""
    res = {"n_cells": int(len(grid_cov)), "n_sites": int(len(site_cov)), "covariates": {}}
    for c in grid_cov.columns:
        g = grid_cov[c].dropna()
        entry = {"n_missing": int(grid_cov[c].isna().sum()),
                 "missing_share": round(float(grid_cov[c].isna().mean()), 4)}
        if len(g):
            q = g.quantile([0.0, 0.5, 1.0])
            entry.update(grid_min=float(q[0.0]), grid_median=float(q[0.5]), grid_max=float(q[1.0]))
        if c in site_cov.columns and site_cov[c].notna().any():
            s = site_cov[c].dropna()
            entry.update(site_min=float(s.min()), site_median=float(s.median()), site_max=float(s.max()))
            if len(g):
                entry["share_outside_site_range"] = round(float(((g < s.min()) | (g > s.max())).mean()), 4)
        res["covariates"][c] = entry
    return res
