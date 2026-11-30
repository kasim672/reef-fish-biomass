"""Sample locally stored grids (scripts/download_grids.py) at the survey sites.

SST and chlorophyll-a are time slices of the MODIS Aqua monthly composites at 0.125 degrees (every 5th month).
GEBCO_2020 is sub-sampled to 0.025 degrees. Sites on masked cells (coast, reef flats) take the nearest cell with
valid data within `max_km`; sites with none stay NaN. Statistics are named like the per-point covariates.
"""
from __future__ import annotations

from pathlib import Path

import warnings

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0088


def _open(path: Path) -> xr.Dataset:
    return xr.open_dataset(path, engine="scipy")


def load_series(folder: Path, var: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (months, lat, lon, values[T, lat, lon]) from the NetCDF slices in `folder`, sorted by time."""
    files = sorted(folder.glob("*.nc"))
    if not files:
        raise FileNotFoundError(f"no NetCDF files in {folder}; run scripts/download_grids.py")
    arrays, months = [], []
    lat = lon = None
    for f in files:
        with _open(f) as d:
            arrays.append(d[var].isel(time=0).to_numpy().astype("float32"))
            months.append(int(pd.Timestamp(d["time"].values[0]).month))
            lat, lon = d["latitude"].to_numpy(), d["longitude"].to_numpy()
    return np.array(months), lat, lon, np.stack(arrays)


def nearest_valid_cells(lat_sites, lon_sites, lat_grid, lon_grid, valid: np.ndarray, max_km: float):
    """Index (row, col) of the nearest valid cell for each site and the distance in km (NaN beyond `max_km`)."""
    rr, cc = np.nonzero(valid)
    pts = np.deg2rad(np.c_[lat_grid[rr], lon_grid[cc]])
    tree = BallTree(pts, metric="haversine")
    dist, idx = tree.query(np.deg2rad(np.c_[lat_sites, lon_sites]), k=1)
    dist_km = dist.ravel() * EARTH_RADIUS_KM
    row, col = rr[idx.ravel()], cc[idx.ravel()]
    ok = dist_km <= max_km
    return np.where(ok, row, -1), np.where(ok, col, -1), np.where(ok, dist_km, np.nan)


def series_stats(months: np.ndarray, series: np.ndarray) -> dict[str, np.ndarray]:
    """Mean, SD and seasonal range over time for series[T, n_sites] (NaN-aware)."""
    with warnings.catch_warnings():  # all-NaN columns are sites without a valid cell and stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(series, axis=0)
        sd = np.nanstd(series, axis=0, ddof=1)
        clim = np.stack([np.nanmean(series[months == m], axis=0) for m in range(1, 13) if (months == m).any()])
        return {"mean": mean, "sd": sd, "seasonal_range": np.nanmax(clim, axis=0) - np.nanmin(clim, axis=0)}


def sample_series(folder: Path, var: str, sites: pd.DataFrame, max_km: float = 30.0, min_valid_frac: float = 0.5) -> pd.DataFrame:
    """Statistics of one monthly product at each site. Columns: mean, sd, seasonal_range, cell_distance_km."""
    months, lat, lon, vals = load_series(folder, var)
    valid = np.isfinite(vals).mean(axis=0) >= min_valid_frac
    row, col, dist = nearest_valid_cells(sites["lat"].to_numpy(), sites["lon"].to_numpy(), lat, lon, valid, max_km)
    found = row >= 0
    series = np.full((vals.shape[0], len(sites)), np.nan, dtype="float64")
    series[:, found] = vals[:, row[found], col[found]]
    with np.errstate(all="ignore"):
        stats = series_stats(months, series)
    out = pd.DataFrame(stats, index=sites["site_id"].to_numpy())
    out.loc[~found, :] = np.nan
    out["cell_distance_km"] = dist
    return out


def load_gebco(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate the longitude chunks. Returns (lat, lon, elevation[lat, lon]) in metres, positive up."""
    parts = []
    for f in sorted(folder.glob("gebco_*.nc"), key=lambda p: int(p.stem.split("_")[1])):
        with _open(f) as d:
            parts.append((d["latitude"].to_numpy(), d["longitude"].to_numpy(), d["elevation"].to_numpy().astype("float32")))
    if not parts:
        raise FileNotFoundError(f"no GEBCO chunks in {folder}")
    lat = parts[0][0]
    lon = np.concatenate([p[1] for p in parts])
    return lat, lon, np.concatenate([p[2] for p in parts], axis=1)


def sample_gebco(folder: Path, sites: pd.DataFrame, window: int = 1) -> pd.DataFrame:
    """Depth (m, positive down) of the cell containing each site and the SD of elevation in a (2*window+1)^2 window."""
    lat, lon, elev = load_gebco(folder)
    la, lo = sites["lat"].to_numpy(), sites["lon"].to_numpy()
    i = np.abs(lat[None, :] - la[:, None]).argmin(axis=1)
    j = np.abs(lon[None, :] - lo[:, None]).argmin(axis=1)
    depth = -elev[i, j].astype("float64")
    rug = np.empty(len(sites))
    for k, (a, b) in enumerate(zip(i, j)):
        w = elev[max(a - window, 0): a + window + 1, max(b - window, 0): b + window + 1]
        rug[k] = float(np.std(w))
    inside = (la >= lat.min() - 0.02) & (la <= lat.max() + 0.02) & (lo >= lon.min() - 0.02) & (lo <= lon.max() + 0.02)
    depth[~inside] = np.nan
    rug[~inside] = np.nan
    return pd.DataFrame({"gebco_depth_m": depth, "gebco_rugosity_m": rug}, index=sites["site_id"].to_numpy())


def grid_covariates(sites: pd.DataFrame, root: Path, max_km: float = 30.0) -> pd.DataFrame:
    """SST, chlorophyll-a and GEBCO covariates for all sites from the grids under data/raw/grids/."""
    g = Path(root) / "data" / "raw" / "grids"
    sst = sample_series(g / "sst", "sstMasked", sites, max_km)
    chl = sample_series(g / "chl", "chlorophyll", sites, max_km)
    bat = sample_gebco(g / "gebco", sites)
    out = pd.DataFrame({
        "sst_mean_c": sst["mean"], "sst_sd_c": sst["sd"], "sst_seasonal_range_c": sst["seasonal_range"],
        "chl_mean_mg_m3": chl["mean"], "chl_sd_mg_m3": chl["sd"],
    })
    out = out.join(bat)
    out["sst_cell_distance_km"] = sst["cell_distance_km"]
    out["chl_cell_distance_km"] = chl["cell_distance_km"]
    out.index.name = "site_id"
    return out
