"""Prediction grid for reef areas along the Saudi Red Sea coast.

Reef mask
---------
No open, login-free reef polygon layer is bundled. Two modes are supported:

1. `reef_polygons`: any vector file readable by geopandas (for example a coral reef
   extent layer that the user downloaded). Grid cells inside the polygons are kept.
2. Depth proxy (default): cells with GEBCO elevation between -max_depth_m and -min_depth_m,
   within `max_distance_to_land_km` of Saudi Arabian land and closer to Saudi land than to
   any other country's land. This selects shallow water near the coast. It includes sand,
   seagrass and rubble as well as reef, so it over-states reef area. Predictions on it are
   predictions for shallow coastal cells, not for mapped reef.

Bathymetry: GEBCO_2020 (15 arc-second) or any gridded elevation file in metres, negative
below sea level, read from NetCDF3 (.nc via scipy) or GeoTIFF.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088
# Azimuthal equidistant projection centred on the Saudi Red Sea coast; distances from the centre are exact,
# and the distortion over this area is small relative to the 40 km distance threshold.
_AEQD = "+proj=aeqd +lat_0=22.5 +lon_0=38.5 +datum=WGS84 +units=m"


def load_elevation(path: str | Path, bbox: tuple[float, float, float, float] | None = None
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read elevation (m, negative below sea level). Returns (lat 1-D ascending, lon 1-D ascending,
    elevation 2-D with shape (lat, lon)). `bbox` is (lat_min, lat_max, lon_min, lon_max)."""
    p = Path(path)
    if p.suffix.lower() in (".nc", ".nc4"):
        import xarray as xr
        ds = xr.open_dataset(p, engine="scipy" if p.suffix.lower() == ".nc" else None)
        var = "elevation" if "elevation" in ds else next(iter(ds.data_vars))
        da = ds[var]
        lat_name = next(n for n in da.dims if n.lower().startswith("lat"))
        lon_name = next(n for n in da.dims if n.lower().startswith("lon"))
        da = da.transpose(lat_name, lon_name).sortby(lat_name).sortby(lon_name)
        lat, lon, elev = da[lat_name].values, da[lon_name].values, da.values.astype(float)
    elif p.suffix.lower() in (".tif", ".tiff"):
        import rasterio
        with rasterio.open(p) as src:
            elev = src.read(1).astype(float)
            if src.nodata is not None:
                elev[elev == src.nodata] = np.nan
            rows, cols = np.arange(src.height), np.arange(src.width)
            lon = src.xy(np.zeros_like(cols), cols)[0]
            lat = src.xy(rows, np.zeros_like(rows))[1]
        lat, lon = np.asarray(lat), np.asarray(lon)
        if lat[0] > lat[-1]:
            lat, elev = lat[::-1], elev[::-1]
    else:
        raise ValueError(f"unsupported elevation file type {p.suffix!r}")
    if bbox is not None:
        la0, la1, lo0, lo1 = bbox
        ki, kj = (lat >= la0) & (lat <= la1), (lon >= lo0) & (lon <= lo1)
        lat, lon, elev = lat[ki], lon[kj], elev[np.ix_(ki, kj)]
    return lat, lon, elev


def depth_candidates(lat: np.ndarray, lon: np.ndarray, elev: np.ndarray, min_depth_m: float,
                     max_depth_m: float, step: int = 1) -> pd.DataFrame:
    """Cells with min_depth_m <= depth <= max_depth_m (depth = -elevation, positive down).
    `step` subsamples the grid to coarsen the resolution."""
    if min_depth_m < 0 or max_depth_m <= min_depth_m:
        raise ValueError("need 0 <= min_depth_m < max_depth_m")
    la, lo = lat[::step], lon[::step]
    depth = -elev[::step, ::step]
    ii, jj = np.nonzero(np.isfinite(depth) & (depth >= min_depth_m) & (depth <= max_depth_m))
    return pd.DataFrame({"lat": la[ii], "lon": lo[jj], "depth_m": depth[ii, jj],
                         "i": ii * step, "j": jj * step})


def _project(lon: np.ndarray, lat: np.ndarray):
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", _AEQD, always_xy=True).transform(lon, lat)


def load_land(countries_zip: str | Path, iso_a3: str = "SAU"):
    """Return (target_land, other_land) shapely geometries in the projected CRS (metres), simplified to 500 m."""
    import geopandas as gpd
    from shapely.geometry import box as _box
    from shapely.ops import unary_union
    gdf = gpd.read_file(f"zip://{countries_zip}" if str(countries_zip).endswith(".zip") else countries_zip)
    col = "ADM0_A3" if "ADM0_A3" in gdf.columns else "ISO_A3"
    gdf = gdf.to_crs(_AEQD)
    target = gdf[gdf[col] == iso_a3]
    if target.empty:
        raise ValueError(f"country {iso_a3!r} not found in {countries_zip}")
    # Other land is limited to the neighbourhood to keep the geometry small.
    box = target.total_bounds
    near = gdf[(gdf[col] != iso_a3) & gdf.intersects(
        _box(box[0] - 5e5, box[1] - 5e5, box[2] + 5e5, box[3] + 5e5))]
    simp = lambda g: unary_union(g.geometry.simplify(500.0))
    return simp(target), (simp(near) if len(near) else None)


def assign_by_land_distance(cand: pd.DataFrame, target_land, other_land, max_km: float) -> pd.DataFrame:
    """Keep candidates within max_km of target land and no farther from it than from other land."""
    import shapely
    x, y = _project(cand["lon"].to_numpy(), cand["lat"].to_numpy())
    pts = shapely.points(x, y)
    d_t = shapely.distance(pts, target_land) / 1000.0
    d_o = shapely.distance(pts, other_land) / 1000.0 if other_land is not None else np.full(len(cand), np.inf)
    keep = (d_t <= max_km) & (d_t <= d_o)
    out = cand.loc[keep].copy()
    out["dist_to_land_km"] = d_t[keep]
    return out


def apply_reef_polygons(cand: pd.DataFrame, polygons: str | Path, buffer_m: float = 0.0) -> pd.DataFrame:
    """Keep candidates inside the polygons of a vector file (any CRS)."""
    import geopandas as gpd
    polys = gpd.read_file(polygons).to_crs("EPSG:4326")
    if buffer_m > 0:
        polys = polys.to_crs(_AEQD).buffer(buffer_m).to_crs("EPSG:4326")
        polys = gpd.GeoDataFrame(geometry=polys, crs="EPSG:4326")
    pts = gpd.GeoDataFrame(cand, geometry=gpd.points_from_xy(cand["lon"], cand["lat"]), crs="EPSG:4326")
    hit = gpd.sjoin(pts, polys[["geometry"]], how="inner", predicate="within")
    return cand.loc[cand.index.intersection(hit.index.unique())].copy()


def make_reef_grid(elevation_path: str | Path, countries_zip: str | Path, *, min_depth_m: float = 0.5,
                   max_depth_m: float = 30.0, max_distance_to_land_km: float = 40.0, iso_a3: str = "SAU",
                   reef_polygons: str | Path | None = None, step: int = 1,
                   bbox: tuple[float, float, float, float] = (16.3, 29.6, 34.2, 43.0)) -> pd.DataFrame:
    """Build the prediction grid. Columns: site_id, lat, lon, depth_m, dist_to_land_km, mask_source."""
    lat, lon, elev = load_elevation(elevation_path, bbox)
    cand = depth_candidates(lat, lon, elev, min_depth_m, max_depth_m, step)
    target, other = load_land(countries_zip, iso_a3)
    cand = assign_by_land_distance(cand, target, other, max_distance_to_land_km)
    source = "depth_proxy"
    if reef_polygons is not None:
        cand = apply_reef_polygons(cand, reef_polygons)
        source = "reef_polygons+depth_proxy"
    cand = cand.sort_values(["lat", "lon"], ignore_index=True)
    cand["site_id"] = [f"g{i:07d}" for i in range(len(cand))]
    cand["mask_source"] = source
    return cand[["site_id", "lat", "lon", "depth_m", "dist_to_land_km", "mask_source"]]


def build_prediction_table(grid: pd.DataFrame, covariate_fn: Callable[[pd.DataFrame], pd.DataFrame],
                           columns: Sequence[str], reference_date: str, chunk_size: int = 5000
                           ) -> tuple[pd.DataFrame, pd.Series]:
    """Covariates for grid cells through the covariate builder (src.covariates.build).

    `covariate_fn(sites)` receives a DataFrame with site_id, lat, lon, depth_m and survey_date
    and must return a DataFrame indexed by site_id. Returns (X, missing_fraction) where X has
    exactly `columns`, in order. A column the builder did not return is an error, because a
    model trained on it cannot be applied.
    """
    parts = []
    for start in range(0, len(grid), chunk_size):
        chunk = grid.iloc[start:start + chunk_size][["site_id", "lat", "lon", "depth_m"]].copy()
        chunk["survey_date"] = pd.Timestamp(reference_date)
        cov = covariate_fn(chunk)
        if cov.index.name != "site_id" and "site_id" in cov.columns:
            cov = cov.set_index("site_id")
        parts.append(cov.reindex(pd.Index(chunk["site_id"].to_numpy(), name="site_id")))
    cov_all = pd.concat(parts)
    absent = [c for c in columns if c not in cov_all.columns]
    if absent:
        raise ValueError(f"covariate builder did not return columns {absent}")
    X = cov_all[list(columns)]
    return X, X.isna().mean()


def extrapolation_fraction(X_train: pd.DataFrame, X_new: pd.DataFrame, trim: float = 0.0) -> pd.Series:
    """Per grid cell, the fraction of covariates outside the training range [q(trim), q(1 - trim)].
    A cell with a high fraction is an extrapolation and its prediction is less reliable."""
    lo, hi = X_train.quantile(trim), X_train.quantile(1 - trim)
    outside = (X_new[X_train.columns] < lo) | (X_new[X_train.columns] > hi)
    return outside.mean(axis=1)


def grid_cell_area_km2(lat: np.ndarray, res_deg_lat: float, res_deg_lon: float) -> np.ndarray:
    """Area of a lat-lon cell in km2 (spherical earth)."""
    return (EARTH_RADIUS_KM ** 2) * np.deg2rad(res_deg_lat) * np.deg2rad(res_deg_lon) * np.cos(np.deg2rad(lat))
