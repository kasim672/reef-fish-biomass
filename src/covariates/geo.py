"""Distance to coast and gridded human population covariates."""
from __future__ import annotations

from pathlib import Path

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between points (degrees). Arguments broadcast."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def load_land(paths):
    """Read Natural Earth land polygons into one GeoDataFrame (EPSG:4326)."""
    import geopandas as gpd
    import pandas as pd

    frames = [gpd.read_file(f"zip://{p}") for p in paths if Path(p).exists()]
    if not frames:
        raise FileNotFoundError("no land polygon files found")
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")


def distance_to_coast_km(lat: float, lon: float, land, search_deg: float = 3.0) -> float:
    """Distance in km from a point to the nearest land polygon edge, using a local azimuthal
    equidistant projection. Returns 0 if the point is on land and NaN if no land lies within
    `search_deg` degrees (an upper bound of about 330 km is then reported as the search limit)."""
    import geopandas as gpd
    from shapely.geometry import Point, box

    near = land[land.intersects(box(lon - search_deg, lat - search_deg, lon + search_deg, lat + search_deg))]
    if near.empty:
        return float(search_deg * 111.0)
    crs = f"+proj=aeqd +lat_0={lat} +lon_0={lon} +units=m +datum=WGS84"
    proj = gpd.GeoSeries(near.geometry, crs="EPSG:4326").to_crs(crs)
    d = proj.distance(Point(0, 0)).min()
    return float(d / 1000.0)


def population_stats(lat: float, lon: float, raster_path: str | Path, radius_km: float, gravity_radius_km: float) -> dict:
    """Population within `radius_km` (people) and a gravity index sum(pop_i / d_i**2) within
    `gravity_radius_km` (people per km^2), from a WorldPop-style raster of people per cell.
    d_i is floored at 1 km."""
    import rasterio
    from rasterio.windows import Window

    half = gravity_radius_km / 111.0 + 0.02
    with rasterio.open(raster_path) as ds:
        r0, c0 = ds.index(lon - half, lat + half)  # integer window so cells are not resampled
        r1, c1 = ds.index(lon + half, lat - half)
        win = Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
        arr = ds.read(1, window=win, boundless=True, fill_value=0, masked=False).astype("float64")
        tr = ds.window_transform(win)
        nodata = ds.nodata
    if nodata is not None:
        arr[arr == nodata] = 0.0
    arr[arr < 0] = 0.0
    rows, cols = np.indices(arr.shape)
    lons, lats = tr @ (cols + 0.5, rows + 0.5)
    d = haversine_km(lat, lon, lats, lons)
    return {
        "pop_50km": float(arr[d <= radius_km].sum()),
        "pop_gravity_100km": float((arr[d <= gravity_radius_km] / np.maximum(d[d <= gravity_radius_km], 1.0) ** 2).sum()),
    }
