"""Grid covariates on small synthetic rasters and land. Nothing here is real data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.covariates import build as cb
from src.covariates import geo, grids
from src.covariates.prediction_grid import (GRID_COLUMNS, as_sites, build_grid_covariates, coast_distance_km,
                                            coverage_summary, tile_land)

LAT = np.array([10.5, 10.0, 9.5])
LON = np.array([40.0, 40.5, 41.0])


def _land():
    import geopandas as gpd
    from shapely.geometry import box

    return gpd.GeoDataFrame(geometry=[box(41.2, 9.0, 41.6, 11.0), box(30.0, 9.0, 30.4, 11.0)], crs="EPSG:4326")


def _grid():
    return pd.DataFrame({"site_id": ["g0", "g1", "g2", "g3"], "lat": [9.6, 10.0, 10.4, 10.0],
                         "lon": [40.1, 40.5, 40.9, 41.0], "depth_m": [5.0, 10.0, 15.0, 20.0]})


@pytest.fixture
def root(tmp_path):
    """A repository root with synthetic SST, chlorophyll-a, GEBCO, land and population files."""
    g = tmp_path / "data/raw/grids"
    for var, folder, base in (("sstMasked", "sst", 25.0), ("chlorophyll", "chl", 0.3)):
        (g / folder).mkdir(parents=True)
        for m in range(1, 13):
            v = np.full((1, 3, 3), base + 0.1 * m, dtype="float32")
            ds = xr.Dataset({var: (("time", "latitude", "longitude"), v)},
                            coords={"time": [np.datetime64(f"2010-{m:02d}-16")], "latitude": LAT, "longitude": LON})
            ds.to_netcdf(g / folder / f"2010-{m:02d}.nc", engine="scipy")
    (g / "gebco").mkdir()
    elev = np.array([[-5.0, -10.0, -20.0], [-6.0, -12.0, -22.0], [-7.0, -14.0, -24.0]], dtype="float32")
    xr.Dataset({"elevation": (("latitude", "longitude"), elev)}, coords={"latitude": LAT, "longitude": LON}) \
        .to_netcdf(g / "gebco/gebco_0.nc", engine="scipy")
    (tmp_path / "data/raw/naturalearth").mkdir(parents=True)
    land = _land()
    land.to_file(tmp_path / "data/raw/naturalearth/land.shp")
    import shutil
    shutil.make_archive(str(tmp_path / "data/raw/naturalearth/land"), "zip", tmp_path / "data/raw/naturalearth")
    import rasterio
    from rasterio.transform import from_origin

    (tmp_path / "data/raw/worldpop").mkdir()
    arr = np.zeros((300, 300), dtype="float32")
    arr[150, 150] = 500.0
    with rasterio.open(tmp_path / "data/raw/worldpop/sau_ppp_2020_1km.tif", "w", driver="GTiff", height=300, width=300,
                       count=1, dtype="float32", crs="EPSG:4326", transform=from_origin(39.0, 12.0, 0.01, 0.01),
                       nodata=-99999.0) as ds:
        ds.write(arr, 1)
    return tmp_path


def _cfg():
    cfg = cb.read_config()
    cfg["land"] = {"files": ["data/raw/naturalearth/land.zip"]}
    cfg["population"] = {**cfg["population"], "country_iso3": {"Saudi Arabia": "sau"}}
    return cfg


def test_as_sites_adds_country_and_rejects_duplicates():
    s = as_sites(_grid())
    assert list(s.columns) == ["site_id", "lat", "lon", "country"] and set(s["country"]) == {"Saudi Arabia"}
    with pytest.raises(ValueError, match="duplicated"):
        as_sites(pd.concat([_grid(), _grid()]))
    with pytest.raises(ValueError, match="missing"):
        as_sites(_grid().drop(columns="lat"))


def test_tile_land_keeps_near_polygon_and_drops_far_one():
    sub = tile_land(_land(), 10.0, 40.0, 1.0)
    assert len(sub) == 1  # the polygon at 30 E is more than 4 degrees away


def test_tiled_coast_distance_equals_direct_distance():
    land, sites = _land(), as_sites(_grid())
    tiled = coast_distance_km(sites, land, tile_deg=0.5)
    direct = [geo.distance_to_coast_km(r.lat, r.lon, land) for r in sites.itertuples()]
    assert np.allclose(tiled.to_numpy(), direct, atol=1e-9)
    assert tiled.loc["g3"] == 0.0 or tiled.loc["g3"] < 25.0


def test_grid_covariates_use_the_site_functions(root):
    grid = _grid()
    out = build_grid_covariates(grid, root, _cfg())
    assert list(out.columns) == GRID_COLUMNS and not any(c.startswith("s2_") for c in out.columns)
    sites = as_sites(grid)
    ref = grids.grid_covariates(sites, root)
    for c in ref.columns:
        assert np.allclose(out[c].to_numpy(), ref[c].to_numpy(), equal_nan=True), c
    pop = cb.population_covariates(sites, _cfg(), root)
    assert np.allclose(out[["pop_50km", "pop_gravity_100km"]].to_numpy(), pop.to_numpy())
    assert out["sst_mean_c"].iloc[0] == pytest.approx(25.65)
    assert out.index.name == "site_id" and len(out) == 4


def test_coverage_summary_ranges_and_missing_values():
    site = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})
    grid = pd.DataFrame({"a": [0.0, 2.0, np.nan, 4.0], "c": [1.0, 1.0, 1.0, 1.0]})
    s = coverage_summary(grid, site)
    assert s["n_cells"] == 4 and s["covariates"]["a"]["n_missing"] == 1
    assert s["covariates"]["a"]["share_outside_site_range"] == pytest.approx(2 / 3, abs=1e-3)
    assert "site_min" not in s["covariates"]["c"]
