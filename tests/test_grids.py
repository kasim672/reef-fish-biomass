import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.covariates import grids
from src.model.workflow import build_table, describe_design

LAT = np.array([10.5, 10.0, 9.5])  # descending, as served by ERDDAP
LON = np.array([40.0, 40.5, 41.0])


def _write_month(folder, month, value, mask_first_cell=False):
    v = np.full((1, 3, 3), value, dtype="float32")
    if mask_first_cell:
        v[0, 1, 1] = np.nan
    ds = xr.Dataset({"sstMasked": (("time", "latitude", "longitude"), v)},
                    coords={"time": [np.datetime64(f"2010-{month:02d}-16")], "latitude": LAT, "longitude": LON})
    ds.to_netcdf(folder / f"2010-{month:02d}.nc", engine="scipy")


@pytest.fixture
def sst_folder(tmp_path):
    for m in range(1, 13):
        _write_month(tmp_path, m, 20.0 + m, mask_first_cell=True)
    return tmp_path


def test_sample_series_uses_nearest_valid_cell_and_statistics(sst_folder):
    sites = pd.DataFrame({"site_id": ["a", "b"], "lat": [10.0, 30.0], "lon": [40.5, 100.0]})
    out = grids.sample_series(sst_folder, "sstMasked", sites, max_km=100.0)
    assert out.loc["a", "mean"] == pytest.approx(26.5)
    assert out.loc["a", "seasonal_range"] == pytest.approx(11.0)
    assert out.loc["a", "cell_distance_km"] > 0  # the cell under the site is masked
    assert np.isnan(out.loc["b", "mean"])  # no valid cell within 100 km


def test_sample_gebco_depth_positive_down(tmp_path):
    elev = np.array([[-5.0, -10.0, -20.0], [-6.0, -12.0, -22.0], [3.0, -14.0, -24.0]], dtype="float32")
    ds = xr.Dataset({"elevation": (("latitude", "longitude"), elev)}, coords={"latitude": LAT, "longitude": LON})
    ds.to_netcdf(tmp_path / "gebco_0.nc", engine="scipy")
    sites = pd.DataFrame({"site_id": ["a", "out"], "lat": [10.0, 50.0], "lon": [40.5, 40.5]})
    out = grids.sample_gebco(tmp_path, sites)
    assert out.loc["a", "gebco_depth_m"] == 12.0
    assert out.loc["a", "gebco_rugosity_m"] > 0
    assert np.isnan(out.loc["out", "gebco_depth_m"])


def test_missing_grid_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        grids.load_series(tmp_path, "sstMasked")


def test_describe_design_reports_folds_without_fitting():
    rng = np.random.default_rng(0)
    n = 60
    sites = pd.DataFrame({"site_id": [f"s{i}" for i in range(n)], "lat": rng.uniform(-20, -10, n),
                          "lon": rng.uniform(140, 150, n), "biomass_kg_ha": rng.uniform(10, 1000, n)})
    cov = pd.DataFrame({"sst_mean_c": rng.normal(27, 1, n), "depth": rng.uniform(1, 20, n)}, index=sites["site_id"])
    cfg = {"target": {"offset": 0.0}, "covariates": {"min_site_coverage": 0.7},
           "cv": {"n_splits": 5, "block_km": 150.0, "buffer_km": 0.0, "n_regions": 4, "seeds": [0]}}
    X, y, meta = build_table(sites, cov, cfg)
    d = describe_design(X, y, meta, cfg)
    assert d["n_sites"] == n and d["n_covariates"] == 2 and d["missing_values_in_X"] == 0
    for scheme in ("random_seed0", "spatial_block_seed0", "leave_region_out_seed0"):
        folds = d["folds"][scheme]
        assert sum(f["test"] for f in folds) == n
        assert all(f["train"] + f["test"] <= n for f in folds)
