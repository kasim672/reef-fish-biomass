"""Tests for src/model. All data are synthetic or stubbed; no test uses real survey data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model.config import load_config
from src.model.cv import (assign_blocks, assign_regions, leave_one_region_out_splits, make_splits,
                          random_kfold_splits, spatial_block_splits)
from src.model.evaluate import cross_validate, regression_metrics, summarise
from src.model.grid import (build_prediction_table, extrapolation_fraction, grid_cell_area_km2, make_reef_grid)
from src.model.importance import cv_permutation_importance
from src.model.intervals import (QuantileHGB, SplitConformal, cross_validate_intervals, interval_coverage)
from src.model.models import MODEL_NAMES, make_model
from src.model.synthetic import make_synthetic_sites
from src.model.workflow import build_table, fit_and_predict_grid, run_experiment

COV = ["cov_0", "cov_1", "cov_2", "cov_3"]


@pytest.fixture(scope="module")
def sites():
    return make_synthetic_sites(300, seed=1)


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    c["cv"].update(seeds=[0], block_km=150.0)
    c["models"]["rf"]["n_estimators"] = 40
    c["models"]["hgb"]["max_iter"] = 60
    c["importance"]["n_repeats"] = 2
    return c


# ---------- splitters ----------

def test_random_splits_partition_all_sites():
    tests = np.concatenate([t for _, t in random_kfold_splits(50, 5, 0)])
    assert sorted(tests) == list(range(50))


def test_spatial_block_splits_never_share_a_block(sites):
    blocks = assign_blocks(sites.lat, sites.lon, 150.0)
    seen = []
    for train, test in spatial_block_splits(sites.lat, sites.lon, 5, 150.0, seed=0):
        assert set(blocks[train]).isdisjoint(blocks[test])
        assert len(set(train) & set(test)) == 0
        seen.extend(test)
    assert sorted(seen) == list(range(len(sites)))


def test_buffer_removes_nearby_training_sites(sites):
    plain = list(spatial_block_splits(sites.lat, sites.lon, 5, 150.0, seed=0, buffer_km=0))
    buff = list(spatial_block_splits(sites.lat, sites.lon, 5, 150.0, seed=0, buffer_km=50))
    assert all(len(b[0]) < len(p[0]) for b, p in zip(buff, plain))
    assert all(np.array_equal(b[1], p[1]) for b, p in zip(buff, plain))


def test_too_few_blocks_raises(sites):
    with pytest.raises(ValueError):
        list(spatial_block_splits(sites.lat, sites.lon, 5, 5000.0))


def test_leave_one_region_out(sites):
    reg = assign_regions(sites.lat.to_numpy(), 4)
    folds = list(leave_one_region_out_splits(reg))
    assert len(folds) == 4
    for train, test in folds:
        assert len(set(reg[train]) & set(reg[test])) == 0


def test_unknown_scheme_raises(sites):
    with pytest.raises(ValueError):
        make_splits("nope", sites.lat, sites.lon)


# ---------- models ----------

@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_fits_and_handles_missing(name, sites):
    X = sites[COV].copy()
    X.iloc[::17, 0] = np.nan
    y = np.log(sites.biomass_kg_ha.to_numpy())
    small = {"rf": {"n_estimators": 20}, "hgb": {"max_iter": 20}}.get(name)
    pred = make_model(name, small).fit(X, y).predict(X)
    assert pred.shape == y.shape and np.isfinite(pred).all()
    assert regression_metrics(y, pred)["r2"] > 0.1  # fits its own training data better than the mean


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        make_model("nope")


def test_fixed_seed_gives_identical_predictions(sites):
    X, y = sites[COV], np.log(sites.biomass_kg_ha.to_numpy())
    a = make_model("rf", {"n_estimators": 20}, seed=3).fit(X, y).predict(X)
    b = make_model("rf", {"n_estimators": 20}, seed=3).fit(X, y).predict(X)
    assert np.allclose(a, b, rtol=0, atol=1e-9)  # threads may reorder float sums in the last bits


def test_regression_metrics_known_values():
    m = regression_metrics([0.0, 2.0], [0.0, 0.0])
    assert m["rmse"] == pytest.approx(np.sqrt(2.0)) and m["r2"] == pytest.approx(-1.0)


# ---------- property: random CV is optimistic relative to spatial CV ----------

@pytest.mark.parametrize("name,features", [("rf", ["x_km", "y_km"] + COV), ("hgb", ["x_km", "y_km"] + COV),
                                           ("rf", COV)])
def test_random_cv_is_optimistic_relative_to_spatial_cv(name, features):
    """On data with spatial autocorrelation, random K-fold RMSE is lower than block-CV RMSE.
    Averaged over several synthetic realisations so the test does not depend on one draw."""
    gaps = []
    params = {"n_estimators": 60} if name == "rf" else {"max_iter": 80}
    for seed in range(4):
        df = make_synthetic_sites(300, seed=seed, range_km=60.0)
        X, y = df[features], np.log(df.biomass_kg_ha.to_numpy())
        r = make_splits("random", df.lat, df.lon, seed=seed)
        s = make_splits("spatial_block", df.lat, df.lon, block_km=150.0, seed=seed)
        rmse_r = summarise(y, cross_validate(name, X, y, r, params, seed)[0])["rmse"]
        rmse_s = summarise(y, cross_validate(name, X, y, s, params, seed)[0])["rmse"]
        gaps.append(rmse_s - rmse_r)
    assert np.mean(gaps) > 0.03
    assert sum(g > 0 for g in gaps) >= 3


def test_no_gap_without_spatial_structure():
    """Control: with spatially independent noise as the target, the two schemes agree closely."""
    rng = np.random.default_rng(0)
    df = make_synthetic_sites(300, seed=0)
    y = rng.normal(5.0, 1.0, len(df))
    X = df[["x_km", "y_km"] + COV]
    r = make_splits("random", df.lat, df.lon, seed=0)
    s = make_splits("spatial_block", df.lat, df.lon, block_km=150.0, seed=0)
    rmse_r = summarise(y, cross_validate("rf", X, y, r, {"n_estimators": 60})[0])["rmse"]
    rmse_s = summarise(y, cross_validate("rf", X, y, s, {"n_estimators": 60})[0])["rmse"]
    assert abs(rmse_s - rmse_r) < 0.1


# ---------- intervals ----------

def test_conformal_coverage_near_nominal_on_independent_data():
    rng = np.random.default_rng(0)
    n = 1500
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = 1.0 + 0.8 * X["a"].to_numpy() + rng.normal(0, 0.5, n)
    cf = SplitConformal("glm_lognormal", alpha=0.2, calib_frac=0.3).fit(X.iloc[:1000], y[:1000])
    _, lo, hi = cf.predict_interval(X.iloc[1000:])
    assert 0.74 <= interval_coverage(y[1000:], lo, hi) <= 0.86
    assert cf.half_width_ > 0 and cf.n_calibration_ == 300


def test_conformal_group_calibration_uses_whole_groups(sites):
    X, y = sites[COV], np.log(sites.biomass_kg_ha.to_numpy())
    groups = assign_blocks(sites.lat, sites.lon, 150.0)
    cf = SplitConformal("glm_lognormal", 0.2, 0.3).fit(X, y, groups)
    assert cf.half_width_ > 0


def test_quantile_hgb_intervals_are_ordered(sites):
    X, y = sites[COV], np.log(sites.biomass_kg_ha.to_numpy())
    mid, lo, hi = QuantileHGB(0.2, {"max_iter": 40}).fit(X, y).predict_interval(X)
    assert (lo <= mid).all() and (mid <= hi).all()


def test_bad_alpha_raises():
    with pytest.raises(ValueError):
        SplitConformal(alpha=1.5)
    with pytest.raises(ValueError):
        QuantileHGB(alpha=0.0)


def test_cross_validated_intervals_report(sites):
    X, y = sites[COV], np.log(sites.biomass_kg_ha.to_numpy())
    sp = make_splits("spatial_block", sites.lat, sites.lon, block_km=150.0)
    out = cross_validate_intervals("conformal_glm_lognormal", X, y, sp, 0.2, groups=assign_blocks(sites.lat, sites.lon, 150.0))
    assert 0.0 <= out["coverage"] <= 1.0 and out["mean_width"] > 0 and out["n_pred"] == len(y)


# ---------- importance ----------

def test_permutation_importance_ranks_signal_above_noise():
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n)})
    y = 2.0 * X["signal"].to_numpy() + rng.normal(0, 0.3, n)
    imp = cv_permutation_importance("rf", X, y, list(random_kfold_splits(n, 3, 0)), {"n_estimators": 40}, n_repeats=3)
    assert imp.iloc[0]["covariate"] == "signal"
    assert imp.iloc[0]["rmse_increase_mean"] > 5 * abs(imp.iloc[1]["rmse_increase_mean"])


# ---------- table building and experiment ----------

def _sites_cov(df):
    return df[["site_id", "lat", "lon", "biomass_kg_ha"]], df.set_index("site_id")[COV]


def test_build_table_rejects_bad_input(sites, cfg):
    s, c = _sites_cov(sites)
    with pytest.raises(ValueError, match="duplicated"):
        build_table(pd.concat([s, s]), c, cfg)
    bad = s.copy()
    bad.loc[bad.index[0], "biomass_kg_ha"] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        build_table(bad, c, cfg)
    with pytest.raises(ValueError, match="missing columns"):
        build_table(s.drop(columns="lat"), c, cfg)


def test_build_table_drops_sparse_and_constant_columns(sites, cfg):
    s, c = _sites_cov(sites)
    c = c.assign(sparse=np.where(np.arange(len(c)) % 2 == 0, np.nan, 1.0), const=3.0)
    X, y, meta = build_table(s, c, cfg)
    assert list(X.columns) == COV and len(y) == len(meta) == len(sites)


def test_run_experiment_smoke(sites, cfg):
    s, c = _sites_cov(sites)
    X, y, meta = build_table(s, c, cfg)
    t = run_experiment(X, y, meta, cfg, ("glm_lognormal", "rf"))
    assert set(t["cv"]["scheme"]) == {"random", "spatial_block", "leave_region_out"}
    assert {"coverage", "mean_width"} <= set(t["intervals"].columns)
    assert len(t["importance"]) == len(COV)


# ---------- prediction grid (stubbed bathymetry, land and covariates) ----------

@pytest.fixture()
def fake_geography(tmp_path):
    import geopandas as gpd
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box

    # Sea between lon 36 and 38; Saudi land east of 38, Egyptian land west of 36.
    lon = np.arange(34.0, 40.0, 0.05)
    lat = np.arange(24.0, 20.0, -0.05)  # north to south
    elev = np.empty((len(lat), len(lon)))
    for j, x in enumerate(lon):
        if x < 36.0:
            elev[:, j] = 50.0
        elif x >= 38.0:
            elev[:, j] = 50.0
        else:
            elev[:, j] = -np.minimum(x - 36.0, 38.0 - x) * 120.0  # depth rises towards both shores
    tif = tmp_path / "elev.tif"
    with rasterio.open(tif, "w", driver="GTiff", height=elev.shape[0], width=elev.shape[1], count=1,
                       dtype="float32", crs="EPSG:4326", transform=from_origin(lon[0] - 0.025, lat[0] + 0.025, 0.05, 0.05)) as dst:
        dst.write(elev.astype("float32"), 1)
    countries = gpd.GeoDataFrame({"ADM0_A3": ["SAU", "EGY"]},
                                 geometry=[box(38.0, 20.0, 41.0, 25.0), box(33.0, 20.0, 36.0, 25.0)], crs="EPSG:4326")
    cpath = tmp_path / "countries.geojson"
    countries.to_file(cpath, driver="GeoJSON")
    return tif, cpath


def test_grid_keeps_shallow_cells_nearest_saudi_land(fake_geography):
    tif, cpath = fake_geography
    g = make_reef_grid(tif, cpath, min_depth_m=0.5, max_depth_m=30.0, max_distance_to_land_km=40.0,
                       bbox=(20.5, 24.0, 34.0, 40.0))
    assert len(g) > 0
    assert g["depth_m"].between(0.5, 30.0).all()
    assert (g["lon"] > 37.0).all(), "cells nearer to the other country's land must be excluded"
    assert (g["dist_to_land_km"] <= 40.0).all()
    assert g["site_id"].is_unique and (g["mask_source"] == "depth_proxy").all()
    assert (g["lat"].diff().dropna() >= 0).all()


def test_grid_rejects_bad_depth_range(fake_geography):
    tif, cpath = fake_geography
    with pytest.raises(ValueError):
        make_reef_grid(tif, cpath, min_depth_m=10.0, max_depth_m=5.0, bbox=(20.5, 24.0, 34.0, 40.0))


def test_grid_unknown_country_raises(fake_geography):
    tif, cpath = fake_geography
    with pytest.raises(ValueError, match="not found"):
        make_reef_grid(tif, cpath, iso_a3="XXX", bbox=(20.5, 24.0, 34.0, 40.0))


def _stub_covariates(sites_df):
    """Stands in for src.covariates.build: depth and one function of position."""
    assert {"site_id", "lat", "lon", "depth_m", "survey_date"} <= set(sites_df.columns)
    return pd.DataFrame({"sst_mean_c": 28.0 + 0.1 * (sites_df["lat"].to_numpy() - 20.0),
                         "depth_m": sites_df["depth_m"].to_numpy()},
                        index=pd.Index(sites_df["site_id"].to_numpy(), name="site_id"))


def test_build_prediction_table_chunks_and_validates(fake_geography):
    tif, cpath = fake_geography
    g = make_reef_grid(tif, cpath, bbox=(20.5, 24.0, 34.0, 40.0))
    X, miss = build_prediction_table(g, _stub_covariates, ["sst_mean_c", "depth_m"], "2023-06-15", chunk_size=7)
    assert list(X.index) == list(g["site_id"]) and (miss == 0).all()
    with pytest.raises(ValueError, match="did not return"):
        build_prediction_table(g, _stub_covariates, ["chl_a"], "2023-06-15")


def test_extrapolation_fraction():
    train = pd.DataFrame({"a": [0.0, 1.0], "b": [0.0, 1.0]})
    new = pd.DataFrame({"a": [0.5, 2.0, 2.0], "b": [0.5, 0.5, -1.0]})
    assert extrapolation_fraction(train, new).tolist() == [0.0, 0.5, 1.0]


def test_cell_area_decreases_with_latitude():
    a = grid_cell_area_km2(np.array([0.0, 60.0]), 0.0125, 0.0125)
    assert a[0] == pytest.approx(1.9319, rel=1e-3) and a[1] == pytest.approx(a[0] / 2, rel=1e-3)


def test_fit_and_predict_grid(sites, cfg):
    s, c = _sites_cov(sites)
    X, y, meta = build_table(s, c, cfg)
    grid_X = X.iloc[:20].copy()
    grid_X.iloc[0, 0] = X.iloc[:, 0].max() + 10  # outside the training range
    out = fit_and_predict_grid(X, y, assign_blocks(meta.lat, meta.lon, 150.0), grid_X, cfg, model="glm_lognormal")
    assert len(out) == 20 and (out["lo_log"] <= out["pred_log"]).all() and (out["pred_log"] <= out["hi_log"]).all()
    assert out["extrapolation_fraction"].iloc[0] > 0 and (out["pred_median_kg_ha"] > 0).all()


def test_config_has_expected_sections():
    c = load_config()
    for key in ("target", "cv", "models", "intervals", "importance", "grid"):
        assert key in c
    assert set(c["models"]) == set(MODEL_NAMES)
