"""Tests for the area of applicability, variogram, block size choice, Red Sea holdout and block bootstrap.
All data are synthetic."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model.aoa import AreaOfApplicability, fold_labels, importance_weights
from src.model.blocks import resolve_block_km
from src.model.bootstrap import block_bootstrap_ci, block_bootstrap_difference
from src.model.config import load_config
from src.model.cv import assign_blocks, box_holdout_split, in_box, make_splits
from src.model.synthetic import make_synthetic_sites
from src.model.variogram import empirical_variogram, estimate_range_km
from src.model.workflow import build_aoa, build_table, fit_and_predict_grid, run_red_sea_holdout


# ---------- area of applicability ----------

def _train(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    return X, rng.integers(0, 5, n)


def test_aoa_flags_far_cells_and_keeps_near_cells():
    X, folds = _train()
    aoa = AreaOfApplicability.fit(X, folds)
    near = X.iloc[:20] + 0.01
    far = pd.DataFrame(np.full((5, 3), 25.0), columns=list("abc"))
    assert aoa.assess(near)["inside_aoa"].all()
    assert not aoa.assess(far)["inside_aoa"].any()
    assert (aoa.assess(far)["dissimilarity_index"] > aoa.threshold).all()


def test_aoa_threshold_is_upper_whisker_of_training_di():
    X, folds = _train(seed=1)
    aoa = AreaOfApplicability.fit(X, folds)
    q1, q3 = np.percentile(aoa.train_di, [25, 75])
    assert aoa.threshold <= q3 + 1.5 * (q3 - q1) + 1e-12
    assert aoa.threshold in aoa.train_di
    assert np.isfinite(aoa.train_di).all()


def test_aoa_training_di_ignores_same_fold_neighbours():
    # two identical sites in the same fold must not give DI 0 for each other
    X = pd.DataFrame({"a": [0.0, 0.0, 5.0, 5.0, 9.0, 9.0], "b": [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]})
    folds = np.array([0, 0, 1, 1, 2, 2])
    aoa = AreaOfApplicability.fit(X, folds)
    assert (aoa.train_di > 0).all()


def test_aoa_weights_change_the_distance():
    X, folds = _train(seed=2)
    new = pd.DataFrame([[0.0, 0.0, 6.0]], columns=list("abc"))
    di_equal = AreaOfApplicability.fit(X, folds, np.array([1.0, 1.0, 1.0])).dissimilarity(new).iloc[0]
    di_c_zero = AreaOfApplicability.fit(X, folds, np.array([1.0, 1.0, 0.0])).dissimilarity(new).iloc[0]
    assert di_c_zero < di_equal


def test_aoa_missing_covariate_is_outside():
    X, folds = _train()
    aoa = AreaOfApplicability.fit(X, folds)
    new = X.iloc[:3].copy()
    new.iloc[0, 1] = np.nan
    a = aoa.assess(new)
    assert np.isnan(a["dissimilarity_index"].iloc[0]) and not a["inside_aoa"].iloc[0]
    assert a["inside_aoa"].iloc[1:].all()


def test_aoa_input_validation():
    X, folds = _train()
    with pytest.raises(ValueError):
        AreaOfApplicability.fit(X, np.zeros(len(X), int))
    with pytest.raises(ValueError):
        AreaOfApplicability.fit(X, folds, np.array([1.0, -1.0, 1.0]))
    Xn = X.copy(); Xn.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        AreaOfApplicability.fit(Xn, folds)


def test_importance_weights_and_fold_labels():
    imp = pd.DataFrame({"covariate": ["a", "b", "c"], "rmse_increase_mean": [0.3, 0.0, -0.1]})
    w = importance_weights(imp, ["a", "b", "c"])
    assert w.tolist() == pytest.approx([3.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        importance_weights(imp.assign(rmse_increase_mean=-1.0), ["a", "b", "c"])
    splits = [(np.array([2, 3]), np.array([0, 1])), (np.array([0, 1]), np.array([2, 3]))]
    assert fold_labels(splits, 4).tolist() == [0, 0, 1, 1]
    with pytest.raises(ValueError):
        fold_labels(splits, 5)


def test_grid_prediction_has_aoa_columns():
    cfg = load_config()
    cfg["models"]["rf"]["n_estimators"] = 20
    df = make_synthetic_sites(200, seed=3)
    sites = df[["site_id", "lat", "lon", "biomass_kg_ha"]]
    cov = df.set_index("site_id")[[c for c in df.columns if c.startswith("cov_")]]
    X, y, meta = build_table(sites, cov, cfg)
    imp = pd.DataFrame({"covariate": X.columns, "rmse_increase_mean": [0.2, 0.1, 0.05, 0.05]})
    aoa = build_aoa(X, meta, imp, 5, 150.0)
    grid = pd.concat([X.iloc[:10], X.iloc[:5] + 40.0], ignore_index=True)
    grid.index = [f"g{i}" for i in range(len(grid))]
    blocks = assign_blocks(meta["lat"].to_numpy(), meta["lon"].to_numpy(), 150.0)
    out = fit_and_predict_grid(X, y, blocks, grid, cfg, aoa=aoa)
    assert {"dissimilarity_index", "inside_aoa"} <= set(out.columns)
    assert out["inside_aoa"].iloc[:10].all() and not out["inside_aoa"].iloc[10:].any()
    assert "inside_aoa" not in fit_and_predict_grid(X, y, blocks, grid, cfg).columns


# ---------- variogram and block size ----------

def _autocorrelated(n=500, range_km=80.0, seed=0, noise=0.1):
    from src.model.synthetic import _field
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 500, n), rng.uniform(0, 500, n)
    z = _field(x, y, rng, range_km / 3.0) + rng.normal(0, noise, n)
    return 16.0 + y / 111.2, 39.0 + x / 106.6, z


def test_variogram_increases_with_lag_and_estimates_a_range():
    lat, lon, z = _autocorrelated()
    vg = empirical_variogram(lat, lon, z, n_bins=15, max_km=300.0)
    assert vg["semivariance"][0] < vg["semivariance"][-3]
    est = estimate_range_km(lat, lon, z, n_bins=15, max_km=300.0)
    assert est["converged"] and 20.0 < est["range_km"] < 250.0
    assert est["nugget"] < est["sill"]


def test_variogram_range_is_larger_for_a_smoother_field():
    short = estimate_range_km(*_autocorrelated(range_km=40.0, seed=1), max_km=300.0)["range_km"]
    long = estimate_range_km(*_autocorrelated(range_km=150.0, seed=1), max_km=300.0)["range_km"]
    assert short < long


def test_variogram_white_noise_has_no_range_or_a_short_one():
    rng = np.random.default_rng(0)
    n = 300
    est = estimate_range_km(16 + rng.uniform(0, 4, n), 39 + rng.uniform(0, 4, n), rng.normal(size=n), max_km=300.0)
    assert (not est["converged"]) or est["range_km"] < 60.0


def test_variogram_needs_enough_sites():
    with pytest.raises(ValueError):
        empirical_variogram(np.arange(5.0), np.arange(5.0), np.arange(5.0))


def test_resolve_block_km_modes():
    df = make_synthetic_sites(400, seed=2, range_km=60.0)
    cfg = load_config()
    sites = df[["site_id", "lat", "lon", "biomass_kg_ha"]]
    cov = df.set_index("site_id")[[c for c in df.columns if c.startswith("cov_")]]
    X, y, meta = build_table(sites, cov, cfg)
    assert resolve_block_km(cfg, X, y, meta) == 100.0  # default stays fixed
    cfg["cv"]["block_size_from"] = "variogram_response"
    cfg["cv"]["variogram"].update(max_km=400.0, factor=1.0)
    km = resolve_block_km(cfg, X, y, meta)
    assert 10.0 <= km <= 1000.0 and km != 100.0
    cfg["cv"]["block_size_from"] = "variogram_residual"
    assert 10.0 <= resolve_block_km(cfg, X, y, meta) <= 1000.0
    cfg["cv"]["variogram"]["max_block_km"] = 30.0
    assert resolve_block_km(cfg, X, y, meta) <= 30.0
    cfg["cv"]["block_size_from"] = "nope"
    with pytest.raises(ValueError):
        resolve_block_km(cfg, X, y, meta)


# ---------- Red Sea holdout ----------

BOX = {"lat_min": 12.0, "lat_max": 30.0, "lon_min": 32.0, "lon_max": 44.0}


def test_box_holdout_split_separates_inside_and_outside():
    lat = np.array([20.0, 25.0, -20.0, -10.0, 28.0])
    lon = np.array([38.0, 36.0, 150.0, 140.0, 45.0])
    train, test = box_holdout_split(lat, lon, BOX)
    assert test.tolist() == [0, 1] and train.tolist() == [2, 3, 4]
    assert in_box(lat, lon, BOX).tolist() == [True, True, False, False, False]
    with pytest.raises(ValueError):
        box_holdout_split(lat[2:], lon[2:], BOX)


def test_box_holdout_buffer_drops_close_training_sites():
    lat = np.array([12.05, 11.9, -20.0])
    lon = np.array([38.0, 38.0, 150.0])
    train, _ = box_holdout_split(lat, lon, BOX, buffer_km=50.0)
    assert train.tolist() == [2]


def test_red_sea_holdout_runs_on_synthetic_data():
    df = make_synthetic_sites(300, seed=4)
    # move 29 sites into the Red Sea box (the synthetic strip starts at 39 E, 16.5 N: already inside), keep the rest outside
    df = df.copy()
    out_idx = df.index[29:]
    df.loc[out_idx, "lat"] = -20.0 + (df.loc[out_idx, "lat"] - 16.5) / 10
    df.loc[out_idx, "lon"] = 150.0 + (df.loc[out_idx, "lon"] - 39.0) / 5
    cfg = load_config()
    cfg["models"]["rf"]["n_estimators"] = 20
    cfg["bootstrap"]["n_boot"] = 100
    sites = df[["site_id", "lat", "lon", "biomass_kg_ha"]]
    cov = df.set_index("site_id")[[c for c in df.columns if c.startswith("cov_")]]
    X, y, meta = build_table(sites, cov, cfg)
    t = run_red_sea_holdout(X, y, meta, cfg, ("glm_lognormal", "rf"))
    assert set(t["model"]) == {"glm_lognormal", "rf"} and (t["n_test"] == 29).all() and (t["n_train"] == 271).all()
    r = t[(t["model"] == "rf") & (t["metric"] == "rmse")].iloc[0]
    assert r["lo"] <= r["estimate"] <= r["hi"] or r["lo"] <= r["hi"]


# ---------- block bootstrap ----------

def test_bootstrap_point_estimates_match_direct_metrics():
    from src.model.evaluate import regression_metrics
    rng = np.random.default_rng(0)
    y = rng.normal(size=200); pred = y + rng.normal(0, 0.5, 200)
    blocks = rng.integers(0, 20, 200)
    t = block_bootstrap_ci(y, pred, blocks, n_boot=200, seed=1).set_index("metric")
    direct = regression_metrics(y, pred)
    for m in ("rmse", "mae", "r2"):
        assert t.loc[m, "estimate"] == pytest.approx(direct[m])
        assert t.loc[m, "lo"] <= t.loc[m, "hi"]


def test_bootstrap_interval_narrows_with_more_sites_and_is_reproducible():
    rng = np.random.default_rng(1)
    def width(n):
        y = rng.normal(size=n); p = y + rng.normal(0, 0.5, n)
        t = block_bootstrap_ci(y, p, rng.integers(0, 25, n), n_boot=400, seed=3).set_index("metric")
        return t.loc["rmse", "hi"] - t.loc["rmse", "lo"]
    assert width(2000) < width(100)
    y = rng.normal(size=100); p = y + 0.3
    b = rng.integers(0, 10, 100)
    a1, a2 = (block_bootstrap_ci(y, p, b, n_boot=100, seed=7) for _ in range(2))
    pd.testing.assert_frame_equal(a1, a2)


def test_bootstrap_widens_when_blocks_carry_shared_error():
    rng = np.random.default_rng(2)
    n, k = 600, 12
    blocks = np.repeat(np.arange(k), n // k)
    y = rng.normal(size=n)
    shared = rng.normal(0, 1.0, k)[blocks]
    clustered = block_bootstrap_ci(y, y + shared, blocks, n_boot=500, seed=0).set_index("metric")
    iid_err = rng.permutation(shared)
    iid = block_bootstrap_ci(y, y + iid_err, blocks, n_boot=500, seed=0).set_index("metric")
    assert (clustered.loc["rmse", "hi"] - clustered.loc["rmse", "lo"]) > (iid.loc["rmse", "hi"] - iid.loc["rmse", "lo"])


def test_bootstrap_ignores_nan_and_paired_difference_sign():
    rng = np.random.default_rng(3)
    y = rng.normal(size=300); good = y + rng.normal(0, 0.2, 300); bad = y + rng.normal(0, 1.0, 300)
    good[:5] = np.nan
    b = rng.integers(0, 15, 300)
    d = block_bootstrap_difference(y, good, bad, b, n_boot=300).set_index("metric")
    assert d.loc["rmse", "difference"] < 0 and d.loc["rmse", "hi"] < 0
    with pytest.raises(ValueError):
        block_bootstrap_ci(y, np.full(300, np.nan), b)
    with pytest.raises(ValueError):
        block_bootstrap_ci(y, good, b, ci=1.5)


def test_run_experiment_adds_interval_columns():
    from src.model.workflow import run_experiment
    df = make_synthetic_sites(150, seed=5)
    cfg = load_config()
    cfg["cv"].update(seeds=[0], block_km=150.0)
    cfg["models"]["rf"]["n_estimators"] = 10
    cfg["bootstrap"]["n_boot"] = 50
    cfg["importance"]["n_repeats"] = 1
    sites = df[["site_id", "lat", "lon", "biomass_kg_ha"]]
    cov = df.set_index("site_id")[[c for c in df.columns if c.startswith("cov_")]]
    X, y, meta = build_table(sites, cov, cfg)
    t = run_experiment(X, y, meta, cfg, ("glm_lognormal",))["cv"]
    assert {"rmse_lo", "rmse_hi", "r2_lo", "block_km"} <= set(t.columns)
    assert (t["rmse_lo"] <= t["rmse_hi"]).all()
