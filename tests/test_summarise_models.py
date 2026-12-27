"""scripts/summarise_models.py on synthetic run tables with known answers."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("summarise_models", Path(__file__).resolve().parents[1] / "scripts" / "summarise_models.py")
sm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sm)


def _cv():
    rows = []
    for seed in (0, 1, 2):
        for model, base in (("m1", 1.0), ("m2", 0.8)):
            for scheme, add in (("random", 0.0), ("spatial_block", 0.1), ("leave_region_out", 0.3)):
                r = base + add + 0.01 * seed
                rows.append(dict(model=model, scheme=scheme, rmse=r, mae=r, r2=1 - r, rmse_lo=r - 0.05, rmse_hi=r + 0.05,
                                 mae_lo=r, mae_hi=r, r2_lo=1 - r - 0.05, r2_hi=1 - r + 0.05, seed=seed))
    return pd.DataFrame(rows)


def _paired(diff, lo, hi):
    return pd.DataFrame([dict(scheme="spatial_block", model_a="m2", model_b="m1", metric="rmse", difference=diff + 0.0 * s,
                              lo=lo, hi=hi, seed=s) for s in (0, 1, 2)])


def test_cv_metrics_ci_means_and_bounds():
    ci = sm.cv_metrics_ci(_cv()).set_index(["model", "scheme"])
    row = ci.loc[("m1", "spatial_block")]
    assert row["rmse_mean"] == pytest.approx(1.11)
    assert row["rmse_ci_lo"] == pytest.approx(1.06) and row["rmse_ci_hi"] == pytest.approx(1.16)
    assert row["n_seeds"] == 3
    assert row["rmse_sd_over_seeds"] == pytest.approx(0.01)


def test_scheme_differences_match_construction():
    sd = sm.scheme_differences(_cv())
    r = sd[(sd["model"] == "m1") & (sd["to_scheme"] == "spatial_block")].iloc[0]
    assert r["rmse_difference_mean"] == pytest.approx(0.1)
    assert r["n_seeds_rmse_higher"] == 3 and r["rmse_difference_sd_over_seeds"] == pytest.approx(0.0, abs=1e-12)
    assert r["r2_difference_mean"] == pytest.approx(-0.1)


def test_scheme_difference_counts_negative_seeds():
    cv = _cv()
    cv.loc[(cv["model"] == "m1") & (cv["scheme"] == "spatial_block") & (cv["seed"] == 0), "rmse"] = 0.5
    sd = sm.scheme_differences(cv)
    r = sd[(sd["model"] == "m1") & (sd["to_scheme"] == "spatial_block")].iloc[0]
    assert r["n_seeds_rmse_higher"] == 2


def test_decision_rule_requires_size_and_interval():
    ok = sm.model_differences(_paired(-0.06, -0.1, -0.02)).iloc[0]
    assert ok["a_better_by_rule"] and not ok["b_better_by_rule"]
    small = sm.model_differences(_paired(-0.04, -0.1, -0.01)).iloc[0]
    assert not small["a_better_by_rule"]
    straddles = sm.model_differences(_paired(-0.2, -0.4, 0.05)).iloc[0]
    assert not straddles["a_better_by_rule"] and straddles["n_seeds_ci_excludes_zero"] == 0
    mirror = sm.model_differences(_paired(0.07, 0.01, 0.1)).iloc[0]
    assert mirror["b_better_by_rule"] and not mirror["a_better_by_rule"]


def test_decision_rule_needs_every_seed_interval():
    p = _paired(-0.1, -0.2, -0.01)
    p.loc[p["seed"] == 2, "hi"] = 0.02
    row = sm.model_differences(p).iloc[0]
    assert not row["a_better_by_rule"] and row["n_seeds_ci_excludes_zero"] == 2


def test_interval_coverage_tolerance():
    iv = pd.DataFrame([dict(method="a", scheme="s", nominal=0.8, coverage=c, mean_width=2.0, seed=i)
                       for i, c in enumerate((0.70, 0.72, 0.71))] +
                      [dict(method="b", scheme="s", nominal=0.8, coverage=c, mean_width=1.0, seed=i)
                       for i, c in enumerate((0.79, 0.81, 0.80))])
    out = sm.interval_coverage(iv).set_index("method")
    assert not out.loc["a", "within_tolerance"] and out.loc["b", "within_tolerance"]
    assert out.loc["a", "deviation_from_nominal_points"] == pytest.approx(-9.0)
    assert out.loc["b", "coverage_mean"] == pytest.approx(0.8)


def test_group_importance_mean_and_sort():
    gi = pd.DataFrame([dict(group=g, method="drop_group", n_covariates=2, rmse_increase_mean=v + s * 0.01, seed=s)
                       for g, v in (("a", 0.1), ("b", 0.3)) for s in (0, 1, 2)])
    out = sm.group_importance(gi)
    assert list(out["group"]) == ["b", "a"]
    assert out.iloc[0]["rmse_increase_mean"] == pytest.approx(0.31)
    assert out.iloc[0]["n_covariates"] == 2


def test_aoa_summary_share():
    grid = pd.DataFrame({"inside_aoa": [True] * 3 + [False], "dissimilarity_index": [0.1, 0.1, 0.1, 0.9],
                         "interval_width_log": [2.0] * 4, "pred_median_kg_ha": [100.0, 200.0, 300.0, 400.0]})
    s = sm.aoa_summary(grid)
    assert s["share_inside"] == 0.75 and s["n_outside"] == 1
    assert s["dissimilarity_index_median_outside"] == pytest.approx(0.9)


def _write_run(d: Path):
    cv = _cv()
    cv.to_csv(d / "cv.csv", index=False)
    pd.concat([_paired(-0.06, -0.1, -0.02)]).to_csv(d / "cv_paired_differences.csv", index=False)
    pd.DataFrame([dict(method="conformal_rf", nominal=0.8, coverage=0.8, mean_width=2.0, n_pred=10, scheme="spatial_block", seed=s)
                  for s in (0, 1, 2)]).to_csv(d / "intervals.csv", index=False)
    pd.DataFrame([dict(covariate=c, rmse_increase_mean=v, rmse_increase_sd_across_folds=0.0, seed=s)
                  for c, v in (("x", 0.1), ("y", 0.0)) for s in (0, 1)]).to_csv(d / "importance.csv", index=False)
    pd.DataFrame([dict(group=g, method="drop_group", n_covariates=1, covariates=g, rmse_increase_mean=0.1,
                       rmse_increase_sd_across_folds=0.0, n_folds=5, seed=s) for g in ("a", "b") for s in (0, 1)]
                 ).to_csv(d / "group_importance.csv", index=False)
    pd.DataFrame([dict(model="m1", metric="rmse", estimate=0.9, lo=0.5, hi=1.2, n_blocks=3, n_boot=10, n_train=100,
                       n_test=10, block_km=100.0)]).to_csv(d / "red_sea_holdout.csv", index=False)
    rng = np.random.default_rng(0)
    n = 30
    pd.DataFrame({"site_id": [f"g{i}" for i in range(n)], "pred_log": rng.normal(6, 0.2, n), "lo_log": 5.0, "hi_log": 7.0,
                  "pred_median_kg_ha": np.exp(rng.normal(6, 0.2, n)), "interval_width_log": 2.0, "extrapolation_fraction": 0.0,
                  "dissimilarity_index": rng.uniform(0, 0.4, n), "inside_aoa": [i % 5 != 0 for i in range(n)]}
                 ).to_csv(d / "grid_predictions.csv", index=False)
    pd.DataFrame({"site_id": [f"g{i}" for i in range(n)], "lat": rng.uniform(16, 28, n), "lon": rng.uniform(35, 42, n)}
                 ).to_csv(d / "extent.csv", index=False)


def test_end_to_end_writes_new_files_and_refuses_overwrite(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run(run_dir)
    out, figs = tmp_path / "out", tmp_path / "figs"
    sm.run(run_dir, out, figs, run_dir / "extent.csv")
    for t in sm.TABLES:
        assert (out / t).stat().st_size > 0
    for f in sm.FIGURES:
        assert (figs / f).stat().st_size > 0
    with pytest.raises(FileExistsError):
        sm.run(run_dir, out, figs, run_dir / "extent.csv")
    sm.run(run_dir, out, figs, run_dir / "extent.csv", overwrite=True)
