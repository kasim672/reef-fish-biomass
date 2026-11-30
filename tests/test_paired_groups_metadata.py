"""Paired bootstrap tables, group importance, run metadata and the E4 path of fit_models.py. Synthetic data only."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.model.bootstrap import paired_difference_table
from src.model.config import load_config
from src.model.cv import assign_blocks, make_splits
from src.model.importance import covariate_groups, group_importance
from src.model.metadata import data_versions, file_sha256, git_state, run_metadata, write_metadata
from src.model.synthetic import make_synthetic_sites
from src.model.workflow import build_table, run_experiment


def _fast_cfg():
    cfg = load_config()
    cfg["cv"].update(seeds=[0], n_splits=3, block_km=150.0)
    cfg["bootstrap"]["n_boot"] = 50
    cfg["importance"]["n_repeats"] = 2
    cfg["importance"]["groups"] = {"first": ["cov_0", "cov_1"], "second": ["cov_2", "cov_3"]}
    cfg["intervals"]["methods"] = ["conformal_rf"]
    cfg["models"]["rf"] = {"n_estimators": 20, "min_samples_leaf": 3, "max_features": 0.5, "n_jobs": 1}
    return cfg


def test_paired_table_has_every_pair_and_sign():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    blocks = np.repeat(np.arange(20), 10)
    preds = {"good": y + rng.normal(0, 0.1, 200), "bad": y + rng.normal(0, 1.0, 200), "mid": y + rng.normal(0, 0.5, 200)}
    t = paired_difference_table(y, preds, blocks, n_boot=200, seed=1)
    assert len(t) == 3 * 3  # three pairs, three metrics
    r = t[(t.model_a == "good") & (t.model_b == "bad") & (t.metric == "rmse")].iloc[0]
    assert r["difference"] < 0 and r["hi"] < 0  # the better model has the lower error, interval excludes 0
    assert paired_difference_table(y, {"only": preds["good"]}, blocks).empty


def test_covariate_groups_resolution():
    g = covariate_groups(["sst_mean_c", "sst_sd_c", "depth", "x"], {"ocean": ["sst_*"], "geo": ["depth"], "none": ["zz"]})
    assert g == {"ocean": ["sst_mean_c", "sst_sd_c"], "geo": ["depth"], "ungrouped": ["x"]}
    with pytest.raises(ValueError, match="groups"):
        covariate_groups(["a"], {"g1": ["a"], "g2": ["a*"]})


def test_group_importance_finds_the_informative_group():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({"signal": rng.normal(size=n), "noise_a": rng.normal(size=n), "noise_b": rng.normal(size=n)})
    y = 2.0 * X["signal"].to_numpy() + rng.normal(0, 0.1, n)
    folds = rng.integers(0, 4, n)
    splits = [(np.nonzero(folds != k)[0], np.nonzero(folds == k)[0]) for k in range(4)]
    t = group_importance("glm_lognormal", X, y, splits, {"signal": ["signal"], "noise": ["noise_a", "noise_b"]}, None, 3, 0)
    assert set(t["method"]) == {"grouped_permutation", "drop_group", "single_group"} and set(t["n_folds"]) == {4}
    get = lambda g, m: t[(t.group == g) & (t.method == m)]["rmse_increase_mean"].iloc[0]
    assert get("signal", "grouped_permutation") > 1.0 and get("signal", "drop_group") > 1.0
    assert abs(get("noise", "drop_group")) < 0.05
    assert get("signal", "single_group") < 0.1 < get("noise", "single_group")  # alone, the signal group matches the full model


def test_group_covering_all_columns_has_no_drop_refit():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])
    y = X["a"].to_numpy() + rng.normal(0, 0.1, 60)
    splits = [(np.arange(30, 60), np.arange(0, 30))]
    t = group_importance("glm_lognormal", X, y, splits, {"all": ["a", "b"]}, None, 2, 0)
    assert np.isnan(t[t.method == "drop_group"]["rmse_increase_mean"].iloc[0])


def test_run_experiment_writes_paired_and_group_tables():
    cfg = _fast_cfg()
    df = make_synthetic_sites(120, seed=0)
    cov = df.set_index("site_id")[[c for c in df.columns if c.startswith("cov_")]]
    X, y, meta = build_table(df[["site_id", "lat", "lon", "biomass_kg_ha"]], cov, cfg)
    out = run_experiment(X, y, meta, cfg, ("glm_lognormal", "rf"))
    p = out["cv_paired_differences"]
    assert set(p["scheme"]) == {"random", "spatial_block", "leave_region_out"} and len(p) == 3 * 3
    assert {"model_a", "model_b", "metric", "difference", "lo", "hi", "seed"} <= set(p.columns)
    assert (p["lo"] <= p["hi"]).all()
    assert set(out["group_importance"]["group"]) == {"first", "second"}


def test_metadata_records_config_commit_data_and_seed(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("a,b\n1,2\n")
    m = run_metadata({"cv": {"seeds": [3]}, "p": tmp_path}, ".", [3], {"table": f, "missing": tmp_path / "none.csv", "unset": None},
                     command=["fit_models.py", str(tmp_path / "x.yaml")], extra={"synthetic": True})
    assert m["command"] == ["fit_models.py", str(tmp_path / "x.yaml")]  # tmp_path is not under the repository root
    assert m["seeds"] == [3] and m["config"]["cv"]["seeds"] == [3] and m["synthetic"] is True
    assert m["data"]["table"]["sha256"] == file_sha256(f) and m["data"]["missing"]["sha256"] is None
    assert m["timestamp_utc"].endswith("+00:00") and m["packages"]["numpy"]
    assert set(git_state(".")) == {"commit", "dirty"}
    assert git_state(tmp_path) == {"commit": None, "dirty": None}
    path = write_metadata(m, tmp_path / "out")
    assert json.loads(path.read_text())["seeds"] == [3]
    assert data_versions({"x": f})["x"]["bytes"] == 8


def test_fit_models_grid_end_to_end_on_synthetic_data(tmp_path, monkeypatch):
    """E4 path: synthetic sites, synthetic grid covariates, AOA and conformal intervals, metadata file."""
    import sys

    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "scripts"))
    import fit_models

    df = make_synthetic_sites(150, seed=0)
    cols = [c for c in df.columns if c.startswith("cov_")]
    grid = df[cols].iloc[:40].copy() + 0.05
    grid.iloc[:5] += 50.0  # five cells far outside the training range
    grid.index = pd.Index([f"g{i}" for i in range(len(grid))], name="site_id")
    gpath = tmp_path / "grid_cov.csv"
    grid.to_csv(gpath)
    cfgp = tmp_path / "model.yaml"
    cfg = _fast_cfg()
    import yaml
    cfgp.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    rc = fit_models.main(["--synthetic", "--config", str(cfgp), "--models", "glm_lognormal", "rf", "--grid", str(gpath),
                          "--out", str(out)])
    assert rc == 0
    pred = pd.read_csv(out / "grid_predictions.csv")
    assert len(pred) == 40 and {"pred_log", "lo_log", "hi_log", "dissimilarity_index", "inside_aoa"} <= set(pred.columns)
    assert not pred["inside_aoa"].iloc[:5].any() and pred["inside_aoa"].iloc[5:].any()
    meta = json.loads((out / "run_metadata.json").read_text())
    assert meta["synthetic"] is True and meta["seeds"] == [0] and meta["models"] == ["glm_lognormal", "rf"]
    for name in ("cv", "cv_paired_differences", "group_importance", "importance", "intervals"):
        assert (out / f"{name}.csv").exists(), name


def test_metadata_command_has_no_machine_paths(tmp_path):
    from pathlib import Path

    m = run_metadata({}, tmp_path, [0], {}, command=["a", str(tmp_path / "cfg.yaml"), str(Path.home() / "data")])
    assert m["command"] == ["a", "./cfg.yaml", "~/data"]


def test_grid_file_missing_a_model_covariate_is_rejected_before_fitting(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import fit_models

    g = tmp_path / "g.csv"
    pd.DataFrame({"site_id": ["a"], "cov_0": [1.0]}).to_csv(g, index=False)
    with pytest.raises(SystemExit):
        fit_models.main(["--synthetic", "--grid", str(g), "--models", "glm_lognormal", "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()
