"""Glue between the survey and covariate tables and the model code."""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from .aoa import AreaOfApplicability, fold_labels, importance_weights
from .blocks import resolve_block_km
from .bootstrap import block_bootstrap_ci, paired_difference_table
from .cv import SCHEMES, assign_blocks, box_holdout_split, make_splits, project_km
from .evaluate import compare_schemes, cross_validate, regression_metrics, summarise
from .importance import covariate_groups, cv_permutation_importance, group_importance
from .grid import extrapolation_fraction
from .intervals import SplitConformal, cross_validate_intervals
from .models import MODEL_NAMES

SITE_COLUMNS = ["site_id", "lat", "lon", "biomass_kg_ha"]


def build_table(sites: pd.DataFrame, covariates: pd.DataFrame, cfg: Mapping[str, Any]) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Join sites to covariates and return (X, y_log, meta).

    y_log is log(biomass_kg_ha + offset). Raises ValueError if biomass is not positive after
    the offset, if site_id is duplicated, or if no covariate column remains.
    """
    missing = [c for c in SITE_COLUMNS if c not in sites.columns]
    if missing:
        raise ValueError(f"sites is missing columns {missing}")
    if sites["site_id"].duplicated().any():
        raise ValueError("sites has duplicated site_id values")
    tcfg, ccfg = cfg.get("target", {}), cfg.get("covariates", {})
    offset = float(tcfg.get("offset", 0.0))
    bio = sites.set_index("site_id")[tcfg.get("column", "biomass_kg_ha")].astype(float) + offset
    keep = bio.notna()
    if (bio[keep] <= 0).any():
        raise ValueError("non-positive biomass: set target.offset in configs/model.yaml and document it")
    s = sites.set_index("site_id").loc[bio.index[keep]]
    cov = covariates.loc[covariates.index.intersection(s.index)]
    cov = cov.select_dtypes(include="number").drop(columns=list(ccfg.get("exclude", [])), errors="ignore")
    min_cov = float(ccfg.get("min_site_coverage", 0.7))
    cov = cov.loc[:, cov.notna().mean() >= min_cov]
    cov = cov.loc[:, cov.nunique() > 1]
    s = s.loc[cov.index]
    X = cov.copy()
    if ccfg.get("use_coordinates", False):
        X["x_km"], X["y_km"] = project_km(s["lat"].to_numpy(), s["lon"].to_numpy())
    if X.shape[1] == 0:
        raise ValueError("no usable covariate columns")
    y = np.log(bio.loc[s.index].to_numpy())
    return X, y, s[["lat", "lon"]].reset_index()


def run_experiment(X: pd.DataFrame, y: np.ndarray, meta: pd.DataFrame, cfg: Mapping[str, Any],
                   models: tuple[str, ...] = MODEL_NAMES) -> dict[str, pd.DataFrame]:
    """Cross-validate every model under random, spatial-block and leave-region-out CV,
    then compute intervals and permutation importance under spatial-block CV.
    Returns named DataFrames. Not run on real data in this session."""
    c = cfg["cv"]
    lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
    block_km = resolve_block_km(cfg, X, y, meta)
    boot = cfg.get("bootstrap", {})
    n_boot, ci = int(boot.get("n_boot", 0)), float(boot.get("ci", 0.95))
    tables = {"cv": [], "paired": [], "intervals": [], "importance": [], "group_importance": []}
    groups_cfg = cfg.get("importance", {}).get("groups")
    for seed in c["seeds"]:
        splits = {s: make_splits(s, lat, lon, n_splits=c["n_splits"], block_km=block_km,
                                 buffer_km=c["buffer_km"], n_regions=c["n_regions"], seed=seed)
                  for s in SCHEMES}
        blocks = assign_blocks(lat, lon, block_km)
        oof = {}
        for name in models:
            store: dict = {}
            t = compare_schemes(name, X, y, splits, cfg["models"].get(name), seed,
                                blocks=blocks, n_boot=n_boot, ci=ci, oof_out=store)
            oof[name] = store
            t["seed"] = seed
            t["block_km"] = block_km
            tables["cv"].append(t)
        if n_boot > 0 and len(models) > 1:
            for scheme in SCHEMES:
                d = paired_difference_table(y, {m: oof[m][scheme] for m in models}, blocks,
                                            n_boot=n_boot, ci=ci, seed=seed)
                d.insert(0, "scheme", scheme)
                d["seed"] = seed
                tables["paired"].append(d)
        for method in cfg["intervals"]["methods"]:
            mp = cfg["models"].get(method.split("_", 1)[1])  # parameters of the underlying model
            r = cross_validate_intervals(method, X, y, splits["spatial_block"], cfg["intervals"]["alpha"],
                                         cfg["intervals"]["calib_frac"], mp, seed, blocks)
            tables["intervals"].append({**r, "scheme": "spatial_block", "seed": seed})
            r = cross_validate_intervals(method, X, y, splits["random"], cfg["intervals"]["alpha"],
                                         cfg["intervals"]["calib_frac"], mp, seed)
            tables["intervals"].append({**r, "scheme": "random", "seed": seed})
        imp = cv_permutation_importance("rf", X, y, splits["spatial_block"], cfg["models"].get("rf"),
                                        cfg["importance"]["n_repeats"], seed)
        imp["seed"] = seed
        tables["importance"].append(imp)
        if groups_cfg:
            gi = group_importance("rf", X, y, splits["spatial_block"], covariate_groups(X.columns, groups_cfg),
                                  cfg["models"].get("rf"), cfg["importance"]["n_repeats"], seed)
            gi["seed"] = seed
            tables["group_importance"].append(gi)
    out = {"cv": pd.concat(tables["cv"], ignore_index=True),
           "intervals": pd.DataFrame(tables["intervals"]),
           "importance": pd.concat(tables["importance"], ignore_index=True)}
    if tables["paired"]:
        out["cv_paired_differences"] = pd.concat(tables["paired"], ignore_index=True)
    if tables["group_importance"]:
        out["group_importance"] = pd.concat(tables["group_importance"], ignore_index=True)
    return out


def resolve_covariate_builder() -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Return the callable from src/covariates/build.py.

    Expected: build_covariates(sites) -> DataFrame indexed by site_id, where `sites` has at least
    site_id, lat, lon, survey_date and depth_m. Raises ImportError with a clear message otherwise.
    """
    try:
        mod = importlib.import_module("src.covariates.build")
    except ImportError as exc:
        raise ImportError("src.covariates.build is not available; pass a covariate function explicitly") from exc
    for name in ("build_covariates", "build"):
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    raise ImportError("src.covariates.build defines neither build_covariates nor build")


def save_tables(tables: Mapping[str, pd.DataFrame], out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, df in tables.items():
        p = out / f"{k}.csv"
        df.to_csv(p, index=False)
        paths.append(p)
    return paths


def fit_and_predict_grid(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, X_grid: pd.DataFrame,
                         cfg: Mapping[str, Any], model: str = "rf", seed: int = 0,
                         aoa: AreaOfApplicability | None = None) -> pd.DataFrame:
    """Fit one model on all sites and predict the grid with split-conformal intervals.

    Returns pred_log, lo_log, hi_log (log biomass), pred_median_kg_ha (back-transformed median,
    not the mean), interval_width_log and extrapolation_fraction (share of covariates outside the
    training range). With `aoa`, also dissimilarity_index and inside_aoa (False means the cell lies outside
    the area of applicability and its prediction should not be used). Rows keep the index of X_grid. The conformal hold-out is made of whole
    spatial blocks, so the interval reflects prediction at unsampled locations.
    """
    X_grid = X_grid[list(X.columns)]
    icfg = cfg["intervals"]
    cf = SplitConformal(model, icfg["alpha"], icfg["calib_frac"], cfg["models"].get(model), seed).fit(X, y, groups)
    pred, lo, hi = cf.predict_interval(X_grid)
    offset = float(cfg.get("target", {}).get("offset", 0.0))
    out = pd.DataFrame({"pred_log": pred, "lo_log": lo, "hi_log": hi,
                        "pred_median_kg_ha": np.exp(pred) - offset,
                        "interval_width_log": hi - lo,
                        "extrapolation_fraction": extrapolation_fraction(X, X_grid).to_numpy()},
                       index=X_grid.index)
    if aoa is not None:
        return out.join(aoa.assess(X_grid))
    return out


def build_aoa(X: pd.DataFrame, meta: pd.DataFrame, importance: pd.DataFrame, n_splits: int, block_km: float,
              seed: int = 0) -> AreaOfApplicability:
    """AOA from the training covariates, permutation-importance weights and spatial-block folds, so the
    threshold comes from cross-validation. Missing covariate values are filled by the column median."""
    splits = make_splits("spatial_block", meta["lat"].to_numpy(), meta["lon"].to_numpy(),
                         n_splits=n_splits, block_km=block_km, seed=seed)
    return AreaOfApplicability.fit(X.fillna(X.median()), fold_labels(splits, len(X)),
                                   importance_weights(importance, X.columns))


def run_red_sea_holdout(X: pd.DataFrame, y: np.ndarray, meta: pd.DataFrame, cfg: Mapping[str, Any],
                        models: tuple[str, ...] = MODEL_NAMES, seed: int = 0) -> pd.DataFrame:
    """Fit each model on sites outside the Red Sea box and predict the sites inside it.

    Returns one row per model and metric with a block-bootstrap interval (blocks of `cv.block_km`, or the
    variogram block size when configured). Training sites within `cv.buffer_km` of a Red Sea site are dropped."""
    from sklearn.base import clone

    from .models import make_model
    lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
    train, test = box_holdout_split(lat, lon, cfg["holdout"]["red_sea_box"], cfg["cv"].get("buffer_km", 0.0))
    block_km = resolve_block_km(cfg, X, y, meta)
    blocks = assign_blocks(lat[test], lon[test], block_km)
    boot = cfg.get("bootstrap", {})
    rows = []
    for name in models:
        est = clone(make_model(name, cfg["models"].get(name), seed)).fit(X.iloc[train], y[train])
        pred = est.predict(X.iloc[test])
        t = block_bootstrap_ci(y[test], pred, blocks, n_boot=int(boot.get("n_boot", 1000)),
                               ci=float(boot.get("ci", 0.95)), seed=seed)
        t.insert(0, "model", name)
        t["n_train"], t["n_test"], t["block_km"] = len(train), len(test), block_km
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def describe_design(X: pd.DataFrame, y: np.ndarray, meta: pd.DataFrame, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Summarise the design matrix, spatial blocks and fold sizes without fitting any model."""
    c = cfg["cv"]
    lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
    block_km = resolve_block_km(cfg, X, y, meta)
    blocks = assign_blocks(lat, lon, block_km)
    counts = np.bincount(blocks)
    folds: dict[str, list] = {}
    for seed in c["seeds"]:
        for scheme in SCHEMES:
            sp = make_splits(scheme, lat, lon, n_splits=c["n_splits"], block_km=block_km,
                             buffer_km=c["buffer_km"], n_regions=c["n_regions"], seed=seed)
            folds[f"{scheme}_seed{seed}"] = [{"train": int(len(a)), "test": int(len(b))} for a, b in sp]
    return {
        "n_sites": int(len(y)), "n_covariates": int(X.shape[1]), "covariates": list(X.columns),
        "missing_values_in_X": int(X.isna().sum().sum()),
        "y_log_mean": float(np.mean(y)), "y_log_sd": float(np.std(y, ddof=1)),
        "block_km": float(block_km), "block_size_from": c.get("block_size_from", "fixed"), "n_blocks": int(len(counts)),
        "sites_per_block": {"min": int(counts.min()), "median": float(np.median(counts)), "max": int(counts.max())},
        "blocks_with_one_site": int((counts == 1).sum()),
        "folds": folds,
    }
