#!/usr/bin/env python
"""Summarise a `fit_models.py` run into small tables, one JSON file and two figures.

    python scripts/summarise_run.py --run-dir outputs/model_run --out-dir results/e1_e4

Reads the tables written by `fit_models.py` and writes new files only: it stops if a target file exists and
`--overwrite` is not given. Large files (the full grid predictions, per-seed tables) stay in the run directory.
Means over seeds are plain means; the paired-difference intervals are averaged over seeds for display only and
are not a pooled interval (see docs/methodology.md, section 5).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _mean_sd(df: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    g = df.groupby(keys, sort=False)[cols]
    mean, sd = g.mean().add_suffix("_mean"), g.std(ddof=1).add_suffix("_sd_over_seeds")
    return pd.concat([mean, sd], axis=1).reset_index()


def cv_summary(cv: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in cv.columns if c in ("rmse", "mae", "r2", "rmse_lo", "rmse_hi", "mae_lo", "mae_hi", "r2_lo", "r2_hi")]
    return _mean_sd(cv, ["model", "scheme"], cols)


def paired_summary(p: pd.DataFrame) -> pd.DataFrame:
    p = p[p["metric"] == "rmse"]
    out = p.groupby(["scheme", "model_a", "model_b"], sort=False).agg(
        rmse_difference_mean=("difference", "mean"), lo_mean_over_seeds=("lo", "mean"),
        hi_mean_over_seeds=("hi", "mean"), n_seeds=("seed", "nunique")).reset_index()
    return out


def grid_summary(grid: pd.DataFrame) -> dict:
    inside = grid["inside_aoa"].astype(bool)
    out = {"n_cells": int(len(grid)), "n_inside_aoa": int(inside.sum()),
           "share_inside_aoa": float(inside.mean()), "share_outside_aoa": float(1 - inside.mean()),
           "n_missing_dissimilarity_index": int(grid["dissimilarity_index"].isna().sum()),
           "pred_median_kg_ha_quantiles_all_cells": {str(q): float(grid["pred_median_kg_ha"].quantile(q)) for q in (0.05, 0.5, 0.95)},
           "interval_width_log_mean": float(grid["interval_width_log"].mean()),
           "note": "predicted medians only; no total biomass is computed (no bias correction is implemented)"}
    if inside.any():
        out["pred_median_kg_ha_quantiles_inside_aoa"] = {str(q): float(grid.loc[inside, "pred_median_kg_ha"].quantile(q))
                                                          for q in (0.05, 0.5, 0.95)}
    return out


def figure_cv(summary: pd.DataFrame, path: Path) -> None:
    pv = summary.pivot(index="model", columns="scheme", values="rmse_mean")
    err = summary.pivot(index="model", columns="scheme", values="rmse_sd_over_seeds")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.8 / len(pv.columns)
    for k, scheme in enumerate(pv.columns):
        ax.bar(np.arange(len(pv)) + k * w, pv[scheme], w, yerr=err[scheme].fillna(0), label=scheme, capsize=2)
    ax.set_xticks(np.arange(len(pv)) + w * (len(pv.columns) - 1) / 2, pv.index, rotation=20)
    ax.set_ylabel("pooled out-of-fold RMSE of ln biomass")
    ax.legend(title="CV scheme", fontsize=8)
    ax.set_title("Cross-validation RMSE by model and scheme (mean over seeds, bar = SD over seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_grid(grid: pd.DataFrame, extent: pd.DataFrame, path: Path) -> None:
    g = grid.merge(extent[["site_id", "lat", "lon"]], on="site_id", how="left")
    fig, axes = plt.subplots(1, 2, figsize=(9, 5), sharex=True, sharey=True)
    inside = g["inside_aoa"].astype(bool)
    sc = axes[0].scatter(g["lon"], g["lat"], c=np.log10(g["pred_median_kg_ha"]), s=3, cmap="viridis")
    fig.colorbar(sc, ax=axes[0], label="log10 predicted median biomass (kg/ha)", shrink=0.7)
    axes[0].set_title("Prediction, all cells", fontsize=9)
    axes[1].scatter(g.loc[~inside, "lon"], g.loc[~inside, "lat"], c="0.75", s=3, label="outside area of applicability")
    axes[1].scatter(g.loc[inside, "lon"], g.loc[inside, "lat"], c="tab:blue", s=3, label="inside")
    axes[1].legend(markerscale=3, fontsize=8)
    axes[1].set_title("Area of applicability", fontsize=9)
    for ax in axes:
        ax.set_xlabel("longitude")
    axes[0].set_ylabel("latitude")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grid-extent", default=str(ROOT / "data/derived/saudi_red_sea_grid_extent.csv.gz"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    run, out = Path(a.run_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = ["cv_summary.csv", "intervals_summary.csv", "importance_summary.csv", "group_importance_summary.csv",
               "paired_differences_summary.csv", "red_sea_holdout.csv", "grid_summary.json", "run_summary.json",
               "cv_rmse_by_scheme.png", "grid_prediction_map.png"]
    existing = [t for t in targets if (out / t).exists()]
    if existing and not a.overwrite:
        ap.error(f"would overwrite {existing}; pass --overwrite only for files this script wrote")

    cv = pd.read_csv(run / "cv.csv")
    cvs = cv_summary(cv)
    cvs.to_csv(out / "cv_summary.csv", index=False)
    iv = pd.read_csv(run / "intervals.csv")
    num = [c for c in iv.columns if c not in ("method", "scheme", "seed", "nominal") and pd.api.types.is_numeric_dtype(iv[c])]
    _mean_sd(iv, ["method", "scheme", "nominal"], num).to_csv(out / "intervals_summary.csv", index=False)
    imp = pd.read_csv(run / "importance.csv")
    imp.groupby("covariate", sort=False)["rmse_increase_mean"].agg(["mean", "std"]).rename(
        columns={"mean": "rmse_increase_mean", "std": "rmse_increase_sd_over_seeds"}).sort_values(
        "rmse_increase_mean", ascending=False).reset_index().to_csv(out / "importance_summary.csv", index=False)
    gi = pd.read_csv(run / "group_importance.csv")
    gi.groupby(["method", "group", "n_covariates"], sort=False)["rmse_increase_mean"].agg(["mean", "std"]).rename(
        columns={"mean": "rmse_increase_mean", "std": "rmse_increase_sd_over_seeds"}).reset_index().sort_values(
        ["method", "rmse_increase_mean"], ascending=[True, False]).to_csv(out / "group_importance_summary.csv", index=False)
    pd_path = run / "cv_paired_differences.csv"
    paired = pd.read_csv(pd_path) if pd_path.exists() else pd.DataFrame(
        columns=["scheme", "model_a", "model_b", "metric", "difference", "lo", "hi", "seed"])
    paired_summary(paired).to_csv(out / "paired_differences_summary.csv", index=False)
    pd.read_csv(run / "red_sea_holdout.csv").to_csv(out / "red_sea_holdout.csv", index=False)

    grid = pd.read_csv(run / "grid_predictions.csv")
    (out / "grid_summary.json").write_text(json.dumps(grid_summary(grid), indent=2))
    meta = json.loads((run / "run_metadata.json").read_text())
    git = meta.get("git", {})
    (out / "run_summary.json").write_text(json.dumps({
        "git_commit": git.get("commit", meta.get("git_commit")), "git_dirty": git.get("dirty", meta.get("dirty")),
        "seeds": meta.get("seeds"), "n_sites": meta.get("n_sites"), "block_km": meta.get("block_km"),
        "block_size_from": meta.get("config", {}).get("cv", {}).get("block_size_from"),
        "covariates": meta.get("covariates"), "models": meta.get("models"),
        "date_utc": meta.get("timestamp_utc"),
    }, indent=2))
    figure_cv(cvs, out / "cv_rmse_by_scheme.png")
    figure_grid(grid, pd.read_csv(a.grid_extent), out / "grid_prediction_map.png")
    print("wrote", ", ".join(targets), "to", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
