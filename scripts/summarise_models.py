#!/usr/bin/env python
"""Summary tables and figures for the biomass-model experiments (E1 to E4).

    python scripts/summarise_models.py --run-dir outputs/model_run --out-dir results/summary_models \
        --fig-dir figures/results

Reads the per-seed tables written by `fit_models.py` and writes new files only; it stops if a target
exists and `--overwrite` is not given. Intervals are the per-seed 95 % block-bootstrap intervals averaged
over seeds (display only, not a pooled interval); the out-of-fold predictions were not saved, so no
pooled bootstrap can be recomputed. A paired difference is `model_a` minus `model_b` in RMSE, so a
negative value means that `model_a` has the lower error.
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

MIN_DIFFERENCE = 0.05      # protocol Section 7, ln-units
CALIBRATION_TOLERANCE = 0.05  # protocol Section 7, probability points as a fraction
SCHEMES = ["random", "spatial_block", "leave_region_out"]

TABLES = ["cv_metrics_ci.csv", "scheme_differences.csv", "model_differences.csv", "interval_coverage.csv",
          "covariate_importance.csv", "group_importance.csv", "red_sea_holdout.csv", "aoa_summary.json"]
FIGURES = ["cv_rmse_ci.png", "scheme_gap.png", "interval_coverage.png", "group_importance.png",
           "red_sea_holdout.png", "prediction_map.png"]


def cv_metrics_ci(cv: pd.DataFrame) -> pd.DataFrame:
    """RMSE and R2 per model and scheme: mean over seeds, mean of the per-seed block-bootstrap bounds, SD over seeds."""
    rows = []
    for (model, scheme), g in cv.groupby(["model", "scheme"], sort=False):
        row = {"model": model, "scheme": scheme, "n_seeds": int(g["seed"].nunique())}
        for m in ("rmse", "r2"):
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_ci_lo"] = g[f"{m}_lo"].mean()
            row[f"{m}_ci_hi"] = g[f"{m}_hi"].mean()
            row[f"{m}_sd_over_seeds"] = g[m].std(ddof=1) if len(g) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def scheme_differences(cv: pd.DataFrame) -> pd.DataFrame:
    """RMSE and R2 change from random CV to spatial-block CV (and to leave-region-out), per model, per seed then summarised."""
    wide = cv.pivot_table(index=["model", "seed"], columns="scheme", values=["rmse", "r2"])
    rows = []
    for model in cv["model"].unique():
        w = wide.loc[model]
        for a, b in (("random", "spatial_block"), ("spatial_block", "leave_region_out")):
            if ("rmse", a) not in w.columns or ("rmse", b) not in w.columns:
                continue
            d = w[("rmse", b)] - w[("rmse", a)]
            dr2 = w[("r2", b)] - w[("r2", a)]
            rows.append({"model": model, "from_scheme": a, "to_scheme": b, "rmse_difference_mean": d.mean(),
                         "rmse_difference_sd_over_seeds": d.std(ddof=1) if len(d) > 1 else np.nan,
                         "rmse_difference_min": d.min(), "rmse_difference_max": d.max(),
                         "n_seeds_rmse_higher": int((d > 0).sum()), "n_seeds": int(len(d)),
                         "r2_difference_mean": dr2.mean()})
    return pd.DataFrame(rows)


def model_differences(paired: pd.DataFrame) -> pd.DataFrame:
    """Paired RMSE differences with the protocol decision rule (Section 7).

    `a_better_by_rule` needs: a lower RMSE than b by at least 0.05 and every per-seed interval below 0.
    `b_better_by_rule` is the mirror image.
    """
    p = paired[paired["metric"] == "rmse"]
    rows = []
    for (scheme, a, b), g in p.groupby(["scheme", "model_a", "model_b"], sort=False):
        d = g["difference"].mean()
        all_below = bool((g["hi"] < 0).all())
        all_above = bool((g["lo"] > 0).all())
        rows.append({"scheme": scheme, "model_a": a, "model_b": b, "rmse_difference_mean": d,
                     "ci_lo_mean_over_seeds": g["lo"].mean(), "ci_hi_mean_over_seeds": g["hi"].mean(),
                     "n_seeds": int(g["seed"].nunique()),
                     "n_seeds_ci_excludes_zero": int(((g["hi"] < 0) | (g["lo"] > 0)).sum()),
                     "a_better_by_rule": bool(d <= -MIN_DIFFERENCE and all_below),
                     "b_better_by_rule": bool(d >= MIN_DIFFERENCE and all_above)})
    return pd.DataFrame(rows)


def interval_coverage(iv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, scheme, nominal), g in iv.groupby(["method", "scheme", "nominal"], sort=False):
        c = g["coverage"]
        rows.append({"method": method, "scheme": scheme, "nominal": nominal, "n_seeds": int(len(g)),
                     "coverage_mean": c.mean(), "coverage_sd_over_seeds": c.std(ddof=1) if len(g) > 1 else np.nan,
                     "coverage_min": c.min(), "coverage_max": c.max(),
                     "deviation_from_nominal_points": 100 * (c.mean() - nominal),
                     "within_tolerance": bool(abs(c.mean() - nominal) <= CALIBRATION_TOLERANCE),
                     "mean_width_ln": g["mean_width"].mean()})
    return pd.DataFrame(rows)


def _mean_sd(df: pd.DataFrame, keys: list[str], col: str) -> pd.DataFrame:
    g = df.groupby(keys, sort=False)[col]
    out = pd.concat([g.mean().rename(f"{col}"), g.std(ddof=1).rename(f"{col}_sd_over_seeds"),
                     g.size().rename("n_seeds")], axis=1).reset_index()
    return out


def covariate_importance(imp: pd.DataFrame) -> pd.DataFrame:
    return _mean_sd(imp, ["covariate"], "rmse_increase_mean").sort_values("rmse_increase_mean", ascending=False)


def group_importance(gi: pd.DataFrame) -> pd.DataFrame:
    out = _mean_sd(gi, ["method", "group"], "rmse_increase_mean")
    n = gi.groupby(["method", "group"], sort=False)["n_covariates"].first().reset_index()
    return out.merge(n, on=["method", "group"]).sort_values(["method", "rmse_increase_mean"], ascending=[True, False])


def red_sea_table(rs: pd.DataFrame) -> pd.DataFrame:
    keep = ["model", "metric", "estimate", "lo", "hi", "n_train", "n_test", "n_blocks", "block_km"]
    return rs[keep].copy()


def aoa_summary(grid: pd.DataFrame) -> dict:
    inside = grid["inside_aoa"].astype(bool)
    di = grid["dissimilarity_index"]
    return {"n_cells": int(len(grid)), "n_inside": int(inside.sum()), "n_outside": int((~inside).sum()),
            "share_inside": float(inside.mean()), "share_outside": float(1 - inside.mean()),
            "n_missing_dissimilarity_index": int(di.isna().sum()),
            "dissimilarity_index_median_inside": float(di[inside].median()) if inside.any() else None,
            "dissimilarity_index_median_outside": float(di[~inside].median()) if (~inside).any() else None,
            "interval_width_ln_mean": float(grid["interval_width_log"].mean()),
            "interval_width_ln_mean_inside": float(grid.loc[inside, "interval_width_log"].mean()) if inside.any() else None,
            "pred_median_kg_ha_p05_p50_p95_inside": [float(grid.loc[inside, "pred_median_kg_ha"].quantile(q))
                                                     for q in (0.05, 0.5, 0.95)] if inside.any() else None,
            "note": "medians per cell; no total biomass is computed"}


# ----------------------------------------------------------------------------------------------- figures
def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_cv_rmse(ci: pd.DataFrame, path: Path) -> None:
    models = list(ci["model"].unique())
    schemes = [s for s in SCHEMES if s in set(ci["scheme"])]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(schemes)
    for k, s in enumerate(schemes):
        d = ci[ci["scheme"] == s].set_index("model").reindex(models)
        x = np.arange(len(models)) + k * w
        ax.errorbar(x, d["rmse_mean"], yerr=[d["rmse_mean"] - d["rmse_ci_lo"], d["rmse_ci_hi"] - d["rmse_mean"]],
                    fmt="o", capsize=3, label=s)
    ax.set_xticks(np.arange(len(models)) + w * (len(schemes) - 1) / 2, models, rotation=15)
    ax.set_ylabel("out-of-fold RMSE of ln biomass")
    ax.set_title("RMSE by model and scheme; bars: 95 % block-bootstrap interval (mean of 3 seeds)", fontsize=9)
    ax.legend(fontsize=8)
    _save(fig, path)


def fig_scheme_gap(sd: pd.DataFrame, path: Path) -> None:
    d = sd[sd["to_scheme"] == "spatial_block"].set_index("model")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(d.index, d["rmse_difference_mean"], yerr=d["rmse_difference_sd_over_seeds"].fillna(0), capsize=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("RMSE(spatial block) - RMSE(random)")
    ax.set_title("Optimism of random CV; bars: SD over seeds", fontsize=9)
    ax.tick_params(axis="x", rotation=15)
    _save(fig, path)


def fig_interval_coverage(cov: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    labels = [f"{m}\n{s}" for m, s in zip(cov["method"], cov["scheme"])]
    ax.errorbar(range(len(cov)), cov["coverage_mean"], yerr=cov["coverage_sd_over_seeds"].fillna(0), fmt="o", capsize=3)
    nominal = float(cov["nominal"].iloc[0])
    ax.axhline(nominal, color="k", lw=0.8, label="nominal")
    ax.axhspan(nominal - CALIBRATION_TOLERANCE, nominal + CALIBRATION_TOLERANCE, color="0.9", label="nominal +/- 5 points")
    ax.set_xticks(range(len(cov)), labels, fontsize=7)
    ax.set_ylabel("empirical coverage")
    ax.legend(fontsize=8)
    ax.set_title("Prediction-interval coverage; bars: SD over seeds", fontsize=9)
    _save(fig, path)


def fig_group_importance(gi: pd.DataFrame, path: Path) -> None:
    methods = list(gi["method"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(3.2 * len(methods), 3.4), sharey=False)
    for ax, m in zip(np.atleast_1d(axes), methods):
        d = gi[gi["method"] == m]
        ax.bar(d["group"], d["rmse_increase_mean"], yerr=d["rmse_increase_mean_sd_over_seeds"].fillna(0), capsize=3)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(m, fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
    np.atleast_1d(axes)[0].set_ylabel("RMSE change (ln-units)")
    _save(fig, path)


def fig_red_sea(rs: pd.DataFrame, path: Path) -> None:
    d = rs[rs["metric"] == "rmse"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.errorbar(range(len(d)), d["estimate"], yerr=[d["estimate"] - d["lo"], d["hi"] - d["estimate"]], fmt="o", capsize=3)
    ax.set_xticks(range(len(d)), d["model"], rotation=15)
    ax.set_ylabel("RMSE of ln biomass, Red Sea holdout")
    ax.set_title(f"Train outside the Red Sea box, test {int(d['n_test'].iloc[0])} Red Sea sites; bars: 95 % block bootstrap", fontsize=8)
    _save(fig, path)


def fig_prediction_map(grid: pd.DataFrame, extent: pd.DataFrame, path: Path) -> None:
    """Left: predicted median biomass. Right: dissimilarity index. Cells outside the area of applicability are crosses.

    The conformal interval has one width for every cell (a split-conformal residual quantile), so the cell-level
    measure of how far a prediction is from the training data is the dissimilarity index, not the interval width.
    """
    g = grid.merge(extent[["site_id", "lat", "lon"]], on="site_id", how="left")
    inside = g["inside_aoa"].astype(bool)
    width = float(g["interval_width_log"].mean())
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharex=True, sharey=True)
    panels = [(np.log10(g["pred_median_kg_ha"]), "log10 predicted median biomass (kg/ha)", "viridis"),
              (g["dissimilarity_index"], "dissimilarity index, clipped at 99th percentile", "magma")]
    for ax, (val, label, cmap) in zip(axes, panels):
        vmax = float(np.nanquantile(val, 0.99)) if cmap == "magma" else None  # colour scale clipped at the 99th percentile
        sc = ax.scatter(g["lon"], g["lat"], c=val, s=3, cmap=cmap, vmax=vmax)
        ax.scatter(g.loc[~inside, "lon"], g.loc[~inside, "lat"], s=6, marker="x", c="red", linewidths=0.4,
                   label="outside area of applicability")
        fig.colorbar(sc, ax=ax, label=label, shrink=0.6)
        ax.set_xlabel("longitude")
    axes[0].set_ylabel("latitude")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Saudi Red Sea grid: {int((~inside).sum())} of {len(g)} cells outside the area of applicability (red crosses); "
                 f"80 % conformal interval is +/-{width / 2:.2f} ln-units in every cell", fontsize=8)
    _save(fig, path)


# ----------------------------------------------------------------------------------------------- main
def run(run_dir: Path, out_dir: Path, fig_dir: Path, grid_extent: Path, overwrite: bool = False) -> None:
    targets = [out_dir / t for t in TABLES] + [fig_dir / f for f in FIGURES]
    existing = [str(t) for t in targets if t.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"would overwrite {existing}; pass --overwrite only for files this script wrote")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cv = pd.read_csv(run_dir / "cv.csv")
    ci = cv_metrics_ci(cv)
    sd = scheme_differences(cv)
    md = model_differences(pd.read_csv(run_dir / "cv_paired_differences.csv"))
    cov = interval_coverage(pd.read_csv(run_dir / "intervals.csv"))
    ci_imp = covariate_importance(pd.read_csv(run_dir / "importance.csv"))
    gi = group_importance(pd.read_csv(run_dir / "group_importance.csv"))
    rs = red_sea_table(pd.read_csv(run_dir / "red_sea_holdout.csv"))
    grid = pd.read_csv(run_dir / "grid_predictions.csv")

    for name, df in [("cv_metrics_ci.csv", ci), ("scheme_differences.csv", sd), ("model_differences.csv", md),
                     ("interval_coverage.csv", cov), ("covariate_importance.csv", ci_imp),
                     ("group_importance.csv", gi), ("red_sea_holdout.csv", rs)]:
        df.to_csv(out_dir / name, index=False)
    (out_dir / "aoa_summary.json").write_text(json.dumps(aoa_summary(grid), indent=2))

    fig_cv_rmse(ci, fig_dir / "cv_rmse_ci.png")
    fig_scheme_gap(sd, fig_dir / "scheme_gap.png")
    fig_interval_coverage(cov, fig_dir / "interval_coverage.png")
    fig_group_importance(gi, fig_dir / "group_importance.png")
    fig_red_sea(rs, fig_dir / "red_sea_holdout.png")
    fig_prediction_map(grid, pd.read_csv(grid_extent), fig_dir / "prediction_map.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", default="results/summary_models")
    ap.add_argument("--fig-dir", default="figures/results")
    ap.add_argument("--grid-extent", default=str(ROOT / "data/derived/saudi_red_sea_grid_extent.csv.gz"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    try:
        run(Path(a.run_dir), Path(a.out_dir), Path(a.fig_dir), Path(a.grid_extent), a.overwrite)
    except FileExistsError as e:
        ap.error(str(e))
    print("wrote", ", ".join(TABLES), "to", a.out_dir, "and", ", ".join(FIGURES), "to", a.fig_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
