"""Figures from the real data tables (no model output). Writes PNG files to figures/.

    python scripts/make_figures.py [--only sites biomass coverage correlation blocks grid detection]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.covariates.build import load_covariates  # noqa: E402
from src.model.config import load_config  # noqa: E402
from src.model.cv import assign_blocks, make_splits  # noqa: E402
from src.surveys.load import load_sites  # noqa: E402

FIG = ROOT / "figures"
LAND_ZIP = ROOT / "data" / "raw" / "naturalearth" / "ne_10m_land.zip"
RED_SEA = (32.0, 44.0, 12.0, 30.0)  # lon_min, lon_max, lat_min, lat_max of the inset
SURVEY_BOX = (32.0, 180.0, -25.0, 30.0)


def _land(box: tuple[float, float, float, float]):
    import geopandas as gpd

    g = gpd.read_file(f"zip://{LAND_ZIP}", bbox=(box[0], box[2], box[1], box[3]))
    return g


def _save(fig, name: str) -> None:
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def fig_sites(sites: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    _land((26, 185, -30, 35)).plot(ax=ax, color="0.85", edgecolor="0.6", linewidth=0.3)
    other = sites[~sites["in_red_sea"]]
    ax.scatter(other["lon"], other["lat"], s=5, c="tab:blue", alpha=0.6, label=f"other sites ({len(other):,})")
    red = sites[sites["in_red_sea"]]
    ax.scatter(red["lon"], red["lat"], s=14, c="tab:red", label=f"Red Sea sites ({len(red)})")
    ax.set_xlim(26, 182)
    ax.set_ylim(-30, 35)
    ax.set_xlabel("longitude (degrees E)")
    ax.set_ylabel("latitude (degrees N)")
    ax.set_title(f"Survey sites in the study table (n = {len(sites):,})")
    ax.legend(loc="lower left")
    inset = ax.inset_axes([1.02, 0.1, 0.22, 0.85])
    _land(RED_SEA).plot(ax=inset, color="0.85", edgecolor="0.6", linewidth=0.3)
    inset.scatter(red["lon"], red["lat"], s=12, c="tab:red")
    inset.set_xlim(RED_SEA[0], RED_SEA[1])
    inset.set_ylim(RED_SEA[2], RED_SEA[3])
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_xlabel("")
    inset.set_ylabel("")
    inset.set_title("Red Sea", fontsize=8)
    _save(fig, "survey_sites_overview.png")


def fig_biomass(sites: pd.DataFrame) -> None:
    order = sites.groupby("country")["biomass_kg_ha"].median().sort_values().index
    data = [sites.loc[sites["country"] == c, "biomass_kg_ha"].to_numpy() for c in order]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.boxplot(data, orientation="horizontal", tick_labels=[f"{c} (n={len(d)})" for c, d in zip(order, data)], showfliers=True,
               flierprops={"markersize": 2})
    ax.set_xscale("log")
    ax.set_xlabel("recomputed biomass (kg per hectare, log scale)")
    ax.set_title("Site-level biomass by country")
    _save(fig, "biomass_by_region.png")


def fig_coverage(cov: pd.DataFrame, sites: pd.DataFrame) -> None:
    c = cov.reindex(sites["site_id"])
    red = sites["in_red_sea"].to_numpy()
    cols = [x for x in cov.columns if not x.endswith("_distance_km")]
    allf = c[cols].notna().mean() * 100
    redf = c.loc[red, cols].notna().mean() * 100
    y = np.arange(len(cols))
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(y - 0.2, allf.to_numpy(), height=0.4, label=f"all sites (n={len(c)})")
    ax.barh(y + 0.2, redf.to_numpy(), height=0.4, label=f"Red Sea sites (n={int(red.sum())})")
    ax.set_yticks(y, cols)
    ax.invert_yaxis()
    ax.set_xlabel("share of sites with a value (%)")
    ax.set_xlim(0, 105)
    ax.legend(loc="lower right")
    ax.set_title("Covariate coverage")
    _save(fig, "covariate_coverage.png")


def fig_correlation(cov: pd.DataFrame, sites: pd.DataFrame) -> None:
    cols = [x for x in cov.columns if not x.endswith("_distance_km") and cov[x].notna().mean() >= 0.7]
    t = cov[cols].copy()
    t["log_biomass"] = np.log(sites.set_index("site_id")["biomass_kg_ha"]).reindex(t.index)
    corr = t.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="Spearman correlation")
    ax.set_title(f"Covariate and log-biomass correlation (n = {len(t)} sites)")
    _save(fig, "covariate_correlation.png")


def fig_blocks(sites: pd.DataFrame, cfg: dict) -> None:
    c = cfg["cv"]
    lat, lon = sites["lat"].to_numpy(), sites["lon"].to_numpy()
    folds = make_splits("spatial_block", lat, lon, n_splits=c["n_splits"], block_km=c["block_km"],
                        buffer_km=c["buffer_km"], seed=c["seeds"][0])
    fold_of = np.zeros(len(lat), dtype=int)
    for k, (_, test) in enumerate(folds):
        fold_of[test] = k
    nb = len(np.unique(assign_blocks(lat, lon, c["block_km"])))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [3, 1.2]})
    for ax, box in zip(axes, [(26, 185, -30, 35), RED_SEA]):
        _land(box).plot(ax=ax, color="0.9", edgecolor="0.7", linewidth=0.3)
        sc = ax.scatter(lon, lat, c=fold_of, cmap=matplotlib.colors.ListedColormap(plt.get_cmap("tab10").colors[: c["n_splits"]]), vmin=-0.5, vmax=c["n_splits"] - 0.5, s=8)
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
        ax.set_xlabel("longitude (degrees E)")
    axes[0].set_ylabel("latitude (degrees N)")
    axes[1].set_ylabel("")
    axes[0].set_title(f"Spatial block CV folds: {c['block_km']:.0f} km blocks, {nb} blocks, {c['n_splits']} folds (seed {c['seeds'][0]})")
    axes[1].set_title("Red Sea")
    fig.colorbar(sc, ax=axes, ticks=range(c["n_splits"]), label="fold")
    _save(fig, "spatial_cv_blocks.png")


def fig_grid(cfg: dict, sites: pd.DataFrame) -> None:
    from src.model.grid import make_reef_grid

    elev = ROOT / "data" / "raw" / "grids" / "redsea" / "gebco_redsea_stride3.nc"
    g = cfg["grid"]
    grid = make_reef_grid(elev, ROOT / "data" / "external" / "ne_10m_admin_0_countries.zip", min_depth_m=g["min_depth_m"],
                          max_depth_m=g["max_depth_m"], max_distance_to_land_km=g["max_distance_to_land_km"], iso_a3=g["country_iso_a3"])
    out = ROOT / "data" / "derived" / "saudi_red_sea_grid_extent.csv.gz"
    grid.to_csv(out, index=False)
    fig, ax = plt.subplots(figsize=(6, 8))
    _land(RED_SEA).plot(ax=ax, color="0.9", edgecolor="0.6", linewidth=0.3)
    ax.scatter(grid["lon"], grid["lat"], s=0.3, c="tab:green", alpha=0.5, label=f"grid cells ({len(grid):,})")
    red = sites[sites["in_red_sea"]]
    ax.scatter(red["lon"], red["lat"], s=18, c="tab:red", marker="x", label=f"survey sites ({len(red)})")
    ax.set_xlim(32, 44)
    ax.set_ylim(15.5, 30)
    ax.set_xlabel("longitude (degrees E)")
    ax.set_ylabel("latitude (degrees N)")
    ax.legend(loc="lower left", markerscale=4)
    ax.set_title(f"Prediction grid, {g['min_depth_m']}-{g['max_depth_m']} m depth proxy,\nwithin {g['max_distance_to_land_km']:.0f} km of Saudi land (GEBCO 0.0125 deg)")
    _save(fig, "saudi_prediction_grid_extent.png")
    print(f"grid cells: {len(grid)}")


def fig_detection() -> None:
    from src.video.registry import get_dataset

    ds = get_dataset("brackish", root=ROOT / "data" / "raw" / "brackish", split="valid")
    picks = [i for i in range(0, min(len(ds), 600), 5)]
    shown = []
    for i in picks:
        s = ds[i]
        if len(s["boxes"]) >= 2:
            shown.append(s)
        if len(shown) == 6:
            break
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5))
    for ax, s in zip(axes.ravel(), shown):
        ax.imshow(s["image"].permute(1, 2, 0).numpy())
        for x0, y0, x1, y1 in s["boxes"].numpy():
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="yellow", lw=1.5))
        ax.set_title(f"{len(s['boxes'])} fish boxes", fontsize=9)
        ax.axis("off")
    fig.suptitle("Brackish underwater dataset, validation split: ground-truth boxes (temperate brackish water, not coral reef)")
    _save(fig, "detection_dataset_sample.png")


def main() -> None:
    names = ["sites", "biomass", "coverage", "correlation", "blocks", "grid", "detection"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=names, choices=names)
    a = ap.parse_args()
    cfg = load_config()
    sites = load_sites(ROOT, level="site")
    cov = load_covariates(ROOT)
    todo = {
        "sites": lambda: fig_sites(sites), "biomass": lambda: fig_biomass(sites),
        "coverage": lambda: fig_coverage(cov, sites), "correlation": lambda: fig_correlation(cov, sites),
        "blocks": lambda: fig_blocks(sites, cfg), "grid": lambda: fig_grid(cfg, sites), "detection": fig_detection,
    }
    for n in a.only:
        todo[n]()


if __name__ == "__main__":
    main()
