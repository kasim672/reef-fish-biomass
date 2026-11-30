"""Build the per-site covariate table.

`build_covariates` returns a DataFrame indexed by site_id with one column per covariate. Units and sources
are in COVARIATE_UNITS and in docs/data_card.md. Sentinel-2 columns are filled for a subset of sites only.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.covariates import erddap, geo
from src.covariates.http import make_session

REPO_ROOT = Path(__file__).resolve().parents[2]

COVARIATE_UNITS = {
    "sst_mean_c": ("degree_C", "MODIS Aqua monthly SST (erdMH1sstdmdayR20190SQ), 4 km sub-sampled to 0.125 degrees, every 5th month 2003-2021 (46 composites), mean"),
    "sst_sd_c": ("degree_C", "standard deviation of the sampled monthly SST composites (includes the seasonal cycle)"),
    "sst_seasonal_range_c": ("degree_C", "max minus min of the calendar-month mean SST over the sampled composites"),
    "chl_mean_mg_m3": ("mg m-3", "MODIS Aqua monthly chlorophyll-a (erdMH1chlamday), 4 km sub-sampled to 0.125 degrees, every 5th month 2003-2022 (46 composites), mean"),
    "chl_sd_mg_m3": ("mg m-3", "standard deviation of the sampled monthly chlorophyll-a composites"),
    "gebco_depth_m": ("m, positive down", "GEBCO_2020 sub-sampled to 0.025 degrees (every 6th 15 arc-second cell), value of the nearest cell; negative where the cell is land"),
    "gebco_rugosity_m": ("m", "GEBCO_2020 at 0.025 degrees, standard deviation of elevation in the 3 x 3 cell window around the site"),
    "dist_coast_km": ("km", "Natural Earth 10 m land and minor islands, local azimuthal equidistant"),
    "pop_50km": ("people", "WorldPop 2020 1 km, sum within 50 km (same country only)"),
    "pop_gravity_100km": ("people km-2", "WorldPop 2020 1 km, sum of pop / max(d, 1 km)^2 within 100 km (same country only)"),
    "sst_cell_distance_km": ("km", "distance from the site to the grid cell used for SST (nearest cell with valid data)"),
    "chl_cell_distance_km": ("km", "distance from the site to the grid cell used for chlorophyll-a"),
    "s2_b02": ("reflectance", "Sentinel-2 L2A blue, median of valid water pixels"),
    "s2_b03": ("reflectance", "Sentinel-2 L2A green, median of valid water pixels"),
    "s2_b04": ("reflectance", "Sentinel-2 L2A red, median of valid water pixels"),
    "s2_b08": ("reflectance", "Sentinel-2 L2A near infrared, median of valid water pixels"),
    "s2_ndwi": ("index, -1 to 1", "(B03 - B08) / (B03 + B08), median over water pixels"),
    "s2_glcm_contrast_b03": ("unitless", "grey-level co-occurrence contrast of the green band, 16 levels"),
    "s2_water_fraction": ("fraction", "valid water pixels over valid pixels in the box"),
    "s2_n_scenes": ("count", "number of scenes with usable pixels"),
}


def read_config(path: str | Path | None = None) -> dict:
    with open(path or REPO_ROOT / "configs" / "covariates.yaml") as f:
        return yaml.safe_load(f)


def _safe(site_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(site_id))


def _erddap_row(row, cfg, raw_dir, session) -> dict:
    sid, lat, lon = _safe(row.site_id), row.lat, row.lon
    e = cfg["erddap"]
    sst = erddap.extract_series_stats(session, e["server"], e["sst"], sid, lat, lon, e["search_half_widths_deg"], raw_dir)
    chl = erddap.extract_series_stats(session, e["server"], e["chl"], sid, lat, lon, e["search_half_widths_deg"], raw_dir)
    bat = erddap.extract_bathymetry(session, e["server"], cfg["gebco"], sid, lat, lon, raw_dir)
    return {"site_id": row.site_id, "sst_mean_c": sst["mean"], "sst_sd_c": sst["sd"],
            "sst_seasonal_range_c": sst["seasonal_range"], "chl_mean_mg_m3": chl["mean"], "chl_sd_mg_m3": chl["sd"], **bat}


def priority_order(sites: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Red Sea sites first, then the other sites in a seeded random order (so partial runs stay spread out)."""
    red = sites[sites["in_red_sea"]]
    rest = sites[~sites["in_red_sea"]].sample(frac=1.0, random_state=seed)
    return pd.concat([red, rest]).reset_index(drop=True)


def erddap_covariates(sites: pd.DataFrame, cfg: dict, raw_dir: Path, checkpoint: Path | None = None,
                      chunk: int = 48, deadline: float | None = None, reverse: bool = False) -> pd.DataFrame:
    """Extract ERDDAP covariates in priority order. Writes `checkpoint` after each chunk and stops
    starting new chunks after `deadline` (a time.time() value), so partial runs are usable."""
    import time

    session = make_session()
    rows = list(priority_order(sites).itertuples(index=False))
    if reverse:  # a second worker process can start from the end of the list
        rows = rows[::-1]
    done: list[dict] = []

    def work(r):
        try:
            return _erddap_row(r, cfg, raw_dir, session)
        except Exception as exc:  # network failure for one site must not stop the run
            print(f"ERDDAP failed for {r.site_id}: {exc}", flush=True)
            return {"site_id": r.site_id}

    with ThreadPoolExecutor(cfg["erddap"]["workers"]) as ex:
        for i in range(0, len(rows), chunk):
            if deadline and time.time() > deadline:
                print(f"deadline reached after {i} sites", flush=True)
                break
            done.extend(ex.map(work, rows[i : i + chunk]))
            if checkpoint is not None:
                pd.DataFrame(done).set_index("site_id").to_csv(checkpoint)
            print(f"{len(done)} / {len(rows)} sites", flush=True)
    return pd.DataFrame(done).set_index("site_id")


def coast_covariates(sites: pd.DataFrame, cfg: dict, root: Path) -> pd.Series:
    land = geo.load_land([root / p for p in cfg["land"]["files"]])
    vals = [geo.distance_to_coast_km(r.lat, r.lon, land) for r in sites.itertuples(index=False)]
    return pd.Series(vals, index=sites["site_id"], name="dist_coast_km")


def population_covariates(sites: pd.DataFrame, cfg: dict, root: Path) -> pd.DataFrame:
    p = cfg["population"]
    rows = {}
    for r in sites.itertuples(index=False):
        iso = p["country_iso3"].get(r.country)
        path = root / p["dir"] / p["file_pattern"].format(iso3=iso) if iso else None
        if path is None or not path.exists():
            rows[r.site_id] = {"pop_50km": np.nan, "pop_gravity_100km": np.nan}
        else:
            rows[r.site_id] = geo.population_stats(r.lat, r.lon, path, p["radius_km"], p["gravity_radius_km"])
    return pd.DataFrame.from_dict(rows, orient="index")


def sentinel_subset(sites: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """All Red Sea sites plus a seeded random sample of the others, up to n_sites."""
    s2 = cfg["sentinel2"]
    red = sites[sites["in_red_sea"]]
    rest = sites[~sites["in_red_sea"]]
    k = max(s2["n_sites"] - len(red), 0)
    return pd.concat([red, rest.sample(min(k, len(rest)), random_state=s2["seed"])])


def sentinel_covariates(sites: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    from src.covariates import sentinel

    s2 = cfg["sentinel2"]

    def work(r):
        try:
            return {"site_id": r.site_id, **sentinel.read_site(r.lat, r.lon, s2)}
        except Exception as exc:
            print(f"Sentinel-2 failed for {r.site_id}: {exc}")
            return {"site_id": r.site_id, "s2_n_scenes": 0}

    with ThreadPoolExecutor(s2["workers"]) as ex:
        out = list(ex.map(work, list(sites.itertuples(index=False))))
    return pd.DataFrame(out).set_index("site_id")


def build_covariates(sites: pd.DataFrame | None = None, root: str | Path = REPO_ROOT,
                     sources=("erddap", "coast", "population"), sentinel: bool = False,
                     deadline: float | None = None, reverse: bool = False) -> pd.DataFrame:
    """Return covariates indexed by site_id. `sites` needs site_id, lat, lon, country, in_red_sea (one row per site)."""
    root = Path(root)
    cfg = read_config(root / "configs" / "covariates.yaml")
    if sites is None:
        from src.surveys.load import load_sites

        sites = load_sites(root, level="site")
    sites = sites.drop_duplicates("site_id").reset_index(drop=True)
    parts = []
    if "erddap" in sources:
        parts.append(erddap_covariates(sites, cfg, root / "data" / "raw", root / "data" / "raw" / ("erddap_partial_rev.csv" if reverse else "erddap_partial.csv"), deadline=deadline, reverse=reverse))
    if "coast" in sources:
        parts.append(coast_covariates(sites, cfg, root).to_frame())
    if "population" in sources:
        parts.append(population_covariates(sites, cfg, root))
    if sentinel:
        parts.append(sentinel_covariates(sentinel_subset(sites, cfg), cfg))
    out = pd.concat(parts, axis=1)
    if "erddap" in sources:
        out = out.loc[parts[0].index]  # keep only the sites that were processed before any deadline
    out.index.name = "site_id"
    return out


def units_table() -> pd.DataFrame:
    return pd.DataFrame([(k, u, d) for k, (u, d) in COVARIATE_UNITS.items()], columns=["covariate", "unit", "description"])


def load_covariates(root: str | Path = REPO_ROOT, rebuild: bool = False, **kwargs) -> pd.DataFrame:
    """Read data/derived/covariates.csv if present, else build (needs network and raw files)."""
    root = Path(root)
    cfg = read_config(root / "configs" / "covariates.yaml")
    path = root / cfg["output"]
    if path.exists() and not rebuild:
        return pd.read_csv(path, index_col="site_id")
    return build_covariates(root=root, **kwargs)
