"""Build and load the site-level reef fish biomass table.

`sites` has one row per site and survey date with the columns in SITE_COLUMNS, followed by
descriptive columns. Biomass is in kg per hectare, computed from counts and size classes with
FishBase length-weight parameters (see src/surveys/lengthweight.py and docs/data_card.md).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from src.surveys.lengthweight import attach_parameters, build_lw_table, record_biomass_kg

SITE_COLUMNS = ["site_id", "lat", "lon", "survey_date", "depth_m", "biomass_kg_ha", "n_transects", "source"]
EXTRA_COLUMNS = ["country", "area", "ecoregion", "realm", "n_species", "rls_biomass_kg_ha", "in_red_sea"]
M2_PER_HA = 10_000.0
REPO_ROOT = Path(__file__).resolve().parents[2]


def read_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else REPO_ROOT / "configs" / "sites.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def in_bbox(lat, lon, box: dict):
    return (lat >= box["lat_min"]) & (lat <= box["lat_max"]) & (lon >= box["lon_min"]) & (lon <= box["lon_max"])


def transect_biomass(fish: pd.DataFrame, lw: pd.DataFrame, survey_list: pd.DataFrame, area_m2: float):
    """Biomass per transect in kg/ha. Transects without fish records are kept with zero biomass."""
    rec = attach_parameters(fish, lw)
    rec["biomass_kg"] = record_biomass_kg(rec)
    by = rec.groupby("survey_id").agg(
        biomass_kg=("biomass_kg", "sum"),
        rls_biomass_g=("biomass", "sum"),
        n_species=("species_name", "nunique"),
    )
    out = survey_list.set_index("survey_id").join(by, how="left")
    out[["biomass_kg", "rls_biomass_g", "n_species"]] = out[["biomass_kg", "rls_biomass_g", "n_species"]].fillna(0)
    out["biomass_kg_ha"] = out["biomass_kg"] / area_m2 * M2_PER_HA
    out["rls_biomass_kg_ha"] = out["rls_biomass_g"] / 1000.0 / area_m2 * M2_PER_HA
    share_unmatched = float((rec["lw_level"] == "none").mean()) if len(rec) else 0.0
    out.attrs["share_records_without_lw"] = share_unmatched
    return out.reset_index()


def aggregate_sites(transects: pd.DataFrame, source: str, red_sea_box: dict) -> pd.DataFrame:
    """Average transects of the same site and date. n_transects counts the transects averaged."""
    g = transects.groupby(["site_code", "survey_date"], sort=True)
    sites = g.agg(
        lat=("latitude", "first"),
        lon=("longitude", "first"),
        depth_m=("depth", "mean"),
        biomass_kg_ha=("biomass_kg_ha", "mean"),
        n_transects=("survey_id", "nunique"),
        country=("country", "first"),
        area=("area", "first"),
        n_species=("n_species", "mean"),
        rls_biomass_kg_ha=("rls_biomass_kg_ha", "mean"),
    ).reset_index()
    sites = sites.rename(columns={"site_code": "site_id"})
    sites["source"] = source
    sites["in_red_sea"] = in_bbox(sites["lat"], sites["lon"], red_sea_box)
    return sites


def build_sites(root: str | Path = REPO_ROOT, config: dict | None = None) -> pd.DataFrame:
    """Read raw RLS files under `root` and return the site table (not written to disk)."""
    root = Path(root)
    cfg = config or read_config(root / "configs" / "sites.yaml")
    fish = pd.read_csv(
        root / cfg["raw_files"]["fish"],
        usecols=["survey_id", "ecoregion", "realm", "species_name", "size_class", "total", "biomass"],
    )
    sl = pd.read_csv(
        root / cfg["raw_files"]["survey_list"],
        usecols=["survey_id", "country", "area", "site_code", "latitude", "longitude", "depth", "survey_date", "methods"],
        dtype={"methods": str},
    )
    sl = sl[sl["methods"].fillna("").str.split(r",\s*").apply(lambda m: "1" in m)]
    sl = sl[in_bbox(sl["latitude"], sl["longitude"], cfg["bbox"])]
    sl = sl[sl["depth"].between(0, cfg["max_depth_m"])]
    fish = fish[fish["survey_id"].isin(sl["survey_id"])]
    lw = pd.read_csv(root / cfg["raw_files"]["length_weight"])
    area = cfg["transect"]["blocks_per_transect"] * cfg["transect"]["block_area_m2"]
    tr = transect_biomass(fish, lw, sl, area)
    sites = aggregate_sites(tr, "Reef Life Survey (AODN M1)", cfg["red_sea_bbox"])
    eco = fish.drop_duplicates("survey_id").merge(sl[["survey_id", "site_code"]], on="survey_id")
    eco = eco.drop_duplicates("site_code").set_index("site_code")[["ecoregion", "realm"]]
    sites = sites.join(eco, on="site_id")
    sites["survey_date"] = pd.to_datetime(sites["survey_date"]).dt.strftime("%Y-%m-%d")
    return sites[SITE_COLUMNS + EXTRA_COLUMNS].reset_index(drop=True)


def load_sites(root: str | Path = REPO_ROOT, level: str = "survey", rebuild: bool = False) -> pd.DataFrame:
    """Return the `sites` DataFrame.

    level='survey' gives one row per site and survey date. level='site' gives one row per site:
    mean biomass over surveys, the latest survey date, and n_transects summed.
    """
    root = Path(root)
    cfg = read_config(root / "configs" / "sites.yaml")
    path = root / cfg["output"]
    if path.exists() and not rebuild:
        sites = pd.read_csv(path)
    else:
        sites = build_sites(root, cfg)
    if level == "survey":
        return sites
    if level != "site":
        raise ValueError("level must be 'survey' or 'site'")
    agg = {"lat": "first", "lon": "first", "survey_date": "max", "depth_m": "mean", "biomass_kg_ha": "mean",
           "n_transects": "sum", "source": "first", "country": "first", "area": "first", "ecoregion": "first",
           "realm": "first", "n_species": "mean", "rls_biomass_kg_ha": "mean", "in_red_sea": "first"}
    return sites.groupby("site_id", as_index=False).agg(agg)[list(sites.columns)]
