"""Compare grid-sampled covariates with the cached per-point ERDDAP values and record coverage counts.

Writes results/data/covariate_coverage.json. Reads data/derived/covariates.csv and covariates_point_cache.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cov = pd.read_csv(ROOT / "data/derived/covariates.csv", index_col="site_id")
    pt = pd.read_csv(ROOT / "data/derived/covariates_point_cache.csv", index_col="site_id")
    sites = pd.read_csv(ROOT / "data/derived/sites.csv")
    red = set(sites.loc[sites["in_red_sea"], "site_id"])
    res = {"n_sites": int(len(cov)), "n_red_sea_sites": len(red & set(cov.index)),
           "non_missing": {c: int(cov[c].notna().sum()) for c in cov.columns},
           "non_missing_red_sea": {c: int(cov.loc[cov.index.isin(red), c].notna().sum()) for c in cov.columns},
           "sst_cell_distance_km": cov["sst_cell_distance_km"].describe().round(2).to_dict(),
           "chl_cell_distance_km": cov["chl_cell_distance_km"].describe().round(2).to_dict(),
           "agreement_with_per_point_values": {}}
    both = cov.index.intersection(pt.index)
    for c in ["sst_mean_c", "sst_sd_c", "sst_seasonal_range_c", "chl_mean_mg_m3", "gebco_depth_m", "gebco_rugosity_m"]:
        d = pd.concat([cov.loc[both, c], pt.loc[both, c]], axis=1, keys=["grid", "point"]).dropna()
        res["agreement_with_per_point_values"][c] = {
            "n": int(len(d)), "spearman": round(float(d.corr(method="spearman").iloc[0, 1]), 3),
            "median_abs_difference": round(float((d["grid"] - d["point"]).abs().median()), 4),
            "median_difference_grid_minus_point": round(float((d["grid"] - d["point"]).median()), 4)}
    out = ROOT / "results/data/covariate_coverage.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
