"""Compare the Reef Life Survey supplied per-record biomass with a*L^b from FishBase parameters.

For each record with species-level parameters the script computes ratio = (biomass / total) / (a * size_class**b)
and the implied length factor k = ratio**(1/b), the factor by which the RLS weight corresponds to a longer
or shorter fish than the size-class label. Output: data/derived/biomass_column_comparison.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

from src.surveys.lengthweight import attach_parameters  # noqa: E402


def main() -> None:
    f = pd.read_csv(ROOT / "data/raw/rls/m1_indopacific.csv", usecols=["species_name", "size_class", "total", "biomass"])
    lw = pd.read_csv(ROOT / "data/raw/fishbase/length_weight.csv")
    r = attach_parameters(f, lw)
    r = r[(r.lw_level == "species") & (r.total > 0) & (r.biomass > 0)].copy()
    r["ratio"] = (r.biomass / r.total) / (r.a * r.size_class ** r.b)
    r["k"] = r.ratio ** (1.0 / r.b)
    out = r.groupby("size_class").agg(n_records=("ratio", "size"), median_ratio=("ratio", "median"),
                                      median_length_factor=("k", "median"), iqr_length_factor=("k", lambda x: x.quantile(.75) - x.quantile(.25)))
    out.round(4).to_csv(ROOT / "data/derived/biomass_column_comparison.csv")
    print(out.round(4).to_string())
    print("species-level records used:", len(r), "of", len(f))


if __name__ == "__main__":
    main()
