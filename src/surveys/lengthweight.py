"""Length-weight parameters and per-record biomass.

Weight model: W = a * L**b, with W in grams and L the total length in centimetres.
Parameters are species-level estimates from FishBase (Froese and Pauly, eds.), taken from the
`estimate` table. Its `Method_ab` column states how each pair was obtained: from relationships
for the species itself, or from genus or (sub)family body-shape groups when the species has none.
The `a` and `b` columns are used as published in the table; the length type (total length) is
assumed to match the Reef Life Survey size classes (UNVERIFIED for individual species).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def weight_g(length_cm, a, b):
    """Weight in grams from total length in cm: W = a * L**b."""
    return np.asarray(a, dtype=float) * np.power(np.asarray(length_cm, dtype=float), np.asarray(b, dtype=float))


def build_lw_table(estimate: pd.DataFrame, species: pd.DataFrame) -> pd.DataFrame:
    """Return a table (species_name, genus, a, b, method) from the FishBase `estimate` and `species` tables."""
    cols = ["SpecCode", "a", "b", "Method_ab"]
    lw = species[["SpecCode", "Genus", "Species"]].merge(estimate[cols], on="SpecCode", how="inner")
    lw = lw.dropna(subset=["a", "b"])
    lw = lw[(lw["a"] > 0) & (lw["b"].between(2.0, 4.0))]
    out = pd.DataFrame(
        {
            "species_name": lw["Genus"].str.strip() + " " + lw["Species"].str.strip(),
            "genus": lw["Genus"].str.strip(),
            "a": lw["a"].astype(float),
            "b": lw["b"].astype(float),
            "method": lw["Method_ab"],
        }
    )
    return out.drop_duplicates("species_name").reset_index(drop=True)


def attach_parameters(records: pd.DataFrame, lw: pd.DataFrame) -> pd.DataFrame:
    """Add columns a, b and lw_level ('species', 'genus' or 'none') to fish records.

    Records of species without parameters get the median a and b of the genus (first word of the
    name), which also covers 'Genus sp.' records. Records with no genus match keep NaN and are
    excluded from biomass; the caller reports their share.
    """
    species = lw.set_index("species_name")[["a", "b"]]
    genus = lw.groupby("genus")[["a", "b"]].median()
    out = records.copy()
    out = out.join(species, on="species_name")
    out["lw_level"] = np.where(out["a"].notna(), "species", "none")
    missing = out["a"].isna()
    if missing.any():
        gen = out.loc[missing, "species_name"].str.split().str[0]
        ga = gen.map(genus["a"])
        gb = gen.map(genus["b"])
        out.loc[missing, "a"] = ga
        out.loc[missing, "b"] = gb
        out.loc[missing & ga.notna(), "lw_level"] = "genus"
    return out


def record_biomass_kg(records: pd.DataFrame) -> pd.Series:
    """Biomass in kg of each record: count * a * L**b / 1000. NaN where no parameters exist."""
    grams = weight_g(records["size_class"], records["a"], records["b"]) * records["total"]
    return pd.Series(grams / 1000.0, index=records.index)
