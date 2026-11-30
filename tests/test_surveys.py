import numpy as np
import pandas as pd
import pytest

from src.surveys import lengthweight as lwm
from src.surveys.load import SITE_COLUMNS, aggregate_sites, in_bbox, load_sites, transect_biomass

RED_SEA = {"lon_min": 32.0, "lat_min": 12.0, "lon_max": 44.0, "lat_max": 30.0}


def lw_table():
    return pd.DataFrame(
        {"species_name": ["Chaetodon auriga", "Lutjanus gibbus"], "genus": ["Chaetodon", "Lutjanus"],
         "a": [0.02, 0.01], "b": [3.0, 3.0], "method": ["x", "x"]}
    )


def test_weight_formula_grams():
    # 0.02 * 10**3 = 20 g
    assert lwm.weight_g(10.0, 0.02, 3.0) == pytest.approx(20.0)


def test_genus_fallback_and_unmatched():
    rec = pd.DataFrame({"species_name": ["Chaetodon auriga", "Chaetodon sp.", "Unknownus fish"],
                        "size_class": [10.0, 10.0, 10.0], "total": [2, 1, 1]})
    out = lwm.attach_parameters(rec, lw_table())
    assert list(out["lw_level"]) == ["species", "genus", "none"]
    kg = lwm.record_biomass_kg(out)
    assert kg.iloc[0] == pytest.approx(2 * 20.0 / 1000)
    assert kg.iloc[1] == pytest.approx(20.0 / 1000)
    assert np.isnan(kg.iloc[2])


def test_build_lw_table_filters_and_names():
    est = pd.DataFrame({"SpecCode": [1, 2, 3], "a": [0.01, np.nan, 0.01], "b": [3.0, 3.0, 9.0], "Method_ab": ["m"] * 3})
    sp = pd.DataFrame({"SpecCode": [1, 2, 3], "Genus": ["A", "B", "C"], "Species": ["x", "y", "z"]})
    out = lwm.build_lw_table(est, sp)
    assert list(out["species_name"]) == ["A x"]


def synthetic():
    sl = pd.DataFrame({
        "survey_id": [1, 2, 3], "country": ["Egypt", "Egypt", "Fiji"], "area": ["a", "a", "b"],
        "site_code": ["S1", "S1", "S2"], "latitude": [27.0, 27.0, -17.0], "longitude": [34.0, 34.0, 178.0],
        "depth": [5.0, 7.0, 6.0], "survey_date": ["2020-01-01", "2020-01-01", "2021-05-05"],
    })
    fish = pd.DataFrame({
        "survey_id": [1, 1, 3], "species_name": ["Chaetodon auriga", "Lutjanus gibbus", "Chaetodon auriga"],
        "size_class": [10.0, 20.0, 10.0], "total": [10, 1, 5], "biomass": [100.0, 200.0, 50.0],
    })
    return sl, fish


def test_transect_biomass_keeps_empty_transects_and_scales_to_hectare():
    sl, fish = synthetic()
    tr = transect_biomass(fish, lw_table(), sl, area_m2=500.0).set_index("survey_id")
    # survey 1: 10 * 20 g + 1 * 80 g = 280 g = 0.28 kg over 500 m2 -> 5.6 kg/ha
    assert tr.loc[1, "biomass_kg_ha"] == pytest.approx(0.28 / 500 * 10_000)
    assert tr.loc[2, "biomass_kg_ha"] == 0.0
    assert tr.loc[3, "biomass_kg_ha"] == pytest.approx(5 * 20 / 1000 / 500 * 10_000)


def test_aggregate_sites_columns_and_red_sea_flag():
    sl, fish = synthetic()
    tr = transect_biomass(fish, lw_table(), sl, 500.0)
    sites = aggregate_sites(tr, "test", RED_SEA)
    assert set(SITE_COLUMNS).issubset(sites.columns)
    s1 = sites[sites.site_id == "S1"].iloc[0]
    assert s1.n_transects == 2
    assert s1.biomass_kg_ha == pytest.approx((5.6 + 0.0) / 2)
    assert s1.depth_m == pytest.approx(6.0)
    assert bool(s1.in_red_sea) and not bool(sites[sites.site_id == "S2"].iloc[0].in_red_sea)


def test_in_bbox():
    assert bool(in_bbox(27.0, 34.0, RED_SEA)) and not bool(in_bbox(-17.0, 178.0, RED_SEA))


def test_load_sites_levels(tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "data" / "derived").mkdir(parents=True)
    (tmp_path / "configs" / "sites.yaml").write_text("output: data/derived/sites.csv\n")
    pd.DataFrame({
        "site_id": ["A", "A", "B"], "lat": [1.0, 1.0, 2.0], "lon": [3.0, 3.0, 4.0],
        "survey_date": ["2019-01-01", "2020-01-01", "2020-02-02"], "depth_m": [5.0, 7.0, 4.0],
        "biomass_kg_ha": [100.0, 300.0, 50.0], "n_transects": [2, 2, 1], "source": ["t"] * 3,
        "country": ["x"] * 3, "area": ["y"] * 3, "ecoregion": ["e"] * 3, "realm": ["r"] * 3,
        "n_species": [3.0] * 3, "rls_biomass_kg_ha": [1.0] * 3, "in_red_sea": [False] * 3,
    }).to_csv(tmp_path / "data" / "derived" / "sites.csv", index=False)
    by_survey = load_sites(tmp_path)
    by_site = load_sites(tmp_path, level="site")
    assert len(by_survey) == 3 and len(by_site) == 2
    a = by_site.set_index("site_id").loc["A"]
    assert a.biomass_kg_ha == 200.0 and a.n_transects == 4 and a.survey_date == "2020-01-01"
    with pytest.raises(ValueError):
        load_sites(tmp_path, level="bad")
