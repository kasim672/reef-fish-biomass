import numpy as np
import pandas as pd
import pytest

from src.covariates import build, erddap, geo, sentinel

CSV = (
    "time,latitude,longitude,sst\nUTC,degrees_north,degrees_east,degree_C\n"
    "2020-01-16T00:00:00Z,10.0,40.0,20.0\n2020-01-16T00:00:00Z,10.0,40.04,22.0\n"
    "2020-07-16T00:00:00Z,10.0,40.0,28.0\n2020-07-16T00:00:00Z,10.0,40.04,\n"
)


class FakeResponse:
    def __init__(self, status, text=""):
        self.status_code, self.text = status, text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, timeout=0):
        self.calls.append(url)
        return self.responses.pop(0)


def test_griddap_url_descending_latitude():
    url = erddap.griddap_url("http://s", "ds", "sst", 10.0, 40.0, 0.05, ("2003-01-16T00:00:00Z", "2004-01-16T00:00:00Z"))
    assert url.startswith("http://s/griddap/ds.csv?sst%5B(2003-01-16T00:00:00Z):1:(2004-01-16T00:00:00Z)%5D")
    assert "%5B(10.05000):(9.95000)%5D" in url and "%5B(39.95000):(40.05000)%5D" in url


def test_parse_and_summarise():
    series = erddap.monthly_series(erddap.parse_griddap_csv(CSV, "sst"), "sst")
    assert list(series) == [21.0, 28.0]
    s = erddap.summarise_series(series)
    assert s["mean"] == pytest.approx(24.5) and s["seasonal_range"] == pytest.approx(7.0) and s["n_months"] == 2
    assert erddap.summarise_series(pd.Series(dtype=float))["n_months"] == 0


def test_fetch_text_retries_on_429_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(erddap.time, "sleep", lambda s: None)
    sess = FakeSession([FakeResponse(429), FakeResponse(200, "abc")])
    cache = tmp_path / "x" / "c.csv"
    assert erddap.fetch_text(sess, "u", cache) == "abc"
    assert len(sess.calls) == 2 and cache.read_text() == "abc"
    assert erddap.fetch_text(FakeSession([]), "u", cache) == "abc"  # served from cache


def test_fetch_text_404_returns_none():
    assert erddap.fetch_text(FakeSession([FakeResponse(404)]), "u", None) is None


def test_extract_series_stats_widens_box(tmp_path):
    empty = "time,latitude,longitude,sst\nUTC,degrees_north,degrees_east,degree_C\n2020-01-16T00:00:00Z,10.0,40.0,\n"
    sess = FakeSession([FakeResponse(200, empty), FakeResponse(200, CSV)])
    spec = {"dataset": "ds", "variable": "sst", "time_start": "a", "time_end": "b"}
    out = erddap.extract_series_stats(sess, "http://s", spec, "S1", 10.0, 40.0, [0.05, 0.15], tmp_path)
    assert out["box_half_deg"] == 0.15 and out["mean"] == pytest.approx(24.5)


def test_extract_bathymetry_inner_and_outer_box(tmp_path):
    rows = ["latitude,longitude,elevation", "degrees_north,degrees_east,m"]
    rows += ["10.0,40.0,-10", "10.005,40.0,-20", "10.02,40.02,-100", "9.98,40.02,-300"]
    spec = {"dataset": "g", "variable": "elevation", "depth_half_width_deg": 0.01, "rugosity_half_width_deg": 0.03}
    out = erddap.extract_bathymetry(FakeSession([FakeResponse(200, "\n".join(rows))]), "http://s", spec, "S1", 10.0, 40.0, tmp_path)
    assert out["gebco_depth_m"] == pytest.approx(15.0)
    assert out["gebco_rugosity_m"] == pytest.approx(np.std([-10, -20, -100, -300], ddof=1))


def test_haversine_one_degree_of_latitude():
    assert geo.haversine_km(0.0, 0.0, 1.0, 0.0) == pytest.approx(111.19, abs=0.1)


def test_distance_to_coast_synthetic_land():
    import geopandas as gpd
    from shapely.geometry import box

    land = gpd.GeoDataFrame(geometry=[box(0.0, 0.0, 1.0, 1.0)], crs="EPSG:4326")
    d = geo.distance_to_coast_km(0.5, 1.1, land)  # 0.1 degree east of the coast at 0.5 N
    assert d == pytest.approx(11.1, abs=0.2)
    assert geo.distance_to_coast_km(0.5, 0.5, land) == 0.0


def test_population_stats_synthetic_raster(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    arr = np.zeros((200, 200), dtype="float32")
    arr[100, 100] = 1000.0  # one populated cell near the centre of a 0.01 degree grid
    path = tmp_path / "pop.tif"
    tr = from_origin(0.0, 2.0, 0.01, 0.01)
    with rasterio.open(path, "w", driver="GTiff", height=200, width=200, count=1, dtype="float32", crs="EPSG:4326", transform=tr, nodata=-99999.0) as ds:
        ds.write(arr, 1)
    lat, lon = 2.0 - 100.5 * 0.01, 100.5 * 0.01
    out = geo.population_stats(lat, lon, path, radius_km=5.0, gravity_radius_km=20.0)
    assert out["pop_50km"] == pytest.approx(1000.0)
    assert out["pop_gravity_100km"] == pytest.approx(1000.0 / 1.0 ** 2)  # distance floored at 1 km


def test_sentinel_scene_metrics_and_combine():
    rng = np.random.default_rng(0)
    shape = (20, 20)
    bands = {"B02": np.full(shape, 0.03), "B03": np.full(shape, 0.04), "B04": np.full(shape, 0.02),
             "B08": np.full(shape, 0.01)}
    bands["B03"] = bands["B03"] + rng.normal(0, 0.002, shape)
    scl = np.full(shape, 6)
    scl[:5, :] = 9  # cloud rows
    m = sentinel.scene_metrics(bands, scl)
    assert m["s2_ndwi"] == pytest.approx((0.04 - 0.01) / (0.04 + 0.01), abs=0.01)
    assert m["s2_water_fraction"] == pytest.approx(1.0)
    assert sentinel.scene_metrics(bands, np.full(shape, 9)) is None
    comb = sentinel.combine_scenes([m, {**m, "s2_ndwi": m["s2_ndwi"] + 0.2}])
    assert comb["s2_n_scenes"] == 2 and comb["s2_ndwi"] == pytest.approx(m["s2_ndwi"] + 0.1)
    assert sentinel.combine_scenes([]) == {"s2_n_scenes": 0}


def test_sentinel_box_around_size():
    w, s, e, n = sentinel.box_around(0.0, 0.0, 500.0)
    assert (n - s) * 111_320 == pytest.approx(1000.0, rel=0.01)


def test_build_covariates_index_and_columns(tmp_path, monkeypatch):
    sites = pd.DataFrame({"site_id": ["A", "B"], "lat": [1.0, 2.0], "lon": [3.0, 4.0],
                          "country": ["Egypt", "Fiji"], "in_red_sea": [True, False]})
    monkeypatch.setattr(build, "erddap_covariates", lambda s, cfg, raw, checkpoint=None, deadline=None, reverse=False:
                        pd.DataFrame({"sst_mean_c": [27.0, 28.0]}, index=pd.Index(["A", "B"], name="site_id")))
    monkeypatch.setattr(build, "coast_covariates", lambda s, cfg, root: pd.Series([5.0, 9.0], index=s["site_id"], name="dist_coast_km"))
    monkeypatch.setattr(build, "population_covariates", lambda s, cfg, root: pd.DataFrame(
        {"pop_50km": [10.0, np.nan], "pop_gravity_100km": [1.0, np.nan]}, index=s["site_id"]))
    out = build.build_covariates(sites, build.REPO_ROOT)
    assert out.index.name == "site_id" and list(out.index) == ["A", "B"]
    assert {"sst_mean_c", "dist_coast_km", "pop_50km"} <= set(out.columns)


def test_units_table_covers_documented_columns():
    u = build.units_table()
    assert {"sst_mean_c", "chl_mean_mg_m3", "gebco_depth_m", "dist_coast_km", "s2_ndwi"} <= set(u["covariate"])
    assert u["unit"].notna().all()


def test_sentinel_subset_includes_all_red_sea_sites():
    sites = pd.DataFrame({"site_id": [f"S{i}" for i in range(100)], "in_red_sea": [i < 5 for i in range(100)]})
    sub = build.sentinel_subset(sites, build.read_config())
    assert sites[sites.in_red_sea].site_id.isin(sub.site_id).all()
    assert len(sub) == build.read_config()["sentinel2"]["n_sites"]
