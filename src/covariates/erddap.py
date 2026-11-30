"""Point extraction from ERDDAP griddap datasets (monthly SST, monthly chlorophyll-a, GEBCO bathymetry).

Each site gets a small box request. Responses are cached as CSV under data/raw/erddap/<dataset>/.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd


def griddap_url(server: str, dataset: str, variable: str, lat: float, lon: float, half: float,
                time_range: tuple[str, str] | None = None, descending_lat: bool = True) -> str:
    """CSV griddap URL for a box centred on (lat, lon). ERDDAP needs latitude in axis order, which
    is descending for the MODIS and GEBCO grids used here."""
    lo, hi = lat - half, lat + half
    lat_q = f"({hi:.5f}):({lo:.5f})" if descending_lat else f"({lo:.5f}):({hi:.5f})"
    lon_q = f"({lon - half:.5f}):({lon + half:.5f})"
    t_q = f"[({time_range[0]}):1:({time_range[1]})]" if time_range else ""
    return f"{server}/griddap/{dataset}.csv?{variable}{t_q}[{lat_q}][{lon_q}]".replace("[", "%5B").replace("]", "%5D")


def parse_griddap_csv(text: str, variable: str) -> pd.DataFrame:
    """Parse an ERDDAP CSV response (second line holds units). Returns columns including `variable` as float."""
    df = pd.read_csv(io.StringIO(text), skiprows=[1])
    df[variable] = pd.to_numeric(df[variable], errors="coerce")
    return df


def monthly_series(df: pd.DataFrame, variable: str) -> pd.Series:
    """Spatial mean over valid pixels for each time step."""
    return df.groupby("time")[variable].mean().dropna()


def summarise_series(series: pd.Series) -> dict:
    """Mean, standard deviation of monthly values, and seasonal range of calendar-month means."""
    if series.empty:
        return {"mean": np.nan, "sd": np.nan, "seasonal_range": np.nan, "n_months": 0}
    months = pd.to_datetime(series.index).month
    clim = series.groupby(months).mean()
    return {
        "mean": float(series.mean()),
        "sd": float(series.std(ddof=1)) if len(series) > 1 else np.nan,
        "seasonal_range": float(clim.max() - clim.min()),
        "n_months": int(len(series)),
    }


CACHE_ONLY = False  # when True, never touch the network: missing cache entries are treated as no data


def fetch_text(session, url: str, cache: Path | None, timeout: int = 120) -> str | None:
    """GET a URL with optional file caching. Returns None for 'no data' (HTTP 404) responses."""
    if cache is not None and cache.exists():
        return cache.read_text()
    if CACHE_ONLY:
        return None
    for attempt in range(8):
        r = session.get(url, timeout=timeout)
        if r.status_code != 429:  # rate limited: wait and retry
            break
        time.sleep(4.0 * (attempt + 1))
    if r.status_code == 404:
        return None
    r.raise_for_status()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(r.text)
    return r.text


def extract_series_stats(session, server: str, spec: dict, site_id: str, lat: float, lon: float,
                         halves: list[float], raw_dir: Path) -> dict:
    """Monthly time-series statistics for one site, widening the box until valid pixels exist."""
    for half in halves:
        url = griddap_url(server, spec["dataset"], spec["variable"], lat, lon, half, (spec["time_start"], spec["time_end"]))
        cache = raw_dir / "erddap" / spec["dataset"] / f"{site_id}_{half}.csv"
        text = fetch_text(session, url, cache)
        if text is None:
            continue
        series = monthly_series(parse_griddap_csv(text, spec["variable"]), spec["variable"])
        if len(series):
            return {**summarise_series(series), "box_half_deg": half}
    return {**summarise_series(pd.Series(dtype=float)), "box_half_deg": np.nan}


def extract_bathymetry(session, server: str, spec: dict, site_id: str, lat: float, lon: float, raw_dir: Path) -> dict:
    """GEBCO seabed depth (m, positive down; median in the inner box) and rugosity (sd of elevation in the outer box).

    One request covers the outer box; the inner box is cut from the same response."""
    half_out, half_in = spec["rugosity_half_width_deg"], spec["depth_half_width_deg"]
    url = griddap_url(server, spec["dataset"], spec["variable"], lat, lon, half_out)
    text = fetch_text(session, url, raw_dir / "erddap" / spec["dataset"] / f"{site_id}_{half_out}.csv")
    if not text:
        return {"gebco_depth_m": np.nan, "gebco_rugosity_m": np.nan}
    df = parse_griddap_csv(text, spec["variable"])
    inner = df[(df["latitude"] - lat).abs().le(half_in) & (df["longitude"] - lon).abs().le(half_in)][spec["variable"]]
    outer = df[spec["variable"]]
    return {
        "gebco_depth_m": float(-inner.median()) if len(inner) else np.nan,
        "gebco_rugosity_m": float(outer.std(ddof=1)) if len(outer) > 1 else np.nan,
    }
