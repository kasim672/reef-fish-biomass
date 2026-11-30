"""Bulk gridded downloads for the survey bounding box (32 to 180 E, 25 S to 30 N), replacing per-point requests.

Products (NOAA CoastWatch ERDDAP, one request per time slice, spatial stride 3 = 0.125 degrees):
  SST   erdMH1sstdmdayR20190SQ  MODIS Aqua monthly SST 4 km, every 5th month 2003-2021
  CHL   erdMH1chlamday          MODIS Aqua monthly chlorophyll-a 4 km, every 5th month 2003-2022
  GEBCO_2020                    stride 6 (0.025 degrees), four longitude chunks
Every file is fetched with src/common/download.py (size cap, atomic rename). The script is resumable (existing files are skipped).
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.download import DEFAULT_USER_AGENT, DownloadError, download  # noqa: E402

MAX_BYTES = 40_000_000  # each slice is about 2 MB
SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
PRODUCTS = {
    "sst": ("erdMH1sstdmdayR20190SQ", "sstMasked"),
    "chl": ("erdMH1chlamday", "chlorophyll"),
}
BBOX = {"lat_n": 30, "lat_s": -25, "lon_w": 32, "lon_e": 179.98}


def time_steps(dataset: str, every: int) -> list[str]:
    req = urllib.request.Request(f"{SERVER}/{dataset}.csv?time", headers={"User-Agent": DEFAULT_USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        text = resp.read().decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))[2:]
    return [row[0] for row in rows][::every]


def url_for(dataset: str, var: str, t: str, stride: int) -> str:
    q = f"{var}[({t}):({t})][({BBOX['lat_n']}):{stride}:({BBOX['lat_s']})][({BBOX['lon_w']}):{stride}:({BBOX['lon_e']})]"
    return f"{SERVER}/{dataset}.nc?" + quote(q, safe="():,-")


def fetch(url: str, out: Path, note: str, tries: int = 4) -> bool:
    if out.exists() and out.stat().st_size > 0:
        return True
    for k in range(tries):
        try:
            download(url, out, max_size=MAX_BYTES, timeout=400)
            if out.stat().st_size > 1000 and out.read_bytes()[:3] == b"CDF":
                return True
            out.unlink(missing_ok=True)
            reason = "response is not a NetCDF file"
        except (DownloadError, OSError) as err:
            reason = str(err)
        print(f"retry {k + 1} for {out.name}: {reason}", flush=True)
        time.sleep(10 * (k + 1))
    return False


def gebco_urls(stride: int = 6) -> list[tuple[str, str]]:
    edges = [32, 70, 110, 145, 179.98]
    out = []
    for i in range(4):
        w, e = edges[i] + (0.0 if i == 0 else 0.0042), edges[i + 1]
        q = f"elevation[({BBOX['lat_n']}):{stride}:({BBOX['lat_s']})][({w}):{stride}:({e})]"
        out.append((f"gebco_{i}.nc", f"{SERVER}/GEBCO_2020.nc?" + quote(q, safe="():,-.")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=5, help="use every n-th monthly time step")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=["sst", "chl", "gebco"])
    a = ap.parse_args()
    jobs = []
    for key in [k for k in a.only if k in PRODUCTS]:
        ds, var = PRODUCTS[key]
        d = ROOT / "data" / "raw" / "grids" / key
        d.mkdir(parents=True, exist_ok=True)
        for t in time_steps(ds, a.every):
            jobs.append((url_for(ds, var, t, a.stride), d / f"{t[:7]}.nc", f"{ds} {t}"))
    if "gebco" in a.only:
        d = ROOT / "data" / "raw" / "grids" / "gebco"
        d.mkdir(parents=True, exist_ok=True)
        jobs += [(u, d / n, "GEBCO_2020 stride 6") for n, u in gebco_urls()]
    print(f"{len(jobs)} requests", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        ok = list(ex.map(lambda j: fetch(*j), jobs))
    print(f"done: {sum(ok)} / {len(ok)} files present", flush=True)


if __name__ == "__main__":
    main()
