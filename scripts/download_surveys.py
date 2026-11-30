#!/usr/bin/env python
"""Download reef fish survey data and write data/derived/sites.csv.

Downloads use src/common/download.py (size cap, atomic rename) and huggingface_hub. Run from the repository root:
    python scripts/download_surveys.py [--skip-download]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.download import download  # noqa: E402
from src.surveys.lengthweight import build_lw_table  # noqa: E402
from src.surveys.load import build_sites, read_config  # noqa: E402

MAX_BYTES = 1_000_000_000


def wfs_url(cfg: dict, layer: str, cql: str | None = None) -> str:
    url = f"{cfg['wfs_url']}?service=WFS&version=1.0.0&request=GetFeature&typeName={layer}&outputFormat=csv"
    return url + (f"&cql_filter={cql}" if cql else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", default=None, help="deprecated, ignored")
    ap.add_argument("--python", default=None, help="deprecated, ignored")
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()
    cfg = read_config()
    b = cfg["bbox"]
    if not a.skip_download:
        cql = f"BBOX(geom,{b['lon_min']},{b['lat_min']},{b['lon_max']},{b['lat_max']})"
        for key, layer, filt in (("survey_list", cfg["layers"]["survey_list"], None), ("fish", cfg["layers"]["fish"], cql)):
            download(wfs_url(cfg, layer, filt), ROOT / cfg["raw_files"][key], max_size=MAX_BYTES, timeout=600)
    from huggingface_hub import hf_hub_download

    fb = cfg["fishbase"]
    raw_fb = ROOT / "data" / "raw" / "fishbase"
    raw_fb.mkdir(parents=True, exist_ok=True)
    for t in fb["tables"]:
        dst = raw_fb / f"{t}.parquet"
        if not dst.exists():
            cached = hf_hub_download(fb["repo"], f"data/fb/{fb['version']}/parquet/{t}.parquet", repo_type="dataset")
            shutil.copyfile(cached, dst)
    pq = raw_fb
    lw = build_lw_table(pd.read_parquet(pq / "estimate.parquet"), pd.read_parquet(pq / "species.parquet"))
    out = ROOT / cfg["raw_files"]["length_weight"]
    out.parent.mkdir(parents=True, exist_ok=True)
    lw.to_csv(out, index=False)
    print(f"length-weight rows: {len(lw)}")
    sites = build_sites(ROOT, cfg)
    dest = ROOT / cfg["output"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    sites.to_csv(dest, index=False)
    print(f"sites rows: {len(sites)} -> {dest}")


if __name__ == "__main__":
    main()
