#!/usr/bin/env python
"""Download the Brackish detection dataset (3 parquet shards, 0.54 GB, CC-BY-4.0) and the COCO
Faster R-CNN weights (0.18 GB, BSD-3-Clause). The weights are checked against their expected size and SHA-256.

    python scripts/download_video_data.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.download import download  # noqa: E402

WEIGHTS_URL = "https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
WEIGHTS_SIZE = 175221657
WEIGHTS_SHA256 = "dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf"
HF_REPO = "moondream/brackish_underwater"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", default=None, help="deprecated, ignored")
    ap.parse_args()
    download(WEIGHTS_URL, ROOT / "data/raw/weights/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth",
             expected_size=WEIGHTS_SIZE, checksum=f"sha256:{WEIGHTS_SHA256}", max_size=WEIGHTS_SIZE, timeout=600)
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(HF_REPO, repo_type="dataset", allow_patterns=["data/*.parquet"],
                                  local_dir=ROOT / "data/raw/brackish_hf"))
    link = ROOT / "data/raw/brackish"
    if not link.exists():
        link.symlink_to(snap / "data", target_is_directory=True)
    print(f"Brackish shards in {link}")


if __name__ == "__main__":
    main()
