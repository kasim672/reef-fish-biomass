#!/usr/bin/env python
"""Evaluate the selected detector checkpoint once on the test split.

    python scripts/evaluate_detector.py --config configs/video.yaml --checkpoint <dir>/best.pt --out results/detector/test_metrics.json

The checkpoint is `best.pt`, chosen by validation mAP at IoU 0.5 during training (the test split plays no part in
the choice). The script refuses to overwrite an existing output file, so the test split is scored once per output
path. `--max-images` limits the number of images and is for smoke tests only; the file then says so.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.video.detector import build_detector  # noqa: E402
from src.video.evaluate import evaluate_loader  # noqa: E402
from src.video.registry import collate, get_dataset  # noqa: E402
from src.video.train import worker_init_fn  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "video.yaml"))
    ap.add_argument("--checkpoint", required=True, help="best.pt written by train_detector.py")
    ap.add_argument("--out", required=True, help="JSON file to write; must not exist")
    ap.add_argument("--max-images", type=int, default=None, help="smoke tests only")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if out.exists():
        ap.error(f"{out} exists: the test split is scored once per output file")
    cfg = yaml.safe_load(Path(a.config).read_text())
    d, m, t = cfg["dataset"], cfg["model"], cfg["train"]
    ds = get_dataset(d["name"], root=d["root"], split="test", fish_only=d["fish_only"],
                     split_by=d.get("split_by", "frame"), split_seed=d.get("split_seed", 0),
                     cache_dir=d.get("cache_dir"), max_items=a.max_images)
    loader = DataLoader(ds, batch_size=t["batch_size"], num_workers=t["num_workers"], collate_fn=collate,
                        worker_init_fn=worker_init_fn, generator=torch.Generator().manual_seed(t["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_detector(m["num_classes"], None, m["min_size"], m["max_size"])
    model.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=True))
    model.to(device)
    metrics = evaluate_loader(model, loader, device, cfg["eval"]["score_thresh"])
    log_path = Path(a.checkpoint).parent / "log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    best = max(log, key=lambda r: r["map50"]) if log else None
    result = {
        "split": "test", "split_by": d.get("split_by", "frame"), "split_seed": d.get("split_seed", 0),
        "n_images": metrics["n_images"], "smoke_subset": a.max_images is not None,
        "map50": metrics["map50"], "count_mae": metrics["count_mae"], "count_rmse": metrics["count_rmse"],
        "count_bias": metrics["count_bias"], "score_thresh": metrics["score_thresh"],
        "selected_epoch": best["epoch"] if best else None,
        "selected_val_map50": best["map50"] if best else None,
        "train_seed": t["seed"], "epochs_configured": t["epochs"],
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
