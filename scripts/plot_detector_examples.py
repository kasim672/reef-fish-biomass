#!/usr/bin/env python
"""Draw ground-truth and predicted fish boxes for a fixed selection of test images (illustration only).

    python scripts/plot_detector_examples.py --checkpoint outputs/detector/best.pt \
        --test-metrics results/detector/test_metrics.json --out figures/results/detector_examples.png

It refuses to run before the single test-split evaluation (step B2) has written its metrics file, so it cannot
influence model selection. Images are chosen with a fixed seed. Predicted boxes are drawn when their score is at
or above the configured threshold (`eval.score_thresh` in configs/video.yaml), the threshold used for counting.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402


def choose_indices(n_items: int, k: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n_items, size=min(k, n_items), replace=False))


@torch.no_grad()
def predict(model, samples: list[dict], device) -> list[dict]:
    model.eval()
    outs = model([s["image"].to(device) for s in samples])
    return [{k: v.detach().cpu() for k, v in o.items()} for o in outs]


def draw(samples: list[dict], preds: list[dict], score_thresh: float, path: str | Path, ncols: int = 3) -> Path:
    n = len(samples)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, s, p in zip(axes.ravel(), samples, preds):
        ax.imshow(s["image"].permute(1, 2, 0).clamp(0, 1).numpy())
        for b in s["boxes"].tolist():
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#2ecc71", lw=1.6))
        keep = p["scores"] >= score_thresh
        for b, sc in zip(p["boxes"][keep].tolist(), p["scores"][keep].tolist()):
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#e67e22",
                                           lw=1.4, ls="--"))
            ax.text(b[0], b[1] - 2, f"{sc:.2f}", color="#e67e22", fontsize=6)
        idx = s.get("meta", {}).get("index", "?")
        ax.set_title(f"test image {idx}: {len(s['boxes'])} fish, {int(keep.sum())} detected", fontsize=8)
    handles = [patches.Patch(fill=False, ec="#2ecc71", label="ground truth"),
               patches.Patch(fill=False, ec="#e67e22", ls="--", label=f"prediction, score >= {score_thresh:g}")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "video.yaml"))
    ap.add_argument("--checkpoint", default=str(ROOT / "outputs" / "detector" / "best.pt"))
    ap.add_argument("--test-metrics", default=str(ROOT / "results" / "detector" / "test_metrics.json"))
    ap.add_argument("--out", default=str(ROOT / "figures" / "results" / "detector_examples.png"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    if not Path(a.test_metrics).exists():
        ap.error(f"{a.test_metrics} does not exist: the test split must be scored (step B2) before plotting examples")
    if Path(a.out).exists() and not a.overwrite:
        ap.error(f"{a.out} exists (use --overwrite)")
    from src.video.detector import build_detector
    from src.video.registry import get_dataset

    cfg = yaml.safe_load(Path(a.config).read_text())
    d, m = cfg["dataset"], cfg["model"]
    ds = get_dataset(d["name"], root=d["root"], split="test", fish_only=d["fish_only"],
                     split_by=d.get("split_by", "frame"), split_seed=d.get("split_seed", 0), cache_dir=d.get("cache_dir"))
    samples = [ds[i] for i in choose_indices(len(ds), a.n, a.seed)]
    model = build_detector(m["num_classes"], None, m["min_size"], m["max_size"])
    model.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=True))
    model.to(a.device)
    out = draw(samples, predict(model, samples, a.device), cfg["eval"]["score_thresh"], a.out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
