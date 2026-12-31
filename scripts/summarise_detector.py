#!/usr/bin/env python
"""Summarise the detector run (experiment E5) into one table, one JSON file and one figure.

    python scripts/summarise_detector.py --detector-dir outputs/detector \
        --test-metrics results/detector/test_metrics.json --logs-dir outputs/logs \
        --out-dir results/summary_detector --figure figures/results/detector_training_curve.png

Reads the per-epoch log written by `train_detector.py` (`log.json` next to the checkpoints) and the single
test-split evaluation written by `evaluate_detector.py`. Test metrics are copied, never recomputed. The selected
epoch is found with the same rule as the training code (highest validation mAP at IoU 0.5; `best.pt` is replaced
only on a strict improvement, so ties go to the earliest epoch) and is checked against the test file.
Writes new files only: it stops if a target file exists and `--overwrite` is not given.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

EPOCH_COLS = ["epoch", "train_loss", "map50", "mar100_iou50", "count_mae", "count_rmse", "count_bias",
              "seconds", "n_images", "score_thresh"]
TEST_KEYS = ["split", "split_by", "split_seed", "n_images", "smoke_subset", "map50", "count_mae", "count_rmse",
             "count_bias", "score_thresh", "selected_epoch", "selected_val_map50", "train_seed",
             "epochs_configured", "date_utc"]
SELECTION_RULE = ("highest validation mAP at IoU 0.5; ties go to the earliest epoch, because best.pt is replaced "
                  "only on a strict improvement (src/video/train.py)")
RESUME_RE = re.compile(r"resumed from epoch (\d+), step (\d+)")


def load_log(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text())
    log = data["log"] if isinstance(data, dict) else data
    if not log:
        raise ValueError(f"{path}: no epoch is logged")
    for r in log:
        if "epoch" not in r or "map50" not in r:
            raise ValueError(f"{path}: every entry needs 'epoch' and 'map50'")
    return log


def epoch_table(log: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(log)
    df = df[[c for c in EPOCH_COLS if c in df.columns]].copy()
    df.insert(1, "round", df["epoch"].astype(int) + 1)
    return df


def select_epoch(log: list[dict]) -> dict:
    """The epoch whose weights are in best.pt: the first strict maximum of validation mAP@0.5."""
    best, chosen = -1.0, None
    for r in log:
        if r["map50"] > best:
            best, chosen = r["map50"], r
    return {"epoch": int(chosen["epoch"]), "round": int(chosen["epoch"]) + 1, "val_map50": float(chosen["map50"]),
            "rule": SELECTION_RULE}


def resume_events(logs_dir: str | Path) -> dict:
    """Interruptions and resumes, copied from the run logs (no interpretation)."""
    logs_dir = Path(logs_dir)
    b1 = logs_dir / "B1_train_detector.log"
    resumes = []
    if b1.exists():
        resumes = [{"epoch": int(m.group(1)), "step": int(m.group(2))} for m in RESUME_RE.finditer(b1.read_text())]
    lines = []
    run_all = logs_dir / "run_all.log"
    if run_all.exists():
        for line in run_all.read_text(errors="replace").splitlines():
            if re.search(r"\bB[12] (start|resuming|done|skipped)|failed with exit status|FAILED", line):
                lines.append(line.strip())
    return {"resumes": resumes, "run_all_lines": lines}


def timing(log: list[dict], resumes: list[dict]) -> dict:
    """Training seconds per epoch. An epoch resumed part-way logs only the time after the resume."""
    partial = {r["epoch"] for r in resumes if r["step"] > 0}
    full = [float(r["seconds"]) for r in log if "seconds" in r and int(r["epoch"]) not in partial]
    return {"epochs_resumed_part_way": sorted(partial),
            "full_epoch_seconds_median": statistics.median(full) if full else None,
            "n_full_epochs": len(full),
            "logged_training_seconds_total": float(sum(float(r.get("seconds", 0.0)) for r in log)),
            "note": "seconds cover training only; validation and checkpoint writing are not included"}


def test_summary(test: dict, selected: dict) -> dict:
    missing = [k for k in ("map50", "count_mae", "selected_epoch", "n_images") if k not in test]
    if missing:
        raise ValueError(f"test metrics lack {missing}")
    if test.get("smoke_subset"):
        raise ValueError("the test metrics come from a smoke subset, not the full test split")
    if int(test["selected_epoch"]) != selected["epoch"]:
        raise ValueError(f"test file evaluated epoch {test['selected_epoch']}, the log selects epoch {selected['epoch']}")
    return {k: test[k] for k in TEST_KEYS if k in test}


def plot_curve(df: pd.DataFrame, selected: dict, test: dict, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    if "train_loss" in df:
        ax1.plot(df["round"], df["train_loss"], "o-", color="#1f6f8b")
    ax1.set_xlabel("Training round (epoch)")
    ax1.set_ylabel("Mean training loss")
    ax1.set_title("Training loss")
    ax2.plot(df["round"], df["map50"], "o-", color="#1f6f8b", label="validation mAP@0.5")
    ax2.axvline(selected["round"], color="#888888", ls="--", lw=1, label=f"selected round {selected['round']}")
    ax2.plot([selected["round"]], [test["map50"]], "X", color="#c0392b", ms=9, label="test mAP@0.5 (selected round)")
    ax2.set_xlabel("Training round (epoch)")
    ax2.set_ylabel("mAP at IoU 0.5")
    ax2.set_title("Validation and test mAP@0.5")
    ax2.legend(fontsize=8, loc="center right")
    for ax in (ax1, ax2):
        ax.set_xticks(list(df["round"]))
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector-dir", default=str(ROOT / "outputs" / "detector"))
    ap.add_argument("--test-metrics", default=str(ROOT / "results" / "detector" / "test_metrics.json"))
    ap.add_argument("--logs-dir", default=str(ROOT / "outputs" / "logs"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "summary_detector"))
    ap.add_argument("--figure", default=str(ROOT / "figures" / "results" / "detector_training_curve.png"))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    out_dir, fig = Path(a.out_dir), Path(a.figure)
    targets = [out_dir / "epochs.csv", out_dir / "summary.json", fig]
    existing = [str(p) for p in targets if p.exists()]
    if existing and not a.overwrite:
        ap.error(f"target files exist (use --overwrite): {existing}")
    test_path = Path(a.test_metrics)
    if not test_path.exists():
        ap.error(f"{test_path} does not exist: run the test-split evaluation (step B2) first")

    log = load_log(Path(a.detector_dir) / "log.json")
    df = epoch_table(log)
    selected = select_epoch(log)
    test = test_summary(json.loads(test_path.read_text()), selected)
    events = resume_events(a.logs_dir)
    summary = {"experiment": "E5 detector baseline", "n_epochs_logged": len(log),
               "epochs_configured": test.get("epochs_configured"), "selected": selected, "test": test,
               "timing": timing(log, events["resumes"]), "events": events}
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "epochs.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_curve(df, selected, test, fig)
    print(json.dumps({"selected": selected, "test": test, "timing": summary["timing"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
