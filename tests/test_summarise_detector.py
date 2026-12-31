"""Detector reporting scripts on synthetic inputs (CPU only, no data or weights needed)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


summ = _load("summarise_detector")
plot = _load("plot_detector_examples")

LOG = [
    {"epoch": 0, "train_loss": 0.08, "map50": 0.50, "mar100_iou50": 0.6, "count_mae": 0.9, "count_rmse": 1.2,
     "count_bias": -0.3, "seconds": 300.0, "n_images": 10, "score_thresh": 0.5},
    {"epoch": 1, "train_loss": 0.06, "map50": 0.70, "mar100_iou50": 0.7, "count_mae": 0.6, "count_rmse": 1.0,
     "count_bias": -0.2, "seconds": 1000.0, "n_images": 10, "score_thresh": 0.5},
    {"epoch": 2, "train_loss": 0.05, "map50": 0.70, "mar100_iou50": 0.7, "count_mae": 0.5, "count_rmse": 0.9,
     "count_bias": -0.1, "seconds": 1010.0, "n_images": 10, "score_thresh": 0.5},
]
TEST = {"split": "test", "n_images": 12, "smoke_subset": False, "map50": 0.66, "count_mae": 0.55, "count_rmse": 0.95,
        "count_bias": -0.15, "score_thresh": 0.5, "selected_epoch": 1, "selected_val_map50": 0.70, "epochs_configured": 3}


def _run_dir(tmp_path: Path, test: dict | None = TEST) -> dict:
    det, logs = tmp_path / "detector", tmp_path / "logs"
    det.mkdir(); logs.mkdir()
    (det / "log.json").write_text(json.dumps(LOG))
    (logs / "B1_train_detector.log").write_text("resumed from epoch 0, step 2000\nresumed from epoch 2, step 1500\n")
    (logs / "run_all.log").write_text("x B1 start: detector training, 3 epochs\nbash failed with exit status 1.\nx B2 done\n")
    tm = tmp_path / "test_metrics.json"
    if test is not None:
        tm.write_text(json.dumps(test))
    return {"det": det, "logs": logs, "tm": tm, "out": tmp_path / "summary", "fig": tmp_path / "fig.png"}


def _argv(p: dict) -> list[str]:
    return ["--detector-dir", str(p["det"]), "--test-metrics", str(p["tm"]), "--logs-dir", str(p["logs"]),
            "--out-dir", str(p["out"]), "--figure", str(p["fig"])]


def test_selection_is_first_strict_maximum():
    sel = summ.select_epoch(LOG)
    assert sel["epoch"] == 1 and sel["round"] == 2 and sel["val_map50"] == 0.70


def test_summary_copies_test_metrics_and_records_events(tmp_path):
    p = _run_dir(tmp_path)
    assert summ.main(_argv(p)) == 0
    s = json.loads((p["out"] / "summary.json").read_text())
    assert s["test"]["map50"] == TEST["map50"] and s["test"]["count_mae"] == TEST["count_mae"]
    assert s["selected"]["epoch"] == 1 and s["n_epochs_logged"] == 3
    assert s["events"]["resumes"] == [{"epoch": 0, "step": 2000}, {"epoch": 2, "step": 1500}]
    assert s["timing"]["epochs_resumed_part_way"] == [0, 2] and s["timing"]["n_full_epochs"] == 1
    assert any("failed with exit status" in line for line in s["events"]["run_all_lines"])
    assert (p["out"] / "epochs.csv").exists() and p["fig"].exists()


def test_refuses_to_overwrite(tmp_path):
    p = _run_dir(tmp_path)
    summ.main(_argv(p))
    with pytest.raises(SystemExit):
        summ.main(_argv(p))


def test_refuses_without_test_metrics(tmp_path):
    p = _run_dir(tmp_path, test=None)
    with pytest.raises(SystemExit):
        summ.main(_argv(p))


@pytest.mark.parametrize("bad", [{"selected_epoch": 2}, {"smoke_subset": True}])
def test_rejects_inconsistent_test_file(tmp_path, bad):
    p = _run_dir(tmp_path, test={**TEST, **bad})
    with pytest.raises(ValueError):
        summ.main(_argv(p))


class _FakeDetector(torch.nn.Module):
    def forward(self, images):
        return [{"boxes": torch.tensor([[2.0, 2.0, 10.0, 10.0], [1.0, 1.0, 4.0, 4.0]]),
                 "scores": torch.tensor([0.9, 0.2]), "labels": torch.tensor([1, 1])} for _ in images]


def test_example_plot_on_synthetic_images(tmp_path):
    samples = [{"image": torch.rand(3, 16, 20), "boxes": torch.tensor([[2.0, 2.0, 11.0, 9.0]]),
                "labels": torch.tensor([1]), "meta": {"index": i}} for i in range(2)]
    preds = plot.predict(_FakeDetector(), samples, "cpu")
    out = plot.draw(samples, preds, 0.5, tmp_path / "examples.png")
    assert out.exists() and out.stat().st_size > 0
    assert plot.choose_indices(100, 6, 0) == plot.choose_indices(100, 6, 0)
    assert len(set(plot.choose_indices(5, 6, 0))) == 5


def test_example_plot_refuses_before_test_evaluation(tmp_path):
    with pytest.raises(SystemExit):
        plot.main(["--test-metrics", str(tmp_path / "missing.json"), "--out", str(tmp_path / "x.png"), "--device", "cpu"])
