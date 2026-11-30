import io
from pathlib import Path

import numpy as np
import pytest
import torch

from src.video.counting import count_detections, count_metrics, count_targets, max_count_per_clip
from src.video.detector import build_detector, freeze_backbone
from src.video.evaluate import map50
from src.video.registry import REGISTRY, collate, get_dataset, make_sample

ROOT = Path(__file__).resolve().parents[1]
BRACKISH = ROOT / "data/raw/brackish"
WEIGHTS = ROOT / "data/raw/weights/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"


def _sample(n=2, h=64, w=96):
    img = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    boxes = [[5, 5, 30, 30], [40, 10, 90, 60]][:n]
    return make_sample(img, boxes, [1] * n, {"id": "x"})


def test_make_sample_shapes_and_clipping():
    s = make_sample(np.zeros((50, 80, 3), np.uint8), [[-5, -5, 20, 20], [10, 10, 10.5, 40]], [1, 1], {})
    assert s["image"].shape == (3, 50, 80) and s["image"].dtype == torch.float32
    assert s["boxes"].shape == (1, 4) and s["boxes"][0, 0] == 0  # clipped; degenerate box dropped
    assert s["meta"]["height"] == 50 and s["meta"]["width"] == 80


def test_make_sample_rejects_bad_input():
    with pytest.raises(ValueError):
        make_sample(np.zeros((10, 10), np.uint8), [], [], {})
    with pytest.raises(ValueError):
        make_sample(np.zeros((10, 10, 3), np.uint8), [[0, 0, 5, 5]], [1, 1], {})


def test_registry_unknown_and_listing():
    assert "brackish" in REGISTRY and REGISTRY["brackish"].license == "CC-BY-4.0"
    with pytest.raises(KeyError):
        get_dataset("nope")


def test_collate():
    imgs, tg = collate([_sample(2), _sample(1)])
    assert len(imgs) == 2 and tg[0]["boxes"].shape == (2, 4) and tg[1]["labels"].shape == (1,)


def test_counting():
    pred = {"boxes": torch.tensor([[0., 0, 10, 10], [1, 1, 10, 10], [50, 50, 80, 80], [0, 0, 5, 5]]),
            "scores": torch.tensor([0.9, 0.8, 0.7, 0.2]), "labels": torch.ones(4, dtype=torch.int64)}
    assert count_detections(pred, 0.5, nms_iou=0.5) == 2  # near-duplicate removed, low score dropped
    assert count_detections({"boxes": torch.zeros(0, 4), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.int64)}) == 0
    assert count_targets({"labels": torch.tensor([1, 1, 2])}, label=1) == 2
    assert max_count_per_clip([1, 4, 2]) == 4 and max_count_per_clip([]) == 0


def test_count_metrics():
    m = count_metrics([2, 3, 0], [1, 3, 2])
    assert m["count_mae"] == pytest.approx(1.0) and m["count_bias"] == pytest.approx(-1 / 3)
    with pytest.raises(ValueError):
        count_metrics([1], [1, 2])


def test_map50_perfect_and_empty():
    t = [{"boxes": torch.tensor([[10., 10, 50, 50]]), "labels": torch.tensor([1])}]
    good = [{"boxes": t[0]["boxes"], "scores": torch.tensor([0.9]), "labels": torch.tensor([1])}]
    assert map50(good, t)["map50"] == pytest.approx(1.0)
    bad = [{"boxes": torch.tensor([[200., 200, 240, 240]]), "scores": torch.tensor([0.9]), "labels": torch.tensor([1])}]
    assert map50(bad, t)["map50"] == pytest.approx(0.0)


def test_detector_head_and_freeze():
    m = build_detector(2, coco_weights=None, min_size=64, max_size=96)
    assert m.roi_heads.box_predictor.cls_score.out_features == 2
    freeze_backbone(m, 2)
    assert not m.backbone.body.layer1[0].conv1.weight.requires_grad
    assert m.backbone.body.layer4[0].conv1.weight.requires_grad
    with pytest.raises(ValueError):
        build_detector(1)
    with pytest.raises(FileNotFoundError):
        build_detector(2, coco_weights="missing.pth")


def test_two_step_smoke_on_synthetic_data():
    from src.video.train import train_one_epoch
    torch.manual_seed(0)
    m = build_detector(2, None, min_size=64, max_size=96)
    freeze_backbone(m, 1)
    batch = [_sample(2), _sample(1)]
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    loss = train_one_epoch(m, [collate(batch)], opt, torch.device("cpu"), None, max_steps=2)
    assert np.isfinite(loss)


@pytest.mark.data
@pytest.mark.skipif(not list(BRACKISH.glob("**/valid-*.parquet")), reason="Brackish parquet not downloaded")
def test_brackish_real_samples():
    ds = get_dataset("brackish", root=BRACKISH, split="valid", max_items=8)
    assert len(ds) == 8
    s = ds[0]
    assert s["image"].ndim == 3 and s["boxes"].shape[1] == 4 and (s["labels"] == 1).all()
    assert (s["boxes"][:, 2] > s["boxes"][:, 0]).all()


@pytest.mark.data
@pytest.mark.skipif(not WEIGHTS.exists(), reason="COCO weights not downloaded")
def test_coco_weights_load():
    m = build_detector(2, WEIGHTS, min_size=64, max_size=96)
    assert m.roi_heads.box_predictor.cls_score.out_features == 2
