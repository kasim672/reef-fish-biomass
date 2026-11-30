"""Faster R-CNN ResNet-50 FPN v2 with a fish-class head."""
from __future__ import annotations

from pathlib import Path

import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

COCO_WEIGHTS_FILE = "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"


def build_detector(num_classes: int = 2, coco_weights: str | Path | None = None,
                   min_size: int = 640, max_size: int = 1138, score_thresh: float = 0.05,
                   detections_per_img: int = 100) -> torch.nn.Module:
    """num_classes includes background (2 = background + fish). coco_weights is a local .pth path;
    None gives random initialisation (used by tests and the throughput measurement)."""
    if num_classes < 2:
        raise ValueError("num_classes must include background and at least one class")
    model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, min_size=min_size,
                                       max_size=max_size, box_score_thresh=score_thresh,
                                       box_detections_per_img=detections_per_img)
    if coco_weights is not None:
        path = Path(coco_weights)
        if not path.exists():
            raise FileNotFoundError(f"COCO weights not found: {path}")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def freeze_backbone(model: torch.nn.Module, trainable_layers: int = 3) -> None:
    """Freeze backbone body stages; FPN, RPN and heads stay trainable. trainable_layers in 0..5."""
    stages = ["conv1", "layer1", "layer2", "layer3", "layer4"]
    keep = stages[len(stages) - trainable_layers:] if trainable_layers > 0 else []
    for name, p in model.backbone.body.named_parameters():
        p.requires_grad = any(name.startswith(k) for k in keep)


@torch.no_grad()
def predict(model: torch.nn.Module, images: list[torch.Tensor], device: torch.device | str = "cpu",
            score_thresh: float = 0.5) -> list[dict]:
    """Run inference; returns per-image dicts with boxes, scores, labels above score_thresh (on CPU)."""
    model.eval()
    outs = model([im.to(device) for im in images])
    res = []
    for o in outs:
        k = o["scores"] >= score_thresh
        res.append({n: o[n][k].cpu() for n in ("boxes", "scores", "labels")})
    return res
