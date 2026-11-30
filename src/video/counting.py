"""Counting from detections."""
from __future__ import annotations

import torch
from torchvision.ops import nms


def count_detections(pred: dict, score_thresh: float = 0.5, nms_iou: float = 0.5,
                     label: int | None = None) -> int:
    """Number of detections with score >= score_thresh after class-agnostic NMS at nms_iou."""
    boxes, scores = pred["boxes"], pred["scores"]
    keep = scores >= score_thresh
    if label is not None:
        keep &= pred["labels"] == label
    boxes, scores = boxes[keep], scores[keep]
    if len(boxes) == 0:
        return 0
    return int(len(nms(boxes, scores, nms_iou)))


def count_targets(target: dict, label: int | None = None) -> int:
    lab = target["labels"]
    return int((lab == label).sum()) if label is not None else int(len(lab))


def max_count_per_clip(frame_counts: list[int]) -> int:
    """MaxN: the largest count in any frame of a clip (standard for stationary video surveys)."""
    return max(frame_counts) if frame_counts else 0


def count_metrics(pred_counts: list[int], true_counts: list[int]) -> dict:
    if len(pred_counts) != len(true_counts) or not pred_counts:
        raise ValueError("count lists must be non-empty and equally long")
    p = torch.tensor(pred_counts, dtype=torch.float64)
    t = torch.tensor(true_counts, dtype=torch.float64)
    err = p - t
    return {"count_mae": float(err.abs().mean()), "count_rmse": float(err.pow(2).mean().sqrt()),
            "count_bias": float(err.mean()), "n_images": len(pred_counts)}
