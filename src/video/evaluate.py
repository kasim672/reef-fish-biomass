"""Detection evaluation: mAP@0.5 (torchmetrics) and count error."""
from __future__ import annotations

import torch
from torchmetrics.detection import MeanAveragePrecision

from .counting import count_detections, count_metrics, count_targets
from .detector import predict


def map50(preds: list[dict], targets: list[dict]) -> dict:
    m = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", iou_thresholds=[0.5])
    m.update([{k: p[k] for k in ("boxes", "scores", "labels")} for p in preds],
             [{k: t[k] for k in ("boxes", "labels")} for t in targets])
    r = m.compute()
    return {"map50": float(r["map"]), "mar100_iou50": float(r["mar_100"])}


@torch.no_grad()
def evaluate_loader(model, loader, device="cpu", score_thresh: float = 0.5) -> dict:
    """Evaluate on a loader built with registry.collate. Reports mAP@0.5 over all detections
    (score >= 0.05 in the model) and count MAE at score_thresh."""
    model.eval()
    all_p, all_t, pc, tc = [], [], [], []
    for images, targets in loader:
        outs = model([im.to(device) for im in images])
        for o, t in zip(outs, targets):
            o = {k: v.cpu() for k, v in o.items()}
            # copy the target out of the worker's shared memory, so no file handle stays open per image
            t = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in t.items()}
            all_p.append(o); all_t.append(t)
            pc.append(count_detections(o, score_thresh)); tc.append(count_targets(t))
    return {**map50(all_p, all_t), **count_metrics(pc, tc), "score_thresh": score_thresh}
