"""Training loop for the fish detector with periodic checkpoints and resume.

A checkpoint holds model, optimiser, scheduler and scaler state, the position (epoch and step within the
epoch), the metric log and the best validation mAP. The order of training images in each epoch is a function of
(seed, epoch), so a resumed run sees the same batches as an uninterrupted one. Not run on real data in this
repository's current state.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .detector import build_detector, freeze_backbone
from .evaluate import evaluate_loader
from .registry import collate, get_dataset

CHECKPOINT_NAME = "last.pt"


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def epoch_batches(n: int, batch_size: int, seed: int, epoch: int) -> list[list[int]]:
    """Shuffled batches of dataset indices for one epoch, a pure function of (n, batch_size, seed, epoch)."""
    g = torch.Generator().manual_seed(seed * 100003 + epoch)
    perm = torch.randperm(n, generator=g).tolist()
    return [perm[i:i + batch_size] for i in range(0, n, batch_size)]


def worker_init_fn(worker_id: int) -> None:
    """Seed the Python and NumPy generators of a DataLoader worker from its torch seed.

    The torch seed of a worker is base_seed + worker_id, and base_seed comes from the loader's generator
    (see `make_loader`), so it is fixed by (seed, epoch). The current datasets draw no random numbers, so this
    only protects against a later random transform; such a transform should be a pure function of
    (seed, epoch, index) and not rely on worker state.
    """
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def make_loader(ds, batches: list[list[int]], num_workers: int, seed: int, epoch: int) -> DataLoader:
    """DataLoader over explicit batches of indices. The batches and the worker seeds depend only on (seed, epoch)."""
    g = torch.Generator().manual_seed(seed * 100003 + epoch + 7919)
    return DataLoader(ds, batch_sampler=batches, num_workers=num_workers, collate_fn=collate,
                      worker_init_fn=worker_init_fn, generator=g)


def _step(model, images, targets, optimizer, device, scaler, step) -> float:
    images = [im.to(device) for im in images]
    tg = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in targets]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, enabled=scaler is not None):
        loss = sum(model(images, tg).values())
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite loss at step {step}")
    if scaler is not None:
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
    else:
        loss.backward(); optimizer.step()
    return float(loss.detach())


def train_one_epoch(model, loader, optimizer, device, scaler=None, max_steps: int | None = None) -> float:
    """Mean loss over the batches of `loader` (at most `max_steps`)."""
    model.train()
    total, n = 0.0, 0
    for step, (images, targets) in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        total += _step(model, images, targets, optimizer, device, scaler, step); n += 1
    return total / max(n, 1)


def save_checkpoint(path: Path, model, optimizer, scheduler, scaler, state: dict) -> None:
    """Write atomically (temporary file, then rename) so an interrupted save cannot corrupt the last checkpoint."""
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
               "scaler": scaler.state_dict() if scaler is not None else None, **state}
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, model, optimizer, scheduler, scaler) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"])
    if scaler is not None and ck.get("scaler") is not None:
        scaler.load_state_dict(ck["scaler"])
    return {k: ck[k] for k in ("epoch", "step", "log", "best", "epoch_loss_sum", "epoch_loss_n")}


def fit(model, train_ds, val_loader, optimizer, scheduler, device, out: Path, *, epochs: int, batch_size: int,
        seed: int, scaler=None, score_thresh: float = 0.5, checkpoint_every: int = 0, resume: bool = False,
        max_steps_per_epoch: int | None = None, num_workers: int = 0) -> dict:
    """Train for `epochs` epochs, saving `last.pt` every `checkpoint_every` steps (0 = at epoch ends only).

    With resume=True and an existing `last.pt` in `out`, training continues from the saved epoch and step.
    The best model by validation mAP at IoU 0.5 is written to `best.pt`. Returns best mAP, epochs run and the log.
    """
    out.mkdir(parents=True, exist_ok=True)
    ck_path = out / CHECKPOINT_NAME
    pos = {"epoch": 0, "step": 0, "log": [], "best": -1.0, "epoch_loss_sum": 0.0, "epoch_loss_n": 0}
    if resume and ck_path.exists():
        pos = load_checkpoint(ck_path, model, optimizer, scheduler, scaler)
        print(f"resumed from epoch {pos['epoch']}, step {pos['step']}", flush=True)
    elif resume:
        print("no checkpoint found; starting from the beginning", flush=True)
    log, best = list(pos["log"]), pos["best"]
    for epoch in range(pos["epoch"], epochs):
        t0 = time.time()
        batches = epoch_batches(len(train_ds), batch_size, seed, epoch)
        if max_steps_per_epoch is not None:
            batches = batches[:max_steps_per_epoch]
        start = pos["step"] if epoch == pos["epoch"] else 0
        loss_sum = pos["epoch_loss_sum"] if epoch == pos["epoch"] else 0.0
        loss_n = pos["epoch_loss_n"] if epoch == pos["epoch"] else 0
        loader = make_loader(train_ds, batches[start:], num_workers, seed, epoch)
        model.train()
        for k, (images, targets) in enumerate(loader, start=start):
            loss_sum += _step(model, images, targets, optimizer, device, scaler, k); loss_n += 1
            done = k + 1
            if checkpoint_every and done % checkpoint_every == 0 and done < len(batches):
                save_checkpoint(ck_path, model, optimizer, scheduler, scaler,
                                {"epoch": epoch, "step": done, "log": log, "best": best,
                                 "epoch_loss_sum": loss_sum, "epoch_loss_n": loss_n})
        scheduler.step()
        metrics = evaluate_loader(model, val_loader, device, score_thresh)
        log.append({"epoch": epoch, "train_loss": loss_sum / max(loss_n, 1), "seconds": time.time() - t0, **metrics})
        (out / "log.json").write_text(json.dumps(log, indent=2))
        if metrics["map50"] > best:
            best = metrics["map50"]; torch.save(model.state_dict(), out / "best.pt")
        save_checkpoint(ck_path, model, optimizer, scheduler, scaler,
                        {"epoch": epoch + 1, "step": 0, "log": log, "best": best, "epoch_loss_sum": 0.0, "epoch_loss_n": 0})
    return {"best_val_map50": best, "epochs": len(log), "log": log}


def run(config_path: str | Path, out_dir: str | Path | None = None, max_steps: int | None = None,
        resume: bool = False, checkpoint_every: int | None = None) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    t, d, m = cfg["train"], cfg["dataset"], cfg["model"]
    set_seed(t["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir or t["out_dir"])
    kw = {"root": d["root"], "fish_only": d["fish_only"], "split_by": d.get("split_by", "frame"),
          "split_seed": d.get("split_seed", 0), "cache_dir": d.get("cache_dir")}
    train_ds = get_dataset(d["name"], split="train", **kw)
    # smoke tests (max_steps set) validate on 8 images only; a full run validates on the whole split
    val_ds = get_dataset(d["name"], split="valid", **kw, max_items=8 if max_steps is not None else None)
    vl = DataLoader(val_ds, batch_size=t["batch_size"], num_workers=t["num_workers"], collate_fn=collate,
                    worker_init_fn=worker_init_fn, generator=torch.Generator().manual_seed(t["seed"]))
    model = build_detector(m["num_classes"], cfg["weights"]["coco"], m["min_size"], m["max_size"]).to(device)
    freeze_backbone(model, m["trainable_backbone_layers"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=t["lr"], momentum=t["momentum"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    scaler = torch.amp.GradScaler() if (t["amp"] and device.type == "cuda") else None
    every = t.get("checkpoint_every", 0) if checkpoint_every is None else checkpoint_every
    res = fit(model, train_ds, vl, opt, sched, device, out, epochs=t["epochs"], batch_size=t["batch_size"],
              seed=t["seed"], scaler=scaler, score_thresh=cfg["eval"]["score_thresh"], checkpoint_every=every,
              resume=resume, max_steps_per_epoch=max_steps, num_workers=t["num_workers"])
    return {"best_val_map50": res["best_val_map50"], "epochs": res["epochs"]}


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Fine-tune the fish detector. Use --resume to continue from <out-dir>/last.pt.")
    ap.add_argument("--config", default="configs/video.yaml")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--resume", action="store_true", help="continue from <out-dir>/last.pt if it exists")
    ap.add_argument("--checkpoint-every", type=int, default=None, help="save last.pt every N steps (default: train.checkpoint_every)")
    ap.add_argument("--max-steps", type=int, default=None, help="limit steps per epoch (smoke tests only)")
    a = ap.parse_args(argv)
    print(run(a.config, a.out_dir, a.max_steps, a.resume, a.checkpoint_every))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
