"""Throughput of the detector on random tensors (no data). Run under the GPU lock."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from .detector import build_detector


def measure(infer_steps: int = 10, train_steps: int = 14, batch: int = 4, size: tuple[int, int] = (720, 1280), warmup: int = 2) -> dict:
    if infer_steps + train_steps + 2 * warmup > 30:
        raise ValueError("at most 30 steps in total, warmup included")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_detector(2).to(dev)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    imgs = [torch.rand(3, *size, device=dev) for _ in range(batch)]
    tg = [{"boxes": torch.tensor([[100., 100., 300., 250.]], device=dev), "labels": torch.tensor([1], device=dev)} for _ in range(batch)]
    res = {"model": "fasterrcnn_resnet50_fpn_v2", "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
           "image_size": list(size), "batch_size": batch, "inference_steps": infer_steps, "train_steps": train_steps, "warmup_steps_each": warmup, "input": "random tensors", "amp": dev.type == "cuda"}

    def timed(fn, n):
        for _ in range(warmup): fn()
        if dev.type == "cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(n): fn()
        if dev.type == "cuda": torch.cuda.synchronize()
        return time.perf_counter() - t0

    def train_step():
        model.train(); opt.zero_grad()
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            loss = sum(model(imgs, tg).values())
        loss.backward(); opt.step()

    def infer():
        model.eval()
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            model(imgs)

    ti = timed(infer, infer_steps)
    res["inference_images_per_s"] = infer_steps * batch / ti
    if dev.type == "cuda": res["inference_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    tt = timed(train_step, train_steps)
    res["train_images_per_s"] = train_steps * batch / tt
    if dev.type == "cuda": res["train_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    res["note"] = "random-initialised weights, random images; timing only"
    return res


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/benchmarks/detector_throughput.json")
    r = measure(); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(r, indent=2)); print(json.dumps(r, indent=2))
