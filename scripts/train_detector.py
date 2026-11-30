#!/usr/bin/env python
"""Fine-tune the fish detector.

    python scripts/train_detector.py --config configs/video.yaml --out-dir <dir>
    python scripts/train_detector.py --config configs/video.yaml --out-dir <dir> --resume

`last.pt` is written every `train.checkpoint_every` steps and at each epoch end; --resume continues from it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.video.train import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
