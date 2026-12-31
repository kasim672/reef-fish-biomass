"""The Brackish byte cache returns exactly the same images and boxes as reading the parquet cells."""
from __future__ import annotations

import io
import pickle
from pathlib import Path

import numpy as np
import pytest

from src.video.registry import BrackishParquet

REAL_ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "brackish"


def _write_shards(root: Path, n_seq: int = 6, n_frames: int = 4) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    rng = np.random.default_rng(0)

    def name(seq, f):
        return f"2019-01-{seq:02d}_00-00-00to2019-01-{seq:02d}_00-00-09_1-{f:04d}_jpg.rf.abc.jpg"
    for split in ("train", "valid", "test"):
        rows = []
        for s in range(1, n_seq + 1):
            for f in range(n_frames):
                buf = io.BytesIO()
                Image.fromarray(rng.integers(0, 255, (20, 24, 3), dtype=np.uint8)).save(buf, "JPEG")
                rows.append({"image": {"bytes": buf.getvalue(), "path": name(s, f)},
                             "objects": [{"name": "fish", "boxes": [[0.1, 0.2, 0.5, 0.6]]}]})
        pq.write_table(pa.Table.from_pylist(rows), root / f"{split}-00000-of-00001.parquet", row_group_size=7)


def _same(a: dict, b: dict) -> bool:
    return (np.array_equal(np.asarray(a["image"]), np.asarray(b["image"])) and np.array_equal(np.asarray(a["boxes"]), np.asarray(b["boxes"]))
            and np.array_equal(np.asarray(a["labels"]), np.asarray(b["labels"])))


@pytest.mark.parametrize("split_by", ["frame", "sequence"])
def test_cache_matches_parquet_on_synthetic_shards(tmp_path, split_by):
    _write_shards(tmp_path)
    for split in ("train", "valid", "test"):
        plain = BrackishParquet(tmp_path, split, split_by=split_by)
        cached = BrackishParquet(tmp_path, split, split_by=split_by, cache_dir=tmp_path / "cache")
        assert len(plain) == len(cached) > 0
        assert all(_same(plain[i], cached[i]) for i in range(len(plain)))
    again = BrackishParquet(tmp_path, "train", split_by=split_by, cache_dir=tmp_path / "cache")   # reuses the cache
    worker_copy = pickle.loads(pickle.dumps(again))                                              # as a DataLoader worker
    assert _same(worker_copy[0], BrackishParquet(tmp_path, "train", split_by=split_by)[0])


@pytest.mark.data
@pytest.mark.skipif(not any(REAL_ROOT.glob("**/train-*.parquet")), reason="Brackish shards not downloaded")
def test_cache_matches_parquet_on_real_data():
    rng = np.random.default_rng(0)
    for split in ("train", "valid", "test"):
        plain = BrackishParquet(REAL_ROOT, split, split_by="sequence")
        cached = BrackishParquet(REAL_ROOT, split, split_by="sequence", cache_dir=REAL_ROOT.parents[1] / "cache" / "brackish")
        assert len(plain) == len(cached)
        for i in rng.choice(len(plain), size=min(40, len(plain)), replace=False):
            assert _same(plain[int(i)], cached[int(i)])
