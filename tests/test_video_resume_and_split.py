"""Checkpoint resume of the detector training loop and the Brackish sequence-level split. Synthetic data only."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from src.video.detector import build_detector, freeze_backbone
from src.video.registry import (assign_sequence_splits, brackish_sequence_id, collate, make_sample)
from src.video.train import CHECKPOINT_NAME, epoch_batches, fit


class _Synthetic(Dataset):
    def __init__(self, n=4):
        self.n, self.fetched = n, []

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        self.fetched.append(i)
        img = np.random.default_rng(i).integers(0, 255, (64, 96, 3), dtype=np.uint8)
        return make_sample(img, [[5, 5, 30, 30], [40, 10, 90, 60]], [1, 1], {"id": i})


@pytest.fixture
def ckpt(tmp_path):
    """Checkpoint directory that is deleted after the test (each Faster R-CNN checkpoint is about 120 MB)."""
    import shutil
    d = tmp_path / "ckpt"
    yield d
    shutil.rmtree(tmp_path, ignore_errors=True)


def _setup():
    torch.manual_seed(0)
    m = build_detector(2, None, min_size=64, max_size=96)
    freeze_backbone(m, 1)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-3, momentum=0.9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2)
    return m, opt, sched


def _val(n=2):
    return DataLoader(_Synthetic(n), batch_size=2, collate_fn=collate)


def test_epoch_batches_are_deterministic_and_cover_all_items():
    a, b = epoch_batches(10, 4, seed=1, epoch=3), epoch_batches(10, 4, seed=1, epoch=3)
    assert a == b and sorted(i for bt in a for i in bt) == list(range(10))
    assert a != epoch_batches(10, 4, seed=1, epoch=4)


def test_two_step_smoke_with_checkpoint(ckpt):
    ds = _Synthetic(4)
    m, opt, sched = _setup()
    res = fit(m, ds, _val(), opt, sched, torch.device("cpu"), ckpt, epochs=1, batch_size=2, seed=0,
              checkpoint_every=1, max_steps_per_epoch=2)
    assert res["epochs"] == 1 and np.isfinite(res["log"][0]["train_loss"])
    assert (ckpt / CHECKPOINT_NAME).exists() and (ckpt / "log.json").exists()
    assert not (ckpt / "last.tmp").exists()
    ck = torch.load(ckpt / CHECKPOINT_NAME, map_location="cpu", weights_only=False)
    assert ck["epoch"] == 1 and ck["step"] == 0


def test_resume_after_a_crash_in_mid_epoch_runs_only_the_remaining_batches(ckpt):
    expected = [i for b in epoch_batches(4, 2, seed=0, epoch=0) for i in b]
    # first run: the checkpoint is written after step 1, then validation fails (simulated interruption)
    ds1 = _Synthetic(4)
    m, opt, sched = _setup()

    class Boom:
        def __iter__(self):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        fit(m, ds1, Boom(), opt, sched, torch.device("cpu"), ckpt, epochs=1, batch_size=2, seed=0,
            checkpoint_every=1)
    ck = torch.load(ckpt / CHECKPOINT_NAME, map_location="cpu", weights_only=False)
    assert (ck["epoch"], ck["step"]) == (0, 1)
    # second run in a fresh process state: resume
    ds2 = _Synthetic(4)
    m2, opt2, sched2 = _setup()
    res = fit(m2, ds2, _val(), opt2, sched2, torch.device("cpu"), ckpt, epochs=1, batch_size=2, seed=0,
              checkpoint_every=1, resume=True)
    assert ds1.fetched == expected
    assert ds2.fetched == expected[2:]  # only the second batch is read after the resume
    assert res["epochs"] == 1 and (ckpt / "log.json").exists()


def test_resume_continues_at_the_next_epoch_and_keeps_the_log(ckpt):
    m, opt, sched = _setup()
    fit(m, _Synthetic(4), _val(), opt, sched, torch.device("cpu"), ckpt, epochs=1, batch_size=2, seed=0,
        max_steps_per_epoch=1)
    m2, opt2, sched2 = _setup()
    ds = _Synthetic(4)
    res = fit(m2, ds, _val(), opt2, sched2, torch.device("cpu"), ckpt, epochs=2, batch_size=2, seed=0,
              max_steps_per_epoch=1, resume=True)
    assert [r["epoch"] for r in res["log"]] == [0, 1]
    assert ds.fetched == epoch_batches(4, 2, 0, 1)[0]
    ck = torch.load(ckpt / CHECKPOINT_NAME, map_location="cpu", weights_only=False)
    assert ck["epoch"] == 2


def test_resume_without_checkpoint_starts_from_scratch(ckpt):
    m, opt, sched = _setup()
    res = fit(m, _Synthetic(4), _val(), opt, sched, torch.device("cpu"), ckpt, epochs=1, batch_size=2, seed=0,
              max_steps_per_epoch=1, resume=True)
    assert res["epochs"] == 1


# ---------- Brackish sequence split ----------

def test_sequence_id_from_file_name():
    n = "2019-02-22_22-21-31to2019-02-22_22-21-44_1-0062_jpg.rf.00112e5ffcf9a4b2164fde346a5029b5.jpg"
    assert brackish_sequence_id(n) == "2019-02-22_22-21-31to2019-02-22_22-21-44_1"
    assert brackish_sequence_id("a/b/" + n) == brackish_sequence_id(n)
    with pytest.raises(ValueError):
        brackish_sequence_id("frame.jpg")


def test_sequence_split_keeps_sequences_whole_and_shares_near_targets():
    rng = np.random.default_rng(0)
    lengths = rng.integers(20, 200, 90)
    ids = np.repeat([f"s{i}" for i in range(90)], lengths)
    lab = assign_sequence_splits(ids, seed=1)
    for s in np.unique(ids):
        assert len(set(lab[ids == s])) == 1
    shares = np.bincount(lab, minlength=3) / len(lab)
    assert shares == pytest.approx([0.8, 0.1, 0.1], abs=0.03)
    assert (lab == assign_sequence_splits(ids, seed=1)).all()
    assert (lab != assign_sequence_splits(ids, seed=2)).any()


def test_sequence_split_rejects_bad_input():
    with pytest.raises(ValueError):
        assign_sequence_splits(["a", "a", "b"])
    with pytest.raises(ValueError):
        assign_sequence_splits(["a", "b", "c"], fractions=(0.5, 0.5, 0.5))


def test_brackish_parquet_sequence_split_on_a_synthetic_shard(tmp_path):
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    def shard(split, names):
        buf = io.BytesIO(); Image.new("RGB", (16, 16)).save(buf, "JPEG")
        rows = [{"image": {"bytes": buf.getvalue(), "path": n}, "objects": [{"name": "fish", "boxes": [[0.1, 0.1, 0.5, 0.5]]}]}
                for n in names]
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / f"{split}-00000-of-00001.parquet")

    def name(seq, f):
        return f"2019-01-{seq:02d}_00-00-00to2019-01-{seq:02d}_00-00-09_1-{f:04d}_jpg.rf.abc.jpg"
    # every sequence appears in all three shards, as in the supplied copy
    for split in ("train", "valid", "test"):
        shard(split, [name(s, f) for s in range(1, 13) for f in range(5)])
    from src.video.registry import BrackishParquet
    seqs = {}
    for split in ("train", "valid", "test"):
        ds = BrackishParquet(tmp_path, split, split_by="sequence", split_seed=0)
        seqs[split] = set(ds.sequence_ids())
        assert len(ds) > 0 and ds[0]["boxes"].shape[1] == 4
    assert not (seqs["train"] & seqs["valid"]) and not (seqs["train"] & seqs["test"]) and not (seqs["valid"] & seqs["test"])
    assert sum(len(BrackishParquet(tmp_path, s, split_by="sequence")) for s in seqs) == 3 * 60
    frame = BrackishParquet(tmp_path, "valid")
    assert len(frame) == 60 and set(frame.sequence_ids()) == {brackish_sequence_id(f"2019-01-{s:02d}_00-00-00to2019-01-{s:02d}_00-00-09_1-0000_jpg.rf.x.jpg") for s in range(1, 13)}
