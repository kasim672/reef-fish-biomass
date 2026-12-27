"""Parallelism settings must not change results: random forest n_jobs and DataLoader num_workers.

Synthetic data only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import Dataset

from src.model.models import make_model
from src.model.synthetic import make_synthetic_sites
from src.video.registry import make_sample
from src.video.train import epoch_batches, make_loader

ROOT = Path(__file__).resolve().parents[1]


def _table():
    df = make_synthetic_sites(200, seed=1)
    X = df[[c for c in df.columns if c.startswith("cov_")]]
    return X, np.log(df["biomass_kg_ha"].to_numpy())


def test_rf_predictions_identical_for_n_jobs_2_and_8():
    """The fitted trees are bit-identical. The ensemble mean differs only by the order in which scikit-learn's
    threads add the tree outputs (about 1e-15, also between two runs with the same n_jobs), so the mean is
    compared with a tolerance of 1e-12, far below any reported digit."""
    X, y = _table()
    params = {"n_estimators": 100, "min_samples_leaf": 3, "max_features": 0.5}
    fitted = {n: make_model("rf", {**params, "n_jobs": n}, seed=0).fit(X, y) for n in (2, 8)}
    rows = X.to_numpy(dtype=np.float32)
    trees = {n: np.stack([t.predict(rows) for t in fitted[n].named_steps["reg"].estimators_]) for n in fitted}
    assert np.array_equal(trees[2], trees[8])
    np.testing.assert_allclose(fitted[2].predict(X), fitted[8].predict(X), rtol=0, atol=1e-12)


def test_config_sets_rf_n_jobs_to_8_and_video_workers_to_4():
    assert yaml.safe_load((ROOT / "configs/model.yaml").read_text())["models"]["rf"]["n_jobs"] == 8
    assert yaml.safe_load((ROOT / "configs/video.yaml").read_text())["train"]["num_workers"] == 4


class _Images(Dataset):
    """Deterministic images, as in the Brackish dataset (no augmentation)."""

    def __len__(self):
        return 24

    def __getitem__(self, i):
        img = np.random.default_rng(i).integers(0, 255, (48, 64, 3), dtype=np.uint8)
        return make_sample(img, [[2, 2, 30, 30]], [1], {"id": i})


class _RandomDraw(Dataset):
    """Draws from NumPy's global generator inside __getitem__, as an augmentation would."""

    def __len__(self):
        return 24

    def __getitem__(self, i):
        img = np.full((8, 8, 3), np.random.randint(0, 255), dtype=np.uint8)
        return make_sample(img, [[1, 1, 5, 5]], [1], {"id": i})


def _batches(ds, workers, seed=3, epoch=1):
    plan = epoch_batches(len(ds), 4, seed, epoch)
    return list(make_loader(ds, plan, workers, seed, epoch))


def test_loader_batches_identical_with_0_and_4_workers():
    a, b = _batches(_Images(), 0), _batches(_Images(), 4)
    assert len(a) == len(b) == 6
    for (ia, ta), (ib, tb) in zip(a, b):
        assert all(torch.equal(x, y) for x, y in zip(ia, ib))
        assert all(torch.equal(x["boxes"], y["boxes"]) and torch.equal(x["labels"], y["labels"]) for x, y in zip(ta, tb))
        assert [t["meta"]["id"] for t in ta] == [t["meta"]["id"] for t in tb]


def test_worker_random_draws_repeat_between_two_runs_and_change_with_epoch():
    first = [im[0, 0, 0].item() for ims, _ in _batches(_RandomDraw(), 4) for im in ims]
    again = [im[0, 0, 0].item() for ims, _ in _batches(_RandomDraw(), 4) for im in ims]
    other = [im[0, 0, 0].item() for ims, _ in _batches(_RandomDraw(), 4, epoch=2) for im in ims]
    assert first == again
    assert first != other


def test_current_dataset_code_has_no_random_calls():
    src = (ROOT / "src/video/registry.py").read_text()
    assert "random" not in src.replace("np.random.default_rng(seed).permutation", "")
