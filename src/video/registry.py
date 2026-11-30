"""Detection dataset registry. Each sample is a dict: image (float32 CxHxW in [0,1]),
boxes (Nx4 float32, absolute xyxy pixels), labels (N int64, 1-based; 0 is background), meta (dict)."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    classes: tuple[str, ...]
    license: str
    citation: str
    loader: Callable[..., Dataset]


REGISTRY: dict[str, DatasetSpec] = {}


def register(spec: DatasetSpec) -> DatasetSpec:
    if spec.name in REGISTRY:
        raise ValueError(f"dataset already registered: {spec.name}")
    REGISTRY[spec.name] = spec
    return spec


def get_dataset(name: str, **kwargs) -> Dataset:
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset '{name}'; registered: {sorted(REGISTRY)}")
    return REGISTRY[name].loader(**kwargs)


def make_sample(image: np.ndarray, boxes, labels, meta: dict) -> dict:
    """Build a validated sample. image is HxWx3 uint8 or float; boxes are absolute xyxy."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must be HxWx3, got {image.shape}")
    img = image.astype(np.float32)
    if image.dtype == np.uint8:
        img = img / 255.0
    h, w = img.shape[:2]
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    lab = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(b) != len(lab):
        raise ValueError("boxes and labels differ in length")
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    keep = ((b[:, 2] - b[:, 0]) >= 1.0) & ((b[:, 3] - b[:, 1]) >= 1.0)
    return {"image": torch.from_numpy(img).permute(2, 0, 1).contiguous(),
            "boxes": torch.from_numpy(b[keep]), "labels": torch.from_numpy(lab[keep]),
            "meta": {**meta, "height": h, "width": w}}


def collate(batch: list[dict]) -> tuple[list[torch.Tensor], list[dict]]:
    """Detection collate: lists of images and target dicts (meta kept under 'meta')."""
    return [s["image"] for s in batch], [{"boxes": s["boxes"], "labels": s["labels"], "meta": s["meta"]} for s in batch]


BRACKISH_CLASSES = ("crab", "fish", "jellyfish", "shrimp", "small_fish", "starfish")


def brackish_sequence_id(name: str) -> str:
    """Video sequence of a Brackish frame file name.

    File names look like `2019-02-22_22-21-31to2019-02-22_22-21-44_1-0062_jpg.rf.<hash>.jpg`: the
    recording interval, a clip index and the frame number. The sequence is everything before the frame number.
    Raises ValueError for a name that does not match.
    """
    m = re.match(r"^(.+)-\d+_jpg\.rf\.", Path(name).name)
    if not m:
        raise ValueError(f"cannot read a sequence id from {name!r}")
    return m.group(1)


def assign_sequence_splits(sequence_ids, fractions=(0.8, 0.1, 0.1), seed: int = 0) -> np.ndarray:
    """Split label (0 train, 1 valid, 2 test) per frame, with every sequence in exactly one split.

    Sequences are shuffled with `seed` and assigned greedily to the split that is furthest below its target
    share of frames, so the frame shares approximate `fractions` (sequences differ in length).
    """
    ids = np.asarray(sequence_ids)
    if len(fractions) != 3 or not np.isclose(sum(fractions), 1.0) or min(fractions) <= 0:
        raise ValueError("fractions must be three positive numbers that sum to 1")
    uniq, counts = np.unique(ids, return_counts=True)
    if len(uniq) < 3:
        raise ValueError("need at least 3 sequences")
    order = np.random.default_rng(seed).permutation(len(uniq))
    target = np.asarray(fractions) * counts.sum()
    load = np.zeros(3)
    label_of = {}
    for g in order[np.argsort(-counts[order], kind="stable")]:
        k = int(np.argmax((target - load) / target))
        label_of[uniq[g]] = k
        load[k] += counts[g]
    return np.array([label_of[i] for i in ids])


class BrackishParquet(Dataset):
    """Brackish Underwater (Pedersen et al. 2019), parquet copy with normalised xyxy boxes.

    fish_only=True keeps 'fish' and 'small_fish' and maps both to label 1 (fish); images with no fish
    are kept as negatives.

    split_by="frame" (default) uses the shards as supplied. In the supplied shards every video sequence
    occurs in train, validation and test (frame-level split, near-duplicate frames leak). split_by="sequence"
    pools the three shards and reassigns whole sequences to splits (`assign_sequence_splits`, 80/10/10 of frames,
    `split_seed`), so no sequence is shared between splits.
    """

    def __init__(self, root: str | Path, split: str = "train", fish_only: bool = True,
                 max_items: int | None = None, split_by: str = "frame", split_seed: int = 0):
        import pyarrow.parquet as pq
        if split_by not in ("frame", "sequence"):
            raise ValueError("split_by must be 'frame' or 'sequence'")
        if split not in ("train", "valid", "test"):
            raise ValueError(f"unknown split {split!r}")
        self.split, self.fish_only = split, fish_only
        names = ("train", "valid", "test") if split_by == "sequence" else (split,)
        self.pfs = []
        for nm in names:
            files = sorted(Path(root).glob(f"**/{nm}-*.parquet"))
            if not files:
                raise FileNotFoundError(f"no parquet shard for split '{nm}' under {root}")
            self.pfs.append(pq.ParquetFile(files[0]))
        self.rg_rows = [[pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)] for pf in self.pfs]
        pairs = [(f, r) for f, pf in enumerate(self.pfs) for r in range(pf.metadata.num_rows)]
        if split_by == "sequence":
            paths = [x["path"] for pf in self.pfs for x in pf.read(columns=["image"]).column("image").to_pylist()]
            lab = assign_sequence_splits([brackish_sequence_id(p) for p in paths], seed=split_seed)
            pairs = [pr for pr, k in zip(pairs, lab) if k == ("train", "valid", "test").index(split)]
        self.items = pairs if max_items is None else pairs[:max_items]
        self.n = len(self.items)
        self._cache: tuple[int, int, object] | None = None

    def __len__(self) -> int:
        return self.n

    def sequence_ids(self) -> list[str]:
        """Sequence id of every item of this split (reads the file names only)."""
        names = [[x["path"] for x in pf.read(columns=["image"]).column("image").to_pylist()] for pf in self.pfs]
        return [brackish_sequence_id(names[f][r]) for f, r in self.items]

    def _row(self, i: int) -> dict:
        f, row = self.items[i]
        start = 0
        for g, r in enumerate(self.rg_rows[f]):
            if row < start + r:
                if self._cache is None or self._cache[:2] != (f, g):
                    self._cache = (f, g, self.pfs[f].read_row_group(g).to_pylist())
                return self._cache[2][row - start]
            start += r
        raise IndexError(i)

    def __getitem__(self, i: int) -> dict:
        from PIL import Image
        if not 0 <= i < self.n:
            raise IndexError(i)
        row = self._row(i)
        im = row["image"]
        img = np.array(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
        h, w = img.shape[:2]
        boxes, labels = [], []
        for o in row["objects"] or []:
            name = o["name"]
            for bx in o["boxes"]:
                if self.fish_only:
                    if name not in ("fish", "small_fish"):
                        continue
                    lab = 1
                else:
                    lab = BRACKISH_CLASSES.index(name) + 1
                boxes.append([bx[0] * w, bx[1] * h, bx[2] * w, bx[3] * h]); labels.append(lab)
        return make_sample(img, boxes, labels, {"dataset": "brackish", "split": self.split, "index": i})


def _brackish(root, **kw):
    return BrackishParquet(root, **kw)


register(DatasetSpec("brackish", ("fish",), "CC-BY-4.0",
                     "Pedersen, Haurum, Gade, Moeslund. CVPR 2019 Workshops (AAMVEM).", _brackish))
