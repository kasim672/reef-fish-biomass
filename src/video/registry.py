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
                 max_items: int | None = None, split_by: str = "frame", split_seed: int = 0,
                 cache_dir: str | Path | None = None):
        import pyarrow.parquet as pq
        if split_by not in ("frame", "sequence"):
            raise ValueError("split_by must be 'frame' or 'sequence'")
        if split not in ("train", "valid", "test"):
            raise ValueError(f"unknown split {split!r}")
        self.split, self.fish_only = split, fish_only
        names = ("train", "valid", "test") if split_by == "sequence" else (split,)
        self.pfs, self.files = [], []
        for nm in names:
            files = sorted(Path(root).glob(f"**/{nm}-*.parquet"))
            if not files:
                raise FileNotFoundError(f"no parquet shard for split '{nm}' under {root}")
            self.pfs.append(pq.ParquetFile(files[0]))
            self.files.append(files[0])
        self.rg_rows = [[pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)] for pf in self.pfs]
        pairs = [(f, r) for f, pf in enumerate(self.pfs) for r in range(pf.metadata.num_rows)]
        if split_by == "sequence":
            paths = [p for f in range(len(self.pfs)) for p in self._paths(f)]
            lab = assign_sequence_splits([brackish_sequence_id(p) for p in paths], seed=split_seed)
            pairs = [pr for pr, k in zip(pairs, lab) if k == ("train", "valid", "test").index(split)]
        self.items = pairs if max_items is None else pairs[:max_items]
        self.n = len(self.items)
        self._cache: tuple[int, int, object] | None = None
        # Optional byte cache: the image bytes of each shard copied once, unchanged, to one file with an
        # (offset, length) index, so a worker reads one image instead of a whole row group.
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._bins: list | None = None
        if self.cache_dir is not None:
            self._index = [_build_byte_cache(f, pf, self.cache_dir) for f, pf in zip(self.files, self.pfs)]
            self._objects = [pf.read(columns=["objects"]).column("objects").to_pylist() for pf in self.pfs]

    def _paths(self, f: int) -> list[str]:
        """File names of shard ``f``, read without the image bytes."""
        return [x["path"] for x in self.pfs[f].read(columns=["image.path"]).column("image").to_pylist()]

    def _image_bytes(self, f: int, r: int) -> bytes:
        if self._bins is None:
            self._bins = [None] * len(self.pfs)
        if self._bins[f] is None:
            self._bins[f] = np.memmap(self._index[f]["bin"], dtype=np.uint8, mode="r")
        off, ln = self._index[f]["idx"][r]
        return self._bins[f][off:off + ln].tobytes()

    def __getstate__(self):
        # parquet file handles cannot be pickled; they are reopened from self.files after unpickling
        state = self.__dict__.copy()
        state["pfs"], state["_bins"], state["_cache"] = None, None, None
        return state

    def __setstate__(self, state):
        import pyarrow.parquet as pq
        self.__dict__.update(state)
        self.pfs = [pq.ParquetFile(f) for f in self.files]

    def __len__(self) -> int:
        return self.n

    def sequence_ids(self) -> list[str]:
        """Sequence id of every item of this split (reads the file names only)."""
        names = [self._paths(f) for f in range(len(self.pfs))]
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
        if self.cache_dir is not None:
            f, r = self.items[i]
            data, objects = self._image_bytes(f, r), self._objects[f][r]
        else:
            row = self._row(i)
            data, objects = row["image"]["bytes"], row["objects"]
        img = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
        h, w = img.shape[:2]
        boxes, labels = [], []
        for o in objects or []:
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


def _build_byte_cache(src: Path, pf, cache_dir: Path) -> dict:
    """Copy the image bytes of one parquet shard once to ``<cache_dir>/<shard>.bin`` with an index of
    (offset, length) per row. The bytes are copied unchanged, so decoding them gives the same pixels as
    decoding the parquet cell. The cache is rebuilt when the source size or row count changes."""
    import fcntl
    import json
    import os
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(src).name.replace(".parquet", "")
    binp, idxp, meta = cache_dir / f"{stem}.bin", cache_dir / f"{stem}.idx.npy", cache_dir / f"{stem}.json"
    want = {"source_size": Path(os.path.realpath(src)).stat().st_size, "num_rows": pf.metadata.num_rows, "version": 1}
    with open(cache_dir / f"{stem}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fresh = meta.exists() and binp.exists() and idxp.exists() and json.loads(meta.read_text()) == want
        if not fresh:
            idx = np.zeros((pf.metadata.num_rows, 2), dtype=np.int64)
            pos = row = 0
            tmp = binp.with_name(binp.name + ".partial")
            with open(tmp, "wb") as fh:
                for g in range(pf.num_row_groups):
                    col = pf.read_row_group(g, columns=["image"]).column("image").combine_chunks()
                    for b in col.field("bytes").to_pylist():
                        fh.write(b)
                        idx[row] = (pos, len(b))
                        pos += len(b)
                        row += 1
            if row != pf.metadata.num_rows:
                raise RuntimeError(f"byte cache of {src}: wrote {row} of {pf.metadata.num_rows} rows")
            os.replace(tmp, binp)
            np.save(idxp, idx)
            meta.write_text(json.dumps(want))
    return {"bin": str(binp), "idx": np.load(idxp)}


def _brackish(root, **kw):
    return BrackishParquet(root, **kw)


register(DatasetSpec("brackish", ("fish",), "CC-BY-4.0",
                     "Pedersen, Haurum, Gade, Moeslund. CVPR 2019 Workshops (AAMVEM).", _brackish))
