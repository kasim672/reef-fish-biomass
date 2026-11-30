"""Cross-validation splitters: random, spatial block, leave-one-region-out.

All splitters yield (train_index, test_index) integer arrays. Coordinates are
degrees (lat, lon). Distances use the haversine formula on a sphere of radius 6371 km.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0088
Split = tuple[np.ndarray, np.ndarray]


def project_km(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular projection about the mean latitude, in km (adequate over a few degrees)."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lat0 = np.deg2rad(np.nanmean(lat))
    x = EARTH_RADIUS_KM * np.deg2rad(lon - np.nanmean(lon)) * np.cos(lat0)
    y = EARTH_RADIUS_KM * np.deg2rad(lat - np.nanmean(lat))
    return x, y


def assign_blocks(lat: np.ndarray, lon: np.ndarray, block_km: float) -> np.ndarray:
    """Integer block id for each site, from a square grid of side `block_km`."""
    if block_km <= 0:
        raise ValueError("block_km must be positive")
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    # per-site cos(latitude): a single mean latitude distorts blocks over the 55 degree survey extent
    x = EARTH_RADIUS_KM * np.deg2rad(lon - np.nanmean(lon)) * np.cos(np.deg2rad(lat))
    y = EARTH_RADIUS_KM * np.deg2rad(lat - np.nanmean(lat))
    ix = np.floor((x - x.min()) / block_km).astype(int)
    iy = np.floor((y - y.min()) / block_km).astype(int)
    _, ids = np.unique(np.stack([ix, iy], axis=1), axis=0, return_inverse=True)
    return ids.ravel()


def assign_regions(lat: np.ndarray, n_regions: int) -> np.ndarray:
    """Latitude bands with equal numbers of sites. The Red Sea runs north to south, so
    latitude bands approximate regions. Use a real region column when one exists."""
    lat = np.asarray(lat, dtype=float)
    if n_regions < 2:
        raise ValueError("n_regions must be at least 2")
    edges = np.quantile(lat, np.linspace(0, 1, n_regions + 1)[1:-1])
    return np.searchsorted(edges, lat, side="right")


def _apply_buffer(train: np.ndarray, test: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                  buffer_km: float) -> np.ndarray:
    """Remove training sites within `buffer_km` of any test site."""
    if buffer_km <= 0 or len(train) == 0 or len(test) == 0:
        return train
    tree = BallTree(np.deg2rad(np.c_[lat[test], lon[test]]), metric="haversine")
    dist, _ = tree.query(np.deg2rad(np.c_[lat[train], lon[train]]), k=1)
    return train[dist.ravel() * EARTH_RADIUS_KM >= buffer_km]


def random_kfold_splits(n: int, n_splits: int = 5, seed: int = 0) -> Iterator[Split]:
    """Ordinary shuffled K-fold, the contrast case that ignores spatial structure."""
    yield from KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n))


def group_splits(groups: np.ndarray, n_splits: int, seed: int = 0) -> Iterator[Split]:
    """Assign whole groups to folds, balancing the number of sites per fold (greedy)."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    if len(uniq) < n_splits:
        raise ValueError(f"{len(uniq)} groups cannot fill {n_splits} folds")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    order = order[np.argsort(-counts[order], kind="stable")]
    load = np.zeros(n_splits)
    fold_of = {}
    for g in order:
        k = int(np.argmin(load))
        fold_of[uniq[g]] = k
        load[k] += counts[g]
    fold = np.array([fold_of[g] for g in groups])
    for k in range(n_splits):
        yield np.flatnonzero(fold != k), np.flatnonzero(fold == k)


def spatial_block_splits(lat, lon, n_splits: int = 5, block_km: float = 100.0,
                         seed: int = 0, buffer_km: float = 0.0) -> Iterator[Split]:
    """Block cross-validation: sites in one block are never split between train and test."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    blocks = assign_blocks(lat, lon, block_km)
    for train, test in group_splits(blocks, n_splits, seed):
        yield _apply_buffer(train, test, lat, lon, buffer_km), test


def leave_one_region_out_splits(regions, lat=None, lon=None, buffer_km: float = 0.0) -> Iterator[Split]:
    """One fold per region label. `buffer_km` needs lat and lon."""
    regions = np.asarray(regions)
    for r in np.unique(regions):
        test = np.flatnonzero(regions == r)
        train = np.flatnonzero(regions != r)
        if buffer_km > 0:
            if lat is None or lon is None:
                raise ValueError("lat and lon are required when buffer_km > 0")
            train = _apply_buffer(train, test, np.asarray(lat, float), np.asarray(lon, float), buffer_km)
        yield train, test


def in_box(lat, lon, box: dict) -> np.ndarray:
    """True for sites inside a box with keys lat_min, lat_max, lon_min, lon_max (degrees, edges included)."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    return (lat >= box["lat_min"]) & (lat <= box["lat_max"]) & (lon >= box["lon_min"]) & (lon <= box["lon_max"])


def box_holdout_split(lat, lon, box: dict, buffer_km: float = 0.0) -> Split:
    """One split: test = sites inside `box`, train = sites outside it (minus any within `buffer_km` of a test site).
    Raises ValueError if the box holds no site or all sites."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    inside = in_box(lat, lon, box)
    test, train = np.flatnonzero(inside), np.flatnonzero(~inside)
    if len(test) == 0 or len(train) == 0:
        raise ValueError(f"box holds {len(test)} of {len(lat)} sites; need at least one inside and one outside")
    return _apply_buffer(train, test, lat, lon, buffer_km), test


def make_splits(scheme: str, lat, lon, *, n_splits: int = 5, block_km: float = 100.0,
                buffer_km: float = 0.0, n_regions: int = 4, regions=None, seed: int = 0) -> list[Split]:
    """Build the splits for `scheme` in {'random', 'spatial_block', 'leave_region_out'}."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    if scheme == "random":
        return list(random_kfold_splits(len(lat), n_splits, seed))
    if scheme == "spatial_block":
        return list(spatial_block_splits(lat, lon, n_splits, block_km, seed, buffer_km))
    if scheme == "leave_region_out":
        reg = np.asarray(regions) if regions is not None else assign_regions(lat, n_regions)
        return list(leave_one_region_out_splits(reg, lat, lon, buffer_km))
    raise ValueError(f"unknown scheme {scheme!r}")


SCHEMES = ("random", "spatial_block", "leave_region_out")
