"""Area of applicability (AOA) after Meyer and Pebesma (2021), Methods in Ecology and Evolution 12, 1620-1633,
doi:10.1111/2041-210X.13650.

Covariates are standardised with the training mean and standard deviation and multiplied by
importance weights. The dissimilarity index (DI) of a location is its Euclidean distance to the nearest
training site, divided by the mean pairwise distance between training sites. The DI of a training site
is computed against the nearest training site in a different cross-validation fold, so the threshold
reflects the distances the model was validated over. The threshold is the upper whisker of the training
DI values (largest value not above Q3 + 1.5 x IQR). A location is inside the AOA when its DI does not
exceed the threshold.

Locations with a missing covariate have no DI and are reported as outside the AOA.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from .cv import Split


def importance_weights(importance: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """Weights from a table with `covariate` and `rmse_increase_mean` (averaged over repeated rows).

    Negative importance is set to zero and the weights are scaled to sum to the number of columns, so
    equal importance gives weight 1 for every covariate. Raises ValueError if no covariate has positive importance.
    """
    imp = importance.groupby("covariate")["rmse_increase_mean"].mean().reindex(list(columns))
    if imp.isna().any():
        raise ValueError(f"no importance for columns {list(imp.index[imp.isna()])}")
    w = imp.clip(lower=0).to_numpy(dtype=float)
    if w.sum() <= 0:
        raise ValueError("all importance values are zero or negative")
    return w * len(w) / w.sum()


def fold_labels(splits: Sequence[Split], n: int) -> np.ndarray:
    """Fold index of each site from the test indices of `splits`. Raises ValueError if a site is in no test fold."""
    lab = np.full(n, -1)
    for k, (_, test) in enumerate(splits):
        lab[np.asarray(test)] = k
    if (lab < 0).any():
        raise ValueError("some sites are in no test fold")
    return lab


@dataclass(frozen=True)
class AreaOfApplicability:
    """Fitted AOA. Use `AreaOfApplicability.fit(...)` and then `.assess(X_new)`."""

    columns: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    train_points: np.ndarray
    mean_distance: float
    train_di: np.ndarray
    threshold: float

    @classmethod
    def fit(cls, X: pd.DataFrame, folds: np.ndarray, weights: np.ndarray | None = None) -> "AreaOfApplicability":
        if X.isna().any().any():
            raise ValueError("training covariates contain missing values")
        n, p = X.shape
        folds = np.asarray(folds)
        if len(folds) != n or len(np.unique(folds)) < 2:
            raise ValueError("folds must label every site and contain at least two folds")
        w = np.ones(p) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != (p,) or (w < 0).any():
            raise ValueError("weights must be non-negative with one value per covariate")
        mean = X.mean().to_numpy()
        scale = X.std(ddof=0).replace(0, 1.0).to_numpy()
        Z = (X.to_numpy(dtype=float) - mean) / scale * w
        dbar = float(pdist(Z).mean())
        if dbar <= 0:
            raise ValueError("training sites are identical in covariate space")
        di = np.full(n, np.nan)
        for k in np.unique(folds):
            inside, outside = np.flatnonzero(folds == k), np.flatnonzero(folds != k)
            d, _ = cKDTree(Z[outside]).query(Z[inside], k=1)
            di[inside] = d / dbar
        q1, q3 = np.percentile(di, [25, 75])
        limit = q3 + 1.5 * (q3 - q1)
        return cls(tuple(X.columns), mean, scale, w, Z, dbar, di, float(di[di <= limit].max()))

    def dissimilarity(self, X_new: pd.DataFrame) -> pd.Series:
        """DI of each row of `X_new` (NaN when a covariate is missing). Columns are taken by name."""
        A = X_new[list(self.columns)].to_numpy(dtype=float)
        ok = ~np.isnan(A).any(axis=1)
        out = np.full(len(A), np.nan)
        if ok.any():
            Z = (A[ok] - self.mean) / self.scale * self.weights
            d, _ = cKDTree(self.train_points).query(Z, k=1)
            out[ok] = d / self.mean_distance
        return pd.Series(out, index=X_new.index, name="dissimilarity_index")

    def assess(self, X_new: pd.DataFrame) -> pd.DataFrame:
        """Columns `dissimilarity_index` and `inside_aoa` (False when the DI is missing)."""
        di = self.dissimilarity(X_new)
        return pd.DataFrame({"dissimilarity_index": di, "inside_aoa": (di <= self.threshold).fillna(False)})

    def summary(self, X_new: pd.DataFrame) -> dict[str, float]:
        a = self.assess(X_new)
        return {"threshold": self.threshold, "n_cells": int(len(a)),
                "share_inside_aoa": float(a["inside_aoa"].mean()) if len(a) else float("nan"),
                "n_missing_di": int(a["dissimilarity_index"].isna().sum())}
