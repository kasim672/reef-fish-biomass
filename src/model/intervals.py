"""Prediction intervals on log biomass: split conformal and quantile gradient boosting."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .cv import Split
from .models import make_model


class SplitConformal:
    """Split conformal intervals around a point model.

    Part of the training data is held out. The (1 - alpha) quantile of the absolute
    residuals on that part, with the finite-sample correction ceil((n + 1)(1 - alpha)) / n,
    is the half-width. If `groups` are passed to fit, the hold-out is made of whole groups
    so that the residuals reflect prediction at unsampled locations.
    """

    def __init__(self, model_name: str = "rf", alpha: float = 0.2, calib_frac: float = 0.25,
                 params: Mapping[str, Any] | None = None, seed: int = 0):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 < calib_frac < 1:
            raise ValueError("calib_frac must be in (0, 1)")
        self.model_name, self.alpha, self.calib_frac = model_name, alpha, calib_frac
        self.params, self.seed = params, seed

    def fit(self, X: pd.DataFrame, y, groups=None) -> "SplitConformal":
        y = np.asarray(y, dtype=float)
        idx = np.arange(len(y))
        if groups is not None and len(np.unique(groups)) >= 2:
            gss = GroupShuffleSplit(n_splits=1, test_size=self.calib_frac, random_state=self.seed)
            fit_idx, cal_idx = next(gss.split(idx, groups=np.asarray(groups)))
        else:
            fit_idx, cal_idx = train_test_split(idx, test_size=self.calib_frac, random_state=self.seed)
        if len(cal_idx) < 2:
            raise ValueError("calibration set has fewer than 2 sites")
        self.model_ = make_model(self.model_name, self.params, self.seed).fit(X.iloc[fit_idx], y[fit_idx])
        resid = np.abs(y[cal_idx] - self.model_.predict(X.iloc[cal_idx]))
        n = len(resid)
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.half_width_ = float(np.quantile(resid, level, method="higher"))
        self.n_calibration_ = n
        return self

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pred = self.model_.predict(X)
        return pred, pred - self.half_width_, pred + self.half_width_


class QuantileHGB:
    """Quantile gradient boosting: models for alpha/2, 0.5 and 1 - alpha/2."""

    def __init__(self, alpha: float = 0.2, params: Mapping[str, Any] | None = None, seed: int = 0):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha, self.params, self.seed = alpha, dict(params or {}), seed

    def _new(self, q: float) -> HistGradientBoostingRegressor:
        base = make_model("hgb", self.params, self.seed).get_params()
        base.update(loss="quantile", quantile=q)
        return HistGradientBoostingRegressor(**base)

    def fit(self, X: pd.DataFrame, y, groups=None) -> "QuantileHGB":
        y = np.asarray(y, dtype=float)
        self.models_ = {q: self._new(q).fit(X, y) for q in (self.alpha / 2, 0.5, 1 - self.alpha / 2)}
        return self

    def predict_interval(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lo_q, mid_q, hi_q = sorted(self.models_)
        lo, mid, hi = (self.models_[q].predict(X) for q in (lo_q, mid_q, hi_q))
        lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)  # remove quantile crossing
        return mid, lo, hi


def make_interval_model(method: str, alpha: float, calib_frac: float = 0.25,
                        params: Mapping[str, Any] | None = None, seed: int = 0):
    """`method` is 'conformal_<model>' (for example conformal_rf) or 'quantile_hgb'."""
    if method == "quantile_hgb":
        return QuantileHGB(alpha, params, seed)
    if method.startswith("conformal_"):
        return SplitConformal(method.split("_", 1)[1], alpha, calib_frac, params, seed)
    raise ValueError(f"unknown interval method {method!r}")


def interval_coverage(y, lo, hi) -> float:
    """Fraction of observations inside [lo, hi]."""
    y = np.asarray(y, dtype=float)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def cross_validate_intervals(method: str, X: pd.DataFrame, y, splits: Sequence[Split], alpha: float,
                             calib_frac: float = 0.25, params: Mapping[str, Any] | None = None,
                             seed: int = 0, groups=None) -> dict[str, float]:
    """Pooled coverage and mean width of out-of-fold intervals. `groups` (for example
    spatial block ids) make the conformal calibration set spatially separate."""
    y = np.asarray(y, dtype=float)
    lo = np.full(len(y), np.nan)
    hi = np.full(len(y), np.nan)
    for train, test in splits:
        g = None if groups is None else np.asarray(groups)[train]
        m = make_interval_model(method, alpha, calib_frac, params, seed).fit(X.iloc[train], y[train], g)
        _, lo[test], hi[test] = m.predict_interval(X.iloc[test])
    ok = ~np.isnan(lo)
    return {"method": method, "nominal": 1 - alpha, "coverage": interval_coverage(y[ok], lo[ok], hi[ok]),
            "mean_width": float(np.mean(hi[ok] - lo[ok])), "n_pred": int(ok.sum())}
