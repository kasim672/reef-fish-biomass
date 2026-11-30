"""Choice of the spatial block size from configuration."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .variogram import estimate_range_km


def residuals_of_linear_fit(X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """In-sample residuals of a ridge regression on standardised covariates (missing values imputed by the mean)."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xf = X.fillna(X.mean())
    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xf, y)
    return np.asarray(y, dtype=float) - m.predict(Xf)


def resolve_block_km(cfg: Mapping[str, Any], X: pd.DataFrame, y: np.ndarray, meta: pd.DataFrame) -> float:
    """Block side in km. `cv.block_size_from` is 'fixed' (default, uses `cv.block_km`), 'variogram_response'
    or 'variogram_residual'. The variogram range is multiplied by `cv.variogram.factor` and clipped to
    [min_block_km, max_block_km]. If the fit does not converge, `cv.block_km` is used and a warning is issued.
    """
    c = cfg["cv"]
    mode = c.get("block_size_from", "fixed")
    if mode == "fixed":
        return float(c["block_km"])
    if mode not in ("variogram_response", "variogram_residual"):
        raise ValueError(f"unknown cv.block_size_from {mode!r}")
    v = c.get("variogram", {})
    values = np.asarray(y, dtype=float) if mode == "variogram_response" else residuals_of_linear_fit(X, y)
    est = estimate_range_km(meta["lat"].to_numpy(), meta["lon"].to_numpy(), values,
                            n_bins=int(v.get("n_bins", 15)), max_km=v.get("max_km"))
    if not est["converged"]:
        import warnings
        warnings.warn("variogram range not estimated; using cv.block_km", RuntimeWarning, stacklevel=2)
        return float(c["block_km"])
    km = est["range_km"] * float(v.get("factor", 1.0))
    return float(np.clip(km, float(v.get("min_block_km", 10.0)), float(v.get("max_block_km", 1000.0))))
