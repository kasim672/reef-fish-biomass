"""Cross-validated evaluation on log biomass."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone

from .cv import Split
from .models import make_model


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """RMSE, MAE and R2 on the supplied scale (here log biomass)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    sse = float(np.sum(err ** 2))
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    return {"rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))),
            "r2": float("nan") if sst == 0 else 1.0 - sse / sst}


def cross_validate(name: str, X: pd.DataFrame, y: np.ndarray, splits: Sequence[Split],
                   params: Mapping[str, Any] | None = None, seed: int = 0):
    """Fit `name` on each training fold and predict the test fold.

    Returns (oof, fold_table). `oof` holds the out-of-fold prediction for each row
    (NaN when a row is in no test fold). `fold_table` has one row per fold.
    """
    y = np.asarray(y, dtype=float)
    oof = np.full(len(y), np.nan)
    rows = []
    template = make_model(name, params, seed)
    for i, (train, test) in enumerate(splits):
        if len(train) < 5 or len(test) == 0:
            raise ValueError(f"fold {i}: {len(train)} training and {len(test)} test sites is too few")
        est = clone(template).fit(X.iloc[train], y[train])
        pred = est.predict(X.iloc[test])
        oof[test] = pred
        m = regression_metrics(y[test], pred)
        rows.append({"fold": i, "n_train": len(train), "n_test": len(test), **m})
    return oof, pd.DataFrame(rows)


def summarise(y: np.ndarray, oof: np.ndarray) -> dict[str, float]:
    """Pooled out-of-fold metrics over the rows that were predicted."""
    ok = ~np.isnan(oof)
    return {**regression_metrics(np.asarray(y)[ok], oof[ok]), "n_pred": int(ok.sum())}


def compare_schemes(name: str, X: pd.DataFrame, y: np.ndarray, splits_by_scheme: Mapping[str, Sequence[Split]],
                    params: Mapping[str, Any] | None = None, seed: int = 0, blocks: np.ndarray | None = None,
                    n_boot: int = 0, ci: float = 0.95, oof_out: dict | None = None) -> pd.DataFrame:
    """Pooled OOF RMSE, MAE and R2 of one model under each CV scheme.

    With `blocks` (one block id per site) and n_boot > 0, columns `<metric>_lo` and `<metric>_hi` hold
    block-bootstrap percentile intervals of the pooled metrics (see bootstrap.py). If `oof_out` is a dict, the
    out-of-fold predictions are stored in it under the scheme name, for paired comparisons."""
    from .bootstrap import block_bootstrap_ci
    rows = []
    for scheme, splits in splits_by_scheme.items():
        oof, _ = cross_validate(name, X, y, splits, params, seed)
        if oof_out is not None:
            oof_out[scheme] = oof
        row = {"model": name, "scheme": scheme, **summarise(y, oof)}
        if blocks is not None and n_boot > 0:
            t = block_bootstrap_ci(y, oof, blocks, n_boot=n_boot, ci=ci, seed=seed).set_index("metric")
            for m in t.index:
                row[f"{m}_lo"], row[f"{m}_hi"] = float(t.loc[m, "lo"]), float(t.loc[m, "hi"])
        rows.append(row)
    return pd.DataFrame(rows)
