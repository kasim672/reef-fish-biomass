"""Block bootstrap for confidence intervals of cross-validation metrics.

Sites are grouped in spatial blocks. Each replicate draws as many blocks as there are with replacement and
recomputes the pooled metric on the sites of the drawn blocks. Intervals are percentile intervals. Because
whole blocks are resampled, the interval reflects spatial dependence between nearby sites. It does not
account for the variability from model fitting, and with few blocks (or one dominant block) it is unreliable.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

METRICS = ("rmse", "mae", "r2")


def _block_sums(y, pred, blocks):
    ids, inv = np.unique(blocks, return_inverse=True)
    k = len(ids)
    err = pred - y
    cols = [np.ones_like(y), err ** 2, np.abs(err), y, y ** 2]
    return np.stack([np.bincount(inv, weights=c, minlength=k) for c in cols], axis=1)  # n, sse, sae, sy, syy


def _metrics_from_sums(s: np.ndarray) -> dict[str, np.ndarray]:
    n, sse, sae, sy, syy = (s[..., i] for i in range(5))
    sst = syy - sy ** 2 / n
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(sst > 0, 1.0 - sse / sst, np.nan)
    return {"rmse": np.sqrt(sse / n), "mae": sae / n, "r2": r2}


def _draw(n_blocks: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=n_boot)


def _clean(y, pred, blocks):
    y, pred, blocks = (np.asarray(a) for a in (y, pred, blocks))
    y, pred = y.astype(float), pred.astype(float)
    ok = ~(np.isnan(y) | np.isnan(pred))
    if ok.sum() == 0:
        raise ValueError("no predicted sites")
    return y[ok], pred[ok], blocks[ok]


def block_bootstrap_ci(y, pred, blocks, n_boot: int = 1000, ci: float = 0.95, seed: int = 0) -> pd.DataFrame:
    """Point estimate and percentile interval of rmse, mae and r2. Sites with NaN prediction are ignored.
    Returns one row per metric with columns metric, estimate, lo, hi, n_blocks, n_boot."""
    y, pred, blocks = _clean(y, pred, blocks)
    if not 0 < ci < 1 or n_boot < 1:
        raise ValueError("need 0 < ci < 1 and n_boot >= 1")
    s = _block_sums(y, pred, blocks)
    point = _metrics_from_sums(s.sum(axis=0))
    counts = _draw(len(s), n_boot, seed)
    boot = _metrics_from_sums(counts @ s)
    a = (1 - ci) / 2 * 100
    rows = [{"metric": m, "estimate": float(point[m]), "lo": float(np.nanpercentile(boot[m], a)),
             "hi": float(np.nanpercentile(boot[m], 100 - a)), "n_blocks": int(len(s)), "n_boot": int(n_boot)}
            for m in METRICS]
    return pd.DataFrame(rows)


def block_bootstrap_difference(y, pred_a, pred_b, blocks, n_boot: int = 1000, ci: float = 0.95, seed: int = 0) -> pd.DataFrame:
    """Paired difference (a minus b) of rmse, mae and r2 with the same block draws for both models.
    A negative rmse difference means model a has the lower error. Sites predicted by only one model are dropped."""
    y, pa, blocks = np.asarray(y, float), np.asarray(pred_a, float), np.asarray(blocks)
    pb = np.asarray(pred_b, float)
    ok = ~(np.isnan(y) | np.isnan(pa) | np.isnan(pb))
    y, pa, pb, blocks = y[ok], pa[ok], pb[ok], blocks[ok]
    sa, sb = _block_sums(y, pa, blocks), _block_sums(y, pb, blocks)
    counts = _draw(len(sa), n_boot, seed)
    ba, bb = _metrics_from_sums(counts @ sa), _metrics_from_sums(counts @ sb)
    pa_, pb_ = _metrics_from_sums(sa.sum(axis=0)), _metrics_from_sums(sb.sum(axis=0))
    a = (1 - ci) / 2 * 100
    rows = []
    for m in METRICS:
        d = ba[m] - bb[m]
        rows.append({"metric": m, "difference": float(pa_[m] - pb_[m]), "lo": float(np.nanpercentile(d, a)),
                     "hi": float(np.nanpercentile(d, 100 - a)), "n_blocks": int(len(sa)), "n_boot": int(n_boot)})
    return pd.DataFrame(rows)


def bootstrap_table(y, preds: Mapping[str, np.ndarray], blocks, **kw) -> pd.DataFrame:
    """`block_bootstrap_ci` for several named prediction vectors, stacked with a `model` column."""
    parts = []
    for name, p in preds.items():
        t = block_bootstrap_ci(y, p, blocks, **kw)
        t.insert(0, "model", name)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def paired_difference_table(y, preds: Mapping[str, np.ndarray], blocks, **kw) -> pd.DataFrame:
    """`block_bootstrap_difference` for every pair of named prediction vectors (first name minus second,
    in the order of `preds`). Columns: model_a, model_b, metric, difference, lo, hi, n_blocks, n_boot.
    A negative rmse difference means model_a has the lower error. The same seed gives the same block draws
    for every pair."""
    names = list(preds)
    parts = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            t = block_bootstrap_difference(y, preds[a], preds[b], blocks, **kw)
            t.insert(0, "model_b", b)
            t.insert(0, "model_a", a)
            parts.append(t)
    cols = ["model_a", "model_b", "metric", "difference", "lo", "hi", "n_blocks", "n_boot"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
