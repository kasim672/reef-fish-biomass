"""Empirical variogram and autocorrelation range, used to choose the spatial block size.

The semivariance is gamma(h) = mean of 0.5 (z_i - z_j)^2 over site pairs whose distance falls in a lag bin
(Matheron estimator). A spherical model nugget + (sill - nugget) (1.5 h/a - 0.5 (h/a)^3) for h < a is fitted
by weighted least squares (weights are the pair counts); `a` is the range. Distances are in km (equirectangular
projection, `project_km`), so the estimate is approximate over a wide latitude span.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import curve_fit
from scipy.spatial.distance import pdist

from .cv import project_km


def empirical_variogram(lat, lon, values, n_bins: int = 15, max_km: float | None = None,
                        max_pairs: int = 2_000_000, seed: int = 0) -> dict[str, np.ndarray]:
    """Binned semivariance. Returns lag_km (mean distance per bin), semivariance and n_pairs.

    `max_km` defaults to half the largest site distance. Above `max_pairs` pairs, sites are subsampled
    without replacement (seeded) to bound memory.
    """
    z = np.asarray(values, dtype=float)
    x, y = project_km(lat, lon)
    ok = np.isfinite(z) & np.isfinite(x) & np.isfinite(y)
    x, y, z = x[ok], y[ok], z[ok]
    if len(z) < 10:
        raise ValueError("at least 10 sites are needed for a variogram")
    n_keep = int(min(len(z), np.floor((1 + np.sqrt(1 + 8 * max_pairs)) / 2)))
    if n_keep < len(z):
        idx = np.random.default_rng(seed).choice(len(z), n_keep, replace=False)
        x, y, z = x[idx], y[idx], z[idx]
    d = pdist(np.c_[x, y])
    g = pdist(z[:, None], metric="sqeuclidean") / 2.0
    cap = float(max_km) if max_km is not None else float(d.max()) / 2.0
    edges = np.linspace(0.0, cap, n_bins + 1)
    which = np.digitize(d, edges) - 1
    lag, gam, cnt = [], [], []
    for b in range(n_bins):
        m = which == b
        if m.sum() >= 1:
            lag.append(d[m].mean()); gam.append(g[m].mean()); cnt.append(int(m.sum()))
    return {"lag_km": np.array(lag), "semivariance": np.array(gam), "n_pairs": np.array(cnt)}


def _spherical(h, nugget, psill, a):
    r = np.minimum(h / a, 1.0)
    return nugget + psill * (1.5 * r - 0.5 * r ** 3)


def fit_spherical(variogram: dict[str, np.ndarray]) -> dict[str, float]:
    """Weighted least-squares spherical fit. Returns nugget, sill (nugget + partial sill), range_km and
    `converged` (False when the fit failed or the range is not below the largest lag, in which case range_km is NaN)."""
    h, g, n = variogram["lag_km"], variogram["semivariance"], variogram["n_pairs"]
    if len(h) < 4:
        raise ValueError("at least 4 lag bins are needed")
    top = float(g.max())
    p0 = [max(float(g[0]), 1e-9), max(top - float(g[0]), 1e-9), float(h[len(h) // 2])]
    try:
        popt, _ = curve_fit(_spherical, h, g, p0=p0, sigma=1.0 / np.sqrt(n), absolute_sigma=False,
                            bounds=([0, 1e-12, 1e-6], [np.inf, np.inf, np.inf]), maxfev=20000)
    except (RuntimeError, ValueError):
        return {"nugget": float("nan"), "sill": float("nan"), "range_km": float("nan"), "converged": False}
    nugget, psill, a = (float(v) for v in popt)
    ok = a < float(h.max())
    return {"nugget": nugget, "sill": nugget + psill, "range_km": a if ok else float("nan"), "converged": bool(ok)}


def estimate_range_km(lat, lon, values, **kw) -> dict[str, Any]:
    """Variogram plus spherical fit in one call. Keyword arguments go to `empirical_variogram`."""
    vg = empirical_variogram(lat, lon, values, **kw)
    return {**fit_spherical(vg), "variogram": vg}
