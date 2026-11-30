"""Synthetic spatially autocorrelated survey tables for tests and smoke runs.
Nothing here represents real data."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _field(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, range_km: float, n_waves: int = 60):
    """Smooth random field from random Fourier features (Gaussian-kernel-like, length ~ range_km)."""
    w = rng.normal(0, 1.0 / range_km, size=(n_waves, 2))
    b = rng.uniform(0, 2 * np.pi, n_waves)
    z = np.cos(np.c_[x, y] @ w.T + b).sum(1) * np.sqrt(2.0 / n_waves)
    return (z - z.mean()) / z.std()


def make_synthetic_sites(n: int = 400, seed: int = 0, range_km: float = 60.0, noise_sd: float = 0.25,
                         n_covariates: int = 4, extent_km: tuple[float, float] = (300.0, 1200.0)) -> pd.DataFrame:
    """Sites along a north-south strip (like a coastline) with log biomass = smooth latent field + noise.

    Columns: site_id, lat, lon, x_km, y_km, biomass_kg_ha, cov_0..cov_k. Covariates are noisy
    copies of the latent field, so they carry spatially structured signal. x_km and y_km are
    included so a model can exploit location.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, extent_km[0], n)
    y = rng.uniform(0, extent_km[1], n)
    latent = _field(x, y, rng, range_km)
    log_b = 5.0 + 1.0 * latent + rng.normal(0, noise_sd, n)
    df = pd.DataFrame({"site_id": [f"syn{i:04d}" for i in range(n)],
                       "lat": 16.5 + y / 111.2, "lon": 39.0 + x / 106.0,
                       "x_km": x, "y_km": y, "biomass_kg_ha": np.exp(log_b)})
    for k in range(n_covariates):
        own = _field(x, y, rng, range_km)
        df[f"cov_{k}"] = 0.5 * latent + 0.85 * own + rng.normal(0, 0.3, n)
    return df
