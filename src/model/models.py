"""Model factories. Every model is fitted on log biomass and predicts log biomass."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import GammaRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

MODEL_NAMES = ("glm_lognormal", "glm_gamma", "spline_glm", "hgb", "rf")

_DEFAULTS: dict[str, dict[str, Any]] = {
    "glm_lognormal": {"alpha": 1.0},
    "glm_gamma": {"alpha": 1.0},
    "spline_glm": {"n_knots": 5, "degree": 3, "alpha": 1.0},
    "hgb": {"learning_rate": 0.05, "max_iter": 300, "max_depth": 4,
            "min_samples_leaf": 10, "l2_regularization": 1.0},
    "rf": {"n_estimators": 500, "min_samples_leaf": 3, "max_features": 0.5, "n_jobs": 2},
}


def _params(name: str, overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    params = dict(_DEFAULTS[name])
    if overrides:
        params.update(overrides)
    return params


def make_model(name: str, params: Mapping[str, Any] | None = None, seed: int = 0) -> BaseEstimator:
    """Return an unfitted estimator for `name` (see MODEL_NAMES).

    glm_lognormal: ridge-penalised linear model on log biomass (log-normal GLM).
    glm_gamma:     Gamma GLM with log link on biomass, prediction returned as log of the mean.
    spline_glm:    additive cubic-spline expansion of each covariate plus ridge. It is an
                   additive model fitted with a penalised GLM, used because pygam is not
                   installed (it would downgrade scipy in the shared environment).
    hgb:           scikit-learn HistGradientBoostingRegressor (accepts missing values).
    rf:            random forest.
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    p = _params(name, params)
    if name == "glm_lognormal":
        return Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler()),
                         ("reg", Ridge(alpha=p["alpha"]))])
    if name == "glm_gamma":
        gamma = Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler()),
                          ("reg", GammaRegressor(alpha=p["alpha"], max_iter=1000))])
        return TransformedTargetRegressor(regressor=gamma, func=np.exp, inverse_func=np.log,
                                          check_inverse=False)
    if name == "spline_glm":
        return Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("spline", SplineTransformer(n_knots=p["n_knots"], degree=p["degree"],
                                                      extrapolation="constant")),
                         ("scale", StandardScaler()),
                         ("reg", Ridge(alpha=p["alpha"]))])
    if name == "hgb":
        return HistGradientBoostingRegressor(random_state=seed, early_stopping=False, **p)
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("reg", RandomForestRegressor(random_state=seed, **p))])
