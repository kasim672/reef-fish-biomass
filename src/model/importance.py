"""Permutation importance on held-out folds."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from .cv import Split
from .models import make_model


def cv_permutation_importance(name: str, X: pd.DataFrame, y, splits: Sequence[Split],
                              params: Mapping[str, Any] | None = None, n_repeats: int = 10,
                              seed: int = 0) -> pd.DataFrame:
    """Increase in RMSE (log units) when one covariate is shuffled within a test fold,
    averaged over folds. Correlated covariates share importance, so read groups of
    related covariates together."""
    y = np.asarray(y, dtype=float)
    template = make_model(name, params, seed)
    per_fold = []
    for train, test in splits:
        est = clone(template).fit(X.iloc[train], y[train])
        res = permutation_importance(est, X.iloc[test], y[test], scoring="neg_root_mean_squared_error",
                                     n_repeats=n_repeats, random_state=seed, n_jobs=1)
        per_fold.append(res.importances_mean)
    arr = np.vstack(per_fold)
    out = pd.DataFrame({"covariate": X.columns, "rmse_increase_mean": arr.mean(0),
                        "rmse_increase_sd_across_folds": arr.std(0)})
    return out.sort_values("rmse_increase_mean", ascending=False, ignore_index=True)
