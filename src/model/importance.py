"""Permutation importance on held-out folds."""
from __future__ import annotations

from fnmatch import fnmatch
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


def covariate_groups(columns: Sequence[str], spec: Mapping[str, Sequence[str]]) -> dict[str, list[str]]:
    """Resolve a group specification (group name -> column names or fnmatch patterns such as `sst_*`)
    against the columns of the design matrix. Absent columns are ignored, empty groups are dropped, a column in
    two groups is an error, and columns in no group form the group `ungrouped`."""
    columns = list(columns)
    groups: dict[str, list[str]] = {}
    taken: dict[str, str] = {}
    for name, patterns in spec.items():
        members = [c for c in columns if any(fnmatch(c, p) for p in patterns)]
        for c in members:
            if c in taken:
                raise ValueError(f"covariate {c!r} is in groups {taken[c]!r} and {name!r}")
            taken[c] = name
        if members:
            groups[name] = members
    rest = [c for c in columns if c not in taken]
    if rest:
        groups["ungrouped"] = rest
    return groups


def group_importance(name: str, X: pd.DataFrame, y, splits: Sequence[Split], groups: Mapping[str, Sequence[str]],
                     params: Mapping[str, Any] | None = None, n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Group-level importance on held-out folds, in RMSE (log units) relative to the model with all covariates.

    - `grouped_permutation`: the columns of a group are shuffled together (one row permutation) within the test
      fold of the full model; the value is the RMSE increase, averaged over repeats.
    - `drop_group`: the model is refitted without the group on the same training folds; the value is
      RMSE(without group) minus RMSE(full) on the same test fold.
    - `single_group`: the model is refitted with the group alone; the value is RMSE(group alone) minus RMSE(full).

    The reported mean and SD are over folds. A drop or single refit is skipped (NaN) when it would leave no
    columns. Correlated covariates inside a group are intended to move together."""
    y = np.asarray(y, dtype=float)
    cols = list(X.columns)
    template = make_model(name, params, seed)
    rng = np.random.default_rng(seed)
    acc: dict[tuple[str, str], list[float]] = {}

    def rmse(est, Xt, yt) -> float:
        return float(np.sqrt(np.mean((est.predict(Xt) - yt) ** 2)))

    for train, test in splits:
        Xtr, Xte, ytr, yte = X.iloc[train], X.iloc[test], y[train], y[test]
        full = clone(template).fit(Xtr, ytr)
        base = rmse(full, Xte, yte)
        for g, members in groups.items():
            incr = []
            for _ in range(n_repeats):
                Xp = Xte.copy()
                perm = rng.permutation(len(Xp))
                Xp[list(members)] = Xte[list(members)].to_numpy()[perm]
                incr.append(rmse(full, Xp, yte) - base)
            acc.setdefault((g, "grouped_permutation"), []).append(float(np.mean(incr)))
            rest = [c for c in cols if c not in members]
            for method, keep in (("drop_group", rest), ("single_group", list(members))):
                if not keep:
                    acc.setdefault((g, method), []).append(float("nan"))
                    continue
                est = clone(template).fit(Xtr[keep], ytr)
                acc.setdefault((g, method), []).append(rmse(est, Xte[keep], yte) - base)
    rows = [{"group": g, "method": m, "n_covariates": len(groups[g]), "covariates": " ".join(groups[g]),
             "rmse_increase_mean": float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan"),
             "rmse_increase_sd_across_folds": float(np.nanstd(v)) if not np.all(np.isnan(v)) else float("nan"),
             "n_folds": len(v)} for (g, m), v in acc.items()]
    return pd.DataFrame(rows).sort_values(["method", "rmse_increase_mean"], ascending=[True, False], ignore_index=True)
