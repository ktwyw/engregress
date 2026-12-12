"""Model selection: information criteria, Mallows' Cp, exhaustive and stepwise subset selection, k-fold
and leave-one-out cross-validation, train/test splits, and the bias-variance decomposition by simulation.

>>> import numpy as np
>>> from engregress import linear as lm, selection as sel
>>> g = np.random.default_rng(0); X = g.normal(size=(100, 4)); y = X[:, 0] + g.normal(size=100)
>>> sel.best_subset(lm.add_constant(X), y, criterion="bic")["best"]["columns"]
[0, 1]
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import linear as lm


def criteria(r: dict, sigma2_full: float | None = None) -> dict:
    """AIC, BIC, adjusted R2 and (given the full model's sigma^2) Mallows' Cp = RSS/sigma2 - n + 2p."""
    out = {"aic": r["aic"], "bic": r["bic"], "adj_r2": r["adj_r2"], "rss": r["rss"]}
    if sigma2_full is not None:
        out["cp"] = r["rss"] / sigma2_full - r["n"] + 2 * r["n_params"]
    return out


def _full_sigma2(X: np.ndarray, y: np.ndarray) -> float:
    try:
        return lm.fit(X, y)["sigma2"]
    except np.linalg.LinAlgError:
        coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        df = len(y) - int(rank)
        if df <= 0:
            return math.nan
        return float(np.sum((y - X @ coef) ** 2) / df)


def best_subset(X, y, criterion: str = "bic", max_size: int | None = None, keep=(0,)) -> dict:
    """Exhaustive search over subsets of the non-kept columns (keep the intercept), scored by AIC, BIC, Cp
    or adjusted R2. Feasible up to about 15 candidate columns."""
    if criterion not in ("aic", "bic", "cp", "adj_r2"):
        raise ValueError(f"Unknown criterion {criterion!r}; expected 'aic', 'bic', 'cp', or 'adj_r2'")
    X, y = np.asarray(X, float), np.asarray(y, float)
    cand = [j for j in range(X.shape[1]) if j not in keep]
    s2_full = _full_sigma2(X, y)
    rows = []
    for k in range(0, (len(cand) if max_size is None else max_size) + 1):
        for sub in itertools.combinations(cand, k):
            cols = list(keep) + list(sub)
            try:
                r = lm.fit(X[:, cols], y)
            except np.linalg.LinAlgError:
                continue
            c = criteria(r, s2_full)
            rows.append({"columns": cols, "size": k, **c})
    key = {
        "aic": lambda d: d["aic"],
        "bic": lambda d: d["bic"],
        "cp": lambda d: d["cp"],
        "adj_r2": lambda d: -d["adj_r2"],
    }[criterion]
    best = min(rows, key=key)
    by_size = [
        min([d for d in rows if d["size"] == k], key=lambda d: d["rss"])
        for k in range(max(d["size"] for d in rows) + 1)
        if any(d["size"] == k for d in rows)
    ]
    return {"best": best, "all": rows, "best_by_size": by_size}


def stepwise(X, y, criterion: str = "aic", direction: str = "both", keep=(0,), max_steps: int = 100) -> dict:
    """Greedy stepwise selection by AIC, BIC, Cp, or adjusted R2: forward, backward, or both."""
    if criterion not in ("aic", "bic", "cp", "adj_r2"):
        raise ValueError(f"Unknown criterion {criterion!r}; expected 'aic', 'bic', 'cp', or 'adj_r2'")
    if direction not in ("forward", "backward", "both"):
        raise ValueError(f"Unknown direction {direction!r}; expected 'forward', 'backward', or 'both'")
    X, y = np.asarray(X, float), np.asarray(y, float)
    cand = [j for j in range(X.shape[1]) if j not in keep]
    s2_full = _full_sigma2(X, y) if criterion == "cp" else None
    cur = list(keep) if direction != "backward" else list(keep) + cand

    def eval_obj(cols: list[int]) -> tuple[float, float]:
        try:
            r = lm.fit(X[:, cols], y)
        except np.linalg.LinAlgError:
            return math.inf, math.nan
        c = criteria(r, s2_full)
        raw_val = float(c[criterion])
        obj_val = -raw_val if criterion == "adj_r2" else raw_val
        return obj_val, raw_val

    best_obj, best_raw = eval_obj(cur)
    path = [(list(cur), best_raw)]
    for _ in range(max_steps):
        moves = []
        if direction in ("forward", "both"):
            moves += [("add", j) for j in cand if j not in cur]
        if direction in ("backward", "both"):
            moves += [("drop", j) for j in cur if j not in keep]
        scored = []
        for kind, j in moves:
            cols = cur + [j] if kind == "add" else [c for c in cur if c != j]
            obj_val, raw_val = eval_obj(cols)
            if math.isfinite(obj_val):
                scored.append((obj_val, raw_val, kind, j, cols))
        if not scored:
            break
        obj_val, raw_val, kind, j, cols = min(scored, key=lambda t: t[0])
        if obj_val < best_obj - 1e-10:
            cur, best_obj, best_raw = cols, obj_val, raw_val
            path.append((list(cur), best_raw))
        else:
            break
    return {"columns": sorted(cur), criterion: best_raw, "path": path}


def kfold_indices(n: int, k: int, rng) -> list[np.ndarray]:
    """Random partition of 0..n-1 into k folds."""
    if k < 2 or k > n:
        raise ValueError("Require 2 <= k <= n")
    perm = rng.permutation(n)
    return [perm[i::k] for i in range(k)]


def cross_validate(X, y, k: int = 10, rng=None, fit_fn=None, predict_fn=None, folds=None) -> dict:
    """k-fold CV mean squared prediction error (default: OLS).

    ``se`` is the standard error of ``fold_mse`` (in squared response units, matching ``one_se_rule`` on
    ``cv_mse``); ``se_rmse`` is the companion standard error of the fold RMSEs (in response units).
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    folds = kfold_indices(n, k, rng if rng is not None else np.random.default_rng(0)) if folds is None else folds
    fit_fn = fit_fn or (lambda A, b: lm.fit(A, b))
    predict_fn = predict_fn or (lambda m, A: A @ m["coef"])
    errs = np.empty(n)
    fold_mse = []
    for test in folds:
        train = np.setdiff1d(np.arange(n), test)
        m = fit_fn(X[train], y[train])
        errs[test] = y[test] - predict_fn(m, X[test])
        fold_mse.append(float(np.mean(errs[test] ** 2)))
    fm = np.array(fold_mse)
    fold_rmse = np.sqrt(fm)
    return {
        "mse": float(np.mean(errs**2)),
        "rmse": float(math.sqrt(np.mean(errs**2))),
        "fold_mse": fm,
        "se": float(np.std(fm, ddof=1) / math.sqrt(len(folds))),
        "se_rmse": float(np.std(fold_rmse, ddof=1) / math.sqrt(len(folds))),
        "errors": errs,
    }


def loocv(X, y) -> dict:
    """Leave-one-out CV for OLS without refitting, from the PRESS residuals e/(1-h)."""
    r = lm.fit(X, y)
    omh = 1.0 - r["hat"]
    if np.any(omh <= 1e-15):
        return {"mse": math.inf, "rmse": math.inf, "errors": np.where(omh > 1e-15, r["resid"] / omh, np.nan)}
    e = r["resid"] / omh
    return {"mse": float(np.mean(e**2)), "rmse": float(math.sqrt(np.mean(e**2))), "errors": e}


def train_test_split(n: int, test_fraction: float, rng) -> tuple[np.ndarray, np.ndarray]:
    perm = rng.permutation(n)
    m = int(round(test_fraction * n))
    return perm[m:], perm[:m]


def one_se_rule(sizes, cv_mse, cv_se) -> int:
    """Smallest model whose CV MSE is within one standard error (``cv['se']``) of the minimum CV MSE."""
    sizes, cv_mse, cv_se = np.asarray(sizes), np.asarray(cv_mse), np.asarray(cv_se)
    i = int(np.argmin(cv_mse))
    ok = cv_mse <= cv_mse[i] + cv_se[i]
    return int(sizes[ok].min())


def bias_variance(true_fn, x_grid, fit_predict, n: int, noise_sd: float, n_rep: int, rng) -> dict:
    """Simulate n_rep datasets y = f(x) + e, fit with fit_predict(x, y, x_grid) -> predictions on x_grid,
    and decompose the expected squared error at each grid point into bias^2 + variance + noise."""
    preds = []
    for _ in range(n_rep):
        x = rng.uniform(x_grid.min(), x_grid.max(), n)
        y = true_fn(x) + noise_sd * rng.standard_normal(n)
        preds.append(fit_predict(x, y, x_grid))
    P = np.array(preds)
    f = true_fn(x_grid)
    bias2 = (P.mean(axis=0) - f) ** 2
    var = P.var(axis=0)
    return {
        "bias2": bias2,
        "variance": var,
        "mse": bias2 + var + noise_sd**2,
        "mean_bias2": float(bias2.mean()),
        "mean_variance": float(var.mean()),
    }
