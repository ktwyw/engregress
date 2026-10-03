"""Resampling inference for regression: bootstrap by pairs, by residuals and the wild bootstrap; percentile
and basic intervals and BCa; bootstrap of any statistic; permutation tests for a coefficient.

>>> import numpy as np
>>> from engregress import linear as lm, resampling as rs
>>> g = np.random.default_rng(0); x = g.normal(size=50); y = 1 + 2 * x + g.normal(size=50)
>>> b = rs.bootstrap(lm.design(x), y, 200, g)
>>> b["coef"].shape
(200, 2)
"""

from __future__ import annotations

import numpy as np

from . import linear as lm
from .special import norm_cdf, norm_ppf


def bootstrap(X, y, n_boot: int, rng, method: str = "pairs", statistic=None) -> dict:
    """Bootstrap the coefficients (or `statistic(X, y)`) by resampling pairs (rows), residuals (fixed X,
    y* = fitted + e*), or the wild bootstrap (e* = e_i v_i with Rademacher v, valid under heteroscedasticity)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    stat = statistic or (lambda A, b: lm.fit(A, b)["coef"])
    r0 = lm.fit(X, y)
    out = []
    for _ in range(n_boot):
        if method == "pairs":
            idx = rng.integers(0, n, n)
            out.append(stat(X[idx], y[idx]))
        elif method == "residual":
            e = r0["resid"] / np.sqrt(1 - r0["hat"])
            out.append(stat(X, r0["fitted"] + rng.choice(e - e.mean(), n)))
        elif method == "wild":
            v = rng.choice([-1.0, 1.0], n)
            out.append(stat(X, r0["fitted"] + r0["resid"] / np.sqrt(1 - r0["hat"]) * v))
        else:
            raise ValueError(method)
    B = np.array(out)
    return {"coef": B, "se": B.std(axis=0, ddof=1), "estimate": np.asarray(stat(X, y), float), "method": method}


def percentile_ci(boot, level: float = 0.95) -> np.ndarray:
    a = (1 - level) / 2
    return np.quantile(np.asarray(boot), [a, 1 - a], axis=0).T


def basic_ci(boot, estimate, level: float = 0.95) -> np.ndarray:
    """Basic (reflected) interval 2 theta - q_{1-a}, 2 theta - q_a."""
    q = percentile_ci(boot, level)
    est = np.atleast_1d(np.asarray(estimate, float))
    return np.column_stack([2 * est - q[:, 1], 2 * est - q[:, 0]])


def bca_ci(boot, estimate, jackknife, level: float = 0.95) -> np.ndarray:
    """Bias-corrected and accelerated interval; `jackknife` holds the leave-one-out estimates (n x k)."""
    B = np.atleast_2d(np.asarray(boot, float).T).T
    est = np.atleast_1d(np.asarray(estimate, float))
    J = np.atleast_2d(np.asarray(jackknife, float).T).T
    a = (1 - level) / 2
    out = []
    for k in range(B.shape[1]):
        z0 = norm_ppf(np.clip(np.mean(B[:, k] < est[k]), 1e-6, 1 - 1e-6))
        d = J[:, k].mean() - J[:, k]
        acc = np.sum(d**3) / (6 * np.sum(d**2) ** 1.5) if np.sum(d**2) > 0 else 0.0
        lo, hi = [norm_cdf(z0 + (z0 + norm_ppf(q)) / (1 - acc * (z0 + norm_ppf(q)))) for q in (a, 1 - a)]
        out.append(np.quantile(B[:, k], [lo, hi]))
    return np.array(out)


def jackknife(X, y, statistic=None) -> np.ndarray:
    X, y = np.asarray(X, float), np.asarray(y, float)
    stat = statistic or (lambda A, b: lm.fit(A, b)["coef"])
    n = len(y)
    return np.array([stat(np.delete(X, i, 0), np.delete(y, i)) for i in range(n)])


def permutation_test(X, y, j: int, n_perm: int, rng) -> dict:
    """Test b_j = 0 by permuting column j (conditional on the others, Freedman-Lane style is approximated by
    permuting the residualised column): p = fraction of |t*| >= |t|."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    t0 = abs(lm.fit(X, y)["t"][j])
    others = [k for k in range(X.shape[1]) if k != j]
    xj_res = lm.fit(X[:, others], X[:, j])["resid"]
    count = 0
    for _ in range(n_perm):
        Xp = X.copy()
        Xp[:, j] = X[:, j] - xj_res + rng.permutation(xj_res)
        count += abs(lm.fit(Xp, y)["t"][j]) >= t0
    return {"t": t0, "p": (count + 1) / (n_perm + 1)}


def bootstrap_prediction(X, y, X_new, n_boot: int, rng, level: float = 0.95) -> dict:
    """Prediction intervals by residual bootstrap: refit on y*, add a resampled residual to the prediction."""
    X, y, Xn = np.asarray(X, float), np.asarray(y, float), np.atleast_2d(np.asarray(X_new, float))
    r0 = lm.fit(X, y)
    e = r0["resid"] / np.sqrt(1 - r0["hat"])
    e = e - e.mean()
    n = len(y)
    preds = np.empty((n_boot, len(Xn)))
    for b in range(n_boot):
        yb = r0["fitted"] + rng.choice(e, n)
        cb = lm.fit(X, yb)["coef"]
        preds[b] = Xn @ cb + rng.choice(e, len(Xn))
    a = (1 - level) / 2
    return {"mean": Xn @ r0["coef"], "pi": np.quantile(preds, [a, 1 - a], axis=0).T}
