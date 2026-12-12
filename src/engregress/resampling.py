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


def _rescaled_residuals(r0: dict) -> np.ndarray:
    omh = np.maximum(1.0 - r0["hat"], 1e-15)
    return r0["resid"] / np.sqrt(omh)


def bootstrap(X, y, n_boot: int, rng, method: str = "pairs", statistic=None) -> dict:
    """Bootstrap the coefficients (or `statistic(X, y)`) by resampling pairs (rows), residuals (fixed X,
    y* = fitted + e*), or the wild bootstrap (e* = e_i v_i with Rademacher v, valid under heteroscedasticity)."""
    if method not in ("pairs", "residual", "wild"):
        raise ValueError(f"Unknown bootstrap method {method!r}; expected 'pairs', 'residual', or 'wild'")
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    default_stat = statistic is None
    stat = (lambda A, b: lm.solve_ls(A, b)["coef"]) if default_stat else statistic
    r0 = lm.fit(X, y) if method in ("residual", "wild") else None
    e_scaled = _rescaled_residuals(r0) if r0 is not None else None
    if default_stat and r0 is not None:
        Q0, R0 = np.linalg.qr(X)
    out = []
    for _ in range(n_boot):
        if method == "pairs":
            idx = rng.integers(0, n, n)
            try:
                out.append(stat(X[idx], y[idx]))
            except np.linalg.LinAlgError:
                continue
        elif method == "residual":
            ec = e_scaled - e_scaled.mean()
            yb = r0["fitted"] + rng.choice(ec, n)
            out.append(np.linalg.solve(R0, Q0.T @ yb) if default_stat else stat(X, yb))
        else:
            v = rng.choice([-1.0, 1.0], n)
            yb = r0["fitted"] + e_scaled * v
            out.append(np.linalg.solve(R0, Q0.T @ yb) if default_stat else stat(X, yb))
    B = np.array(out)
    return {"coef": B, "se": B.std(axis=0, ddof=1), "estimate": np.asarray(stat(X, y), float), "method": method}


def percentile_ci(boot, level: float = 0.95) -> np.ndarray:
    a = (1.0 - level) / 2.0
    return np.quantile(np.asarray(boot), [a, 1.0 - a], axis=0).T


def basic_ci(boot, estimate, level: float = 0.95) -> np.ndarray:
    """Basic (reflected) interval 2 theta - q_{1-a}, 2 theta - q_a."""
    q = np.atleast_2d(percentile_ci(boot, level))
    est = np.atleast_1d(np.asarray(estimate, float))
    return np.column_stack([2.0 * est - q[:, 1], 2.0 * est - q[:, 0]])


def bca_ci(boot, estimate, jackknife, level: float = 0.95) -> np.ndarray:
    """Bias-corrected and accelerated interval; `jackknife` holds the leave-one-out estimates (n x k)."""
    B = np.atleast_2d(np.asarray(boot, float).T).T
    est = np.atleast_1d(np.asarray(estimate, float))
    J = np.atleast_2d(np.asarray(jackknife, float).T).T
    a = (1.0 - level) / 2.0
    out = []
    for k in range(B.shape[1]):
        z0 = float(norm_ppf(np.clip(np.mean(B[:, k] < est[k]), 1e-6, 1.0 - 1e-6)))
        d = J[:, k].mean() - J[:, k]
        s2 = float(np.sum(d**2))
        acc = float(np.sum(d**3) / (6.0 * s2**1.5)) if s2 > 0.0 else 0.0
        probs = []
        for q in (a, 1.0 - a):
            zq = float(norm_ppf(q))
            denom = 1.0 - acc * (z0 + zq)
            if denom <= 1e-12:
                probs.append(1.0 if (z0 + zq) > 0 else 0.0)
            else:
                probs.append(float(np.clip(norm_cdf(z0 + (z0 + zq) / denom), 0.0, 1.0)))
        out.append(np.quantile(B[:, k], probs))
    return np.array(out)


def jackknife(X, y, statistic=None) -> np.ndarray:
    X, y = np.asarray(X, float), np.asarray(y, float)
    stat = statistic or (lambda A, b: lm.solve_ls(A, b)["coef"])
    n = len(y)
    return np.array([stat(np.delete(X, i, 0), np.delete(y, i)) for i in range(n)])


def permutation_test(X, y, j: int, n_perm: int, rng) -> dict:
    """Test b_j = 0 by permuting residualised column j conditional on the remaining columns:
    p = (1 + #{|t*| >= |t|}) / (n_perm + 1)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    df = len(y) - X.shape[1]
    t0 = abs(float(lm.fit(X, y)["t"][j]))
    others = [k for k in range(X.shape[1]) if k != j]
    xj_res = (X[:, j] - X[:, others] @ lm.solve_ls(X[:, others], X[:, j])["coef"]) if others else X[:, j].copy()
    xj_fit = X[:, j] - xj_res
    count = 0
    for _ in range(n_perm):
        Xp = X.copy()
        Xp[:, j] = xj_fit + rng.permutation(xj_res)
        s_p = lm.solve_ls(Xp, y)
        ep = y - Xp @ s_p["coef"]
        s2_p = float(ep @ ep) / max(df, 1)
        se_j = float(np.sqrt(max(s2_p * s_p["XtX_inv"][j, j], 1e-300)))
        count += abs(float(s_p["coef"][j]) / se_j) >= t0
    return {"t": t0, "p": (count + 1) / (n_perm + 1)}


def bootstrap_prediction(X, y, X_new, n_boot: int, rng, level: float = 0.95) -> dict:
    """Prediction intervals by residual bootstrap: refit on y*, add a resampled residual to the prediction."""
    X, y, Xn = np.asarray(X, float), np.asarray(y, float), np.atleast_2d(np.asarray(X_new, float))
    r0 = lm.fit(X, y)
    Q0, R0 = np.linalg.qr(X)
    e = _rescaled_residuals(r0)
    e = e - e.mean()
    n = len(y)
    preds = np.empty((n_boot, len(Xn)))
    for b in range(n_boot):
        yb = r0["fitted"] + rng.choice(e, n)
        cb = np.linalg.solve(R0, Q0.T @ yb)
        preds[b] = Xn @ cb + rng.choice(e, len(Xn))
    a = (1.0 - level) / 2.0
    return {"mean": Xn @ r0["coef"], "pi": np.quantile(preds, [a, 1.0 - a], axis=0).T}
