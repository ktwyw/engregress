"""Robust and quantile regression.

M-estimation by iteratively reweighted least squares with the Huber and Tukey biweight psi functions
(scale by the MAD, standard errors by the Huber-White sandwich as in statsmodels' RLM), least absolute
deviations and quantile regression by IRLS (a smoothed interior approximation; exact enough for teaching),
the Theil-Sen slope for simple regression, and the breakdown point as a concept made numerical.

>>> import numpy as np
>>> from engregress import linear as lm, robust as rb
>>> x = np.arange(20.0); y = 2 * x + np.r_[np.zeros(18), 50.0, -60.0]
>>> bool(abs(rb.m_estimate(lm.design(x), y)["coef"][1] - 2) < 0.05)
True
"""

from __future__ import annotations

import numpy as np

from . import linear as lm
from .special import norm_ppf


def huber_weights(u, c: float = 1.345) -> np.ndarray:
    u = np.asarray(u, float)
    return np.where(np.abs(u) <= c, 1.0, c / np.maximum(np.abs(u), 1e-300))


def tukey_weights(u, c: float = 4.685) -> np.ndarray:
    u = np.asarray(u, float)
    return np.where(np.abs(u) <= c, (1 - (u / c) ** 2) ** 2, 0.0)


def _psi_derivative(u, kind, c):
    u = np.asarray(u, float)
    if kind == "huber":
        return (np.abs(u) <= c).astype(float)
    return np.where(np.abs(u) <= c, (1 - (u / c) ** 2) * (1 - 5 * (u / c) ** 2), 0.0)


def mad_scale(e) -> float:
    """Median absolute deviation scaled to the normal: MAD / 0.6745."""
    e = np.asarray(e, float)
    return float(np.median(np.abs(e - np.median(e))) / 0.6745)


def m_estimate(
    X,
    y,
    kind: str = "huber",
    c: float | None = None,
    max_iter: int = 200,
    tol: float = 1e-9,
    names=None,
    level: float = 0.95,
) -> dict:
    """M-estimator by IRLS: start from OLS (Huber) or from the Huber fit (Tukey), scale by the MAD of the
    residuals (fixed at each iteration from the current residuals), weights from psi(u)/u. Standard errors:
    the sandwich sigma^2 [sum psi'] ^-1 ... as in statsmodels RLM (cov H1)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    c = c if c is not None else (1.345 if kind == "huber" else 4.685)
    wfun = huber_weights if kind == "huber" else tukey_weights
    b = lm.fit(X, y)["coef"] if kind == "huber" else m_estimate(X, y, "huber")["coef"]
    for it in range(max_iter):
        e = y - X @ b
        s = mad_scale(e)
        w = wfun(e / s, c)
        r = lm.wls(X, y, np.maximum(w, 1e-12))
        if np.max(np.abs(r["coef"] - b)) < tol * (1 + np.max(np.abs(b))):
            b = r["coef"]
            break
        b = r["coef"]
    e = y - X @ b
    s = mad_scale(e)
    u = e / s
    n, p = X.shape
    psi = u * wfun(u, c)
    k_corr = 1 + p / n * np.var(_psi_derivative(u, kind, c)) / np.mean(_psi_derivative(u, kind, c)) ** 2
    m = np.mean(_psi_derivative(u, kind, c))
    vcov = k_corr**2 * s**2 * np.mean(psi**2) / m**2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(vcov))
    q = norm_ppf(0.5 + level / 2)
    return {
        "coef": b,
        "se": se,
        "t": b / se,
        "ci": np.column_stack([b - q * se, b + q * se]),
        "vcov": vcov,
        "weights": wfun(u, c),
        "resid": e,
        "scale": s,
        "iterations": it + 1,
        "kind": kind,
        "names": list(names) if names else [f"x{j}" for j in range(p)],
    }


def quantile(X, y, tau: float = 0.5, max_iter: int = 500, tol: float = 1e-10, eps: float = 1e-8) -> dict:
    """Quantile regression by IRLS on the check loss: weights w_i = (tau if e_i > 0 else 1 - tau) / max(|e_i|, eps).
    tau = 0.5 is least absolute deviations. Converges to the LP solution for small eps."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    b = lm.fit(X, y)["coef"]
    for it in range(max_iter):
        e = y - X @ b
        w = np.where(e > 0, tau, 1 - tau) / np.maximum(np.abs(e), eps)
        b_new = lm.wls(X, y, w)["coef"]
        if np.max(np.abs(b_new - b)) < tol * (1 + np.max(np.abs(b))):
            b = b_new
            break
        b = b_new
    e = y - X @ b
    loss = float(np.sum(np.where(e > 0, tau * e, (tau - 1) * e)))
    return {"coef": b, "resid": e, "tau": tau, "loss": loss, "iterations": it + 1}


def lad(X, y, **kw) -> dict:
    return quantile(X, y, 0.5, **kw)


def theil_sen(x, y) -> dict:
    """Median of pairwise slopes, intercept as the median of y - slope x; breakdown point about 29 %."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    ok = dx != 0
    slope = float(np.median((y[j] - y[i])[ok] / dx[ok]))
    return {"slope": slope, "intercept": float(np.median(y - slope * x))}


def breakdown_demo(X, y, estimator, contaminate, fractions, rng) -> np.ndarray:
    """Coefficient drift as a growing fraction of observations is replaced by `contaminate(y_sub, rng)`."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    out = []
    for f in fractions:
        yc = y.copy()
        idx = rng.choice(len(y), int(round(f * len(y))), replace=False)
        yc[idx] = contaminate(yc[idx], rng)
        out.append(estimator(X, yc))
    return np.array(out)
