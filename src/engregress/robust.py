"""Robust and quantile regression.

M-estimation by iteratively reweighted least squares with the Huber and Tukey biweight psi functions
(scale by the normal-consistent MAD, standard errors by Huber's finite-sample-corrected H1 covariance as in
statsmodels' RLM), scale-invariant least absolute deviations and quantile regression by continuation IRLS,
the Theil-Sen median-of-pairwise-slopes estimator, and breakdown-point demonstrations.

>>> import numpy as np
>>> from engregress import linear as lm, robust as rb
>>> x = np.arange(20.0); y = 2 * x + np.r_[np.zeros(18), 50.0, -60.0]
>>> bool(abs(rb.m_estimate(lm.design(x), y)["coef"][1] - 2) < 0.05)
True
"""

from __future__ import annotations

import numpy as np

from . import linear as lm
from .special import norm_cdf, norm_ppf

_NORM_Q75 = float(norm_ppf(0.75))


def huber_weights(u, c: float = 1.345) -> np.ndarray:
    u = np.asarray(u, float)
    return np.where(np.abs(u) <= c, 1.0, c / np.maximum(np.abs(u), 1e-300))


def tukey_weights(u, c: float = 4.685) -> np.ndarray:
    u = np.asarray(u, float)
    return np.where(np.abs(u) <= c, (1.0 - (u / c) ** 2) ** 2, 0.0)


def _psi_derivative(u, kind, c):
    u = np.asarray(u, float)
    if kind == "huber":
        return (np.abs(u) <= c).astype(float)
    return np.where(np.abs(u) <= c, (1.0 - (u / c) ** 2) * (1.0 - 5.0 * (u / c) ** 2), 0.0)


def mad_scale(e) -> float:
    """Median absolute deviation scaled to normal consistency: MAD / Phi^-1(0.75)."""
    e = np.asarray(e, float)
    return float(np.median(np.abs(e - np.median(e))) / _NORM_Q75)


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
    residuals, weights from psi(u)/u. Standard errors use Huber's H1 covariance with the (n - p) denominator
    (matching statsmodels RLM cov='H1' and reducing identically to OLS standard errors as c -> inf)."""
    if kind not in ("huber", "tukey"):
        raise ValueError(f"Unknown M-estimator kind {kind!r}; expected 'huber' or 'tukey'")
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    c_val = float(c) if c is not None else (1.345 if kind == "huber" else 4.685)
    if c_val <= 0.0:
        raise ValueError("tuning constant c must be strictly positive")
    wfun = huber_weights if kind == "huber" else tukey_weights
    s_ls = lm.solve_ls(X, y)
    b = s_ls["coef"] if kind == "huber" else m_estimate(X, y, "huber")["coef"]
    y_scale = max(float(np.std(y)), float(np.max(np.abs(y))), 1e-300)
    it = 0
    for it in range(max_iter):
        e = y - X @ b
        s = mad_scale(e)
        if s <= 1e-14 * y_scale:
            break
        w = wfun(e / s, c_val)
        r = lm.wls(X, y, np.maximum(w, 1e-12))
        if np.max(np.abs(r["coef"] - b)) < tol * (1.0 + np.max(np.abs(b))):
            b = r["coef"]
            break
        b = r["coef"]
    e = y - X @ b
    s = mad_scale(e)
    q = float(norm_ppf(0.5 + level / 2.0))
    if s <= 1e-14 * y_scale:
        se = np.zeros(p)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = np.where(b == 0.0, 0.0, np.sign(b) * np.inf)
            pv = np.where(b == 0.0, 1.0, 0.0)
        return {
            "coef": b,
            "fitted": X @ b,
            "se": se,
            "t": t_stat,
            "p": pv,
            "ci": np.column_stack([b, b]),
            "vcov": np.zeros((p, p)),
            "weights": np.ones(n),
            "resid": e,
            "scale": 0.0,
            "iterations": it + 1,
            "kind": kind,
            "names": list(names) if names else [f"x{j}" for j in range(p)],
        }
    u = e / s
    psi = u * wfun(u, c_val)
    psi_p = _psi_derivative(u, kind, c_val)
    m_bar = float(np.mean(psi_p))
    if abs(m_bar) <= 1e-12:
        m_bar = 1e-12
    k_corr = 1.0 + (p / n) * float(np.var(psi_p)) / (m_bar**2)
    sum_psi2_df = float(np.sum(psi**2)) / max(n - p, 1)
    vcov = (k_corr**2) * (s**2) * (sum_psi2_df / (m_bar**2)) * s_ls["XtX_inv"]
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    t_stat = b / se
    pv = 2.0 * np.asarray(norm_cdf(-np.abs(t_stat)), float)
    return {
        "coef": b,
        "fitted": X @ b,
        "se": se,
        "t": t_stat,
        "p": pv,
        "ci": np.column_stack([b - q * se, b + q * se]),
        "vcov": vcov,
        "weights": wfun(u, c_val),
        "resid": e,
        "scale": s,
        "iterations": it + 1,
        "kind": kind,
        "names": list(names) if names else [f"x{j}" for j in range(p)],
    }


def quantile(X, y, tau: float = 0.5, max_iter: int = 200, tol: float = 1e-11, eps: float = 1e-9) -> dict:
    """Scale-invariant quantile regression by Hunter & Lange (2000) continuation MM majorisation on the check loss:
    rho_tau(e) = 0.5 |e| + (tau - 0.5) e, solved via QR-based WLS on shifted pseudo-responses
    y_tilde = y + (2*tau - 1)*(eps_cur + |e|) with weights w_i = 0.5 / (eps_cur + |e_i|)."""
    if not 0.0 < tau < 1.0:
        raise ValueError("quantile tau must lie strictly in (0, 1)")
    X, y = np.asarray(X, float), np.asarray(y, float)
    y_scale = max(float(np.std(y)), float(np.max(np.abs(y))), 1e-300)
    if float(np.max(np.abs(y))) == 0.0:
        b = np.zeros(X.shape[1])
        return {
            "coef": b,
            "fitted": np.zeros_like(y),
            "resid": np.zeros_like(y),
            "tau": tau,
            "loss": 0.0,
            "iterations": 0,
        }
    b = lm.fit(X, y)["coef"]
    eps_end = max(eps, 1e-12) * y_scale
    eps_start = max(1e-1 * y_scale, eps_end)
    schedule = np.geomspace(eps_start, eps_end, 9) if eps_start > eps_end else np.array([eps_end])
    total_it = 0
    shift_factor = 2.0 * tau - 1.0
    for eps_cur in schedule:
        stage_tol = max(tol, 1e-3 * (eps_cur / y_scale))
        for _ in range(max_iter):
            total_it += 1
            e = y - X @ b
            denom = eps_cur + np.abs(e)
            w = 0.5 / denom
            y_pseudo = y + shift_factor * denom if shift_factor != 0.0 else y
            b_new = lm.wls(X, y_pseudo, w)["coef"]
            step_err = float(np.max(np.abs(b_new - b)))
            b = b_new
            if step_err < stage_tol * (y_scale + float(np.max(np.abs(b)))):
                break
    e = y - X @ b
    loss = float(np.sum(np.where(e > 0.0, tau * e, (tau - 1.0) * e)))
    return {"coef": b, "fitted": X @ b, "resid": e, "tau": tau, "loss": loss, "iterations": total_it}


def lad(X, y, **kw) -> dict:
    return quantile(X, y, 0.5, **kw)


def theil_sen(x, y) -> dict:
    """Median of pairwise slopes, intercept as the median of y - slope x; breakdown point about 29.3 %."""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Theil-Sen requires x and y of matching length >= 2")
    i, j = np.triu_indices(len(x), 1)
    dx = x[j] - x[i]
    ok = dx != 0.0
    if not np.any(ok):
        raise ValueError("Theil-Sen requires at least two distinct x values")
    slope = float(np.median((y[j] - y[i])[ok] / dx[ok]))
    return {"slope": slope, "intercept": float(np.median(y - slope * x))}


def breakdown_demo(X, y, estimator, contaminate, fractions, rng) -> np.ndarray:
    """Coefficient drift as a growing fraction of observations is replaced by `contaminate(y_sub, rng)`."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    out = []
    for f in fractions:
        yc = y.copy()
        k_cont = int(round(f * len(y)))
        if k_cont > 0:
            idx = rng.choice(len(y), k_cont, replace=False)
            yc[idx] = contaminate(yc[idx], rng)
        out.append(estimator(X, yc))
    return np.array(out)
