"""Non-spherical errors: heteroscedasticity- and autocorrelation-robust covariance, weighted and generalised
least squares, and feasible procedures that estimate the error structure from the residuals.

Sandwich covariances HC0-HC3 (White 1980; MacKinnon and White 1985), Newey-West HAC with Bartlett weights,
feasible WLS from a variance model fitted to the squared residuals, GLS for a known covariance, the AR(1)
error model (Cochrane-Orcutt and Prais-Winsten), and the autocorrelation of residuals.

>>> import numpy as np
>>> from engregress import linear as lm, errors as er
>>> r = lm.fit(lm.design(np.arange(30.0)), np.arange(30.0) + np.sin(np.arange(30.0)))
>>> bool(er.hc(r, "HC1")["se"][1] > 0)
True
"""

from __future__ import annotations

import math

import numpy as np

from . import linear as lm
from .special import norm_ppf, t_ppf, t_sf


def _inference(r: dict, vcov: np.ndarray, level: float, normal: bool = False) -> dict:
    se = np.sqrt(np.diag(vcov))
    t = r["coef"] / se
    df = r["df_resid"]
    q = norm_ppf(0.5 + level / 2) if normal else t_ppf(0.5 + level / 2, df)
    p = 2 * t_sf(np.abs(t), df)
    return {"vcov": vcov, "se": se, "t": t, "p": p, "ci": np.column_stack([r["coef"] - q * se, r["coef"] + q * se])}


def hc(r: dict, kind: str = "HC3", level: float = 0.95) -> dict:
    """Heteroscedasticity-consistent covariance (X'X)^-1 X' diag(w_i e_i^2) X (X'X)^-1 with
    HC0: w = 1; HC1: n/(n-p); HC2: 1/(1-h); HC3: 1/(1-h)^2 (the usual recommendation for small n)."""
    X, e, h, n, p = r["X"], r["resid"], r["hat"], r["n"], r["n_params"]
    w = {"HC0": np.ones(n), "HC1": np.full(n, n / (n - p)), "HC2": 1 / (1 - h), "HC3": 1 / (1 - h) ** 2}[kind]
    B = r["XtX_inv"]
    meat = X.T @ (X * (w * e**2)[:, None])
    return _inference(r, B @ meat @ B, level) | {"kind": kind}


def hac(r: dict, lags: int | None = None, level: float = 0.95) -> dict:
    """Newey-West HAC covariance with Bartlett kernel weights 1 - l/(L+1); default L = floor(4 (n/100)^(2/9))."""
    X, e, n = r["X"], r["resid"], r["n"]
    L = int(math.floor(4 * (n / 100) ** (2 / 9))) if lags is None else lags
    U = X * e[:, None]
    S = U.T @ U
    for lag in range(1, L + 1):
        w = 1 - lag / (L + 1)
        G = U[lag:].T @ U[:-lag]
        S += w * (G + G.T)
    B = r["XtX_inv"]
    return _inference(r, B @ S @ B, level) | {"lags": L}


def acf(resid, max_lag: int = 20) -> np.ndarray:
    """Sample autocorrelation of residuals at lags 0..max_lag."""
    e = np.asarray(resid, float) - np.mean(resid)
    n = len(e)
    g = np.array([np.dot(e[: n - k], e[k:]) / n for k in range(max_lag + 1)])
    return g / g[0]


def gls(X, y, Sigma, names=None, level: float = 0.95) -> dict:
    """Generalised least squares for Cov(e) = sigma^2 Sigma: transform by the inverse Cholesky factor."""
    L = np.linalg.cholesky(np.asarray(Sigma, float))
    Xt = np.linalg.solve(L, np.asarray(X, float))
    yt = np.linalg.solve(L, np.asarray(y, float))
    r = lm.fit(Xt, yt, names, level)
    r["fitted"] = np.asarray(X, float) @ r["coef"]
    r["resid"] = np.asarray(y, float) - r["fitted"]
    return r


def ar1_covariance(n: int, rho: float) -> np.ndarray:
    """Correlation matrix rho^|i-j| of AR(1) errors."""
    i = np.arange(n)
    return rho ** np.abs(i[:, None] - i[None, :])


def cochrane_orcutt(X, y, names=None, max_iter: int = 50, tol: float = 1e-8, prais_winsten: bool = False) -> dict:
    """Iterated Cochrane-Orcutt for AR(1) errors: estimate rho from the residuals, quasi-difference
    (y_t - rho y_{t-1}, X_t - rho X_{t-1}), refit, repeat. Prais-Winsten keeps the first observation scaled by
    sqrt(1 - rho^2). Returns the final fit on the transformed data (coefficients are on the original scale)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    r = lm.fit(X, y, names)
    rho = 0.0
    for it in range(max_iter):
        e = r["resid"]
        rho_new = float(e[1:] @ e[:-1] / (e[:-1] @ e[:-1]))
        Xt, yt = X[1:] - rho_new * X[:-1], y[1:] - rho_new * y[:-1]
        if prais_winsten:
            s = math.sqrt(1 - rho_new**2)
            Xt, yt = np.vstack([s * X[:1], Xt]), np.r_[s * y[0], yt]
        r = lm.fit(Xt, yt, names)
        r["resid"] = y - X @ r["coef"]  # original-scale residuals for the next rho
        if abs(rho_new - rho) < tol:
            rho = rho_new
            break
        rho = rho_new
    r["rho"] = rho
    r["iterations"] = it + 1
    r["fitted"] = X @ r["coef"]
    r["resid"] = y - r["fitted"]
    return r


def feasible_wls(X, y, Z=None, names=None, level: float = 0.95) -> dict:
    """Feasible WLS: model log(e^2) on Z (default: X) by OLS, take weights 1/exp(fitted) and refit by WLS
    (Harvey's multiplicative heteroscedasticity)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    r0 = lm.fit(X, y)
    Z = X if Z is None else np.asarray(Z, float)
    aux = lm.fit(Z, np.log(np.maximum(r0["resid"] ** 2, 1e-12)))
    w = np.exp(-aux["fitted"])
    r = lm.wls(X, y, w, names, level)
    r["variance_model"] = aux["coef"]
    return r
