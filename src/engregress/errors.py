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
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r["coef"] / se
    df = r["df_resid"]
    q = float(norm_ppf(0.5 + level / 2)) if normal else float(t_ppf(0.5 + level / 2, df))
    p = 2.0 * np.asarray(t_sf(np.abs(t), df), float)
    return {"vcov": vcov, "se": se, "t": t, "p": p, "ci": np.column_stack([r["coef"] - q * se, r["coef"] + q * se])}


def hc(r: dict, kind: str = "HC3", level: float = 0.95) -> dict:
    """Heteroscedasticity-consistent sandwich covariance (X'W X)^-1 X'W diag(w_i e_i^2) W X (X'W X)^-1 with
    HC0: w = 1; HC1: n/(n-p); HC2: 1/(1-h); HC3: 1/(1-h)^2 (the usual recommendation for small n)."""
    if kind not in ("HC0", "HC1", "HC2", "HC3"):
        raise ValueError(f"Unknown HC kind {kind!r}; expected 'HC0', 'HC1', 'HC2', or 'HC3'")
    Xw = r.get("X_whitened", r["X"])
    ew = r.get("resid_weighted", r["resid"])
    h, n, p = r["hat"], r["n"], r["n_params"]
    omh = 1.0 - h
    valid = omh > 1e-15
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "HC0":
            w = np.ones(n)
        elif kind == "HC1":
            w = np.full(n, n / (n - p))
        elif kind == "HC2":
            w = np.where(valid, 1.0 / omh, np.nan)
        else:
            w = np.where(valid, 1.0 / (omh**2), np.nan)
    B = r["XtX_inv"]
    meat = Xw.T @ (Xw * (w * ew**2)[:, None])
    return _inference(r, B @ meat @ B, level) | {"kind": kind}


def hac(r: dict, lags: int | None = None, level: float = 0.95) -> dict:
    """Newey-West HAC covariance with Bartlett kernel weights 1 - l/(L+1); default L = floor(4 (n/100)^(2/9))."""
    Xw = r.get("X_whitened", r["X"])
    ew = r.get("resid_weighted", r["resid"])
    n = r["n"]
    L = int(math.floor(4 * (n / 100) ** (2 / 9))) if lags is None else int(lags)
    if L < 0:
        raise ValueError("lags must be non-negative")
    U = Xw * ew[:, None]
    S = U.T @ U
    for lag in range(1, min(L + 1, n)):
        w = 1.0 - lag / (L + 1.0)
        G = U[lag:].T @ U[:-lag]
        S += w * (G + G.T)
    B = r["XtX_inv"]
    return _inference(r, B @ S @ B, level) | {"lags": L}


def acf(resid, max_lag: int = 20) -> np.ndarray:
    """Sample autocorrelation of residuals at lags 0..max_lag."""
    e = np.asarray(resid, float) - np.mean(resid)
    n = len(e)
    max_lag = min(max_lag, n - 1)
    g = np.array([np.dot(e[: n - k], e[k:]) / n for k in range(max_lag + 1)])
    return g / g[0] if g[0] > 0 else np.r_[1.0, np.zeros(max_lag)]


def gls(X, y, Sigma, names=None, level: float = 0.95) -> dict:
    """Generalised least squares for Cov(e) = sigma^2 Sigma: whiten by the Cholesky factor L of Sigma.

    Preserves centred GLS R-squared against the GLS intercept-only projection L^-1 1 and includes the
    exact Cholesky Jacobian -sum(log(diag(L))) in loglik/aic/bic (matching ``statsmodels.GLS``).
    """
    X_arr = np.asarray(X, float)
    y_arr = np.asarray(y, float)
    L = np.linalg.cholesky(np.asarray(Sigma, float))
    Xt = np.linalg.solve(L, X_arr)
    yt = np.linalg.solve(L, y_arr)
    const_w = np.linalg.solve(L, np.ones(len(y_arr))) if lm._has_constant_column(X_arr) else None
    log_jac = -float(np.sum(np.log(np.diag(L))))
    return lm._fit_whitened(X_arr, y_arr, Xt, yt, const_white=const_w, log_jacobian=log_jac, names=names, level=level)


def ar1_covariance(n: int, rho: float) -> np.ndarray:
    """Correlation matrix rho^|i-j| of AR(1) errors (use ``ar1_covariance_times`` for irregularly spaced times)."""
    if not -1.0 < rho < 1.0:
        raise ValueError("stationary AR(1) correlation requires |rho| < 1")
    i = np.arange(n)
    return rho ** np.abs(i[:, None] - i[None, :])


def ar1_covariance_times(times, rho: float) -> np.ndarray:
    """Correlation matrix rho^|t_i - t_j| for AR(1) errors observed at integer or irregular timestamps ``times``."""
    if not -1.0 < rho < 1.0:
        raise ValueError("stationary AR(1) correlation requires |rho| < 1")
    t = np.asarray(times, float)
    if rho < 0 and not np.all(np.equal(np.mod(t, 1), 0)):
        raise ValueError("negative rho requires integer timestamps")
    return np.sign(rho) ** np.abs(t[:, None] - t[None, :]) * (abs(rho) ** np.abs(t[:, None] - t[None, :]))


def cochrane_orcutt(
    X,
    y,
    names=None,
    max_iter: int = 50,
    tol: float = 1e-8,
    prais_winsten: bool = False,
    times=None,
) -> dict:
    """Iterated Cochrane-Orcutt / Prais-Winsten for AR(1) errors: estimate rho from adjacent residuals,
    quasi-difference (y_t - rho y_{t-1}, X_t - rho X_{t-1}), refit, repeat.

    When ``times`` is supplied (e.g. calendar day indices with missing-outage gaps), rho and quasi-differences
    are formed strictly over genuinely adjacent pairs ``times[t] - times[t-1] == 1`` (or full exact AR(1) GLS
    when ``prais_winsten=True`` and gaps exist).
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    t_arr = None if times is None else np.asarray(times, float)
    adj = np.ones(len(y) - 1, dtype=bool) if t_arr is None else np.isclose(np.diff(t_arr), 1.0)
    if not np.any(adj):
        raise ValueError("No adjacent lag-1 observations available to estimate rho")
    r_cur = lm.fit(X, y, names)
    rho = 0.0
    has_c = lm._has_constant_column(X)
    for it in range(max_iter):
        e = y - X @ r_cur["coef"]
        e_curr, e_prev = e[1:][adj], e[:-1][adj]
        denom = float(e_prev @ e_prev)
        rho_new = float(np.clip(e_curr @ e_prev / denom, -0.9999, 0.9999)) if denom > 0 else 0.0
        if prais_winsten and t_arr is not None and not np.all(adj):
            r_cur = gls(X, y, ar1_covariance_times(t_arr, rho_new), names=names)
        elif prais_winsten:
            s = math.sqrt(1.0 - rho_new**2)
            Xt = np.vstack([s * X[:1], X[1:] - rho_new * X[:-1]])
            yt = np.r_[s * y[0], y[1:] - rho_new * y[:-1]]
            cw = np.r_[s, np.full(len(y) - 1, 1.0 - rho_new)] if has_c else None
            lj = 0.5 * math.log(1.0 - rho_new**2)
            r_cur = lm._fit_whitened(X, y, Xt, yt, const_white=cw, log_jacobian=lj, names=names)
        else:
            Xt = X[1:][adj] - rho_new * X[:-1][adj]
            yt = y[1:][adj] - rho_new * y[:-1][adj]
            r_sub = lm.fit(Xt, yt, names)
            r_sub["fitted"] = X @ r_sub["coef"]
            r_sub["resid"] = y - r_sub["fitted"]
            r_cur = r_sub
        if abs(rho_new - rho) < tol:
            rho = rho_new
            break
        rho = rho_new
    r_cur["rho"] = rho
    r_cur["iterations"] = it + 1
    r_cur["fitted"] = X @ r_cur["coef"]
    r_cur["resid"] = y - r_cur["fitted"]
    return r_cur


def feasible_wls(X, y, Z=None, names=None, level: float = 0.95) -> dict:
    """Feasible WLS: model log(e^2) on Z (default: X) by OLS, take weights 1/exp(fitted) and refit by WLS
    (Harvey's multiplicative heteroscedasticity)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    r0 = lm.fit(X, y)
    Z = X if Z is None else np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z[:, None]
    if not lm._has_constant_column(Z):
        Z = lm.add_constant(Z)
    aux = lm.fit(Z, np.log(np.maximum(r0["resid"] ** 2, 1e-12)))
    w = np.exp(-np.clip(aux["fitted"], -40.0, 40.0))
    r = lm.wls(X, y, w, names, level)
    r["variance_model"] = aux["coef"]
    return r
