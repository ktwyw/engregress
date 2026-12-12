"""Regression diagnostics: residuals, leverage, influence, collinearity and specification tests.

Residual types (raw, standardised, studentised internally and externally, PRESS), the hat matrix and its
rules of thumb, Cook's distance, DFFITS and DFBETAS, variance inflation factors and the condition number of
the scaled design, added-variable (partial regression) and partial-residual (component-plus-residual) data,
normal Q-Q data, and the tests: Breusch-Pagan and White for heteroscedasticity, Durbin-Watson and the
Breusch-Godfrey LM test for autocorrelation, Jarque-Bera for normality, Ramsey's RESET for functional form,
and the PRESS statistic and predicted R-squared.

>>> import numpy as np
>>> from engregress import linear as lm, diagnostics as dg
>>> x = np.arange(20.0); y = x + np.r_[np.zeros(19), 15.0]
>>> int(np.argmax(dg.influence(lm.fit(lm.design(x), y))["cooks_d"]))
19
"""

from __future__ import annotations

import math

import numpy as np

from . import linear as lm
from .special import chi2_sf, norm_cdf, norm_ppf


def residuals(r: dict) -> dict:
    """Raw, standardised (e / (s sqrt(1-h))), internally and externally studentised residuals, and the
    leave-one-out (PRESS) residuals e / (1 - h). Points with leverage h_ii = 1 yield NaN without warnings."""
    e = r.get("resid_weighted", r["resid"])
    h, s, n, p = r["hat"], r["sigma"], r["n"], r["n_params"]
    omh = 1.0 - h
    valid = omh > 1e-15
    with np.errstate(divide="ignore", invalid="ignore"):
        denom_std = np.where(valid, s * np.sqrt(np.maximum(omh, 0.0)), np.nan)
        std = np.where(valid & (s > 0.0), e / denom_std, np.nan)
        if n - p - 1 > 0:
            rss_drop = (n - p) * s**2 - np.where(valid, e**2 / omh, 0.0)
            s_i2 = np.where(valid, np.maximum(rss_drop / (n - p - 1), 0.0), np.nan)
        else:
            s_i2 = np.full(n, np.nan)
        sigma_i = np.sqrt(s_i2)
        ext = np.where(valid & (sigma_i > 0.0), e / (sigma_i * np.sqrt(np.maximum(omh, 0.0))), np.nan)
        press_res = np.where(valid, e / omh, np.nan)
    return {
        "raw": e,
        "standardized": std,
        "studentized": std,
        "studentized_external": ext,
        "press": press_res,
        "sigma_i": sigma_i,
    }


def influence(r: dict) -> dict:
    """Leverage with the 2p/n rule, Cook's distance (4/n rule), DFFITS (2 sqrt(p/n) rule) and DFBETAS."""
    e = r.get("resid_weighted", r["resid"])
    Xw = r.get("X_whitened", r["X"])
    h, n, p = r["hat"], r["n"], r["n_params"]
    omh = 1.0 - h
    valid = omh > 1e-15
    res = residuals(r)
    with np.errstate(divide="ignore", invalid="ignore"):
        cooks = np.where(valid, res["standardized"] ** 2 * h / (p * omh), np.nan)
        dffits = np.where(valid, res["studentized_external"] * np.sqrt(np.maximum(h, 0.0) / omh), np.nan)
        XtXi = r["XtX_inv"]
        press_res = np.where(valid, e / omh, np.nan)
        db = (Xw @ XtXi) * press_res[:, None]
        dfbetas = db / (res["sigma_i"][:, None] * np.sqrt(np.maximum(np.diag(XtXi), 0.0))[None, :])
    return {
        "hat": h,
        "high_leverage": h > 2 * p / n,
        "cooks_d": cooks,
        "influential": np.where(np.isnan(cooks), True, cooks > 4 / n),
        "dffits": dffits,
        "dffits_flag": np.where(np.isnan(dffits), True, np.abs(dffits) > 2 * math.sqrt(p / n)),
        "dfbetas": dfbetas,
        "dfbetas_flag": np.where(np.isnan(dfbetas), True, np.abs(dfbetas) > 2 / math.sqrt(n)),
    }


def press(r: dict) -> dict:
    """PRESS = sum of squared leave-one-out residuals, and predicted R-squared 1 - PRESS/TSS."""
    res_p = residuals(r)["press"]
    if np.any(np.isnan(res_p)):
        return {"press": math.inf, "pred_r2": -math.inf}
    pr = float(np.sum(res_p**2))
    return {"press": pr, "pred_r2": 1.0 - pr / r["tss"] if r["tss"] > 0 else math.nan}


def vif(X) -> np.ndarray:
    """Variance inflation factor 1/(1 - R_j^2) of each non-constant column regressed on the others (with an
    intercept included so R_j^2 is always centred even when X is passed without a constant column)."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    const = [j for j in range(X.shape[1]) if np.allclose(X[:, j], X[0, j]) and X[0, j] != 0]
    non_const = [j for j in range(X.shape[1]) if j not in const]
    out = np.full(X.shape[1], math.nan)
    if len(non_const) <= 1:
        for j in non_const:
            out[j] = 1.0
        return out
    for j in non_const:
        others_nc = [k for k in non_const if k != j]
        Xo = lm.add_constant(X[:, others_nc])
        try:
            rj = lm.fit(Xo, X[:, j])
            out[j] = 1.0 / (1.0 - rj["r2"]) if rj["r2"] < 1.0 else math.inf
        except np.linalg.LinAlgError:
            out[j] = math.inf
    return out


def condition_number(X, scale: bool = True) -> dict:
    """Condition number of X (columns scaled to unit length when scale=True, as Belsley recommends), with the
    singular values; above 30 signals harmful collinearity."""
    X = np.asarray(X, float)
    norms = np.linalg.norm(X, axis=0)
    Xs = (X / np.where(norms > 0, norms, 1.0)) if scale else X
    s = np.linalg.svd(Xs, compute_uv=False)
    kappa = float(s[0] / s[-1]) if s[-1] > 0 else math.inf
    return {"kappa": kappa, "singular_values": s}


def added_variable(X, y, j: int) -> dict:
    """Partial-regression (added-variable) plot data for column j: residuals of y and of x_j on the other
    columns; the slope of their regression equals the coefficient b_j."""
    X = np.asarray(X, float)
    others = [k for k in range(X.shape[1]) if k != j]
    if not others:
        ex = X[:, j]
        ey = np.asarray(y, float)
    else:
        ey = lm.fit(X[:, others], np.asarray(y, float))["resid"]
        ex = lm.fit(X[:, others], X[:, j])["resid"]
    return {"x_resid": ex, "y_resid": ey, "slope": float(ex @ ey / (ex @ ex))}


def partial_residual(r: dict, j: int) -> np.ndarray:
    """Component-plus-residual e + b_j x_j on the original response scale, for judging functional form."""
    return r["resid"] + r["coef"][j] * r["X"][:, j]


def qq(x) -> dict:
    """Normal Q-Q data: sorted values against normal quantiles of (i - 3/8)/(n + 1/4)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return {"theoretical": norm_ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25)), "sample": x}


# --------------------------------------------------------------------------------------------- tests


def breusch_pagan(r: dict, Z=None) -> dict:
    """Breusch-Pagan LM test (Koenker's studentised form): regress squared (whitened) residuals on Z
    (default: the model's X, ensuring an intercept is present); LM = n R^2 ~ chi-square(k)."""
    Z_arr = r["X"] if Z is None else np.asarray(Z, float)
    if Z_arr.ndim == 1:
        Z_arr = Z_arr[:, None]
    if not lm._has_constant_column(Z_arr):
        Z_arr = lm.add_constant(Z_arr)
    k = Z_arr.shape[1] - 1
    if k < 1:
        raise ValueError("Breusch-Pagan requires at least one non-constant auxiliary regressor in Z")
    e_use = r.get("resid_weighted", r["resid"])
    aux = lm.fit(Z_arr, e_use**2)
    lmstat = r["n"] * aux["r2"]
    return {"LM": lmstat, "df": k, "p": float(chi2_sf(lmstat, k)), "F": aux["f"], "F_p": aux["f_p"]}


def white(r: dict) -> dict:
    """White's test: squared (whitened) residuals on the regressors, their squares and cross products."""
    X = r["X"]
    const = [j for j in range(X.shape[1]) if np.allclose(X[:, j], X[0, j]) and X[0, j] != 0]
    cols = [j for j in range(X.shape[1]) if j not in const]
    Z = [np.ones(len(X))]
    for a in range(len(cols)):
        Z.append(X[:, cols[a]])
        for b in range(a, len(cols)):
            Z.append(X[:, cols[a]] * X[:, cols[b]])
    Z = np.column_stack(Z)
    Z = Z[:, [0] + [j for j in range(1, Z.shape[1]) if np.linalg.matrix_rank(Z[:, : j + 1]) == j + 1]]
    return breusch_pagan(r, Z)


def durbin_watson(resid) -> float:
    """DW = sum (e_t - e_{t-1})^2 / sum e_t^2, about 2(1 - rho_1)."""
    e = np.asarray(resid, float)
    denom = float(np.sum(e**2))
    return float(np.sum(np.diff(e) ** 2) / denom) if denom > 0 else math.nan


def breusch_godfrey(r: dict, lags: int = 1) -> dict:
    """Breusch-Godfrey LM test for autocorrelation up to `lags`: regress e_t on X and e_{t-1..t-lags}."""
    if lags < 1:
        raise ValueError("lags must be at least 1")
    e = r.get("resid_weighted", r["resid"])
    Xw = r.get("X_whitened", r["X"])
    n = len(e)
    L = np.column_stack([np.r_[np.zeros(k), e[:-k]] for k in range(1, lags + 1)])
    aux = lm.fit(np.column_stack([Xw, L]), e)
    lmstat = n * (1.0 - aux["rss"] / float(e @ e))
    return {"LM": lmstat, "df": lags, "p": float(chi2_sf(lmstat, lags))}


def jarque_bera(x) -> dict:
    """JB = n (S^2/6 + (K - 3)^2/24) ~ chi-square(2) under normality."""
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    m2, m3, m4 = float(np.mean(x**2)), float(np.mean(x**3)), float(np.mean(x**4))
    if m2 <= 0:
        return {"JB": 0.0, "skew": 0.0, "kurtosis": 3.0, "p": 1.0}
    skew, kurt = m3 / m2**1.5, m4 / m2**2
    jb = n * (skew**2 / 6.0 + (kurt - 3.0) ** 2 / 24.0)
    return {"JB": jb, "skew": skew, "kurtosis": kurt, "p": float(chi2_sf(jb, 2))}


def reset(r: dict, powers=(2, 3)) -> dict:
    """Ramsey's RESET: add powers of the fitted values and F-test them (misspecified functional form)."""
    yh = r["fitted"]
    Xa = np.column_stack([r["X"]] + [yh**k for k in powers])
    full = lm.wls(Xa, r["y"], r["weights"]) if "weights" in r else lm.fit(Xa, r["y"])
    return lm.nested_f(r, full)


def shapiro_francia(x) -> dict:
    """Shapiro-Francia W' (squared correlation of the Q-Q plot) with Royston's normal approximation
    for 5 <= n <= 5000; a simpler relative of Shapiro-Wilk."""
    q = qq(x)
    n = len(q["sample"])
    if n < 5:
        raise ValueError("Shapiro-Francia requires n >= 5")
    w = min(1.0 - 1e-15, float(np.corrcoef(q["theoretical"], q["sample"])[0, 1] ** 2))
    u, v = math.log(n), math.log(math.log(n))
    mu = -1.2725 + 1.0521 * (v - u)
    sd = 1.0308 - 0.26758 * (v + 2.0 / u)
    z = (math.log(1.0 - w) - mu) / sd
    return {"W": w, "z": z, "p": float(norm_cdf(-z))}
