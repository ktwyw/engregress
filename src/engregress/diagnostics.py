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
from .special import chi2_sf, norm_ppf


def residuals(r: dict) -> dict:
    """Raw, standardised (e / (s sqrt(1-h))), internally and externally studentised residuals, and the
    leave-one-out (PRESS) residuals e / (1 - h)."""
    e, h, s, n, p = r.get("resid_weighted", r["resid"]), r["hat"], r["sigma"], r["n"], r["n_params"]
    with np.errstate(divide="ignore", invalid="ignore"):  # a point with h = 1 has undefined studentised residuals
        std = e / (s * np.sqrt(1 - h))
        s_i2 = np.where(1 - h > 0, np.maximum(((n - p) * s**2 - e**2 / (1 - h)) / (n - p - 1), 0.0), np.nan)
        sigma_i = np.sqrt(s_i2)
        ext = e / (sigma_i * np.sqrt(1 - h))
    return {
        "raw": e,
        "standardized": std,
        "studentized": std,
        "studentized_external": ext,
        "press": e / (1 - h),
        "sigma_i": sigma_i,
    }


def influence(r: dict) -> dict:
    """Leverage with the 2p/n rule, Cook's distance (4/n rule), DFFITS (2 sqrt(p/n) rule) and DFBETAS."""
    e, h, n, p = r.get("resid_weighted", r["resid"]), r["hat"], r["n"], r["n_params"]
    res = residuals(r)
    with np.errstate(divide="ignore", invalid="ignore"):
        cooks = res["standardized"] ** 2 * h / (p * (1 - h))
        dffits = res["studentized_external"] * np.sqrt(h / (1 - h))
    # DFBETAS_ij = (X'X)^-1 x_i e_i / ((1 - h_i) s_(i) sqrt((X'X)^-1_jj))
    XtXi = r["XtX_inv"]
    X = r["X"]
    with np.errstate(divide="ignore", invalid="ignore"):
        db = (X @ XtXi) * (e / (1 - h))[:, None]
        dfbetas = db / (res["sigma_i"][:, None] * np.sqrt(np.diag(XtXi))[None, :])
    return {
        "hat": h,
        "high_leverage": h > 2 * p / n,
        "cooks_d": cooks,
        "influential": cooks > 4 / n,
        "dffits": dffits,
        "dffits_flag": np.abs(dffits) > 2 * math.sqrt(p / n),
        "dfbetas": dfbetas,
        "dfbetas_flag": np.abs(dfbetas) > 2 / math.sqrt(n),
    }


def press(r: dict) -> dict:
    """PRESS = sum of squared leave-one-out residuals, and predicted R-squared 1 - PRESS/TSS."""
    e = r.get("resid_weighted", r["resid"])
    pr = float(np.sum((e / (1 - r["hat"])) ** 2))
    return {"press": pr, "pred_r2": 1 - pr / r["tss"]}


def vif(X) -> np.ndarray:
    """Variance inflation factor 1/(1 - R_j^2) of each non-constant column regressed on the others."""
    X = np.asarray(X, float)
    const = [j for j in range(X.shape[1]) if np.allclose(X[:, j], X[0, j]) and X[0, j] != 0]
    out = np.full(X.shape[1], math.nan)
    for j in range(X.shape[1]):
        if j in const:
            continue
        others = [k for k in range(X.shape[1]) if k != j]
        rj = lm.fit(X[:, others], X[:, j])
        out[j] = 1 / (1 - rj["r2"]) if rj["r2"] < 1 else math.inf
    return out


def condition_number(X, scale: bool = True) -> dict:
    """Condition number of X (columns scaled to unit length when scale=True, as Belsley recommends), with the
    singular values; above 30 signals harmful collinearity."""
    X = np.asarray(X, float)
    Xs = X / np.linalg.norm(X, axis=0) if scale else X
    s = np.linalg.svd(Xs, compute_uv=False)
    return {"kappa": float(s[0] / s[-1]), "singular_values": s}


def added_variable(X, y, j: int) -> dict:
    """Partial-regression (added-variable) plot data for column j: residuals of y and of x_j on the other
    columns; the slope of their regression equals the coefficient b_j."""
    X = np.asarray(X, float)
    others = [k for k in range(X.shape[1]) if k != j]
    ey = lm.fit(X[:, others], np.asarray(y, float))["resid"]
    ex = lm.fit(X[:, others], X[:, j])["resid"]
    return {"x_resid": ex, "y_resid": ey, "slope": float(ex @ ey / (ex @ ex))}


def partial_residual(r: dict, j: int) -> np.ndarray:
    """Component-plus-residual e + b_j x_j, for judging the functional form of x_j."""
    return r["resid"] + r["coef"][j] * r["X"][:, j]


def qq(x) -> dict:
    """Normal Q-Q data: sorted values against normal quantiles of (i - 3/8)/(n + 1/4)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return {"theoretical": norm_ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25)), "sample": x}


# --------------------------------------------------------------------------------------------- tests


def breusch_pagan(r: dict, Z=None) -> dict:
    """Breusch-Pagan LM test (Koenker's studentised form): regress e^2 on Z (default: the model's X);
    LM = n R^2 ~ chi-square(k)."""
    Z = r["X"] if Z is None else np.asarray(Z, float)
    aux = lm.fit(Z, r["resid"] ** 2)
    k = Z.shape[1] - 1
    lmstat = r["n"] * aux["r2"]
    return {"LM": lmstat, "df": k, "p": float(chi2_sf(lmstat, k)), "F": aux["f"], "F_p": aux["f_p"]}


def white(r: dict) -> dict:
    """White's test: e^2 on the regressors, their squares and cross products."""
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
    return float(np.sum(np.diff(e) ** 2) / np.sum(e**2))


def breusch_godfrey(r: dict, lags: int = 1) -> dict:
    """Breusch-Godfrey LM test for autocorrelation up to `lags`: regress e_t on X and e_{t-1..t-lags}."""
    e = r["resid"]
    n = len(e)
    L = np.column_stack([np.r_[np.zeros(k), e[:-k]] for k in range(1, lags + 1)])
    aux = lm.fit(np.column_stack([r["X"], L]), e)
    lmstat = n * aux["r2"]
    return {"LM": lmstat, "df": lags, "p": float(chi2_sf(lmstat, lags))}


def jarque_bera(x) -> dict:
    """JB = n (S^2/6 + (K - 3)^2/24) ~ chi-square(2) under normality."""
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    m2, m3, m4 = np.mean(x**2), np.mean(x**3), np.mean(x**4)
    skew, kurt = m3 / m2**1.5, m4 / m2**2
    jb = n * (skew**2 / 6 + (kurt - 3) ** 2 / 24)
    return {"JB": jb, "skew": skew, "kurtosis": kurt, "p": float(chi2_sf(jb, 2))}


def reset(r: dict, powers=(2, 3)) -> dict:
    """Ramsey's RESET: add powers of the fitted values and F-test them (misspecified functional form)."""
    yh = r["fitted"]
    Xa = np.column_stack([r["X"]] + [yh**k for k in powers])
    full = lm.fit(Xa, r["y"])
    return lm.nested_f(r, full)


def shapiro_francia(x) -> dict:
    """Shapiro-Francia W' (squared correlation of the Q-Q plot) with Royston's normal approximation
    for 5 <= n <= 5000; a simpler relative of Shapiro-Wilk."""
    q = qq(x)
    n = len(q["sample"])
    w = float(np.corrcoef(q["theoretical"], q["sample"])[0, 1] ** 2)
    u, v = math.log(n), math.log(math.log(n))
    mu = -1.2725 + 1.0521 * (v - u)
    sd = 1.0308 - 0.26758 * (v + 2 / u)
    z = (math.log(1 - w) - mu) / sd
    from .special import norm_cdf

    return {"W": w, "z": z, "p": float(1 - norm_cdf(z))}
