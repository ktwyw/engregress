"""Linear mixed models with one grouping factor: random intercepts, and random intercepts plus slopes,
fitted by maximum likelihood or REML with the marginal likelihood evaluated group by group.

The model is y_i = X_i b + Z_i u_i + e_i within group i, u_i ~ N(0, G), e_i ~ N(0, s^2 I). Profiling b out
of the (RE)ML criterion leaves a few variance parameters, which Nelder-Mead handles. Also: BLUPs of the
random effects, the intraclass correlation, a likelihood-ratio test for the random effect, and a
shrinkage comparison with per-group OLS.

>>> import numpy as np
>>> from engregress import mixed as mm
>>> g = np.random.default_rng(0); grp = np.repeat(np.arange(10), 6); u = g.normal(0, 2, 10)[grp]
>>> y = 5 + u + g.normal(size=60)
>>> r = mm.fit(np.ones((60, 1)), y, grp)
>>> bool(1.0 < r["sd_group"] < 3.5)
True
"""

from __future__ import annotations

import math

import numpy as np

from .nonlinear import nelder_mead
from .special import chi2_sf, norm_ppf


def _groups(groups):
    g = np.asarray(groups)
    levels, idx = np.unique(g, return_inverse=True)
    return levels, [np.flatnonzero(idx == k) for k in range(len(levels))]


def _profile_loglik(theta, X, y, Z, blocks, reml):
    """theta: log sd of random effects (and atanh of the correlation if two). Returns -2 * profile (RE)LL."""
    q = Z.shape[1]
    if q == 1:
        G = np.array([[math.exp(2 * theta[0])]])
    else:
        s1, s2, rho = math.exp(theta[0]), math.exp(theta[1]), math.tanh(theta[2])
        G = np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]])
    n, p = X.shape
    # relative covariance (sigma^2 factored out): V_i = I + Z_i G_rel Z_i' is used with sigma^2 profiled
    XtVX = np.zeros((p, p))
    XtVy = np.zeros(p)
    ytVy = 0.0
    logdet = 0.0
    for b in blocks:
        Xi, yi, Zi = X[b], y[b], Z[b]
        Vi = np.eye(len(b)) + Zi @ G @ Zi.T
        L = np.linalg.cholesky(Vi)
        Xs = np.linalg.solve(L, Xi)
        ys = np.linalg.solve(L, yi)
        XtVX += Xs.T @ Xs
        XtVy += Xs.T @ ys
        ytVy += ys @ ys
        logdet += 2 * np.sum(np.log(np.diag(L)))
    beta = np.linalg.solve(XtVX, XtVy)
    rss = ytVy - XtVy @ beta
    if reml:
        s2 = rss / (n - p)
        val = logdet + (n - p) * math.log(s2) + (n - p) + np.linalg.slogdet(XtVX)[1]
    else:
        s2 = rss / n
        val = logdet + n * math.log(s2) + n
    return val, beta, s2, XtVX


def fit(X, y, groups, Z=None, reml: bool = True, names=None, level: float = 0.95) -> dict:
    """Fit by (RE)ML. Z: columns of the random-effects design per observation (default: intercept only;
    pass np.column_stack([ones, x]) for random intercepts and slopes). Variance parameters are
    parametrised on the log / atanh scale and optimised by Nelder-Mead."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    Z = np.ones((len(y), 1)) if Z is None else np.asarray(Z, float)
    levels, blocks = _groups(groups)
    q = Z.shape[1]
    theta0 = np.zeros(1 if q == 1 else 3)
    obj = lambda th: _profile_loglik(th, X, y, Z, blocks, reml)[0]  # noqa: E731
    best = None
    for start in ([0.0] * len(theta0), [-1.0] * len(theta0), [1.0] * len(theta0)):
        res = nelder_mead(obj, np.array(start, float), tol=1e-12, step=0.5)
        if best is None or res["fun"] < best["fun"]:
            best = res
    th = best["x"]
    val, beta, s2, XtVX = _profile_loglik(th, X, y, Z, blocks, reml)
    n, p = X.shape
    vcov = s2 * np.linalg.inv(XtVX)
    se = np.sqrt(np.diag(vcov))
    qz = norm_ppf(0.5 + level / 2)
    if q == 1:
        G = np.array([[math.exp(2 * th[0])]]) * s2
    else:
        s1, sb, rho = math.exp(th[0]), math.exp(th[1]), math.tanh(th[2])
        G = np.array([[s1 * s1, rho * s1 * sb], [rho * s1 * sb, sb * sb]]) * s2
    # BLUPs: u_i = G Z_i' V_i^-1 (y_i - X_i b)
    Grel = G / s2
    blups = np.zeros((len(levels), q))
    for k, b in enumerate(blocks):
        Vi = np.eye(len(b)) + Z[b] @ Grel @ Z[b].T
        blups[k] = Grel @ Z[b].T @ np.linalg.solve(Vi, y[b] - X[b] @ beta)
    const = n * math.log(2 * math.pi) if not reml else (n - p) * math.log(2 * math.pi)
    ll = -0.5 * (val + const)
    fitted = (
        X @ beta
        + np.array([Z[i] @ blups[k] for k, b in enumerate(blocks) for i in b])[np.argsort(np.concatenate(blocks))]
    )
    return {
        "coef": beta,
        "se": se,
        "z": beta / se,
        "ci": np.column_stack([beta - qz * se, beta + qz * se]),
        "vcov": vcov,
        "sigma": math.sqrt(s2),
        "sigma2": s2,
        "G": G,
        "sd_group": float(math.sqrt(G[0, 0])),
        "sd_slope": float(math.sqrt(G[1, 1])) if q > 1 else None,
        "corr": float(G[0, 1] / math.sqrt(G[0, 0] * G[1, 1])) if q > 1 else None,
        "icc": float(G[0, 0] / (G[0, 0] + s2)),
        "blups": blups,
        "levels": levels,
        "loglik": ll,
        "reml": reml,
        "theta": th,
        "fitted": fitted,
        "resid": y - fitted,
        "n": n,
        "n_groups": len(levels),
        "names": list(names) if names else [f"x{j}" for j in range(p)],
        "X": X,
        "y": y,
        "groups": np.asarray(groups),
        "Z": Z,
    }


def lr_test_random_effect(X, y, groups) -> dict:
    """Test sd_group = 0 by ML likelihood ratio against OLS; the null is on the boundary, so the p-value
    uses the 50:50 mixture of chi-square(0) and chi-square(1) (halve the chi-square(1) tail)."""
    from . import linear as lm

    full = fit(X, y, groups, reml=False)
    ols = lm.fit(X, y)
    stat = 2 * (full["loglik"] - ols["loglik"])
    return {"LR": stat, "p": float(0.5 * chi2_sf(stat, 1)), "sd_group": full["sd_group"]}


def group_ols(X, y, groups) -> dict:
    """Per-group OLS estimates, for comparison with the shrunken BLUPs."""
    from . import linear as lm

    levels, blocks = _groups(groups)
    coefs = np.array(
        [lm.fit(X[b], y[b])["coef"] if len(b) > X.shape[1] else np.full(X.shape[1], np.nan) for b in blocks]
    )
    return {"levels": levels, "coef": coefs, "sizes": np.array([len(b) for b in blocks])}


def predict(r: dict, X_new, groups_new=None, Z_new=None) -> np.ndarray:
    """Population prediction X b, plus the BLUP contribution for known groups (unknown groups get 0)."""
    Xn = np.atleast_2d(np.asarray(X_new, float))
    out = Xn @ r["coef"]
    if groups_new is not None:
        Zn = np.ones((len(Xn), 1)) if Z_new is None else np.asarray(Z_new, float)
        lookup = {lv: k for k, lv in enumerate(r["levels"])}
        for i, gval in enumerate(np.asarray(groups_new)):
            if gval in lookup:
                out[i] += Zn[i] @ r["blups"][lookup[gval]]
    return out
