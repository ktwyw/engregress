"""Regression with many correlated predictors, as in spectroscopy: principal component analysis and
principal component regression, partial least squares (NIPALS, one response) with cross-validated choice
of the number of components, and Bayesian linear regression with a conjugate normal-inverse-gamma prior
(posterior, predictive distribution, and marginal likelihood for comparing models).

>>> import numpy as np
>>> from engregress import multivariate as mv
>>> g = np.random.default_rng(0); X = g.normal(size=(50, 6)); y = X[:, 0] - X[:, 1] + 0.1 * g.normal(size=50)
>>> r = mv.pls(X, y, 2)
>>> bool(np.corrcoef(r["fitted"], y)[0, 1] > 0.99)
True
"""

from __future__ import annotations

import math

import numpy as np

from .special import t_ppf


def pca(X, center: bool = True, scale: bool = False) -> dict:
    """PCA by SVD of the (centred, optionally scaled) data: scores, loadings, explained variance."""
    X = np.asarray(X, float)
    mu = X.mean(axis=0) if center else np.zeros(X.shape[1])
    sd = X.std(axis=0, ddof=1) if scale else np.ones(X.shape[1])
    sd = np.where(sd == 0, 1.0, sd)
    Z = (X - mu) / sd
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    var = s**2 / max(len(X) - 1, 1)
    vsum = float(var.sum())
    return {
        "scores": U * s,
        "loadings": Vt.T,
        "singular_values": s,
        "explained_variance": var,
        "explained_ratio": var / vsum if vsum > 0 else np.zeros_like(var),
        "mean": mu,
        "scale": sd,
    }


def pcr(X, y, n_components: int, scale: bool = False) -> dict:
    """Principal component regression: OLS of y on the first k scores, mapped back to the predictors."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if n_components < 1 or n_components > min(X.shape):
        raise ValueError(f"n_components must lie in [1, {min(X.shape)}], got {n_components}")
    p = pca(X, scale=scale)
    T = p["scores"][:, :n_components]
    A = np.column_stack([np.ones(len(y)), T])
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    coef = p["loadings"][:, :n_components] @ c[1:] / p["scale"]
    intercept = float(c[0] - p["mean"] @ coef)
    fitted = X @ coef + intercept
    return {
        "coef": coef,
        "intercept": intercept,
        "fitted": fitted,
        "resid": y - fitted,
        "n_components": n_components,
        "pca": p,
    }


def pls(X, y, n_components: int, scale: bool = False) -> dict:
    """PLS1 by NIPALS: weights w = X'y/||X'y||, scores t = X w, loadings p = X't/t't, q = y't/t't, deflate.
    Stops deflation cleanly if residual predictor-response covariance or score norm reaches machine zero."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if n_components < 1 or n_components > min(X.shape):
        raise ValueError(f"n_components must lie in [1, {min(X.shape)}], got {n_components}")
    mu, my = X.mean(axis=0), float(y.mean())
    sd = X.std(axis=0, ddof=1) if scale else np.ones(X.shape[1])
    sd = np.where(sd == 0, 1.0, sd)
    Xr, yr = (X - mu) / sd, y - my
    W, P, Q, T = [], [], [], []
    ssx, ssy = float(np.sum(Xr**2)), float(np.sum(yr**2))
    w_tol = 1e-12 * math.sqrt(max(ssx, 1e-300) * max(ssy, 1e-300))
    t_tol = 1e-12 * max(ssx, 1e-300)
    xvar, yvar = [], []
    for _ in range(n_components):
        w = Xr.T @ yr
        nw = float(np.linalg.norm(w))
        if nw <= w_tol:
            break
        w = w / nw
        t = Xr @ w
        tt = float(t @ t)
        if tt <= t_tol:
            break
        p_ = Xr.T @ t / tt
        q = float(yr @ t / tt)
        Xr = Xr - np.outer(t, p_)
        yr = yr - q * t
        W.append(w)
        P.append(p_)
        Q.append(q)
        T.append(t)
        xvar.append(tt * float(p_ @ p_) / max(ssx, 1e-300))
        yvar.append(q * q * tt / max(ssy, 1e-300))
    if not W:
        coef = np.zeros(X.shape[1])
        W_mat = np.zeros((X.shape[1], 0))
        P_mat = np.zeros((X.shape[1], 0))
        T_mat = np.zeros((len(y), 0))
        Q_arr = np.zeros(0)
    else:
        W_mat, P_mat, Q_arr, T_mat = np.array(W).T, np.array(P).T, np.array(Q), np.array(T).T
        B = W_mat @ np.linalg.solve(P_mat.T @ W_mat, Q_arr)
        coef = B / sd
    intercept = float(my - mu @ coef)
    fitted = X @ coef + intercept
    return {
        "coef": coef,
        "intercept": intercept,
        "fitted": fitted,
        "resid": y - fitted,
        "weights": W_mat,
        "loadings": P_mat,
        "scores": T_mat,
        "y_loadings": Q_arr,
        "x_explained": np.array(xvar),
        "y_explained": np.array(yvar),
        "n_components": len(W),
        "mean": mu,
        "scale": sd,
    }


def pls_predict(r: dict, X_new) -> np.ndarray:
    return np.asarray(X_new, float) @ r["coef"] + r["intercept"]


def cv_components(X, y, max_components: int, k: int = 10, rng=None, method: str = "pls", scale: bool = False) -> dict:
    """k-fold CV root-mean-squared error of prediction for 1..max_components (PLS or PCR)."""
    from .selection import kfold_indices

    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = rng if rng is not None else np.random.default_rng(0)
    folds = kfold_indices(len(y), k, rng)
    sse = np.zeros(max_components)
    for test in folds:
        train = np.setdiff1d(np.arange(len(y)), test)
        max_tr = min(X[train].shape)
        for a in range(1, max_components + 1):
            a_eff = min(a, max_tr)
            r = (pls if method == "pls" else pcr)(X[train], y[train], a_eff, scale=scale)
            pred = X[test] @ r["coef"] + r["intercept"]
            sse[a - 1] += float(np.sum((y[test] - pred) ** 2))
    rmsecv = np.sqrt(sse / len(y))
    return {"components": np.arange(1, max_components + 1), "rmsecv": rmsecv, "best": int(np.argmin(rmsecv)) + 1}


def bayesian_linear(
    X,
    y,
    prior_mean=None,
    prior_precision: float | np.ndarray = 1e-6,
    a0: float = 1e-3,
    b0: float = 1e-3,
    level: float = 0.95,
) -> dict:
    """Conjugate Normal-Inverse-Gamma Bayesian linear regression:
    ``b | s^2 ~ N(m0, s^2 V0)``, ``s^2 ~ InvGamma(a0, b0)``.

    - ``prior_precision`` may be a scalar ``tau >= 0`` (``V0^-1 = tau I``), a 1-D vector of per-column
      precisions (e.g. ``[0.0, lam, ..., lam]`` to leave the intercept unpenalised), or a 2-D SPD matrix ``V0^-1``.
    - Passing Jeffreys' improper reference prior ``prior_precision=0.0, a0=-p/2, b0=0.0`` recovers exact
      OLS estimates, ``2 * a_n = n - p`` degrees of freedom, and frequentist ``t`` intervals identically.
    - ``se`` is the marginal Student-t scale ``sqrt(diag(V_n) * b_n / a_n)`` used in ``credible``;
      ``posterior_sd`` is the marginal posterior standard deviation ``sqrt(diag(V_n) * b_n / (a_n - 1))``.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    m0 = np.zeros(p) if prior_mean is None else np.asarray(prior_mean, float).ravel()
    pp_arr = np.asarray(prior_precision, float)
    if pp_arr.ndim == 0:
        if float(pp_arr) < 0.0:
            raise ValueError("prior_precision must be non-negative")
        V0_inv = float(pp_arr) * np.eye(p)
    elif pp_arr.ndim == 1:
        if len(pp_arr) != p or np.any(pp_arr < 0.0):
            raise ValueError("1-D prior_precision must be non-negative of length p")
        V0_inv = np.diag(pp_arr)
    elif pp_arr.ndim == 2 and pp_arr.shape == (p, p):
        V0_inv = pp_arr
    else:
        raise ValueError("prior_precision must be a scalar, length-p vector, or (p, p) matrix")

    Vn_inv = V0_inv + X.T @ X
    Vn = np.linalg.solve(Vn_inv, np.eye(p))
    mn = np.linalg.solve(Vn_inv, V0_inv @ m0 + X.T @ y)
    an = a0 + 0.5 * n
    if an <= 0.0:
        raise ValueError(f"Posterior shape a_n = a0 + n/2 must be positive, got {an}")
    # Cancellation-free positive quadratic identity:
    # y'y + m0' V0^-1 m0 - mn' Vn^-1 mn == ||y - X mn||^2 + (mn - m0)' V0^-1 (mn - m0)
    resid_mn = y - X @ mn
    diff_m = mn - m0
    bn = b0 + 0.5 * float(resid_mn @ resid_mn + diff_m @ (V0_inv @ diff_m))
    s2_mean = bn / (an - 1.0) if an > 1.0 else math.nan
    diag_vn = np.maximum(np.diag(Vn), 0.0)
    se = np.sqrt(diag_vn * max(bn, 0.0) / an)
    post_sd = np.sqrt(diag_vn * max(bn, 0.0) / (an - 1.0)) if an > 1.0 else np.full(p, math.nan)
    q = float(t_ppf(0.5 + level / 2.0, 2.0 * an))

    sign_v0, logdet_v0_inv = np.linalg.slogdet(V0_inv)
    if a0 > 0.0 and b0 > 0.0 and bn > 0.0 and sign_v0 > 0:
        lml = float(
            0.5 * (float(np.linalg.slogdet(Vn)[1]) + float(logdet_v0_inv))
            + a0 * math.log(b0)
            - an * math.log(bn)
            + math.lgamma(an)
            - math.lgamma(a0)
            - 0.5 * n * math.log(2.0 * math.pi)
        )
    else:
        lml = math.nan

    return {
        "mean": mn,
        "cov_scale": Vn,
        "se": se,
        "posterior_sd": post_sd,
        "credible": np.column_stack([mn - q * se, mn + q * se]),
        "a": an,
        "b": bn,
        "df": 2.0 * an,
        "sigma2_mean": s2_mean,
        "log_marginal": lml,
    }


def bayesian_predict(r: dict, X_new, level: float = 0.95) -> dict:
    """Posterior predictive: Student t with 2a df, location X m_n, scale^2 (b/a)(1 + x' V_n x)."""
    Xn = np.atleast_2d(np.asarray(X_new, float))
    mean = Xn @ r["mean"]
    scale = np.sqrt(max(r["b"], 0.0) / r["a"] * (1.0 + np.maximum(np.sum((Xn @ r["cov_scale"]) * Xn, axis=1), 0.0)))
    q = float(t_ppf(0.5 + level / 2.0, 2.0 * r["a"]))
    return {"mean": mean, "scale": scale, "interval": np.column_stack([mean - q * scale, mean + q * scale])}
