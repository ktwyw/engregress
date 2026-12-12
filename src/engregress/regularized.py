"""Penalised regression: ridge (closed form, with effective degrees of freedom and generalised
cross-validation), the lasso by cyclic coordinate descent, the elastic net, regularisation paths, and
cross-validation over the penalty. Predictors are standardised and the intercept is left unpenalised, as
in glmnet; coefficients are reported on the original scale.

Note on penalty scaling conventions:
- ``ridge(X, y, lam)`` minimises ``||y_c - X_s b||^2 + lam ||b||^2`` (matching ``sklearn.linear_model.Ridge``).
- ``elastic_net(X, y, lam, alpha)`` minimises ``(1/(2n)) ||y_c - X_s b||^2 + lam (alpha ||b||_1 + (1-alpha)/2 ||b||^2)``
  (matching ``glmnet`` and ``sklearn.linear_model.ElasticNet``; ``alpha = 0`` corresponds to ``lam_ridge = n * lam``).

>>> import numpy as np
>>> from engregress import regularized as rg
>>> g = np.random.default_rng(0); X = g.normal(size=(200, 5)); y = 3 * X[:, 0] + g.normal(size=200)
>>> r = rg.lasso(X, y, 1.0)
>>> int(np.sum(np.abs(r["coef"][1:]) > 1e-8))
1
"""

from __future__ import annotations

import math

import numpy as np

from . import linear as lm


def _prep(X, y, standardize):
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim == 1:
        X = X[:, None]
    mx, my = X.mean(axis=0), float(y.mean())
    sx = X.std(axis=0, ddof=0) if standardize else np.ones(X.shape[1])
    sx = np.where(sx == 0, 1.0, sx)
    return (X - mx) / sx, y - my, mx, my, sx


def _unscale(b, mx, my, sx):
    coef = b / sx
    return np.r_[my - mx @ coef, coef]


def ridge(X, y, lam: float, standardize: bool = True) -> dict:
    """Ridge: minimise ||y_c - X_s b||^2 + lam ||b||^2 on centred (optionally standardised) predictors with an
    unpenalised intercept.

    Returns coefficients (intercept first, original scale), fitted values, effective degrees of freedom
    ``df = tr(H_lam) = 1 + sum_j s_j^2 / (s_j^2 + lam)`` (including the 1 df of the unpenalised intercept),
    and ``gcv = (RSS / n) / (1 - df / n)^2`` (``inf`` when ``df >= n``).
    """
    if lam < 0.0:
        raise ValueError("lam must be non-negative")
    Xs, yc, mx, my, sx = _prep(X, y, standardize)
    n, _ = Xs.shape
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    pos = s > max(Xs.shape) * np.finfo(float).eps * (float(s[0]) if len(s) else 1.0)
    d = np.where(pos, s / np.where(pos, s**2 + lam, 1.0), 0.0)
    b = Vt.T @ (d * (U.T @ yc))
    df_slopes = float(np.sum(np.where(pos, s**2 / np.where(pos, s**2 + lam, 1.0), 0.0)))
    df = 1.0 + df_slopes
    fitted = Xs @ b + my
    rss = float(np.sum((np.asarray(y, float) - fitted) ** 2))
    gcv = float((rss / n) / (1.0 - df / n) ** 2) if df < n - 1e-12 else math.inf
    return {
        "coef": _unscale(b, mx, my, sx),
        "fitted": fitted,
        "df": df,
        "df_slopes": df_slopes,
        "gcv": gcv,
        "rss": rss,
        "lam": lam,
        "coef_std": b,
    }


def ridge_gcv(X, y, lams=None, standardize: bool = True) -> dict:
    """Choose lambda by generalised cross-validation on a log grid."""
    lams = np.logspace(-4, 4, 161) if lams is None else np.asarray(lams, float)
    g = np.array([ridge(X, y, float(lv), standardize)["gcv"] for lv in lams])
    i = int(np.argmin(g))
    return {"lam": float(lams[i]), "gcv": g, "lams": lams, "fit": ridge(X, y, float(lams[i]), standardize)}


def _soft(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def elastic_net(
    X, y, lam: float, alpha: float = 1.0, standardize: bool = True, max_iter: int = 20_000, tol: float = 1e-9, b0=None
) -> dict:
    """Elastic net by cyclic coordinate descent on the glmnet objective
    (1/2n) ||y - Xb||^2 + lam (alpha ||b||_1 + (1 - alpha)/2 ||b||^2). alpha = 1 is the lasso, 0 is ridge.
    Convergence is scale-invariant: declared when max_j (col_ss_j * delta_b_j^2) < tol * Var(y)."""
    if lam < 0.0 or not 0.0 <= alpha <= 1.0:
        raise ValueError("Require lam >= 0 and alpha in [0, 1]")
    Xs, yc, mx, my, sx = _prep(X, y, standardize)
    n, p = Xs.shape
    y_var = float(np.mean(yc**2))
    if y_var == 0.0:
        b = np.zeros(p)
        return {
            "coef": _unscale(b, mx, my, sx),
            "coef_std": b,
            "fitted": np.full(n, my),
            "lam": lam,
            "alpha": alpha,
            "iterations": 0,
            "n_nonzero": 0,
        }
    tol_scaled = tol * y_var
    b = np.zeros(p) if b0 is None else np.array(b0, float).copy()
    r = yc - Xs @ b
    col_ss = np.sum(Xs**2, axis=0) / n
    denom = col_ss + lam * (1.0 - alpha)
    thr = lam * alpha

    def sweep(indices):
        delta = 0.0
        for j in indices:
            if denom[j] <= 0.0:
                continue
            bj_old = b[j]
            rho = Xs[:, j] @ r / n + col_ss[j] * bj_old
            bj = float(_soft(rho, thr) / denom[j])
            if bj != bj_old:
                r[:] += Xs[:, j] * (bj_old - bj)
                b[j] = bj
                delta = max(delta, col_ss[j] * (bj - bj_old) ** 2)
        return delta

    it = 0
    while it < max_iter:
        it += 1
        if sweep(range(p)) < tol_scaled:
            break
        active = np.flatnonzero(b)
        while it < max_iter and len(active) > 0:
            it += 1
            if sweep(active) < tol_scaled:
                break
        # Verify full-set KKT optimality after active-set convergence
        it += 1
        if sweep(range(p)) < tol_scaled:
            break
    fitted = Xs @ b + my
    return {
        "coef": _unscale(b, mx, my, sx),
        "coef_std": b,
        "fitted": fitted,
        "lam": lam,
        "alpha": alpha,
        "iterations": it,
        "n_nonzero": int(np.sum(b != 0)),
    }


def lasso(X, y, lam: float, **kw) -> dict:
    return elastic_net(X, y, lam, alpha=1.0, **kw)


def lambda_max(X, y, alpha: float = 1.0, standardize: bool = True) -> float:
    """Smallest lambda at which all slope coefficients are zero: max |x_j' y_c| / (n alpha).
    For pure ridge (alpha == 0), uses the conventional glmnet path start alpha_eff = 1e-3."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    Xs, yc, *_ = _prep(X, y, standardize)
    alpha_eff = 1e-3 if alpha == 0.0 else alpha
    return float(np.max(np.abs(Xs.T @ yc)) / (len(yc) * alpha_eff))


def path(X, y, alpha: float = 1.0, n_lams: int = 50, ratio: float = 1e-3, standardize: bool = True) -> dict:
    """Regularisation path from lambda_max down to ratio * lambda_max, warm-started."""
    lmax = lambda_max(X, y, alpha, standardize) * (1.0 + 1e-9)
    lams = lmax * np.logspace(0, math.log10(ratio), n_lams)
    coefs, b = [], None
    for lv in lams:
        r = elastic_net(X, y, float(lv), alpha, standardize, b0=b)
        b = r["coef_std"]
        coefs.append(r["coef"])
    return {"lams": lams, "coefs": np.array(coefs)}


def cv_penalty(X, y, lams, alpha: float = 1.0, k: int = 10, rng=None, standardize: bool = True) -> dict:
    """k-fold CV of the elastic net over a sequence of lambdas; returns the minimum and the one-SE choice."""
    from .selection import kfold_indices

    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = rng if rng is not None else np.random.default_rng(0)
    folds = kfold_indices(len(y), k, rng)
    mse = np.zeros((len(lams), k))
    fold_sizes = np.array([len(t) for t in folds], float)
    for f, test in enumerate(folds):
        train = np.setdiff1d(np.arange(len(y)), test)
        b = None
        for i, lv in enumerate(lams):
            r = elastic_net(X[train], y[train], float(lv), alpha, standardize, b0=b)
            b = r["coef_std"]
            pred = lm.add_constant(X[test]) @ r["coef"]
            mse[i, f] = float(np.mean((y[test] - pred) ** 2))
    m = (mse * fold_sizes[None, :]).sum(axis=1) / len(y)
    se = mse.std(axis=1, ddof=1) / math.sqrt(k)
    i = int(np.argmin(m))
    ok = np.flatnonzero(m <= m[i] + se[i])
    return {
        "lams": np.asarray(lams),
        "mse": m,
        "se": se,
        "lam_min": float(lams[i]),
        "lam_1se": float(np.max(np.asarray(lams)[ok])),
    }
