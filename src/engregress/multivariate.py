"""Regression with many correlated predictors, as in spectroscopy: principal component analysis and
principal component regression, partial least squares (NIPALS, one response) with cross-validated choice
of the number of components, and Bayesian linear regression with a conjugate normal-inverse-gamma prior
(posterior, predictive distribution and the marginal likelihood for comparing models).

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
    var = s**2 / (len(X) - 1)
    return {
        "scores": U * s,
        "loadings": Vt.T,
        "singular_values": s,
        "explained_variance": var,
        "explained_ratio": var / var.sum(),
        "mean": mu,
        "scale": sd,
    }


def pcr(X, y, n_components: int, scale: bool = False) -> dict:
    """Principal component regression: OLS of y on the first k scores, mapped back to the predictors."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    p = pca(X, scale=scale)
    T = p["scores"][:, :n_components]
    A = np.column_stack([np.ones(len(y)), T])
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    coef = p["loadings"][:, :n_components] @ c[1:] / p["scale"]
    intercept = c[0] - p["mean"] @ coef
    fitted = X @ coef + intercept
    return {
        "coef": coef,
        "intercept": intercept,
        "fitted": fitted,
        "resid": y - fitted,
        "n_components": n_components,
        "pca": p,
    }


def pls(X, y, n_components: int, scale: bool = False, max_iter: int = 500, tol: float = 1e-12) -> dict:
    """PLS1 by NIPALS: weights w = X'y/||X'y||, scores t = X w, loadings p = X't/t't, q = y't/t't, deflate.
    Coefficients on the original scale; also the x-scores, weights, loadings and the variance of X and y
    explained by each component."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    mu, my = X.mean(axis=0), y.mean()
    sd = X.std(axis=0, ddof=1) if scale else np.ones(X.shape[1])
    sd = np.where(sd == 0, 1.0, sd)
    Xr, yr = (X - mu) / sd, y - my
    n, m = Xr.shape
    W, P, Q, T = [], [], [], []
    ssx, ssy = np.sum(Xr**2), np.sum(yr**2)
    xvar, yvar = [], []
    for _ in range(n_components):
        w = Xr.T @ yr
        w /= np.linalg.norm(w)
        t = Xr @ w
        tt = t @ t
        p_ = Xr.T @ t / tt
        q = yr @ t / tt
        Xr = Xr - np.outer(t, p_)
        yr = yr - q * t
        W.append(w)
        P.append(p_)
        Q.append(q)
        T.append(t)
        xvar.append(tt * (p_ @ p_) / ssx)
        yvar.append(q * q * tt / ssy)
    W, P, Q, T = np.array(W).T, np.array(P).T, np.array(Q), np.array(T).T
    B = W @ np.linalg.solve(P.T @ W, Q)
    coef = B / sd
    intercept = my - mu @ coef
    fitted = X @ coef + intercept
    return {
        "coef": coef,
        "intercept": intercept,
        "fitted": fitted,
        "resid": y - fitted,
        "weights": W,
        "loadings": P,
        "scores": T,
        "y_loadings": Q,
        "x_explained": np.array(xvar),
        "y_explained": np.array(yvar),
        "n_components": n_components,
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
        for a in range(1, max_components + 1):
            r = (pls if method == "pls" else pcr)(X[train], y[train], a, scale=scale)
            pred = X[test] @ r["coef"] + r["intercept"]
            sse[a - 1] += np.sum((y[test] - pred) ** 2)
    rmsecv = np.sqrt(sse / len(y))
    return {"components": np.arange(1, max_components + 1), "rmsecv": rmsecv, "best": int(np.argmin(rmsecv)) + 1}


def bayesian_linear(X, y, prior_mean=None, prior_precision: float = 1e-6, a0: float = 1e-3, b0: float = 1e-3) -> dict:
    """Conjugate Bayesian regression: b | s^2 ~ N(m0, s^2 V0), s^2 ~ InvGamma(a0, b0). Posterior mean and
    covariance of b, posterior for s^2, and the log marginal likelihood (for model comparison). The default
    prior is nearly flat: posterior means coincide with OLS and credible intervals with confidence intervals."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    m0 = np.zeros(p) if prior_mean is None else np.asarray(prior_mean, float)
    V0_inv = prior_precision * np.eye(p)
    Vn_inv = V0_inv + X.T @ X
    Vn = np.linalg.inv(Vn_inv)
    mn = Vn @ (V0_inv @ m0 + X.T @ y)
    an = a0 + n / 2
    bn = b0 + 0.5 * (y @ y + m0 @ V0_inv @ m0 - mn @ Vn_inv @ mn)
    s2_mean = bn / (an - 1) if an > 1 else math.nan
    se = np.sqrt(np.diag(Vn) * bn / an)
    q = t_ppf(0.975, 2 * an)
    lml = (
        0.5 * (np.linalg.slogdet(Vn)[1] - np.linalg.slogdet(np.linalg.inv(V0_inv))[1])
        + a0 * math.log(b0)
        - an * math.log(bn)
        + math.lgamma(an)
        - math.lgamma(a0)
        - 0.5 * n * math.log(2 * math.pi)
    )
    return {
        "mean": mn,
        "cov_scale": Vn,
        "se": se,
        "credible": np.column_stack([mn - q * se, mn + q * se]),
        "a": an,
        "b": bn,
        "sigma2_mean": s2_mean,
        "log_marginal": float(lml),
    }


def bayesian_predict(r: dict, X_new, level: float = 0.95) -> dict:
    """Posterior predictive: Student t with 2a df, location X m_n, scale^2 (b/a)(1 + x' V_n x)."""
    Xn = np.atleast_2d(np.asarray(X_new, float))
    mean = Xn @ r["mean"]
    scale = np.sqrt(r["b"] / r["a"] * (1 + np.sum((Xn @ r["cov_scale"]) * Xn, axis=1)))
    q = t_ppf(0.5 + level / 2, 2 * r["a"])
    return {"mean": mean, "interval": np.column_stack([mean - q * scale, mean + q * scale])}
