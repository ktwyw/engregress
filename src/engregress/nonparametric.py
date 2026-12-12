"""Nonparametric regression: kernel (Nadaraya-Watson) and local polynomial smoothing, LOESS with the
tricube kernel and nearest-neighbour spans, cubic smoothing splines by the Reinsch algorithm with the
penalty chosen by generalised cross-validation, k-nearest-neighbour regression, and an additive model fitted
by backfitting with smoothing splines. Every smoother exposes its hat matrix (or its trace) so that
effective degrees of freedom and GCV can be computed.

>>> import numpy as np
>>> from engregress import nonparametric as npr
>>> x = np.linspace(0, 1, 100); y = np.sin(2 * np.pi * x)
>>> s = npr.smoothing_spline(x, y, lam=1e-6)
>>> bool(np.max(np.abs(s["fitted"] - y)) < 1e-2)
True
"""

from __future__ import annotations

import math

import numpy as np


def gaussian_kernel(u):
    return np.exp(-0.5 * np.asarray(u, float) ** 2) / math.sqrt(2.0 * math.pi)


def epanechnikov_kernel(u):
    u = np.asarray(u, float)
    return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u**2), 0.0)


def tricube(u):
    u = np.asarray(u, float)
    return np.where(np.abs(u) < 1.0, (1.0 - np.abs(u) ** 3) ** 3, 0.0)


def kernel_smoother(x, y, x_eval=None, bandwidth: float = 1.0, degree: int = 0, kernel=gaussian_kernel) -> dict:
    """Local polynomial regression of the given degree (0 = Nadaraya-Watson, 1 = local linear) with a fixed
    bandwidth. Evaluation points with zero total kernel weight return NaN rather than 0."""
    if bandwidth <= 0.0:
        raise ValueError("bandwidth must be strictly positive")
    x, y = np.asarray(x, float), np.asarray(y, float)
    xe = x if x_eval is None else np.asarray(x_eval, float)
    n = len(x)
    L = np.full((len(xe), n), np.nan)
    for i, x0 in enumerate(xe):
        w = kernel((x - x0) / bandwidth)
        wsum = float(w.sum())
        if wsum <= 1e-300:
            continue
        A = np.column_stack([(x - x0) ** k for k in range(degree + 1)])
        WA = A * w[:, None]
        M = A.T @ WA
        try:
            L[i] = np.linalg.solve(M, WA.T)[0]
        except np.linalg.LinAlgError:
            L[i] = w / wsum
    valid_rows = ~np.isnan(L[:, 0])
    fitted = np.full(len(xe), np.nan)
    if np.any(valid_rows):
        fitted[valid_rows] = L[valid_rows] @ y
    out = {"x_eval": xe, "fitted": fitted, "bandwidth": bandwidth}
    if x_eval is None:
        out["hat"] = L
        out["df"] = float(np.trace(L)) if np.all(valid_rows) else math.nan
        out["gcv"] = (
            float(np.mean((y - fitted) ** 2) / (1.0 - out["df"] / n) ** 2)
            if (np.all(valid_rows) and out["df"] < n - 1e-12)
            else math.inf
        )
    return out


def _loess_matrix(x: np.ndarray, xe: np.ndarray, rw: np.ndarray, k: int, degree: int) -> np.ndarray:
    n = len(x)
    L = np.zeros((len(xe), n))
    for i, x0 in enumerate(xe):
        d = np.abs(x - x0)
        h = float(np.sort(d)[min(k, n) - 1])
        w = tricube(d / max(h, 1e-300)) * rw
        wsum = float(w.sum())
        if wsum <= 1e-300:
            w = tricube(d / max(h, 1e-300))
            wsum = max(float(w.sum()), 1e-300)
        A = np.column_stack([(x - x0) ** j for j in range(degree + 1)])
        WA = A * w[:, None]
        try:
            L[i] = np.linalg.solve(A.T @ WA, WA.T)[0]
        except np.linalg.LinAlgError:
            L[i] = w / wsum
    return L


def loess(x, y, x_eval=None, span: float = 0.5, degree: int = 1, robust_iter: int = 0) -> dict:
    """LOESS (Cleveland 1979): local polynomial with tricube weights over the nearest span*n points;
    optional robustness iterations update bisquare weights on the training residuals before evaluating x_eval."""
    if not 0.0 < span <= 1.0:
        raise ValueError("span must lie in (0, 1]")
    if robust_iter < 0:
        raise ValueError("robust_iter must be non-negative")
    x, y = np.asarray(x, float), np.asarray(y, float)
    xe = x if x_eval is None else np.asarray(x_eval, float)
    n = len(x)
    k = max(degree + 2, int(math.ceil(span * n)))
    rw = np.ones(n)
    y_scale = max(float(np.std(y)), float(np.max(np.abs(y))), 1e-300)
    L_train = None
    for it in range(robust_iter + 1):
        if it < robust_iter or x_eval is None:
            L_train = _loess_matrix(x, x, rw, k, degree)
            fitted_train = L_train @ y
            if it < robust_iter:
                res = y - fitted_train
                s = float(np.median(np.abs(res)))
                if s <= 1e-14 * y_scale:
                    break
                u = res / (6.0 * s)
                rw = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
    L = L_train if x_eval is None else _loess_matrix(x, xe, rw, k, degree)
    fitted = L @ y
    out = {"x_eval": xe, "fitted": fitted, "span": span, "robust_weights": rw}
    if x_eval is None:
        out["hat"] = L
        out["df"] = float(np.trace(L))
        mse_y = float(np.mean((y - fitted) ** 2))
        out["gcv"] = float(mse_y / (1.0 - out["df"] / n) ** 2) if out["df"] < n - 1e-12 else math.inf
    return out


def _spline_matrices(x):
    """Q (n x n-2) and R ((n-2) x (n-2)) of the Reinsch form of the natural cubic spline penalty."""
    h = np.diff(x)
    n = len(x)
    Q = np.zeros((n, n - 2))
    R = np.zeros((n - 2, n - 2))
    for j in range(1, n - 1):
        Q[j - 1, j - 1] = 1.0 / h[j - 1]
        Q[j, j - 1] = -1.0 / h[j - 1] - 1.0 / h[j]
        Q[j + 1, j - 1] = 1.0 / h[j]
        R[j - 1, j - 1] = (h[j - 1] + h[j]) / 3.0
        if j < n - 2:
            R[j - 1, j] = R[j, j - 1] = h[j] / 6.0
    return Q, R


def smoothing_spline(x, y, lam: float | None = None, df: float | None = None, weights=None) -> dict:
    """Cubic smoothing spline: minimise sum w_i (y_i - f(x_i))^2 + lam int f''^2 (Reinsch 1967; Green and
    Silverman 1994). Fitted values (I + lam W^-1 K)^-1 y with K = Q R^-1 Q'.

    Ties in x are pooled with total weights and exact within-replicate pure-error SS is retained in GCV using
    the full sample size N_total = len(x) so replicate designs do not falsely collapse lambda -> 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n_total = len(x)
    w = np.ones(n_total) if weights is None else np.asarray(weights, float)
    if np.any(w <= 0.0):
        raise ValueError("weights must be strictly positive")
    order = np.argsort(x)
    xs_all, ys_all, ws_all = x[order], y[order], w[order]
    ux, inv = np.unique(xs_all, return_inverse=True)
    has_ties = len(ux) < len(xs_all)
    if has_ties:
        wsum = np.bincount(inv, ws_all)
        ymean = np.bincount(inv, ws_all * ys_all) / wsum
        ss_pure_error = float(np.sum(ws_all * (ys_all - ymean[inv]) ** 2))
        xs, ys, ws = ux, ymean, wsum
    else:
        ss_pure_error = 0.0
        xs, ys, ws = xs_all, ys_all, ws_all
    m = len(xs)
    if m < 3:
        raise ValueError("smoothing_spline requires at least 3 distinct x values")
    Q, R = _spline_matrices(xs)
    Winv = np.diag(1.0 / ws)
    QtWQ = Q.T @ Winv @ Q

    def solve(lv: float) -> np.ndarray:
        M = np.linalg.solve(R + lv * QtWQ, Q.T)
        return np.eye(m) - lv * Winv @ Q @ M

    def gcv_of(S_mat: np.ndarray, f_vec: np.ndarray) -> float:
        tr_s = float(np.trace(S_mat))
        if tr_s >= n_total - 1e-12:
            return math.inf
        rss_tot = ss_pure_error + float(np.sum(ws * (ys - f_vec) ** 2))
        return float((rss_tot / n_total) / (1.0 - tr_s / n_total) ** 2)

    if lam is None and df is not None:
        if not 2.0 <= df <= m:
            raise ValueError(f"target df must lie in [2, {m}], got {df}")
        lo, hi = -14.0, 10.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if float(np.trace(solve(10.0**mid))) > df:
                lo = mid
            else:
                hi = mid
        lam = 10.0 ** (0.5 * (lo + hi))
    elif lam is None:
        grid = np.logspace(-12, 8, 101)
        gcvs = []
        for lv in grid:
            S_mat = solve(float(lv))
            gcvs.append(gcv_of(S_mat, S_mat @ ys))
        lam = float(grid[int(np.argmin(gcvs))])
    S = solve(float(lam))
    f = S @ ys
    gamma = np.linalg.solve(R, Q.T @ f)
    fitted_sorted = f[inv] if has_ties else f
    out_fitted = np.empty(n_total)
    out_fitted[order] = fitted_sorted
    return {
        "x": xs,
        "values": f,
        "second_derivs": np.r_[0.0, gamma, 0.0],
        "fitted": out_fitted,
        "lam": float(lam),
        "df": float(np.trace(S)),
        "hat": S,
        "gcv": gcv_of(S, f),
    }


def spline_predict(s: dict, x_new) -> np.ndarray:
    """Evaluate the fitted natural cubic spline at new points from its values and second derivatives."""
    xk, f, g = s["x"], s["values"], s["second_derivs"]
    x_new = np.asarray(x_new, float)
    scalar = x_new.ndim == 0
    xn = np.atleast_1d(x_new)
    out = np.empty(len(xn))
    for i, t in enumerate(xn):
        if t <= xk[0]:
            slope = (f[1] - f[0]) / (xk[1] - xk[0]) - (xk[1] - xk[0]) * g[1] / 6.0
            out[i] = f[0] + slope * (t - xk[0])
        elif t >= xk[-1]:
            slope = (f[-1] - f[-2]) / (xk[-1] - xk[-2]) + (xk[-1] - xk[-2]) * g[-2] / 6.0
            out[i] = f[-1] + slope * (t - xk[-1])
        else:
            j = int(np.searchsorted(xk, t)) - 1
            h = xk[j + 1] - xk[j]
            a, b = (xk[j + 1] - t) / h, (t - xk[j]) / h
            out[i] = a * f[j] + b * f[j + 1] + ((a**3 - a) * g[j] + (b**3 - b) * g[j + 1]) * h * h / 6.0
    return float(out[0]) if scalar else out


def knn(x, y, x_eval, k: int) -> np.ndarray:
    """k-nearest-neighbour regression on one or several predictors (rows of x)."""
    if k < 1:
        raise ValueError("k must be at least 1")
    X = np.atleast_2d(np.asarray(x, float).T).T
    Xe = np.atleast_2d(np.asarray(x_eval, float).T).T
    y = np.asarray(y, float)
    k_use = min(k, len(y))
    out = np.empty(len(Xe))
    for i, p in enumerate(Xe):
        d = np.sum((X - p) ** 2, axis=1)
        out[i] = y[np.argsort(d, kind="mergesort")[:k_use]].mean()
    return out


def gam_backfit(X, y, df: float = 4.0, max_iter: int = 50, tol: float = 1e-8) -> dict:
    """Additive model y = a + sum f_j(x_j) + e by backfitting with smoothing splines.

    Each component spline uses ``df`` raw smoother degrees of freedom and is then mean-centred, contributing
    ``df - 1`` non-constant degrees of freedom (so ``total_df = 1 + p * (df - 1)``).
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    a = float(y.mean())
    F = np.zeros((n, p))
    lams = [None] * p
    it = 0
    for it in range(max_iter):
        F_old = F.copy()
        for j in range(p):
            partial = y - a - F.sum(axis=1) + F[:, j]
            s = smoothing_spline(X[:, j], partial, lam=lams[j], df=df if lams[j] is None else None)
            lams[j] = s["lam"]
            F[:, j] = s["fitted"] - s["fitted"].mean()
        if float(np.max(np.abs(F - F_old))) < tol * (1.0 + float(np.max(np.abs(F)))):
            break
    fitted = a + F.sum(axis=1)
    return {
        "intercept": a,
        "components": F,
        "fitted": fitted,
        "resid": y - fitted,
        "iterations": it + 1,
        "df": df,
        "total_df": 1.0 + p * (df - 1.0),
    }
