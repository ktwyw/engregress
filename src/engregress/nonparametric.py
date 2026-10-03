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
    return np.exp(-0.5 * u**2) / math.sqrt(2 * math.pi)


def epanechnikov_kernel(u):
    return np.where(np.abs(u) <= 1, 0.75 * (1 - u**2), 0.0)


def tricube(u):
    return np.where(np.abs(u) < 1, (1 - np.abs(u) ** 3) ** 3, 0.0)


def kernel_smoother(x, y, x_eval=None, bandwidth: float = 1.0, degree: int = 0, kernel=gaussian_kernel) -> dict:
    """Local polynomial regression of the given degree (0 = Nadaraya-Watson, 1 = local linear) with a fixed
    bandwidth. Returns fitted values, the hat matrix rows at the data points (for df and GCV) and the
    evaluation at x_eval."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xe = x if x_eval is None else np.asarray(x_eval, float)
    n = len(x)
    L = np.zeros((len(xe), n))
    for i, x0 in enumerate(xe):
        w = kernel((x - x0) / bandwidth)
        if w.sum() <= 1e-300:
            continue
        A = np.column_stack([(x - x0) ** k for k in range(degree + 1)])
        WA = A * w[:, None]
        M = A.T @ WA
        try:
            L[i] = np.linalg.solve(M, WA.T)[0]
        except np.linalg.LinAlgError:
            L[i] = w / max(w.sum(), 1e-300)
    fitted = L @ y
    out = {"x_eval": xe, "fitted": fitted, "bandwidth": bandwidth}
    if x_eval is None:
        out["hat"] = L
        out["df"] = float(np.trace(L))
        out["gcv"] = float(np.mean((y - fitted) ** 2) / (1 - out["df"] / n) ** 2) if out["df"] < n else math.inf
    return out


def loess(x, y, x_eval=None, span: float = 0.5, degree: int = 1, robust_iter: int = 0) -> dict:
    """LOESS (Cleveland): local polynomial with tricube weights over the nearest span*n points; optional
    robustness iterations downweight large residuals with the bisquare of 6 MAD."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xe = x if x_eval is None else np.asarray(x_eval, float)
    n = len(x)
    k = max(degree + 2, int(math.ceil(span * n)))
    rw = np.ones(n)
    for it in range(robust_iter + 1):
        L = np.zeros((len(xe), n))
        for i, x0 in enumerate(xe):
            d = np.abs(x - x0)
            h = np.sort(d)[min(k, n) - 1]
            w = tricube(d / max(h, 1e-300)) * rw
            A = np.column_stack([(x - x0) ** j for j in range(degree + 1)])
            WA = A * w[:, None]
            try:
                L[i] = np.linalg.solve(A.T @ WA, WA.T)[0]
            except np.linalg.LinAlgError:
                L[i] = w / max(w.sum(), 1e-300)
        fitted_data = (L @ y) if x_eval is None else None
        if it < robust_iter:
            res = y - (L @ y if x_eval is None else loess(x, y, None, span, degree)["fitted"])
            s = np.median(np.abs(res))
            rw = np.where(np.abs(res) < 6 * s, (1 - (res / (6 * s)) ** 2) ** 2, 0.0)
    fitted = L @ y
    out = {"x_eval": xe, "fitted": fitted, "span": span}
    if x_eval is None:
        out["hat"] = L
        out["df"] = float(np.trace(L))
        out["gcv"] = float(np.mean((y - fitted_data) ** 2) / (1 - out["df"] / n) ** 2)
    return out


def _spline_matrices(x):
    """Q (n x n-2) and R ((n-2) x (n-2)) of the Reinsch form of the natural cubic spline penalty."""
    h = np.diff(x)
    n = len(x)
    Q = np.zeros((n, n - 2))
    R = np.zeros((n - 2, n - 2))
    for j in range(1, n - 1):
        Q[j - 1, j - 1] = 1 / h[j - 1]
        Q[j, j - 1] = -1 / h[j - 1] - 1 / h[j]
        Q[j + 1, j - 1] = 1 / h[j]
        R[j - 1, j - 1] = (h[j - 1] + h[j]) / 3
        if j < n - 2:
            R[j - 1, j] = R[j, j - 1] = h[j] / 6
    return Q, R


def smoothing_spline(x, y, lam: float | None = None, df: float | None = None, weights=None) -> dict:
    """Cubic smoothing spline: minimise sum w_i (y_i - f(x_i))^2 + lam int f''^2 (Reinsch 1967; Green and
    Silverman 1994). Fitted values (I + lam W^-1 K)^-1 y with K = Q R^-1 Q'. Choose lam by GCV when neither
    lam nor df is given; `df` picks the lam with that effective degrees of freedom. x must be distinct and is
    sorted internally; ties are averaged with weights."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    order = np.argsort(x)
    xs, ys, ws = x[order], y[order], w[order]
    ux, inv = np.unique(xs, return_inverse=True)
    if len(ux) < len(xs):
        wsum = np.bincount(inv, ws)
        ymean = np.bincount(inv, ws * ys) / wsum
        xs, ys, ws = ux, ymean, wsum
    n = len(xs)
    Q, R = _spline_matrices(xs)
    Winv = np.diag(1.0 / ws)
    QtWQ = Q.T @ Winv @ Q

    def solve(lv):
        # Reinsch form: S = I - lv W^-1 Q (R + lv Q' W^-1 Q)^-1 Q', stable for every lv
        M = np.linalg.solve(R + lv * QtWQ, Q.T)
        return np.eye(n) - lv * Winv @ Q @ M

    def df_of(lv):
        return float(np.trace(solve(lv)))

    if lam is None and df is not None:
        lo, hi = -14.0, 10.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if df_of(10**mid) > df:
                lo = mid
            else:
                hi = mid
        lam = 10 ** (0.5 * (lo + hi))
    elif lam is None:
        grid = np.logspace(-12, 8, 101)
        gcvs = []
        for lv in grid:
            S = solve(lv)
            f = S @ ys
            gcvs.append(np.sum(ws * (ys - f) ** 2) / n / (1 - np.trace(S) / n) ** 2)
        lam = float(grid[int(np.argmin(gcvs))])
    S = solve(lam)
    f = S @ ys
    gamma = np.linalg.solve(R, Q.T @ f)  # second derivatives at interior knots
    fitted_all = f[inv] if len(ux) < len(x) else f
    out_fitted = np.empty(len(x))
    out_fitted[order] = fitted_all
    return {
        "x": xs,
        "values": f,
        "second_derivs": np.r_[0.0, gamma, 0.0],
        "fitted": out_fitted,
        "lam": lam,
        "df": float(np.trace(S)),
        "hat": S,
        "gcv": float(np.sum(ws * (ys - f) ** 2) / n / (1 - np.trace(S) / n) ** 2),
    }


def spline_predict(s: dict, x_new) -> np.ndarray:
    """Evaluate the fitted natural cubic spline at new points from its values and second derivatives."""
    xk, f, g = s["x"], s["values"], s["second_derivs"]
    x_new = np.asarray(x_new, float)
    out = np.empty(len(x_new))
    for i, t in enumerate(x_new):
        if t <= xk[0]:
            slope = (f[1] - f[0]) / (xk[1] - xk[0]) - (xk[1] - xk[0]) * g[1] / 6
            out[i] = f[0] + slope * (t - xk[0])
        elif t >= xk[-1]:
            slope = (f[-1] - f[-2]) / (xk[-1] - xk[-2]) + (xk[-1] - xk[-2]) * g[-2] / 6
            out[i] = f[-1] + slope * (t - xk[-1])
        else:
            j = int(np.searchsorted(xk, t)) - 1
            h = xk[j + 1] - xk[j]
            a, b = (xk[j + 1] - t) / h, (t - xk[j]) / h
            out[i] = a * f[j] + b * f[j + 1] + ((a**3 - a) * g[j] + (b**3 - b) * g[j + 1]) * h * h / 6
    return out


def knn(x, y, x_eval, k: int) -> np.ndarray:
    """k-nearest-neighbour regression on one or several predictors (rows of x)."""
    X = np.atleast_2d(np.asarray(x, float).T).T
    Xe = np.atleast_2d(np.asarray(x_eval, float).T).T
    y = np.asarray(y, float)
    out = np.empty(len(Xe))
    for i, p in enumerate(Xe):
        d = np.sum((X - p) ** 2, axis=1)
        out[i] = y[np.argsort(d)[:k]].mean()
    return out


def gam_backfit(X, y, df: float = 4.0, max_iter: int = 50, tol: float = 1e-8) -> dict:
    """Additive model y = a + sum f_j(x_j) + e by backfitting with smoothing splines of `df` effective degrees
    of freedom each; the f_j are centred. Returns the component values at the data and the fitted values."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    a = y.mean()
    F = np.zeros((n, p))
    lams = [None] * p  # the lambda giving `df` depends only on x_j: find it once, reuse it
    for it in range(max_iter):
        F_old = F.copy()
        for j in range(p):
            partial = y - a - F.sum(axis=1) + F[:, j]
            s = smoothing_spline(X[:, j], partial, lam=lams[j], df=df if lams[j] is None else None)
            lams[j] = s["lam"]
            F[:, j] = s["fitted"] - s["fitted"].mean()
        if np.max(np.abs(F - F_old)) < tol * (1 + np.max(np.abs(F))):
            break
    fitted = a + F.sum(axis=1)
    return {"intercept": a, "components": F, "fitted": fitted, "resid": y - fitted, "iterations": it + 1, "df": df}
