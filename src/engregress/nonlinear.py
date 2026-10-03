"""Nonlinear least squares and general-purpose optimisation.

Levenberg-Marquardt with a finite-difference Jacobian (or an analytic one), asymptotic standard errors
from (J'J)^-1, correlation of the estimates, confidence and prediction bands by the delta method, profile
likelihood (F-based) confidence intervals that do not assume linearity, starting values for common models
by linearisation, and a Nelder-Mead simplex used by the mixed-model and other modules.

>>> import numpy as np
>>> from engregress import nonlinear as nl
>>> x = np.linspace(0, 5, 30); y = 3 * np.exp(-0.7 * x)
>>> r = nl.fit(lambda b, t: b[0] * np.exp(-b[1] * t), x, y, [1.0, 0.1])
>>> r["coef"].round(6).tolist()
[3.0, 0.7]
"""

from __future__ import annotations

import math

import numpy as np

from .special import f_ppf, t_ppf, t_sf


def jacobian(f, b, x, eps: float = 1e-7) -> np.ndarray:
    """Central-difference Jacobian d f(b, x) / d b, shape (n, p)."""
    b = np.asarray(b, float)
    J = np.empty((len(np.atleast_1d(f(b, x))), len(b)))
    for j in range(len(b)):
        h = eps * max(1.0, abs(b[j]))
        bp, bm = b.copy(), b.copy()
        bp[j] += h
        bm[j] -= h
        J[:, j] = (f(bp, x) - f(bm, x)) / (2 * h)
    return J


def fit(
    f, x, y, b0, jac=None, weights=None, max_iter: int = 200, tol: float = 1e-10, names=None, level: float = 0.95
) -> dict:
    """Levenberg-Marquardt: solve (J'J + mu diag(J'J)) d = J'r, accept steps that reduce the weighted RSS,
    adapt mu. Inference is the Gauss-Newton approximation: Cov(b) = s^2 (J'J)^-1 with s^2 = RSS/(n - p)."""
    x, y, b = np.asarray(x, float), np.asarray(y, float), np.array(b0, float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(w)
    J_fn = jac or (lambda bb: jacobian(f, bb, x))
    r = sw * (y - f(b, x))
    rss = float(r @ r)
    mu, nu = 1e-3, 2.0
    history = [rss]
    for it in range(max_iter):
        J = sw[:, None] * J_fn(b)
        g = J.T @ r
        A = J.T @ J
        while True:
            d = np.linalg.solve(A + mu * np.diag(np.diag(A)), g)
            b_new = b + d
            r_new = sw * (y - f(b_new, x))
            rss_new = float(r_new @ r_new)
            if rss_new < rss:
                b, r, rss = b_new, r_new, rss_new
                mu = max(mu / 3, 1e-12)
                nu = 2.0
                break
            mu *= nu
            nu *= 2
            if mu > 1e12:
                break
        history.append(rss)
        if abs(history[-2] - rss) < tol * (rss + 1e-300) and np.max(np.abs(d)) < tol * (1 + np.max(np.abs(b))):
            break
    J = sw[:, None] * J_fn(b)
    n, p = J.shape
    df = n - p
    s2 = rss / df
    vcov = s2 * np.linalg.inv(J.T @ J)
    se = np.sqrt(np.diag(vcov))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = b / se
        corr = vcov / np.outer(se, se)
    q = t_ppf(0.5 + level / 2, df)
    return {
        "coef": b,
        "se": se,
        "t": t,
        "p": 2 * t_sf(np.abs(t), df),
        "ci": np.column_stack([b - q * se, b + q * se]),
        "vcov": vcov,
        "corr": corr,
        "fitted": f(b, x),
        "resid": y - f(b, x),
        "rss": rss,
        "sigma": math.sqrt(s2),
        "df_resid": df,
        "iterations": it + 1,
        "history": np.array(history),
        "jacobian": J,
        "f": f,
        "x": x,
        "y": y,
        "weights": w,
        "n": n,
        "n_params": p,
        "names": list(names) if names else [f"b{j}" for j in range(p)],
        "level": level,
        "aic": n * math.log(max(rss, 1e-300) / n) + 2 * p,
    }


def predict(r: dict, x_new, level: float = 0.95) -> dict:
    """Delta-method confidence band for the mean curve and prediction band for new observations."""
    x_new = np.asarray(x_new, float)
    G = jacobian(r["f"], r["coef"], x_new)
    mean = r["f"](r["coef"], x_new)
    var = np.sum((G @ r["vcov"]) * G, axis=1)
    q = t_ppf(0.5 + level / 2, r["df_resid"])
    return {
        "mean": mean,
        "se_mean": np.sqrt(var),
        "ci": np.column_stack([mean - q * np.sqrt(var), mean + q * np.sqrt(var)]),
        "pi": np.column_stack([mean - q * np.sqrt(var + r["sigma"] ** 2), mean + q * np.sqrt(var + r["sigma"] ** 2)]),
    }


def profile_ci(r: dict, j: int, level: float = 0.95, n_grid: int = 60, span: float = 4.0) -> dict:
    """Profile-likelihood interval for parameter j: refit the others with b_j fixed on a grid and keep the
    values where RSS(b_j) <= RSS_min (1 + F_{1, n-p}(level)/(n - p)). Asymmetric when the model is nonlinear."""
    b_hat, se, f, x, y, w = r["coef"], r["se"], r["f"], r["x"], r["y"], r["weights"]
    n, p = r["n"], r["n_params"]
    crit = r["rss"] * (1 + f_ppf(level, 1, n - p) / (n - p))
    others = [k for k in range(p) if k != j]
    grid = b_hat[j] + np.linspace(-span, span, n_grid) * se[j]
    prof = []
    for val in grid:

        def g(bo, xx, val=val):
            bb = np.empty(p)
            bb[j] = val
            bb[others] = bo
            return f(bb, xx)

        if others:
            prof.append(fit(g, x, y, b_hat[others], weights=w, max_iter=100)["rss"])
        else:
            res = np.sqrt(w) * (y - f(np.array([val]), x))
            prof.append(float(res @ res))
    prof = np.array(prof)
    inside = grid[prof <= crit]
    return {
        "grid": grid,
        "rss": prof,
        "critical": crit,
        "ci": (float(inside.min()), float(inside.max())),
        "wald_ci": tuple(r["ci"][j]),
    }


def start_exponential(x, y) -> np.ndarray:
    """Starting values for y = a exp(b x) by regressing log y on x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.column_stack([np.ones_like(x), x])
    c = np.linalg.lstsq(A, np.log(np.maximum(y, 1e-12)), rcond=None)[0]
    return np.array([math.exp(c[0]), c[1]])


def start_michaelis_menten(s, v) -> np.ndarray:
    """Starting values for v = Vmax s / (Km + s) from the Lineweaver-Burk line 1/v = Km/(Vmax s) + 1/Vmax."""
    s, v = np.asarray(s, float), np.asarray(v, float)
    A = np.column_stack([np.ones_like(s), 1 / s])
    c = np.linalg.lstsq(A, 1 / v, rcond=None)[0]
    vmax = 1 / c[0]
    return np.array([vmax, c[1] * vmax])


def michaelis_menten(b, s):
    return b[0] * s / (b[1] + s)


def arrhenius(b, T):
    """k = A exp(-Ea / (R T)) with b = (ln A, Ea in J/mol); parametrised in ln A for conditioning."""
    return np.exp(b[0] - b[1] / (8.314462618 * T))


def logistic_growth(b, t):
    return b[0] / (1 + np.exp(-b[1] * (t - b[2])))


def nelder_mead(fun, x0, max_iter: int = 2000, tol: float = 1e-10, step: float = 0.1) -> dict:
    """Nelder-Mead simplex minimiser (reflection, expansion, contraction, shrink); a dependency-free
    optimiser for likelihoods with a handful of parameters."""
    x0 = np.asarray(x0, float)
    n = len(x0)
    pts = [x0] + [x0 + step * max(1.0, abs(x0[i])) * np.eye(n)[i] for i in range(n)]
    vals = [fun(p) for p in pts]
    for it in range(max_iter):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol * (1 + abs(vals[0])) and np.max(np.abs(np.array(pts[1:]) - pts[0])) < tol * (
            1 + np.max(np.abs(pts[0]))
        ):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = fun(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1])
            fe = fun(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * ((xr if fr < vals[-1] else pts[-1]) - c)
            fc = fun(xc)
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [fun(p) for p in pts[1:]]
    i = int(np.argmin(vals))
    return {"x": pts[i], "fun": vals[i], "iterations": it + 1}
