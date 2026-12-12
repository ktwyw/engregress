"""Nonlinear least squares and general-purpose optimisation.

Levenberg-Marquardt with a finite-difference Jacobian (or an analytic one), asymptotic standard errors
from (J'J)^-1, correlation of the estimates, confidence and prediction bands by the delta method, profile
likelihood (F-based) confidence intervals with root bisection and unbounded-asymptote detection, starting
values for common models by linearisation, and a Nelder-Mead simplex optimiser.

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
    f0 = np.atleast_1d(np.asarray(f(b, x), float))
    J = np.empty((len(f0), len(b)))
    for j in range(len(b)):
        h = eps * max(1.0, abs(b[j]))
        bp, bm = b.copy(), b.copy()
        bp[j] += h
        bm[j] -= h
        J[:, j] = (np.atleast_1d(f(bp, x)) - np.atleast_1d(f(bm, x))) / (2.0 * h)
    return J


def fit(
    f, x, y, b0, jac=None, weights=None, max_iter: int = 200, tol: float = 1e-10, names=None, level: float = 0.95
) -> dict:
    """Levenberg-Marquardt: solve (J'J + mu D) d = J'r with safeguarded positive diagonal D = max(diag(J'J), 1e-6),
    accept steps that reduce weighted RSS, and adapt mu. Gauss-Newton inference uses Cov(b) = s^2 (J'J)^-1."""
    x, y, b = np.asarray(x, float), np.asarray(y, float), np.array(b0, float).ravel()
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    if np.any(w <= 0.0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and strictly positive")
    sw = np.sqrt(w)
    J_fn = jac or (lambda bb: jacobian(f, bb, x))
    r = sw * (y - f(b, x))
    rss = float(r @ r)
    mu, nu = 1e-3, 2.0
    history = [rss]
    it = 0
    for it in range(max_iter):
        J = sw[:, None] * J_fn(b)
        g = J.T @ r
        if float(np.max(np.abs(g))) <= tol * max(1.0, math.sqrt(rss)):
            break
        A = J.T @ J
        d_diag = np.maximum(np.diag(A), 1e-6)
        accepted = False
        d = np.zeros_like(b)
        while True:
            try:
                d = np.linalg.solve(A + mu * np.diag(d_diag), g)
            except np.linalg.LinAlgError:
                d = np.linalg.lstsq(A + mu * np.eye(len(b)), g, rcond=None)[0]
            b_new = b + d
            with np.errstate(over="ignore", invalid="ignore"):
                f_new = np.asarray(f(b_new, x), float)
            if np.all(np.isfinite(f_new)):
                r_new = sw * (y - f_new)
                rss_new = float(r_new @ r_new)
                if rss_new < rss:
                    b, r, rss = b_new, r_new, rss_new
                    mu = max(mu / 3.0, 1e-12)
                    nu = 2.0
                    accepted = True
                    break
            mu *= nu
            nu *= 2.0
            if mu > 1e12:
                break
        if accepted:
            history.append(rss)
            if abs(history[-2] - rss) < tol * (rss + 1e-300) and float(np.max(np.abs(d))) < tol * (
                1.0 + float(np.max(np.abs(b)))
            ):
                break
        else:
            break
    J = sw[:, None] * J_fn(b)
    n, p = J.shape
    df = n - p
    s2 = rss / df if df > 0 else math.nan
    JtJ = J.T @ J
    try:
        JtJ_inv = np.linalg.inv(JtJ)
    except np.linalg.LinAlgError:
        JtJ_inv = np.linalg.pinv(JtJ)
    vcov = s2 * JtJ_inv
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0)) if df > 0 else np.full(p, math.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, b / se, np.where(b == 0, 0.0, np.sign(b) * np.inf))
        corr = vcov / np.outer(se, se)
    q = float(t_ppf(0.5 + level / 2.0, df)) if df > 0 else math.nan
    log_jac = 0.5 * float(np.sum(np.log(w)))
    if rss > 0.0:
        ll = -0.5 * n * (math.log(2.0 * math.pi * rss / n) + 1.0) + log_jac
        aic = -2.0 * ll + 2.0 * p
        bic = -2.0 * ll + math.log(n) * p
    else:
        ll, aic, bic = math.inf, -math.inf, -math.inf
    fitted = np.asarray(f(b, x), float)
    return {
        "coef": b,
        "se": se,
        "t": t,
        "p": 2.0 * np.asarray(t_sf(np.abs(t), df), float) if df > 0 else np.full(p, math.nan),
        "ci": np.column_stack([b - q * se, b + q * se]),
        "vcov": vcov,
        "corr": corr,
        "fitted": fitted,
        "resid": y - fitted,
        "rss": rss,
        "sigma": math.sqrt(s2) if df > 0 else math.nan,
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
        "loglik": ll,
        "aic": aic,
        "bic": bic,
    }


def predict(r: dict, x_new, level: float = 0.95, weights=None) -> dict:
    """Delta-method confidence band for the mean curve and prediction band for new observations."""
    x_new = np.asarray(x_new, float)
    G = jacobian(r["f"], r["coef"], x_new)
    mean = np.atleast_1d(np.asarray(r["f"](r["coef"], x_new), float))
    var = np.maximum(np.sum((G @ r["vcov"]) * G, axis=1), 0.0)
    q = float(t_ppf(0.5 + level / 2.0, r["df_resid"]))
    se_mean = np.sqrt(var)
    if weights is not None:
        w_new = np.broadcast_to(np.asarray(weights, float), (len(mean),))
        if np.any(w_new <= 0.0) or not np.all(np.isfinite(w_new)):
            raise ValueError("weights for predict must be finite and strictly positive")
        var_obs = (r["sigma"] ** 2) / w_new
    else:
        var_obs = r["sigma"] ** 2
    se_pred = np.sqrt(var + var_obs)
    return {
        "mean": mean,
        "se_mean": se_mean,
        "se_pred": se_pred,
        "ci": np.column_stack([mean - q * se_mean, mean + q * se_mean]),
        "pi": np.column_stack([mean - q * se_pred, mean + q * se_pred]),
    }


def profile_ci(r: dict, j: int, level: float = 0.95, n_grid: int = 60, span: float = 4.0) -> dict:
    """Profile-likelihood interval for parameter j: refit the remaining parameters on a grid and refine
    both endpoints by bisection on ``RSS(b_j) == RSS_min * (1 + F_{1, n-p}(level)/(n - p))``.
    If the profile approaches an asymptote without crossing ``critical`` out to ``64 * SE``, returns
    ``-inf`` or ``+inf`` for that unbounded side."""
    b_hat, se, f, x, y, w = r["coef"], r["se"], r["f"], r["x"], r["y"], r["weights"]
    n, p = r["n"], r["n_params"]
    crit = r["rss"] * (1.0 + float(f_ppf(level, 1, n - p)) / (n - p))
    others = [k for k in range(p) if k != j]
    se_j = float(se[j]) if (math.isfinite(se[j]) and se[j] > 0) else max(1e-3, 0.1 * abs(float(b_hat[j])))

    def eval_prof(val: float, b_start=None) -> tuple[float, np.ndarray | None]:
        def g(bo, xx):
            bb = np.empty(p)
            bb[j] = val
            bb[others] = bo
            return f(bb, xx)

        if others:
            init = b_hat[others] if b_start is None else b_start
            sub = fit(g, x, y, init, weights=w, max_iter=100)
            return sub["rss"], sub["coef"]
        res = np.sqrt(w) * (y - f(np.array([val]), x))
        return float(res @ res), None

    grid = b_hat[j] + np.linspace(-span, span, n_grid) * se_j
    prof = np.empty(len(grid))
    mid_idx = int(np.argmin(np.abs(grid - b_hat[j])))
    b_cur = b_hat[others] if others else None
    for idx in range(mid_idx, len(grid)):
        prof[idx], b_cur = eval_prof(float(grid[idx]), b_cur)
    b_cur = b_hat[others] if others else None
    for idx in range(mid_idx - 1, -1, -1):
        prof[idx], b_cur = eval_prof(float(grid[idx]), b_cur)

    def find_bound(direction: int) -> float:
        # direction = -1 for lower bound, +1 for upper bound
        if direction < 0:
            idxs = np.flatnonzero((grid <= b_hat[j]) & (prof > crit))
            if len(idxs) > 0:
                i_out = int(idxs[-1])
                x_out, x_in = float(grid[i_out]), float(grid[min(i_out + 1, mid_idx)])
            else:
                x_in = float(grid[0])
                step = span * se_j
                x_out = x_in
                while step <= 64.0 * se_j:
                    cand = float(b_hat[j]) - 2.0 * step
                    val_c, _ = eval_prof(cand)
                    if not math.isfinite(val_c) or val_c > crit:
                        x_out = cand
                        break
                    x_in = cand
                    step *= 2.0
                else:
                    return -math.inf
        else:
            idxs = np.flatnonzero((grid >= b_hat[j]) & (prof > crit))
            if len(idxs) > 0:
                i_out = int(idxs[0])
                x_in, x_out = float(grid[max(i_out - 1, mid_idx)]), float(grid[i_out])
            else:
                x_in = float(grid[-1])
                step = span * se_j
                x_out = x_in
                while step <= 64.0 * se_j:
                    cand = float(b_hat[j]) + 2.0 * step
                    val_c, _ = eval_prof(cand)
                    if not math.isfinite(val_c) or val_c > crit:
                        x_out = cand
                        break
                    x_in = cand
                    step *= 2.0
                else:
                    return math.inf

        for _ in range(16):
            xm = 0.5 * (x_in + x_out)
            vm, _ = eval_prof(xm)
            if math.isfinite(vm) and vm <= crit:
                x_in = xm
            else:
                x_out = xm
        return 0.5 * (x_in + x_out)

    ci_lo = find_bound(-1)
    ci_hi = find_bound(+1)
    return {
        "grid": grid,
        "rss": prof,
        "critical": crit,
        "ci": (ci_lo, ci_hi),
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
    A = np.column_stack([np.ones_like(s), 1.0 / s])
    c = np.linalg.lstsq(A, 1.0 / v, rcond=None)[0]
    vmax = max(1.0 / c[0], float(np.max(v))) if c[0] > 0 else float(np.max(v)) * 1.2
    km = max(c[1] * vmax, float(np.median(s)) * 0.1)
    return np.array([vmax, km])


def michaelis_menten(b, s):
    return b[0] * s / (b[1] + s)


def arrhenius(b, T):
    """k = A exp(-Ea / (R T)) with b = (ln A, Ea in J/mol); parametrised in ln A for conditioning."""
    return np.exp(np.clip(b[0] - b[1] / (8.314462618 * T), -500.0, 500.0))


def logistic_growth(b, t):
    z = np.clip(-b[1] * (t - b[2]), -500.0, 500.0)
    return b[0] / (1.0 + np.exp(z))


def nelder_mead(fun, x0, max_iter: int = 2000, tol: float = 1e-10, step: float = 0.1) -> dict:
    """Nelder-Mead simplex minimiser (reflection, expansion, contraction, shrink); a dependency-free
    optimiser for likelihoods with a handful of parameters."""
    x0 = np.asarray(x0, float)
    if x0.ndim == 0:
        x0 = x0.reshape(1)
    n = len(x0)
    pts = [x0] + [x0 + step * max(1.0, abs(x0[i])) * np.eye(n)[i] for i in range(n)]
    vals = [float(fun(p)) for p in pts]
    it = 0
    for it in range(max_iter):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol * (1.0 + abs(vals[0])) and float(
            np.max(np.abs(np.array(pts[1:]) - pts[0]))
        ) < tol * (1.0 + float(np.max(np.abs(pts[0])))):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = float(fun(xr))
        if fr < vals[0]:
            xe = c + 2.0 * (c - pts[-1])
            fe = float(fun(xe))
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * ((xr if fr < vals[-1] else pts[-1]) - c)
            fc = float(fun(xc))
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [float(fun(p)) for p in pts[1:]]
    i = int(np.argmin(vals))
    return {"x": pts[i], "fun": vals[i], "iterations": it + 1}
