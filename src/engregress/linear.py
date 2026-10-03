"""The linear model y = X b + e, fitted by least squares, with its inference.

``fit`` solves the normal equations through a QR factorisation (never by inverting X'X), returning the
coefficients, their covariance, standard errors, t statistics and p-values, confidence intervals, residual
variance, R-squared and adjusted R-squared, the F test against the intercept-only model, the hat-matrix
diagonal (leverage), log-likelihood, AIC and BIC (with k = number of coefficients, the statsmodels convention;
R counts sigma as well and reports values larger by 2 and log n). ``predict`` gives fitted values with
confidence bands for the mean response and prediction bands for new observations. ``anova`` builds the
sequential (type I) table, ``nested_f`` compares two nested fits, and ``linear_hypothesis`` tests R b = r for
any restriction matrix. ``wls`` is weighted least squares by rescaling. Design helpers build intercepts,
dummies, polynomials and interactions so that every notebook can see the matrix it fits.

>>> import numpy as np
>>> from engregress import linear as lm
>>> x = np.arange(10.0); y = 2 + 3 * x
>>> r = lm.fit(lm.design(x), y)
>>> r["coef"].round(6).tolist()
[2.0, 3.0]
"""

from __future__ import annotations

import math

import numpy as np

from .special import f_sf, t_ppf, t_sf

# --------------------------------------------------------------------------------------------- design matrices


def add_constant(X) -> np.ndarray:
    """Prepend a column of ones."""
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    return np.column_stack([np.ones(len(X)), X])


def design(*columns, intercept: bool = True, names=None) -> np.ndarray:
    """Design matrix from 1-D predictor arrays (and 2-D blocks), with an intercept first by default."""
    cols = []
    for c in columns:
        c = np.asarray(c, float)
        cols.append(c[:, None] if c.ndim == 1 else c)
    X = np.hstack(cols) if cols else np.zeros((0, 0))
    return add_constant(X) if intercept else X


def dummies(categories, drop_first: bool = True, levels=None) -> tuple[np.ndarray, list]:
    """Indicator columns for a categorical variable (treatment coding: the first level is the reference)."""
    cats = np.asarray(categories)
    levels = list(levels) if levels is not None else sorted(set(cats.tolist()))
    use = levels[1:] if drop_first else levels
    return np.column_stack([(cats == lv).astype(float) for lv in use]), use


def polynomial(x, degree: int, orthogonal: bool = False) -> np.ndarray:
    """Columns x, x^2, ..., x^degree (without the intercept); orthogonal=True returns the QR-orthogonalised
    (Legendre-like) columns, which are numerically stable and give uncorrelated coefficients."""
    x = np.asarray(x, float)
    P = np.column_stack([x**k for k in range(1, degree + 1)])
    if orthogonal:
        Q, _ = np.linalg.qr(np.column_stack([np.ones_like(x), P]))
        return Q[:, 1:]
    return P


def interaction(a, b) -> np.ndarray:
    """Element-wise products of the columns of a and b (a:b)."""
    A, B = np.atleast_2d(np.asarray(a, float).T).T, np.atleast_2d(np.asarray(b, float).T).T
    return np.column_stack([A[:, i] * B[:, j] for i in range(A.shape[1]) for j in range(B.shape[1])])


def standardize(X, ddof: int = 1) -> dict:
    """Centre and scale columns; returns the array and the means/scales needed to transform back."""
    X = np.asarray(X, float)
    mu, sd = X.mean(axis=0), X.std(axis=0, ddof=ddof)
    sd = np.where(sd == 0, 1.0, sd)
    return {"X": (X - mu) / sd, "mean": mu, "scale": sd}


# --------------------------------------------------------------------------------------------- fitting


def solve_ls(X, y) -> dict:
    """Least squares by thin QR: X = Q R, b = R^-1 Q' y. Also returns (X'X)^-1 from R and the rank."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    Q, R = np.linalg.qr(X)
    rank = int(np.sum(np.abs(np.diag(R)) > np.abs(R).max() * max(X.shape) * np.finfo(float).eps))
    if rank < X.shape[1]:
        raise np.linalg.LinAlgError(f"design matrix is rank deficient (rank {rank} < {X.shape[1]} columns)")
    b = np.linalg.solve(R, Q.T @ y)
    Rinv = np.linalg.solve(R, np.eye(len(R)))
    return {"coef": b, "XtX_inv": Rinv @ Rinv.T, "Q": Q, "R": R, "rank": rank}


def fit(X, y, names=None, level: float = 0.95) -> dict:
    """Ordinary least squares with full inference. X must include its intercept column if one is wanted
    (``design`` adds it). R-squared uses the centred total sum of squares when X has a constant column."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, p = X.shape
    s = solve_ls(X, y)
    b = s["coef"]
    fitted = X @ b
    resid = y - fitted
    df = n - p
    rss = float(resid @ resid)
    sigma2 = rss / df if df > 0 else math.nan
    vcov = sigma2 * s["XtX_inv"]
    se = np.sqrt(np.diag(vcov))
    t = b / se
    pv = 2 * t_sf(np.abs(t), df)
    q = t_ppf(0.5 + level / 2, df) if df > 0 else math.nan
    has_const = bool(np.any(np.all(np.isclose(X, X[0]), axis=0) & (X[0] != 0)))
    tss = float(np.sum((y - y.mean()) ** 2)) if has_const else float(y @ y)
    r2 = 1 - rss / tss if tss > 0 else math.nan
    k = p - 1 if has_const else p
    adj = 1 - (1 - r2) * (n - (1 if has_const else 0)) / df if df > 0 else math.nan
    f = ((tss - rss) / k) / sigma2 if k > 0 and df > 0 else math.nan
    hat = np.sum(s["Q"] ** 2, axis=1)
    ll = -0.5 * n * (math.log(2 * math.pi * rss / n) + 1)
    return {
        "coef": b,
        "se": se,
        "t": t,
        "p": pv,
        "ci": np.column_stack([b - q * se, b + q * se]),
        "vcov": vcov,
        "XtX_inv": s["XtX_inv"],
        "fitted": fitted,
        "resid": resid,
        "sigma": math.sqrt(sigma2),
        "sigma2": sigma2,
        "df_resid": df,
        "df_model": k,
        "rss": rss,
        "tss": tss,
        "r2": r2,
        "adj_r2": adj,
        "f": f,
        "f_p": float(f_sf(f, k, df)) if k > 0 else math.nan,
        "hat": hat,
        "loglik": ll,
        "aic": -2 * ll + 2 * p,
        "bic": -2 * ll + math.log(n) * p,
        "n": n,
        "n_params": p,
        "names": list(names) if names is not None else [f"x{j}" for j in range(p)],
        "X": X,
        "y": y,
        "level": level,
    }


def wls(X, y, weights, names=None, level: float = 0.95) -> dict:
    """Weighted least squares: minimise sum w_i e_i^2 by fitting sqrt(w) X and sqrt(w) y. Fitted values and
    residuals are returned on the original scale; the hat diagonal, sigma and `resid_weighted` belong to the
    weighted problem, which is what the diagnostics module uses for a WLS fit."""
    w = np.sqrt(np.asarray(weights, float))
    r = fit(w[:, None] * np.asarray(X, float), w * np.asarray(y, float), names, level)
    r["resid_weighted"] = r["resid"]  # sqrt(w) e: the residuals of the transformed problem, used by the diagnostics
    r["fitted"] = np.asarray(X, float) @ r["coef"]
    r["resid"] = np.asarray(y, float) - r["fitted"]
    r["weights"] = np.asarray(weights, float)
    return r


def summary(r: dict) -> str:
    """A printable coefficient table."""
    lines = [f"{'':<14}{'coef':>12}{'se':>12}{'t':>10}{'p':>10}{'ci low':>12}{'ci high':>12}"]
    for nm, b, se, t, p, (lo, hi) in zip(r["names"], r["coef"], r["se"], r["t"], r["p"], r["ci"]):
        lines.append(f"{nm:<14}{b:>12.5g}{se:>12.3g}{t:>10.3f}{p:>10.4f}{lo:>12.5g}{hi:>12.5g}")
    lines.append(
        f"n = {r['n']}, p = {r['n_params']}, sigma = {r['sigma']:.5g}, R2 = {r['r2']:.4f}, "
        f"adj R2 = {r['adj_r2']:.4f}, F = {r['f']:.4g} (p = {r['f_p']:.3g}), AIC = {r['aic']:.2f}"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- prediction


def predict(r: dict, X_new, level: float = 0.95) -> dict:
    """Mean response with its confidence band and the prediction band for a new observation."""
    Xn = np.atleast_2d(np.asarray(X_new, float))
    mean = Xn @ r["coef"]
    var_mean = np.sum((Xn @ r["vcov"]) * Xn, axis=1)
    q = t_ppf(0.5 + level / 2, r["df_resid"])
    se_mean = np.sqrt(var_mean)
    se_pred = np.sqrt(var_mean + r["sigma2"])
    return {
        "mean": mean,
        "se_mean": se_mean,
        "ci": np.column_stack([mean - q * se_mean, mean + q * se_mean]),
        "pi": np.column_stack([mean - q * se_pred, mean + q * se_pred]),
    }


# --------------------------------------------------------------------------------------------- tests


def anova(X, y, names=None, groups=None) -> dict:
    """Sequential (type I) ANOVA: the reduction in RSS from adding each term in order. `groups` lists the
    column indices of each term (default: one term per non-intercept column)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, p = X.shape
    if groups is None:
        groups = [[j] for j in range(1, p)]
    cols = [0]
    rss_prev = float(np.sum((y - y.mean()) ** 2))
    rows = []
    full = fit(X, y)
    for g, term in enumerate(groups):
        cols = cols + list(term)
        rss = fit(X[:, cols], y)["rss"]
        ss = rss_prev - rss
        dfk = len(term)
        rows.append(
            {
                "term": names[g] if names else f"term{g + 1}",
                "df": dfk,
                "ss": ss,
                "ms": ss / dfk,
                "F": (ss / dfk) / full["sigma2"],
                "p": float(f_sf((ss / dfk) / full["sigma2"], dfk, full["df_resid"])),
            }
        )
        rss_prev = rss
    rows.append(
        {
            "term": "residual",
            "df": full["df_resid"],
            "ss": full["rss"],
            "ms": full["sigma2"],
            "F": math.nan,
            "p": math.nan,
        }
    )
    return {"table": rows, "rss": full["rss"]}


def anova_table(a: dict) -> str:
    lines = [f"{'term':<14}{'df':>5}{'SS':>14}{'MS':>14}{'F':>10}{'p':>10}"]
    for row in a["table"]:
        f = f"{row['F']:>10.3f}" if not math.isnan(row["F"]) else f"{'':>10}"
        pp = f"{row['p']:>10.4f}" if not math.isnan(row["p"]) else f"{'':>10}"
        lines.append(f"{row['term']:<14}{row['df']:>5}{row['ss']:>14.5g}{row['ms']:>14.5g}{f}{pp}")
    return "\n".join(lines)


def nested_f(reduced: dict, full: dict) -> dict:
    """Extra-sum-of-squares F test of a reduced model against a full one that contains it."""
    df1 = reduced["df_resid"] - full["df_resid"]
    f = ((reduced["rss"] - full["rss"]) / df1) / full["sigma2"]
    return {"F": f, "df1": df1, "df2": full["df_resid"], "p": float(f_sf(f, df1, full["df_resid"]))}


def linear_hypothesis(r: dict, Rmat, rvec=None) -> dict:
    """General linear hypothesis R b = r: F = (Rb - r)' [R (X'X)^-1 R']^-1 (Rb - r) / (q sigma^2)."""
    Rm = np.atleast_2d(np.asarray(Rmat, float))
    rv = np.zeros(len(Rm)) if rvec is None else np.asarray(rvec, float)
    d = Rm @ r["coef"] - rv
    M = Rm @ r["XtX_inv"] @ Rm.T
    q = len(Rm)
    f = float(d @ np.linalg.solve(M, d) / (q * r["sigma2"]))
    return {"F": f, "df1": q, "df2": r["df_resid"], "p": float(f_sf(f, q, r["df_resid"]))}


def contrast(r: dict, c, level: float = 0.95) -> dict:
    """Estimate c'b with its standard error, t test and confidence interval."""
    c = np.asarray(c, float)
    est = float(c @ r["coef"])
    se = float(math.sqrt(c @ r["vcov"] @ c))
    t = est / se
    q = t_ppf(0.5 + level / 2, r["df_resid"])
    return {
        "estimate": est,
        "se": se,
        "t": t,
        "p": float(2 * t_sf(abs(t), r["df_resid"])),
        "ci": (est - q * se, est + q * se),
    }


def partial_r2(reduced: dict, full: dict) -> float:
    """Fraction of the reduced model's residual variation explained by the extra terms."""
    return 1 - full["rss"] / reduced["rss"]
