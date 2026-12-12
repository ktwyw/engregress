"""The linear model y = X b + e, fitted by least squares, with its inference.

``fit`` solves the normal equations through a QR factorisation (never by inverting X'X), returning the
coefficients, their covariance, standard errors, t statistics and p-values, confidence intervals, residual
variance, R-squared and adjusted R-squared, the F test against the intercept-only model, the hat-matrix
diagonal (leverage), log-likelihood, AIC and BIC (with k = number of regression coefficients, the statsmodels
convention; R counts sigma as well and reports values larger by 2 and log n). ``predict`` gives fitted values
with confidence bands for the mean response and prediction bands for new observations (accepting ``weights``
for heteroscedastic WLS prediction intervals). ``anova`` builds the sequential (Type I) table, ``nested_f``
compares two nested fits, and ``linear_hypothesis`` tests R b = r for any full-row-rank restriction matrix.
``wls`` performs weighted least squares with weighted centred R-squared and the exact Gaussian weight
Jacobian in ``loglik``/``aic``/``bic``.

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


def polynomial(
    x, degree: int | None = None, orthogonal: bool = False, basis: dict | None = None, return_basis: bool = False
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Columns x, x^2, ..., x^degree (without the intercept).

    When ``orthogonal=True``, constructs orthonormal polynomial columns via the three-term Stieltjes
    recurrence so ``P.T @ P == I`` on training ``x`` and the exact same basis can be evaluated at new points
    ``x_new`` by passing ``basis`` from ``polynomial(x_train, degree, orthogonal=True, return_basis=True)``.
    """
    if basis is not None:
        if degree is None:
            degree = int(basis["degree"])
        orthogonal = bool(basis.get("orthogonal", True))
    if degree is None or degree < 1:
        raise ValueError("degree must be at least 1")
    x = np.asarray(x, float).ravel()
    if not orthogonal:
        P = np.column_stack([x**k for k in range(1, degree + 1)])
        return (P, {"orthogonal": False, "degree": degree}) if return_basis else P

    if basis is None:
        n = len(x)
        if n <= degree:
            raise ValueError("orthogonal polynomial requires len(x) > degree")
        q_prev = np.zeros(n)
        q_curr = np.full(n, 1.0 / math.sqrt(n))
        alphas, betas, norms = [], [], []
        cols = []
        for k in range(degree):
            alpha_k = float(np.dot(x * q_curr, q_curr))
            beta_k = 0.0 if k == 0 else norms[-1]
            v = (x - alpha_k) * q_curr - beta_k * q_prev
            # One Modified Gram-Schmidt re-orthogonalisation pass keeps columns orthonormal to ~1e-16
            v -= float(np.dot(v, np.full(n, 1.0 / math.sqrt(n)))) * np.full(n, 1.0 / math.sqrt(n))
            for prev_col in cols:
                v -= float(np.dot(v, prev_col)) * prev_col
            norm_k = float(np.linalg.norm(v))
            if norm_k <= 1e-14:
                raise np.linalg.LinAlgError("x has too few distinct values for the requested polynomial degree")
            q_next = v / norm_k
            alphas.append(alpha_k)
            betas.append(beta_k)
            norms.append(norm_k)
            cols.append(q_next)
            q_prev, q_curr = q_curr, q_next
        P = np.column_stack(cols)
        b_info = {"orthogonal": True, "degree": degree, "n_train": n, "alphas": alphas, "betas": betas, "norms": norms}
        return (P, b_info) if return_basis else P

    n_train = basis["n_train"]
    q_prev = np.zeros_like(x)
    q_curr = np.full_like(x, 1.0 / math.sqrt(n_train))
    cols = []
    for k in range(degree):
        v = (x - basis["alphas"][k]) * q_curr - basis["betas"][k] * q_prev
        q_next = v / basis["norms"][k]
        cols.append(q_next)
        q_prev, q_curr = q_curr, q_next
    P = np.column_stack(cols)
    return (P, basis) if return_basis else P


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


def _has_constant_column(X: np.ndarray) -> bool:
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        return False
    return bool(np.any(np.all(np.isclose(X, X[0], rtol=1e-12, atol=1e-12), axis=0) & (X[0] != 0)))


# --------------------------------------------------------------------------------------------- fitting


def solve_ls(X, y) -> dict:
    """Least squares by thin QR: X = Q R, b = R^-1 Q' y. Also returns (X'X)^-1 from R and the rank."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("Require 2-D X and 1-D y of matching length")
    if X.shape[0] < X.shape[1] or X.shape[1] == 0:
        raise np.linalg.LinAlgError(f"design matrix has shape {X.shape} (require n >= p >= 1)")
    Q, R = np.linalg.qr(X)
    rmax = float(np.abs(R).max()) if R.size else 0.0
    rank = int(np.sum(np.abs(np.diag(R)) > rmax * max(X.shape) * np.finfo(float).eps)) if rmax > 0 else 0
    if rank < X.shape[1]:
        raise np.linalg.LinAlgError(f"design matrix is rank deficient (rank {rank} < {X.shape[1]} columns)")
    b = np.linalg.solve(R, Q.T @ y)
    Rinv = np.linalg.solve(R, np.eye(len(R)))
    return {"coef": b, "XtX_inv": Rinv @ Rinv.T, "Q": Q, "R": R, "rank": rank}


def _fit_whitened(
    X_orig: np.ndarray,
    y_orig: np.ndarray,
    X_white: np.ndarray,
    y_white: np.ndarray,
    const_white: np.ndarray | None = None,
    log_jacobian: float = 0.0,
    names=None,
    level: float = 0.95,
    weights: np.ndarray | None = None,
) -> dict:
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    n, p = X_orig.shape
    s = solve_ls(X_white, y_white)
    b = s["coef"]
    fitted_orig = X_orig @ b
    resid_orig = y_orig - fitted_orig
    resid_white = y_white - X_white @ b
    df = n - p
    rss = float(resid_white @ resid_white)
    sigma2 = rss / df if df > 0 else math.nan
    vcov = sigma2 * s["XtX_inv"]
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0)) if df > 0 else np.full(p, math.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        if df > 0 and sigma2 == 0.0:
            t_stat = np.where(np.abs(b) == 0.0, 0.0, np.sign(b) * np.inf)
            pv = np.where(np.abs(b) == 0.0, 1.0, 0.0)
        elif df > 0:
            t_stat = b / se
            pv = 2.0 * np.asarray(t_sf(np.abs(t_stat), df), float)
        else:
            t_stat = np.full(p, math.nan)
            pv = np.full(p, math.nan)

    q = float(t_ppf(0.5 + level / 2.0, df)) if df > 0 else math.nan
    has_const = _has_constant_column(X_orig)
    if has_const:
        if const_white is None:
            tss = float(np.sum((y_white - y_white.mean()) ** 2))
        else:
            denom = float(const_white @ const_white)
            b0 = float((const_white @ y_white) / denom) if denom > 0 else 0.0
            tss = float(np.sum((y_white - b0 * const_white) ** 2))
    else:
        tss = float(y_white @ y_white)

    if tss > 0.0:
        r2 = 1.0 - rss / tss
    elif rss == 0.0:
        r2 = 1.0
    else:
        r2 = math.nan

    k = p - 1 if has_const else p
    adj = 1.0 - (1.0 - r2) * (n - (1 if has_const else 0)) / df if (df > 0 and not math.isnan(r2)) else math.nan
    if k > 0 and df > 0:
        if sigma2 > 0.0:
            f = max(0.0, ((tss - rss) / k) / sigma2)
            f_p = float(f_sf(f, k, df))
        elif tss > rss:
            f = math.inf
            f_p = 0.0
        else:
            f = math.nan
            f_p = math.nan
    else:
        f = math.nan
        f_p = math.nan

    hat = np.sum(s["Q"] ** 2, axis=1)
    if rss > 0.0:
        ll = -0.5 * n * (math.log(2.0 * math.pi * rss / n) + 1.0) + log_jacobian
        aic = -2.0 * ll + 2.0 * p
        bic = -2.0 * ll + math.log(n) * p
    else:
        ll = math.inf
        aic = -math.inf
        bic = -math.inf

    out = {
        "coef": b,
        "se": se,
        "t": t_stat,
        "p": pv,
        "ci": np.column_stack([b - q * se, b + q * se]),
        "vcov": vcov,
        "XtX_inv": s["XtX_inv"],
        "fitted": fitted_orig,
        "resid": resid_orig,
        "sigma": math.sqrt(sigma2) if df > 0 else math.nan,
        "sigma2": sigma2,
        "df_resid": df,
        "df_model": k,
        "rss": rss,
        "tss": tss,
        "r2": r2,
        "adj_r2": adj,
        "f": f,
        "f_p": f_p,
        "hat": hat,
        "loglik": ll,
        "aic": aic,
        "bic": bic,
        "n": n,
        "n_params": p,
        "has_const": has_const,
        "names": list(names) if names is not None else [f"x{j}" for j in range(p)],
        "X": X_orig,
        "y": y_orig,
        "level": level,
    }
    if X_white is not X_orig:
        out["X_whitened"] = X_white
        out["y_whitened"] = y_white
        out["resid_weighted"] = resid_white
    if weights is not None:
        out["weights"] = weights
    return out


def fit(X, y, names=None, level: float = 0.95) -> dict:
    """Ordinary least squares with full inference. X must include its intercept column if one is wanted
    (``design`` adds it). R-squared uses the centred total sum of squares when X has a constant column."""
    X_arr = np.asarray(X, float)
    y_arr = np.asarray(y, float)
    return _fit_whitened(X_arr, y_arr, X_arr, y_arr, names=names, level=level)


def wls(X, y, weights, names=None, level: float = 0.95) -> dict:
    """Weighted least squares: minimise sum w_i e_i^2 under Var(e_i) = sigma^2 / w_i.

    Fitted values, ``X``, ``y``, and ``resid`` are returned on the original physical scale; ``hat``,
    ``sigma``, ``resid_weighted``, and ``X_whitened`` belong to the whitened problem ``sqrt(w) (y - X b)``;
    ``r2`` and ``tss`` use the weighted centred total sum of squares when ``X`` has an intercept; and
    ``loglik``, ``aic``, and ``bic`` include the Gaussian weight Jacobian ``+0.5 * sum(log(w))`` on the
    original response scale (matching ``statsmodels.WLS``).
    """
    X_arr = np.asarray(X, float)
    y_arr = np.asarray(y, float)
    w_raw = np.asarray(weights, float)
    if w_raw.ndim != 1 or len(w_raw) != len(y_arr) or not np.all(np.isfinite(w_raw)) or np.any(w_raw <= 0.0):
        raise ValueError("weights must be a finite, strictly positive 1-D vector matching len(y)")
    sw = np.sqrt(w_raw)
    log_jac = 0.5 * float(np.sum(np.log(w_raw)))
    return _fit_whitened(
        X_arr,
        y_arr,
        sw[:, None] * X_arr,
        sw * y_arr,
        const_white=sw,
        log_jacobian=log_jac,
        names=names,
        level=level,
        weights=w_raw,
    )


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


def predict(r: dict, X_new, level: float = 0.95, weights=None) -> dict:
    """Mean response with its confidence band and the prediction band for new observations.

    For WLS models with ``Var(e_i) = sigma^2 / w_i``, pass ``weights`` for the new observation(s) so the
    new-observation variance ``sigma^2 / w_new`` is scale-invariant under rescaling of the weights.
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    Xn = np.asarray(X_new, float)
    if Xn.ndim == 1:
        Xn = Xn[None, :] if len(Xn) == len(r["coef"]) else Xn[:, None]
    mean = Xn @ r["coef"]
    var_mean = np.maximum(np.sum((Xn @ r["vcov"]) * Xn, axis=1), 0.0)
    q = float(t_ppf(0.5 + level / 2.0, r["df_resid"]))
    se_mean = np.sqrt(var_mean)
    if weights is not None:
        w_new = np.broadcast_to(np.asarray(weights, float), (len(Xn),))
        if np.any(w_new <= 0.0) or not np.all(np.isfinite(w_new)):
            raise ValueError("weights for predict must be finite and strictly positive")
        var_obs = r["sigma2"] / w_new
    else:
        var_obs = r["sigma2"]
    se_pred = np.sqrt(var_mean + var_obs)
    return {
        "mean": mean,
        "se_mean": se_mean,
        "se_pred": se_pred,
        "ci": np.column_stack([mean - q * se_mean, mean + q * se_mean]),
        "pi": np.column_stack([mean - q * se_pred, mean + q * se_pred]),
    }


# --------------------------------------------------------------------------------------------- tests


def anova(X, y, names=None, groups=None) -> dict:
    """Sequential (type I) ANOVA: the reduction in RSS from adding each term in order. ``groups`` lists the
    column indices of each term (default: one term per non-intercept column when column 0 is an intercept,
    else one term per column starting from the null zero model)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, p = X.shape
    col0_const = p > 0 and bool(np.all(np.isclose(X[:, 0], X[0, 0])) and X[0, 0] != 0)
    if groups is None:
        groups = [[j] for j in range(1 if col0_const else 0, p)]
    cols = [0] if col0_const else []
    rss_prev = float(np.sum((y - y.mean()) ** 2)) if col0_const else float(y @ y)
    rows = []
    full = fit(X, y)
    for g, term in enumerate(groups):
        cols = cols + list(term)
        rss = fit(X[:, cols], y)["rss"]
        ss = max(0.0, rss_prev - rss)
        dfk = len(term)
        f_val = (ss / dfk) / full["sigma2"] if full["sigma2"] > 0 else (math.inf if ss > 0 else math.nan)
        rows.append(
            {
                "term": names[g] if names else f"term{g + 1}",
                "df": dfk,
                "ss": ss,
                "ms": ss / dfk,
                "F": f_val,
                "p": float(f_sf(f_val, dfk, full["df_resid"])) if not math.isnan(f_val) else math.nan,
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
    if df1 <= 0:
        raise ValueError("full model must have strictly more parameters than reduced model")
    ss_diff = max(0.0, reduced["rss"] - full["rss"])
    f = (ss_diff / df1) / full["sigma2"] if full["sigma2"] > 0 else (math.inf if ss_diff > 0 else 0.0)
    return {"F": f, "df1": df1, "df2": full["df_resid"], "p": float(f_sf(f, df1, full["df_resid"]))}


def linear_hypothesis(r: dict, Rmat, rvec=None) -> dict:
    """General linear hypothesis R b = r: F = (Rb - r)' [R (X'X)^-1 R']^-1 (Rb - r) / (q sigma^2)."""
    Rm = np.atleast_2d(np.asarray(Rmat, float))
    q, p_r = Rm.shape
    if q < 1 or p_r != len(r["coef"]):
        raise ValueError(f"Rmat must have shape (q >= 1, {len(r['coef'])}), got {Rm.shape}")
    if np.linalg.matrix_rank(Rm) < q:
        raise np.linalg.LinAlgError("Restriction matrix Rmat does not have full row rank")
    rv = np.zeros(q) if rvec is None else np.asarray(rvec, float).ravel()
    if len(rv) != q:
        raise ValueError("rvec length must equal number of rows in Rmat")
    d = Rm @ r["coef"] - rv
    M = Rm @ r["XtX_inv"] @ Rm.T
    quad = float(d @ np.linalg.solve(M, d))
    f = quad / (q * r["sigma2"]) if r["sigma2"] > 0 else (math.inf if quad > 0 else 0.0)
    return {"F": f, "df1": q, "df2": r["df_resid"], "p": float(f_sf(f, q, r["df_resid"]))}


def contrast(r: dict, c, level: float = 0.95) -> dict:
    """Estimate c'b with its standard error, t test and confidence interval."""
    c = np.asarray(c, float).ravel()
    if len(c) != len(r["coef"]):
        raise ValueError("contrast vector length must match len(r['coef'])")
    est = float(c @ r["coef"])
    se = float(math.sqrt(max(0.0, float(c @ r["vcov"] @ c))))
    t = est / se if se > 0 else (math.copysign(math.inf, est) if est != 0 else 0.0)
    q = float(t_ppf(0.5 + level / 2.0, r["df_resid"]))
    return {
        "estimate": est,
        "se": se,
        "t": t,
        "p": float(2 * t_sf(abs(t), r["df_resid"])),
        "ci": (est - q * se, est + q * se),
    }


def partial_r2(reduced: dict, full: dict) -> float:
    """Fraction of the reduced model's residual variation explained by the extra terms."""
    return 1.0 - full["rss"] / reduced["rss"]
