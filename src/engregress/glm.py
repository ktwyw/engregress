"""Generalised linear models by iteratively reweighted least squares: logistic (logit and probit links),
Poisson with log link, negative binomial with dispersion theta estimated by maximum likelihood, gamma, and
Gaussian families. Deviance, Pearson chi-square, overdispersion, AIC/BIC, Wald and likelihood-ratio tests,
the Hosmer-Lemeshow test, tie-exact ROC curves and AUC, confusion matrices, and odds/rate ratios.

>>> import numpy as np
>>> from engregress import glm, linear as lm
>>> g = np.random.default_rng(0); x = g.normal(size=300); p = 1 / (1 + np.exp(-(0.5 + 1.5 * x)))
>>> r = glm.fit(lm.design(x), (g.random(300) < p).astype(float), "binomial")
>>> bool(abs(r["coef"][1] - 1.5) < 0.5)
True
"""

from __future__ import annotations

import math

import numpy as np

from . import linear as lm
from .special import chi2_sf, norm_cdf, norm_pdf, norm_ppf
from .transforms import expit

_LGAMMA = np.vectorize(math.lgamma)


def _digamma_scalar(z: float) -> float:
    """Exact float64 digamma psi(z) = d/dz ln Gamma(z) for z > 0 via recurrence + Bernoulli asymptotics."""
    acc = 0.0
    while z < 10.0:
        acc -= 1.0 / z
        z += 1.0
    inv = 1.0 / z
    inv2 = inv * inv
    return (
        acc
        + math.log(z)
        - 0.5 * inv
        - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - 5.0 * inv2 / 660.0))))
    )


def _trigamma_scalar(z: float) -> float:
    """Exact float64 trigamma psi_1(z) = d^2/dz^2 ln Gamma(z) for z > 0 via recurrence + Bernoulli asymptotics."""
    acc = 0.0
    while z < 10.0:
        acc += 1.0 / (z * z)
        z += 1.0
    inv = 1.0 / z
    inv2 = inv * inv
    return (
        acc
        + inv
        + 0.5 * inv2
        + inv * inv2 * (1.0 / 6.0 - inv2 * (1.0 / 30.0 - inv2 * (1.0 / 42.0 - inv2 * (1.0 / 30.0 - 5.0 * inv2 / 66.0))))
    )


_DIGAMMA = np.vectorize(_digamma_scalar)
_TRIGAMMA = np.vectorize(_trigamma_scalar)


def _gamma_mle_shape(deviance: float, n: int) -> float:
    """Solve ln(k) - psi(k) = deviance / (2 n) for the Gamma MLE shape k = 1 / phi_MLE."""
    delta = max(0.0, deviance / (2.0 * n))
    if delta <= 1e-14:
        return 1e14
    k = (1.0 + math.sqrt(1.0 + 4.0 * delta / 3.0)) / (4.0 * delta)
    for _ in range(10):
        f = math.log(k) - _digamma_scalar(k) - delta
        df = 1.0 / k - _trigamma_scalar(k)
        step = f / df if abs(df) > 1e-300 else 0.0
        k_new = k - step
        k = k_new if k_new > 0.0 else 0.5 * k
        if abs(step) <= 1e-13 * k:
            break
    return k


class Family:
    def __init__(self, name: str, link: str = "canonical"):
        self.name = name
        self.link = (
            {"binomial": "logit", "poisson": "log", "negbin": "log", "gaussian": "identity", "gamma": "log"}[name]
            if link == "canonical"
            else link
        )
        if self.link not in ("logit", "probit", "log", "identity"):
            raise ValueError(f"Unsupported link {self.link!r}")

    def linkinv(self, eta):
        eta = np.asarray(eta, float)
        if self.link == "logit":
            return np.asarray(expit(eta), float)
        if self.link == "probit":
            return np.asarray(norm_cdf(eta), float)
        if self.link == "log":
            return np.exp(np.clip(eta, -500.0, 500.0))
        return eta

    def dmu_deta(self, eta):
        eta = np.asarray(eta, float)
        if self.link == "logit":
            m = self.linkinv(eta)
            return m * (1.0 - m)
        if self.link == "probit":
            return np.asarray(norm_pdf(eta), float)
        if self.link == "log":
            return np.exp(np.clip(eta, -500.0, 500.0))
        return np.ones_like(eta)

    def linkfun(self, mu):
        mu = np.asarray(mu, float)
        if self.link == "logit":
            mc = np.clip(mu, 1e-15, 1.0 - 1e-15)
            return np.log(mc) - np.log1p(-mc)
        if self.link == "probit":
            return np.asarray(norm_ppf(np.clip(mu, 1e-15, 1.0 - 1e-15)), float)
        if self.link == "log":
            return np.log(np.maximum(mu, 1e-300))
        return mu

    def variance(self, mu, theta=None):
        if self.name == "binomial":
            return mu * (1.0 - mu)
        if self.name == "poisson":
            return mu
        if self.name == "negbin":
            return mu + (mu**2) / theta
        if self.name == "gamma":
            return mu**2
        return np.ones_like(mu)

    def deviance_terms(self, y, mu, theta=None):
        y = np.asarray(y, float)
        mu = np.asarray(mu, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.name == "binomial":
                mc = np.clip(mu, 1e-15, 1.0 - 1e-15)
                y_pos = np.where(y > 0.0, y, 1.0)
                y_one = np.where(y < 1.0, 1.0 - y, 1.0)
                t1 = np.where(y > 0.0, y * np.log(y_pos / mc), 0.0)
                t2 = np.where(y < 1.0, (1.0 - y) * np.log(y_one / (1.0 - mc)), 0.0)
                return 2.0 * (t1 + t2)
            if self.name == "poisson":
                mc = np.maximum(mu, 1e-300)
                y_pos = np.where(y > 0.0, y, 1.0)
                return 2.0 * (np.where(y > 0.0, y * np.log(y_pos / mc), 0.0) - (y - mu))
            if self.name == "negbin":
                mc = np.maximum(mu, 1e-300)
                y_pos = np.where(y > 0.0, y, 1.0)
                return 2.0 * (
                    np.where(y > 0.0, y * np.log(y_pos / mc), 0.0)
                    - (y + theta) * np.log((y + theta) / (mc + theta))
                )
            if self.name == "gamma":
                mc = np.maximum(mu, 1e-300)
                yc = np.maximum(y, 1e-300)
                return 2.0 * (-np.log(yc / mc) + (y - mc) / mc)
            return (y - mu) ** 2

    def loglik(self, y, mu, theta=None, scale=1.0):
        y = np.asarray(y, float)
        mu = np.asarray(mu, float)
        if self.name == "binomial":
            mc = np.clip(mu, 1e-15, 1.0 - 1e-15)
            return float(np.sum(np.where(y > 0, y * np.log(mc), 0.0) + np.where(y < 1, (1.0 - y) * np.log1p(-mc), 0.0)))
        if self.name == "poisson":
            mc = np.maximum(mu, 1e-300)
            return float(np.sum(np.where(y > 0, y * np.log(mc), 0.0) - mu - _LGAMMA(y + 1.0)))
        if self.name == "negbin":
            mc = np.maximum(mu, 1e-300)
            return float(
                np.sum(
                    _LGAMMA(y + theta)
                    - math.lgamma(theta)
                    - _LGAMMA(y + 1.0)
                    - theta * np.log1p(mc / theta)
                    + np.where(y > 0, y * np.log(mc / (theta + mc)), 0.0)
                )
            )
        if self.name == "gamma":
            k = 1.0 / max(scale, 1e-15)
            mc = np.maximum(mu, 1e-300)
            return float(np.sum(k * np.log(k * y / mc) - k * y / mc - np.log(y) - math.lgamma(k)))
        n = len(y)
        if scale <= 0.0:
            return math.inf
        return -0.5 * n * (math.log(2.0 * math.pi * scale) + 1.0)


def fit(
    X,
    y,
    family: str = "binomial",
    link: str = "canonical",
    theta: float | None = None,
    offset=None,
    max_iter: int = 100,
    tol: float = 1e-10,
    names=None,
    level: float = 0.95,
    _compute_null: bool = True,
) -> dict:
    """IRLS: working response z = (eta_full - offset) + (y - mu)/mu', weights w = mu'^2 / V(mu), weighted least
    squares to convergence. For 'negbin' with theta=None, theta is estimated by alternating with its ML score."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    fam = Family(family, link)
    if family == "gamma" and np.any(y <= 0.0):
        raise ValueError("Gamma GLM requires strictly positive y > 0")
    if family in ("poisson", "negbin") and np.any(y < 0.0):
        raise ValueError(f"{family} GLM requires non-negative counts y >= 0")
    n, p = X.shape
    mu = {
        "binomial": np.clip((y + 0.5) / 2.0, 0.05, 0.95),
        "poisson": np.maximum(y, 0.0) + 0.1,
        "negbin": np.maximum(y, 0.0) + 0.1,
        "gamma": np.maximum(y, 1e-6),
        "gaussian": y.copy(),
    }[family]
    eta = fam.linkfun(mu) - off
    th = theta if theta is not None else (1.0 if family == "negbin" else None)
    it = 0
    for it in range(max_iter):
        eta_full = np.clip(eta + off, -30.0, 30.0) if family != "gaussian" or fam.link != "identity" else (eta + off)
        mu = fam.linkinv(eta_full)
        if family == "binomial":
            mu = np.clip(mu, 1e-10, 1.0 - 1e-10)
        d = fam.dmu_deta(eta_full)
        d_safe = np.where(np.abs(d) > 1e-15, d, np.where(d >= 0, 1e-15, -1e-15))
        w = np.maximum((d_safe**2) / np.maximum(fam.variance(mu, th), 1e-30), 1e-15)
        z = (eta_full - off) + (y - mu) / d_safe
        sw = np.sqrt(w)
        b = np.linalg.lstsq(sw[:, None] * X, sw * z, rcond=None)[0]
        eta_new = X @ b
        if family == "negbin" and theta is None:
            eta_full_new = np.clip(eta_new + off, -30.0, 30.0)
            th = _estimate_theta(y, fam.linkinv(eta_full_new), th)
        converged = float(np.max(np.abs(eta_new - eta))) < tol * (1.0 + float(np.max(np.abs(eta))))
        eta = eta_new
        if converged:
            break

    eta_full = np.clip(eta + off, -30.0, 30.0) if family != "gaussian" or fam.link != "identity" else (eta + off)
    mu = fam.linkinv(eta_full)
    if family == "binomial":
        mu = np.clip(mu, 1e-10, 1.0 - 1e-10)
    d = fam.dmu_deta(eta_full)
    w = np.maximum((d**2) / np.maximum(fam.variance(mu, th), 1e-30), 1e-15)
    dev = float(np.sum(fam.deviance_terms(y, mu, th)))
    pearson = float(np.sum((y - mu) ** 2 / np.maximum(fam.variance(mu, th), 1e-30)))
    df = n - p
    scale = 1.0 if family in ("binomial", "poisson", "negbin") else (pearson / df if df > 0 else math.nan)
    Xw = np.sqrt(w)[:, None] * X
    try:
        XtWX_inv = lm.solve_ls(Xw, np.zeros(n))["XtX_inv"]
    except np.linalg.LinAlgError:
        XtWX_inv = np.linalg.pinv(Xw.T @ Xw)
    vcov = scale * XtWX_inv
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        zstat = np.where(se > 0, b / se, np.where(b == 0, 0.0, np.sign(b) * np.inf))
    q = float(norm_ppf(0.5 + level / 2.0))

    if family == "gaussian":
        ll_scale = dev / n
    elif family == "gamma":
        ll_scale = 1.0 / _gamma_mle_shape(dev, n)
    else:
        ll_scale = scale
    ll = fam.loglik(y, mu, th, ll_scale)
    k = p + (1 if (family == "negbin" and theta is None) or family == "gamma" else 0)

    if _compute_null:
        has_const = lm._has_constant_column(X)
        has_off = offset is not None and bool(np.any(off != 0.0))
        if not has_const:
            mu0 = fam.linkinv(np.clip(off, -30.0, 30.0) if family != "gaussian" else off)
            if family == "binomial":
                mu0 = np.clip(mu0, 1e-10, 1.0 - 1e-10)
        elif not has_off:
            ym = float(y.mean())
            if family in ("poisson", "negbin") and ym == 0.0:
                mu0 = np.zeros(n)
            else:
                mu0 = np.full(n, ym)
        elif family in ("poisson", "negbin") and fam.link == "log":
            ysum = float(y.sum())
            if ysum == 0.0:
                mu0 = np.zeros(n)
            else:
                mu0 = np.exp(off) * (ysum / float(np.sum(np.exp(off))))
        else:
            r0 = fit(
                np.ones((n, 1)),
                y,
                family=family,
                link=link,
                theta=th,
                offset=off,
                max_iter=max_iter,
                tol=tol,
                _compute_null=False,
            )
            mu0 = r0["fitted"]
        null_dev = float(np.sum(fam.deviance_terms(y, mu0, th)))
    else:
        null_dev = math.nan

    return {
        "coef": b,
        "se": se,
        "z": zstat,
        "p": 2.0 * np.asarray(norm_cdf(-np.abs(zstat)), float),
        "ci": np.column_stack([b - q * se, b + q * se]),
        "vcov": vcov,
        "fitted": mu,
        "eta": eta_full,
        "resid_response": y - mu,
        "resid_pearson": (y - mu) / np.sqrt(np.maximum(fam.variance(mu, th), 1e-30)),
        "resid_deviance": np.sign(y - mu) * np.sqrt(np.maximum(fam.deviance_terms(y, mu, th), 0.0)),
        "deviance": dev,
        "null_deviance": null_dev,
        "pearson_chi2": pearson,
        "df_resid": df,
        "dispersion": pearson / df if df > 0 else math.nan,
        "scale": scale,
        "loglik": ll,
        "aic": -2.0 * ll + 2.0 * k,
        "bic": -2.0 * ll + math.log(n) * k,
        "theta": th,
        "iterations": it + 1,
        "family": family,
        "link": fam.link,
        "n": n,
        "n_params": p,
        "X": X,
        "y": y,
        "offset": off,
        "names": list(names) if names else [f"x{j}" for j in range(p)],
        "weights": w,
        "pseudo_r2": (
            (1.0 - dev / null_dev)
            if (null_dev > 0.0 and not math.isnan(null_dev))
            else (1.0 if dev == 0.0 else math.nan)
        ),
    }


def _estimate_theta(y, mu, theta0: float, max_iter: int = 50) -> float:
    """Safeguarded Newton on log(theta) using exact analytic digamma/trigamma score and curvature."""
    y = np.asarray(y, float)
    mu = np.maximum(np.asarray(mu, float), 1e-300)
    th = float(np.clip(theta0, 1e-4, 1e8))
    for _ in range(max_iter):
        u = float(np.sum(_DIGAMMA(y + th) - _digamma_scalar(th) - np.log1p(mu / th) - (y - mu) / (mu + th)))
        h = float(
            np.sum(
                _TRIGAMMA(y + th)
                - _trigamma_scalar(th)
                + mu / (th * (mu + th))
                + (y - mu) / ((mu + th) ** 2)
            )
        )
        # Newton step on tau = log(theta): g_tau = th * u, H_tau = th * u + th^2 * h
        g_tau = th * u
        h_tau = g_tau + (th * th) * h
        if h_tau < -1e-12:
            d_tau = np.clip(-g_tau / h_tau, -2.0, 2.0)
        else:
            d_tau = 0.5 * np.sign(g_tau)
        th_new = float(np.clip(th * math.exp(float(d_tau)), 1e-4, 1e8))
        if abs(th_new - th) <= 1e-9 * th:
            return th_new
        th = th_new
    return th


def predict(r: dict, X_new, offset=None, response: bool = True, level: float = 0.95) -> dict:
    """Linear predictor with its Wald interval, mapped through the inverse link when response=True."""
    Xn = np.asarray(X_new, float)
    if Xn.ndim == 1:
        Xn = Xn[None, :] if len(Xn) == len(r["coef"]) else Xn[:, None]
    off = np.zeros(len(Xn)) if offset is None else np.asarray(offset, float)
    eta = Xn @ r["coef"] + off
    se = np.sqrt(np.maximum(np.sum((Xn @ r["vcov"]) * Xn, axis=1), 0.0))
    q = float(norm_ppf(0.5 + level / 2.0))
    fam = Family(r["family"], r["link"])
    lo, hi = eta - q * se, eta + q * se
    if response:
        return {
            "mean": fam.linkinv(eta),
            "ci": np.column_stack([fam.linkinv(lo), fam.linkinv(hi)]),
            "eta": eta,
            "se_eta": se,
        }
    return {"mean": eta, "ci": np.column_stack([lo, hi]), "se_eta": se}


def lr_test(reduced: dict, full: dict) -> dict:
    """Likelihood-ratio test 2 (ll_full - ll_reduced) ~ chi-square(difference in parameters)."""
    df = full["n_params"] - reduced["n_params"]
    if df <= 0:
        raise ValueError("full model must have strictly more parameters than reduced model")
    stat = max(0.0, 2.0 * (full["loglik"] - reduced["loglik"]))
    return {"LR": stat, "df": df, "p": float(chi2_sf(stat, df))}


def wald_test(r: dict, idx) -> dict:
    """Wald chi-square test that the coefficients at `idx` are jointly zero."""
    idx = list(np.atleast_1d(idx))
    if len(idx) == 0 or len(set(idx)) != len(idx):
        raise ValueError("idx must be a non-empty sequence of distinct parameter indices")
    b = r["coef"][idx]
    V = r["vcov"][np.ix_(idx, idx)]
    if np.linalg.matrix_rank(V) < len(idx):
        raise np.linalg.LinAlgError("Selected parameter covariance submatrix is singular")
    stat = max(0.0, float(b @ np.linalg.solve(V, b)))
    return {"W": stat, "df": len(idx), "p": float(chi2_sf(stat, len(idx)))}


def ratios(r: dict) -> dict:
    """exp(coef) with intervals: odds ratios (logit), rate ratios (log link)."""
    return {"ratio": np.exp(r["coef"]), "ci": np.exp(r["ci"]), "names": r["names"]}


def hosmer_lemeshow(y, p, groups: int = 10) -> dict:
    """Goodness of fit for binary outcomes: observed vs expected counts in probability quantile bins.
    Groups tied probabilities deterministically so the statistic is invariant to row permutation."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if groups < 3:
        raise ValueError("Hosmer-Lemeshow requires groups >= 3")
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, groups + 1)))
    if len(edges) <= 3:
        # Fallback for severely discrete probabilities: sort by p and average y within tied blocks first
        order = np.lexsort((y, p))
        bins = np.array_split(order, groups)
    else:
        bin_ids = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
        bins = [np.flatnonzero(bin_ids == g_id) for g_id in range(len(edges) - 1) if np.any(bin_ids == g_id)]
    o = np.array([y[b].sum() for b in bins], float)
    e = np.array([p[b].sum() for b in bins], float)
    nb = np.array([len(b) for b in bins], float)
    denom = e * (1.0 - e / np.maximum(nb, 1.0))
    valid = denom > 1e-12
    stat = float(np.sum(((o[valid] - e[valid]) ** 2) / denom[valid]))
    df = max(1, len(bins) - 2)
    return {"H": stat, "df": df, "p": float(chi2_sf(stat, df)), "observed": o, "expected": e, "n": nb.astype(int)}


def roc(y, score) -> dict:
    """Tie-exact ROC curve points and AUC (trapezoidal area equals Mann-Whitney rank AUC identically)."""
    y, s = np.asarray(y, float), np.asarray(score, float)
    n1, n0 = float(np.sum(y == 1)), float(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        raise ValueError("ROC requires at least one positive (y == 1) and one negative (y == 0) observation")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    ys = y[order]
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s) - 1]
    tp = np.cumsum(ys)[distinct]
    fp = np.cumsum(1.0 - ys)[distinct]
    tpr = np.r_[0.0, tp / n1]
    fpr = np.r_[0.0, fp / n0]
    ranks = _average_rank(s)
    auc = float((ranks[y == 1].sum() - n1 * (n1 + 1.0) / 2.0) / (n1 * n0))
    return {"fpr": fpr, "tpr": tpr, "auc": auc}


def _average_rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def confusion(y, p, threshold: float = 0.5) -> dict:
    y, yhat = np.asarray(y, int), (np.asarray(p, float) >= threshold).astype(int)
    tp, tn = int(np.sum((y == 1) & (yhat == 1))), int(np.sum((y == 0) & (yhat == 0)))
    fp, fn = int(np.sum((y == 0) & (yhat == 1))), int(np.sum((y == 1) & (yhat == 0)))
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / len(y),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "precision": tp / max(tp + fp, 1),
    }


def dispersion_test(r: dict) -> dict:
    """Pearson chi-square / df for Poisson fits; far above 1 means overdispersion (negative binomial or
    quasi-Poisson needed). Also returns the quasi-Poisson standard errors (sqrt(dispersion) x se)."""
    phi = r["dispersion"]
    return {
        "dispersion": phi,
        "p": float(chi2_sf(r["pearson_chi2"], r["df_resid"])),
        "quasi_se": r["se"] * math.sqrt(max(phi, 0.0)),
    }
