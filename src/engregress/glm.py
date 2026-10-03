"""Generalised linear models by iteratively reweighted least squares: logistic (logit and probit links),
Poisson with log link, and negative binomial with the dispersion estimated by maximum likelihood.
Deviance, Pearson chi-square, overdispersion, AIC, Wald and likelihood-ratio tests, the Hosmer-Lemeshow
test, ROC curves and AUC, confusion matrices, and odds and rate ratios with intervals.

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

from .special import chi2_sf, norm_cdf, norm_pdf, norm_ppf

_LGAMMA = np.vectorize(math.lgamma)


class Family:
    def __init__(self, name: str, link: str = "canonical"):
        self.name = name
        self.link = (
            {"binomial": "logit", "poisson": "log", "negbin": "log", "gaussian": "identity", "gamma": "log"}[name]
            if link == "canonical"
            else link
        )

    def linkinv(self, eta):
        if self.link == "logit":
            return 1 / (1 + np.exp(-eta))
        if self.link == "probit":
            return norm_cdf(eta)
        if self.link == "log":
            return np.exp(eta)
        return eta

    def dmu_deta(self, eta):
        if self.link == "logit":
            m = self.linkinv(eta)
            return m * (1 - m)
        if self.link == "probit":
            return norm_pdf(eta)
        if self.link == "log":
            return np.exp(eta)
        return np.ones_like(eta)

    def linkfun(self, mu):
        if self.link == "logit":
            return np.log(mu / (1 - mu))
        if self.link == "probit":
            return norm_ppf(mu)
        if self.link == "log":
            return np.log(mu)
        return mu

    def variance(self, mu, theta=None):
        if self.name == "binomial":
            return mu * (1 - mu)
        if self.name == "poisson":
            return mu
        if self.name == "negbin":
            return mu + mu**2 / theta
        if self.name == "gamma":
            return mu**2
        return np.ones_like(mu)

    def deviance_terms(self, y, mu, theta=None):
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.name == "binomial":
                t1 = np.where(y > 0, y * np.log(y / mu), 0.0)
                t2 = np.where(y < 1, (1 - y) * np.log((1 - y) / (1 - mu)), 0.0)
                return 2 * (t1 + t2)
            if self.name == "poisson":
                return 2 * (np.where(y > 0, y * np.log(y / mu), 0.0) - (y - mu))
            if self.name == "negbin":
                return 2 * (np.where(y > 0, y * np.log(y / mu), 0.0) - (y + theta) * np.log((y + theta) / (mu + theta)))
            if self.name == "gamma":
                return 2 * (-np.log(y / mu) + (y - mu) / mu)
            return (y - mu) ** 2

    def loglik(self, y, mu, theta=None, scale=1.0):
        if self.name == "binomial":
            return float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)))
        if self.name == "poisson":
            return float(np.sum(y * np.log(mu) - mu - _LGAMMA(y + 1)))
        if self.name == "negbin":
            return float(
                np.sum(
                    _LGAMMA(y + theta)
                    - _LGAMMA(theta)
                    - _LGAMMA(y + 1)
                    + theta * np.log(theta / (theta + mu))
                    + y * np.log(mu / (theta + mu))
                )
            )
        if self.name == "gamma":
            k = 1 / scale
            return float(np.sum(k * np.log(k * y / mu) - k * y / mu - np.log(y) - math.lgamma(k)))
        n = len(y)
        return -0.5 * n * (math.log(2 * math.pi * scale) + 1)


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
) -> dict:
    """IRLS: working response z = eta + (y - mu)/mu', weights w = mu'^2 / V(mu), weighted least squares to
    convergence. For 'negbin' with theta=None, theta is estimated by alternating with its ML score."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    fam = Family(family, link)
    n, p = X.shape
    mu = {"binomial": (y + 0.5) / 2, "poisson": y + 0.1, "negbin": y + 0.1, "gamma": y, "gaussian": y}[family]
    if family == "binomial":
        mu = np.clip(mu, 0.05, 0.95)
    eta = fam.linkfun(mu) - off
    th = theta if theta is not None else (1.0 if family == "negbin" else None)
    for it in range(max_iter):
        if True:
            eta = np.clip(eta, -30, 30)  # guard against divergence under (quasi-)separation
            eta_full = eta + off
            mu = fam.linkinv(eta_full)
            if family == "binomial":
                mu = np.clip(mu, 1e-10, 1 - 1e-10)
            d = fam.dmu_deta(eta_full)
            w = d**2 / fam.variance(mu, th)
            z = eta + (y - mu) / d
            sw = np.sqrt(w)
            b = np.linalg.lstsq(sw[:, None] * X, sw * z, rcond=None)[0]
            eta_new = X @ b
        if family == "negbin" and theta is None:
            th = _estimate_theta(y, fam.linkinv(eta_new + off), th)
        converged = np.max(np.abs(eta_new - eta)) < tol * (1 + np.max(np.abs(eta)))
        eta = eta_new
        if converged:
            break
    eta_full = np.clip(eta, -30, 30) + off
    mu = fam.linkinv(eta_full)
    if family == "binomial":
        mu = np.clip(mu, 1e-10, 1 - 1e-10)
    d = fam.dmu_deta(eta_full)
    w = d**2 / fam.variance(mu, th)
    dev = float(np.sum(fam.deviance_terms(y, mu, th)))
    pearson = float(np.sum((y - mu) ** 2 / fam.variance(mu, th)))
    df = n - p
    scale = 1.0 if family in ("binomial", "poisson", "negbin") else pearson / df
    vcov = scale * np.linalg.inv(X.T @ (X * w[:, None]))
    se = np.sqrt(np.diag(vcov))
    zstat = b / se
    q = norm_ppf(0.5 + level / 2)
    ll = fam.loglik(y, mu, th, scale)
    k = p + (1 if family == "negbin" and theta is None else 0)
    # null deviance
    mu0 = np.full(n, y.mean())
    if offset is not None and family in ("poisson", "negbin"):
        mu0 = np.exp(off + math.log(y.sum() / np.exp(off).sum()))
    null_dev = float(np.sum(fam.deviance_terms(y, mu0, th)))
    return {
        "coef": b,
        "se": se,
        "z": zstat,
        "p": 2 * (1 - norm_cdf(np.abs(zstat))),
        "ci": np.column_stack([b - q * se, b + q * se]),
        "vcov": vcov,
        "fitted": mu,
        "eta": eta_full,
        "resid_response": y - mu,
        "resid_pearson": (y - mu) / np.sqrt(fam.variance(mu, th)),
        "resid_deviance": np.sign(y - mu) * np.sqrt(np.maximum(fam.deviance_terms(y, mu, th), 0)),
        "deviance": dev,
        "null_deviance": null_dev,
        "pearson_chi2": pearson,
        "df_resid": df,
        "dispersion": pearson / df,
        "scale": scale,
        "loglik": ll,
        "aic": -2 * ll + 2 * k,
        "bic": -2 * ll + math.log(n) * k,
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
        "pseudo_r2": 1 - dev / null_dev,
    }


def _estimate_theta(y, mu, theta0: float, max_iter: int = 50) -> float:
    """Newton steps on the profile log-likelihood of the negative binomial dispersion theta (size)."""

    def score(th):
        return (
            np.sum([sum(1 / (th + k) for k in range(int(yi))) for yi in y])
            + len(y) * (math.log(th) + 1)
            - np.sum(np.log(mu + th) + (y + th) / (mu + th))
        )

    th = max(theta0, 1e-3)
    for _ in range(max_iter):
        s = score(th)
        h = 1e-4 * th
        d = (score(th + h) - score(th - h)) / (2 * h)
        step = s / d if d != 0 else 0.0
        th_new = th - step
        if not th_new > 0:
            th_new = th / 2
        if abs(th_new - th) < 1e-9 * th:
            return float(th_new)
        th = th_new
    return float(th)


def predict(r: dict, X_new, offset=None, response: bool = True, level: float = 0.95) -> dict:
    """Linear predictor with its Wald interval, mapped through the inverse link when response=True."""
    Xn = np.atleast_2d(np.asarray(X_new, float))
    off = np.zeros(len(Xn)) if offset is None else np.asarray(offset, float)
    eta = Xn @ r["coef"] + off
    se = np.sqrt(np.sum((Xn @ r["vcov"]) * Xn, axis=1))
    q = norm_ppf(0.5 + level / 2)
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
    stat = 2 * (full["loglik"] - reduced["loglik"])
    df = full["n_params"] - reduced["n_params"]
    return {"LR": stat, "df": df, "p": float(chi2_sf(stat, df))}


def wald_test(r: dict, idx) -> dict:
    """Wald chi-square test that the coefficients at `idx` are jointly zero."""
    idx = list(np.atleast_1d(idx))
    b = r["coef"][idx]
    V = r["vcov"][np.ix_(idx, idx)]
    stat = float(b @ np.linalg.solve(V, b))
    return {"W": stat, "df": len(idx), "p": float(chi2_sf(stat, len(idx)))}


def ratios(r: dict) -> dict:
    """exp(coef) with intervals: odds ratios (logit), rate ratios (log link)."""
    return {"ratio": np.exp(r["coef"]), "ci": np.exp(r["ci"]), "names": r["names"]}


def hosmer_lemeshow(y, p, groups: int = 10) -> dict:
    """Goodness of fit for binary outcomes: observed vs expected counts in deciles of fitted probability."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p)
    bins = np.array_split(order, groups)
    o = np.array([y[b].sum() for b in bins])
    e = np.array([p[b].sum() for b in bins])
    nb = np.array([len(b) for b in bins])
    stat = float(np.sum((o - e) ** 2 / (e * (1 - e / nb))))
    return {"H": stat, "df": groups - 2, "p": float(chi2_sf(stat, groups - 2)), "observed": o, "expected": e, "n": nb}


def roc(y, score) -> dict:
    """ROC curve points and the AUC (by the rank formula, equal to the Mann-Whitney statistic)."""
    y, s = np.asarray(y, float), np.asarray(score, float)
    order = np.argsort(-s)
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    tpr = np.r_[0, tp / ys.sum()]
    fpr = np.r_[0, fp / (1 - ys).sum()]
    n1, n0 = ys.sum(), (1 - ys).sum()
    ranks = _average_rank(s)
    auc = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return {"fpr": fpr, "tpr": tpr, "auc": auc}


def _average_rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x)
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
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
        "quasi_se": r["se"] * math.sqrt(phi),
    }
