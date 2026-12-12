"""Transformations and flexible bases: Box-Cox with its profile likelihood, variance-stabilising
transforms, piecewise polynomials, B-spline and natural cubic spline bases, and knot placement.

>>> import numpy as np
>>> from engregress import transforms as tr
>>> B = tr.natural_spline(np.linspace(0, 1, 50), knots=[0.25, 0.5, 0.75])
>>> B.shape
(50, 4)
"""

from __future__ import annotations

import math

import numpy as np

from . import linear as lm


def box_cox(y, lam: float) -> np.ndarray:
    """(y^lam - 1)/lam, or log y at lam = 0 (requires y > 0; smooth Taylor transition near lam = 0)."""
    y = np.asarray(y, float)
    if np.any(y <= 0.0):
        raise ValueError("Box-Cox transformation requires strictly positive y > 0")
    ly = np.log(y)
    if abs(lam) < 1e-8:
        out = ly * (1.0 + 0.5 * lam * ly * (1.0 + lam * ly / 3.0))
    else:
        out = np.expm1(lam * ly) / lam
    return out if out.ndim else float(out)


def box_cox_inverse(z, lam: float) -> np.ndarray:
    """Inverse Box-Cox transform (1 + lam z)^(1/lam), or exp(z) at lam = 0."""
    z = np.asarray(z, float)
    if abs(lam) < 1e-8:
        out = np.exp(z * (1.0 - 0.5 * lam * z))
    else:
        arg = lam * z
        if np.any(arg <= -1.0):
            raise ValueError("box_cox_inverse requires 1 + lam * z > 0")
        out = np.exp(np.log1p(arg) / lam)
    return out if out.ndim else float(out)


def box_cox_loglik(X, y, lam: float) -> float:
    """Profile log-likelihood of lambda for the regression of the transformed y on X:
    -(n/2) log(RSS(lam)/n) + (lam - 1) sum log y (matches scipy.stats.boxcox_llf up to the additive constant)."""
    y = np.asarray(y, float)
    if np.any(y <= 0.0):
        raise ValueError("Box-Cox log-likelihood requires strictly positive y > 0")
    r = lm.fit(X, box_cox(y, lam))
    n = len(y)
    return -0.5 * n * math.log(max(r["rss"], 1e-300) / n) + (lam - 1.0) * float(np.sum(np.log(y)))


def box_cox_search(X, y, lams=None, level: float = 0.95) -> dict:
    """Maximise the profile likelihood over a grid of lambda and return the profile-likelihood confidence
    interval {lam: L(lam) >= L_max - chi2_1(level)/2} with linear root interpolation at the crossings."""
    from .special import chi2_ppf

    lams = np.linspace(-2.0, 2.0, 401) if lams is None else np.asarray(lams, float)
    ll = np.array([box_cox_loglik(X, y, float(lv)) for lv in lams])
    i = int(np.argmax(ll))
    cut = ll[i] - 0.5 * float(chi2_ppf(level, 1))
    inside_idx = np.flatnonzero(ll >= cut)
    i_lo, i_hi = int(inside_idx[0]), int(inside_idx[-1])
    if i_lo > 0 and ll[i_lo] > ll[i_lo - 1]:
        frac = (cut - ll[i_lo - 1]) / (ll[i_lo] - ll[i_lo - 1])
        ci_lo = float(lams[i_lo - 1] + frac * (lams[i_lo] - lams[i_lo - 1]))
    else:
        ci_lo = float(lams[i_lo])
    if i_hi < len(lams) - 1 and ll[i_hi] > ll[i_hi + 1]:
        frac = (ll[i_hi] - cut) / (ll[i_hi] - ll[i_hi + 1])
        ci_hi = float(lams[i_hi] + frac * (lams[i_hi + 1] - lams[i_hi]))
    else:
        ci_hi = float(lams[i_hi])
    return {"lambda": float(lams[i]), "loglik": ll, "lambdas": lams, "ci": (ci_lo, ci_hi)}


def quantile_knots(x, n_knots: int) -> np.ndarray:
    """Interior knots at equally spaced quantiles."""
    if n_knots < 0:
        raise ValueError("n_knots must be non-negative")
    return np.quantile(np.asarray(x, float), np.linspace(0, 1, n_knots + 2)[1:-1])


def truncated_power(x, knots, degree: int = 3) -> np.ndarray:
    """Truncated power basis: x, ..., x^d, (x - k_j)_+^d (without intercept)."""
    x = np.asarray(x, float)
    cols = [x**k for k in range(1, degree + 1)] + [np.maximum(x - k, 0) ** degree for k in knots]
    return np.column_stack(cols)


def bspline(x, knots, degree: int = 3, boundary=None) -> np.ndarray:
    """B-spline basis by the Cox-de Boor recursion on interior `knots` with repeated boundary knots.

    Returns n x (len(knots) + degree + 1) columns that sum to one everywhere (smoothly extrapolating the
    boundary polynomial spans for points outside `[lo, hi]`, so out-of-fold CV test points never drop to 0).
    """
    if degree < 0:
        raise ValueError("degree must be non-negative")
    x = np.asarray(x, float)
    lo, hi = (float(x.min()), float(x.max())) if boundary is None else (float(boundary[0]), float(boundary[1]))
    if not lo < hi:
        raise ValueError("boundary requires lo < hi")
    k_sorted = np.sort(np.asarray(knots, float))
    t = np.r_[[lo] * (degree + 1), k_sorted, [hi] * (degree + 1)]
    m = len(t) - degree - 1
    B = np.zeros((len(x), len(t) - 1))
    for i in range(len(t) - 1):
        if t[i] < t[i + 1]:
            B[:, i] = ((x >= t[i]) & (x < t[i + 1])).astype(float)
    first_span = int(np.flatnonzero(t[1:] > lo)[0])
    last_span = int(np.flatnonzero(t[:-1] < hi)[-1])
    B[x < lo, first_span] = 1.0
    B[x >= hi, last_span] = 1.0
    for d in range(1, degree + 1):
        Bn = np.zeros((len(x), len(t) - d - 1))
        for i in range(len(t) - d - 1):
            left = (x - t[i]) / (t[i + d] - t[i]) * B[:, i] if t[i + d] > t[i] else 0.0
            right = (t[i + d + 1] - x) / (t[i + d + 1] - t[i + 1]) * B[:, i + 1] if t[i + d + 1] > t[i + 1] else 0.0
            Bn[:, i] = left + right
        B = Bn
    return B[:, :m]


def natural_spline(x, knots, boundary=None) -> np.ndarray:
    """Natural cubic spline basis (linear beyond the boundary knots), K interior knots -> K + 1 columns, by
    the standard construction from truncated powers (Hastie, Tibshirani and Friedman eq. 5.4-5.5)."""
    x = np.asarray(x, float)
    k = np.sort(np.asarray(knots, float))
    lo, hi = (float(x.min()), float(x.max())) if boundary is None else (float(boundary[0]), float(boundary[1]))
    allk = np.r_[lo, k, hi]
    K = len(allk)

    def d(j):
        return (np.maximum(x - allk[j], 0) ** 3 - np.maximum(x - allk[K - 1], 0) ** 3) / (allk[K - 1] - allk[j])

    cols = [x] + [d(j) - d(K - 2) for j in range(K - 2)]
    return np.column_stack(cols)


def piecewise_linear(x, knots) -> np.ndarray:
    """Hinge basis x, (x - k)_+ for a broken-stick regression."""
    x = np.asarray(x, float)
    return np.column_stack([x] + [np.maximum(x - k, 0) for k in knots])


def logit(p):
    """Log-odds log(p / (1 - p)) for p in (0, 1)."""
    p = np.asarray(p, float)
    if np.any((p <= 0.0) | (p >= 1.0)):
        raise ValueError("logit requires p strictly in (0, 1)")
    out = np.log(p) - np.log1p(-p)
    return out if out.ndim else float(out)


def expit(z):
    """Overflow-safe logistic sigmoid 1 / (1 + exp(-z))."""
    z = np.asarray(z, float)
    pos = z >= 0.0
    zc_neg = np.clip(z, -709.0, 0.0)
    zc_pos = np.clip(-z, -709.0, 0.0)
    ez = np.exp(zc_neg)
    out = np.where(pos, 1.0 / (1.0 + np.exp(zc_pos)), ez / (1.0 + ez))
    return out if out.ndim else float(out)
