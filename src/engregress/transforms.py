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
    """(y^lam - 1)/lam, or log y at lam = 0 (y > 0)."""
    y = np.asarray(y, float)
    return np.log(y) if abs(lam) < 1e-12 else (y**lam - 1) / lam


def box_cox_inverse(z, lam: float) -> np.ndarray:
    z = np.asarray(z, float)
    return np.exp(z) if abs(lam) < 1e-12 else (lam * z + 1) ** (1 / lam)


def box_cox_loglik(X, y, lam: float) -> float:
    """Profile log-likelihood of lambda for the regression of the transformed y on X:
    -(n/2) log(RSS(lam)/n) + (lam - 1) sum log y."""
    y = np.asarray(y, float)
    r = lm.fit(X, box_cox(y, lam))
    n = len(y)
    return -0.5 * n * math.log(r["rss"] / n) + (lam - 1) * float(np.sum(np.log(y)))


def box_cox_search(X, y, lams=None, level: float = 0.95) -> dict:
    """Maximise the profile likelihood over a grid of lambda and return the approximate confidence interval
    {lam: L(lam) > L_max - chi2_1(level)/2}."""
    from .special import chi2_ppf

    lams = np.linspace(-2, 2, 401) if lams is None else np.asarray(lams, float)
    ll = np.array([box_cox_loglik(X, y, lv) for lv in lams])
    i = int(np.argmax(ll))
    cut = ll[i] - 0.5 * chi2_ppf(level, 1)
    inside = lams[ll >= cut]
    return {"lambda": float(lams[i]), "loglik": ll, "lambdas": lams, "ci": (float(inside.min()), float(inside.max()))}


def quantile_knots(x, n_knots: int) -> np.ndarray:
    """Interior knots at equally spaced quantiles."""
    return np.quantile(np.asarray(x, float), np.linspace(0, 1, n_knots + 2)[1:-1])


def truncated_power(x, knots, degree: int = 3) -> np.ndarray:
    """Truncated power basis: x, ..., x^d, (x - k_j)_+^d (without intercept)."""
    x = np.asarray(x, float)
    cols = [x**k for k in range(1, degree + 1)] + [np.maximum(x - k, 0) ** degree for k in knots]
    return np.column_stack(cols)


def bspline(x, knots, degree: int = 3, boundary=None) -> np.ndarray:
    """B-spline basis by the Cox-de Boor recursion on interior `knots` with repeated boundary knots.
    Returns n x (len(knots) + degree + 1) columns that sum to one (so drop one, or the intercept)."""
    x = np.asarray(x, float)
    lo, hi = (x.min(), x.max()) if boundary is None else boundary
    t = np.r_[[lo] * (degree + 1), np.sort(knots), [hi] * (degree + 1)]
    m = len(t) - degree - 1
    B = np.zeros((len(x), len(t) - 1))
    for i in range(len(t) - 1):
        B[:, i] = ((x >= t[i]) & (x < t[i + 1])).astype(float)
    B[x == hi, np.flatnonzero(t[:-1] < hi)[-1]] = 1.0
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
    lo, hi = (x.min(), x.max()) if boundary is None else boundary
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
    p = np.asarray(p, float)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))
