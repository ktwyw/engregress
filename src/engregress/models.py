"""Reference data and generators used by the course and the validation suite.

Classical datasets small enough to carry inline: Anscombe's quartet, the NIST StRD Norris (linear
calibration) and Longley (collinear macroeconomic) data with their certified values, and the Hald cement
data. Generators for teaching: heteroscedastic, autocorrelated, collinear, outlier-contaminated and
nonlinear scenarios with known truth.

>>> from engregress import models
>>> models.anscombe()["x1"][:3].tolist()
[10.0, 8.0, 13.0]
"""

from __future__ import annotations

import numpy as np

# Anscombe (1973): four datasets with the same regression line, R2 and residual variance.
_A = {
    "x1": [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5],
    "y1": [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68],
    "x2": [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5],
    "y2": [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74],
    "x3": [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5],
    "y3": [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73],
    "x4": [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8],
    "y4": [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89],
}


def anscombe() -> dict:
    return {k: np.array(vals, float) for k, vals in _A.items()}


# NIST StRD Norris: calibration of ozone monitors, 36 observations, lower difficulty. Certified values below.
_NORRIS_Y = [
    0.1,
    338.8,
    118.1,
    888.0,
    9.2,
    228.1,
    668.5,
    998.5,
    449.1,
    778.9,
    559.2,
    0.3,
    0.1,
    778.1,
    668.8,
    339.3,
    448.9,
    10.8,
    557.7,
    228.3,
    998.0,
    888.8,
    119.6,
    0.3,
    0.6,
    557.6,
    339.3,
    888.0,
    998.5,
    778.9,
    10.2,
    117.6,
    228.9,
    668.4,
    449.2,
    0.2,
]
_NORRIS_X = [
    0.2,
    337.4,
    118.2,
    884.6,
    10.1,
    226.5,
    666.3,
    996.3,
    448.6,
    777.0,
    558.2,
    0.4,
    0.6,
    775.5,
    666.9,
    338.0,
    447.5,
    11.6,
    556.0,
    228.1,
    995.8,
    887.6,
    120.2,
    0.3,
    0.3,
    556.8,
    339.1,
    887.2,
    999.0,
    779.0,
    11.1,
    118.3,
    229.2,
    669.1,
    448.9,
    0.5,
]


def norris() -> dict:
    """NIST Norris data with certified values (intercept, slope, their standard deviations, residual SD, R2)."""
    return {
        "x": np.array(_NORRIS_X, float),
        "y": np.array(_NORRIS_Y, float),
        "certified": {
            "coef": np.array([-0.262323073774029, 1.00211681802045]),
            "se": np.array([0.232818234301152, 0.429796848199937e-3]),
            "sigma": 0.884796396144373,
            "r2": 0.999993745883712,
        },
    }


# NIST StRD Longley: 16 observations, 7 columns (y = total employment). Higher difficulty: severe collinearity.
_LONGLEY = [
    [60323, 83.0, 234289, 2356, 1590, 107608, 1947],
    [61122, 88.5, 259426, 2325, 1456, 108632, 1948],
    [60171, 88.2, 258054, 3682, 1616, 109773, 1949],
    [61187, 89.5, 284599, 3351, 1650, 110929, 1950],
    [63221, 96.2, 328975, 2099, 3099, 112075, 1951],
    [63639, 98.1, 346999, 1932, 3594, 113270, 1952],
    [64989, 99.0, 365385, 1870, 3547, 115094, 1953],
    [63761, 100.0, 363112, 3578, 3350, 116219, 1954],
    [66019, 101.2, 397469, 2904, 3048, 117388, 1955],
    [67857, 104.6, 419180, 2822, 2857, 118734, 1956],
    [68169, 108.4, 442769, 2936, 2798, 120445, 1957],
    [66513, 110.8, 444546, 4681, 2637, 121950, 1958],
    [68655, 112.6, 482704, 3813, 2552, 123366, 1959],
    [69564, 114.2, 502601, 3931, 2514, 125368, 1960],
    [69331, 115.7, 518173, 4806, 2572, 127852, 1961],
    [70551, 116.9, 554894, 4007, 2827, 130081, 1962],
]


def longley() -> dict:
    """NIST Longley data: y (employed), x1 (GNP deflator), x2 (GNP), x3 (unemployed), x4 (armed forces),
    x5 (population), x6 (year), with the certified coefficients and standard deviations."""
    M = np.array(_LONGLEY, float)
    return {
        "y": M[:, 0],
        "X": M[:, 1:],
        "names": ["const", "GNP deflator", "GNP", "unemployed", "armed forces", "population", "year"],
        "certified": {
            "coef": np.array(
                [
                    -3482258.63459582,
                    15.0618722713733,
                    -0.358191792925910e-1,
                    -2.02022980381683,
                    -1.03322686717359,
                    -0.511041056535807e-1,
                    1829.15146461355,
                ]
            ),
            "se": np.array(
                [
                    890420.383607373,
                    84.9149257747669,
                    0.334910077722432e-1,
                    0.488399681651699,
                    0.214274163161675,
                    0.226073200069370,
                    455.478499142212,
                ]
            ),
            "sigma": 304.854073561965,
            "r2": 0.995479004577296,
        },
    }


# Hald cement data (Woods, Steinour and Starke 1932): heat evolved vs four ingredient percentages.
_HALD = [
    [7, 26, 6, 60, 78.5],
    [1, 29, 15, 52, 74.3],
    [11, 56, 8, 20, 104.3],
    [11, 31, 8, 47, 87.6],
    [7, 52, 6, 33, 95.9],
    [11, 55, 9, 22, 109.2],
    [3, 71, 17, 6, 102.7],
    [1, 31, 22, 44, 72.5],
    [2, 54, 18, 22, 93.1],
    [21, 47, 4, 26, 115.9],
    [1, 40, 23, 34, 83.8],
    [11, 66, 9, 12, 113.3],
    [10, 68, 8, 12, 109.4],
]


def hald() -> dict:
    M = np.array(_HALD, float)
    return {
        "X": M[:, :4],
        "y": M[:, 4],
        "names": ["const", "x1 (3CaO.Al2O3)", "x2 (3CaO.SiO2)", "x3 (4CaO.Al2O3.Fe2O3)", "x4 (2CaO.SiO2)"],
    }


# --------------------------------------------------------------------------------------------- generators


def heteroscedastic(
    n: int, rng, beta=(1.0, 2.0), sd_fn=lambda x: 0.5 + 1.5 * np.abs(x), domain=(-2.0, 2.0)
) -> dict:
    x = rng.uniform(domain[0], domain[1], n)
    y = beta[0] + beta[1] * x + sd_fn(x) * rng.standard_normal(n)
    return {"x": x, "y": y, "beta": np.array(beta, float)}


def autocorrelated(n: int, rng, beta=(1.0, 0.5), rho: float = 0.7, sd: float = 1.0) -> dict:
    x = np.linspace(0, 10, n)
    e = np.zeros(n)
    z = rng.standard_normal(n) * sd
    e[0] = z[0] / np.sqrt(1 - rho**2)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + z[t]
    return {"x": x, "y": beta[0] + beta[1] * x + e, "beta": np.array(beta, float), "rho": rho}


def collinear(n: int, rng, corr: float = 0.95, beta=(1.0, 2.0, -1.0), sd: float = 1.0) -> dict:
    x1 = rng.standard_normal(n)
    x2 = corr * x1 + np.sqrt(1 - corr**2) * rng.standard_normal(n)
    y = beta[0] + beta[1] * x1 + beta[2] * x2 + sd * rng.standard_normal(n)
    return {"X": np.column_stack([x1, x2]), "y": y, "beta": np.array(beta, float)}


def contaminated(
    n: int, rng, beta=(1.0, 2.0), n_outliers: int = 3, shift: float = 15.0, leverage: bool = False
) -> dict:
    x = rng.uniform(0, 10, n)
    y = beta[0] + beta[1] * x + rng.standard_normal(n)
    idx = np.arange(n_outliers)
    if leverage:
        x[idx] = 25.0
        y[idx] = beta[0] + beta[1] * 25.0 - shift
    else:
        y[idx] += shift
    return {"x": x, "y": y, "beta": np.array(beta, float), "outliers": idx}


def nonlinear_truth(n: int, rng, sd: float = 0.3) -> dict:
    x = rng.uniform(0, 1, n)
    f = np.sin(2 * np.pi * x) + 0.5 * x
    return {"x": x, "y": f + sd * rng.standard_normal(n), "f": lambda t: np.sin(2 * np.pi * t) + 0.5 * t}
