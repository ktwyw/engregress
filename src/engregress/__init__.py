"""engregress: regression analysis from scratch in pure NumPy.

special        normal, t, F, chi-square, noncentral t/F, studentized range, gamma, beta, Poisson, KS functions
linear         the linear model: design matrices, QR least squares, WLS, inference, prediction bands, ANOVA, tests
diagnostics    residuals, leverage, influence, VIF, condition number, added-variable, BP/White/DW/BG/JB/RESET
errors         HC0-HC3 and Newey-West covariances, WLS/GLS, Cochrane-Orcutt, Prais-Winsten, feasible WLS
transforms     Box-Cox with profile likelihood, truncated power, B-spline and natural spline bases
selection      AIC/BIC/Cp, best subset, stepwise, k-fold and leave-one-out CV, bias-variance by simulation
regularized    ridge with GCV, lasso and elastic net by coordinate descent, paths, CV over the penalty
robust         Huber and Tukey M-estimation, quantile regression, LAD, Theil-Sen
resampling     pairs/residual/wild bootstrap, percentile/basic/BCa intervals, permutation tests
glm            logistic (logit/probit), Poisson, negative binomial, gamma; deviance, LR/Wald, ROC, Hosmer-Lemeshow
nonlinear      Levenberg-Marquardt, delta-method bands, profile-likelihood intervals, Nelder-Mead
mixed          random intercepts and slopes by ML/REML, BLUPs, ICC, boundary LR test
nonparametric  kernel and local polynomial smoothing, LOESS, smoothing splines with GCV, kNN, additive models
multivariate   PCA, PCR, PLS (NIPALS) with CV, conjugate Bayesian regression
models         Anscombe, NIST Norris and Longley (certified), Hald; scenario generators
datasets       the course data files (concrete, energy, spectra, enzyme, defects, batches)
plotting       publication figure style and Josey et al. (2024) palette (lazy-loaded; requires matplotlib)
"""

from __future__ import annotations

from . import (
    datasets,
    diagnostics,
    errors,
    glm,
    linear,
    mixed,
    models,
    multivariate,
    nonlinear,
    nonparametric,
    regularized,
    resampling,
    robust,
    selection,
    special,
    transforms,
)

__version__ = "1.0.0"

_PLOTTING_EXPORTS = {
    "COLORS",
    "JOSEY_CMAP",
    "JOSEY_COLORS",
    "JOSEY_RGB",
    "LINE_CYCLE",
    "figure",
    "palette",
    "panel_label",
    "slope_triangle",
    "use_style",
}

__all__ = [
    "__version__",
    "datasets",
    "diagnostics",
    "errors",
    "glm",
    "linear",
    "mixed",
    "models",
    "multivariate",
    "nonlinear",
    "nonparametric",
    "plotting",
    "regularized",
    "resampling",
    "robust",
    "selection",
    "special",
    "transforms",
]


def __getattr__(name: str):
    if name == "plotting":
        import importlib

        return importlib.import_module(".plotting", __name__)
    if name in _PLOTTING_EXPORTS:
        import importlib

        mod = importlib.import_module(".plotting", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
