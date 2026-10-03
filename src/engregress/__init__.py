"""engregress: regression analysis from scratch.

special        normal, t, F, chi-square, gamma and beta distribution functions
linear         the linear model: design matrices, QR least squares, inference, prediction bands, ANOVA, tests
diagnostics    residuals, leverage, influence, VIF, condition number, added-variable, BP/White/DW/BG/JB/RESET
errors         HC0-HC3 and Newey-West covariances, WLS/GLS, Cochrane-Orcutt, Prais-Winsten, feasible WLS
transforms     Box-Cox with profile likelihood, truncated power, B-spline and natural spline bases
selection      AIC/BIC/Cp, best subset, stepwise, k-fold and leave-one-out CV, bias-variance by simulation
regularized    ridge with GCV, lasso and elastic net by coordinate descent, paths, CV over the penalty
robust         Huber and Tukey M-estimation, quantile regression, Theil-Sen
resampling     pairs/residual/wild bootstrap, percentile/basic/BCa intervals, permutation tests
glm            logistic (logit/probit), Poisson, negative binomial, gamma; deviance, LR/Wald, ROC, Hosmer-Lemeshow
nonlinear      Levenberg-Marquardt, delta-method bands, profile-likelihood intervals, Nelder-Mead
mixed          random intercepts and slopes by ML/REML, BLUPs, ICC, boundary LR test
nonparametric  kernel and local polynomial smoothing, LOESS, smoothing splines with GCV, kNN, additive models
multivariate   PCA, PCR, PLS (NIPALS) with CV, conjugate Bayesian regression
models         Anscombe, NIST Norris and Longley (certified), Hald; scenario generators
datasets       the course data files (concrete, energy, spectra, enzyme, defects, batches)
"""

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

__version__ = "0.1.0"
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
    "regularized",
    "resampling",
    "robust",
    "selection",
    "special",
    "transforms",
]
