# Changelog

## 0.1.0 - 2026-10-03

First public release.

- **Library** (`engregress`, 16 modules, NumPy only): the linear model and its inference, diagnostics and
  specification tests, robust and HAC covariances with WLS/GLS and Cochrane-Orcutt, Box-Cox and spline bases,
  subset and stepwise selection with cross-validation, ridge/lasso/elastic net, M-estimation and quantile
  regression, bootstrap and permutation inference, GLMs (binomial, Poisson, negative binomial, gamma),
  nonlinear least squares with profile intervals, mixed models by REML, kernel/LOESS/smoothing-spline and
  additive regression, PCA/PCR/PLS and Bayesian regression; reference data with NIST certified values; six
  course data files with documented faults.
- **Course**: 20 executed notebooks with learning objectives, "Inside the algorithm" sections and exercises,
  and 20 notebooks of worked solutions (60 exercises), ending in a concrete-strength project.
- **Validation**: 207 checks against NIST StRD, statsmodels, scikit-learn, SciPy and the theory, run with
  warnings as errors.
