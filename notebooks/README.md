# Course notebooks

Twenty executed notebooks on regression analysis, built on one working method: fit the model, then look at
it - residuals, leverage, influence and specification tests - and let what you see choose the transformation,
the variance model, the terms and the estimator. Every notebook states its learning objectives, prerequisites
and study time, rebuilds a key algorithm in plain Python ("Inside the algorithm", checked against the
library), and ends with exercises including an "Implement it yourself" task. Worked solutions are in
[`../solutions`](../solutions).

| # | Notebook | Time |
|---|---|---|
| 00 | Least squares from first principles | 60 min |
| 01 | Simple regression and inference | 75 min |
| 02 | Multiple regression: interpretation, categories, interactions | 90 min |
| 03 | ANOVA, nested models and general linear hypotheses | 60 min |
| 04 | Diagnostics: residuals, leverage and influence | 75 min |
| 05 | Heteroscedasticity: tests, WLS and robust standard errors | 75 min |
| 06 | Correlated errors: time-series regression | 75 min |
| 07 | Multicollinearity | 60 min |
| 08 | Transformations, polynomials and splines | 75 min |
| 09 | Model selection and cross-validation | 90 min |
| 10 | Ridge, lasso and elastic net | 90 min |
| 11 | Robust and quantile regression | 75 min |
| 12 | Bootstrap and resampling inference | 75 min |
| 13 | Logistic regression | 75 min |
| 14 | Count regression: Poisson and negative binomial | 60 min |
| 15 | Nonlinear regression | 75 min |
| 16 | Mixed models | 75 min |
| 17 | Nonparametric regression | 75 min |
| 18 | Chemometrics: PCR and PLS | 75 min |
| 19 | Project: predicting concrete strength | 4 h |

**Suggested order:** the linear model and its inference (00-03), what can go wrong and how to see it (04-07),
flexibility and selection (08-10), robustness and resampling (11-12), beyond least squares (13-16), smoothing
and latent variables (17-18), and the project (19), which uses most of them on one dataset.

The notebooks are generated from `build_notebooks.py` (`python notebooks/build_notebooks.py` rebuilds and
executes them; pass notebook numbers to rebuild only some). They open in Google Colab, where the first cell
installs `engregress` from GitHub.
