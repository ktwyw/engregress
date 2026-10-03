<div align="center">

# engregress

**Regression analysis from scratch: a validated NumPy library, course data with documented faults, and a 20-notebook course with worked solutions.**

[![tests](https://github.com/ktwyw/engregress/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engregress/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-207%2F207%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-20%20%2B%2020%20solutions-orange)](notebooks)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<img src="docs/images/hero.gif" width="640" alt="Least-squares fit converging as data arrive, with the confidence band for the line and the prediction band for a new observation">

</div>

`engregress` implements regression analysis in plain NumPy and teaches it through computation. The linear
model solved by QR (never by inverting X′X) with its full inference, prediction bands, ANOVA, nested and
general linear hypothesis tests; diagnostics from studentised residuals and Cook's distance to VIF and the
specification tests (Breusch-Pagan, White, Durbin-Watson, Breusch-Godfrey, Jarque-Bera, RESET);
heteroscedasticity-consistent and HAC covariances, weighted and generalised least squares, Cochrane-Orcutt;
Box-Cox and spline bases; subset and stepwise selection with AIC/BIC/Cp and cross-validation; ridge, lasso and
elastic net by coordinate descent; Huber and Tukey M-estimation and quantile regression; pairs, residual and
wild bootstraps with BCa intervals; logistic, Poisson, negative binomial and gamma GLMs; nonlinear least
squares with profile-likelihood intervals; mixed models by REML; kernel, LOESS and smoothing-spline
regression and additive models; PCA, PCR, PLS and conjugate Bayesian regression. The core depends on NumPy
only; statsmodels, scikit-learn, SciPy and the NIST certified datasets are used to check it.

```python
import numpy as np
from engregress import linear as lm, diagnostics as dg, errors as er, models

lg = models.longley()                                   # NIST's collinear benchmark
r = lm.fit(lm.add_constant(lg["X"]), lg["y"], lg["names"])
print(lm.summary(r))                                    # coefficients match the certified values to 11 digits
dg.vif(r["X"])                                          # ... and the VIFs say why nobody should interpret them
er.hc(r, "HC3")["se"]                                   # heteroscedasticity-robust standard errors
lm.predict(r, r["X"][:1])["pi"]                         # prediction interval for a new observation
```

## Why engregress?

- **Every method validated.** 207 checks in [`docs/VALIDATION.md`](docs/VALIDATION.md), rerun in CI: the NIST
  StRD Norris and Longley certified values (the standard test of a least-squares solver), statsmodels (OLS
  inference, influence measures, HC/HAC, GLS, every GLM family, RLM, QuantReg, MixedLM, lowess), scikit-learn
  (ridge, lasso, elastic net, PLS, PCA), SciPy (curve_fit, smoothing splines, Box-Cox, distributions) and the
  theory itself: interval coverage, the Frisch-Waugh-Lovell theorem, Kac-style identities, limits of smoothers,
  the boundary behaviour of likelihood-ratio tests.
- **Diagnostics before conclusions.** The course's rule is to compute the fit and then look at it: residual
  plots, leverage, influence, specification tests, and a transformation or a variance model chosen from what
  they show. The project's central finding - that the concrete data want weighted least squares, not a log
  transformation - comes from the diagnostics, not from a recipe.
- **Data with faults, decisions recorded.** Concrete strengths with four entries in psi and two missing ratios
  coded as zero; a building's energy record with a meter outage, a doubled week and a retrofit; spectra with
  saturated samples; an enzyme replicate mistyped by a factor of ten; overdispersed defect counts; unbalanced
  catalyst batches. Every notebook that uses them says what was removed and why.
- **Failures taught, not avoided.** The normal equations losing digits on Longley, R² as a function of the
  design rather than the fit, an interval that covers 85 %, Anscombe's quartet through the diagnostics,
  selection bias in the chosen model's p-values, lasso on unstandardised predictors, the Lineweaver-Burk
  estimate, Wald intervals for an asymptote the data never reached.

## What's inside

| Module | Contents |
|---|---|
| `linear` | design matrices (dummies, polynomials, interactions, standardisation), QR least squares, standard errors, t and F tests, confidence and prediction bands, sequential ANOVA, nested F, general linear hypotheses, contrasts, WLS |
| `diagnostics` | raw, standardised, internally and externally studentised and PRESS residuals; hat matrix, Cook's D, DFFITS, DFBETAS; VIF, condition number; added-variable and partial-residual data; Q-Q; Breusch-Pagan, White, Durbin-Watson, Breusch-Godfrey, Jarque-Bera, RESET, Shapiro-Francia; predicted R² |
| `errors` | HC0-HC3 sandwich covariances, Newey-West HAC, residual ACF, GLS, AR(1) covariance, Cochrane-Orcutt and Prais-Winsten, feasible WLS |
| `transforms` | Box-Cox with profile likelihood and interval, truncated-power, B-spline and natural cubic spline bases, hinge basis, logit/expit |
| `selection` | AIC, BIC, Cp, adjusted R²; exhaustive best subset; forward, backward and bidirectional stepwise; k-fold CV, LOOCV from PRESS, train/test splits, the one-SE rule, bias-variance decomposition by simulation |
| `regularized` | ridge by SVD with effective df and GCV, lasso and elastic net by active-set coordinate descent, λ_max, regularisation paths, CV over the penalty |
| `robust` | Huber and Tukey M-estimation by IRLS with sandwich standard errors, quantile regression, LAD, Theil-Sen, breakdown demonstrations |
| `resampling` | pairs, residual and wild bootstraps of any statistic; percentile, basic and BCa intervals; jackknife; permutation tests; bootstrap prediction intervals |
| `glm` | IRLS for binomial (logit, probit), Poisson, negative binomial (θ by ML), gamma and gaussian families with offsets; deviance and Pearson residuals, dispersion, LR and Wald tests, odds and rate ratios, Hosmer-Lemeshow, ROC/AUC, confusion matrices |
| `nonlinear` | Levenberg-Marquardt with numerical or analytic Jacobians, asymptotic covariance and correlations, delta-method bands, profile-likelihood intervals, starting values by linearisation, Nelder-Mead |
| `mixed` | random intercepts and random slopes by ML/REML (profiled likelihood, Nelder-Mead), BLUPs, ICC, boundary-corrected LR test, per-group OLS for comparison |
| `nonparametric` | Nadaraya-Watson and local polynomial smoothers, LOESS with robustness iterations, cubic smoothing splines (Reinsch) with GCV or target df, kNN, additive models by backfitting |
| `multivariate` | PCA, PCR, PLS1 (NIPALS) with CV over components, conjugate Bayesian linear regression with marginal likelihood |
| `models` | Anscombe's quartet, NIST Norris and Longley with certified values, Hald cement; generators for heteroscedastic, autocorrelated, collinear, contaminated and nonlinear data |
| `datasets` | concrete, energy, spectra, enzyme, defects, batches |

## Learn: the course

Twenty executed notebooks, each with learning objectives, an "Inside the algorithm" cell that rebuilds a
method by hand and checks it against the library, and exercises with an "Implement it yourself" task; every
exercise has a worked solution in [`solutions/`](solutions). They open in Google Colab.

| # | Notebook | What it establishes |
|---|---|---|
| 00 | [Least squares from first principles](notebooks/00_least_squares_from_first_principles.ipynb) | projection, normal equations, QR vs normal equations on Longley, Anscombe |
| 01 | [Simple regression and inference](notebooks/01_simple_regression_and_inference.ipynb) | standard errors, confidence vs prediction bands, what R² measures, coverage by simulation |
| 02 | [Multiple regression](notebooks/02_multiple_regression.ipynb) | partial effects, added-variable plots, dummies, interactions, centring, cleaning the concrete data |
| 03 | [ANOVA and hypothesis tests](notebooks/03_anova_and_hypothesis_tests.ipynb) | sequential sums of squares, nested F, general linear hypotheses, contrasts, multiplicity |
| 04 | [Diagnostics](notebooks/04_diagnostics_residuals_leverage_influence.ipynb) | studentised residuals, Q-Q, leverage, Cook's D, DFFITS, partial residuals |
| 05 | [Heteroscedasticity](notebooks/05_heteroscedasticity_wls_and_robust_errors.ipynb) | Breusch-Pagan and White, HC0-HC3, WLS, feasible WLS, what each fix buys |
| 06 | [Correlated errors](notebooks/06_correlated_errors_and_time_series_regression.ipynb) | building energy: Durbin-Watson, HAC, Cochrane-Orcutt, GLS, finding the retrofit |
| 07 | [Multicollinearity](notebooks/07_multicollinearity.ipynb) | Hald cement, VIF, condition number, eigenvectors, what collinearity harms, PCR |
| 08 | [Transformations, polynomials and splines](notebooks/08_transformations_polynomials_and_splines.ipynb) | Box-Cox's compromise, Runge, B-splines and natural splines, knots by CV, hinges |
| 09 | [Model selection and cross-validation](notebooks/09_model_selection_and_cross_validation.ipynb) | AIC/BIC/Cp, best subset, stepwise, CV, bias-variance, selection bias |
| 10 | [Ridge, lasso and elastic net](notebooks/10_ridge_lasso_and_elastic_net.ipynb) | shrinkage, effective df, coordinate descent, paths, CV, spectra with p > n |
| 11 | [Robust and quantile regression](notebooks/11_robust_and_quantile_regression.ipynb) | Huber and Tukey IRLS, breakdown, quantile lines, the enzyme typo |
| 12 | [Bootstrap and resampling](notebooks/12_bootstrap_and_resampling_inference.ipynb) | pairs/residual/wild, which to use when, BCa, statistics without formulas, permutation tests |
| 13 | [Logistic regression](notebooks/13_logistic_regression.ipynb) | IRLS, odds ratios, deviance, separation, Hosmer-Lemeshow, ROC, thresholds |
| 14 | [Count regression](notebooks/14_count_regression_poisson_and_negative_binomial.ipynb) | Poisson with offsets, overdispersion, quasi-Poisson, negative binomial, the GLM family |
| 15 | [Nonlinear regression](notebooks/15_nonlinear_regression.ipynb) | Levenberg-Marquardt, Wald vs profile intervals, bands, Arrhenius reparametrisation |
| 16 | [Mixed models](notebooks/16_mixed_models.ipynb) | batches: random intercepts and slopes, REML, ICC, shrinkage of BLUPs |
| 17 | [Nonparametric regression](notebooks/17_nonparametric_regression.ipynb) | kernels, LOESS, smoothing splines, GCV, additive models |
| 18 | [Chemometrics: PCR and PLS](notebooks/18_chemometrics_pcr_and_pls.ipynb) | spectra, scree plots, CV over components, loadings as spectra, Bayesian shrinkage |
| 19 | [Project: concrete strength](notebooks/19_project_concrete_strength.ipynb) | cleaning, scale, selection, WLS, checks, predictions with the right interval, the report |

The theory behind each method, with references, is in [`docs/THEORY.md`](docs/THEORY.md).

## Gallery

Every image is computed by the library; `python tools/make_images.py` regenerates them.

| | |
|:-:|:-:|
| <img src="docs/images/anscombe.png" width="440"><br>Anscombe's quartet: one line, one R², four stories | <img src="docs/images/diagnostics.png" width="440"><br>Residuals, Q-Q and influence for the concrete model |
| <img src="docs/images/lasso_path.png" width="330"><br>Lasso path: true predictors enter first | <img src="docs/images/splines.png" width="330"><br>Polynomial vs natural spline on a known curve |
| <img src="docs/images/quantile.png" width="330"><br>Quantile lines where the spread grows with x | <img src="docs/images/pls.png" width="330"><br>PLS coefficients as a spectrum |

## Install

```bash
pip install "engregress @ git+https://github.com/ktwyw/engregress"
# with the notebook dependencies (SciPy, Matplotlib, pandas, JupyterLab):
pip install "engregress[notebooks] @ git+https://github.com/ktwyw/engregress"
# or, for development:
git clone https://github.com/ktwyw/engregress && cd engregress && pip install -e ".[dev]"
```

## Validation at a glance

| Reference | What is checked | Agreement |
|---|---|---|
| NIST StRD | Norris and Longley: coefficients, standard deviations, residual SD, R² | 11 or more digits |
| statsmodels | OLS inference and prediction bands, influence measures, VIF, specification tests, HC0-HC3, HAC, GLS, WLS, every GLM family, negative binomial θ, RLM, QuantReg, MixedLM (fixed effects, variance components, BLUPs, likelihoods), lowess | 10⁻¹⁰ to 10⁻⁴ |
| scikit-learn | ridge, lasso, elastic net, PLS, PCA | 10⁻¹² to 10⁻⁸ |
| SciPy | distribution functions, Box-Cox and its log-likelihood, B-spline bases, smoothing splines, curve_fit, Theil-Sen, Nelder-Mead | 10⁻¹² to 10⁻⁷ |
| Theory | interval coverage, Frisch-Waugh-Lovell, PRESS = leave-one-out, Cp = p for the full model, limits of smoothers, boundary LR tests, shrinkage formulas, selection bias | as stated |
| Data | the course files reproduce their generating models and show the documented faults | as stated |

## Citing

If `engregress` helps your work, please cite it using [`CITATION.cff`](CITATION.cff).

## Author

**Yanwei Wang** - personal open-source project.
[GitHub @ktwyw](https://github.com/ktwyw) · [ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) ·
wangyanwei@gmail.com

Also by the author: [engstoch](https://github.com/ktwyw/engstoch), [englincontrol](https://github.com/ktwyw/englincontrol),
[engnumeric](https://github.com/ktwyw/engnumeric), [engmolines](https://github.com/ktwyw/engmolines), [engmath](https://github.com/ktwyw/engmath),
[engstat](https://github.com/ktwyw/engstat), [fluidmech](https://github.com/ktwyw/fluidmech), [engrheo](https://github.com/ktwyw/engrheo),
[engthermo](https://github.com/ktwyw/engthermo), [engcolloid](https://github.com/ktwyw/engcolloid), [engdiscrete](https://github.com/ktwyw/engdiscrete),
[engreact](https://github.com/ktwyw/engreact), [engsep](https://github.com/ktwyw/engsep) and [engbalance](https://github.com/ktwyw/engbalance).

## License

MIT - see [LICENSE](LICENSE). Contributions welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
