<div align="center">

# Regression Analysis from Scratch in Python

**Learning by Computing — A Pure-NumPy Regression Library, Six Engineering Datasets with Documented Faults, 20 Executed Chapters, and 20 Worked-Solution Notebooks**

[![book](https://github.com/ktwyw/engregress/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engregress/)
[![tests](https://github.com/ktwyw/engregress/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engregress/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-209%2F209%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-20%20chapters%20%2B%2020%20solutions-007ec6)](https://ktwyw.github.io/engregress/)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![code license](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![content license](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<a href="https://ktwyw.github.io/engregress/">
  <img src="docs/images/hero.gif" width="620" alt="Sequential arrival of 60 observations showing the QR least-squares line, 95% confidence band for the conditional mean, and 95% prediction band for a new observation">
</a>

**Read the interactive book:** [**https://ktwyw.github.io/engregress/**](https://ktwyw.github.io/engregress/)

</div>

`engregress` implements **regression analysis** from first principles in dependency-free NumPy (`dependencies = ["numpy>=1.24"]`) and teaches every theorem, diagnostic, and estimator by building and verifying it in executable code:

- **QR linear models & diagnostics**: Thin-QR least squares (never forming $\mathbf{X}^{\top}\mathbf{X}$ ), exact $t$ and $F$ inference, conditional-mean confidence bands and new-observation prediction bands, sequential ANOVA and general linear hypotheses $\mathbf{R}\boldsymbol{\beta} = \mathbf{r}$, leverage $h_{ii}$, internally/externally studentized and `PRESS` leave-one-out residuals, Cook's distance, `DFFITS`, `DFBETAS`, `VIF`, and specification tests (Breusch–Pagan, White, Durbin–Watson, Breusch–Godfrey, Jarque–Bera, Shapiro–Francia, `RESET`).
- **Non-spherical errors, spline bases & selection**: MacKinnon–White `HC0`–`HC3` sandwich covariances, Newey–West `HAC`, scale-invariant weighted and generalized least squares (`WLS`, `GLS`) with exact Gaussian weight/Cholesky Jacobians, gap-aware `AR(1)` Cochrane–Orcutt and Prais–Winsten, Box–Cox profile likelihood, Stieltjes orthonormal polynomials, Cox–de Boor B-splines and natural cubic splines, subset/stepwise selection, k-fold cross-validation, and the 1-SE rule.
- **Regularisation, robustness, resampling & GLMs**: SVD Ridge with effective degrees of freedom and `GCV`, active-set coordinate descent for Lasso and Elastic Net, IRLS Huber and redescending Tukey biweight M-estimators, Theil–Sen, Hunter–Lange continuation MM quantile regression, pairs/residual/wild bootstraps with `BCa` intervals, Freedman–Lane permutation tests, and `IRLS` generalized linear models (`binomial` logit/probit, `poisson`, `negbin` with analytic digamma/trigamma $\theta$ score, `gamma`, and `gaussian` with offsets).
- **Nonlinear, mixed, nonparametric & multivariate regression**: Scale-invariant Levenberg–Marquardt nonlinear least squares with root-bisected profile-likelihood intervals, `REML`/`ML` linear mixed-effects models with empirical-Bayes `BLUP` shrinkage and boundary likelihood-ratio tests, Nadaraya–Watson, local linear, robust `LOESS`, Reinsch cubic smoothing splines and backfitted additive models, and `PCA`, `PCR`, `NIPALS` partial least squares, and cancellation-free conjugate Bayesian linear regression.

## Quick Start

```python
from engregress import diagnostics as dg, errors as er, linear as lm, models

lg = models.longley()                                   # NIST StRD collinear benchmark
r = lm.fit(lm.add_constant(lg["X"]), lg["y"], lg["names"])
print(lm.summary(r))                                    # 11+ digit agreement with NIST certified values
dg.vif(r["X"])                                          # variance inflation factors exposing collinearity
er.hc(r, "HC3")["se"]                                   # leverage-corrected sandwich standard errors
lm.predict(r, r["X"][:1])["pi"]                         # 95% prediction interval for a new observation
```

## Verification and Calibration at a Glance

<div align="center">
<a href="docs/VALIDATION.md">
  <img src="docs/images/checks_overview.png" width="680" alt="Machine-precision analytical and NIST StRD verification residuals alongside empirical heteroscedastic confidence and prediction interval calibration">
</a>
</div>

Every push runs **209 stratified checks** in [`docs/VALIDATION.md`](docs/VALIDATION.md):

| Verification Tier | Scope | Checks | Tolerance / Criterion |
|---|---|---:|---|
| **Tier&nbsp;1 — Exact Identities & NIST StRD** | NIST Norris and Longley certified values; Frisch–Waugh–Lovell partial slopes; analytic `PRESS` vs $n - 1$ refits; B-spline partition of unity; Mallows' $C_p(p) = p$; `BLUP` shrinkage identity; Jeffreys conjugate Bayes = OLS | `64/64` | $10^{-8}$ to $10^{-15}$ |
| **Tier&nbsp;2 — External Reference Solvers** | `statsmodels` (`OLS`, `WLS`, `GLS`, `OLSInfluence`, `HC0`–`HC3`, `HAC`, `GLM` Binomial/Probit/Poisson/Gamma, `NegativeBinomial`, `RLM`, `QuantReg`, `MixedLM`, `lowess`), `scikit-learn` (`Ridge`, `Lasso`, `ElasticNet`, `PLS`, `PCA`), `SciPy` (`stats`, `boxcox`, `BSpline`, `make_smoothing_spline`, `curve_fit`) | `91/91` | $10^{-4}$ to $10^{-13}$ |
| **Tier&nbsp;3 — Monte Carlo & Fault-Injected Data** | Multi-thousand-trial interval coverage under spherical and heteroscedastic noise; Freedman's selection-bias paradox; bootstrap and permutation calibration; fault isolation and parameter recovery across all 6 bundled engineering CSV logs | `54/54` | Multi-SE statistical bounds |

## Gallery

Click any figure to open the corresponding chapter notebook:

| | |
|:-:|:-:|
| [<img src="docs/images/anscombe.png" width="430" alt="Anscombe's quartet 2x2 diagnostic grid">](notebooks/00_least_squares_from_first_principles.ipynb)<br>**Ch 00 · Projection & Anscombe's Quartet**: Identical slope and $R^2$ across four structurally distinct datasets | [<img src="docs/images/diagnostics.png" width="430" alt="Studentized residual fan and Cook's distance map">](notebooks/04_diagnostics_residuals_leverage_influence.ipynb)<br>**Ch 04 & 19 · Residuals & Influence**: Multiplicative scatter and Cook's distance leverage map on `concrete.csv` |
| [<img src="docs/images/splines.png" width="430" alt="Degree-12 polynomial vs 4-knot natural cubic spline">](notebooks/08_transformations_polynomials_and_splines.ipynb)<br>**Ch 08 · Polynomials vs Natural Splines**: Degree-12 Runge boundary oscillation cured by a 4-knot natural cubic spline | [<img src="docs/images/lasso_path.png" width="430" alt="Lasso coordinate-descent regularisation path">](notebooks/10_ridge_lasso_and_elastic_net.ipynb)<br>**Ch 10 · Lasso Regularisation Path**: Coordinate-descent path selecting the three true predictors at $\lambda_{\mathrm{1se}}$ |
| [<img src="docs/images/quantile.png" width="430" alt="Fanning conditional quantile regression lines">](notebooks/11_robust_and_quantile_regression.ipynb)<br>**Ch 11 · Conditional Quantile Regression**: Hunter–Lange MM quantile lines ( $\tau \in \{0.10, 0.50, 0.90\}$ ) tracking linear spread | [<img src="docs/images/pls.png" width="430" alt="4-component PLS regression spectrum">](notebooks/18_chemometrics_pcr_and_pls.ipynb)<br>**Ch 18 · Chemometrics & PLS**: 4-component `NIPALS` regression weights isolating the `1250` and `1550 nm` NIR bands |

## Course Curriculum (20 Chapters + 20 Worked Solutions)

Every chapter follows a six-part *Learning by Computing* blueprint (*Learning Objectives*, *Physical Principles and Statistical Formulation*, *Inside the Algorithm*, *Library Workflow and Publication Visuals*, *Summary and Self-Check Questions*, and *Exercises*) and runs standalone locally or via the one-click Google Colab tables in [`notebooks/README.md`](notebooks/README.md) and [`solutions/README.md`](solutions/README.md).

| Ch | Chapter Notebook | Worked Solutions | Core Concepts & Engineering Case Study |
|:-:|---|:-:|---|
| **Part&nbsp;I** | **Linear Models, Inference & Diagnostics** | | |
| 00 | [Least Squares from First Principles](notebooks/00_least_squares_from_first_principles.ipynb) | [Solutions&nbsp;00](solutions/00_solutions.ipynb) | Orthogonal projection, normal equations vs QR on NIST Longley, Anscombe's quartet |
| 01 | [Simple Regression and Inference](notebooks/01_simple_regression_and_inference.ipynb) | [Solutions&nbsp;01](solutions/01_solutions.ipynb) | Standard errors, NIST Norris gain calibration, mean CI vs new-obs PI, Monte Carlo coverage |
| 02 | [Multiple Regression](notebooks/02_multiple_regression.ipynb) | [Solutions&nbsp;02](solutions/02_solutions.ipynb) | Frisch–Waugh–Lovell partial effects, omitted-variable bias, dummies, centered interactions |
| 03 | [ANOVA and Hypothesis Tests](notebooks/03_anova_and_hypothesis_tests.ipynb) | [Solutions&nbsp;03](solutions/03_solutions.ipynb) | Sequential vs marginal SS, nested $F$, general linear hypotheses $\mathbf{R}\boldsymbol{\beta} = \mathbf{r}$, noncentral $F$ power |
| 04 | [Diagnostics: Residuals, Leverage, and Influence](notebooks/04_diagnostics_residuals_leverage_influence.ipynb) | [Solutions&nbsp;04](solutions/04_solutions.ipynb) | Externally studentized residuals, `PRESS`, leverage $h_{ii}$, Cook's $D_i$, `DFFITS`, `DFBETAS` |
| **Part&nbsp;II** | **Non-Spherical Errors, Bases & Model Selection** | | |
| 05 | [Heteroscedasticity, WLS, and Robust Errors](notebooks/05_heteroscedasticity_wls_and_robust_errors.ipynb) | [Solutions&nbsp;05](solutions/05_solutions.ipynb) | Breusch–Pagan and White tests, `HC0`–`HC3` sandwich SEs, scale-invariant `WLS` prediction bands |
| 06 | [Correlated Errors and Time-Series Regression](notebooks/06_correlated_errors_and_time_series_regression.ipynb) | [Solutions&nbsp;06](solutions/06_solutions.ipynb) | `energy.csv`: Tukey outlier screening, outage-gap `AR(1)`, `HAC`, Prais–Winsten, `GLS`, retrofit shift |
| 07 | [Multicollinearity](notebooks/07_multicollinearity.ipynb) | [Solutions&nbsp;07](solutions/07_solutions.ipynb) | Hald Portland cement: `VIF`, equilibrated condition number, correlation eigenvectors, `PCR` |
| 08 | [Transformations, Polynomials, and Splines](notebooks/08_transformations_polynomials_and_splines.ipynb) | [Solutions&nbsp;08](solutions/08_solutions.ipynb) | Box–Cox Jacobian likelihood, Stieltjes orthonormal polynomials, Cox–de Boor B-splines, natural splines |
| 09 | [Model Selection and Cross-Validation](notebooks/09_model_selection_and_cross_validation.ipynb) | [Solutions&nbsp;09](solutions/09_solutions.ipynb) | `AIC`, `BIC`, Mallows' $C_p$, best subset, stepwise, k-fold CV, 1-SE rule, Freedman's paradox |
| **Part&nbsp;III** | **Regularisation, Robustness, Resampling & GLMs** | | |
| 10 | [Ridge, Lasso, and Elastic Net](notebooks/10_ridge_lasso_and_elastic_net.ipynb) | [Solutions&nbsp;10](solutions/10_solutions.ipynb) | SVD Ridge shrinkage and `GCV`, coordinate-descent Lasso/Elastic Net paths, $p > n$ NIR spectra |
| 11 | [Robust and Quantile Regression](notebooks/11_robust_and_quantile_regression.ipynb) | [Solutions&nbsp;11](solutions/11_solutions.ipynb) | Huber and redescending Tukey `IRLS`, breakdown, Theil–Sen, Hunter–Lange MM quantile regression |
| 12 | [Bootstrap and Resampling Inference](notebooks/12_bootstrap_and_resampling_inference.ipynb) | [Solutions&nbsp;12](solutions/12_solutions.ipynb) | Pairs, residual, and wild bootstraps, percentile/basic/`BCa` intervals, Freedman–Lane permutation tests |
| 13 | [Logistic Regression](notebooks/13_logistic_regression.ipynb) | [Solutions&nbsp;13](solutions/13_solutions.ipynb) | Binomial `IRLS`, odds ratios, deviance LR tests, quasi-separation, Hosmer–Lemeshow, tie-exact `ROC`/`AUC` |
| 14 | [Count Regression: Poisson and Negative Binomial](notebooks/14_count_regression_poisson_and_negative_binomial.ipynb) | [Solutions&nbsp;14](solutions/14_solutions.ipynb) | `defects.csv` with exposure offsets, overdispersion, Negative Binomial $\theta$ MLE, measure comparability |
| **Part&nbsp;IV** | **Nonlinear, Hierarchical, Nonparametric & Multivariate Models** | | |
| 15 | [Nonlinear Regression](notebooks/15_nonlinear_regression.ipynb) | [Solutions&nbsp;15](solutions/15_solutions.ipynb) | `enzyme.csv`: Levenberg–Marquardt, Wald vs root-bisected profile likelihood, harmonic-centered Arrhenius |
| 16 | [Mixed Models](notebooks/16_mixed_models.ipynb) | [Solutions&nbsp;16](solutions/16_solutions.ipynb) | `batches.csv`: random intercepts and slopes via `REML`, `ICC`, empirical-Bayes `BLUP` shrinkage, boundary LR |
| 17 | [Nonparametric Regression](notebooks/17_nonparametric_regression.ipynb) | [Solutions&nbsp;17](solutions/17_solutions.ipynb) | Nadaraya–Watson vs local linear boundary bias, robust `LOESS`, Reinsch smoothing splines, backfitted `GAM` |
| 18 | [Chemometrics: PCR, PLS, and Bayesian Shrinkage](notebooks/18_chemometrics_pcr_and_pls.ipynb) | [Solutions&nbsp;18](solutions/18_solutions.ipynb) | `spectra.csv` latent calibration, `PCR` vs `NIPALS` `PLS`, conjugate Normal-Inverse-Gamma Bayes & ridge |
| 19 | [Capstone Project: Concrete Compressive Strength](notebooks/19_project_concrete_strength.ipynb) | [Solutions&nbsp;19](solutions/19_solutions.ipynb) | Fault auditing `concrete.csv`, 1-SE selection, `WLS` vs Jacobian-adjusted log-linear AIC (`2029` vs `2211`), MPa intervals |

Mathematical derivations, symbol tables, and primary references are collected in [`docs/THEORY.md`](docs/THEORY.md), [`docs/notation.md`](docs/notation.md), and [`docs/references.md`](docs/references.md).

## Package Architecture (`src/engregress/`)

| Module | Responsibility |
|---|---|
| `linear` | Design helpers (`dummies`, Stieltjes `polynomial`, `interaction`, `standardize`), QR `fit` and `wls` with exact weight Jacobians, scale-invariant `predict`, `anova`, `nested_f`, `linear_hypothesis`, `contrast` |
| `diagnostics` | Leverage-guarded studentized and `PRESS` residuals, Cook's $D_i$, `DFFITS`, `DFBETAS`, intercept-aware `vif`, Belsley `condition_number`, `added_variable`, `qq`, Breusch–Pagan, White, Durbin–Watson, Breusch–Godfrey, Jarque–Bera, Shapiro–Francia, `reset` |
| `errors` | Whitened-design `HC0`–`HC3` sandwich covariances, Newey–West `hac`, `acf`, Cholesky `gls`, `ar1_covariance_times`, gap-aware `cochrane_orcutt` and Prais–Winsten, `feasible_wls` |
| `transforms` | Taylor-guarded `box_cox`, `box_cox_inverse`, interpolated `box_cox_search`, Cox–de Boor `bspline` with smooth extrapolation, `natural_spline`, `piecewise_linear`, overflow-safe `logit`/`expit` |
| `selection` | `criteria`, exhaustive `best_subset`, `stepwise` (`aic`, `bic`, `cp`, `adj_r2`), analytic `loocv`, k-fold `cross_validate` (`mse`, `se`, `rmse`, `se_rmse`), `one_se_rule`, Monte Carlo `bias_variance` |
| `regularized` | SVD `ridge` (including intercept $+1$ effective `df`) and `ridge_gcv`, variance-scaled active-set coordinate-descent `elastic_net` and `lasso`, `lambda_max`, `path`, observation-weighted `cv_penalty` |
| `robust` | `IRLS` Huber and redescending Tukey `m_estimate` ( $n - p$ H1 covariance), Hunter–Lange continuation MM `quantile` and `lad`, `theil_sen`, `breakdown_demo` |
| `resampling` | QR-accelerated `bootstrap` (`pairs`, `residual`, `wild`), `percentile_ci`, `basic_ci`, `bca_ci`, `jackknife`, Freedman–Lane `permutation_test`, `bootstrap_prediction` |
| `glm` | `IRLS` `Family` and `fit` (`binomial` logit/probit, `poisson`, `negbin` with digamma/trigamma $\theta$ MLE, exact-loglik `gamma`, `gaussian`) with offsets, `predict`, `lr_test`, `wald_test`, `ratios`, `hosmer_lemeshow`, tie-exact `roc` |
| `nonlinear` | Scale-invariant Levenberg–Marquardt `fit`, root-bisected `profile_ci` with unbounded-asymptote detection, weighted delta-method `predict`, `nelder_mead`, kinetic/growth models |
| `mixed` | Profiled `REML`/`ML` random-intercept and random-slope `fit`, `BLUPs`, `icc`, `predict`, Self–Liang `lr_test_random_effect`, `group_ols` |
| `nonparametric` | `kernel_smoother` (Nadaraya–Watson and local polynomial), training-weighted `loess`, Reinsch `smoothing_spline` with tied $x$ pure-error `GCV`, `knn`, centered `gam_backfit` |
| `multivariate` | SVD `pca`, `pcr`, rank-guarded `NIPALS` `pls`, `cv_components`, cancellation-free conjugate `bayesian_linear` and `bayesian_predict` |
| `models`, `datasets` | NIST StRD `norris` and `longley` with certified values, `anscombe`, `hald`, synthetic benchmark generators, and 6 bundled engineering CSV files (`concrete`, `energy`, `spectra`, `enzyme`, `defects`, `batches`) |
| `special` | Pure-NumPy AS 241 `norm_ppf`, continued-fraction incomplete gamma/beta, survival-safeguarded $\chi^2$, Student's $t$, $F$, noncentral $t$/$F$, and studentized-range distributions |
| `plotting` | Lazy-loaded Matplotlib publication styling (`josey2024` 14-stop *Nature* diverging palette, 200-dpi 4-spine 1.0 pt boxed axes, inward ticks) |

## Installation

```bash
# Core pure-NumPy package only
pip install "engregress @ git+https://github.com/ktwyw/engregress.git"

# With Matplotlib, pandas, IPython, and JupyterLab for running the 40 notebooks
pip install "engregress[notebooks] @ git+https://github.com/ktwyw/engregress.git"

# Editable development install + full verification suite
git clone https://github.com/ktwyw/engregress.git
cd engregress
pip install -e ".[dev,book]"
pytest -q
python docs/validate.py --strict
python tools/build_notebooks.py --check
```

## Companion Open Textbooks

- [`engbayesopt`](https://github.com/ktwyw/engbayesopt) — *Bayesian Optimization from Scratch in Python*: Gaussian-process surrogates, acquisition policies, and sequential experimental design.
- [`engdoe`](https://github.com/ktwyw/engdoe) — Classical Design of Experiments, factorial screening, Central Composite Designs, and Response Surface Methodology.
- [`computational-rheology-fundamentals`](https://github.com/ktwyw/computational-rheology-fundamentals), [`computational-rheology-applied`](https://github.com/ktwyw/computational-rheology-applied), and [`computational-rheology-advanced`](https://github.com/ktwyw/computational-rheology-advanced) — Three-volume Computational Rheology trilogy.
- [`polyphys`](https://github.com/ktwyw/polyphys) — Computational Polymer Physics in Python.
- [`molecular-simulations-1-foundations`](https://github.com/ktwyw/molecular-simulations-1-foundations) and [`computational-materials-science`](https://github.com/ktwyw/computational-materials-science) — Molecular Simulations and Multiscale Materials Modeling.
- [`sheet-die-design`](https://github.com/ktwyw/sheet-die-design) and [`melt-printing`](https://github.com/ktwyw/melt-printing) — Polymer Processing Engineering Case Studies.

## Author

Yanwei Wang · School of Engineering, Nazarbayev University, Astana, Kazakhstan · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or its code in teaching or research, please cite it via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{Wang2026engregress,
  author  = {Wang, Yanwei},
  title   = {Regression Analysis from Scratch in Python --- Learning by Computing},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/ktwyw/engregress}
}
```

## License

- **Code** (`src/engregress/`, `tests/`, `tools/`, `lessons/`, `solution_lessons/`): MIT ([`LICENSE`](LICENSE))
- **Text, figures, notebook outputs, and synthetic course datasets** (`docs/`, `notebooks/`, `solutions/`, `src/engregress/data/`): CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md)); third-party benchmark datasets in `engregress.models` (NIST StRD Norris and Longley, Anscombe 1973, and Woods, Steinour & Starke 1932 / Hald cement) remain under the terms of their original sources (see [`DATA_LICENSE.md`](DATA_LICENSE.md))
