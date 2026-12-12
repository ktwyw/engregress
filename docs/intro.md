# Regression Analysis from Scratch in Python

**Learning by Computing — 20 Executed Chapters, 20 Worked-Solution Notebooks, and a Pure-NumPy Regression Library**

```{image} images/hero.gif
:alt: Sequential arrival of 60 observations showing the QR least-squares regression line, 95% confidence band for the conditional mean, and 95% prediction band for a new observation converging toward the data-generating truth
:width: 620px
:align: center
```

Fitting a line or surface to experimental measurements is rarely the hardest step in engineering data analysis. The harder questions begin immediately after the fit: *Did finite-precision arithmetic lose half our significant digits? Are the residuals fanned, serially correlated, or dominated by two mistyped sensor logs? Should a skewed positive response be log-transformed, weighted inversely by its squared mean, or modeled with a generalized linear model?*

This open computational textbook develops **regression analysis** from first principles in transparent, dependency-minimal NumPy (`engregress`) and tests every theorem, diagnostic, and estimator immediately in executable code:

1. **Linear Models, Inference & Diagnostics (Part I, Chapters 00–04)**: Column-space orthogonal projection and why QR factorization preserves digits lost by normal equations on NIST Longley; exact $t$ and $F$ inference distinguishing conditional-mean confidence bands from new-observation prediction bands; partial effects via Frisch–Waugh–Lovell, categorical dummy variables, and centered interactions; sequential ANOVA and general linear hypotheses $\mathbf{R}\boldsymbol{\beta} = \mathbf{r}$; and hat-matrix leverage, externally studentized residuals, Cook's distance, DFFITS, and PRESS.
2. **Non-Spherical Errors, Bases & Model Selection (Part II, Chapters 05–09)**: Breusch–Pagan and White tests, MacKinnon–White `HC0`–`HC3` sandwich covariances, and scale-invariant weighted least squares (`WLS`); gap-aware `AR(1)` time-series regression, Newey–West `HAC`, Prais–Winsten, and generalized least squares (`GLS`) on building energy logs; VIF and singular-value collinearity diagnostics on Hald cement; Box–Cox transformations, Stieltjes orthogonal polynomials, Cox–de Boor B-splines, and natural cubic splines; and AIC, BIC, Mallows' $C_p$, k-fold cross-validation, the 1-SE rule, and Freedman's selection-bias paradox.
3. **Regularisation, Robustness, Resampling & GLMs (Part III, Chapters 10–14)**: SVD ridge shrinkage with effective degrees of freedom and GCV alongside active-set coordinate descent for Lasso and Elastic Net; IRLS Huber and redescending Tukey biweight M-estimators, Theil–Sen, and Hunter–Lange continuation MM quantile regression; pairs, residual, and Rademacher wild bootstraps with BCa intervals and Freedman–Lane permutation tests; and iteratively reweighted least squares for logistic, probit, Poisson, Negative Binomial, and Gamma generalized linear models.
4. **Nonlinear, Hierarchical, Nonparametric & Multivariate Models (Part IV, Chapters 15–19)**: Levenberg–Marquardt nonlinear least squares, root-bisected profile-likelihood intervals, and centered Arrhenius kinetics; REML linear mixed-effects models, empirical-Bayes BLUP shrinkage, and boundary likelihood-ratio tests across unbalanced catalyst batches; Nadaraya–Watson, local linear, robust LOESS, Reinsch cubic smoothing splines, and backfitted additive models; PCA, PCR, NIPALS partial least squares, and conjugate Normal-Inverse-Gamma Bayesian regression; and an end-to-end concrete compressive-strength capstone comparing WLS against log-transformation on a common density scale.

## Pedagogical Design

Every chapter follows a consistent six-part structure:

- **1. Learning Objectives and Engineering Context**: Concrete physical measurement setting and decision goals.
- **2. Physical Principles and Statistical Formulation**: Complete inline and display mathematical derivations accompanied by a symbol-and-units table.
- **3. Inside the Algorithm**: Minimal pure-NumPy implementation built and checked with quantitative `assert` statements *before* calling `engregress`, paired with explicit numerical stability watch-outs.
- **4. Library Workflow and Publication Visuals**: Reproducible `engregress` workflows with 200-dpi `josey2024` publication figures and a *How to Read the Figure* guide.
- **5. Summary and Self-Check Questions**: Distilled takeaways and conceptual self-checks with answers.
- **6. Exercises & Worked Solutions**: Three quantitative exercises per chapter (`60` total), each paired with a complete executed notebook and publication figure under **Worked Solutions**.

## Verification & Reproducibility

The core `engregress` library depends on **NumPy only** (`dependencies = ["numpy>=1.24"]`). In the [Validation Report](VALIDATION.md), **209 automated checks** verify the package across three independent tiers:

- **Tier 1 (Exact Identities & NIST StRD Certified Benchmarks)**: 11+ digit agreement on NIST Norris and Longley certified values, Frisch–Waugh–Lovell partial slopes, analytic PRESS vs explicit leave-one-out refits, B-spline partition of unity, Mallows' $C_p(p) = p$, BLUP shrinkage identities, and Jeffreys conjugate OLS equivalence.
- **Tier 2 (External Reference Solvers)**: `statsmodels` (`OLS`, `WLS`, `GLS`, `OLSInfluence`, `HC0`–`HC3`, `HAC`, `GLM` across Binomial/Probit/Poisson/Gamma, `NegativeBinomial`, `RLM`, `QuantReg`, `MixedLM`, `lowess`), `scikit-learn` (`Ridge`, `Lasso`, `ElasticNet`, `PLSRegression`, `PCA`), and `SciPy` (`stats` quantiles, `boxcox`, `BSpline`, `make_smoothing_spline`, `curve_fit`, `theilslopes`).
- **Tier 3 (Monte Carlo Coverage, Power & Fault-Injected Datasets)**: Multi-thousand-trial confidence and prediction interval coverage under spherical and heteroscedastic noise, Freedman's paradox size inflation, bootstrap and permutation calibration, and automated fault recovery across all six bundled engineering CSV datasets.

## Companion Open Textbooks

- [**Bayesian Optimization from Scratch in Python (`engbayesopt`)**](https://github.com/ktwyw/engbayesopt) — Gaussian-process surrogates, acquisition policies, constrained/multi-objective/multi-fidelity extensions, and sequential experimental design.
- [**Design of Experiments & Response Surface Methodology (`engdoe`)**](https://github.com/ktwyw/engdoe) — Factorial screening, Central Composite Designs, and response-surface optimization.
- [**Computational Rheology Trilogy (`fundamentals`, `applied`, `advanced`)**](https://github.com/ktwyw/computational-rheology-fundamentals) — Continuum mechanics, viscometric constitutive fitting, and spectral/finite-element viscoelastic CFD.
- [**Computational Polymer Physics (`polyphys`)**](https://github.com/ktwyw/polyphys) — Chain statistics, Flory–Huggins phase equilibria, rubber elasticity, and reptation dynamics.
- [**Molecular Simulations I: Foundations (`molecular-simulations-1-foundations`)**](https://github.com/ktwyw/molecular-simulations-1-foundations) — Statistical mechanics, Monte Carlo, and Molecular Dynamics from scratch.
- [**Computational Materials Science (`computational-materials-science`)**](https://github.com/ktwyw/computational-materials-science) — Phase-field kinetics, crystal defects, and multiscale materials modeling.
