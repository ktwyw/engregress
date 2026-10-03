# Theory notes

A compact map of the ideas behind each module, what the validation suite checks, and where to read more.

## The linear model (`linear`, `diagnostics`)

Least squares chooses b to minimise ‖y − Xb‖²; the fitted values are the orthogonal projection Hy of y onto
the column space of X, H = X(X′X)⁻¹X′, and the residuals are orthogonal to every column (the normal
equations X′e = 0). Solving by QR factorisation keeps the problem's condition number; forming X′X squares it,
which the NIST Longley data expose. Under independent errors with constant variance σ², Cov(b) = σ²(X′X)⁻¹,
and with normal errors the t and F tests, confidence bands for the mean (σ²x₀′(X′X)⁻¹x₀) and prediction bands
(add σ²) are exact. Sequential sums of squares depend on the order of terms; t tests of the full fit are the
"adjusted for everything else" tests. Any linear hypothesis Rb = r is tested by
F = (Rb − r)′[R(X′X)⁻¹R′]⁻¹(Rb − r)/(q s²). Diagnostics rest on the hat matrix: leverage h_ii, standardised
residuals e/(s√(1 − h)), externally studentised residuals (s computed without the point), Cook's distance
(the change in the fit on deletion), DFFITS and DFBETAS; PRESS residuals e/(1 − h) are exact leave-one-out
errors. Specification tests: Breusch-Pagan and White (squared residuals on regressors), Durbin-Watson and
Breusch-Godfrey (serial correlation), Jarque-Bera (skewness and kurtosis), Ramsey's RESET (powers of the
fitted values). *Draper & Smith, Applied Regression Analysis (1998); Seber & Lee, Linear Regression Analysis
(2003); Belsley, Kuh & Welsch, Regression Diagnostics (1980); Cook & Weisberg (1982).*

## Non-spherical errors (`errors`)

When Var(e) = σ²Ω, OLS is unbiased but inefficient and its covariance formula is wrong. The sandwich
(X′X)⁻¹X′ΩX(X′X)⁻¹ with Ω estimated from squared residuals (White 1980; HC2/HC3 corrections of MacKinnon and
White 1985) or from autocovariances with Bartlett weights (Newey and West 1987) gives consistent standard
errors. Weighted and generalised least squares transform the model so that the errors become spherical;
feasible versions estimate the weights (Harvey's multiplicative model) or the AR(1) coefficient
(Cochrane-Orcutt, Prais-Winsten) from residuals. *Greene, Econometric Analysis; Long & Ervin (2000).*

## Transformations, selection and regularisation (`transforms`, `selection`, `regularized`)

The Box-Cox profile likelihood −(n/2) log(RSS(λ)/n) + (λ − 1)Σlog y chooses a power of the response jointly
for the mean, the variance and normality - and may compromise between them. Regression splines (truncated
powers, B-splines by Cox-de Boor, natural cubic splines linear beyond the boundary knots) are linear models
in a flexible basis. Model selection balances fit and size: AIC (penalty 2 per parameter), BIC (log n),
Mallows' Cp (RSS/σ̂² − n + 2p), adjusted R²; cross-validation estimates prediction error directly, and
leave-one-out is free from the PRESS residuals. Selecting and then testing on the same data inflates
significance (Freedman 1983). Ridge regression (X′X + λI)⁻¹X′y shrinks along the small singular values, with
effective df Σd²/(d² + λ) and GCV for λ (Hoerl and Kennard 1970; Golub, Heath and Wahba 1979); the lasso's
L1 penalty gives exact zeros, solved by soft-thresholded coordinate descent (Tibshirani 1996; Friedman,
Hastie and Tibshirani 2010); the elastic net keeps correlated groups together (Zou and Hastie 2005).
*Hastie, Tibshirani & Friedman, The Elements of Statistical Learning (2009); James et al., ISLR (2021).*

## Robust and resampling inference (`robust`, `resampling`)

M-estimators replace squared loss by ρ(e/s): Huber bounds the influence of large residuals, Tukey's biweight
rejects them, both solved by iteratively reweighted least squares with the MAD as scale (Huber 1981;
Holland and Welsch 1977). Quantile regression minimises the check loss and models conditional quantiles
(Koenker and Bassett 1978). Theil-Sen's median of pairwise slopes has breakdown point 29 %. The bootstrap
resamples pairs (no assumptions on the errors), residuals (exchangeable errors) or residual signs (the wild
bootstrap, valid under heteroscedasticity); percentile, basic and BCa intervals (Efron 1987) and permutation
tests complete the toolkit. *Efron & Tibshirani, An Introduction to the Bootstrap (1993); Davison & Hinkley
(1997); Rousseeuw & Leroy, Robust Regression and Outlier Detection (1987).*

## Generalised linear models (`glm`)

A GLM has a linear predictor η = Xb, a link g(μ) = η and a variance function from an exponential family;
maximum likelihood is iteratively reweighted least squares on the working response z = η + (y − μ)/μ′ with
weights μ′²/V(μ) (Nelder and Wedderburn 1972). The deviance replaces the residual sum of squares and its
differences are likelihood-ratio statistics; Pearson χ²/df estimates the dispersion, and values above 1 for
counts call for quasi-likelihood or the negative binomial with its own θ. Complete separation leaves the
logistic MLE undefined. Calibration (Hosmer-Lemeshow) and discrimination (ROC, AUC = Mann-Whitney) are
distinct properties of a classifier. *McCullagh & Nelder, Generalized Linear Models (1989); Agresti,
Categorical Data Analysis (2013); Hilbe, Negative Binomial Regression (2011).*

## Nonlinear and mixed models (`nonlinear`, `mixed`)

Nonlinear least squares linearises the model about the current parameters (the Jacobian) and takes
Gauss-Newton steps, damped by Levenberg-Marquardt when the step would increase the RSS; the asymptotic
covariance s²(J′J)⁻¹ underlies Wald intervals and delta-method bands, and profile-likelihood intervals
(Bates and Watts 1988) follow the true shape of the RSS surface. Reparametrisation (a reference temperature
in Arrhenius fits) cures ill-conditioning. Linear mixed models y = Xb + Zu + e with u ~ N(0, G) have
marginal covariance ZGZ′ + σ²I; REML maximises the likelihood of error contrasts and removes the bias of ML
variance components (Patterson and Thompson 1971); BLUPs shrink group effects towards zero by
nσ_g²/(nσ_g² + σ²); the LR test of a variance component has a boundary null and a 50:50 mixture
distribution (Self and Liang 1987). *Bates & Watts (1988); Seber & Wild (1989); Pinheiro & Bates,
Mixed-Effects Models in S and S-PLUS (2000); Gelman & Hill (2007).*

## Nonparametric regression and chemometrics (`nonparametric`, `multivariate`)

Kernel, local polynomial and LOESS smoothers (Nadaraya 1964; Cleveland 1979; Fan and Gijbels 1996) and
smoothing splines (Reinsch 1967; Green and Silverman 1994) are all linear in y with a hat matrix whose trace is
the effective degrees of freedom; GCV chooses the bandwidth or λ. Local linear fitting removes the boundary
bias of the local constant smoother; the natural spline's boundary condition does the same. Additive models
fit one smooth per predictor by backfitting (Hastie and Tibshirani 1990). PCA by SVD, principal component
regression and partial least squares (Wold; NIPALS algorithm; Martens and Naes 1989) handle p ≫ n by
projecting onto a few latent variables, PLS choosing them for covariance with y. Conjugate Bayesian
regression with a normal-inverse-gamma prior has a closed-form posterior whose mean is a ridge estimate and
whose flat-prior limit is least squares. *Wasserman, All of Nonparametric Statistics (2006); Wood, Generalized
Additive Models (2017); Martens & Naes, Multivariate Calibration (1989); Gelman et al., Bayesian Data Analysis.*
