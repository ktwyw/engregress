# Theory Notes

A concise mathematical overview of the formulations implemented across `engregress`, the invariants verified in [`VALIDATION.md`](VALIDATION.md), and the primary literature behind each module.

## 1. The Linear Model and Hat-Matrix Diagnostics (`linear`, `diagnostics`)

Ordinary least squares chooses $\hat{\boldsymbol{\beta}} \in \mathbb{R}^p$ to minimize $\lVert \mathbf{y} - \mathbf{X}\boldsymbol{\beta}\rVert_2^2$. Geometrically, the fitted vector $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$ is the orthogonal projection of $\mathbf{y}$ onto $\operatorname{col}(\mathbf{X})$, where $\mathbf{H} = \mathbf{X}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}$ satisfies $\mathbf{H}^2 = \mathbf{H}$ and $\mathbf{H}^{\top} = \mathbf{H}$, leaving the residual vector $\mathbf{e} = (\mathbf{I}_n - \mathbf{H})\mathbf{y}$ orthogonal to every column of $\mathbf{X}$ ( $\mathbf{X}^{\top}\mathbf{e} = \mathbf{0}$ ). Factoring $\mathbf{X} = \mathbf{Q}\mathbf{R}$ with $\mathbf{Q}^{\top}\mathbf{Q} = \mathbf{I}_p$ solves $\mathbf{R}\hat{\boldsymbol{\beta}} = \mathbf{Q}^{\top}\mathbf{y}$ with condition number $\kappa(\mathbf{X})$, whereas explicitly forming $\mathbf{X}^{\top}\mathbf{X}$ squares the condition number to $\kappa(\mathbf{X})^2$ and loses up to half the available IEEE-754 float64 digits on ill-conditioned benchmarks such as NIST Longley.

Under spherical errors $\mathbb{E}[\boldsymbol{\varepsilon}] = \mathbf{0}$ and $\operatorname{Cov}(\boldsymbol{\varepsilon}) = \sigma^2 \mathbf{I}_n$, $\operatorname{Cov}(\hat{\boldsymbol{\beta}}) = \sigma^2 (\mathbf{X}^{\top}\mathbf{X})^{-1} = \sigma^2 \mathbf{R}^{-1}\mathbf{R}^{-\top}$ and $s^2 = \mathbf{e}^{\top}\mathbf{e}/(n - p)$ is unbiased for $\sigma^2$. Under Gaussian errors, the $1 - \alpha$ confidence interval for the conditional mean $\mathbf{x}_0^{\top}\boldsymbol{\beta}$ and prediction interval for a future observation $y_0 = \mathbf{x}_0^{\top}\boldsymbol{\beta} + \varepsilon_0$ are

$$
\mathbf{x}_0^{\top}\hat{\boldsymbol{\beta}} \pm t_{1-\alpha/2, n-p} s \sqrt{\mathbf{x}_0^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{x}_0}, \qquad
\mathbf{x}_0^{\top}\hat{\boldsymbol{\beta}} \pm t_{1-\alpha/2, n-p} s \sqrt{1 + \mathbf{x}_0^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{x}_0}.
$$

Any full-row-rank linear hypothesis $\mathbf{R}_h \boldsymbol{\beta} = \mathbf{r}$ with $q$ rows is tested by

$$
F = \frac{(\mathbf{R}_h\hat{\boldsymbol{\beta}} - \mathbf{r})^{\top}\left[\mathbf{R}_h(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{R}_h^{\top}\right]^{-1}(\mathbf{R}_h\hat{\boldsymbol{\beta}} - \mathbf{r})}{q s^2} \sim F_{q, n-p}.
$$

Case-deletion diagnostics follow algebraically from Sherman–Morrison–Woodbury without refitting: leverage $h_{ii} = \lVert \mathbf{q}_i \rVert_2^2$, internally studentized residuals $r_i = e_i / (s\sqrt{1 - h_{ii}})$, externally studentized residuals $t_i = e_i / (s_{(i)}\sqrt{1 - h_{ii}})$, exact leave-one-out prediction errors $e_{i,(-i)} = e_i / (1 - h_{ii})$ (`PRESS`), and Cook's distance $D_i = (r_i^2 / p) h_{ii} / (1 - h_{ii})$ (undefined when $h_{ii} = 1$ ). Specification tests examine auxiliary regressions of squared or lagged residuals: Breusch–Pagan and White (heteroscedasticity), Durbin–Watson and Breusch–Godfrey (serial correlation), Jarque–Bera and Shapiro–Francia (normality), and Ramsey's `RESET` (functional-form nonlinearity).

## 2. Non-Spherical Errors: Sandwich Covariances, WLS, and GLS (`errors`)

When $\operatorname{Cov}(\boldsymbol{\varepsilon}) = \sigma^2 \boldsymbol{\Omega}$ with $\boldsymbol{\Omega} \ne \mathbf{I}_n$, OLS remains unbiased but inefficient and $s^2(\mathbf{X}^{\top}\mathbf{X})^{-1}$ is inconsistent. White's heteroscedasticity-consistent sandwich estimator replaces the middle factor by $\sum_{i=1}^n \tilde{e}_i^2 \mathbf{x}_i \mathbf{x}_i^{\top}$, with finite-sample leverage corrections `HC2` ( $\tilde{e}_i^2 = e_i^2/(1 - h_{ii})$ ) and `HC3` ( $\tilde{e}_i^2 = e_i^2/(1 - h_{ii})^2$; MacKinnon & White 1985), while Newey–West `HAC` adds Bartlett-weighted sample autocovariances up to lag $L$.

When $\boldsymbol{\Omega}$ is known up to a scale factor $\sigma^2$, Cholesky whitening $\boldsymbol{\Omega} = \mathbf{L}\mathbf{L}^{\top}$ (or $\mathbf{W}^{1/2} = \operatorname{diag}(\sqrt{w_i})$ in `WLS`) transforms $\tilde{\mathbf{y}} = \mathbf{L}^{-1}\mathbf{y}$ and $\tilde{\mathbf{X}} = \mathbf{L}^{-1}\mathbf{X}$ back to spherical errors. Centered goodness of fit compares $\operatorname{RSS} = \lVert \tilde{\mathbf{y}} - \tilde{\mathbf{X}}\hat{\boldsymbol{\beta}}\rVert_2^2$ against projection onto the whitened intercept line $\mathbf{L}^{-1}\mathbf{1}_n$, and the exact Gaussian log-likelihood on the original response scale includes the whitening Jacobian $-\sum_{i=1}^n \ln L_{ii}$ ( $+\frac{1}{2}\sum_{i=1}^n \ln w_i$ for `WLS`), ensuring invariance under arbitrary positive rescaling of $\mathbf{w}$ or $\boldsymbol{\Omega}$ and out-of-sample prediction variance $s^2(w_0^{-1} + \mathbf{x}_0^{\top}(\mathbf{X}^{\top}\mathbf{W}\mathbf{X})^{-1}\mathbf{x}_0)$. For `AR(1)` errors across irregularly gapped timestamps $t_1 < \dots < t_n$, $\Omega_{ij} = \rho^{\lvert t_i - t_j\rvert}/(1 - \rho^2)$, and gap-aware Cochrane–Orcutt / Prais–Winsten updates $\hat{\rho}$ strictly over adjacent unit-lag pairs $t_i - t_{i-1} = 1$.

## 3. Transformations, Splines, Model Selection, and Regularisation (`transforms`, `selection`, `regularized`)

For strictly positive responses $y_i > 0$, the Box–Cox family $y_i^{(\lambda)} = (y_i^{\lambda} - 1)/\lambda$ (continuously $\ln y_i$ at $\lambda = 0$ ) maximizes the profile Gaussian log-likelihood

$$
\ell_{\mathrm{BC}}(\lambda) = -\frac{n}{2}\ln\left(\frac{\operatorname{RSS}(\lambda)}{n}\right) + (\lambda - 1)\sum_{i=1}^n \ln y_i - \frac{n}{2}(1 + \ln 2\pi),
$$

where the Jacobian $(\lambda - 1)\sum \ln y_i$ places every transformed density back onto the common physical $y$ scale. Predictor nonlinearity is represented linearly through three-term Stieltjes orthonormal polynomials (`polynomial(..., orthogonal=True)`), Cox–de Boor B-splines (`bspline`), and boundary-linear natural cubic splines (`natural_spline`).

Model selection trades residual fit against complexity via $\operatorname{AIC}$, $\operatorname{BIC}$, Mallows' $C_p$, $\bar{R}^2$, analytical `LOOCV` from `PRESS`, and k-fold cross-validation (`one_se_rule` applied consistently on the `MSE` and `SE(MSE)` scale). When predictors are collinear or high-dimensional ( $p > n$ ), centered Ridge regression minimizes $\lVert \mathbf{y}_c - \mathbf{X}_s \boldsymbol{\beta}\rVert_2^2 + \lambda \lVert \boldsymbol{\beta}\rVert_2^2$ via SVD with effective degrees of freedom $\operatorname{df}(\lambda) = 1 + \sum_{j=1}^p s_j^2/(s_j^2 + \lambda)$, while Elastic Net and Lasso minimize

$$
\frac{1}{2n}\lVert \mathbf{y}_c - \mathbf{X}_s \boldsymbol{\beta}\rVert_2^2 + \lambda\left(\alpha \lVert \boldsymbol{\beta}\rVert_1 + \frac{1 - \alpha}{2}\lVert \boldsymbol{\beta}\rVert_2^2\right)
$$

via variance-scaled active-set coordinate descent with full post-convergence Karush–Kuhn–Tucker verification.

## 4. Robust Estimation, Quantile Regression, and Resampling (`robust`, `resampling`)

M-estimators replace quadratic loss with $\sum_{i=1}^n \rho((y_i - \mathbf{x}_i^{\top}\boldsymbol{\beta})/\hat{s})$ using `MAD` scale $\hat{s}$ and solve iteratively reweighted least squares with bounded Huber weights or redescending Tukey biweight weights, using Huber's $n - p$ degrees-of-freedom H1 asymptotic covariance. Conditional quantile regression minimizes the check loss $\sum_{i=1}^n \rho_{\tau}(y_i - \mathbf{x}_i^{\top}\boldsymbol{\beta})$ via Hunter and Lange's (2000) scale-equivariant continuation MM quadratic majorization solved at each smoothing stage by QR-based `WLS`. Nonparametric uncertainty quantification uses pairs, residual, and Rademacher wild bootstraps (`bca_ci` bias-corrected and accelerated intervals) alongside Freedman–Lane partial-residual permutation tests.

## 5. Generalized Linear Models (`glm`)

A generalized linear model links $\mu_i = \mathbb{E}[Y_i \mid \mathbf{x}_i]$ to $\eta_i = \mathbf{x}_i^{\top}\boldsymbol{\beta} + o_i$ via $g(\mu_i) = \eta_i$ with exponential-family variance $\operatorname{Var}(Y_i) = \phi V(\mu_i)$. Maximum likelihood proceeds by Fisher scoring / `IRLS` on working responses $z_i = (\eta_i - o_i) + (y_i - \mu_i)/(\mathrm{d}\mu_i/\mathrm{d}\eta_i)$ with weights $w_i = (\mathrm{d}\mu_i/\mathrm{d}\eta_i)^2 / V(\mu_i)$. Overdispersed count models estimate the Negative Binomial shape $\theta$ via safeguarded Newton steps on $\ln \theta$ using analytic Bernoulli-asymptotic digamma and trigamma scores, and Gamma GLMs evaluate the exact maximum-likelihood shape parameter so nested likelihood-ratio tests are guaranteed non-negative.

## 6. Nonlinear Least Squares and Linear Mixed Models (`nonlinear`, `mixed`)

Nonlinear regression minimizes $\sum_{i=1}^n w_i [y_i - f(x_i; \boldsymbol{\theta})]^2$ via scale-invariant Levenberg–Marquardt steps $(\mathbf{J}^{\top}\mathbf{W}\mathbf{J} + \mu \mathbf{D})\boldsymbol{\delta} = \mathbf{J}^{\top}\mathbf{W}\mathbf{e}$, paired with delta-method prediction bands and root-bisected profile-likelihood confidence intervals $\operatorname{RSS}_{\mathrm{prof}}(\theta_j) \le \operatorname{RSS}(\hat{\boldsymbol{\theta}})[1 + F_{1, n-p; 1-\alpha}/(n - p)]$.

Linear mixed-effects models $\mathbf{y}_i = \mathbf{X}_i\boldsymbol{\beta} + \mathbf{Z}_i\mathbf{u}_i + \boldsymbol{\varepsilon}_i$ with $\mathbf{u}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{G})$ and $\boldsymbol{\varepsilon}_i \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}_{n_i})$ induce block marginal covariance $\mathbf{V}_i = \mathbf{Z}_i\mathbf{G}\mathbf{Z}_i^{\top} + \sigma^2 \mathbf{I}_{n_i}$. Restricted maximum likelihood (`REML`) maximizes the error-contrast log-likelihood to eliminate downward `ML` variance bias, yielding empirical-Bayes best linear unbiased predictors (`BLUPs`) that shrink each group's mean residual $\bar{e}_i$ toward zero in a random-intercept model by the reliability factor

$$
\hat{u}_{0i} = \frac{n_i \hat{\sigma}_g^2}{n_i \hat{\sigma}_g^2 + \hat{\sigma}^2} \bar{e}_i.
$$

Boundary hypotheses $H_0 : \sigma_g^2 = 0$ are tested against the $0.5 \chi_0^2 + 0.5 \chi_1^2$ mixture of Self and Liang (1987).

## 7. Nonparametric Smoothing, Latent Variables, and Conjugate Bayes (`nonparametric`, `multivariate`)

Kernel smoothers, local polynomials, robust `LOESS`, and Reinsch natural cubic smoothing splines are linear smoothers $\hat{\mathbf{y}} = \mathbf{S}_{\lambda}\mathbf{y}$ with effective degrees of freedom $\operatorname{df} = \operatorname{tr}(\mathbf{S}_{\lambda})$ and generalized cross-validation criterion $\operatorname{GCV}(\lambda) = n^{-1}\lVert \mathbf{y} - \hat{\mathbf{y}}\rVert_2^2 / (1 - \operatorname{df}/n)^2$; additive models combine multiple univariate smooths by centered Gauss–Seidel backfitting. For wide spectroscopic matrices ( $p \gg n$ ), `PCA`/`PCR` and `NIPALS` partial least squares project $\mathbf{X}$ onto $A \ll p$ orthogonal scores maximizing predictor variance (`PCR`) or predictor–response covariance (`PLS`). Finally, conjugate Normal-Inverse-Gamma Bayesian regression updates $(\mathbf{m}_0, \mathbf{V}_0, a_0, b_0)$ in closed form without catastrophic quadratic cancellation via $b_n = b_0 + \frac{1}{2}[\lVert \mathbf{y} - \mathbf{X}\mathbf{m}_n\rVert_2^2 + (\mathbf{m}_n - \mathbf{m}_0)^{\top}\mathbf{V}_0^{-1}(\mathbf{m}_n - \mathbf{m}_0)]$, recovering frequentist `OLS` exactly in the Jeffreys reference limit ( $\mathbf{V}_0^{-1} = \mathbf{0}$, $a_0 = -p/2$, $b_0 = 0$ ) and unpenalized-intercept `Ridge` under $\mathbf{V}_0^{-1} = \operatorname{diag}(0, \lambda, \dots, \lambda)$.
