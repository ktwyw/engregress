# Notation and Mathematical Conventions

Throughout the 20 chapters, worked solutions, and `engregress` source modules, scalars are typeset in italic ( $y_i$, $\sigma^2$, $\lambda$ ), column vectors in bold lowercase ( $\mathbf{y} \in \mathbb{R}^n$, $\boldsymbol{\beta} \in \mathbb{R}^p$ ), and matrices in bold uppercase ( $\mathbf{X} \in \mathbb{R}^{n \times p}$, $\mathbf{H} \in \mathbb{R}^{n \times n}$ ). Unless explicitly stated otherwise, the first column of $\mathbf{X}$ is the unit intercept column $\mathbf{1}_n = (1, \dots, 1)^{\top}$.

## Linear Model, Geometry, and Diagnostics (`linear`, `diagnostics`)

| Symbol | Domain / Formula | Meaning |
|---|---|---|
| $n, p$ | $n \ge p \ge 1$ | Number of observations and number of design-matrix columns |
| $\mathbf{X}, \mathbf{y}$ | $\mathbb{R}^{n \times p}, \mathbb{R}^n$ | Design matrix and observed response vector |
| $\boldsymbol{\beta}, \hat{\boldsymbol{\beta}}$ | $\mathbb{R}^p$ | True parameter vector and QR least-squares estimate $\mathbf{R}^{-1}\mathbf{Q}^{\top}\mathbf{y}$ |
| $\mathbf{Q}, \mathbf{R}$ | $\mathbb{R}^{n \times p}, \mathbb{R}^{p \times p}$ | Thin orthonormal-column factor ( $\mathbf{Q}^{\top}\mathbf{Q} = \mathbf{I}_p$ ) and upper-triangular factor ( $\mathbf{X} = \mathbf{Q}\mathbf{R}$ ) |
| $\mathbf{H}$ | $\mathbf{Q}\mathbf{Q}^{\top} = \mathbf{X}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}$ | Orthogonal projection (hat) matrix onto $\operatorname{col}(\mathbf{X})$; leverage $h_{ii} = H_{ii} \in [0, 1]$ |
| $\hat{\mathbf{y}}, \mathbf{e}$ | $\mathbf{H}\mathbf{y}, (\mathbf{I}_n - \mathbf{H})\mathbf{y}$ | Fitted values and raw residuals satisfying $\mathbf{X}^{\top}\mathbf{e} = \mathbf{0}$ |
| $\operatorname{RSS}, \operatorname{TSS}$ | $\mathbf{e}^{\top}\mathbf{e}$, $\sum_{i=1}^n (y_i - \bar{y})^2$ | Residual sum of squares and centered total sum of squares |
| $s^2, s$ | $\operatorname{RSS} / (n - p)$, $\sqrt{s^2}$ | Unbiased error-variance estimate (`sigma2`) and residual standard deviation (`sigma`) |
| $R^2, \bar{R}^2$ | $1 - \operatorname{RSS}/\operatorname{TSS}$, $1 - \frac{\operatorname{RSS}/(n-p)}{\operatorname{TSS}/(n-d_0)}$ | Coefficient of determination and degrees-of-freedom adjusted $R^2$ |
| $r_i, t_i$ | $\frac{e_i}{s\sqrt{1 - h_{ii}}}$, $\frac{e_i}{s_{(i)}\sqrt{1 - h_{ii}}}$ | Internally (`standardized`) and externally (`studentized_external`) studentized residuals |
| $e_{i,(-i)}$ | $e_i / (1 - h_{ii})$ | Leave-one-out (`PRESS`) prediction residual; $\operatorname{PRESS} = \sum_{i=1}^n e_{i,(-i)}^2$ |
| $D_i$ | $\frac{e_i^2}{p s^2}\frac{h_{ii}}{(1 - h_{ii})^2}$ | Cook's distance measuring full-fit displacement upon deleting observation $i$ |
| $\operatorname{VIF}_j$ | $(1 - R_j^2)^{-1}$ | Variance inflation factor of column $j$ from regressing $\mathbf{x}_j$ on the remaining predictors |

## Non-Spherical Errors, Selection, and Regularisation (`errors`, `selection`, `regularized`)

| Symbol | Formula / Convention | Meaning |
|---|---|---|
| $\boldsymbol{\Omega}, \mathbf{W}$ | $\operatorname{Cov}(\boldsymbol{\varepsilon}) = \sigma^2 \boldsymbol{\Omega}$, $\mathbf{W} = \operatorname{diag}(w_1, \dots, w_n)$ | Error correlation/variance structure and inverse-variance WLS weight matrix |
| $\mathbf{L}$ | $\boldsymbol{\Omega} = \mathbf{L}\mathbf{L}^{\top}$ | Lower-triangular Cholesky factor used to whiten $(\tilde{\mathbf{X}}, \tilde{\mathbf{y}}) = (\mathbf{L}^{-1}\mathbf{X}, \mathbf{L}^{-1}\mathbf{y})$ |
| $\widehat{\mathbf{V}}_{\mathrm{HC}k}$ | $(\mathbf{X}^{\top}\mathbf{X})^{-1}(\mathbf{X}^{\top}\widehat{\boldsymbol{\Omega}}_k \mathbf{X})(\mathbf{X}^{\top}\mathbf{X})^{-1}$ | Heteroscedasticity-consistent sandwich covariance (`HC0`, `HC1`, `HC2`, `HC3`) |
| $\rho$ | $\varepsilon_t = \rho \varepsilon_{t-1} + u_t$, $\lvert\rho\rvert < 1$ | First-order autoregressive (`AR(1)`) error correlation (`cochrane_orcutt`) |
| $\operatorname{AIC}, \operatorname{BIC}$ | $-2\ell(\hat{\boldsymbol{\theta}}) + 2k$, $-2\ell(\hat{\boldsymbol{\theta}}) + k\ln n$ | Akaike and Schwarz Bayesian information criteria (including Gaussian weight/transform Jacobians) |
| $C_p$ | $\operatorname{RSS}_p / \hat{\sigma}_{\mathrm{full}}^2 - n + 2p$ | Mallows' $C_p$ unbiased risk proxy |
| $\lambda, \alpha$ | $\lambda \ge 0$, $\alpha \in [0, 1]$ | Regularisation penalty weight and Elastic Net $\ell_1/\ell_2$ mixing ratio (`alpha = 1` is Lasso) |
| $\operatorname{df}(\lambda)$ | $1 + \sum_{j=1}^p \frac{s_j^2}{s_j^2 + \lambda}$ | Effective degrees of freedom of centered Ridge regression (unpenalized intercept $+1$ ) |

## Robust, Generalized Linear, Nonlinear, Mixed, and Multivariate Models

| Symbol | Formula / Convention | Meaning |
|---|---|---|
| $\rho_{\tau}(e)$ | $e(\tau - \mathbf{1}_{e < 0}) = \frac{1}{2}\lvert e\rvert + (\tau - \frac{1}{2})e$ | Asymmetric quantile check loss for quantile $\tau \in (0, 1)$ (`robust.quantile`) |
| $\eta_i, \mu_i$ | $\eta_i = \mathbf{x}_i^{\top}\boldsymbol{\beta} + o_i$, $g(\mu_i) = \eta_i$ | GLM linear predictor (with offset $o_i$ ), conditional mean $\mu_i = \mathbb{E}[Y_i \mid \mathbf{x}_i]$, and link $g$ |
| $V(\mu), \phi, \theta$ | $\operatorname{Var}(Y_i) = \phi V(\mu_i)$; $V_{\mathrm{NB}}(\mu) = \mu + \mu^2/\theta$ | GLM variance function, dispersion parameter $\phi$, and Negative Binomial shape $\theta$ |
| $D(\mathbf{y}; \hat{\boldsymbol{\mu}})$ | $2\sum_{i=1}^n d(y_i, \hat{\mu}_i)$ | Residual deviance of a generalized linear model (`glm.fit`) |
| $\mathbf{J}(\boldsymbol{\theta})$ | $J_{ij} = \partial f(x_i; \boldsymbol{\theta}) / \partial \theta_j$ | Sensitivity Jacobian matrix in Levenberg–Marquardt nonlinear least squares (`nonlinear.fit`) |
| $\mathbf{Z}, \mathbf{u}, \mathbf{G}$ | $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \mathbf{Z}\mathbf{u} + \boldsymbol{\varepsilon}$, $\mathbf{u} \sim \mathcal{N}(\mathbf{0}, \mathbf{G})$ | Random-effects design matrix, latent group deviations (BLUPs $\hat{\mathbf{u}}$ ), and covariance $\mathbf{G}$ (`mixed.fit`) |
| $\operatorname{ICC}$ | $\sigma_g^2 / (\sigma_g^2 + \sigma^2)$ | Intraclass correlation coefficient in a random-intercept mixed model |
| $\mathbf{S}_{\lambda}$ | $\hat{\mathbf{y}} = \mathbf{S}_{\lambda}\mathbf{y}$, $\operatorname{df} = \operatorname{tr}(\mathbf{S}_{\lambda})$ | Linear smoother hat operator and effective degrees of freedom (`nonparametric`) |
| $(a_n, b_n, \mathbf{m}_n, \mathbf{V}_n)$ | $p(\boldsymbol{\beta}, \sigma^2 \mid \mathbf{y}) = \mathcal{N}(\boldsymbol{\beta} \mid \mathbf{m}_n, \sigma^2 \mathbf{V}_n)\operatorname{IG}(\sigma^2 \mid a_n, b_n)$ | Conjugate Normal-Inverse-Gamma posterior hyperparameters (`multivariate.bayesian_linear`) |
