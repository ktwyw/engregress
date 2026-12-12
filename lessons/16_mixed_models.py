# %% [markdown]
# # 16 · Linear Mixed Models: Batch Hierarchy, REML Variance Components, and Empirical-Bayes Shrinkage
#
# Measurements collected across catalyst lots, pilot-plant campaigns, or wafer cassettes violate the ordinary-least-squares assumption of independent errors because observations within the same group share unmeasured feedstock and preparation shifts. Complete pooling ignores that hierarchy and misstates standard errors; separate per-group fits squander degrees of freedom, overfit sparse groups, and cannot generalize to a new batch. Linear mixed-effects models partition variation into between-group covariance $\mathbf{G}$ and within-group noise $\sigma^2 \mathbf{I}$, estimate variance components without degrees-of-freedom bias via restricted maximum likelihood (REML), and predict individual batch trajectories through empirical-Bayes shrinkage (best linear unbiased prediction, BLUP).
#
# **Course:** *Regression Analysis from Scratch in Python* — Part IV: Nonlinear, Hierarchical, Nonparametric, and Multivariate Regression
#
# **Prerequisites:** Chapters 03 (Multiple Linear Regression), 05 (Generalized Least Squares), and 15 (Derivative-Free Optimization).
#
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Diagnose** why complete-pooling OLS and no-pooling fixed-effect or per-batch OLS analyses fail on unbalanced hierarchical engineering data.
# 2. **Derive** the marginal block-diagonal covariance $\sigma^2 \mathbf{V}_i$, the intraclass correlation coefficient (ICC), and the profiled ML and REML criteria via groupwise Cholesky factorization.
# 3. **Implement** the REML profile deviance and empirical-Bayes BLUP equations from scratch in pure NumPy, verifying exact agreement with `engregress.mixed.fit` and `mixed.lr_test_random_effect`.
# 4. **Quantify** group-size-dependent BLUP shrinkage on `batches.csv` — distinguishing exact mean-residual intercept shrinkage from noisy 3-point quadratic extrapolation on sparse batches.
#
# ### Engineering Context
#
# In `batches.csv`, catalytic reaction yield ( $\%$ ) is measured across catalyst loadings $L \in [0.5, 4.0]\ \mathrm{wt\%}$ for $m = 20$ manufactured catalyst batches ( $n = 150$ total runs). Eighteen batches are tested across all $n_i = 8$ loadings, whereas **two** batches — Batch `7` and Batch `15` — were halted early after only $n_i = 3$ low-loading runs ( $L \in \{0.5, 1.0, 1.5\}\ \mathrm{wt\%}$ ). Fitting a three-parameter quadratic response $y_{ij} = \beta_0 + \beta_1 L_{ij} + \beta_2 L_{ij}^2 + \varepsilon_{ij}$ separately to every batch (`mixed.group_ols`) produces finite coefficients for all 20 batches because $n_i \ge p = 3$ everywhere, yet leaves $n_i - p = 0$ residual degrees of freedom on Batches `7` and `15`: their unpooled parabolas interpolate three noisy points and diverge wildly across $[1.5, 4.0]\ \mathrm{wt\%}$. A mixed model borrows curvature and slope strength across all 20 batches while preserving genuine batch-to-batch heterogeneity and predicting unseen future batches.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Partition $n = \sum_{i=1}^m n_i$ observations into $m$ independent groups $\mathcal{B}_1, \dots, \mathcal{B}_m$. Within group $i$, response vector $\mathbf{y}_i \in \mathbb{R}^{n_i}$ combines population fixed effects $\boldsymbol{\beta} \in \mathbb{R}^p$ with group-specific random effects $\mathbf{u}_i \in \mathbb{R}^q$:
#
# $$
# \mathbf{y}_i = \mathbf{X}_i \boldsymbol{\beta} + \mathbf{Z}_i \mathbf{u}_i + \boldsymbol{\varepsilon}_i, \qquad \mathbf{u}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{G}), \qquad \boldsymbol{\varepsilon}_i \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}_{n_i}),
# $$
#
# with $\mathbf{u}_i$ and $\boldsymbol{\varepsilon}_i$ mutually independent across and within groups. Factoring out $\sigma^2$ via the relative covariance matrix $\mathbf{G}_{\mathrm{rel}} = \sigma^{-2}\mathbf{G}$ gives the marginal distribution of $\mathbf{y}_i$:
#
# $$
# \mathbf{y}_i \sim \mathcal{N}\left(\mathbf{X}_i \boldsymbol{\beta}, \sigma^2 \mathbf{V}_i\right), \qquad \mathbf{V}_i(\boldsymbol{\theta}) = \mathbf{I}_{n_i} + \mathbf{Z}_i \mathbf{G}_{\mathrm{rel}}(\boldsymbol{\theta})\mathbf{Z}_i^{\top},
# $$
#
# where $\boldsymbol{\theta}$ parameterizes $\mathbf{G}_{\mathrm{rel}} \succeq \mathbf{0}$ unconstrainedly ( $\theta_0 = \ln(\sigma_g / \sigma)$ for $q = 1$; log relative standard deviations plus $\operatorname{atanh}(\rho)$ for $q = 2$ ). For the random-intercept model ( $q = 1$, $\mathbf{Z}_i = \mathbf{1}_{n_i}$, $\mathbf{G} = [\sigma_g^2]$ ), any two observations $j \ne j'$ in the same batch share correlation equal to the **intraclass correlation coefficient**:
#
# $$
# \rho_{\mathrm{ICC}} = \frac{\operatorname{Cov}(y_{ij}, y_{ij'})}{\sqrt{\operatorname{Var}(y_{ij})\operatorname{Var}(y_{ij'})}} = \frac{\sigma_g^2}{\sigma_g^2 + \sigma^2}.
# $$
#
# ### Blockwise Cholesky Profiling for ML and REML
#
# For any trial $\boldsymbol{\theta}$, factoring each small $(n_i \times n_i)$ block $\mathbf{V}_i = \mathbf{L}_i \mathbf{L}_i^{\top}$ in $\mathcal{O}(\sum_i n_i^3)$ operations whitens $(\tilde{\mathbf{X}}_i, \tilde{\mathbf{y}}_i) = (\mathbf{L}_i^{-1}\mathbf{X}_i, \mathbf{L}_i^{-1}\mathbf{y}_i)$ and yields the generalized-least-squares fixed-effect profile estimator and weighted residual sum of squares:
#
# $$
# \hat{\boldsymbol{\beta}}(\boldsymbol{\theta}) = \mathbf{M}(\boldsymbol{\theta})^{-1}\sum_{i=1}^m \tilde{\mathbf{X}}_i^{\top}\tilde{\mathbf{y}}_i, \qquad \mathbf{M}(\boldsymbol{\theta}) = \sum_{i=1}^m \tilde{\mathbf{X}}_i^{\top}\tilde{\mathbf{X}}_i, \qquad \operatorname{RSS}_{\mathbf{V}}(\boldsymbol{\theta}) = \sum_{i=1}^m \lVert \tilde{\mathbf{y}}_i - \tilde{\mathbf{X}}_i\hat{\boldsymbol{\beta}}(\boldsymbol{\theta}) \rVert_2^2.
# $$
#
# Maximum likelihood sets $\hat{\sigma}_{\mathrm{ML}}^2 = \operatorname{RSS}_{\mathbf{V}} / n$ and minimizes $\sum_i \ln\det \mathbf{V}_i + n \ln \hat{\sigma}_{\mathrm{ML}}^2 + n$. Because ML ignores the $p$ degrees of freedom consumed by $\hat{\boldsymbol{\beta}}$, it biases variance components downward. **Restricted maximum likelihood (REML)** maximizes the likelihood of $n - p$ error contrasts orthogonal to $\mathbf{X}$, setting $\hat{\sigma}_{\mathrm{REML}}^2 = \operatorname{RSS}_{\mathbf{V}} / (n - p)$ and minimizing
#
# $$
# -2 \ell_{\mathrm{REML}}(\boldsymbol{\theta}) - (n - p)\ln(2\pi) = \sum_{i=1}^m \ln\det \mathbf{V}_i + (n - p)\ln \hat{\sigma}_{\mathrm{REML}}^2 + (n - p) + \ln\det \mathbf{M}(\boldsymbol{\theta}).
# $$
#
# Testing $H_0 : \sigma_g = 0$ places the null hypothesis on the boundary of $[0, \infty)$; by Self and Liang (1987), the ML likelihood-ratio statistic $\operatorname{LR} = 2(\ell_{\mathrm{ML}, 1} - \ell_{\mathrm{ML}, 0})$ follows the asymptotic $50:50$ boundary mixture $\frac{1}{2}\delta_0 + \frac{1}{2}\chi_1^2$, so $p = \frac{1}{2}\mathbb{P}(\chi_1^2 \ge \operatorname{LR})$ for $\operatorname{LR} > 0$.
#
# ### Empirical-Bayes BLUPs and Exact Random-Intercept Shrinkage
#
# Conditioning the joint Gaussian distribution of $(\mathbf{u}_i, \mathbf{y}_i)$ on observed $\mathbf{y}_i$ at $(\hat{\boldsymbol{\beta}}, \hat{\boldsymbol{\theta}})$ gives the empirical-Bayes **best linear unbiased predictor (BLUP)**:
#
# $$
# \hat{\mathbf{u}}_i = \mathbb{E}[\mathbf{u}_i \mid \mathbf{y}_i] = \hat{\mathbf{G}}_{\mathrm{rel}}\mathbf{Z}_i^{\top}\hat{\mathbf{V}}_i^{-1}\left(\mathbf{y}_i - \mathbf{X}_i\hat{\boldsymbol{\beta}}\right).
# $$
#
# For the random-intercept model ( $\mathbf{Z}_i = \mathbf{1}_{n_i}$, $\hat{\mathbf{G}}_{\mathrm{rel}} = [\hat{\sigma}_g^2 / \hat{\sigma}^2]$ ), applying the Sherman–Morrison identity $(\mathbf{I}_{n_i} + \gamma \mathbf{1}_{n_i}\mathbf{1}_{n_i}^{\top})^{-1}\mathbf{1}_{n_i} = \mathbf{1}_{n_i} / (1 + n_i \gamma)$ collapses $\hat{u}_{0i}$ into a scalar shrinkage of the **per-batch mean fixed-effect residual** $\bar{e}_i$:
#
# $$
# \hat{u}_{0i} = w_i \bar{e}_i, \qquad w_i = \frac{n_i \hat{\sigma}_g^2}{n_i \hat{\sigma}_g^2 + \hat{\sigma}^2} \in (0, 1), \qquad \bar{e}_i = \frac{1}{n_i}\sum_{j \in \mathcal{B}_i}\left(y_{ij} - \mathbf{x}_{ij}^{\top}\hat{\boldsymbol{\beta}}\right).
# $$
#
# Small batches ( $n_i = 3$ ) receive a smaller shrinkage factor $w_i$ than large batches ( $n_i = 8$ ), pulling noisy batch averages closer to the population curve $\mathbf{x}^{\top}\hat{\boldsymbol{\beta}}$. Crucially, $\hat{u}_{0i}$ shrinks $\bar{e}_i$ — *not* the uncentered quadratic `group_ols` intercept $\hat{\beta}_{0i}^{\mathrm{OLS}} - \hat{\beta}_0$ at $L = 0$, which mixes level shifts with unstable 3-point curvature extrapolation.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $L_{ij}, y_{ij}$ | Catalyst loading and reaction yield for run $j$ of batch $i$ | $\mathrm{wt\%}$, $\%$ |
# | $m, n_i, n$ | Number of batches ( $20$ ), runs in batch $i$ ( $3$ or $8$ ), and total runs ( $150$ ) | Integer counts |
# | $\mathbf{X}_i, \boldsymbol{\beta}$ | Fixed-effect design block $(n_i \times p)$ and population coefficient vector | Design units, $\%$ per unit |
# | $\mathbf{Z}_i, \mathbf{u}_i$ | Random-effect design block $(n_i \times q)$ and batch random-effect vector | Design units, $\%$ per unit |
# | $\mathbf{G}, \sigma^2$ | Random-effect covariance $(q \times q)$ and within-batch error variance | $\%^2$ (and slope units), $\%^2$ |
# | $\sigma_g, \sigma_s, \rho$ | Random-intercept SD, random-slope SD, and intercept–slope correlation | $\%$, $\%\ \mathrm{wt\%^{-1}}$, dimensionless |
# | $\rho_{\mathrm{ICC}}$ | Intraclass correlation $\sigma_g^2 / (\sigma_g^2 + \sigma^2)$ | Dimensionless in $[0, 1)$ |
# | $\bar{e}_i, w_i, \hat{u}_{0i}$ | Batch mean fixed-effect residual, shrinkage weight, and intercept BLUP | $\%$, dimensionless, $\%$ |

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import mixed as mm
from engregress import nonlinear as nl

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `engregress.mixed`, we build the blockwise Cholesky REML profile objective in pure NumPy for the random-intercept quadratic model $y_{ij} = \beta_0 + \beta_1 L_{ij} + \beta_2 L_{ij}^2 + u_{0i} + \varepsilon_{ij}$ on `batches.csv`. Minimizing the 1-D profile objective over $\theta = \ln(\sigma_g / \sigma)$ via `nl.nelder_mead`, we recover $\hat{\boldsymbol{\beta}}$, $\hat{\sigma}_g$, $\hat{\sigma}$, $\hat{\rho}_{\mathrm{ICC}}$, $\ell_{\mathrm{REML}}$, and all 20 batch BLUPs, and verify both agreement with `mm.fit` and the exact Sherman–Morrison shrinkage identity $\hat{u}_{0i} = w_i \bar{e}_i$.

# %%
bt = pd.read_csv(datasets.path("batches.csv"), comment="#")
L_vec = bt.loading.to_numpy()
X_bt = lm.design(L_vec, L_vec**2)
y_bt = bt["yield"].to_numpy()
grp_bt = bt.batch.to_numpy()
names_bt = ["const", "loading", "loading^2"]

levels_bt = np.unique(grp_bt)
blocks_bt = [np.flatnonzero(grp_bt == lv) for lv in levels_bt]
sizes_bt = np.array([len(b) for b in blocks_bt])


def reml_intercept_np(log_rel_sd: float) -> tuple[float, np.ndarray, float, np.ndarray]:
    """Pure-NumPy blockwise Cholesky REML profile criterion for q = 1 random intercept."""
    n_tot, p_col = X_bt.shape
    g_rel = math.exp(2.0 * float(log_rel_sd))
    XtVX = np.zeros((p_col, p_col))
    XtVy = np.zeros(p_col)
    ytVy = 0.0
    logdet_V = 0.0
    for idx_b in blocks_bt:
        m_i = len(idx_b)
        V_i = np.eye(m_i) + g_rel * np.ones((m_i, m_i))
        L_chol = np.linalg.cholesky(V_i)
        Xs = np.linalg.solve(L_chol, X_bt[idx_b])
        ys = np.linalg.solve(L_chol, y_bt[idx_b])
        XtVX += Xs.T @ Xs
        XtVy += Xs.T @ ys
        ytVy += float(ys @ ys)
        logdet_V += 2.0 * float(np.sum(np.log(np.diag(L_chol))))
    beta_gls = np.linalg.solve(XtVX, XtVy)
    rss_v = float(ytVy - XtVy @ beta_gls)
    s2_reml = rss_v / (n_tot - p_col)
    obj_val = logdet_V + (n_tot - p_col) * math.log(s2_reml) + (n_tot - p_col) + float(np.linalg.slogdet(XtVX)[1])
    return obj_val, beta_gls, s2_reml, XtVX


opt_np = nl.nelder_mead(lambda th: reml_intercept_np(th[0])[0], np.array([0.0]), tol=1e-12, step=0.5)
val_np, beta_np, s2_np, XtVX_np = reml_intercept_np(opt_np["x"][0])
sd_g_np = math.sqrt(math.exp(2.0 * float(opt_np["x"][0])) * s2_np)
sigma_np = math.sqrt(s2_np)
ll_reml_np = -0.5 * (val_np + (len(y_bt) - X_bt.shape[1]) * math.log(2.0 * math.pi))

# Compute exact per-batch mean fixed-effect residuals e_bar_i and analytical shrinkage BLUPs
e_fixed_np = y_bt - X_bt @ beta_np
ebar_np = np.array([float(np.mean(e_fixed_np[b])) for b in blocks_bt])
w_shrink_np = (sizes_bt * (sd_g_np**2)) / (sizes_bt * (sd_g_np**2) + s2_np)
blup_formula_np = w_shrink_np * ebar_np

# Cross-check against engregress.mixed.fit
ri = mm.fit(X_bt, y_bt, grp_bt, names=names_bt)

assert float(np.max(np.abs(beta_np - ri["coef"]))) < 1e-10, "Fixed effects must match mm.fit"
assert abs(sd_g_np - ri["sd_group"]) < 1e-10, "Between-batch SD must match mm.fit"
assert abs(sigma_np - ri["sigma"]) < 1e-10, "Residual SD must match mm.fit"
assert abs(ll_reml_np - ri["loglik"]) < 1e-10, "REML log-likelihood must match mm.fit"
assert float(np.max(np.abs(blup_formula_np - ri["blups"][:, 0]))) < 1e-12, (
    "Analytical shrinkage formula w_i * e_bar_i must equal Cholesky BLUP identically"
)

print(
    f"Dataset structure: n = {len(y_bt)} runs across m = {len(levels_bt)} batches; "
    f"18 batches with n_i = 8 and 2 batches (Batch 7, Batch 15) with n_i = 3.\n"
)
table(
    [
        ("Manual NumPy Cholesky REML", beta_np[0], beta_np[1], beta_np[2], sd_g_np, sigma_np, ll_reml_np),
        ("engregress mm.fit (REML)", ri["coef"][0], ri["coef"][1], ri["coef"][2], ri["sd_group"], ri["sigma"], ri["loglik"]),
    ],
    ["Implementation", "beta_0 (%)", "beta_1 (%/wt%)", "beta_2 (%/wt%^2)", "sd_group (%)", "sigma (%)", "REML loglik"],
    fmt="%.4f",
)
print(
    f"\nICC = {ri['icc']:.4f} | max |BLUP - w_i * e_bar_i| = "
    f"{float(np.max(np.abs(blup_formula_np - ri['blups'][:, 0]))):.2e}"
)

# %% [markdown]
# Nearly eighty percent of baseline yield variance around the quadratic curve is between catalyst batches ( $\hat{\rho}_{\mathrm{ICC}} = 0.8001$, with $\hat{\sigma}_g = 2.9515\ \%$ vs. $\hat{\sigma} = 1.4753\ \%$ ), and the Sherman–Morrison formula $\hat{u}_{0i} = w_i \bar{e}_i$ matches the matrix Cholesky BLUP $\hat{\mathbf{G}}_{\mathrm{rel}}\mathbf{Z}_i^{\top}\hat{\mathbf{V}}_i^{-1}(\mathbf{y}_i - \mathbf{X}_i\hat{\boldsymbol{\beta}})$ to $4.4 \times 10^{-15}$.
#
# ### Numerical Watch-Outs
#
# 1. **Never compare REML log-likelihoods across different fixed-effect designs $\mathbf{X}$:** The REML penalty $+\ln\det(\sum_i \tilde{\mathbf{X}}_i^{\top}\tilde{\mathbf{X}}_i)$ depends on the units and column dimension of $\mathbf{X}$. Use `reml=True` when reporting variance components or testing random-effect structures under identical $\mathbf{X}$, but switch to `reml=False` (ML) whenever testing fixed effects or comparing against `lm.fit` (`mm.lr_test_random_effect` handles this automatically).
# 2. **Boundary distribution of variance-component likelihood ratios:** Under $H_0 : \sigma_g = 0$, Nelder–Mead clips $\ln(\sigma_g / \sigma)$ toward $-\infty$ ( $\hat{\sigma}_g \to 0$ ) on roughly half of noise realizations, giving $\operatorname{LR} = 0$ with probability $1/2$. Comparing $\operatorname{LR}$ against a standard $\chi_1^2$ table without halving the tail probability doubles the $p$ value and sacrifices power.
# 3. **Positive-definite covariance parameterization:** Optimizing raw variances and correlations directly risks stepping outside $\sigma_s > 0$ or $\rho \in (-1, 1)$, crashing `np.linalg.cholesky(Vi)`. Parameterizing $(\ln(\sigma_g / \sigma), \ln(\sigma_s / \sigma), \operatorname{atanh}(\rho))$ maps $\mathbb{R}^3$ smoothly onto strictly positive-definite $2 \times 2$ covariance matrices $\mathbf{G}_{\mathrm{rel}} \succ \mathbf{0}$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now compare five candidate analyses on `batches.csv` (`Tier 3` unbalanced hierarchical catalyst dataset):
#
# 1. **Complete pooling (`lm.fit`):** Treats all $150$ runs as independent.
# 2. **Fixed batch dummies (`lm.fit` with 19 indicators):** Estimates within-batch loading response accurately, but spends $22$ fixed parameters and cannot predict a future batch.
# 3. **Unpooled per-batch quadratic OLS (`mm.group_ols`):** Fits a separate 3-parameter parabola to each of the 20 batches. Because $\min_i n_i = 3 \ge p = 3$, all 20 rows of `go["coef"]` are finite, yet the **two** $n_i = 3$ batches (Batches `7` and `15`) have zero degrees of freedom ( $n_i - p = 0$ ) and extrapolate erratically beyond $L = 1.5\ \mathrm{wt\%}$.
# 4. **Random-intercept mixed model (`mm.fit`):** Adds $u_{0i} \sim \mathcal{N}(0, \sigma_g^2)$ with boundary-corrected LR test (`mm.lr_test_random_effect`).
# 5. **Random-intercept-and-slope mixed model (`mm.fit(..., Z=lm.design(L_vec))`):** Allows each batch its own baseline and linear sensitivity $(u_{0i}, u_{1i})^{\top} \sim \mathcal{N}(\mathbf{0}, \mathbf{G})$.

# %%
pooled_ols = lm.fit(X_bt, y_bt, names_bt)
D_batch, _ = lm.dummies(grp_bt)
fixed_ols = lm.fit(np.column_stack([X_bt, D_batch]), y_bt)
go_quad = mm.group_ols(X_bt, y_bt, grp_bt)
lr_ri = mm.lr_test_random_effect(X_bt, y_bt, grp_bt)
rs_fit = mm.fit(X_bt, y_bt, grp_bt, Z=lm.design(L_vec), names=names_bt)

# ML fits under identical X to form the exact ML likelihood-ratio test for adding random slopes
ri_ml = mm.fit(X_bt, y_bt, grp_bt, reml=False)
rs_ml = mm.fit(X_bt, y_bt, grp_bt, Z=lm.design(L_vec), reml=False)
lr_slope_ml = 2.0 * (rs_ml["loglik"] - ri_ml["loglik"])

small_mask = go_quad["sizes"] == 3
small_batches = go_quad["levels"][small_mask].tolist()
w_n3 = float(3.0 * ri["sd_group"] ** 2 / (3.0 * ri["sd_group"] ** 2 + ri["sigma2"]))
w_n8 = float(8.0 * ri["sd_group"] ** 2 / (8.0 * ri["sd_group"] ** 2 + ri["sigma2"]))

model_rows = [
    ("Complete-pooling OLS", pooled_ols["coef"][0], pooled_ols["se"][0], pooled_ols["coef"][1], pooled_ols["se"][1], pooled_ols["sigma"], pooled_ols["loglik"]),
    ("Fixed-effects OLS (19 dummies)", math.nan, math.nan, fixed_ols["coef"][1], fixed_ols["se"][1], fixed_ols["sigma"], fixed_ols["loglik"]),
    ("Random-intercept REML (q = 1)", ri["coef"][0], ri["se"][0], ri["coef"][1], ri["se"][1], ri["sigma"], ri["loglik"]),
    ("Random intercept + slope REML (q = 2)", rs_fit["coef"][0], rs_fit["se"][0], rs_fit["coef"][1], rs_fit["se"][1], rs_fit["sigma"], rs_fit["loglik"]),
]
table(
    model_rows,
    ["Model Specification", "beta_0 (%)", "SE(beta_0)", "beta_1 (%/wt%)", "SE(beta_1)", "Resid sigma (%)", "Log-lik"],
    fmt="%.4f",
)

print(
    f"\nBoundary LR test for random intercept (H0: sd_group = 0): LR = {lr_ri['LR']:.2f}, p = {lr_ri['p']:.2e}\n"
    f"Random-slope REML components: sd_group = {rs_fit['sd_group']:.4f} %, sd_slope = {rs_fit['sd_slope']:.4f} %/wt%, "
    f"corr = {rs_fit['corr']:.3f} (ML LR vs random-intercept = {lr_slope_ml:.2f})\n"
    f"Per-batch quadratic group_ols: finite fits = {int(np.all(np.isfinite(go_quad['coef'])) * len(levels_bt))}/20; "
    f"n_i = 3 batches = {small_batches}; shrinkage slopes w_3 = {w_n3:.4f}, w_8 = {w_n8:.4f}\n"
)

# Inspect the two n_i = 3 batches: unpooled quadratic extrapolation vs mean-residual BLUP shrinkage
L4_row = np.array([1.0, 4.0, 16.0])
Z4_row = np.array([[1.0, 4.0]])
small_rows = []
for idx_s in np.flatnonzero(small_mask):
    bid = int(go_quad["levels"][idx_s])
    unpooled_b0_dev = float(go_quad["coef"][idx_s, 0] - ri["coef"][0])
    unpooled_L4 = float(L4_row @ go_quad["coef"][idx_s])
    mixed_L4 = float(mm.predict(rs_fit, L4_row[None, :], groups_new=[bid], Z_new=Z4_row)[0])
    small_rows.append((f"Batch {bid} (n_i = 3)", ebar_np[idx_s], ri["blups"][idx_s, 0], unpooled_b0_dev, unpooled_L4, mixed_L4))

table(
    small_rows,
    ["Sparse Batch", "Mean resid e_bar_i (%)", "RI BLUP u_0i (%)", "Group-OLS b0 - beta0 (%)", "Group-OLS at 4 wt% (%)", "Mixed pred at 4 wt% (%)"],
    fmt="%.4f",
)

assert np.all(np.isfinite(go_quad["coef"])), "All 20 batches (including Batches 7 and 15) must have finite group_ols fits"
assert small_batches == [7, 15], f"Expected exactly two n_i = 3 batches [7, 15], got {small_batches}"
assert lr_ri["LR"] > 100.0 and lr_ri["p"] < 1e-20, "Batch random intercept must be overwhelmingly significant"
assert lr_slope_ml > 30.0, f"Random slope must markedly improve ML log-likelihood: LR = {lr_slope_ml}"
assert w_n3 < w_n8 < 1.0, "Smaller batches (n_i = 3) must shrink more strongly than n_i = 8 batches"

# %%
# Figure 1: Raw 20-batch hierarchy and fixed-slope standard error distortion
L_grid = np.linspace(0.4, 4.1, 150)
X_grid = lm.design(L_grid, L_grid**2)

fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

labeled_8, labeled_3 = False, False
for bid, sub in bt.groupby("batch"):
    is_small = len(sub) == 3
    col_b = COLORS["crimson"] if is_small else COLORS["cerulean"]
    alp_b = 0.95 if is_small else 0.42
    lw_b = 1.5 if is_small else 0.9
    mk_b = "D" if is_small else "o"
    ms_b = 4.5 if is_small else 2.8
    lbl_b = None
    if is_small and not labeled_3:
        lbl_b = r"Sparse batches 7, 15 ($n_i=3$)"
        labeled_3 = True
    elif not is_small and not labeled_8:
        lbl_b = r"Full batches ($n_i=8$, 18 lots)"
        labeled_8 = True
    ax1.plot(sub.loading, sub["yield"], marker=mk_b, ls="-", color=col_b, alpha=alp_b, lw=lw_b, ms=ms_b, label=lbl_b)

ax1.plot(L_grid, X_grid @ rs_fit["coef"], "--", color="#111111", lw=1.7, label=r"Population mean $\mathbf{x}^{\top}\hat{\boldsymbol{\beta}}$")
ax1.set_xlabel("Catalyst loading $L$ (wt%)")
ax1.set_ylabel("Reaction yield $y$ (%)")
ax1.set_xlim(0.35, 4.15)
ax1.set_ylim(54.0, 82.5)
ax1.legend(loc="lower right", fontsize=7.3)
panel_label(ax1, "(a)", x=0.04, y=0.95)

# Compare population intercept beta_0 and linear loading slope beta_1 +/- 1.96 SE across models
y_pos = np.arange(4)
b1_ests = [pooled_ols["coef"][1], fixed_ols["coef"][1], ri["coef"][1], rs_fit["coef"][1]]
b1_ses = [pooled_ols["se"][1], fixed_ols["se"][1], ri["se"][1], rs_fit["se"][1]]
m_labels = ["Pooled OLS", "Fixed dummies", "RI mixed", "RI + RS mixed"]
m_cols = [COLORS["coral"], "#666666", COLORS["cerulean"], COLORS["cobalt"]]

for yp, est, se_v, col_m in zip(y_pos, b1_ests, b1_ses, m_cols):
    ax2.errorbar(est, yp, xerr=1.96 * se_v, fmt="o", color=col_m, lw=1.7, ms=5.5, capsize=3.5)

ax2.axvline(rs_fit["coef"][1], ls=":", color=COLORS["cobalt"], lw=1.0)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(m_labels, fontsize=8.4)
ax2.set_xlabel(r"Linear slope $\hat{\beta}_1 \pm 1.96\,\mathrm{SE}$ (%/wt%)")
ax2.set_xlim(0.55, 5.25)
ax2.set_ylim(-0.6, 3.6)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "ch16_batch_spaghetti_and_models")

# %%
# Figure 2: Empirical-Bayes BLUP shrinkage vs exact e_bar_i, and unpooled vs partial-pooling trajectories on n_i = 3 batches
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

e_line = np.linspace(-7.6, 6.6, 100)
ax1.plot(e_line, e_line, ":", color="#666666", lw=1.1, label="Unshrunk 1:1 line")
ax1.plot(e_line, w_n8 * e_line, "-", color=COLORS["cobalt"], lw=1.4, label=rf"Theory $n_i=8$ (slope {w_n8:.3f})")
ax1.plot(e_line, w_n3 * e_line, "--", color=COLORS["crimson"], lw=1.4, label=rf"Theory $n_i=3$ (slope {w_n3:.3f})")

mask_8 = sizes_bt >= 6
ax1.scatter(
    ebar_np[mask_8],
    ri["blups"][mask_8, 0],
    color=COLORS["cobalt"],
    marker="o",
    s=28,
    zorder=4,
    label=r"Batches with $n_i = 8$ (18)",
)
ax1.scatter(
    ebar_np[small_mask],
    ri["blups"][small_mask, 0],
    color=COLORS["crimson"],
    marker="D",
    s=42,
    edgecolors="#111111",
    linewidths=0.6,
    zorder=5,
    label=r"Batches 7, 15 ($n_i = 3$)",
)
ax1.set_xlabel(r"Batch mean fixed-effect residual $\bar{e}_i$ (%)")
ax1.set_ylabel(r"Random-intercept BLUP $\hat{u}_{0i}$ (%)")
ax1.set_xlim(-7.6, 6.6)
ax1.set_ylim(-7.6, 6.6)
ax1.legend(loc="upper left", fontsize=7.0)
panel_label(ax1, "(a)", x=0.86, y=0.16)

# Panel (b): Unpooled quadratic group_ols vs partial-pooling mixed trajectories on Batches 7 and 15
Z_grid = lm.design(L_grid)
ax2.plot(L_grid, X_grid @ rs_fit["coef"], ":", color="#444444", lw=1.3, label="Population mean")

for idx_s, col_s, mk_s in zip(np.flatnonzero(small_mask), (COLORS["crimson"], COLORS["cobalt"]), ("D", "s")):
    bid = int(go_quad["levels"][idx_s])
    sub_b = bt[bt.batch == bid]
    y_unpooled = X_grid @ go_quad["coef"][idx_s]
    y_mixed = mm.predict(rs_fit, X_grid, groups_new=np.full(len(L_grid), bid), Z_new=Z_grid)
    ax2.scatter(sub_b.loading, sub_b["yield"], color=col_s, marker=mk_s, s=34, zorder=5)
    ax2.plot(L_grid, y_unpooled, "--", color=col_s, lw=1.3, alpha=0.85, label=f"Batch {bid} group_ols ($n_i=3$)")
    ax2.plot(L_grid, y_mixed, "-", color=col_s, lw=1.8, label=f"Batch {bid} mixed BLUP")

ax2.set_xlabel("Catalyst loading $L$ (wt%)")
ax2.set_ylabel("Predicted yield $y$ (%)")
ax2.set_xlim(0.35, 4.15)
ax2.set_ylim(41.0, 96.0)
ax2.legend(loc="upper left", fontsize=6.9)
panel_label(ax2, "(b)", x=0.05, y=0.18)

show_figure(fig, "ch16_blup_shrinkage_and_trajectories")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Hierarchical structure of `batches.csv`:** The 18 cerulean 8-point trajectories trace roughly parallel concave yield curves displaced vertically across a $\sim 12\ \%$ span around the dashed black population mean, while the **two** crimson diamond series highlight Batch `7` and Batch `15`, each observed only at $L \in \{0.5, 1.0, 1.5\}\ \mathrm{wt\%}$.
# - **Figure 1(b) — Within-batch vs. between-batch standard errors:** Complete-pooling OLS (coral) treats between-batch baseline spread ( $\hat{\sigma}_g \approx 3.19\ \%$ ) as independent within-batch error, inflating $\operatorname{SE}(\hat{\beta}_1)$ more than twofold ( $0.971\ \mathrm{\%/wt\%}$ vs. $0.411\ \mathrm{\%/wt\%}$ in the random-slope REML model) while simultaneously *understating* $\operatorname{SE}(\hat{\beta}_0)$ ( $0.581\ \%$ vs. $0.796\ \%$ ) by pretending $150$ correlated runs represent $150$ independent batches.
# - **Figure 2(a) — Exact empirical-Bayes shrinkage on $\bar{e}_i$:** Every cobalt circle ( $n_i = 8$ ) lies directly on the theoretical shrinkage line of slope $w_8 = 8\hat{\sigma}_g^2 / (8\hat{\sigma}_g^2 + \hat{\sigma}^2) = 0.970$, and both crimson diamonds (Batches `7` and `15`, $n_i = 3$ ) lie directly on the steeper-shrunk dashed crimson line of slope $w_3 = 3\hat{\sigma}_g^2 / (3\hat{\sigma}_g^2 + \hat{\sigma}^2) = 0.923$. Because Batches `7` and `15` happen to sit right beside the population curve on $[0.5, 1.5]\ \mathrm{wt\%}$, their true mean residuals are small ( $\bar{e}_7 = +0.082\ \%$, $\bar{e}_{15} = +0.415\ \%$ ), shrinking cleanly to $\hat{u}_{0,7} = +0.076\ \%$ and $\hat{u}_{0,15} = +0.383\ \%$.
# - **Figure 2(b) — Why unpooled 3-point parabolas fail where mixed trajectories succeed:** Fitting a 3-parameter quadratic separately to 3 noisy points (`mm.group_ols`, dashed curves) interpolates minor measurement jitter on $[0.5, 1.5]\ \mathrm{wt\%}$ into spurious curvature ( $\hat{\beta}_{2,7}^{\mathrm{OLS}} = -3.30$, $\hat{\beta}_{2,15}^{\mathrm{OLS}} = +1.46$ ), sending Batch `7` plunging to $43.87\ \%$ and Batch `15` soaring to $92.55\ \%$ at $L = 4.0\ \mathrm{wt\%}$ (and shifting their $L = 0$ intercepts by $-3.38\ \%$ and $-1.18\ \%$ ). Partial pooling (`mm.predict` on the `Z = lm.design(L_vec)` mixed model, solid curves) shares the well-determined quadratic curvature across all 20 batches, yielding physically realistic $4.0\ \mathrm{wt\%}$ predictions of $69.67\ \%$ and $70.72\ \%$.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Pooling vs. partial pooling:** Complete-pooling OLS confounds between-group and within-group variance; fixed group dummies discard between-group predictive inference; linear mixed models estimate both variance scales simultaneously and borrow strength across unbalanced groups.
# - **REML eliminates degrees-of-freedom bias in variance components:** Profiling $\boldsymbol{\beta}$ out of the $n - p$ error-contrast likelihood adds $+\ln\det(\sum_i \tilde{\mathbf{X}}_i^{\top}\tilde{\mathbf{X}}_i)$ and divides $\operatorname{RSS}_{\mathbf{V}}$ by $n - p$, preventing downward ML bias in $\hat{\sigma}^2$ and $\hat{\mathbf{G}}$.
# - **BLUPs shrink batch deviations in proportion to information:** For random intercepts, $\hat{u}_{0i} = [n_i \hat{\sigma}_g^2 / (n_i \hat{\sigma}_g^2 + \hat{\sigma}^2)]\bar{e}_i$ interpolates smoothly between zero (for an untested future batch, $n_i = 0$ ) and $\bar{e}_i$ (as $n_i \to \infty$ ).
#
# ### Self-Check Questions
#
# 1. **Question:** What does `mm.predict(rs_fit, X_new)` return for a *newly manufactured* Batch `21` that has no prior yield runs, and what uncertainty governs a single measurement from that new batch?
#    **Answer:** With $n_{21} = 0$, the prior expectation of $\mathbf{u}_{21}$ is $\mathbf{0}$, so `mm.predict` returns the population curve $\mathbf{X}_{\mathrm{new}}\hat{\boldsymbol{\beta}}$. The predictive variance for a single run at design row $(\mathbf{x}_0, \mathbf{z}_0)$ must include fixed-effect uncertainty, between-batch variance $\mathbf{z}_0^{\top}\hat{\mathbf{G}}\mathbf{z}_0$, and within-batch noise $\hat{\sigma}^2$.
#
# 2. **Question:** Why did plotting $\hat{u}_{0i}$ against $\hat{\beta}_{0i}^{\mathrm{OLS}} - \hat{\beta}_0$ from quadratic `group_ols` misrepresent intercept shrinkage on Batches `7` and `15`?
#    **Answer:** In an uncentered quadratic $y = b_0 + b_1 L + b_2 L^2$ fitted to $n_i = 3$ points at $L \in \{0.5, 1.0, 1.5\}$, $b_0$ is an extrapolation to $L = 0$ determined by a noisy second difference $\hat{b}_2$; large negative $\hat{b}_2$ drags $\hat{b}_0$ downward even when the batch's mean residual $\bar{e}_i$ across its observed loadings is near zero.
#
# 3. **Question:** In `batches.csv`, why did adding a random loading slope (`q = 2`) *reduce* $\operatorname{SE}(\hat{\beta}_1)$ slightly ( $0.4854 \to 0.4106\ \mathrm{\%/wt\%}$ ) while reducing $\hat{\sigma}$ from $1.4753\ \%$ to $1.1159\ \%$?
#    **Answer:** In the quadratic design $(1, L, L^2)$, $\hat{\beta}_1$ and $\hat{\beta}_2$ are strongly collinear within each batch; absorbing systematic batch-to-batch linear slope heterogeneity ( $\hat{\sigma}_s = 0.8174\ \mathrm{\%/wt\%}$ ) out of the unstructured residual variance $\hat{\sigma}^2$ sharpens curvature estimation $\operatorname{SE}(\hat{\beta}_2)$ ( $0.1056 \to 0.0801$ ) enough to outweigh the added $\hat{\sigma}_s^2 / m$ between-batch slope variance across $m = 20$ batches.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Slope shrinkage in the random-intercept-and-slope model:** Using the converged random-slope mixed model (`rs_fit`, $Z = [1, L]$ ) on `batches.csv`, remove the shared quadratic curvature $y_{ij}^{\mathrm{lin}} = y_{ij} - \hat{\beta}_2 L_{ij}^2$ and compute per-batch linear OLS slopes (`mm.group_ols(lm.design(L_vec), y_lin, grp_bt)`). Compare those 20 unpooled slopes against the empirical-Bayes batch slopes $\hat{\beta}_1 + \hat{u}_{1i}$, quantifying how strongly the two $n_i = 3$ batches shrink relative to the $n_i = 8$ batches.
# 2. **Boundary distribution of $\hat{\sigma}_g$ and the $50:50$ mixture LR test:** Simulate $250$ independent datasets of $m = 10$ batches with $n_i = 5$ runs each from a null model with zero between-batch variance ( $\sigma_g = 0$, $y = 1 + x + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, 1)$ ). Fit `mm.fit(..., reml=False)` and `mm.lr_test_random_effect` on each replicate; report the fraction of boundary estimates ( $\hat{\sigma}_g < 10^{-3}$ ) and compare the empirical Type I error rate at $\alpha = 0.05$ under the $0.5\chi_1^2$ mixture $p$ value versus a naive $\chi_1^2$ $p$ value.
# 3. **Implement 2-D random-intercept-and-slope REML profiling from scratch:** Write a self-contained pure-NumPy function evaluating the blockwise Cholesky REML criterion for $q = 2$ over $\boldsymbol{\theta} = (\ln(\sigma_g / \sigma), \ln(\sigma_s / \sigma), \operatorname{atanh}(\rho))$, optimize it with multi-start `nl.nelder_mead`, and verify that $(\hat{\boldsymbol{\beta}}, \hat{\sigma}_g, \hat{\sigma}_s, \hat{\rho}, \hat{\sigma}, \ell_{\mathrm{REML}})$ reproduce `mm.fit(X_bt, y_bt, grp_bt, Z=lm.design(L_vec))` to $< 10^{-7}$.
#
# [Worked Solutions](../solutions/16_solutions.ipynb)
