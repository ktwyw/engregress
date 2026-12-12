# %% [markdown]
# # 05 · Heteroscedasticity: Weighted Least Squares and Robust Standard Errors
#
# Classical ordinary least squares assumes that every measurement carries identical error variance $\sigma^2$, regardless of operating regime or response magnitude. In engineering experiments — compressive testing of concrete cylinders, turbine flow metering, or chemical assay calibration — random scatter routinely grows in proportion to the signal itself. Under non-constant variance (heteroscedasticity), the OLS coefficient estimator remains unbiased, yet its classical covariance formula $\sigma^2(\mathbf{X}^{\top}\mathbf{X})^{-1}$ becomes invalid and equal weighting wastes precision from quieter measurements. This chapter diagnoses heteroscedasticity formally, repairs OLS inference via White and MacKinnon–White sandwich covariances (`HC0` to `HC3`), and achieves efficient estimation and calibrated prediction bands via exact and feasible Weighted Least Squares (`lm.wls`, `er.feasible_wls`).
#
# **Course:** *Regression Analysis from Scratch in Python* — Part II: Assumptions, Structure, and Selection
# **Prerequisites:** Chapter 04 (Residuals, Leverage, and Influence) and QR least-squares inference (`engregress.linear`).
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Diagnose** non-constant error variance across predictor or fitted-value regimes using Koenker's studentized Breusch–Pagan test (`dg.breusch_pagan`) and White's quadratic specification test (`dg.white`).
# 2. **Construct** the leverage-adjusted MacKinnon–White `HC3` sandwich covariance and QR-whitened Weighted Least Squares (`lm.wls`) from scratch in pure NumPy, including weighted centered $R_w^2$ and the Gaussian weight Jacobian.
# 3. **Distinguish** robust variance correction (`er.hc`), which repairs standard errors while keeping OLS point estimates, from Weighted Least Squares (`lm.wls`, `er.feasible_wls`), which tightens sampling variance and yields scale-invariant heteroscedastic prediction intervals (`lm.predict(..., weights=w_new)`).
# 4. **Verify** finite-sample confidence interval coverage and estimator efficiency across OLS, `HC0` through `HC3`, feasible WLS, and exact WLS through controlled Monte Carlo experiments.
#
# ### Engineering Context
#
# In a structural materials laboratory testing concrete specimens across curing ages from $3$ to $90$ days and water-to-cement ratios from $0.35$ to $0.65$ (`concrete.csv`), load-frame alignment tolerances and microcrack nucleation produce an approximately constant coefficient of variation ( $\operatorname{SD}(e_i) / \mu_i \approx 0.06$ ). Consequently, error standard deviation triples from roughly $1.5\text{ MPa}$ on weak early-age mixes to over $4.3\text{ MPa}$ on mature high-strength mixes. Treating all $411$ valid specimens as equally noisy distorts standard errors on mix-design slopes and produces constant-width prediction bands that over-penalize low-strength mixes while under-covering high-strength mixes.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Consider the linear regression model with independent but non-identically distributed disturbances:
#
# $$
# \mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \mathbf{e}, \qquad \mathbb{E}[\mathbf{e} \mid \mathbf{X}] = \mathbf{0}, \qquad \operatorname{Cov}(\mathbf{e} \mid \mathbf{X}) = \boldsymbol{\Omega} = \operatorname{diag}(\sigma_1^2, \sigma_2^2, \dots, \sigma_n^2),
# $$
#
# where $\mathbf{X} \in \mathbb{R}^{n \times p}$ has full column rank $p$. Because $\mathbb{E}[\hat{\boldsymbol{\beta}}_{\mathrm{OLS}} \mid \mathbf{X}] = \boldsymbol{\beta} + (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbb{E}[\mathbf{e} \mid \mathbf{X}] = \boldsymbol{\beta}$, ordinary least squares remains unbiased. However, its true conditional covariance is the **sandwich matrix**
#
# $$
# \operatorname{Cov}(\hat{\boldsymbol{\beta}}_{\mathrm{OLS}} \mid \mathbf{X}) = (\mathbf{X}^{\top}\mathbf{X})^{-1}\left(\mathbf{X}^{\top}\boldsymbol{\Omega}\mathbf{X}\right)(\mathbf{X}^{\top}\mathbf{X})^{-1},
# $$
#
# which collapses to $\sigma^2(\mathbf{X}^{\top}\mathbf{X})^{-1}$ only when $\boldsymbol{\Omega} = \sigma^2 \mathbf{I}_n$. Whenever large variances $\sigma_i^2$ align with high-leverage predictor rows $\mathbf{x}_i$, the classical OLS formula understates the true sampling variance and produces confidence intervals whose empirical coverage falls well below the nominal $1 - \alpha$ level.
#
# ### Heteroscedasticity-Consistent Sandwich Estimators (`HC0` to `HC3`)
#
# When the functional form of $\sigma_i^2$ is unknown, White (1980) observed that the $p \times p$ middle matrix $\mathbf{X}^{\top}\boldsymbol{\Omega}\mathbf{X} = \sum_{i=1}^n \sigma_i^2 \mathbf{x}_i \mathbf{x}_i^{\top}$ can be estimated consistently without estimating all $n$ variances individually by substituting leverage-rescaled squared OLS residuals $\omega_i^{(m)} \hat{e}_i^2$:
#
# $$
# \widehat{\operatorname{Cov}}_{\mathrm{HC}m}(\hat{\boldsymbol{\beta}}_{\mathrm{OLS}}) = (\mathbf{X}^{\top}\mathbf{X})^{-1}\left(\sum_{i=1}^n \omega_i^{(m)} \hat{e}_i^2 \mathbf{x}_i \mathbf{x}_i^{\top}\right)(\mathbf{X}^{\top}\mathbf{X})^{-1}.
# $$
#
# Using the hat-matrix leverages $h_{ii} = \mathbf{x}_i^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{x}_i$, MacKinnon and White (1985) defined four nested multipliers:
#
# $$
# \omega_i^{(0)} = 1, \qquad \omega_i^{(1)} = \frac{n}{n - p}, \qquad \omega_i^{(2)} = \frac{1}{1 - h_{ii}}, \qquad \omega_i^{(3)} = \frac{1}{(1 - h_{ii})^2}.
# $$
#
# Because $\hat{\mathbf{e}} = (\mathbf{I}_n - \mathbf{H})\mathbf{e}$ shrinks residuals toward zero at high-leverage points, $\hat{e}_i^2$ biases `HC0` downward in finite samples. Dividing by $(1 - h_{ii})^2$ (`HC3`) replaces $\hat{e}_i$ by the leave-one-out PRESS residual $\hat{e}_{(i)} = \hat{e}_i / (1 - h_{ii})$ and provides the most reliable small-sample coverage.
#
# ### Weighted Least Squares, Likelihood Jacobian, and Prediction Bands
#
# When physical principles or residual diagnostics specify relative precisions $\operatorname{Var}(e_i \mid \mathbf{x}_i) = \sigma^2 / w_i$ with $w_i > 0$ and $\mathbf{W} = \operatorname{diag}(w_1, \dots, w_n)$, pre-multiplying by $\mathbf{W}^{1/2}$ whitens the system into homoscedastic form $\tilde{\mathbf{y}} = \tilde{\mathbf{X}}\boldsymbol{\beta} + \tilde{\mathbf{e}}$ with $\tilde{y}_i = \sqrt{w_i} y_i$, $\tilde{\mathbf{x}}_i = \sqrt{w_i} \mathbf{x}_i$, and $\operatorname{Cov}(\tilde{\mathbf{e}} \mid \mathbf{X}) = \sigma^2 \mathbf{I}_n$. Minimizing the weighted residual sum of squares
#
# $$
# \mathrm{RSS}_w(\boldsymbol{\beta}) = \sum_{i=1}^n w_i (y_i - \mathbf{x}_i^{\top}\boldsymbol{\beta})^2 = \lVert \tilde{\mathbf{y}} - \tilde{\mathbf{X}}\boldsymbol{\beta} \rVert_2^2
# $$
#
# yields the Gauss–Markov Best Linear Unbiased Estimator $\hat{\boldsymbol{\beta}}_{\mathrm{WLS}} = (\mathbf{X}^{\top}\mathbf{W}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{W}\mathbf{y}$, unbiased scale estimator $\hat{\sigma}_w^2 = \mathrm{RSS}_w / (n - p)$, covariance $\widehat{\operatorname{Cov}}(\hat{\boldsymbol{\beta}}_{\mathrm{WLS}}) = \hat{\sigma}_w^2 (\mathbf{X}^{\top}\mathbf{W}\mathbf{X})^{-1}$, and weighted centered coefficient of determination
#
# $$
# R_w^2 = 1 - \frac{\mathrm{RSS}_w}{\mathrm{TSS}_w}, \qquad \mathrm{TSS}_w = \sum_{i=1}^n w_i (y_i - \bar{y}_w)^2, \qquad \bar{y}_w = \frac{\sum_{i=1}^n w_i y_i}{\sum_{i=1}^n w_i}.
# $$
#
# On the original physical response scale $y_i \sim \mathcal{N}(\mathbf{x}_i^{\top}\boldsymbol{\beta}, \sigma_{\mathrm{ML}}^2 / w_i)$ with $\hat{\sigma}_{\mathrm{ML}}^2 = \mathrm{RSS}_w / n$, the change-of-variables determinant $\det(\mathbf{W}^{1/2}) = \prod_{i=1}^n w_i^{1/2}$ contributes the exact Jacobian term to the maximized Gaussian log-likelihood:
#
# $$
# \ell_{\max}(\mathbf{w}) = -\frac{n}{2}\left[\ln\left(\frac{2\pi \mathrm{RSS}_w}{n}\right) + 1\right] + \frac{1}{2}\sum_{i=1}^n \ln w_i.
# $$
#
# At a future design point $\mathbf{x}_{\mathrm{new}}$ with relative weight $w_{\mathrm{new}} > 0$ (so $\operatorname{Var}(e_{\mathrm{new}}) = \sigma^2 / w_{\mathrm{new}}$ ), the prediction error variance is
#
# $$
# \operatorname{SE}_{\mathrm{pred}}^2(\mathbf{x}_{\mathrm{new}}, w_{\mathrm{new}}) = \hat{\sigma}_w^2 \left[ \mathbf{x}_{\mathrm{new}}^{\top}(\mathbf{X}^{\top}\mathbf{W}\mathbf{X})^{-1}\mathbf{x}_{\mathrm{new}} + \frac{1}{w_{\mathrm{new}}} \right],
# $$
#
# which is **strictly invariant** under arbitrary positive rescaling $(w_1, \dots, w_n, w_{\mathrm{new}}) \mapsto (c w_1, \dots, c w_n, c w_{\mathrm{new}})$. When $w_i$ is unknown, Harvey's (1976) **feasible WLS** (`er.feasible_wls`) regresses $\ln(\hat{e}_i^2)$ on auxiliary predictors $\mathbf{z}_i$ by OLS and sets $\hat{w}_i = \exp(-\mathbf{z}_i^{\top}\hat{\boldsymbol{\gamma}})$.
#
# ### Score and Auxiliary Variance Tests
#
# Koenker's studentized **Breusch–Pagan test** (`dg.breusch_pagan`) regresses squared residuals $\hat{e}_i^2$ on $k$ candidate variance predictors $\mathbf{Z} = [\mathbf{1}, \mathbf{z}_1, \dots, \mathbf{z}_k]$ and evaluates $\mathrm{LM} = n R_{\mathrm{aux}}^2 \stackrel{d}{\to} \chi_k^2$ under $H_0 : \sigma_i^2 \equiv \sigma^2$. **White's test** (`dg.white`) chooses $\mathbf{Z}$ as all non-redundant linear, squared, and cross-product columns of $\mathbf{X}$ so that both variance shifts and variance-covariance misspecifications are detected without pre-selecting a functional form.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\mathbf{y}, \hat{\mathbf{e}}$ | Response vector and raw residual vector $\mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}$ | Response units (e.g., $\mathrm{MPa}$ ) |
# | $\boldsymbol{\Omega}$ | Diagonal disturbance covariance $\operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2)$ | $\mathrm{MPa}^2$ |
# | $h_{ii}$ | Hat-matrix leverage $\mathbf{x}_i^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{x}_i$ of row $i$ | Dimensionless, $[0, 1]$ |
# | $\omega_i^{(m)}$ | MacKinnon–White residual multiplier for `HC0` through `HC3` | Dimensionless |
# | $w_i, \mathbf{W}$ | Positive observation weight ( $\operatorname{Var}(e_i) = \sigma^2 / w_i$ ) and $\operatorname{diag}(\mathbf{w})$ | Inverse variance scale (e.g., $\mathrm{MPa}^{-2}$ ) |
# | $\hat{\sigma}_w$ | Whitened WLS residual scale $\sqrt{\mathrm{RSS}_w / (n - p)}$ | Dimensionless when $w_i = \hat{y}_i^{-2}$ |
# | $R_w^2$ | Weighted centered coefficient of determination $1 - \mathrm{RSS}_w / \mathrm{TSS}_w$ | Dimensionless, $(-\infty, 1]$ |
# | $\mathrm{LM}$ | Breusch–Pagan or White Lagrange-multiplier statistic $n R_{\mathrm{aux}}^2$ | Dimensionless ( $\chi_k^2$ limit) |

# %%
from engregress import datasets, models
from engregress import diagnostics as dg
from engregress import errors as er
from engregress import linear as lm

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before invoking `er.hc` or `lm.wls`, we build both algorithms directly from thin QR factorizations in pure NumPy on the cleaned `concrete.csv` dataset ( $n = 411$ specimens after removing duplicates, the four $\mathrm{psi}$ unit-entry rows above $1000\text{ MPa}$, and the two missing water-to-cement rows coded as $0$ ):
#
# 1. **QR-based `HC3` covariance:** Factor $\mathbf{X} = \mathbf{Q}\mathbf{R}$, obtain $h_{ii} = \sum_{j=1}^p Q_{ij}^2$ and $\mathbf{B} = (\mathbf{X}^{\top}\mathbf{X})^{-1} = \mathbf{R}^{-1}\mathbf{R}^{-\top}$ via triangular solve, and assemble $\mathbf{B}\left[\mathbf{X}^{\top}\operatorname{diag}\left(\hat{e}_i^2 / (1 - h_{ii})^2\right)\mathbf{X}\right]\mathbf{B}$.
# 2. **QR-whitened WLS with exact Jacobian and scale-invariant prediction SE:** Scale $\tilde{\mathbf{X}} = \operatorname{diag}(\sqrt{\mathbf{w}})\mathbf{X}$ and $\tilde{\mathbf{y}} = \sqrt{\mathbf{w}} \odot \mathbf{y}$ using $w_i = 1 / \hat{y}_{\mathrm{OLS}, i}^2$, compute $\hat{\boldsymbol{\beta}}_{\mathrm{WLS}}$, $R_w^2$, $\ell_{\max}(\mathbf{w})$, and $\operatorname{SE}_{\mathrm{pred}}(\mathbf{x}_{\mathrm{new}}, w_{\mathrm{new}})$, and verify exact invariance when weights are rescaled by $c = 10^4$.

# %%
cc_raw = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
clean = cc_raw[(cc_raw.strength_MPa < 1000.0) & (cc_raw.water_cement > 0.0)].reset_index(drop=True)

y_cc = clean.strength_MPa.to_numpy(float)
log_age = np.log(clean.age_days.to_numpy(float))
lac = log_age - log_age.mean()
wcc = clean.water_cement.to_numpy(float) - 0.50
X_cc = lm.design(
    lac,
    wcc,
    clean.superplasticizer.to_numpy(float),
    clean.cement_kg_m3.to_numpy(float) - 360.0,
    (clean.aggregate_mm == 20).to_numpy(float),
    lac * wcc,
)
term_names = ["const", "log age", "w/c", "SP", "cement", "20 mm", "age x w/c"]

# Step 1: Pure-NumPy QR OLS + HC3 sandwich covariance
n_cc, p_cc = X_cc.shape
Q_ols, R_ols = np.linalg.qr(X_cc)
b_ols_np = np.linalg.solve(R_ols, Q_ols.T @ y_cc)
yhat_ols_np = X_cc @ b_ols_np
e_ols_np = y_cc - yhat_ols_np
hat_ols_np = np.sum(Q_ols * Q_ols, axis=1)
Rinv_ols = np.linalg.solve(R_ols, np.eye(p_cc))
XtX_inv_np = Rinv_ols @ Rinv_ols.T

w_hc3 = 1.0 / ((1.0 - hat_ols_np) ** 2)
meat_hc3 = X_cc.T @ (X_cc * (w_hc3 * (e_ols_np**2))[:, None])
vcov_hc3_np = XtX_inv_np @ meat_hc3 @ XtX_inv_np
se_hc3_np = np.sqrt(np.diag(vcov_hc3_np))

# Step 2: Pure-NumPy QR WLS with weights w_i = 1 / yhat_OLS^2
w_cc = 1.0 / (yhat_ols_np**2)
sw_cc = np.sqrt(w_cc)
Xw_np = sw_cc[:, None] * X_cc
yw_np = sw_cc * y_cc

Q_wls, R_wls = np.linalg.qr(Xw_np)
b_wls_np = np.linalg.solve(R_wls, Q_wls.T @ yw_np)
ew_np = yw_np - Xw_np @ b_wls_np
rss_w_np = float(ew_np @ ew_np)
sigma2_w_np = rss_w_np / (n_cc - p_cc)
Rinv_wls = np.linalg.solve(R_wls, np.eye(p_cc))
vcov_wls_np = sigma2_w_np * (Rinv_wls @ Rinv_wls.T)
se_wls_np = np.sqrt(np.diag(vcov_wls_np))

ybar_w_np = float(np.sum(w_cc * y_cc) / np.sum(w_cc))
tss_w_np = float(np.sum(w_cc * ((y_cc - ybar_w_np) ** 2)))
r2_w_np = 1.0 - rss_w_np / tss_w_np
ll_w_np = -0.5 * n_cc * (math.log(2.0 * math.pi * rss_w_np / n_cc) + 1.0) + 0.5 * float(np.sum(np.log(w_cc)))

# Heteroscedastic prediction SE at 5 representative rows
X_probe = X_cc[:5]
w_probe = w_cc[:5]
var_mean_probe = np.sum((X_probe @ vcov_wls_np) * X_probe, axis=1)
se_pred_np = np.sqrt(var_mean_probe + sigma2_w_np / w_probe)

# Cross-check against engregress and test weight-rescaling invariance (c = 1e4)
r_ols = lm.fit(X_cc, y_cc, term_names)
hc3_ref = er.hc(r_ols, "HC3")
rw_ref = lm.wls(X_cc, y_cc, w_cc, term_names)
rw_scaled = lm.wls(X_cc, y_cc, 1e4 * w_cc, term_names)
pred_ref = lm.predict(rw_ref, X_probe, weights=w_probe)
pred_scaled = lm.predict(rw_scaled, X_probe, weights=1e4 * w_probe)

err_hc3 = float(np.max(np.abs(se_hc3_np - hc3_ref["se"])))
err_wls_b = float(np.max(np.abs(b_wls_np - rw_ref["coef"])))
err_wls_se = float(np.max(np.abs(se_wls_np - rw_ref["se"])))
err_r2 = abs(r2_w_np - rw_ref["r2"])
err_ll = abs(ll_w_np - rw_ref["loglik"])
err_pred = float(np.max(np.abs(se_pred_np - pred_ref["se_pred"])))
err_scale_inv = max(
    abs(rw_ref["r2"] - rw_scaled["r2"]),
    abs(rw_ref["loglik"] - rw_scaled["loglik"]),
    float(np.max(np.abs(pred_ref["pi"] - pred_scaled["pi"]))),
)

assert err_hc3 < 1e-12, f"HC3 SE mismatch: {err_hc3}"
assert err_wls_b < 1e-12 and err_wls_se < 1e-12, f"WLS coef/SE mismatch: {err_wls_b}, {err_wls_se}"
assert err_r2 < 1e-12 and err_ll < 1e-11, f"WLS R2/loglik mismatch: {err_r2}, {err_ll}"
assert err_pred < 1e-12, f"Heteroscedastic prediction SE mismatch: {err_pred}"
assert err_scale_inv < 1e-10, f"Scale invariance violated under c = 1e4: {err_scale_inv}"

print(f"Cleaned concrete sample: n = {n_cc}, p = {p_cc}")
print(f"Max |manual HC3 SE - er.hc('HC3')|          = {err_hc3:.2e}")
print(f"Max |manual WLS coef - lm.wls|              = {err_wls_b:.2e}")
print(f"Max |manual WLS SE - lm.wls|                = {err_wls_se:.2e}")
print(f"Weighted centered R2 = {r2_w_np:.6f} (diff = {err_r2:.2e}); loglik = {ll_w_np:.4f} (diff = {err_ll:.2e})")
print(f"Max |manual se_pred - lm.predict(weights=)| = {err_pred:.2e}")
print(f"Max discrepancy under w -> 1e4 * w          = {err_scale_inv:.2e}")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Passing `weights=w_new` for WLS prediction bands:** Under $w_i = 1 / \hat{y}_i^2$, the whitened residual scale is the dimensionless coefficient of variation $\hat{\sigma}_w \approx 0.0604$ rather than an $\mathrm{MPa}$ scatter. Calling `lm.predict(rw, X_new)` without `weights=w_new` adds $\hat{\sigma}_w^2$ instead of $\hat{\sigma}_w^2 / w_{\mathrm{new}} = (\hat{\sigma}_w \hat{y}_{\mathrm{new}})^2$, collapsing the new-observation term by three orders of magnitude and breaking scale invariance. Always pass `weights=w_new` matching the variance model of `rw`.
# 2. **Near-zero residuals in log-variance regressions:** In Harvey's auxiliary fit $\ln(\hat{e}_i^2) = \mathbf{z}_i^{\top}\boldsymbol{\gamma} + u_i$, points sitting almost exactly on the initial OLS hyperplane yield $\hat{e}_i^2 \approx 0$ and large negative logarithms. `er.feasible_wls` guards against underflow and overflow by flooring $\max(\hat{e}_i^2, 10^{-12})$ and clipping the linear predictor to $[-40, 40]$ prior to exponentiation.
# 3. **Downward bias of `HC0` at high leverage:** Because $\hat{e}_i = e_i - \sum_j H_{ij} e_j$ is pulled toward zero whenever $h_{ii}$ is appreciable (such as corner mix designs in small factorial experiments), `HC0` systematically underestimates standard errors for small $n$. Defaulting to `HC3` divides each squared residual by $(1 - h_{ii})^2$ and prevents small-sample undercoverage.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now run the complete diagnostic, estimation, and simulation workflow using `engregress`. First, we test `r_ols` on `concrete.csv` with `dg.breusch_pagan` and `dg.white`, inspect residual dispersion across sextiles of fitted compressive strength, and compare OLS, `HC0` through `HC3`, inverse-mean-squared WLS ( $w_i = \hat{y}_i^{-2}$ ), and Harvey's feasible WLS (`er.feasible_wls` using $\mathbf{Z} = [\mathbf{1}, \ln \hat{y}_i]$ ). Second, we run a controlled Monte Carlo study across $n \in \{25, 50, 100, 200\}$ ( $200$ replicates per sample size) on `models.heteroscedastic` with $\sigma(x) = 0.3 + 1.0\lvert x \rvert$ on $[-2, 2]$ and true $\boldsymbol{\beta} = [1.0, 2.0]^{\top}$ to separate inference validity from estimation efficiency.

# %%
bp_ols = dg.breusch_pagan(r_ols, lm.design(r_ols["fitted"]))
wh_ols = dg.white(r_ols)
sextiles = pd.qcut(r_ols["fitted"], 6)
sd_by_sextile = pd.Series(r_ols["resid"]).groupby(sextiles, observed=True).std().to_numpy()

fw_ref = er.feasible_wls(X_cc, y_cc, lm.design(np.log(r_ols["fitted"])), term_names)
bp_wls = dg.breusch_pagan(rw_ref, lm.design(rw_ref["fitted"]))
bp_fwls = dg.breusch_pagan(fw_ref, lm.design(fw_ref["fitted"]))

print(
    f"OLS heteroscedasticity tests: Breusch-Pagan LM = {bp_ols['LM']:.2f} (p = {bp_ols['p']:.3e}); "
    f"White LM = {wh_ols['LM']:.2f} (p = {wh_ols['p']:.3e})"
)
print("Residual SD across fitted-strength sextiles (MPa):", [round(float(v), 2) for v in sd_by_sextile])
print(
    f"FWLS log-variance fit: log(e^2) = {fw_ref['variance_model'][0]:.2f} + "
    f"{fw_ref['variance_model'][1]:.2f} log(yhat) -> SD proportional to yhat^{0.5 * fw_ref['variance_model'][1]:.2f}"
)
print(
    f"Post-whitening Breusch-Pagan p-values: WLS (1/yhat^2) p = {bp_wls['p']:.3f}, "
    f"Feasible WLS p = {bp_fwls['p']:.3f}\n"
)

hc0_ref = er.hc(r_ols, "HC0")
comp_rows = [
    (
        nm,
        b0,
        s_ols,
        s_hc0,
        s_hc3,
        bw,
        sw,
        bf,
        sf,
    )
    for nm, b0, s_ols, s_hc0, s_hc3, bw, sw, bf, sf in zip(
        term_names,
        r_ols["coef"],
        r_ols["se"],
        hc0_ref["se"],
        hc3_ref["se"],
        rw_ref["coef"],
        rw_ref["se"],
        fw_ref["coef"],
        fw_ref["se"],
    )
]
table(
    comp_rows,
    ["Term", "OLS b", "OLS SE", "HC0 SE", "HC3 SE", "WLS b", "WLS SE", "FWLS b", "FWLS SE"],
    fmt="%.4f",
)

assert bp_ols["p"] < 1e-8 and wh_ols["p"] < 1e-7, "OLS concrete fit must strongly reject homoscedasticity"
assert sd_by_sextile[-1] > 2.5 * sd_by_sextile[0], "Top sextile residual SD must exceed 2.5x bottom sextile"
assert abs(0.5 * fw_ref["variance_model"][1] - 1.0) < 0.15, "FWLS SD exponent should recover ~1.0 (constant CV)"
assert bp_wls["p"] > 0.20 and bp_fwls["p"] > 0.20, "Whitened WLS and FWLS residuals should pass Breusch-Pagan"
assert np.all(rw_ref["se"] < hc3_ref["se"]), "WLS standard errors should improve upon inefficient OLS+HC3"

# %%
# Monte Carlo coverage and efficiency benchmark across n = 25, 50, 100, 200 (200 replicates each)
n_grid = (25, 50, 100, 200)
n_rep = 200
mc_rows = []
cov_store = {k: [] for k in ("ols", "hc0", "hc3", "fwls", "wls")}
se_store = {k: [] for k in ("ols_se", "ols_sd", "hc3_se", "wls_se", "wls_sd")}

for n_sim in n_grid:
    c_ols = c_hc0 = c_hc3 = c_fwls = c_wls = 0
    s_ols_se = s_hc3_se = s_wls_se = 0.0
    b_ols_list, b_wls_list = [], []
    for rep in range(n_rep):
        d_sim = models.heteroscedastic(n_sim, R(1000 * n_sim + rep), sd_fn=lambda t: 0.3 + 1.0 * np.abs(t))
        Xs = lm.design(d_sim["x"])
        ys = d_sim["y"]
        r_s = lm.fit(Xs, ys)
        h0_s = er.hc(r_s, "HC0")
        h3_s = er.hc(r_s, "HC3")
        fw_s = er.feasible_wls(Xs, ys, lm.design(np.abs(d_sim["x"])))
        w_true = 1.0 / ((0.3 + 1.0 * np.abs(d_sim["x"])) ** 2)
        w_s = lm.wls(Xs, ys, w_true)

        c_ols += int(r_s["ci"][1, 0] <= 2.0 <= r_s["ci"][1, 1])
        c_hc0 += int(h0_s["ci"][1, 0] <= 2.0 <= h0_s["ci"][1, 1])
        c_hc3 += int(h3_s["ci"][1, 0] <= 2.0 <= h3_s["ci"][1, 1])
        c_fwls += int(fw_s["ci"][1, 0] <= 2.0 <= fw_s["ci"][1, 1])
        c_wls += int(w_s["ci"][1, 0] <= 2.0 <= w_s["ci"][1, 1])

        s_ols_se += float(r_s["se"][1])
        s_hc3_se += float(h3_s["se"][1])
        s_wls_se += float(w_s["se"][1])
        b_ols_list.append(float(r_s["coef"][1]))
        b_wls_list.append(float(w_s["coef"][1]))

    cov_store["ols"].append(c_ols / n_rep)
    cov_store["hc0"].append(c_hc0 / n_rep)
    cov_store["hc3"].append(c_hc3 / n_rep)
    cov_store["fwls"].append(c_fwls / n_rep)
    cov_store["wls"].append(c_wls / n_rep)

    ols_emp_sd = float(np.std(b_ols_list, ddof=1))
    wls_emp_sd = float(np.std(b_wls_list, ddof=1))
    se_store["ols_se"].append(s_ols_se / n_rep)
    se_store["ols_sd"].append(ols_emp_sd)
    se_store["hc3_se"].append(s_hc3_se / n_rep)
    se_store["wls_se"].append(s_wls_se / n_rep)
    se_store["wls_sd"].append(wls_emp_sd)

    mc_rows.append(
        (
            n_sim,
            cov_store["ols"][-1],
            cov_store["hc0"][-1],
            cov_store["hc3"][-1],
            cov_store["fwls"][-1],
            cov_store["wls"][-1],
            se_store["ols_se"][-1],
            se_store["hc3_se"][-1],
            se_store["wls_se"][-1],
        )
    )

print()
table(
    mc_rows,
    ["n", "OLS cov", "HC0 cov", "HC3 cov", "FWLS cov", "WLS cov", "Mean OLS SE", "Mean HC3 SE", "Mean WLS SE"],
    fmt="%.3f",
)

assert all(c < 0.91 for c in cov_store["ols"]), "Naive OLS intervals must systematically undercover (< 0.91)"
assert all(0.91 <= c <= 0.985 for c in cov_store["hc3"]), "HC3 coverage must stay near nominal 0.95"
assert all(0.91 <= c <= 0.985 for c in cov_store["wls"]), "Exact WLS coverage must stay near nominal 0.95"
assert all(sw < 0.90 * sh for sw, sh in zip(se_store["wls_se"], se_store["hc3_se"])), (
    "WLS must achieve meaningfully smaller slope SE than OLS+HC3 across all sample sizes"
)

# %%
# Figure 1: (a) Concrete heteroscedastic residual fan; (b) OLS vs scale-invariant WLS 95% prediction bands
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

yhat_grid = np.linspace(14.0, 82.0, 200)
ax1.axhline(0.0, color="#666666", lw=0.9, ls=":")
ax1.scatter(r_ols["fitted"], r_ols["resid"], s=14, color=COLORS["cobalt"], alpha=0.55, edgecolors="none", label="Specimens")
ax1.plot(yhat_grid, 2.0 * r_ols["sigma"] * np.ones_like(yhat_grid), "--", color=COLORS["coral"], lw=1.4, label=r"OLS $\pm 2\hat{\sigma}$")
ax1.plot(yhat_grid, -2.0 * r_ols["sigma"] * np.ones_like(yhat_grid), "--", color=COLORS["coral"], lw=1.4)
ax1.plot(yhat_grid, 2.0 * rw_ref["sigma"] * yhat_grid, "-", color=COLORS["crimson"], lw=1.6, label=r"WLS $\pm 2\hat{\sigma}_w \hat{y}$")
ax1.plot(yhat_grid, -2.0 * rw_ref["sigma"] * yhat_grid, "-", color=COLORS["crimson"], lw=1.6)
ax1.set_xlabel(r"Fitted compressive strength $\hat{y}$ (MPa)")
ax1.set_ylabel(r"Raw residual $y - \hat{y}$ (MPa)")
ax1.set_xlim(13.0, 83.0)
ax1.set_ylim(-14.5, 16.5)
ax1.legend(loc="upper left", fontsize=7.8)
panel_label(ax1, "(a)", x=0.88, y=0.95)

# Panel (b): Prediction bands across water/cement ratio at 28 days, SP = 0, cement = 360 kg/m^3, 10 mm agg
wc_grid = np.linspace(0.35, 0.65, 150)
lac_28 = math.log(28.0) - float(log_age.mean())
wcc_grid = wc_grid - 0.50
X_slice = lm.design(
    np.full_like(wc_grid, lac_28),
    wcc_grid,
    np.zeros_like(wc_grid),
    np.zeros_like(wc_grid),
    np.zeros_like(wc_grid),
    lac_28 * wcc_grid,
)
pred_ols_slice = lm.predict(r_ols, X_slice)
w_slice = 1.0 / ((X_slice @ r_ols["coef"]) ** 2)
pred_wls_slice = lm.predict(rw_ref, X_slice, weights=w_slice)

mask_28 = (clean.age_days == 28) & (clean.superplasticizer == 0) & (clean.aggregate_mm == 10)
# Adjust observed 28-day subset slightly for cement != 360 to sit cleanly on the 360 kg/m^3 reference slice
y_28_adj = clean.loc[mask_28, "strength_MPa"].to_numpy() - rw_ref["coef"][4] * (
    clean.loc[mask_28, "cement_kg_m3"].to_numpy() - 360.0
)

ax2.fill_between(
    wc_grid,
    pred_wls_slice["pi"][:, 0],
    pred_wls_slice["pi"][:, 1],
    color=COLORS["peach"],
    alpha=0.90,
    label="WLS 95% PI (tapered)",
)
ax2.plot(wc_grid, pred_ols_slice["pi"][:, 0], "--", color=COLORS["cobalt"], lw=1.3, label="OLS 95% PI (constant)")
ax2.plot(wc_grid, pred_ols_slice["pi"][:, 1], "--", color=COLORS["cobalt"], lw=1.3)
ax2.plot(wc_grid, pred_wls_slice["mean"], "-", color=COLORS["crimson"], lw=1.7, label="WLS mean")
ax2.scatter(
    clean.loc[mask_28, "water_cement"],
    y_28_adj,
    s=20,
    color="#222222",
    alpha=0.75,
    zorder=4,
    label="28 d data (SP=0, 10 mm)",
)
ax2.set_xlabel(r"Water-to-cement ratio $w/c$ (-)")
ax2.set_ylabel("28-day strength (MPa)")
ax2.set_xlim(0.34, 0.66)
ax2.set_ylim(24.0, 74.0)
ax2.legend(loc="upper right", fontsize=7.5)
panel_label(ax2, "(b)", x=0.04, y=0.14)

show_figure(fig, "ch05_concrete_fan_and_wls_bands")

# %%
# Figure 2: Monte Carlo 95% CI coverage and slope SE efficiency across n = 25..200
n_arr = np.array(n_grid, float)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.9)

ax1.axhline(0.95, color="#555555", lw=1.0, ls=":", label="Nominal 0.95")
ax1.plot(n_arr, cov_store["ols"], "s--", color=COLORS["coral"], lw=1.5, ms=4.6, label="Naive OLS")
ax1.plot(n_arr, cov_store["hc0"], "^-.", color=COLORS["cerulean"], lw=1.5, ms=4.6, label="OLS + HC0")
ax1.plot(n_arr, cov_store["hc3"], "o-", color=COLORS["cobalt"], lw=1.6, ms=4.6, label="OLS + HC3")
ax1.plot(n_arr, cov_store["wls"], "D-", color=COLORS["crimson"], lw=1.6, ms=4.6, label="Exact WLS")
ax1.set_xlabel("Sample size $n$ (-)")
ax1.set_ylabel(r"Empirical 95% CI coverage of $\beta_1$ (-)")
ax1.set_xlim(15.0, 210.0)
ax1.set_ylim(0.73, 0.99)
ax1.legend(loc="lower right", fontsize=7.6)
panel_label(ax1, "(a)", x=0.04, y=0.95)

ax2.plot(n_arr, se_store["ols_sd"], "k:", lw=1.3, label=r"True OLS sampling SD")
ax2.plot(n_arr, se_store["ols_se"], "s--", color=COLORS["coral"], lw=1.5, ms=4.6, label="Reported OLS SE")
ax2.plot(n_arr, se_store["hc3_se"], "o-", color=COLORS["cobalt"], lw=1.6, ms=4.6, label="Reported HC3 SE")
ax2.plot(n_arr, se_store["wls_se"], "D-", color=COLORS["crimson"], lw=1.6, ms=4.6, label="Exact WLS SE")
ax2.set_xlabel("Sample size $n$ (-)")
ax2.set_ylabel(r"Slope uncertainty $\operatorname{SE}(\hat{\beta}_1)$ (-)")
ax2.set_xlim(15.0, 210.0)
ax2.set_ylim(0.06, 0.36)
ax2.legend(loc="upper right", fontsize=7.6)
panel_label(ax2, "(b)", x=0.04, y=0.15)

show_figure(fig, "ch05_hc_and_wls_coverage_efficiency")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Constant-CV residual fan on `concrete.csv`:** Blue points display the $411$ raw OLS residuals against fitted strength $\hat{y}_i$. Whereas the dashed coral horizontal lines ( $\pm 2\hat{\sigma}_{\mathrm{OLS}} = \pm 6.28\text{ MPa}$ ) are far too wide near $\hat{y} = 20\text{ MPa}$ and clip the outer envelope near $\hat{y} = 75\text{ MPa}$, the solid crimson cone ( $\pm 2\hat{\sigma}_w \hat{y}$ with $\hat{\sigma}_w = 0.0604$ ) tracks the empirical sextile spread from $1.54\text{ MPa}$ to $4.38\text{ MPa}$, reducing the post-whitening Breusch–Pagan statistic to non-significance ( $p = 0.742$ ).
# - **Figure 1(b) — Scale-invariant heteroscedastic prediction bands:** Along the 28-day reference slice ( $w/c$ from $0.35$ to $0.65$ ), `lm.predict(rw_ref, X_slice, weights=w_slice)` produces the shaded peach 95% prediction band whose half-width tapers smoothly from $\pm 7.3\text{ MPa}$ at high strength ( $w/c = 0.35$ ) down to $\pm 4.3\text{ MPa}$ at low strength ( $w/c = 0.65$ ). By contrast, the dashed cobalt OLS band enforces a rigid $\pm 6.2\text{ MPa}$ half-width everywhere.
# - **Figure 2(a) & (b) — Inference protection vs. estimator efficiency:** Because noise variance grows toward the edges of $[-2, 2]$ where predictor leverage is largest, reported OLS standard errors (dashed coral in Panel `(b)`) lie roughly $25\%$ below the true OLS sampling standard deviation (dotted black), dragging naive 95% CI coverage down to $0.84$ to $0.88$ across all sample sizes in Panel `(a)`. `HC3` (solid cobalt) lifts the reported SE onto the true OLS sampling SD and restores nominal $0.95$ coverage at $n = 25$ where `HC0` still lags near $0.91$. Exact WLS (solid crimson) achieves **both** nominal $0.95$ coverage and a $15\%$ smaller sampling SD by downweighting noisy boundary points.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **OLS under heteroscedasticity:** Point estimates remain unbiased, but $\sigma^2(\mathbf{X}^{\top}\mathbf{X})^{-1}$ misstates uncertainty and equal weighting forfeits Gauss–Markov efficiency.
# - **Sandwich standard errors (`er.hc`):** Use `HC3` when heteroscedasticity is present or suspected and no physical variance law is trusted; `HC3` repairs $t$ tests and confidence intervals for $\boldsymbol{\beta}$ without altering $\hat{\boldsymbol{\beta}}_{\mathrm{OLS}}$, though it cannot narrow sampling variance or calibrate heteroscedastic prediction intervals for new observations.
# - **Weighted and Feasible WLS (`lm.wls`, `er.feasible_wls`):** When $\operatorname{Var}(e_i \mid \mathbf{x}_i) \propto 1 / w_i$ is known physically or well modeled by `er.feasible_wls` (and verified by `dg.breusch_pagan` on the whitened fit), WLS lowers parameter variance and delivers scale-invariant prediction intervals via `lm.predict(rw, X_new, weights=w_new)`.
#
# ### Self-Check Questions
#
# 1. **Question:** Why can an OLS standard error be *smaller* than the true sampling standard deviation for one predictor yet *larger* for another predictor in the same regression?
#    **Answer:** Comparing $(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\boldsymbol{\Omega}\mathbf{X}(\mathbf{X}^{\top}\mathbf{X})^{-1}$ against $\sigma^2(\mathbf{X}^{\top}\mathbf{X})^{-1}$ depends on whether large variances $\sigma_i^2$ occur where a predictor's partialed leverage is large or near its mean. On `concrete.csv`, high-strength low $w/c$ mixes carry larger $\sigma_i^2$ near extreme $w/c$ values, so OLS understates $\operatorname{SE}(\hat{\beta}_{w/c})$ ( $1.817$ vs. `HC3` $2.035$ ) while slightly overstating $\operatorname{SE}(\hat{\beta}_{\ln\text{age}})$ ( $0.125$ vs. `HC3` $0.116$ ).
#
# 2. **Question:** Why must we include the weight Jacobian $+\frac{1}{2}\sum_{i=1}^n \ln w_i$ when comparing Gaussian log-likelihoods or AIC values across WLS models with different weight exponents $k$?
#    **Answer:** Without the Jacobian, multiplying weights by $10^{-6}$ shrinks $\mathrm{RSS}_w$ by $10^{-6}$ and inflates $-\frac{n}{2}\ln(\mathrm{RSS}_w / n)$ arbitrarily even though the fitted curve is unchanged. Including $+\frac{1}{2}\sum_{i=1}^n \ln w_i$ evaluates the exact Gaussian density on the original physical response $\mathbf{y}$, making $\ell_{\max}(\mathbf{w})$ scale-invariant and directly comparable across candidate variance exponents.
#
# 3. **Question:** After fitting `rw = lm.wls(X, y, w)`, which residuals should be tested for remaining heteroscedasticity?
#    **Answer:** The whitened residuals $\tilde{e}_i = \sqrt{w_i}(y_i - \mathbf{x}_i^{\top}\hat{\boldsymbol{\beta}}_{\mathrm{WLS}})$ stored in `rw["resid_weighted"]` (which `dg.breusch_pagan(rw, ...)` uses automatically); raw physical residuals `rw["resid"]` still exhibit the physical fan by construction.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Selecting the variance power law on `concrete.csv`:** Fit Weighted Least Squares on the cleaned concrete design matrix with weights $w_i = \hat{y}_{\mathrm{OLS}, i}^{-k}$ for $k \in \{0, 1, 2, 3\}$. Tabulate the reported WLS standard error of `w/c`, the weighted centered $R_w^2$, the exact Gaussian log-likelihood `rw["loglik"]` (and AIC), and Koenker's Breusch–Pagan $p$ value on the whitened residuals against `rw["fitted"]`. Identify which exponent $k$ renders the whitened errors homoscedastic and maximizes the physical-scale log-likelihood, and explain why picking $k$ by the smallest reported standard error would be fallacious.
# 2. **Small-sample sandwich hierarchy at $n = 20$:** Simulate $1000$ datasets of size $n = 20$ from `models.heteroscedastic(20, R(k), sd_fn=lambda t: 0.2 + 1.5 * np.abs(t))` (true slope $\beta_1 = 2.0$ ). Compare empirical 95% confidence interval coverage and mean interval half-width across naive OLS, `HC0`, `HC1`, `HC2`, `HC3`, and exact WLS, explaining the monotonic progression from `HC0` to `HC3`.
# 3. **Implement it yourself — scale-invariant QR Weighted Least Squares:** Write a self-contained function `wls_qr(X, y, w, X_new, w_new)` using `np.linalg.qr` (without calling `lm.wls` or `np.linalg.inv`) that returns `coef`, `se`, `fitted`, weighted centered `r2`, exact Gaussian `loglik`, and new-observation `se_pred`. Verify agreement to $< 10^{-12}$ against `lm.wls` and `lm.predict(..., weights=w_new)` on `concrete.csv`, and confirm scale invariance when weights are multiplied by $500$.
#
# [Worked Solutions](../solutions/05_solutions.ipynb)
