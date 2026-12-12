# %% [markdown]
# # 19 · Capstone Project: Predicting Concrete Compressive Strength with Calibrated Uncertainty
#
# Every stage of an engineering regression study — documented data hygiene, physically motivated predictor construction, subset selection with cross-validation, variance modeling versus response transformation, influence and robustness auditing, and domain-bounded prediction intervals — interacts with every other stage. In this capstone chapter, we turn `concrete.csv` ( $420$ laboratory cylinder tests with three documented recording faults) into a design-office predictive model for compressive strength ( $\mathrm{MPa}$ ), proving on a common $\mathrm{MPa}$ likelihood scale why weighted least squares ( $w_i = 1 / \hat{y}_i^2$ ) outperforms both ordinary least squares and logarithmic response transforms.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part IV: Nonlinear, Hierarchical, Nonparametric, and Multivariate Regression
#
# **Prerequisites:** Chapters 01–12 (Linear Models, Diagnostics, Heteroscedastic Errors, Transformations, Model Selection, Robust M-Estimation, and Bootstrap Inference).
#
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Audit** raw laboratory records on documented physical and metrological criteria, recording reproducible inclusion/exclusion decisions.
# 2. **Select** interaction and polynomial terms using exhaustive BIC search (`selection.best_subset`), 10-fold cross-validation (`selection.cross_validate`), and the MSE-scale one-standard-error rule (`selection.one_se_rule`).
# 3. **Compare** ordinary least squares, weighted least squares ( $w_i = 1 / \hat{y}_i^2$ ), and log-transformed / Box–Cox regressions on the **exact common $\mathrm{MPa}$ probability density scale** via change-of-variables Jacobians.
# 4. **Deliver** scale-invariant heteroscedastic confidence and single-specimen prediction intervals (`linear.predict(..., weights=1.0 / yhat_new**2)`), corroborated by bootstrap resampling and raw-domain extrapolation checks.
#
# ### Engineering Context
#
# A structural materials office requires a regression equation predicting cylinder compressive strength $y$ ( $\mathrm{MPa}$ ) from cement content (280 to $440\ \mathrm{kg/m^3}$ ), water-to-cement ratio $w/c$ (0.35 to 0.65), curing age (3 to $90\ \mathrm{days}$ ), superplasticizer addition ( $0/1$ ), and coarse aggregate maximum size ( $10$ or $20\ \mathrm{mm}$ ). Cement hydration kinetics advance logarithmically with curing time ( $\ln t$ ), higher $w/c$ increases capillary porosity and slows late-age strength gain (an interaction between $\ln t$ and $w/c$ ), and platen-loading testing scatter scales proportionally with mean strength ( $\operatorname{SD}(\varepsilon_i) = \sigma \mu_i$, constant coefficient of variation). Transforming $y \mapsto \ln y$ would stabilize the multiplicative scatter only by warping the additive physical mean structure into a multiplicative one; weighted least squares preserves additive MPa effects while modeling proportional variance directly.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Centering log curing age $a_i = \ln(t_i) - \overline{\ln t}$, water-to-cement ratio $u_i = (w/c)_i - 0.50$, and cement dosage $c_i = \mathrm{cement}_i - 360$ around reference mix conditions yields an interpretable additive-plus-interaction mean model on the $\mathrm{MPa}$ scale:
#
# $$
# \mu_i(\boldsymbol{\beta}) = \mathbf{x}_i^{\top}\boldsymbol{\beta} = \beta_0 + \beta_a a_i + \beta_u u_i + \beta_{\mathrm{sp}} \mathrm{SP}_i + \beta_c c_i + \beta_{20} I_{20, i} + \beta_{au}(a_i u_i),
# $$
#
# coupled to a constant-coefficient-of-variation error law:
#
# $$
# y_i = \mu_i(\boldsymbol{\beta}) + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}\left(0, \sigma^2 \mu_i^2\right) \iff \operatorname{Var}(\varepsilon_i) = \frac{\sigma^2}{w_i}, \qquad w_i = \frac{1}{\mu_i^2}.
# $$
#
# ### Whitened WLS Inference, Weighted Centered $R^2$, and Scale-Invariant Prediction
#
# Premultiplying by $\sqrt{w_i} = 1 / \hat{y}_i$ maps the heteroscedastic MPa equation to the homoscedastic whitened linear problem $\tilde{y}_i = \tilde{\mathbf{x}}_i^{\top}\boldsymbol{\beta} + \tilde{\varepsilon}_i$ with $\tilde{y}_i = y_i / \hat{y}_i$, $\tilde{\mathbf{x}}_i = \mathbf{x}_i / \hat{y}_i$, and dimensionless residual standard deviation $\hat{\sigma} = \sqrt{\sum_i w_i e_i^2 / (n - p)}$ equal to the laboratory **coefficient of variation** ( $\mathrm{CV}$ ). Because $\tilde{\mathbf{X}}$ no longer contains a vector of ones (its intercept column is $\tilde{\mathbf{1}} = \mathbf{w}^{1/2}$ ), weighted centered $R^2$ measures residual reduction relative to the weighted intercept-only projection $\hat{\mu}_0 = (\sum_i w_i y_i) / (\sum_i w_i)$:
#
# $$
# R_{\mathrm{WLS}}^2 = 1 - \frac{\sum_{i=1}^n w_i (y_i - \hat{y}_i)^2}{\sum_{i=1}^n w_i (y_i - \hat{\mu}_0)^2}, \qquad R_{\mathrm{pred}}^2 = 1 - \frac{\sum_{i=1}^n \left(\tilde{e}_i / (1 - \tilde{h}_{ii})\right)^2}{\sum_{i=1}^n w_i (y_i - \hat{\mu}_0)^2},
# $$
#
# where $\tilde{h}_{ii} = (\tilde{\mathbf{X}}(\tilde{\mathbf{X}}^{\top}\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^{\top})_{ii}$ is the whitened leverage. At a proposed new mix $\mathbf{x}_{\mathrm{new}}$ with predicted strength $\hat{y}_{\mathrm{new}} = \mathbf{x}_{\mathrm{new}}^{\top}\hat{\boldsymbol{\beta}}$ and weight $w_{\mathrm{new}} = 1 / \hat{y}_{\mathrm{new}}^2$, the predictive standard error for a single cylinder is
#
# $$
# \operatorname{SE}_{\mathrm{pred}}(\mathbf{x}_{\mathrm{new}}) = \sqrt{\mathbf{x}_{\mathrm{new}}^{\top}\widehat{\operatorname{Cov}}(\hat{\boldsymbol{\beta}})\mathbf{x}_{\mathrm{new}} + \frac{\hat{\sigma}^2}{w_{\mathrm{new}}}} = \sqrt{\mathbf{x}_{\mathrm{new}}^{\top}\widehat{\operatorname{Cov}}(\hat{\boldsymbol{\beta}})\mathbf{x}_{\mathrm{new}} + \left(\hat{\sigma}\hat{y}_{\mathrm{new}}\right)^2},
# $$
#
# which is invariant if all weights $(w_1, \dots, w_n, w_{\mathrm{new}})$ are rescaled by any positive constant $c > 0$.
#
# ### Common-Scale Likelihood and Jacobian Adjustment ( $\mathrm{MPa}$ vs. $\ln\mathrm{MPa}$ )
#
# Information criteria ( $\mathrm{AIC} = -2\ell + 2p$ ) compare probability densities $p(\mathbf{y})$ only when every candidate likelihood is evaluated with respect to the **same Lebesgue measure $\mathrm{d}y_1 \cdots \mathrm{d}y_n$ in $\mathrm{MPa}^n$**:
#
# - **Gaussian WLS on $y_i$ ( $\mathrm{MPa}$ ):** From $\operatorname{Var}(\varepsilon_i) = \sigma^2 / w_i$, the maximized Gaussian log-likelihood includes the weight determinant $+\frac{1}{2}\sum_{i=1}^n \ln w_i$:
#
# $$
# \ell_{\mathrm{WLS}}(\mathbf{y}) = -\frac{n}{2}\left[\ln\left(\frac{2\pi}{n}\sum_{i=1}^n w_i e_i^2\right) + 1\right] + \frac{1}{2}\sum_{i=1}^n \ln w_i,
# $$
#
# reducing to $\ell_{\mathrm{OLS}}(\mathbf{y})$ when $w_i \equiv 1$.
# - **Log-linear OLS on $z_i = \ln y_i$:** Fitting `lm.fit(X, np.log(y))` evaluates $\ell_z(\mathbf{z})$ in $\ln(\mathrm{MPa})$ units. By the change-of-variables theorem $p_Y(y_i) = p_Z(\ln y_i)\lvert \mathrm{d}z_i / \mathrm{d}y_i \rvert = p_Z(\ln y_i) / y_i$, converting to the $\mathrm{MPa}$ density scale subtracts $\sum_{i=1}^n \ln y_i$ from $\ell_z$ and adds $+2\sum_{i=1}^n \ln y_i$ to $\mathrm{AIC}$:
#
# $$
# \ell_{\log\to\mathrm{MPa}}(\mathbf{y}) = \ell_z(\ln\mathbf{y}) - \sum_{i=1}^n \ln y_i \implies \mathrm{AIC}_{\log\to\mathrm{MPa}} = \mathrm{AIC}_z + 2\sum_{i=1}^n \ln y_i.
# $$
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $y_i, \hat{y}_i$ | Measured and fitted concrete cylinder compressive strength | $\mathrm{MPa}$ |
# | $t_i, (w/c)_i, \mathrm{cement}_i$ | Curing age, water-to-cement mass ratio, and cement content | $\mathrm{days}$, dimensionless, $\mathrm{kg\ m^{-3}}$ |
# | $\mathrm{SP}_i, I_{20, i}$ | Superplasticizer indicator ( $0/1$ ) and $20\ \mathrm{mm}$ aggregate indicator ( $0/1$ ) | Dimensionless binary flags |
# | $w_i = 1 / \hat{y}_i^2$ | Inverse-squared-mean WLS weight for proportional testing scatter | $\mathrm{MPa^{-2}}$ |
# | $\hat{\sigma}$ | Whitened WLS residual SD (specimen coefficient of variation $\mathrm{CV}$ ) | Dimensionless fraction |
# | $\mathrm{RMSE}, \mathrm{SE}_{\mathrm{RMSE}}$ | 10-fold cross-validated root-mean-squared error and fold-RMSE standard error | $\mathrm{MPa}$ |
# | $\mathrm{AIC}_{\mathrm{MPa}}$ | Akaike information criterion on the common $\mathrm{MPa}$ density scale | Dimensionless deviance units |

# %%
from engregress import datasets
from engregress import diagnostics as dg
from engregress import errors as er
from engregress import linear as lm
from engregress import robust as rb
from engregress import selection as sel
from engregress import special as sf
from engregress import transforms as tr

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# First we audit `concrete.csv` ( $420$ rows) and isolate the $411$ valid specimens. Before relying on `lm.wls` and `lm.predict`, we derive and compute whitened QR weighted least squares, weighted centered $R^2$, exact weight-Jacobian $\mathrm{AIC}$, and scale-invariant new-mix prediction intervals from scratch in pure NumPy on the 6-predictor physical specification, cross-checking every quantity to machine precision against `engregress`.

# %%
cc_raw = pd.read_csv(datasets.path("concrete.csv"), comment="#")
dup_mask = cc_raw.duplicated()
psi_mask = cc_raw.strength_MPa > 1000.0
zero_wc_mask = cc_raw.water_cement == 0.0
clean = cc_raw[~dup_mask & ~psi_mask & ~zero_wc_mask].reset_index(drop=True)

print(
    f"Raw rows: {len(cc_raw)} | exact duplicates removed: {int(dup_mask.sum())} | "
    f"psi-unit entries (>1000) removed: {int(psi_mask.sum())} ({cc_raw.loc[psi_mask, 'strength_MPa'].round(1).tolist()}) | "
    f"missing w/c == 0 removed: {int(zero_wc_mask.sum())} -> clean n = {len(clean)} specimens\n"
)

y = clean.strength_MPa.to_numpy()
la = np.log(clean.age_days.to_numpy(float))
la_mean = float(la.mean())
lac = la - la_mean
wcc = clean.water_cement.to_numpy(float) - 0.50
sp_col = clean.superplasticizer.to_numpy(float)
cem_col = clean.cement_kg_m3.to_numpy(float) - 360.0
agg20_col = (clean.aggregate_mm.to_numpy() == 20).to_numpy(float) if hasattr(clean.aggregate_mm.to_numpy() == 20, "to_numpy") else (clean.aggregate_mm.to_numpy() == 20).astype(float)

X_phys = lm.design(lac, wcc, sp_col, cem_col, agg20_col, lac * wcc)
names_phys = ["const", "log age", "w/c", "SP", "cement", "20 mm", "log age x w/c"]

# Pure-NumPy two-pass IRLS WLS (w_i = 1 / y_hat_i^2), weighted centered R^2, and common-MPa AIC
Q0, R0 = np.linalg.qr(X_phys)
b_ols_np = np.linalg.solve(R0, Q0.T @ y)
yhat_cur = X_phys @ b_ols_np
for _ in range(2):
    w_np = 1.0 / (yhat_cur**2)
    sw_np = np.sqrt(w_np)
    Xw_np = sw_np[:, None] * X_phys
    yw_np = sw_np * y
    Qw, Rw = np.linalg.qr(Xw_np)
    b_wls_np = np.linalg.solve(Rw, Qw.T @ yw_np)
    yhat_cur = X_phys @ b_wls_np

n_obs, p_par = X_phys.shape
ew_np = yw_np - Xw_np @ b_wls_np
rss_w_np = float(ew_np @ ew_np)
s2_w_np = rss_w_np / (n_obs - p_par)
mu0_w_np = float((sw_np @ yw_np) / (sw_np @ sw_np))
tss_w_np = float(np.sum((yw_np - mu0_w_np * sw_np) ** 2))
r2_w_np = 1.0 - rss_w_np / tss_w_np
hat_w_np = np.sum(Qw**2, axis=1)
press_w_np = float(np.sum((ew_np / (1.0 - hat_w_np)) ** 2))
pred_r2_np = 1.0 - press_w_np / tss_w_np
ll_w_np = -0.5 * n_obs * (math.log(2.0 * math.pi * rss_w_np / n_obs) + 1.0) + 0.5 * float(np.sum(np.log(w_np)))
aic_w_np = -2.0 * ll_w_np + 2.0 * p_par

Rinv_w = np.linalg.solve(Rw, np.eye(p_par))
vcov_w_np = s2_w_np * (Rinv_w @ Rinv_w.T)

# Cross-check against engregress lm.fit, lm.wls, dg.press, and lm.predict
r_ols_6 = lm.fit(X_phys, y, names_phys)
rw_pass1 = lm.wls(X_phys, y, 1.0 / (r_ols_6["fitted"] ** 2), names_phys)
rw = lm.wls(X_phys, y, 1.0 / (rw_pass1["fitted"] ** 2), names_phys)
press_rw = dg.press(rw)

x_probe = np.array([[1.0, math.log(28.0) - la_mean, -0.10, 1.0, 40.0, 0.0, (math.log(28.0) - la_mean) * (-0.10)]])
m_probe = float((x_probe @ b_wls_np)[0])
q_t = float(sf.t_ppf(0.975, n_obs - p_par))
se_pred_np = math.sqrt(float((x_probe @ vcov_w_np @ x_probe.T)[0, 0]) + s2_w_np * (m_probe**2))
pi_np = np.array([m_probe - q_t * se_pred_np, m_probe + q_t * se_pred_np])
pred_lib_probe = lm.predict(rw, x_probe, weights=1.0 / (m_probe**2))

# Verify weight-rescaling invariance (multiplying all weights by c = 1e4 leaves predictions & PIs identical)
c_scale = 1.0e4
rw_scaled = lm.wls(X_phys, y, c_scale * w_np, names_phys)
pred_scaled_probe = lm.predict(rw_scaled, x_probe, weights=c_scale / (m_probe**2))

assert len(clean) == 411, f"Expected 411 clean specimens, got {len(clean)}"
assert float(np.max(np.abs(b_wls_np - rw["coef"]))) < 1e-12, "Manual WLS coefficients must match lm.wls"
assert abs(r2_w_np - rw["r2"]) < 1e-13 and round(rw["r2"], 4) == 0.9705, f"Expected weighted R2 = 0.9705, got {rw['r2']}"
assert abs(pred_r2_np - press_rw["pred_r2"]) < 1e-13 and round(press_rw["pred_r2"], 4) == 0.9694, "Expected pred_r2 = 0.9694"
assert rw["df_model"] == 6, f"Expected df_model = 6, got {rw['df_model']}"
assert abs(aic_w_np - rw["aic"]) < 1e-11 and round(rw["aic"], 2) == 2029.14, f"Expected WLS AIC = 2029.14, got {rw['aic']}"
assert float(np.max(np.abs(pi_np - pred_lib_probe["pi"][0]))) < 1e-12, "Manual PI must match lm.predict(..., weights=...)"
assert float(np.max(np.abs(pred_scaled_probe["pi"] - pred_lib_probe["pi"]))) < 1e-11, "WLS PI must be scale-invariant"

table(
    [
        ("Manual NumPy Whitened QR WLS", r2_w_np, pred_r2_np, math.sqrt(s2_w_np), aic_w_np, pi_np[0], pi_np[1]),
        ("engregress lm.wls + lm.predict", rw["r2"], press_rw["pred_r2"], rw["sigma"], rw["aic"], pred_lib_probe["pi"][0, 0], pred_lib_probe["pi"][0, 1]),
    ],
    ["Implementation (n = 411, df_model = 6)", "Weighted R2", "Pred R2", "CV sigma", "MPa AIC", "Probe PI lo", "Probe PI hi"],
    fmt="%.4f",
)

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Never compare raw log-response $\mathrm{AIC}$ against untransformed $\mathrm{MPa}$ $\mathrm{AIC}$:** `lm.fit(X, np.log(y))["aic"]` evaluates to $-934.06$ only because $\ln y_i \in [3.0, 4.4]$ compresses the numerical coordinate range by $1 / y_i$; omitting the Jacobian $+2\sum_{i=1}^n \ln y_i = +3145.03$ compares log-MPa densities against MPa densities and selects the wrong model.
# 2. **Keep cross-validation standard errors in their native units:** In `sel.cross_validate`, `cv["se"]` is the standard error of `fold_mse` in $\mathrm{MPa}^2$ (required by `sel.one_se_rule(sizes, cv_mse, cv_se)`), whereas `cv["se_rmse"]` is the fold-RMSE standard error in $\mathrm{MPa}$ for reporting alongside `cv["rmse"]`.
# 3. **Pass new-observation weights to `lm.predict` on WLS fits:** Calling `lm.predict(rw, X_new)` without `weights=` adds the dimensionless whitened variance $\hat{\sigma}^2 \approx 0.0038$ to $\mathrm{MPa}^2$ mean variance, severely understating single-cylinder scatter. Always supply `weights=1.0 / yhat_new**2` so $\operatorname{Var}(e_{\mathrm{new}}) = \hat{\sigma}^2 / w_{\mathrm{new}} = (\hat{\sigma}\hat{y}_{\mathrm{new}})^2$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now execute the complete five-step engineering study on the $411$ valid concrete specimens (`Tier 3` laboratory mix dataset):
#
# 1. **Additive baseline diagnostics:** Fit the 5-main-effect OLS model (`X1`), flagging missing functional curvature via Ramsey's RESET test (`dg.reset`) and non-constant variance via White's test (`dg.white`).
# 2. **Exhaustive subset selection & 10-fold CV:** Search $9$ candidate terms (5 main effects, `log age x w/c`, `SP x w/c`, `w/c^2`, `log age^2`) via `sel.best_subset(..., "bic")`, `sel.cross_validate`, and `sel.one_se_rule`.
# 3. **Common-scale $\mathrm{MPa}$ likelihood comparison:** Compare WLS ( $w_i = 1 / \hat{y}_i^2$ ), Box–Cox ( $\hat{\lambda} = 0.68$ ), OLS, and log-linear regression ( $\ln y$ with $+2\sum \ln y_i$ Jacobian) on identical $\mathrm{MPa}$ density units.
# 4. **Diagnostic & robust verification:** Audit whitened residuals (`dg.breusch_pagan`, `dg.jarque_bera`, `dg.reset`, `dg.influence`) and compare WLS against Huber M-estimation (`rb.m_estimate`).
# 5. **Design-office mix predictions & domain-range guardrails:** Report 95% mean CIs and single-specimen PIs (`lm.predict`), verify with a 400-replicate pairs/parametric WLS bootstrap, and demonstrate why raw predictor bounds catch an extrapolated mix (`w/c = 0.30, 500 kg/m^3`) that hat-matrix leverage misses.

# %%
# Step 1 & 2: Additive baseline check, 9-term exhaustive BIC search, and 10-fold CV (printing rmse and se_rmse in MPa)
X1 = lm.design(lac, wcc, sp_col, cem_col, agg20_col)
r1_add = lm.fit(X1, y, ["const", "log age", "w/c", "SP", "cement", "20 mm"])
print(
    f"5-main-effect additive OLS: R2 = {r1_add['r2']:.4f}, RESET p = {dg.reset(r1_add)['p']:.2e} (missing interaction), "
    f"White p = {dg.white(r1_add)['p']:.2e} (heteroscedastic)\n"
)

cand_dict = {
    "log age": lac,
    "w/c": wcc,
    "SP": sp_col,
    "cement": cem_col,
    "20 mm": agg20_col,
    "log age x w/c": lac * wcc,
    "w/c^2": wcc**2,
    "log age^2": lac**2,
    "SP x w/c": sp_col * wcc,
}
Xc_all = lm.design(*cand_dict.values())
names_all = ["const"] + list(cand_dict)
bs = sel.best_subset(Xc_all, y, "bic")

cv_rows = []
sizes_list, mses_list, ses_mse_list, rmses_list, se_rmses_list = [], [], [], [], []
for d_sub in bs["best_by_size"]:
    cv_k = sel.cross_validate(Xc_all[:, d_sub["columns"]], y, k=10, rng=R(0))
    sizes_list.append(d_sub["size"])
    mses_list.append(cv_k["mse"])
    ses_mse_list.append(cv_k["se"])
    rmses_list.append(cv_k["rmse"])
    se_rmses_list.append(cv_k["se_rmse"])
    terms_str = ", ".join(names_all[j] for j in d_sub["columns"][1:]) or "(intercept only)"
    cv_rows.append((d_sub["size"], terms_str, d_sub["bic"], cv_k["rmse"], cv_k["se_rmse"]))

size_min_cv = sizes_list[int(np.argmin(mses_list))]
size_1se = sel.one_se_rule(sizes_list, mses_list, ses_mse_list)
chosen = bs["best"]["columns"]
names_sel = [names_all[j] for j in chosen]
X_sel = Xc_all[:, chosen]

table(cv_rows, ["Size k", "Best Subset Terms", "BIC", "10-fold CV RMSE (MPa)", "SE_RMSE (MPa)"], fmt="%.3f")
print(
    f"\nSelection summary: BIC optimum k = {bs['best']['size']} ({names_sel[1:]}); "
    f"min CV MSE k = {size_min_cv}; 1-SE parsimonious size k = {size_1se} (omits small -1.10 MPa 20 mm effect; "
    f"kept at k = 6 because BIC improves by 6.01 and WLS t = {rw['t'][5]:.2f}, p = {rw['p'][5]:.2e})."
)

assert bs["best"]["size"] == 6 and size_min_cv == 6 and size_1se == 5, "Expected BIC/min-CV = 6 and 1-SE = 5"

# %%
# Step 3 & 4: Common MPa density scale AIC comparison, feasible-WLS variance exponent, and full WLS diagnostics
r_ols = lm.fit(X_sel, y, names_sel)
fw_check = er.feasible_wls(X_sel, y, lm.design(np.log(r_ols["fitted"])), names_sel)
rw1 = lm.wls(X_sel, y, 1.0 / (r_ols["fitted"] ** 2), names_sel)
rw = lm.wls(X_sel, y, 1.0 / (rw1["fitted"] ** 2), names_sel)

r_log = lm.fit(X_sel, np.log(y), names_sel)
jacobian_2sum_lny = 2.0 * float(np.sum(np.log(y)))
aic_log_MPa = r_log["aic"] + jacobian_2sum_lny
ll_log_MPa = r_log["loglik"] - 0.5 * jacobian_2sum_lny

bc_6 = tr.box_cox_search(X_sel, y)
ll_bc_MPa = float(np.max(bc_6["loglik"])) - 0.5 * len(y) * (math.log(2.0 * math.pi) + 1.0)
aic_bc_MPa = -2.0 * ll_bc_MPa + 2.0 * X_sel.shape[1]

scale_rows = [
    ("WLS (additive MPa mean, w_i = 1 / y_hat_i^2)", rw["loglik"], rw["aic"], rw["aic"] - rw["aic"]),
    (f"Box-Cox (lambda = {bc_6['lambda']:.2f}, Jacobian-adjusted to MPa)", ll_bc_MPa, aic_bc_MPa, aic_bc_MPa - rw["aic"]),
    ("OLS (additive MPa mean, constant variance)", r_ols["loglik"], r_ols["aic"], r_ols["aic"] - rw["aic"]),
    ("Log-linear (ln y, Jacobian-adjusted to MPa)", ll_log_MPa, aic_log_MPa, aic_log_MPa - rw["aic"]),
]
print(f"Feasible-WLS variance exponent: Var(e_i) proportional to mu_i^{fw_check['variance_model'][1]:.2f} (theoretical CV^2 = 2.00)")
print(f"Raw unadjusted ln(MPa) AIC = {r_log['aic']:.2f} + Jacobian 2*sum(ln y) ({jacobian_2sum_lny:.2f}) = {aic_log_MPa:.2f} MPa AIC\n")
table(scale_rows, ["Error & Scale Specification (p = 7, df_model = 6)", "MPa Log-Lik", "MPa AIC", "Delta AIC vs WLS"], fmt="%.2f")

print("\nFinal WLS parameter summary:")
print(lm.summary(rw))

# Diagnostic battery on final WLS model
bp_rw = dg.breusch_pagan(rw)
jb_rw = dg.jarque_bera(rw["resid_weighted"])
reset_rw = dg.reset(rw)
inf_rw = dg.influence(rw)
press_final = dg.press(rw)
hub_w = rb.m_estimate(rw["X_whitened"], rw["y_whitened"], "huber")
max_hub_se_diff = float(np.max(np.abs(hub_w["coef"] - rw["coef"]) / rw["se"]))

print(
    f"\nDiagnostics on whitened WLS: weighted R2 = {rw['r2']:.4f}, predicted R2 = {press_final['pred_r2']:.4f}, df_model = {rw['df_model']}\n"
    f"RESET p = {reset_rw['p']:.3f} | Breusch-Pagan p = {bp_rw['p']:.3f} | Jarque-Bera p = {jb_rw['p']:.3f} | "
    f"max Cook's D = {inf_rw['cooks_d'].max():.4f} | max |Huber - WLS| / SE = {max_hub_se_diff:.2f}"
)

assert round(rw["aic"], 2) == 2029.14, f"Expected WLS AIC 2029.14, got {rw['aic']:.2f}"
assert round(r_ols["aic"], 2) == 2113.91, f"Expected OLS AIC 2113.91, got {r_ols['aic']:.2f}"
assert round(aic_log_MPa, 2) == 2210.97, f"Expected Jacobian-adjusted log-linear AIC 2210.97, got {aic_log_MPa:.2f}"
assert rw["aic"] < aic_bc_MPa < r_ols["aic"] < aic_log_MPa, "WLS must win decisively on common MPa density scale"
assert bp_rw["p"] > 0.20 and jb_rw["p"] > 0.20 and reset_rw["p"] > 0.20, "Final WLS model must pass all specification checks"
assert max_hub_se_diff < 0.50, "Huber robust check on whitened design must agree closely with WLS (< 0.5 SE)"

# %%
# Step 5: Design-office prediction table via lm.predict(..., weights=1/yhat_new**2), bootstrap check, and extrapolation warning
def build_design(age_d, wc_r, sp_f, cem_kg, agg20_f) -> np.ndarray:
    a_c = np.log(np.asarray(age_d, float)) - la_mean
    w_c = np.asarray(wc_r, float) - 0.50
    return lm.design(
        a_c,
        w_c,
        np.asarray(sp_f, float),
        np.asarray(cem_kg, float) - 360.0,
        np.asarray(agg20_f, float),
        a_c * w_c,
    )


mix_specs = [
    ("High-strength 28 d (w/c 0.40, SP, 400 kg, 10 mm)", 28, 0.40, 1, 400, 0),
    ("Standard 28 d (w/c 0.50, no SP, 360 kg, 20 mm)", 28, 0.50, 0, 360, 1),
    ("Lean wet 28 d (w/c 0.60, no SP, 320 kg, 20 mm)", 28, 0.60, 0, 320, 1),
    ("Standard 90 d (w/c 0.50, no SP, 360 kg, 20 mm)", 90, 0.50, 0, 360, 1),
    ("Early 7 d (w/c 0.50, no SP, 360 kg, 20 mm)", 7, 0.50, 0, 360, 1),
]
X_mixes = build_design(
    [m[1] for m in mix_specs],
    [m[2] for m in mix_specs],
    [m[3] for m in mix_specs],
    [m[4] for m in mix_specs],
    [m[5] for m in mix_specs],
)
yhat_mixes = X_mixes @ rw["coef"]
pred_mixes = lm.predict(rw, X_mixes, weights=1.0 / (yhat_mixes**2))

pred_table_rows = [
    (
        mix_specs[i][0],
        f"{pred_mixes['mean'][i]:.1f}",
        f"[{pred_mixes['ci'][i, 0]:.1f}, {pred_mixes['ci'][i, 1]:.1f}]",
        f"[{pred_mixes['pi'][i, 0]:.1f}, {pred_mixes['pi'][i, 1]:.1f}]",
    )
    for i in range(len(mix_specs))
]
table(pred_table_rows, ["Proposed Concrete Mix (within tested domain)", "Mean (MPa)", "95% Mean CI (MPa)", "95% Single-Cylinder PI"])

# Bootstrap corroboration of 95% PI on Mix 1 (400 resampled datasets)
boot_draws = np.empty(400)
for b_i in range(400):
    g_b = R(1000 + b_i)
    idx_b = g_b.integers(0, len(y), len(y))
    rb_fit = lm.wls(X_sel[idx_b], y[idx_b], 1.0 / (rw["fitted"][idx_b] ** 2))
    mu_b = float((X_mixes[:1] @ rb_fit["coef"])[0])
    boot_draws[b_i] = mu_b * (1.0 + rb_fit["sigma"] * g_b.standard_normal())
boot_pi_1 = np.quantile(boot_draws, [0.025, 0.975])

# Extrapolated ultra-low w/c mix outside tested domain [0.35, 0.65] x [280, 440]
X_extrap = build_design([28], [0.30], [0], [500], [0])
mu_extrap = float((X_extrap @ rw["coef"])[0])
pred_extrap = lm.predict(rw, X_extrap, weights=1.0 / (mu_extrap**2))
lev_extrap_w = float((X_extrap @ rw["XtX_inv"] @ X_extrap.T)[0, 0] / (mu_extrap**2))

print(
    f"\nMix 1 single-specimen 95% PI: t-based [{pred_mixes['pi'][0, 0]:.1f}, {pred_mixes['pi'][0, 1]:.1f}] MPa "
    f"vs 400-draw bootstrap [{boot_pi_1[0]:.1f}, {boot_pi_1[1]:.1f}] MPa\n"
    f"Out-of-domain query (w/c = 0.30, cement = 500 kg/m^3): formal prediction = {mu_extrap:.1f} MPa "
    f"(PI [{pred_extrap['pi'][0, 0]:.1f}, {pred_extrap['pi'][0, 1]:.1f}] MPa), whitened leverage = {lev_extrap_w:.4f} "
    f"< max training hat {rw['hat'].max():.4f} -> raw variable bounds [0.35, 0.65] & [280, 440] must flag extrapolation"
)

assert pred_mixes["se_pred"][0] > 1.8 * pred_mixes["se_pred"][4], "Proportional scatter must make strong-mix PI wider than weak-mix PI"
assert np.allclose(boot_pi_1, pred_mixes["pi"][0], atol=1.8), "Bootstrap PI must corroborate WLS t prediction interval"
assert lev_extrap_w < rw["hat"].max(), "Demonstrates why raw predictor ranges are essential alongside leverage"

# %%
# Figure 1 (1x2): Subset selection (10-fold CV RMSE & BIC) and proportional variance scaling across strength sextiles
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

k_sub = np.arange(1, 10)
ax1.errorbar(
    k_sub,
    rmses_list[1:],
    yerr=se_rmses_list[1:],
    fmt="o-",
    color=COLORS["cobalt"],
    lw=1.6,
    ms=4.5,
    capsize=3.0,
    label=r"10-fold CV $\mathrm{RMSE} \pm \mathrm{SE}$",
)
ax1.axvline(6, ls="--", color=COLORS["crimson"], lw=1.2, label="BIC & min-CV ($k=6$)")
ax1.axvline(5, ls=":", color=COLORS["plum"], lw=1.2, label="1-SE rule ($k=5$)")
ax1.set_xlabel("Number of predictors $k$ (-)")
ax1.set_ylabel("10-fold CV RMSE (MPa)")
ax1.set_xticks(k_sub)
ax1.set_xlim(0.6, 9.4)
ax1.set_ylim(2.7, 6.85)
ax1.legend(loc="upper right", fontsize=7.2)
panel_label(ax1, "(a)", x=0.18, y=0.95)

bins_6 = pd.qcut(r_ols["fitted"], 6)
sext_mean = pd.Series(r_ols["fitted"]).groupby(bins_6, observed=True).mean().to_numpy()
sext_sd = pd.Series(r_ols["resid"]).groupby(bins_6, observed=True).std().to_numpy()
mu_line = np.linspace(15.0, 76.0, 100)

ax2.scatter(sext_mean, sext_sd, color=COLORS["crimson"], marker="D", s=34, zorder=4, label="Empirical sextile SD")
ax2.plot(mu_line, rw["sigma"] * mu_line, "-", color=COLORS["cobalt"], lw=1.7, label=rf"WLS $\hat{{\sigma}}\mu$ ($\mathrm{{CV}}={100*rw['sigma']:.2f}\%$)")
ax2.axhline(r_ols["sigma"], ls="--", color=COLORS["coral"], lw=1.3, label=rf"Constant OLS $\hat{{\sigma}}={r_ols['sigma']:.2f}$ MPa")
ax2.set_xlabel(r"Fitted mean strength $\hat{y}$ (MPa)")
ax2.set_ylabel("Within-sextile residual SD (MPa)")
ax2.set_xlim(15.0, 76.0)
ax2.set_ylim(0.5, 5.2)
ax2.legend(loc="upper left", fontsize=7.1)
panel_label(ax2, "(b)", x=0.88, y=0.16)

show_figure(fig, "ch19_selection_and_error_scale")

# %%
# Figure 2 (2x2, ncols == 2): Comprehensive WLS diagnostic & design-office prediction panel
fig, ((ax1, ax2), (ax3, ax4)) = figure(2, 2, width=6.9, height=5.4)

wres = rw["resid_weighted"]
ax1.scatter(rw["fitted"], 100.0 * wres, color=COLORS["cobalt"], s=10, alpha=0.65)
ax1.axhline(0.0, color="#222222", lw=0.9)
ax1.axhline(200.0 * rw["sigma"], ls="--", color=COLORS["crimson"], lw=1.0, label=rf"$\pm 2\,\mathrm{{CV}}$ ($\pm {200*rw['sigma']:.1f}\%$)")
ax1.axhline(-200.0 * rw["sigma"], ls="--", color=COLORS["crimson"], lw=1.0)
ax1.set_xlabel(r"Fitted strength $\hat{y}_i$ (MPa)")
ax1.set_ylabel(r"Relative residual $100\,e_i / \hat{y}_i$ (%)")
ax1.set_xlim(14.0, 80.0)
ax1.set_ylim(-22.0, 22.0)
ax1.legend(loc="upper right", fontsize=7.3)
panel_label(ax1, "(a)", x=0.04, y=0.94)

qq_d = dg.qq(wres / rw["sigma"])
ax2.plot([-3.2, 3.2], [-3.2, 3.2], "--", color="#444444", lw=1.1, label="Normal 1:1 line")
ax2.scatter(qq_d["theoretical"], qq_d["sample"], color=COLORS["cerulean"], s=11, alpha=0.75, label=f"JB p = {jb_rw['p']:.2f}")
ax2.set_xlabel("Theoretical normal quantile (-)")
ax2.set_ylabel("Standardized WLS residual (-)")
ax2.set_xlim(-3.2, 3.2)
ax2.set_ylim(-3.2, 3.2)
ax2.legend(loc="upper left", fontsize=7.4)
panel_label(ax2, "(b)", x=0.86, y=0.16)

spec_idx = np.arange(len(y))
ax3.vlines(spec_idx, 0.0, inf_rw["cooks_d"], color=COLORS["cobalt"], lw=0.7, alpha=0.75)
ax3.axhline(4.0 / len(y), ls="--", color=COLORS["crimson"], lw=1.1, label=rf"$4/n = {4.0/len(y):.4f}$ rule")
ax3.set_xlabel("Cleaned specimen index $i$ (-)")
ax3.set_ylabel("Whitened Cook's distance $D_i$ (-)")
ax3.set_xlim(-5, 416)
ax3.set_ylim(0.0, 0.052)
ax3.legend(loc="upper right", fontsize=7.4)
panel_label(ax3, "(c)", x=0.04, y=0.94)

# Design-office curing curves & proportional 95% single-specimen PIs at w/c = 0.40 vs w/c = 0.60
age_grid = np.linspace(3.0, 90.0, 160)
for wc_val, col_main, col_fill, lbl_wc in (
    (0.40, COLORS["cobalt"], COLORS["ice"], r"$w/c = 0.40$ (95% PI)"),
    (0.60, COLORS["crimson"], COLORS["peach"], r"$w/c = 0.60$ (95% PI)"),
):
    X_c = build_design(age_grid, np.full_like(age_grid, wc_val), np.zeros_like(age_grid), np.full_like(age_grid, 360.0), np.ones_like(age_grid))
    mu_c = X_c @ rw["coef"]
    p_c = lm.predict(rw, X_c, weights=1.0 / (mu_c**2))
    ax4.fill_between(age_grid, p_c["pi"][:, 0], p_c["pi"][:, 1], color=col_fill, alpha=0.85)
    ax4.plot(age_grid, p_c["mean"], color=col_main, lw=1.8, label=lbl_wc)

sub_ref = clean[(clean.superplasticizer == 0) & (clean.cement_kg_m3 == 360) & (clean.aggregate_mm == 20)]
m_low = np.abs(sub_ref.water_cement - 0.40) <= 0.03
m_high = np.abs(sub_ref.water_cement - 0.60) <= 0.03
ax4.scatter(sub_ref.loc[m_low, "age_days"], sub_ref.loc[m_low, "strength_MPa"], color=COLORS["cobalt"], s=18, zorder=4)
ax4.scatter(sub_ref.loc[m_high, "age_days"], sub_ref.loc[m_high, "strength_MPa"], color=COLORS["crimson"], marker="s", s=18, zorder=4)
ax4.set_xlabel("Curing age $t$ (days)")
ax4.set_ylabel("Compressive strength (MPa)")
ax4.set_xlim(0.0, 93.0)
ax4.set_ylim(10.0, 82.0)
ax4.legend(loc="lower right", fontsize=7.3)
panel_label(ax4, "(d)", x=0.04, y=0.94)

show_figure(fig, "ch19_wls_diagnostics_2x2")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Subset selection convergence:** Ten-fold CV $\operatorname{RMSE}$ drops steeply from $6.010\ \mathrm{MPa}$ ( $k = 1$, `log age` alone) to $3.429\ \mathrm{MPa}$ ( $k = 4$ ) and reaches its global minimum $3.179 \pm 0.127\ \mathrm{MPa}$ at $k = 6$ (crimson dashed line, coinciding with the global BIC minimum $2142.04$ ); adding quadratic or `SP x w/c` terms ( $k = 7, 8, 9$ ) increases both BIC and CV error.
# - **Figure 1(b) — Physical origin of heteroscedasticity:** Empirical residual SD across fitted-strength sextiles triples linearly from $1.54\ \mathrm{MPa}$ (weak early-age mixes) to $4.38\ \mathrm{MPa}$ (high-strength mature mixes), aligning directly along the zero-intercept constant-CV ray $\hat{\sigma}\mu$ ( $\mathrm{CV} = 6.16\%$, solid cobalt) rather than horizontal OLS homoscedasticity ( $3.14\ \mathrm{MPa}$, dashed coral).
# - **Figure 2(a)–(c) — Adequacy of the 6-predictor WLS model (`2x2` layout):** Relative residuals $100 e_i / \hat{y}_i$ form an unstructured horizontal band inside $\pm 12.3\%$ across the entire 15 to $78\ \mathrm{MPa}$ range (Breusch–Pagan $p = 0.612$ ), follow the normal Q–Q diagonal closely (Jarque–Bera $p = 0.930$ ), and exhibit benign Cook's distances ( $\max D_i = 0.0438$, with no specimen dominating $\hat{\boldsymbol{\beta}}$ ).
# - **Figure 2(d) — Interaction physics and proportional prediction bands:** Low $w/c$ concrete ( $w/c = 0.40$, cobalt) not only starts stronger at 3 days than wet concrete ( $w/c = 0.60$, crimson) but gains strength *much faster* with curing age ( $\hat{\beta}_{au} = -24.44\ \mathrm{MPa}$ ), while its 95% single-cylinder prediction ribbon widens proportionally with mean MPa strength.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Separate mean physics from variance physics:** When causes act additively on $y$ ( $\mathrm{MPa}$ ) while measurement scatter scales proportionally with $\mu_i$, weighted least squares ( $w_i = 1 / \hat{y}_i^2$, $\mathrm{MPa\ AIC} = 2029.14$ ) decisively outperforms both homoscedastic OLS ( $\mathrm{AIC} = 2113.91$ ) and Jacobian-adjusted log-linear regression ( $\mathrm{AIC} = 2210.97$ ).
# - **Account for change-of-variables Jacobians:** Comparing models across nonlinear response transforms $z = g(y)$ requires adding $-2\sum_{i=1}^n \ln\lvert g'(y_i) \rvert$ to $\mathrm{AIC}_z$ ( $+2\sum \ln y_i$ for $z = \ln y$ ).
# - **State the domain of validity explicitly:** Hat-matrix leverage measures Mahalanobis distance inside the weighted model matrix (where high-strength weights $1 / \hat{y}_{\mathrm{new}}^2$ shrink whitened leverage), so raw predictor min–max envelopes ( $w/c \in [0.35, 0.65]$, $\mathrm{cement} \in [280, 440]\ \mathrm{kg/m^3}$, $\mathrm{age} \in [3, 90]\ \mathrm{days}$ ) must always be enforced before issuing engineering predictions.
#
# ### Self-Check Questions
#
# 1. **Question:** Why did Box–Cox on the 6-predictor model estimate an intermediate exponent $\hat{\lambda} = 0.68$ ( $\mathrm{CI}\ [0.57, 0.80]$, $\mathrm{MPa\ AIC} = 2087.59$ ) that still lost to WLS ( $\mathrm{AIC} = 2029.14$ ) by $58.45$ AIC units?
#    **Answer:** A single power transform $y^{(\lambda)}$ must simultaneously linearize the mean and stabilize the variance; $\lambda \to 0$ stabilizes constant-CV variance but bends the additive MPa mean function, whereas $\lambda = 1$ preserves the additive mean but leaves proportional heteroscedasticity. Box–Cox settles on a $\hat{\lambda} = 0.68$ compromise that satisfies neither exactly, whereas WLS satisfies both simultaneously.
#
# 2. **Question:** According to the fitted WLS equation, how much 28-day strength is lost when $w/c$ increases from $0.45$ to $0.55$ ( $\Delta(w/c) = +0.10$ ), and why does that penalty depend on curing age?
#    **Answer:** Because $\partial \mu / \partial(w/c) = \hat{\beta}_u + \hat{\beta}_{au}(\ln t - \overline{\ln t})$ with $\overline{\ln t} = 2.976$, at $t = 28\ \mathrm{days}$ ( $\ln 28 - 2.976 = +0.356$ ) raising $w/c$ by $+0.10$ changes strength by $0.10 \times (-40.905 - 24.440 \times 0.356) = -4.96\ \mathrm{MPa}$, growing even steeper at $90\ \mathrm{days}$ ( $-7.80\ \mathrm{MPa}$ ) because excess mix water leaves permanent capillary voids that cannot hydrate away.
#
# 3. **Question:** Why are weighted centered $R^2 = 0.9705$ and PRESS predicted $R^2 = 0.9694$ so close (`0.0011` gap) on this model?
#    **Answer:** With $p = 7$ parameters across $n = 411$ balanced specimens ( $n / p \approx 59$ ) and maximum whitened leverage $\max \tilde{h}_{ii} = 0.044 \ll 1$, leave-one-out shrinkage $(1 - \tilde{h}_{ii})^{-2}$ inflates in-sample residuals by only $\sim 3.5\%$, signaling negligible overfitting.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Sensitivity audit — converting vs. dropping the four `psi` records:** Instead of dropping the four specimens recorded in $\mathrm{psi}$ (`strength_MPa > 1000`), convert them to $\mathrm{MPa}$ by dividing by $145.038\ \mathrm{psi/MPa}$ ( $n = 415$ specimens), refit the two-pass 6-predictor WLS model, and compute $(\hat{\beta}_{\mathrm{conv}} - \hat{\beta}_{\mathrm{drop}}) / \operatorname{SE}_{\mathrm{drop}}$ across all 7 coefficients plus 28-day prediction intervals via `lm.predict`. Assess whether the cleaning decision alters engineering conclusions here and why provenance still dictates documenting both options.
# 2. **One-year curing extrapolation vs. whitened and unweighted leverage:** Using the 411-specimen WLS model, evaluate the formal prediction and 95% single-specimen prediction interval (`lm.predict(..., weights=1.0 / yhat_new**2)`) at $t = 365\ \mathrm{days}$ for a standard $w/c = 0.50, 360\ \mathrm{kg/m^3}, 20\ \mathrm{mm}$ mix without superplasticizer. Compare its unweighted and whitened leverages against the 411-specimen training maxima, explaining physically and geometrically why the 365-day interval cannot be trusted despite benign leverage.
# 3. **Implement weighted $K$ fold cross-validation on relative MPa error:** Write a self-contained 5-fold weighted cross-validation function `weighted_cv_rel(X, y, k=5, rng=R(0))` that fits two-pass WLS ( $w_i = 1 / \hat{y}_i^2$ ) inside each training fold and scores out-of-fold relative root-mean-squared error $\sqrt{\operatorname{mean}(((y_{\mathrm{test}} - \hat{y}_{\mathrm{test}}) / \hat{y}_{\mathrm{test}})^2)}$ alongside fold-RMSE standard errors. Compare the 6-predictor `log(age) x w/c` model ( $p = 7$ ) against a flexible natural-cubic-spline interaction model `tr.natural_spline(age, [7, 28, 56], boundary=(3, 90))` crossed with $w/c$ ( $p = 13$ ) and apply the 1-SE parsimony principle.
#
# [Worked Solutions](../solutions/19_solutions.ipynb)
