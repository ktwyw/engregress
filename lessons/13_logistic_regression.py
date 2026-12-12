# %% [markdown]
# # 13 · Logistic Regression: Binary Outcomes, Odds Ratios, and Decision Thresholds
#
# When an engineering outcome is binary — a production shift passes or fails quality inspection, a weld cracks under fatigue, or a safety relief valve trips — fitting a linear model directly to the indicator $y_i \in \{0, 1\}$ predicts impossible probabilities outside $[0, 1]$ and violates constant-variance inference because $\operatorname{Var}(Y_i) = \mu_i(1 - \mu_i)$ vanishes near both boundaries. Logistic regression maps the mean probability $\mu_i \in (0, 1)$ onto the real line via the canonical log-odds (logit) link and maximises the exact Bernoulli likelihood by iteratively reweighted least squares (IRLS). This chapter derives Fisher scoring / IRLS, deviance likelihood-ratio tests, odds-ratio intervals, Hosmer–Lemeshow calibration, and tie-exact ROC / Mann–Whitney discrimination, applying them to extrusion shift failures in `defects.csv`.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part III: Regularisation, Robustness, and GLMs
# **Prerequisites:** [Chapter 02](02_multiple_regression.ipynb) (indicator variables and design matrices) and [Chapter 03](03_anova_and_hypothesis_tests.ipynb) (nested model comparisons).
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Formulate** the Bernoulli generalised linear model under logit and probit links, interpreting slope parameters on the log-odds scale and exponentiated slopes $\exp(\beta_j)$ as multiplicative odds ratios.
# 2. **Derive** and implement Newton–Raphson / Fisher-scoring IRLS from scratch in NumPy, verifying working responses, Fisher weights, $(\mathbf{X}^{\top}\mathbf{W}\mathbf{X})^{-1}$ standard errors, and inverse-link confidence bands against `engregress.glm`.
# 3. **Test** nested covariate blocks via deviance likelihood-ratio ( $G^2$ ) and multivariate Wald ( $W$ ) statistics, while diagnosing complete separation where no finite maximum-likelihood estimate exists.
# 4. **Evaluate** probabilistic calibration (Hosmer–Lemeshow deciles) separately from rank discrimination (ROC curve and AUC) and select optimal inspection thresholds from asymmetric error costs.
#
# ### Engineering Context
#
# In polymer film and pipe manufacturing (`defects.csv`, $n = 300$ production shifts), quality assurance flags a shift as failed ( $y_i = 1$ ) whenever surface defects exceed the specification limit of three defects per shift. Plant engineers need both *mechanistic effect sizes* — how barrel temperature, line speed, operator assignment, and night-shift operation alter failure odds — and *calibrated probabilities* that feed directly into cost-optimal inspection rules.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# ### 2.1 Bernoulli Likelihood, Canonical Logit Link, and Odds Ratios
#
# Let $Y_i \mid \mathbf{x}_i \sim \operatorname{Bernoulli}(\mu_i)$ independently for $i = 1, \dots, n$, where $\mu_i = \mathbb{P}(Y_i = 1 \mid \mathbf{x}_i) \in (0, 1)$ and $\operatorname{Var}(Y_i \mid \mathbf{x}_i) = V(\mu_i) = \mu_i(1 - \mu_i)$. A monotonic link function $g : (0, 1) \to \mathbb{R}$ connects $\mu_i$ to the linear predictor $\eta_i = \mathbf{x}_i^{\top}\boldsymbol{\beta}$:
#
# - **Logit (canonical) link:**
#
# $$
# \eta_i = \operatorname{logit}(\mu_i) = \ln\left(\frac{\mu_i}{1 - \mu_i}\right) = \mathbf{x}_i^{\top}\boldsymbol{\beta}, \qquad \mu_i = g^{-1}(\eta_i) = \frac{1}{1 + \exp(-\eta_i)}.
# $$
#
# - **Probit (Gaussian latent-threshold) link:** $\eta_i = \Phi^{-1}(\mu_i) = \mathbf{x}_i^{\top}\boldsymbol{\beta}$, so $\mu_i = \Phi(\eta_i)$.
#
# Under the logit link, $\mu_i / (1 - \mu_i) = \exp(\mathbf{x}_i^{\top}\boldsymbol{\beta})$ is the **odds** of event $Y_i = 1$. Increasing predictor $x_j$ by $\Delta x_j$ while holding all other predictors fixed multiplies the odds by the **odds ratio**:
#
# $$
# \operatorname{OR}_j(\Delta x_j) = \frac{\mu(\mathbf{x} + \Delta x_j \mathbf{e}_j) / \left[1 - \mu(\mathbf{x} + \Delta x_j \mathbf{e}_j)\right]}{\mu(\mathbf{x}) / \left[1 - \mu(\mathbf{x})\right]} = \exp(\beta_j \Delta x_j).
# $$
#
# ### 2.2 IRLS (Fisher Scoring), Deviance, and Inverse-Link Bands
#
# The Bernoulli log-likelihood is
#
# $$
# \ell(\boldsymbol{\beta}) = \sum_{i=1}^n \left[ y_i \ln \mu_i + (1 - y_i)\ln(1 - \mu_i) \right].
# $$
#
# Differentiating with respect to $\boldsymbol{\beta}$ via the chain rule $d\mu_i / d\eta_i = \mu_i'$ gives the score vector $\mathbf{u}(\boldsymbol{\beta}) = \mathbf{X}^{\top}\mathbf{W}\mathbf{D}^{-1}(\mathbf{y} - \boldsymbol{\mu})$ and Fisher information $\mathcal{I}(\boldsymbol{\beta}) = \mathbf{X}^{\top}\mathbf{W}\mathbf{X}$, where $\mathbf{D} = \operatorname{diag}(\mu_i')$ and $\mathbf{W} = \operatorname{diag}(w_i)$ with $w_i = (\mu_i')^2 / V(\mu_i)$. One Fisher-scoring update $\boldsymbol{\beta}^{(m+1)} = \boldsymbol{\beta}^{(m)} + \mathcal{I}(\boldsymbol{\beta}^{(m)})^{-1}\mathbf{u}(\boldsymbol{\beta}^{(m)})$ rearranges into a weighted least-squares solve $\left(\mathbf{X}^{\top}\mathbf{W}\mathbf{X}\right)\boldsymbol{\beta}^{(m+1)} = \mathbf{X}^{\top}\mathbf{W}\mathbf{z}$ on the **working response** $z_i = \eta_i + (y_i - \mu_i)/\mu_i'$ (Nelder and Wedderburn, 1972). For the canonical logit link, $\mu_i' = \mu_i(1 - \mu_i) = V(\mu_i)$, so Fisher scoring and Newton–Raphson coincide identically:
#
# $$
# w_i = \mu_i(1 - \mu_i), \qquad z_i = \eta_i + \frac{y_i - \mu_i}{\mu_i(1 - \mu_i)}, \qquad \widehat{\operatorname{Cov}}(\hat{\boldsymbol{\beta}}) = \left(\mathbf{X}^{\top}\mathbf{W}\mathbf{X}\right)^{-1}.
# $$
#
# At a new covariate vector $\mathbf{x}_0$, linear-predictor uncertainty $\operatorname{SE}(\hat{\eta}_0) = \sqrt{\mathbf{x}_0^{\top}(\mathbf{X}^{\top}\mathbf{W}\mathbf{X})^{-1}\mathbf{x}_0}$ maps monotonically through $g^{-1}$ into an asymmetric $(1 - \alpha)$ probability confidence interval strictly confined to $(0, 1)$:
#
# $$
# \operatorname{CI}_{1-\alpha}\left(\mu(\mathbf{x}_0)\right) = \left[ g^{-1}\left(\hat{\eta}_0 - z_{1-\alpha/2}\operatorname{SE}(\hat{\eta}_0)\right), \ g^{-1}\left(\hat{\eta}_0 + z_{1-\alpha/2}\operatorname{SE}(\hat{\eta}_0)\right) \right].
# $$
#
# Model fit is summarised by the **residual deviance** $D = 2[\ell_{\mathrm{sat}} - \ell(\hat{\boldsymbol{\beta}})]$. For ungrouped binary data $y_i \in \{0, 1\}$, $\ell_{\mathrm{sat}} = 0$ (using $\lim_{u \to 0^+} u\ln u = 0$ ), so $D = -2\ell(\hat{\boldsymbol{\beta}})$ and McFadden's deviance pseudo $R^2$ is $1 - D / D_0$ relative to the intercept-only null deviance $D_0$. Comparing a reduced model ( $p_0$ parameters) nested inside a full model ( $p_1 > p_0$ parameters) yields the asymptotic $\chi_{p_1 - p_0}^2$ **likelihood-ratio** and **Wald** statistics:
#
# $$
# G^2 = D_{\mathrm{reduced}} - D_{\mathrm{full}} = 2\left(\ell_{\mathrm{full}} - \ell_{\mathrm{reduced}}\right), \qquad W = \hat{\boldsymbol{\beta}}_S^{\top}\left[\widehat{\operatorname{Cov}}(\hat{\boldsymbol{\beta}})_{SS}\right]^{-1}\hat{\boldsymbol{\beta}}_S.
# $$
#
# ### 2.3 Calibration (Hosmer–Lemeshow) and Discrimination (ROC / AUC)
#
# - **Calibration** tests whether predicted probabilities match empirical event frequencies: partitioning observations into $G = 10$ quantile bins of $\hat{\mu}_i$ with bin counts $n_g$, observed failures $O_g = \sum_{i \in B_g} y_i$, and expected failures $E_g = \sum_{i \in B_g} \hat{\mu}_i$ gives the **Hosmer–Lemeshow** statistic $H = \sum_{g=1}^G (O_g - E_g)^2 / [E_g(1 - E_g / n_g)] \stackrel{d}{\approx} \chi_{G - 2}^2$.
# - **Discrimination** measures how cleanly $\hat{\mu}_i$ ranks positive cases ( $y_i = 1$, count $n_1$ ) above negative cases ( $y_j = 0$, count $n_0$ ). Sweeping threshold $t \in [0, 1]$ traces the receiver operating characteristic (ROC) curve of true-positive rate $\operatorname{TPR}(t)$ against false-positive rate $\operatorname{FPR}(t)$, whose exact trapezoidal area equals the Mann–Whitney concordance probability:
#
# $$
# \operatorname{AUC} = \frac{1}{n_1 n_0}\sum_{i : y_i = 1}\sum_{j : y_j = 0}\left( \mathbb{I}\{\hat{\mu}_i > \hat{\mu}_j\} + \frac{1}{2}\mathbb{I}\{\hat{\mu}_i = \hat{\mu}_j\} \right).
# $$
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $y_i, \mu_i$ | Binary outcome in $\{0, 1\}$ and failure probability $\mathbb{P}(Y_i = 1 \mid \mathbf{x}_i)$ | Dimensionless |
# | $\eta_i$ | Linear predictor $\mathbf{x}_i^{\top}\boldsymbol{\beta}$ (log-odds for canonical logit link) | Log-odds (dimensionless) |
# | $\exp(\beta_j)$ | Multiplicative odds ratio per unit increase in $x_j$ | Dimensionless ratio |
# | $w_i, z_i$ | IRLS Fisher weight $\mu_i(1 - \mu_i)$ and working response $\eta_i + (y_i - \mu_i)/w_i$ | Dimensionless |
# | $D, D_0$ | Residual deviance $-2\ell(\hat{\boldsymbol{\beta}})$ and intercept-only null deviance | Log-likelihood $\chi^2$ units |
# | $G^2, W$ | Nested likelihood-ratio and multivariate Wald test statistics | $\chi_q^2$ units |
# | $\operatorname{AUC}$ | Area under the tie-exact ROC curve (Mann–Whitney concordance) | Probability in $[0, 1]$ |

# %%
from engregress import datasets, glm
from engregress import linear as lm
from engregress import special as sf

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before invoking `engregress.glm`, we implement canonical logistic IRLS from scratch in pure NumPy on the 300 production shifts in `defects.csv` (`temp_C - 200`, `speed - 60`, treatment-coded `operator B` and `operator C` relative to `operator A`, and `night`), computing $\hat{\boldsymbol{\beta}}$, $(\mathbf{X}^{\top}\mathbf{W}\mathbf{X})^{-1}$ standard errors, residual deviance, and inverse-link probability confidence bands.

# %%
dfc = pd.read_csv(datasets.path("defects.csv"), comment="#")
D_op, op_levels = lm.dummies(dfc["operator"])
X_def = lm.design(dfc["temp_C"].to_numpy(float) - 200.0, dfc["speed"].to_numpy(float) - 60.0, D_op, dfc["night"].to_numpy(float))
names_def = ["const", "temp - 200", "speed - 60"] + [f"operator {lv}" for lv in op_levels] + ["night"]
y_fail = dfc["fail"].to_numpy(float)


def logistic_irls_np(X: np.ndarray, y: np.ndarray, tol: float = 1e-11) -> dict:
    """From-scratch canonical logit IRLS in pure NumPy."""
    mu = np.clip((y + 0.5) / 2.0, 0.05, 0.95)
    eta = np.log(mu) - np.log1p(-mu)
    b = np.zeros(X.shape[1])
    for it in range(50):
        mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
        w = mu * (1.0 - mu)
        z = eta + (y - mu) / w
        b = lm.wls(X, z, w)["coef"]
        eta_new = X @ b
        if float(np.max(np.abs(eta_new - eta))) < tol * (1.0 + float(np.max(np.abs(eta)))):
            eta = eta_new
            break
        eta = eta_new
    mu = 1.0 / (1.0 + np.exp(-eta))
    w = mu * (1.0 - mu)
    Xw = np.sqrt(w)[:, None] * X
    vcov = lm.solve_ls(Xw, np.zeros(len(y)))["XtX_inv"]
    se = np.sqrt(np.diag(vcov))
    dev = -2.0 * float(np.sum(np.where(y > 0.0, y * np.log(mu), 0.0) + np.where(y < 1.0, (1.0 - y) * np.log1p(-mu), 0.0)))
    return {"coef": b, "se": se, "vcov": vcov, "fitted": mu, "deviance": dev, "iterations": it + 1}


man_log = logistic_irls_np(X_def, y_fail)
ref_log = glm.fit(X_def, y_fail, "binomial", names=names_def)

# Verify inverse-link confidence band at a test point (210 C, 70 m/min, operator A, night shift)
x0_test = np.array([[1.0, 10.0, 10.0, 0.0, 0.0, 1.0]])
eta0 = float((x0_test @ man_log["coef"])[0])
se_eta0 = float(np.sqrt((x0_test @ man_log["vcov"] @ x0_test.T)[0, 0]))
z975 = float(sf.norm_ppf(0.975))
ci_man_p0 = 1.0 / (1.0 + np.exp(-np.array([eta0 - z975 * se_eta0, eta0 + z975 * se_eta0])))
pred_ref0 = glm.predict(ref_log, x0_test)

err_b = float(np.max(np.abs(man_log["coef"] - ref_log["coef"])))
err_se = float(np.max(np.abs(man_log["se"] - ref_log["se"])))
err_dev = abs(man_log["deviance"] - ref_log["deviance"])
err_ci0 = float(np.max(np.abs(ci_man_p0 - pred_ref0["ci"][0])))

assert err_b < 1e-11, f"IRLS logistic coef mismatch: {err_b}"
assert err_se < 1e-11, f"IRLS logistic SE mismatch: {err_se}"
assert err_dev < 1e-10, f"IRLS deviance mismatch: {err_dev}"
assert err_ci0 < 1e-12, f"Inverse-link CI mismatch: {err_ci0}"

print(f"Converged in {man_log['iterations']} IRLS steps; max |d_coef| = {err_b:.2e}, max |d_SE| = {err_se:.2e}, |d_dev| = {err_dev:.2e}")
print(f"Test shift (210 C, 70 m/min, op A, night): P(fail) = { float(pred_ref0['mean'][0]):.4f}, 95% CI = [{ci_man_p0[0]:.4f}, {ci_man_p0[1]:.4f}]")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Complete and quasi-complete separation:** If a hyperplane $\mathbf{x}_i^{\top}\boldsymbol{\alpha} = 0$ separates all $y_i = 1$ from all $y_i = 0$, the log-likelihood increases monotonically as $\lVert \boldsymbol{\beta} \rVert \to \infty$ so no finite MLE exists. In IRLS, $\mu_i \to 0$ or $1$ drives $w_i = \mu_i(1 - \mu_i) \to 0$ and $(\mathbf{X}^{\top}\mathbf{W}\mathbf{X})^{-1} \to \infty$, producing absurd Wald standard errors ( $> 10^5$ ) alongside paradoxically non-significant Wald $z$ scores (Hauck–Donner effect). Always check iteration counts, gigantic SEs, and likelihood-ratio tests rather than trusting Wald $p$ values under near-separation.
# 2. **Why linear probability OLS fails at the tails:** Fitting `lm.fit(X_def, y_fail)` directly predicts negative failure probabilities down to $-0.11$ on cool, slow day shifts, and its homoscedastic covariance ignores $\operatorname{Var}(Y_i) = \mu_i(1 - \mu_i)$.
# 3. **Probability thresholds are economic decisions, not $0.50$ defaults:** Classifying $\hat{\mu}_i \ge 0.50$ implicitly equates the cost of a missed defective batch ( $c_{\mathrm{FN}}$ ) with the cost of an extra quality inspection ( $c_{\mathrm{FP}}$ ). Minimising expected loss selects the Bayes threshold $t^{\ast} = c_{\mathrm{FP}} / (c_{\mathrm{FP}} + c_{\mathrm{FN}})$ (Exercise 2).

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### 4.1 Odds Ratios, Deviance / Wald Hypothesis Tests, and Separation Diagnosis
#
# We tabulate the full logistic fit on `defects.csv` using `glm.ratios`, compare the joint likelihood-ratio (`glm.lr_test`) and Wald (`glm.wald_test`) tests for the shift-staffing block (`operator B`, `operator C`, `night`) and for a quadratic line-speed term, and contrast well-posed estimation against a synthetic completely separated dataset.

# %%
or_info = glm.ratios(ref_log)
coef_rows = [
    (nm, b, se, z_v, p_v, or_v, ci_or[0], ci_or[1])
    for nm, b, se, z_v, p_v, or_v, ci_or in zip(
        names_def, ref_log["coef"], ref_log["se"], ref_log["z"], ref_log["p"], or_info["ratio"], or_info["ci"]
    )
]
table(coef_rows, ["Term", "Log-odds b", "SE", "Wald z", "p-value", "Odds ratio", "OR 95% lo", "OR 95% hi"], fmt="%.3f")

ols_lpm = lm.fit(X_def, y_fail)
print(
    f"\nDeviance = {ref_log['deviance']:.2f} on {ref_log['df_resid']} df (null = {ref_log['null_deviance']:.2f}, "
    f"McFadden pseudo-R2 = {ref_log['pseudo_r2']:.3f}, AIC = {ref_log['aic']:.2f})"
)
print(f"Linear probability OLS range on same shifts: [{ols_lpm['fitted'].min():.3f}, {ols_lpm['fitted'].max():.3f}] (leaks below 0)")

# Nested LR vs Wald test for staffing block (operator B, operator C, night) and quadratic speed^2
fit_proc_only = glm.fit(X_def[:, [0, 1, 2]], y_fail, "binomial")
lr_staff = glm.lr_test(fit_proc_only, ref_log)
wald_staff = glm.wald_test(ref_log, [3, 4, 5])

X_quad = np.column_stack([X_def, (dfc["speed"].to_numpy(float) - 60.0) ** 2])
lr_quad = glm.lr_test(ref_log, glm.fit(X_quad, y_fail, "binomial"))

print(f"Joint test of (operator, night): LR = {lr_staff['LR']:.3f} (p = {lr_staff['p']:.4f}) vs. Wald W = {wald_staff['W']:.3f} (p = {wald_staff['p']:.4f}) on 3 df")
print(f"Quadratic (speed - 60)^2 check : LR = {lr_quad['LR']:.3f} on 1 df (p = {lr_quad['p']:.4f})")

# Complete separation diagnostic
y_sep = np.r_[np.zeros(20), np.ones(20)]
X_sep = lm.design(np.r_[np.arange(20.0), 25.0 + np.arange(20.0)])
fit_sep = glm.fit(X_sep, y_sep, "binomial", max_iter=30)
print(f"Complete separation diagnostic (30 steps): slope = {fit_sep['coef'][1]:.1f}, exploded SE = {fit_sep['se'][1]:.0f}, deviance = {fit_sep['deviance']:.2e}")

assert ols_lpm["fitted"].min() < -0.05, "Linear probability model should leak below zero on defects.csv"
assert lr_staff["p"] < 0.05 and wald_staff["p"] < 0.05, "Joint staffing block (driven by night shift) should be significant at 5%"
assert fit_sep["se"][1] > 1e4 and fit_sep["deviance"] < 1e-6, "Complete separation must exhibit near-zero deviance and huge Wald SE"

# %% [markdown]
# ### 4.2 Calibration, ROC Discrimination, and Operating Thresholds
#
# Finally, we assess model calibration across 10 probability deciles (`glm.hosmer_lemeshow`), compute the tie-exact ROC curve and Mann–Whitney AUC (`glm.roc`), and compare sensitivity, specificity, precision, and accuracy across decision thresholds $t \in \{0.15, 0.30, 0.50\}$ (`glm.confusion`).

# %%
hl_res = glm.hosmer_lemeshow(y_fail, ref_log["fitted"], groups=10)
roc_res = glm.roc(y_fail, ref_log["fitted"])

thr_rows = []
for thr in (0.15, 0.30, 0.50):
    cm = glm.confusion(y_fail, ref_log["fitted"], threshold=thr)
    thr_rows.append((thr, cm["tp"], cm["fp"], cm["fn"], cm["tn"], cm["sensitivity"], cm["specificity"], cm["accuracy"]))

print(f"Hosmer-Lemeshow goodness-of-fit: H = {hl_res['H']:.3f} on {hl_res['df']} df (p = {hl_res['p']:.3f})")
print(f"Tie-exact ROC AUC = {roc_res['auc']:.4f}\n")
table(thr_rows, ["Threshold t", "TP", "FP", "FN", "TN", "Sensitivity", "Specificity", "Accuracy"], fmt="%.3f")

assert hl_res["p"] > 0.10, f"Logistic model should show adequate calibration (HL p > 0.10), got {hl_res['p']:.3f}"
assert 0.65 < roc_res["auc"] < 0.85, f"Expected ROC AUC in (0.65, 0.85), got {roc_res['auc']:.4f}"

# %%
# Figure 1: Sigmoid probability curves with inverse-link confidence bands vs leaky LPM
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

t_grid = np.linspace(180.0, 220.0, 120)
X_day_t = lm.design(t_grid - 200.0, np.zeros_like(t_grid), np.zeros_like(t_grid), np.zeros_like(t_grid), np.zeros_like(t_grid))
X_nit_t = lm.design(t_grid - 200.0, np.zeros_like(t_grid), np.zeros_like(t_grid), np.zeros_like(t_grid), np.ones_like(t_grid))
p_day = glm.predict(ref_log, X_day_t)
p_nit = glm.predict(ref_log, X_nit_t)
lpm_day = X_day_t @ ols_lpm["coef"]

ax1.axhline(0.0, ls=":", color="#666666", lw=0.8)
ax1.fill_between(t_grid, p_day["ci"][:, 0], p_day["ci"][:, 1], color=COLORS["ice"], alpha=0.95)
ax1.plot(t_grid, p_day["mean"], "-", color=COLORS["cobalt"], lw=1.7, label="Logit: Day shift (95% CI)")
ax1.fill_between(t_grid, p_nit["ci"][:, 0], p_nit["ci"][:, 1], color=COLORS["peach"], alpha=0.85)
ax1.plot(t_grid, p_nit["mean"], "-", color=COLORS["crimson"], lw=1.7, label="Logit: Night shift (95% CI)")
ax1.plot(t_grid, lpm_day, "--", color="#444444", lw=1.2, label="OLS linear prob. (Day)")
ax1.set_xlabel(r"Barrel temperature $T$ ($^\circ\mathrm{C}$)")
ax1.set_ylabel(r"Failure probability $P(\mathrm{fail})$ (-)")
ax1.set_xlim(180.0, 220.0)
ax1.set_ylim(-0.14, 0.80)
ax1.legend(loc="upper left", fontsize=7.2)
panel_label(ax1, "(a)", x=0.86, y=0.16)

sp_grid = np.linspace(40.0, 80.0, 120)
for temp_val, col, ls_v in ((185.0, COLORS["cerulean"], "--"), (200.0, COLORS["cobalt"], "-"), (215.0, COLORS["carmine"], "-.")):
    Xg_sp = lm.design(np.full_like(sp_grid, temp_val - 200.0), sp_grid - 60.0, np.zeros_like(sp_grid), np.zeros_like(sp_grid), np.zeros_like(sp_grid))
    pg_sp = glm.predict(ref_log, Xg_sp)
    ax2.plot(sp_grid, pg_sp["mean"], ls=ls_v, color=col, lw=1.7, label=rf"$T = {temp_val:.0f}\ ^\circ\mathrm{{C}}$ (Day, Op A)")

ax2.set_xlabel(r"Line speed $v$ ($\mathrm{m\ min^{-1}}$)")
ax2.set_ylabel(r"Failure probability $P(\mathrm{fail})$ (-)")
ax2.set_xlim(40.0, 80.0)
ax2.set_ylim(0.0, 0.62)
ax2.legend(loc="upper left", fontsize=7.5)
panel_label(ax2, "(b)", x=0.86, y=0.16)

show_figure(fig, "ch13_probability_curves_and_bands")

# %%
# Figure 2: Hosmer-Lemeshow calibration deciles and tie-exact ROC curve
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

dec_idx = np.arange(1, len(hl_res["observed"]) + 1)
ax1.bar(dec_idx - 0.17, hl_res["observed"], width=0.34, color=COLORS["ice"], edgecolor=COLORS["cobalt"], linewidth=0.8, label="Observed failures")
ax1.bar(dec_idx + 0.17, hl_res["expected"], width=0.34, color=COLORS["peach"], edgecolor=COLORS["crimson"], linewidth=0.8, label="Expected failures")
ax1.set_xticks(dec_idx)
ax1.set_xlabel("Fitted probability decile (-)")
ax1.set_ylabel("Failed shifts per bin (count)")
ax1.legend(loc="upper left", fontsize=7.5)
ax1.text(0.05, 0.72, f"HL $H = {hl_res['H']:.2f}$\n$p = {hl_res['p']:.2f}$ ({hl_res['df']} df)", transform=ax1.transAxes, fontsize=8.0, color="#333333")
panel_label(ax1, "(a)", x=0.05, y=0.55)

ax2.plot([0.0, 1.0], [0.0, 1.0], ":", color="#666666", lw=1.0, label="Random (AUC = 0.500)")
ax2.fill_between(roc_res["fpr"], 0.0, roc_res["tpr"], color=COLORS["ice"], alpha=0.55)
ax2.plot(roc_res["fpr"], roc_res["tpr"], "-", color=COLORS["cobalt"], lw=1.8, label=f"Logit ROC (AUC = {roc_res['auc']:.3f})")
for thr_m, m_sym, m_col in ((0.15, "o", COLORS["cerulean"]), (0.30, "s", COLORS["coral"]), (0.50, "D", COLORS["crimson"])):
    cm_m = glm.confusion(y_fail, ref_log["fitted"], threshold=thr_m)
    fpr_m = 1.0 - cm_m["specificity"]
    tpr_m = cm_m["sensitivity"]
    ax2.plot(fpr_m, tpr_m, marker=m_sym, color=m_col, ms=5.5, zorder=4, label=f"$t = {thr_m:.2f}$")

ax2.set_xlabel("False-positive rate $1 - \\mathrm{Specificity}$ (-)")
ax2.set_ylabel("True-positive rate (Sensitivity) (-)")
ax2.set_xlim(-0.02, 1.02)
ax2.set_ylim(-0.02, 1.03)
ax2.legend(loc="lower right", fontsize=7.2)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "ch13_calibration_and_roc")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Inverse-link probability bands vs. linear probability leakage (`defects.csv`):** At line speed $60\text{ m min}^{-1}$ under operator A, a $+10\ ^\circ\text{C}$ temperature rise multiplies failure odds by $\exp(0.556) = 1.74$ ( $+74\%$ ), while operating at night multiplies failure odds by $\exp(0.799) = 2.22$ (shifting the crimson curve above the cobalt day-shift curve). Notice how the shaded inverse-link bands narrow naturally as $\hat{\mu} \to 0$ and remain strictly positive, whereas the dashed gray OLS linear probability line ignores the $(0, 1)$ floor (reaching $-0.110$ on cool, slow $40\text{ m min}^{-1}$ day shifts).
# - **Figure 1(b) — Non-additive probability response from an additive log-odds model:** Although the model contains no `temp * speed` interaction on the logit scale, mapping through $g^{-1}(\eta)$ makes the steepness $d\mu / dv = \beta_{\mathrm{speed}}\mu(1 - \mu)$ larger at $215\ ^\circ\text{C}$ (where $\mu$ sits near the steep midpoint of the sigmoid) than at $185\ ^\circ\text{C}$.
# - **Figure 2(a)–(b) — Calibration and rank discrimination:** Across all ten risk deciles in panel `(a)`, observed and expected failure counts track closely ( $H = 5.46$, $p = 0.71$ on $8$ df). In panel `(b)`, the ROC curve encloses $\operatorname{AUC} = 0.722$, and moving the operating threshold from $t = 0.50$ (crimson diamond, sensitivity $0.09$ ) down to $t = 0.15$ (cerulean circle, sensitivity $0.87$ ) trades false alarms for high defect-shift capture.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Log-odds linearity induces multiplicative odds:** Each slope $\beta_j$ represents an additive log-odds shift and $\exp(\beta_j)$ an odds ratio, while $g^{-1}(\eta) = (1 + e^{-\eta})^{-1}$ guarantees $\mu_i \in (0, 1)$ and exact Bernoulli variance weighting $w_i = \mu_i(1 - \mu_i)$.
# - **Deviance generalises RSS:** Nested model comparisons use $G^2 = D_{\mathrm{reduced}} - D_{\mathrm{full}} \sim \chi_q^2$, which remains reliable even near separation where Wald standard errors blow up.
# - **Calibration and discrimination are orthogonal:** Adding a constant offset to $\hat{\eta}$ ruins calibration without changing ROC/AUC at all, whereas a perfectly calibrated intercept-only model has $\operatorname{AUC} = 0.50$.
#
# ### Self-Check Questions
#
# 1. **Question:** Why are the 95% confidence bands in Figure 1(a) asymmetric around $\hat{\mu}(T)$ near $\hat{\mu} \approx 0.08$?
#    **Answer:** Because `glm.predict` forms a symmetric Wald interval $\hat{\eta}_0 \pm 1.96\operatorname{SE}(\hat{\eta}_0)$ on the unbounded log-odds scale, where the sampling distribution is most nearly Gaussian, and then maps both endpoints through the convex lower tail of the logistic curve $g^{-1}(\eta)$, compressing the lower side toward $0$ and stretching the upper side toward $0.5$.
#
# 2. **Question:** Why does complete separation prevent a finite logistic maximum-likelihood estimate, whereas OLS on the same $(X, y)$ still returns finite coefficients?
#    **Answer:** When a linear boundary $\mathbf{x}_i^{\top}\boldsymbol{\alpha} = 0$ puts all $y_i = 1$ on $\mathbf{x}_i^{\top}\boldsymbol{\alpha} > 0$ and all $y_i = 0$ on $\mathbf{x}_i^{\top}\boldsymbol{\alpha} < 0$, scaling $k\boldsymbol{\alpha}$ with $k \to \infty$ sends $\mu_i \to y_i$ for every observation and $\ell(k\boldsymbol{\alpha}) \to 0$ without ever attaining a finite stationary point; quadratic loss in OLS penalises predictions overshooting $0$ and $1$.
#
# 3. **Question:** If night shift has $\hat{\beta}_{\mathrm{night}} = 0.799$ ( $\operatorname{OR} = 2.22$ ), does that mean a night shift is $2.22$ times as likely to fail as an otherwise identical day shift?
#    **Answer:** Only when baseline failure probability $\mu$ is very small ( $\mu \ll 0.1$, where odds $\mu/(1-\mu) \approx \mu$ ). At moderate probabilities, odds ratios exaggerate relative risk: for instance, doubling odds from $0.25$ ( $\mu = 0.20$ ) to $0.556$ ( $\mu = 0.357$ ) increases failure *probability* by a factor of $1.79$, not $2.22$.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Logit vs. probit links on `defects.csv`:** Fit the `defects.csv` binary failure model using both canonical logit (`link="logit"`) and probit (`link="probit"`) links via `glm.fit`. Compare their log-likelihoods, slope ratios $\hat{\beta}_{j,\mathrm{logit}} / \hat{\beta}_{j,\mathrm{probit}}$ against the theoretical standard-deviation scaling $\pi / \sqrt{3} \approx 1.814$ (or central-slope ratio $\sqrt{2\pi}/4 \cdot 4 = \sqrt{2\pi} \approx 1.60\text{–}1.81$ ), and report where their predicted probabilities $\lvert \hat{\mu}_{\mathrm{logit}} - \hat{\mu}_{\mathrm{probit}} \rvert$ differ most.
# 2. **Cost-optimal decision threshold selection:** Suppose an undetected failed production shift (`FN`) costs $c_{\mathrm{FN}} = 10$ cost units in customer scrap, whereas an unnecessary full batch inspection (`FP`) costs $c_{\mathrm{FP}} = 1$ unit. Evaluate total empirical cost $10 \mathrm{FN}(t) + 1 \mathrm{FP}(t)$ across a fine threshold grid $t \in [0.03, 0.65]$ using the fitted logistic probabilities on `defects.csv`, report sensitivity and specificity at the empirical optimum, and compare $t_{\mathrm{emp}}^{\ast}$ against the Bayes decision boundary $t_{\mathrm{Bayes}}^{\ast} = c_{\mathrm{FP}} / (c_{\mathrm{FP}} + c_{\mathrm{FN}}) = 1/11 \approx 0.0909$.
# 3. **Implement Mann–Whitney concordance AUC and trapezoidal ROC area from scratch:** Write pure-NumPy functions computing (a) pairwise concordance $\frac{1}{n_1 n_0}\sum_{y_i=1}\sum_{y_j=0}(\mathbb{I}\{s_i > s_j\} + \frac{1}{2}\mathbb{I}\{s_i = s_j\})$ and (b) trapezoidal integration over tie-grouped `(FPR, TPR)` vertices, verifying exact float64 agreement with `glm.roc` on both continuous `defects.csv` scores and a discrete tied-score vector.
#
# [Worked Solutions](../solutions/13_solutions.ipynb)
