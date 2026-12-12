# %% [markdown]
# # 14 · Count Regression: Poisson, Overdispersion, and the Negative Binomial
#
# Surface defects per shift, equipment trips per month, and particle counts per optical field are non-negative integers whose variance grows with their mean and whose expected totals scale with exposure (units manufactured, operating hours, or scanned area). Poisson regression models the log defect rate per unit exposure linearly in the predictors via a fixed-coefficient log-exposure offset; when unmodelled batch-to-batch heterogeneity inflates variance above the Poisson mean ( $\operatorname{Var}(Y_i) > \mu_i$ ), naive Poisson standard errors understate uncertainty. This chapter derives log-link Poisson IRLS with offsets, diagnoses overdispersion via Pearson $\chi^2$, compares moment-based quasi-Poisson scaling against maximum-likelihood Negative Binomial (NB2) modelling on `defects.csv`, and synthesises the unified exponential-dispersion GLM framework.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part III: Regularisation, Robustness, and GLMs
# **Prerequisites:** [Chapter 13](13_logistic_regression.ipynb) (generalised linear models, IRLS, and deviance tests).
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Formulate** log-link count regression with an exposure offset $\ln(u_i)$, interpreting exponentiated slopes $\exp(\beta_j)$ as multiplicative rate ratios per unit produced.
# 2. **Implement** offset-adjusted Poisson IRLS, zero-safe Poisson deviance, Pearson dispersion $\hat{\phi}$, and quasi-Poisson standard errors from scratch in NumPy and verify exact agreement against `engregress.glm`.
# 3. **Diagnose** overdispersion via Pearson residuals, empirical count histograms, and boundary-corrected likelihood-ratio tests between Poisson ( $\theta \to \infty$ ) and NB2 ( $\operatorname{Var}(Y_i) = \mu_i + \mu_i^2 / \theta$ ).
# 4. **Select** the appropriate GLM family and link from physical response support and variance structure while avoiding mathematically invalid AIC comparisons across discrete and continuous probability measures.
#
# ### Engineering Context
#
# Across the 300 manufacturing shifts in `defects.csv`, production volume varies twofold from $u_i = 800$ to $1600$ extruded units per shift. Comparing raw defect counts without accounting for $u_i$ confounds defect rate with throughput, while unmeasured resin-lot and ambient fluctuations induce extra-Poisson clumping that must be quantified before certifying process improvements.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# ### 2.1 Poisson Rate Regression and Exposure Offsets
#
# Suppose shift $i$ inspects $u_i > 0$ manufactured units (known exposure) and records count $Y_i \in \{0, 1, 2, \dots\}$ with expected defect rate $\lambda_i = \mu_i / u_i$ defects per unit. Modelling the log rate linearly as $\ln(\mu_i / u_i) = \mathbf{x}_i^{\top}\boldsymbol{\beta}$ yields a log-link GLM for the expected count $\mu_i = \mathbb{E}[Y_i \mid \mathbf{x}_i, u_i]$ containing an **offset** $o_i = \ln(u_i)$ whose regression coefficient is fixed identically at $1$:
#
# $$
# \eta_i = \ln(\mu_i) = \ln(u_i) + \mathbf{x}_i^{\top}\boldsymbol{\beta}, \qquad \mu_i = u_i \exp\left(\mathbf{x}_i^{\top}\boldsymbol{\beta}\right).
# $$
#
# Increasing $x_j$ by $\Delta x_j$ at fixed covariates multiplies the expected defect rate $\mu_i / u_i$ by the **rate ratio** $\operatorname{RR}_j(\Delta x_j) = \exp(\beta_j \Delta x_j)$. Under the homogeneous Poisson process $Y_i \sim \operatorname{Poisson}(\mu_i)$, the probability mass function and log-likelihood (writing $\Gamma(y_i + 1)$ for the integer factorial) are
#
# $$
# \mathbb{P}(Y_i = y_i \mid \mu_i) = \frac{\mu_i^{y_i} \exp(-\mu_i)}{\Gamma(y_i + 1)}, \qquad \ell_{\mathrm{Pois}}(\boldsymbol{\beta}) = \sum_{i=1}^n \left[ y_i \ln(\mu_i) - \mu_i - \ln\Gamma(y_i + 1) \right].
# $$
#
# Because $d\mu_i / d\eta_i = \mu_i$ and $V_{\mathrm{Pois}}(\mu_i) = \mu_i$, canonical IRLS uses Fisher weights and offset-subtracted working responses:
#
# $$
# w_i = \frac{(\mu_i')^2}{V(\mu_i)} = \mu_i, \qquad z_i = (\eta_i - o_i) + \frac{y_i - \mu_i}{\mu_i}, \qquad \widehat{\operatorname{Cov}}_{\mathrm{Pois}}(\hat{\boldsymbol{\beta}}) = \left(\mathbf{X}^{\top}\mathbf{W}\mathbf{X}\right)^{-1}.
# $$
#
# Residual goodness of fit is measured by the **Poisson deviance** (evaluating $y_i \ln(y_i / \hat{\mu}_i) = 0$ at $y_i = 0$ ) and the **Pearson $\chi^2$ statistic**:
#
# $$
# D_{\mathrm{Pois}}(\mathbf{y}, \hat{\boldsymbol{\mu}}) = 2\sum_{i=1}^n \left[ y_i \ln\left(\frac{y_i}{\hat{\mu}_i}\right) - (y_i - \hat{\mu}_i) \right], \qquad \chi_{\mathrm{P}}^2 = \sum_{i=1}^n \frac{(y_i - \hat{\mu}_i)^2}{\hat{\mu}_i}, \qquad \hat{\phi} = \frac{\chi_{\mathrm{P}}^2}{n - p}.
# $$
#
# ### 2.2 Overdispersion: Quasi-Poisson vs. Negative Binomial (NB2)
#
# A strict Poisson process forces equidispersion $\operatorname{Var}(Y_i) = \mu_i$ ( $\phi = 1$ ). When each shift experiences an unobserved multiplicative frailty $\nu_i \sim \operatorname{Gamma}(\theta, \theta)$ with $\mathbb{E}[\nu_i] = 1$ and $\operatorname{Var}(\nu_i) = 1/\theta$ such that $Y_i \mid \nu_i \sim \operatorname{Poisson}(\nu_i \mu_i)$, integrating out $\nu_i$ yields the **Negative Binomial (NB2)** distribution (McCullagh and Nelder, 1989; Hilbe, 2011):
#
# $$
# \mathbb{P}(Y_i = y_i \mid \mu_i, \theta) = \frac{\Gamma(y_i + \theta)}{\Gamma(\theta)\Gamma(y_i + 1)}\left(\frac{\theta}{\theta + \mu_i}\right)^{\theta}\left(\frac{\mu_i}{\theta + \mu_i}\right)^{y_i}, \qquad \operatorname{Var}(Y_i) = V_{\mathrm{NB}}(\mu_i; \theta) = \mu_i + \frac{\mu_i^2}{\theta}.
# $$
#
# Two distinct remedies repair Poisson overdispersion ( $\hat{\phi} > 1$ ):
#
# 1. **Quasi-Poisson (`glm.dispersion_test`):** Retains the Poisson score equations $\mathbf{X}^{\top}(\mathbf{y} - \boldsymbol{\mu}) = \mathbf{0}$ (assuming $\operatorname{Var}(Y_i) = \phi \mu_i$ ) and inflates standard errors by $\sqrt{\hat{\phi}}$: $\operatorname{SE}_{\mathrm{quasi}}(\hat{\beta}_j) = \sqrt{\hat{\phi}}\operatorname{SE}_{\mathrm{Pois}}(\hat{\beta}_j)$, leaving point estimates unchanged without specifying a full probability mass function (so no true AIC exists).
# 2. **Maximum-likelihood NB2 (`glm.fit(..., "negbin")`):** Re-weights IRLS by $w_i = \mu_i^2 / (\mu_i + \mu_i^2 / \theta) = \mu_i / (1 + \mu_i / \theta)$ and alternates WLS updates for $\boldsymbol{\beta}$ with safeguarded digamma/trigamma Newton updates for $\ln(\theta)$. Testing $H_0 : 1/\theta = 0$ (Poisson limit $\theta \to \infty$ ) against $H_1 : 1/\theta > 0$ lies on the boundary of the parameter space, so the likelihood-ratio statistic $G^2 = 2(\ell_{\mathrm{NB}} - \ell_{\mathrm{Pois}})$ has an asymptotic $0.5\chi_0^2 + 0.5\chi_1^2$ null distribution (Self and Liang, 1987), halving the standard $\chi_1^2$ upper-tail $p$ value.
#
# ### 2.3 Unified Exponential-Dispersion GLM Summary
#
# Every family in `engregress.glm` shares the IRLS loop $z_i = (\eta_i - o_i) + (y_i - \mu_i)/\mu_i'$ and $w_i = (\mu_i')^2 / V(\mu_i)$:
#
# | GLM Family | Physical Support | Canonical / Default Link $g(\mu)$ | Variance Function $V(\mu)$ | Dispersion / Shape |
# | :--- | :--- | :--- | :--- | :--- |
# | `gaussian` | Continuous $\mathbb{R}$ | Identity $\mu$ | $1$ | $\hat{\sigma}^2 = \operatorname{RSS}/(n - p)$ |
# | `binomial` | Binary $\{0, 1\}$ or proportion | Logit $\ln[\mu/(1 - \mu)]$ | $\mu(1 - \mu)$ | Fixed $\phi = 1$ |
# | `poisson` | Integer count $\{0, 1, 2, \dots\}$ | Log $\ln(\mu)$ | $\mu$ | Fixed $\phi = 1$ |
# | `negbin` | Overdispersed count $\{0, 1, \dots\}$ | Log $\ln(\mu)$ | $\mu + \mu^2 / \theta$ | ML shape $\hat{\theta} > 0$ |
# | `gamma` | Strictly positive continuous $(0, \infty)$ | Log $\ln(\mu)$ (in `engregress`) | $\mu^2$ | $\hat{\phi} = \chi_{\mathrm{P}}^2 / (n - p)$ |
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $y_i, u_i$ | Defect count per shift and manufactured exposure volume | Integer count, units/shift |
# | $o_i = \ln(u_i)$ | Fixed-coefficient log-exposure offset | Log-units |
# | $\mu_i, \mu_i / u_i$ | Expected shift count and expected defect rate per unit | Count, defects/unit |
# | $\exp(\beta_j)$ | Multiplicative rate ratio per unit increase in $x_j$ | Dimensionless ratio |
# | $\hat{\phi}$ | Pearson dispersion $\chi_{\mathrm{P}}^2 / (n - p)$ | Dimensionless ( $\approx 1$ for true Poisson) |
# | $\theta$ | NB2 inverse-overdispersion shape ( $\theta \to \infty$ recovers Poisson) | Dimensionless |

# %%
from engregress import datasets, glm
from engregress import linear as lm
from engregress import special as sf

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `engregress.glm`, we implement offset-adjusted Poisson IRLS, zero-safe deviance, Pearson dispersion $\hat{\phi}$, and quasi-Poisson standard errors from scratch in pure NumPy on `defects.csv` (`y = defects`, `offset = ln(units)`). Notice how replacing zero counts with a positive placeholder inside `np.log` before masking with `np.where(y > 0, ..., 0.0)` eliminates `0 * log(0)` floating-point warnings completely.

# %%
dfc = pd.read_csv(datasets.path("defects.csv"), comment="#")
D_op, op_levels = lm.dummies(dfc["operator"])
X_cnt = lm.design(dfc["temp_C"].to_numpy(float) - 200.0, dfc["speed"].to_numpy(float) - 60.0, D_op, dfc["night"].to_numpy(float))
names_cnt = ["const", "temp - 200", "speed - 60"] + [f"operator {lv}" for lv in op_levels] + ["night"]
y_cnt = dfc["defects"].to_numpy(float)
units_arr = dfc["units"].to_numpy(float)
off_lu = np.log(units_arr)


def poisson_offset_irls_np(X: np.ndarray, y: np.ndarray, offset: np.ndarray, tol: float = 1e-11) -> dict:
    """From-scratch log-link Poisson IRLS with exposure offset and zero-safe deviance."""
    n, p = X.shape
    mu = np.maximum(y, 0.0) + 0.1
    eta = np.log(mu) - offset
    b = np.zeros(p)
    for it in range(50):
        mu = np.exp(np.clip(eta + offset, -30.0, 30.0))
        w = mu
        z = eta + (y - mu) / mu
        b = lm.wls(X, z, w)["coef"]
        eta_new = X @ b
        if float(np.max(np.abs(eta_new - eta))) < tol * (1.0 + float(np.max(np.abs(eta)))):
            eta = eta_new
            break
        eta = eta_new
    mu = np.exp(eta + offset)
    Xw = np.sqrt(mu)[:, None] * X
    vcov = lm.solve_ls(Xw, np.zeros(n))["XtX_inv"]
    se = np.sqrt(np.diag(vcov))

    # Zero-safe Poisson deviance: guard log argument at y == 0 so np.log never sees 0.0
    y_safe = np.where(y > 0.0, y, 1.0)
    mu_safe = np.maximum(mu, 1e-300)
    dev_terms = 2.0 * (np.where(y > 0.0, y * np.log(y_safe / mu_safe), 0.0) - (y - mu))
    deviance = float(np.sum(dev_terms))
    pearson = float(np.sum((y - mu) ** 2 / mu_safe))
    phi = pearson / (n - p)
    return {
        "coef": b,
        "se": se,
        "quasi_se": se * math.sqrt(phi),
        "fitted": mu,
        "deviance": deviance,
        "pearson_chi2": pearson,
        "dispersion": phi,
        "iterations": it + 1,
    }


man_pois = poisson_offset_irls_np(X_cnt, y_cnt, off_lu)
ref_pois = glm.fit(X_cnt, y_cnt, "poisson", offset=off_lu, names=names_cnt)
ref_disp = glm.dispersion_test(ref_pois)

err_pb = float(np.max(np.abs(man_pois["coef"] - ref_pois["coef"])))
err_pse = float(np.max(np.abs(man_pois["se"] - ref_pois["se"])))
err_qse = float(np.max(np.abs(man_pois["quasi_se"] - ref_disp["quasi_se"])))
err_pdev = abs(man_pois["deviance"] - ref_pois["deviance"])
err_pchi = abs(man_pois["pearson_chi2"] - ref_pois["pearson_chi2"])

assert err_pb < 1e-11 and err_pse < 1e-12 and err_qse < 1e-12, "Manual Poisson IRLS / quasi-SE mismatch"
assert err_pdev < 1e-10 and err_pchi < 1e-10, "Manual Poisson deviance / Pearson chi-square mismatch"

print(f"Converged in {man_pois['iterations']} IRLS steps; max |d_coef| = {err_pb:.2e}, |d_dev| = {err_pdev:.2e}, |d_quasi_SE| = {err_qse:.2e}")
print(f"Poisson deviance = {man_pois['deviance']:.2f}, Pearson chi2 = {man_pois['pearson_chi2']:.2f} on {ref_pois['df_resid']} df -> dispersion phi = {man_pois['dispersion']:.3f} (p = {ref_disp['p']:.3e})")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Evaluating `0 * np.log(0)` in vectorised NumPy:** Writing `np.where(y > 0, y * np.log(y / mu), 0.0)` still evaluates `np.log(y / mu)` across *all* entries before applying the boolean mask, emitting `RuntimeWarning: divide by zero encountered in log` (and `0.0 * (-inf) = nan`) whenever any shift records $y_i = 0$ defects. Always substitute a positive dummy value `y_safe = np.where(y > 0, y, 1.0)` inside `np.log(y_safe / mu)` prior to `np.where`.
# 2. **AIC incommensurability across different responses or dominating measures:** Information criteria $\operatorname{AIC} = -2\ell + 2k$ are valid **only** when comparing models evaluated on the **exact same response vector $\mathbf{y}$ under the same dominating measure** (e.g. discrete counting-measure PMFs `poisson` vs. `negbin` on integer `defects`). Never compare the AIC of a discrete count PMF on $y_i \in \mathbb{N}_0$ against a continuous Lebesgue PDF (`gamma` on `(y + 0.5) / units` or `gaussian` on `y`), nor against `binomial` on `fail`: rescaling a continuous density $f_Y(y)$ by units $u_i$ shifts $-2\ell$ by $2\sum \ln u_i$, whereas discrete PMF probabilities are dimensionless.
# 3. **Boundary null in the Poisson-vs-NB2 likelihood-ratio test:** Under $H_0 : \alpha = 1/\theta = 0$, the dispersion parameter sits on the lower boundary $\alpha \ge 0$, so $G^2 = 2(\ell_{\mathrm{NB}} - \ell_{\mathrm{Pois}})$ has asymptotic upper-tail probability $\frac{1}{2}\mathbb{P}(\chi_1^2 > G^2)$ for $G^2 > 0$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### 4.1 Poisson vs. Quasi-Poisson vs. Negative Binomial on `defects.csv`
#
# Fitting `negbin` with `offset=off_lu` estimates the dispersion shape $\hat{\theta}$ jointly with $\hat{\boldsymbol{\beta}}$ (`glm.fit`). Below we compare rate ratios $\exp(\hat{\beta}_j)$ and standard errors across all three count specifications and verify the boundary likelihood-ratio test and AIC improvement on the shared integer count response `defects`.

# %%
ref_nb = glm.fit(X_cnt, y_cnt, "negbin", offset=off_lu, names=names_cnt)
rr_pois = glm.ratios(ref_pois)
rr_nb = glm.ratios(ref_nb)

comp_rows = [
    (nm, bp, sep, qse, rp_v, bnb, senb, rnb_v)
    for nm, bp, sep, qse, rp_v, bnb, senb, rnb_v in zip(
        names_cnt,
        ref_pois["coef"],
        ref_pois["se"],
        ref_disp["quasi_se"],
        rr_pois["ratio"],
        ref_nb["coef"],
        ref_nb["se"],
        rr_nb["ratio"],
    )
]
table(
    comp_rows,
    ["Term", "Pois b", "Pois SE", "Quasi SE", "Pois RR", "NB2 b", "NB2 SE", "NB2 RR"],
    fmt="%.4f",
)

lr_nb_vs_pois = 2.0 * (ref_nb["loglik"] - ref_pois["loglik"])
p_boundary = 0.5 * float(sf.chi2_sf(lr_nb_vs_pois, 1))

night_pct_pois = 100.0 * (float(rr_pois["ratio"][5]) - 1.0)
night_pct_nb = 100.0 * (float(rr_nb["ratio"][5]) - 1.0)
temp_pct_nb = 100.0 * (float(rr_nb["ratio"][1]) - 1.0)

print(
    f"\nNB2 estimated theta = {ref_nb['theta']:.3f} (generating truth = 2.000); "
    f"boundary LR G^2 = {lr_nb_vs_pois:.2f} (p = {p_boundary:.3e})"
)
print(
    f"Same-response count PMF AIC comparison: Poisson AIC = {ref_pois['aic']:.2f} vs. NB2 AIC = {ref_nb['aic']:.2f} "
    f"(Delta AIC = {ref_pois['aic'] - ref_nb['aic']:.2f})"
)
print(
    f"Night-shift rate ratio: {rr_pois['ratio'][5]:.4f} (+{night_pct_pois:.1f}%) under Poisson and "
    f"{rr_nb['ratio'][5]:.4f} (+{night_pct_nb:.1f}%) under NB2; +1 C temp raises rate by +{temp_pct_nb:.2f}% (NB2)"
)
print(
    f"Pearson residual SD: Poisson = {float(ref_pois['resid_pearson'].std(ddof=1)):.3f} (inflated ~ sqrt(phi) = {math.sqrt(ref_pois['dispersion']):.3f}) "
    f"vs. NB2 = {float(ref_nb['resid_pearson'].std(ddof=1)):.3f} (calibrated ~ 1.00)"
)

assert ref_pois["dispersion"] > 1.8, "Expected substantial Poisson overdispersion (phi > 1.8) on defects.csv"
assert 1.3 < ref_nb["theta"] < 3.2, f"NB2 theta should recover generating truth 2.0 closely, got {ref_nb['theta']:.3f}"
assert ref_nb["aic"] < ref_pois["aic"] - 65.0, "NB2 must decisively beat Poisson in discrete-PMF AIC"
assert abs(float(ref_nb["resid_pearson"].std(ddof=1)) - 1.0) < 0.12, "NB2 Pearson residuals must have near-unit SD"

# %% [markdown]
# ### 4.2 Partitioned GLM Family Demonstration Across Response Types
#
# To illustrate how one unified IRLS solver (`glm.fit`) handles diverse engineering outcomes while respecting measure compatibility, we display three **strictly partitioned** fits on `defects.csv` — discrete shift counts (`poisson` vs. `negbin`), binary shift failure (`binomial`), and strictly positive continuous defect rates on nonzero-defect shifts (`gamma`) — explicitly marking why AIC comparisons apply only *within* each response partition.

# %%
# Partition A: Integer defect counts y_cnt in {0, 1, 2, ...} (discrete counting-measure PMF)
count_family_rows = [
    ("Count PMF (y = defects)", "poisson", "log + offset", ref_pois["iterations"], ref_pois["deviance"], ref_pois["loglik"], ref_pois["aic"]),
    ("Count PMF (y = defects)", "negbin", "log + offset", ref_nb["iterations"], ref_nb["deviance"], ref_nb["loglik"], ref_nb["aic"]),
]

# Partition B: Binary failure indicator fail in {0, 1} (discrete Bernoulli PMF on a different response)
fit_bin_logit = glm.fit(X_cnt, dfc["fail"].to_numpy(float), "binomial", "logit")
fit_bin_probit = glm.fit(X_cnt, dfc["fail"].to_numpy(float), "binomial", "probit")
binary_family_rows = [
    ("Binary PMF (y = fail)", "binomial", "logit", fit_bin_logit["iterations"], fit_bin_logit["deviance"], fit_bin_logit["loglik"], fit_bin_logit["aic"]),
    ("Binary PMF (y = fail)", "binomial", "probit", fit_bin_probit["iterations"], fit_bin_probit["deviance"], fit_bin_probit["loglik"], fit_bin_probit["aic"]),
]

# Partition C: Strictly positive continuous defect rate per 1000 units on shifts with y_cnt > 0 (Lebesgue PDF)
pos_mask = y_cnt > 0.0
rate_per_1k = 1000.0 * y_cnt[pos_mask] / units_arr[pos_mask]
fit_gamma_pos = glm.fit(X_cnt[pos_mask], rate_per_1k, "gamma", "log")
cont_family_rows = [
    ("Continuous PDF (rate > 0)", "gamma", "log", fit_gamma_pos["iterations"], fit_gamma_pos["deviance"], fit_gamma_pos["loglik"], fit_gamma_pos["aic"]),
]

print("GLM family overview partitioned by response variable and dominating probability measure:")
table(
    count_family_rows + binary_family_rows + cont_family_rows,
    ["Response partition (compare AIC within partition only)", "Family", "Link", "IRLS steps", "Deviance", "Log-lik", "AIC"],
    fmt="%.2f",
)

# %%
# Figure 1: Pearson residual calibration (Poisson vs NB2) and marginal defect count distribution
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

ax1.axhline(0.0, color="#555555", lw=0.7)
ax1.axhline(2.0, ls=":", color="#777777", lw=0.9)
ax1.axhline(-2.0, ls=":", color="#777777", lw=0.9)
ax1.scatter(np.log(ref_pois["fitted"]), ref_pois["resid_pearson"], s=16, marker="^", color=COLORS["coral"], alpha=0.65, label=f"Poisson (SD={ref_pois['resid_pearson'].std(ddof=1):.2f})")
ax1.scatter(np.log(ref_nb["fitted"]), ref_nb["resid_pearson"], s=16, color=COLORS["cobalt"], alpha=0.75, label=f"NB2 (SD={ref_nb['resid_pearson'].std(ddof=1):.2f})")
ax1.set_xlabel(r"Log fitted count $\ln(\hat{\mu}_i)$ (-)")
ax1.set_ylabel(r"Pearson residual $(y_i - \hat{\mu}_i)/\sqrt{V(\hat{\mu}_i)}$ (-)")
ax1.set_ylim(-3.2, 7.6)
ax1.legend(loc="upper right", fontsize=7.4)
panel_label(ax1, "(a)", x=0.04, y=0.95)

k_vals = np.arange(15)
obs_hist = np.bincount(y_cnt.astype(int), minlength=15)[:15]
mu_p = ref_pois["fitted"]
mu_n = ref_nb["fitted"]
th_n = float(ref_nb["theta"])

exp_pois = np.array([float(np.sum(np.exp(-mu_p + k * np.log(mu_p) - math.lgamma(k + 1.0)))) for k in k_vals])
exp_nb = np.array(
    [
        float(
            np.sum(
                np.exp(
                    math.lgamma(k + th_n)
                    - math.lgamma(th_n)
                    - math.lgamma(k + 1.0)
                    + th_n * np.log(th_n / (th_n + mu_n))
                    + k * np.log(mu_n / (th_n + mu_n))
                )
            )
        )
        for k in k_vals
    ]
)

ax2.bar(k_vals, obs_hist, width=0.62, color=COLORS["ice"], edgecolor="#333333", linewidth=0.7, label="Observed shifts")
ax2.plot(k_vals, exp_pois, "s--", color=COLORS["coral"], lw=1.5, ms=3.8, label="Poisson expected")
ax2.plot(k_vals, exp_nb, "o-", color=COLORS["crimson"], lw=1.7, ms=4.0, label=rf"NB2 expected ($\hat{{\theta}}={th_n:.2f}$)")
ax2.set_xlabel("Defects per shift $k$ (count)")
ax2.set_ylabel("Number of shifts (out of 300)")
ax2.set_xlim(-0.6, 14.6)
ax2.legend(loc="upper right", fontsize=7.4)
panel_label(ax2, "(b)", x=0.52, y=0.66)

show_figure(fig, "ch14_overdispersion_and_counts")

# %%
# Figure 2: Confidence-interval widening (Poisson vs Quasi-Poisson vs NB2) and fitted NB2 defect-rate curves
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

idx_slopes = [1, 2, 3, 4, 5]
slope_lbls = ["10 C temp", "10 m/min spd", "Operator B", "Operator C", "Night shift"]
scales_sl = np.array([10.0, 10.0, 1.0, 1.0, 1.0])
y_pos_ax = np.arange(len(idx_slopes))
z_crit = float(sf.norm_ppf(0.975))

ax1.axvline(1.0, ls=":", color="#555555", lw=1.0)
for row_i, (j_col, sc_f) in enumerate(zip(idx_slopes, scales_sl)):
    bp_s, sep_s, qse_s = ref_pois["coef"][j_col] * sc_f, ref_pois["se"][j_col] * sc_f, ref_disp["quasi_se"][j_col] * sc_f
    bn_s, sen_s = ref_nb["coef"][j_col] * sc_f, ref_nb["se"][j_col] * sc_f

    for dy, b_val, se_val, col, m_s, lbl in (
        (+0.18, bp_s, sep_s, COLORS["coral"], "^", "Poisson" if row_i == 0 else None),
        (0.0, bp_s, qse_s, COLORS["cerulean"], "s", "Quasi-Poisson" if row_i == 0 else None),
        (-0.18, bn_s, sen_s, COLORS["cobalt"], "o", "NB2 (ML)" if row_i == 0 else None),
    ):
        lo_rr, hi_rr = math.exp(b_val - z_crit * se_val), math.exp(b_val + z_crit * se_val)
        ax1.plot([lo_rr, hi_rr], [row_i + dy, row_i + dy], "-", color=col, lw=1.5)
        ax1.plot(math.exp(b_val), row_i + dy, marker=m_s, color=col, ms=4.5, label=lbl)

ax1.set_yticks(y_pos_ax)
ax1.set_yticklabels(slope_lbls, fontsize=8.2)
ax1.set_xlabel("Rate ratio $\\mathrm{RR}$ (95% CI) (-)")
ax1.set_xlim(0.55, 2.30)
ax1.legend(loc="lower right", fontsize=7.3)
panel_label(ax1, "(a)", x=0.86, y=0.95)

t_vec = np.linspace(180.0, 220.0, 120)
off_1k = np.full(len(t_vec), math.log(1000.0))
X_d_1k = lm.design(t_vec - 200.0, np.zeros_like(t_vec), np.zeros_like(t_vec), np.zeros_like(t_vec), np.zeros_like(t_vec))
X_n_1k = lm.design(t_vec - 200.0, np.zeros_like(t_vec), np.zeros_like(t_vec), np.zeros_like(t_vec), np.ones_like(t_vec))
pr_d = glm.predict(ref_nb, X_d_1k, offset=off_1k)
pr_n = glm.predict(ref_nb, X_n_1k, offset=off_1k)

ax2.fill_between(t_vec, pr_d["ci"][:, 0], pr_d["ci"][:, 1], color=COLORS["ice"], alpha=0.95)
ax2.plot(t_vec, pr_d["mean"], "-", color=COLORS["cobalt"], lw=1.7, label="Day shift (Op A, 95% CI)")
ax2.fill_between(t_vec, pr_n["ci"][:, 0], pr_n["ci"][:, 1], color=COLORS["peach"], alpha=0.85)
ax2.plot(t_vec, pr_n["mean"], "-", color=COLORS["crimson"], lw=1.7, label="Night shift (Op A, 95% CI)")
ax2.set_xlabel(r"Barrel temperature $T$ ($^\circ\mathrm{C}$)")
ax2.set_ylabel("Expected defects per 1000 units")
ax2.set_xlim(180.0, 220.0)
ax2.set_ylim(0.5, 4.8)
ax2.legend(loc="upper left", fontsize=7.4)
panel_label(ax2, "(b)", x=0.86, y=0.16)

show_figure(fig, "ch14_rate_ratios_and_nb_predictions")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Pearson residual calibration:** Dividing by $\sqrt{\hat{\mu}_i}$ leaves Poisson residuals (coral triangles) over-spread with sample standard deviation $1.38 \approx \sqrt{\hat{\phi}} = \sqrt{1.94}$ and spikes above $+6$, whereas dividing by $\sqrt{\hat{\mu}_i + \hat{\mu}_i^2 / \hat{\theta}}$ brings NB2 Pearson residuals (cobalt circles) to calibrated unit dispersion ( $\text{SD} = 1.00$ ).
# - **Figure 1(b) — The fingerprint of overdispersion in count histograms:** Summing the 300 shift-specific Poisson PMFs (`Poisson expected`, coral squares) systematically *underpredicts* zero-defect shifts ( $47.7$ expected vs. $70$ observed) and heavy-defect tails ( $k \ge 7$ ), while *overpredicting* middling counts ( $k = 1, 2, 3$ ). The NB2 marginal mixture ( $\hat{\theta} = 2.44$, crimson circles) tracks both zero excess and the upper tail accurately, lowering count-PMF AIC by $76.9$ points ( $1218.79 \to 1141.87$ ).
# - **Figure 2(a)–(b) — Rate-ratio intervals and exposure-normalised rate curves:** Naive Poisson intervals (coral) are spuriously narrow by a factor of $1/\sqrt{1.945} \approx 0.72$; both quasi-Poisson (cerulean) and NB2 (cobalt) widen intervals honestly while confirming defect-rate increases from temperature ( $+3.04\%$ per $^\circ\text{C}$, $+34.9\%$ per $10\ ^\circ\text{C}$ ), line speed ( $+1.52\%$ per $\text{m min}^{-1}$ ), operator C ( $+19.3\%$ ), and night shifts ( $\operatorname{RR} = 1.228$, i.e. $+22.8\%$ under Poisson, and $\operatorname{RR} = 1.263$, i.e. $+26.3\%$ under NB2).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Offsets separate rate from exposure:** Passing `offset=np.log(units)` fixes the exposure elasticity at $1$ so $\exp(\mathbf{x}_i^{\top}\boldsymbol{\beta})$ models defects *per unit* while preserving the exact discrete count likelihood on integer $y_i$.
# - **Always test Poisson equidispersion:** In physical manufacturing and field counts, $\hat{\phi} = \chi_{\mathrm{P}}^2 / (n - p) \gg 1$ is the rule rather than the exception; unadjusted Poisson $p$ values overstate statistical significance.
# - **Quasi-Poisson vs. Negative Binomial:** Quasi-Poisson adjusts standard errors quickly without assuming a gamma frailty distribution, whereas NB2 provides a genuine probability mass function for predictive count distributions, zero-count probabilities, and likelihood-based model selection.
#
# ### Self-Check Questions
#
# 1. **Question:** Why should we not simply divide `defects` by `units` and fit ordinary least squares to the empirical rate $y_i / u_i$?
#    **Answer:** Ratios $y_i / u_i$ are discrete fractions bounded below by zero (70 shifts have $y_i / u_i = 0$ ), exhibit strongly right-skewed non-Gaussian errors, and have heteroscedastic variance $\operatorname{Var}(Y_i / u_i) = (\mu_i + \mu_i^2 / \theta) / u_i^2$ that depends on both mean rate and batch size $u_i$.
#
# 2. **Question:** Why do `poisson` and `negbin` coefficients differ slightly on `defects.csv` (for instance, night-shift rate ratio $1.228$ vs. $1.263$ ), whereas `poisson` and `quasi-Poisson` coefficients are identical?
#    **Answer:** Quasi-Poisson solves the exact same unweighted score equation $\sum_i (y_i - \mu_i)\mathbf{x}_i = \mathbf{0}$ as Poisson (IRLS weight $w_i = \mu_i$ ). NB2 IRLS uses weight $w_i = \mu_i / (1 + \mu_i / \theta)$, which caps observation weights at $\theta$ as $\mu_i$ grows so high-expected-count shifts no longer dominate the linear predictor as heavily.
#
# 3. **Question:** Why can we compare Poisson AIC ( $1218.79$ ) against NB2 AIC ( $1141.87$ ), yet we must never compare NB2 AIC ( $1141.87$ ) against Gamma AIC ( $769.49$ ) or Binomial AIC ( $302.07$ )?
#    **Answer:** Poisson and NB2 evaluate discrete counting-measure PMF log-likelihoods on the identical 300-vector `y_cnt`. Binomial evaluates a coarsened binary indicator `fail`, and Gamma evaluates a continuous density on the $230$ positive-rate shifts scaled per $1000$ units (changing `1000 * y / units` to `y / units` alone shifts Gamma's AIC by $-2 \times 230 \ln(1000) \approx -3178$ without changing the physical fit at all).

# %% [markdown]
# ## 6. Exercises
#
# 1. **Testing the proportionality assumption of an exposure offset:** Fit the NB2 defect model on `defects.csv` *without* an offset, entering $\ln(\text{units})$ as a free regression column alongside `temp - 200`, `speed - 60`, `operator`, and `night`. Test the null hypothesis $H_0 : \beta_{\ln(\text{units})} = 1$ using both the Wald statistic $z = (\hat{\beta}_{\ln(\text{units})} - 1) / \operatorname{SE}$ and the likelihood-ratio statistic $2(\ell_{\mathrm{free}} - \ell_{\mathrm{offset}})$ on $1$ df, and explain what $\beta_{\ln(\text{units})} \neq 1$ would signify physically.
# 2. **Boundary behaviour of NB2 dispersion estimation under true Poisson vs. NB2 data:** Simulate $n = 400$ counts from $\mu_i = \exp(0.7 + 0.3 x_i)$ with $x_i \sim \mathcal{N}(0, 1)$ (`R(0)`) under (a) true equidispersed $\operatorname{Poisson}(\mu_i)$ and (b) overdispersed $\operatorname{NB2}(\mu_i, \theta = 1.0)$. Fit both `poisson` and `negbin` to each sample, compare $\hat{\phi}$, $\hat{\theta}$, and boundary-halved likelihood-ratio $p$ values across 20 Monte Carlo replications, and plot the log-likelihood profile over $\theta$.
# 3. **Implement Pearson dispersion and quasi-Poisson covariance from scratch:** Write a pure-NumPy function taking a fitted Poisson dictionary `rp` and computing $\chi_{\mathrm{P}}^2$, residual degrees of freedom $n - p$, $\hat{\phi} = \chi_{\mathrm{P}}^2 / (n - p)$, upper-tail $\chi_{n-p}^2$ $p$ value (`special.chi2_sf`), and quasi-Poisson standard errors $\sqrt{\hat{\phi}}\operatorname{SE}_{\mathrm{Pois}}$. Verify machine-precision agreement with `glm.dispersion_test` on `defects.csv`.
#
# [Worked Solutions](../solutions/14_solutions.ipynb)
