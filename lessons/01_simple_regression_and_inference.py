# %% [markdown]
# # 01 · Simple Linear Regression and Statistical Inference: Uncertainty, Bands, and Coverage
#
# An ordinary least-squares line computed from $n$ noisy measurements is a random vector: repeat the experiment under identical conditions and both the intercept and slope shift. Statistical inference turns the geometric projection of Chapter 00 into calibrated uncertainty statements—standard errors, Student $t$ hypothesis tests, confidence bands for the true mean response, and prediction bands for future individual measurements. This chapter derives exact finite-sample Gaussian linear-model inference from scratch, distinguishes statistical detectability from practical engineering significance on the NIST StRD Norris ozone-monitor benchmark, clarifies what $R^2$ does and does not measure, and tests nominal 95% interval coverage by Monte Carlo simulation across heavy-tailed, skewed, and genuinely $x$ dependent heteroscedastic noise.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part I: Linear Models and Diagnostics
#
# **Prerequisites:** Chapter 00 (least-squares projection and QR factorization) and introductory probability (expectations, covariance matrices, normal and Student $t$ distributions).
#
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive** and compute parameter covariance $\hat{\sigma}^2 (\mathbf{X}^{\top}\mathbf{X})^{-1}$, standard errors, Student $t$ statistics, two-sided p-values, and confidence intervals from scratch in pure NumPy.
# 2. **Distinguish** statistical significance from practical engineering tolerance on high-precision calibration data (NIST Norris), and separate mean-response confidence bands from new-observation prediction bands.
# 3. **Demonstrate** why $R^2$ depends jointly on noise variance $\sigma^2$ and predictor design range $S_{xx}$, making residual standard deviation $s$ and $\operatorname{SE}(\hat{\beta}_1)$ the primary engineering precision metrics.
# 4. **Evaluate** empirical 95% confidence and prediction interval coverage under non-Gaussian and heteroscedastic disturbances, diagnosing why constant-variance OLS prediction intervals severely undercover in high-noise regions.
#
# ### Engineering Context
#
# When calibrating an analytical ozone analyzer against a primary reference standard or qualifying a thermal-expansion sensor, two questions arise with completely different uncertainty widths. First, *where does the true calibration line lie* (governed by the mean-response confidence band, whose width shrinks as $n^{-1/2}$ )? Second, *within what tolerance band will a single future sensor reading fall* (governed by the prediction band, which remains bounded below by irreducible measurement noise $\pm t_{1-\alpha/2, n-2} s$ regardless of how large $n$ grows)? Confusing the two bands—or assuming pooled homoscedastic bands remain valid when sensor noise grows with signal amplitude—leads directly to out-of-specification field failures.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Conditioning on the $n \times p$ design matrix $\mathbf{X}$ (with $p = 2$ and $\mathbf{X} = [\mathbf{1}, \mathbf{x}]$ in simple regression), the **homoscedastic Gaussian linear model** postulates
#
# $$
# \mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \mid \mathbf{X} \sim \mathcal{N}\left(\mathbf{0}, \sigma^2 \mathbf{I}_n\right).
# $$
#
# ### Parameter Distribution and Unbiased Residual Variance
#
# Because $\hat{\boldsymbol{\beta}} = (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{y} = \boldsymbol{\beta} + (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\boldsymbol{\varepsilon}$ is an affine transformation of $\boldsymbol{\varepsilon}$, it is unbiased and multivariate normal:
#
# $$
# \hat{\boldsymbol{\beta}} \mid \mathbf{X} \sim \mathcal{N}\left(\boldsymbol{\beta}, \sigma^2 (\mathbf{X}^{\top}\mathbf{X})^{-1}\right).
# $$
#
# Meanwhile, the residual vector $\mathbf{e} = (\mathbf{I}_n - \mathbf{H})\boldsymbol{\varepsilon}$ lies in the $(n - p)$ dimensional subspace $\mathcal{C}(\mathbf{X})^{\perp}$ orthogonal to $\mathbf{H}\boldsymbol{\varepsilon}$. By Cochran's theorem, $\operatorname{RSS} = \lVert \mathbf{e} \rVert_2^2$ satisfies $\operatorname{RSS}/\sigma^2 \sim \chi^2_{n - p}$ independently of $\hat{\boldsymbol{\beta}}$, yielding the unbiased variance estimator and Student $t$ pivot
#
# $$
# s^2 = \hat{\sigma}^2 = \frac{\operatorname{RSS}}{n - p}, \qquad \operatorname{SE}(\hat{\beta}_j) = s\sqrt{\left[(\mathbf{X}^{\top}\mathbf{X})^{-1}\right]_{jj}}, \qquad T_j = \frac{\hat{\beta}_j - \beta_{j,0}}{\operatorname{SE}(\hat{\beta}_j)} \sim t_{n - p}.
# $$
#
# For simple linear regression ( $p = 2$ ) with centered sum of squares $S_{xx} = \sum_{i=1}^n (x_i - \bar{x})^2$, inverting the $2 \times 2$ Gram matrix explicitly gives
#
# $$
# \operatorname{SE}(\hat{\beta}_1) = \frac{s}{\sqrt{S_{xx}}}, \qquad \operatorname{SE}(\hat{\beta}_0) = s\sqrt{\frac{1}{n} + \frac{\bar{x}^2}{S_{xx}}}, \qquad \operatorname{Cov}(\hat{\beta}_0, \hat{\beta}_1) = -\frac{\bar{x} s^2}{S_{xx}}.
# $$
#
# ### Mean Confidence Band vs. New-Observation Prediction Band
#
# At any query predictor $\mathbf{x}_0 = [1, x_0]^{\top}$, define the **query leverage**
#
# $$
# h_0 = \mathbf{x}_0^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{x}_0 = \frac{1}{n} + \frac{(x_0 - \bar{x})^2}{S_{xx}}.
# $$
#
# Estimating the *conditional mean* $\mu(x_0) = \mathbf{x}_0^{\top}\boldsymbol{\beta}$ incurs estimation variance $\operatorname{Var}(\mathbf{x}_0^{\top}\hat{\boldsymbol{\beta}}) = \sigma^2 h_0$. Predicting a *new independent observation* $Y_{\mathrm{new}} = \mathbf{x}_0^{\top}\boldsymbol{\beta} + \varepsilon_{\mathrm{new}}$ incurs both estimation error and fresh noise $\varepsilon_{\mathrm{new}} \sim \mathcal{N}(0, \sigma^2)$, giving $\operatorname{Var}(Y_{\mathrm{new}} - \mathbf{x}_0^{\top}\hat{\boldsymbol{\beta}}) = \sigma^2(1 + h_0)$. With $q = t_{1-\alpha/2, n-p}$, the $(1 - \alpha)$ intervals are
#
# $$
# \operatorname{CI}_{1-\alpha}\left(\mu(x_0)\right) = \mathbf{x}_0^{\top}\hat{\boldsymbol{\beta}} \pm q s\sqrt{h_0}, \qquad \operatorname{PI}_{1-\alpha}\left(Y_{\mathrm{new}} \mid x_0\right) = \mathbf{x}_0^{\top}\hat{\boldsymbol{\beta}} \pm q s\sqrt{1 + h_0}.
# $$
#
# Finally, note how the coefficient of determination behaves across experimental designs:
#
# $$
# R^2 = 1 - \frac{\operatorname{RSS}}{\operatorname{TSS}} \approx \frac{\beta_1^2 s_x^2}{\beta_1^2 s_x^2 + \sigma^2}, \qquad s_x^2 = \frac{S_{xx}}{n - 1}.
# $$
#
# Widening the tested $x$ range increases $s_x^2$ and pushes $R^2 \to 1$ even when sensor noise $\sigma$ is unchanged.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\sigma, s$ | True error SD and unbiased residual SD $\sqrt{\operatorname{RSS}/(n - p)}$ | Response physical units |
# | $S_{xx}$ | Centered predictor sum of squares $\sum_{i=1}^n (x_i - \bar{x})^2$ | Predictor units squared |
# | $\operatorname{SE}(\hat{\beta}_j)$ | Estimated standard error $s\sqrt{[(\mathbf{X}^{\top}\mathbf{X})^{-1}]_{jj}}$ | Units of $\beta_j$ |
# | $T_j, \nu$ | Student $t$ statistic $(\hat{\beta}_j - \beta_{j,0})/\operatorname{SE}(\hat{\beta}_j)$ on $\nu = n - p$ df | Dimensionless `(-)` |
# | $h_0$ | Query leverage $\mathbf{x}_0^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{x}_0 = 1/n + (x_0 - \bar{x})^2/S_{xx}$ | Dimensionless `(-)` |
# | $\operatorname{SE}_{\mathrm{mean}}, \operatorname{SE}_{\mathrm{pred}}$ | Standard error of mean $s\sqrt{h_0}$ and of prediction error $s\sqrt{1 + h_0}$ | Response physical units |

# %%
from engregress import linear as lm
from engregress import models
from engregress import special as sf

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before using `lm.fit` and `lm.predict`, we assemble the complete simple-regression inference pipeline from scratch in pure NumPy (using `sf.t_ppf` and `sf.t_sf` for exact Student $t$ quantiles and upper-tail probabilities) on a synthetic 25-point dilatometer thermal-expansion experiment ( $x \in [0, 10]\text{ K}$ temperature rise, displacement $y$ in $\mu\text{m}$, `Tier 2` synthetic verification).

# %%
rng1 = R(1)
x_dil = np.sort(rng1.uniform(0.0, 10.0, 25))
y_dil = 3.0 + 0.8 * x_dil + 1.5 * rng1.normal(size=25)
X_dil = lm.design(x_dil)

# From-scratch QR parameter estimate, standard errors, t tests, and interval bands
n_dil = len(y_dil)
df_dil = n_dil - 2
x_bar_dil = float(np.mean(x_dil))
s_xx_dil = float(np.sum((x_dil - x_bar_dil) ** 2))

b1_man = float(np.sum((x_dil - x_bar_dil) * (y_dil - np.mean(y_dil))) / s_xx_dil)
b0_man = float(np.mean(y_dil)) - b1_man * x_bar_dil
e_man = y_dil - (b0_man + b1_man * x_dil)
s_man = math.sqrt(float(e_man @ e_man) / df_dil)

se_b0_man = s_man * math.sqrt(1.0 / n_dil + (x_bar_dil**2) / s_xx_dil)
se_b1_man = s_man / math.sqrt(s_xx_dil)
se_man = np.array([se_b0_man, se_b1_man])
t_man = np.array([b0_man, b1_man]) / se_man
p_man = 2.0 * np.asarray(sf.t_sf(np.abs(t_man), df_dil), dtype=float)
q95_dil = float(sf.t_ppf(0.975, df_dil))

x_query = np.array([x_bar_dil, 10.0, 20.0])
h0_man = 1.0 / n_dil + ((x_query - x_bar_dil) ** 2) / s_xx_dil
mean_q_man = b0_man + b1_man * x_query
ci_q_man = np.column_stack([mean_q_man - q95_dil * s_man * np.sqrt(h0_man), mean_q_man + q95_dil * s_man * np.sqrt(h0_man)])
pi_q_man = np.column_stack([mean_q_man - q95_dil * s_man * np.sqrt(1.0 + h0_man), mean_q_man + q95_dil * s_man * np.sqrt(1.0 + h0_man)])

# Cross-check against engregress
fit_dil = lm.fit(X_dil, y_dil, names=["intercept (um)", "expansion (um/K)"])
pred_q_lib = lm.predict(fit_dil, lm.design(x_query))

assert float(np.max(np.abs(se_man - fit_dil["se"]))) < 1e-13, "Manual standard errors must match lm.fit"
assert float(np.max(np.abs(p_man - fit_dil["p"]))) < 1e-13, "Manual two-sided p-values must match lm.fit"
assert float(np.max(np.abs(ci_q_man - pred_q_lib["ci"]))) < 1e-12, "Manual CI band must match lm.predict"
assert float(np.max(np.abs(pi_q_man - pred_q_lib["pi"]))) < 1e-12, "Manual PI band must match lm.predict"

width_rows = [
    (f"{xq:.2f}", f"{hq:.4f}", f"{ci_hi - ci_lo:.3f}", f"{pi_hi - pi_lo:.3f}")
    for xq, hq, (ci_lo, ci_hi), (pi_lo, pi_hi) in zip(x_query, h0_man, ci_q_man, pi_q_man)
]
table(width_rows, ["Query x0 (K)", "Leverage h0 (-)", "95% CI width (um)", "95% PI width (um)"])

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Catastrophic cancellation in `1 - cdf(|t|)`:** When a calibration slope has $t = 2300$ (as on NIST Norris below), `t_cdf(2300, 34)` rounds to `1.0` in `float64`, turning `2 * (1 - t_cdf)` into exact zero even for moderate $|t| \approx 9$. `engregress.special.t_sf` evaluates $\frac{1}{2} I_{\nu / (\nu + t^2)}(\nu/2, 1/2)$ directly in the upper tail without subtracting from unity.
# 2. **Extrapolation leverage vs. structural model error:** At $x_0 = 20\text{ K}$ (twice the upper boundary of the $0$ to $10\text{ K}$ data), query leverage jumps from $h_0(\bar{x}) = 0.040$ to $h_0(20) = 1.242$, nearly quadrupling the 95% confidence width from $1.31\text{ }\mu\text{m}$ to $7.31\text{ }\mu\text{m}$. Even that widened interval assumes the true physical response stays strictly linear out to $20\text{ K}$ — an assumption the data on $[0, 10]\text{ K}$ never tested.
# 3. **Misinterpreting $R^2$ across different predictor spans:** Comparing $R^2$ between a narrow operating window and a wide qualification sweep conflates predictor variance $s_x^2$ with sensor precision $s$. Always report $s$ (in physical response units) alongside $\operatorname{SE}(\hat{\beta}_1)$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now apply `engregress` across three verification and diagnostic benchmarks:
#
# 1. **NIST StRD Norris Ozone-Monitor Calibration (`Tier 1` certified inference benchmark):** Thirty-six paired ozone concentration measurements ( $x, y \in [0, 1000]\text{ ppb}$ ). We verify `lm.fit` against NIST certified coefficients and standard errors, and test whether the analyzer has unit gain ( $\beta_1 = 1$ ) and zero offset ( $\beta_0 = 0$ ).
# 2. **Design-Span Sensitivity of $R^2$ (`Tier 2` controlled comparison):** Holding true slope $\beta_1 = 0.8$ fixed while varying noise $\sigma \in \{0.5, 1.5, 4.0\}$ and predictor span $[0, L]$ for $L \in \{3, 10\}$.
# 3. **Monte Carlo Interval Coverage (`Tier 2` stochastic coverage audit):** Across $1500$ independent replications at $n \in \{12, 40\}$, we test 95% slope CI coverage and 95% PI coverage at both the design center ( $x_0 = 5.0$ ) and upper boundary ( $x_0 = 9.5$ ) under Gaussian, heavy-tailed $t_3/\sqrt{3}$, skewed $\operatorname{Exp}(1) - 1$, and genuinely $x$ dependent heteroscedastic errors $\varepsilon_i = (0.20 + 0.45 x_i) z_i$.

# %%
# 1. NIST StRD Norris calibration benchmark
nr = models.norris()
fit_nr = lm.fit(lm.design(nr["x"]), nr["y"], names=["intercept (ppb)", "gain (-)"])
print(lm.summary(fit_nr))

t_gain_unity = float((fit_nr["coef"][1] - 1.0) / fit_nr["se"][1])
p_gain_unity = float(2.0 * sf.t_sf(abs(t_gain_unity), fit_nr["df_resid"]))
joint_unity = lm.linear_hypothesis(fit_nr, np.eye(2), [0.0, 1.0])

print(
    f"\nTest H0: beta_1 = 1  ->  t = {t_gain_unity:+.3f} (df = {fit_nr['df_resid']}), two-sided p = {p_gain_unity:.3e}"
)
print(
    f"Joint test H0: (beta_0, beta_1) = (0, 1)  ->  F = {joint_unity['F']:.3f}, p = {joint_unity['p']:.3e}"
)

assert float(np.max(np.abs(fit_nr["coef"] - nr["certified"]["coef"]))) < 1e-11, "Norris coef mismatch vs NIST"
assert float(np.max(np.abs(fit_nr["se"] - nr["certified"]["se"]))) < 1e-11, "Norris SE mismatch vs NIST"
assert abs(fit_nr["sigma"] - nr["certified"]["sigma"]) < 1e-11, "Norris residual SD mismatch vs NIST"
assert 4.90 < t_gain_unity < 4.95 and p_gain_unity < 1e-4, "Norris gain must be +4.93 SE above 1.0"

# 2. What R^2 measures as design span changes
r2_rows = []
for sd_val in (0.5, 1.5, 4.0):
    for span_val in (3.0, 10.0):
        xs_grid = np.linspace(0.0, span_val, 30)
        ys_grid = 3.0 + 0.8 * xs_grid + sd_val * R(2).normal(size=30)
        rr_grid = lm.fit(lm.design(xs_grid), ys_grid)
        r2_rows.append((sd_val, span_val, rr_grid["r2"], rr_grid["coef"][1], rr_grid["se"][1], rr_grid["sigma"]))

print()
table(r2_rows, ["True sigma", "x span L", "R2 (-)", "Slope hat", "Slope SE", "Residual SD s"], fmt="%.3f")

# %% [markdown]
# Examine the NIST Norris test carefully: $\hat{\beta}_1 = 1.0021168$ with $\operatorname{SE}(\hat{\beta}_1) = 0.0004298$ sits **$+4.925$ standard errors above unity** ( $p = 2.15 \times 10^{-5}$ on $34$ degrees of freedom), and the joint hypothesis $(\beta_0, \beta_1) = (0, 1)$ is decisively rejected ( $F = 21.11$, $p = 1.10 \times 10^{-6}$ ). It would be a mistake to claim the slope is within two standard errors of $1$: the analyzer exhibits a **statistically significant** proportional gain bias of $+0.212\%$. Whether that $+0.212\%$ offset is **practically significant** depends on the engineering specification: if regulatory tolerance is $\pm 1\%$, the monitor passes without recalibration; if primary metrology demands $\pm 0.05\%$, a two-point gain correction is required. High signal-to-noise precision ( $s = 0.885\text{ ppb}$ across a $1000\text{ ppb}$ span) makes even sub-percent biases statistically detectable.

# %%
# 3. Monte Carlo 95% interval coverage across four error laws (genuinely x-dependent heteroscedasticity)
def simulate_coverage(n_rep: int, n_obs: int, kind: str) -> tuple[float, float, float]:
    """Empirical 95% coverage for slope CI, PI at center x0=5.0, and PI at boundary x0=9.5."""
    hit_slope, hit_pi_mid, hit_pi_hi = 0, 0, 0
    X_targets = np.array([[1.0, 5.0], [1.0, 9.5]])
    for rep in range(n_rep):
        gk = R(10_000 + rep)
        xs = gk.uniform(0.0, 10.0, n_obs)
        if kind == "normal":
            eps = gk.normal(size=n_obs)
            e_mid, e_hi = float(gk.normal()), float(gk.normal())
        elif kind == "t3":
            eps = gk.standard_t(3, n_obs) / math.sqrt(3.0)
            e_mid = float(gk.standard_t(3)) / math.sqrt(3.0)
            e_hi = float(gk.standard_t(3)) / math.sqrt(3.0)
        elif kind == "skewed":
            eps = gk.exponential(size=n_obs) - 1.0
            e_mid = float(gk.exponential()) - 1.0
            e_hi = float(gk.exponential()) - 1.0
        elif kind == "heteroscedastic":
            eps = (0.20 + 0.45 * xs) * gk.normal(size=n_obs)
            e_mid = (0.20 + 0.45 * 5.0) * float(gk.normal())
            e_hi = (0.20 + 0.45 * 9.5) * float(gk.normal())
        else:
            raise ValueError(f"Unknown noise kind: {kind}")

        ys = 3.0 + 0.8 * xs + eps
        fit_k = lm.fit(lm.design(xs), ys)
        hit_slope += int(fit_k["ci"][1, 0] <= 0.8 <= fit_k["ci"][1, 1])

        pis = lm.predict(fit_k, X_targets)["pi"]
        hit_pi_mid += int(pis[0, 0] <= 3.0 + 0.8 * 5.0 + e_mid <= pis[0, 1])
        hit_pi_hi += int(pis[1, 0] <= 3.0 + 0.8 * 9.5 + e_hi <= pis[1, 1])

    return hit_slope / n_rep, hit_pi_mid / n_rep, hit_pi_hi / n_rep


noise_specs = [
    ("Normal N(0, 1)", "normal"),
    ("Heavy-tailed t_3 / sqrt(3)", "t3"),
    ("Skewed Exp(1) - 1", "skewed"),
    ("Heteroscedastic (0.20 + 0.45 x) z", "heteroscedastic"),
]
cov_rows = []
cov_n40 = {}
for label_nm, key_nm in noise_specs:
    for n_val in (12, 40):
        c_b1, c_mid, c_hi = simulate_coverage(1500, n_val, key_nm)
        cov_rows.append((label_nm, n_val, c_b1, c_mid, c_hi))
        if n_val == 40:
            cov_n40[key_nm] = (c_b1, c_mid, c_hi)

table(
    cov_rows,
    ["Error distribution", "n", "Slope CI (95%)", "PI at x0 = 5.0", "PI at x0 = 9.5"],
    fmt="%.3f",
)

assert 0.925 <= cov_n40["normal"][0] <= 0.975, "Normal slope CI coverage must sit near 0.95"
assert 0.925 <= cov_n40["normal"][2] <= 0.975, "Normal boundary PI coverage must sit near 0.95"
assert cov_n40["heteroscedastic"][2] < 0.85, (
    f"Heteroscedastic OLS PI at high-variance x0=9.5 must severely undercover (< 0.85), got {cov_n40['heteroscedastic'][2]}"
)
assert cov_n40["heteroscedastic"][1] - cov_n40["heteroscedastic"][2] > 0.12, (
    "Heteroscedastic PI coverage must drop sharply between center x0=5.0 and high-noise x0=9.5"
)

# %%
# Figure 1: (a) Mean CI vs new-observation PI on dilatometer data; (b) NIST Norris sub-ppb residual scatter
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

xx_band = np.linspace(-0.8, 10.8, 250)
pred_band = lm.predict(fit_dil, lm.design(xx_band))
ax1.fill_between(
    xx_band,
    pred_band["pi"][:, 0],
    pred_band["pi"][:, 1],
    color=COLORS["peach"],
    alpha=0.85,
    label="95% prediction band (new $y$)",
)
ax1.fill_between(
    xx_band,
    pred_band["ci"][:, 0],
    pred_band["ci"][:, 1],
    color=COLORS["ice"],
    alpha=0.98,
    label="95% confidence band (mean)",
)
ax1.plot(xx_band, pred_band["mean"], color=COLORS["cobalt"], lw=1.7, label="Fitted OLS mean")
ax1.scatter(x_dil, y_dil, color="#181818", s=22, zorder=4, label="25 measurements")
ax1.set_xlabel("Temperature rise $x$ (K)")
ax1.set_ylabel(r"Expansion $y$ ($\mu$m)")
ax1.set_xlim(-0.8, 10.8)
ax1.set_ylim(-2.5, 16.5)
ax1.legend(loc="upper left", fontsize=7.4)
panel_label(ax1, "(a)", x=0.86, y=0.16)

ax2.axhline(0.0, color=COLORS["cobalt"], lw=1.3, label="Zero residual")
ax2.axhline(2.0 * fit_nr["sigma"], ls="--", color=COLORS["crimson"], lw=1.0, label=rf"$\pm 2s$ ($\pm {2.0 * fit_nr['sigma']:.2f}$ ppb)")
ax2.axhline(-2.0 * fit_nr["sigma"], ls="--", color=COLORS["crimson"], lw=1.0)
ax2.scatter(nr["x"], fit_nr["resid"], color=COLORS["indigo"], edgecolor="#111111", linewidths=0.4, s=26, zorder=3)
ax2.set_xlabel("Reference ozone $x$ (ppb)")
ax2.set_ylabel("Calibration residual $e_i$ (ppb)")
ax2.set_xlim(-35.0, 1040.0)
ax2.set_ylim(-2.8, 2.8)
ax2.legend(loc="lower left", fontsize=7.5)
panel_label(ax2, "(b)", x=0.86, y=0.94)

show_figure(fig, "ch01_bands_and_norris")

# %%
# Figure 2: (a) Heteroscedastic fan vs constant-variance OLS PI; (b) Empirical 95% coverage comparison (n = 40)
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

g_het = R(7)
x_het = np.sort(g_het.uniform(0.0, 10.0, 60))
y_het = 3.0 + 0.8 * x_het + (0.20 + 0.45 * x_het) * g_het.normal(size=60)
fit_het = lm.fit(lm.design(x_het), y_het)
xx_het = np.linspace(0.0, 10.0, 200)
pi_het_ols = lm.predict(fit_het, lm.design(xx_het))["pi"]
true_sd_het = 0.20 + 0.45 * xx_het

ax1.fill_between(
    xx_het,
    pi_het_ols[:, 0],
    pi_het_ols[:, 1],
    color=COLORS["ice"],
    alpha=0.90,
    label="OLS homoscedastic 95% PI",
)
ax1.plot(xx_het, 3.0 + 0.8 * xx_het + 1.96 * true_sd_het, "--", color=COLORS["crimson"], lw=1.4, label=r"True $95\%$ envelope")
ax1.plot(xx_het, 3.0 + 0.8 * xx_het - 1.96 * true_sd_het, "--", color=COLORS["crimson"], lw=1.4)
ax1.plot(xx_het, fit_het["coef"][0] + fit_het["coef"][1] * xx_het, color=COLORS["cobalt"], lw=1.6)
ax1.scatter(x_het, y_het, color="#222222", s=18, zorder=3)
ax1.axvline(9.5, ls=":", color="#555555", lw=1.0)
ax1.set_xlabel("Operating load $x$ (-)")
ax1.set_ylabel("Response $y$ (-)")
ax1.set_xlim(-0.2, 10.2)
ax1.set_ylim(-6.0, 23.0)
ax1.legend(loc="upper left", fontsize=7.3)
panel_label(ax1, "(a)", x=0.86, y=0.16)

cat_labels = ["Normal", "Heavy $t_3$", "Skewed", "Hetero."]
keys_order = ["normal", "t3", "skewed", "heteroscedastic"]
x_pos = np.arange(len(keys_order))
c_slope_vals = [cov_n40[k][0] for k in keys_order]
c_mid_vals = [cov_n40[k][1] for k in keys_order]
c_hi_vals = [cov_n40[k][2] for k in keys_order]

ax2.axhline(0.95, ls="--", color="#555555", lw=1.0, label="Nominal 0.95")
ax2.plot(x_pos - 0.16, c_slope_vals, "o", color=COLORS["cobalt"], ms=5.8, label="Slope CI")
ax2.plot(x_pos, c_mid_vals, "s", color=COLORS["cerulean"], ms=5.5, label=r"PI ($x_0 = 5.0$)")
ax2.plot(x_pos + 0.16, c_hi_vals, "D", color=COLORS["crimson"], ms=5.8, label=r"PI ($x_0 = 9.5$)")
ax2.set_xticks(x_pos)
ax2.set_xticklabels(cat_labels)
ax2.set_xlabel("Disturbance law ($n = 40$) (-)")
ax2.set_ylabel("Empirical 95% coverage (-)")
ax2.set_ylim(0.72, 1.01)
ax2.legend(loc="lower left", fontsize=7.3)
panel_label(ax2, "(b)", x=0.86, y=0.16)

show_figure(fig, "ch01_coverage_and_heteroscedasticity")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Confidence bow-tie vs. prediction band:** The inner pale-ice ribbon ( $\mathbf{x}_0^{\top}\hat{\boldsymbol{\beta}} \pm q s\sqrt{h_0}$ ) pinches to its minimum width ( $1.31\text{ }\mu\text{m}$ ) at the sample centroid $\bar{x} = 4.92\text{ K}$ and flares outward as uncertainty in $\hat{\beta}_1$ tilts the line around $(\bar{x}, \bar{y})$. The outer peach ribbon ( $\pm q s\sqrt{1 + h_0}$, width $6.68\text{ }\mu\text{m}$ at $\bar{x}$ ) incorporates single-measurement scatter $\sigma^2$ and therefore encloses roughly 95% of the black data points.
# - **Figure 1(b) — NIST Norris ozone residuals:**Residuals remain tightly bounded within $\pm 2s = \pm 1.77\text{ ppb}$ across a $1000\text{ ppb}$ full-scale range ( $R^2 = 0.99999375$ ). That sub-ppb scatter yields $\operatorname{SE}(\hat{\beta}_1) = 4.30 \times 10^{-4}$, explaining why a $+0.212\%$ gain offset stands $+4.93$ standard errors above unity.
# - **Figure 2(a) & 2(b) — Why heteroscedasticity breaks OLS prediction bands selectively:** When $\sigma(x) = 0.20 + 0.45 x$, OLS pools all squared residuals into a single compromise variance $s^2 \approx \mathbb{E}[\sigma(X)^2] \approx 2.81^2$. Near the center $x_0 = 5.0$ ( $\sigma(5.0) = 2.45 < 2.81$ ), the constant-width pale-ice OLS band is slightly wider than the true dashed crimson envelope, giving $96.7\%$ coverage in Figure 2(b). Near the upper operating limit $x_0 = 9.5$ (vertical dotted line, $\sigma(9.5) = 4.48 \gg 2.81$ ), the true fan protrudes well outside the OLS band and empirical PI coverage drops to $78.3\%$. Notice also how the central limit theorem protects slope CI coverage ( $\approx 95\%$ – $96\%$ ) under heavy-tailed $t_3$ and skewed exponential noise at $n = 40$, whereas heteroscedasticity invalidates `vcov` slightly ( $92.6\%$ ) and prediction intervals severely.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Exact Student $t$ pivots:** Under homoscedastic Gaussian noise, $(\hat{\beta}_j - \beta_j)/\operatorname{SE}(\hat{\beta}_j) \sim t_{n - p}$ with $\operatorname{SE}(\hat{\beta}_1) = s / \sqrt{S_{xx}}$.
# - **Statistical vs. practical significance:** High measurement precision can yield tiny p-values for small physical offsets (such as Norris's $+0.212\%$ gain shift at $t = +4.93$ ); engineering decisions always compare confidence intervals against physical specification limits.
# - **Confidence bands locate the mean line; prediction bands bound single future observations:** Mean CI width scales as $\mathcal{O}(n^{-1/2})$, whereas PI width approaches $\pm z_{1-\alpha/2}\sigma > 0$ and fails markedly whenever $\sigma(x)$ varies with $x$ (repaired via weighted least squares in Part II).
#
# ### Self-Check Questions
#
# 1. **Question:** If you collect $100$ times as many measurements over the same $[0, 10]\text{ K}$ window, what happens to the width of the 95% confidence band and the 95% prediction band at $x_0 = \bar{x}$?
#
#    **Answer:** At $x_0 = \bar{x}$, $h_0 = 1/n$, so the 95% confidence width $2 q s / \sqrt{n}$ shrinks by a factor of $\approx 10$. By contrast, $\sqrt{1 + 1/n} \to 1$ and $t_{0.975, n-2} \to 1.96$, so the 95% prediction width settles near $2(1.96)\sigma$ and scarcely shrinks once $n \gtrsim 30$.
#
# 2. **Question:** Why did heavy-tailed $t_3/\sqrt{3}$ noise leave slope CI coverage near $95\%$ at $n = 40$ while lowering prediction-interval coverage to $\approx 93\%$ – $94\%$?
#
#    **Answer:** $\hat{\beta}_1$ is a weighted average of $n = 40$ errors and converges rapidly toward normality by the central limit theorem, whereas $Y_{\mathrm{new}} - \hat{y}(x_0)$ contains a *single* unaveraged draw $\varepsilon_{\mathrm{new}}$ whose heavy $t_3$ tails exceed the Gaussian $\pm 1.96\sigma$ multiplier more than $5\%$ of the time.
#
# 3. **Question:** Two laboratories calibrate identical pressure sensors with $\sigma = 0.5\text{ MPa}$: Lab A tests $x \in [0, 3]\text{ MPa}$ ( $R^2 = 0.69$ ) and Lab B tests $x \in [0, 10]\text{ MPa}$ ( $R^2 = 0.96$ ). Did Lab A use a noisier sensor?
#
#    **Answer:** No—both sensors share identical residual standard deviation $s \approx 0.5\text{ MPa}$. Lab B achieved higher $R^2$ and smaller $\operatorname{SE}(\hat{\beta}_1)$ solely because spreading $x$ over a $3.33\times$ wider range enlarged $S_{xx}$ by $(10/3)^2 \approx 11.1\times$.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Marginal $t$ tests vs. joint calibration $F$ test on NIST Norris:** Using `models.norris()`, compute separate two-sided $t$ tests for $H_0 : \beta_0 = 0$ and $H_0 : \beta_1 = 1$, then test the joint null $H_0 : [\beta_0, \beta_1]^{\top} = [0, 1]^{\top}$ via `lm.linear_hypothesis`. Compute the sampling correlation $\operatorname{Corr}(\hat{\beta}_0, \hat{\beta}_1)$ from `r["vcov"]`, plot the 95% joint confidence ellipse around $(\hat{\beta}_0, \hat{\beta}_1)$, and explain why the joint p-value differs from the product of the marginal p-values.
# 2. **Design-span scaling of precision vs. coverage invariance:** Simulate $1500$ replications of $y = 3 + 0.8 x + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, 1)$ with $n = 20$ uniform predictors on $[0, 1]$ versus $[0, 10]$. Compare average $\operatorname{SE}(\hat{\beta}_1)$, average 95% PI width at the interval midpoint, 95% slope CI coverage, and 95% midpoint PI coverage, explaining algebraically why $\operatorname{SE}(\hat{\beta}_1)$ scales by $10\times$ while coverage remains $0.95$.
# 3. **Pointwise confidence and prediction intervals from scratch:** Write a pure-NumPy function using `sf.t_ppf` that takes an `lm.fit` dictionary and query vector `x_new` and returns `mean`, `se_mean`, `se_pred`, `ci`, and `pi` via $h_0 = 1/n + (x_0 - \bar{x})^2 / S_{xx}$. Verify agreement to `< 1e-12` against `lm.predict` on the 25-point dilatometer dataset at $x_0 \in \{2.0, 5.0, 15.0\}\text{ K}$, and report the fraction $h_0 / (1 + h_0)$ of total prediction variance contributed by line-estimation uncertainty at each query point.
#
# [Worked Solutions](../solutions/01_solutions.ipynb)
