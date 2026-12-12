# %% [markdown]
# # 11 · Robust and Quantile Regression
#
# Ordinary least squares weights each observation's influence in proportion to its residual, allowing a single mistyped decimal point or transient sensor spike to dominate slope estimates and inflate standard errors. Robust M-estimation replaces quadratic loss with bounded-influence Huber or redescending Tukey biweight objectives solved by iteratively reweighted least squares (IRLS), while quantile regression replaces the conditional mean altogether by modelling conditional percentiles through asymmetric check loss. This chapter derives M-estimators, breakdown limits, and continuation majorisation–minimisation (MM) quantile regression from first principles, verifies both solvers in pure NumPy, maps conditional dispersion fans under monotonic heteroscedasticity, and diagnoses a ten-fold transcription fault in enzyme kinetics data.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part III: Regularisation, Robustness, and GLMs
# **Prerequisites:** [Chapter 04](04_diagnostics_residuals_leverage_influence.ipynb) (leverage and studentised residuals) and [Chapter 05](05_heteroscedasticity_wls_and_robust_errors.ipynb) (weighted least squares).
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive** IRLS weight functions and Huber H1 finite-sample covariance matrices for monotone (Huber) and redescending (Tukey biweight) M-estimators scaled by the normal-consistent median absolute deviation (MAD).
# 2. **Implement** both IRLS Huber M-estimation and Hunter–Lange continuation MM quantile regression from scratch in NumPy and verify machine-precision agreement against `engregress.robust`.
# 3. **Distinguish** vertical response outliers from high-leverage predictor outliers using breakdown experiments (`robust.breakdown_demo`), pairwise-median Theil–Sen slopes, and hat-matrix diagnostics.
# 4. **Estimate** conditional quantile fans across heteroscedastic operating regimes and audit gross measurement typos in nonlinear kinetic assays (`enzyme.csv`).
#
# ### Engineering Context
#
# Experimental engineering records rarely obey textbook Gaussian tails: automated data loggers drop decimal points, optical probes saturate transiently, and material strength specifications care about the lower 10th-percentile design envelope rather than the average specimen. Robust and quantile estimators separate bulk physical trends from gross vertical contamination while directly quantifying tail behaviour when scatter widens across an operating window.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# ### 2.1 M-Estimation, IRLS Weights, and Huber's H1 Covariance
#
# For a linear model $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ with $\mathbf{X} \in \mathbb{R}^{n \times p}$, an M-estimator (Huber, 1981) minimises a symmetric, scale-normalised loss $\sum_{i=1}^n \rho(e_i / s)$ with residuals $e_i = y_i - \mathbf{x}_i^{\top}\boldsymbol{\beta}$ and robust residual scale estimated by the normal-consistent median absolute deviation:
#
# $$
# s = \frac{\operatorname{median}_{1 \le i \le n} \lvert e_i - \operatorname{median}(\mathbf{e}) \rvert}{\Phi^{-1}(0.75)}, \qquad \Phi^{-1}(0.75) \approx 0.674490.
# $$
#
# Differentiating with respect to $\boldsymbol{\beta}$ at fixed scale $s$ and writing $\psi(u) = \rho'(u)$ and $w(u) = \psi(u) / u$ converts the estimating equations $\sum_{i=1}^n \psi(u_i)\mathbf{x}_i = \mathbf{0}$ into weighted normal equations $\mathbf{X}^{\top}\mathbf{W}(\boldsymbol{\beta})(\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) = \mathbf{0}$ with $u_i = e_i / s$:
#
# - **Huber monotone estimator ( $c = 1.345$, 95% asymptotic efficiency at the normal model):**
#
# $$
# \psi_{\mathrm{H}}(u) = \max(-c, \min(c, u)), \qquad w_{\mathrm{H}}(u) = \begin{cases} 1, & \lvert u \rvert \le c, \\ c / \lvert u \rvert, & \lvert u \rvert > c. \end{cases}
# $$
#
# - **Tukey redescending biweight ( $c = 4.685$, 95% normal efficiency, initialised from the convex Huber fit):**
#
# $$
# \psi_{\mathrm{T}}(u) = u\left(1 - \frac{u^2}{c^2}\right)^2 \mathbb{I}\{\lvert u \rvert \le c\}, \qquad w_{\mathrm{T}}(u) = \begin{cases} \left(1 - u^2 / c^2\right)^2, & \lvert u \rvert \le c, \\ 0, & \lvert u \rvert > c. \end{cases}
# $$
#
# Notice that Huber down-weights extreme residuals as $1 / \lvert u_i \rvert$ (bounding their influence without discarding them), whereas Tukey assigns *exact zero weight* beyond $4.685$ robust standard deviations. Standard errors follow Huber's finite-sample-corrected **H1 covariance** with the $(n - p)$ denominator (matching `statsmodels` RLM `cov="H1"` and reducing identically to OLS $s_{\mathrm{OLS}}^2 (\mathbf{X}^{\top}\mathbf{X})^{-1}$ as $c \to \infty$ ):
#
# $$
# \widehat{\operatorname{Cov}}_{\mathrm{H1}}(\hat{\boldsymbol{\beta}}) = \kappa^2 s^2 \frac{\frac{1}{n - p}\sum_{i=1}^n \psi(u_i)^2}{(\bar{\psi}')^2} (\mathbf{X}^{\top}\mathbf{X})^{-1}, \qquad \kappa = 1 + \frac{p}{n}\frac{\operatorname{Var}(\psi'(u))}{(\bar{\psi}')^2}, \qquad \bar{\psi}' = \frac{1}{n}\sum_{i=1}^n \psi'(u_i).
# $$
#
# ### 2.2 Breakdown Point, Theil–Sen Slopes, and Conditional Quantile Regression
#
# The finite-sample **breakdown point** is the smallest contamination fraction capable of driving an estimator arbitrarily far from its clean value. OLS has breakdown point $1/n \to 0$. In simple regression, the **Theil–Sen estimator** takes the median of all distinct pairwise slopes:
#
# $$
# \hat{\beta}_{1,\mathrm{TS}} = \operatorname{median}_{i < j, x_i \neq x_j} \left( \frac{y_j - y_i}{x_j - x_i} \right), \qquad \hat{\beta}_{0,\mathrm{TS}} = \operatorname{median}_{1 \le i \le n} \left(y_i - \hat{\beta}_{1,\mathrm{TS}} x_i\right),
# $$
#
# achieving breakdown point $1 - 1/\sqrt{2} \approx 29.3\%$. Crucially, M-estimators weight *residuals* $e_i$ rather than predictor leverage $h_{ii}$, so outliers in $\mathbf{x}$ (bad leverage points) still break unguarded M-estimators unless screened via the hat matrix.
#
# For any target quantile $\tau \in (0, 1)$, **quantile regression** (Koenker and Bassett, 1978) models the conditional $\tau$ quantile $Q_{\tau}(Y \mid \mathbf{x}) = \mathbf{x}^{\top}\boldsymbol{\beta}(\tau)$ by minimising the asymmetric check loss:
#
# $$
# \hat{\boldsymbol{\beta}}(\tau) = \arg\min_{\boldsymbol{\beta} \in \mathbb{R}^p} \sum_{i=1}^n \rho_{\tau}(y_i - \mathbf{x}_i^{\top}\boldsymbol{\beta}), \qquad \rho_{\tau}(e) = e\left(\tau - \mathbb{I}\{e < 0\}\right) = \frac{1}{2}\lvert e \rvert + \left(\tau - \frac{1}{2}\right)e,
# $$
#
# where $\tau = 0.5$ recovers least absolute deviations (LAD, conditional median regression). Following Hunter and Lange (2000), replacing $\lvert e \rvert$ by a smoothed continuation sequence $\varepsilon_k > 0$ majorises $\rho_{\tau}(e)$ at iterate $\boldsymbol{\beta}^{(m)}$ via quadratic weighted least squares with weights and shifted pseudo-responses:
#
# $$
# w_i^{(m)} = \frac{1}{2\left(\varepsilon_k + \lvert e_i^{(m)} \rvert\right)}, \qquad \tilde{y}_i^{(m)} = y_i + (2\tau - 1)\left(\varepsilon_k + \lvert e_i^{(m)} \rvert\right).
# $$
#
# Under a Gaussian heteroscedastic model $Y = \beta_0^{\ast} + \beta_1^{\ast} x + (a + b x)\varepsilon$ with $\varepsilon \sim \mathcal{N}(0, 1)$ and $a + b x > 0$ on $x \in [0, 4]$, the theoretical conditional $\tau$ quantile line is exact and linear:
#
# $$
# Q_{\tau}(Y \mid X = x) = \left(\beta_0^{\ast} + a \Phi^{-1}(\tau)\right) + \left(\beta_1^{\ast} + b \Phi^{-1}(\tau)\right)x.
# $$
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $e_i, u_i$ | Raw residual $y_i - \mathbf{x}_i^{\top}\boldsymbol{\beta}$ and MAD-standardised residual $e_i / s$ | $[y]$, dimensionless |
# | $s$ | Normal-consistent MAD scale $\operatorname{MAD}(\mathbf{e}) / \Phi^{-1}(0.75)$ | $[y]$ |
# | $c$ | Tuning cutoff ( $1.345$ for Huber; $4.685$ for Tukey biweight) | Dimensionless |
# | $\psi(u), w(u)$ | Score influence function $\rho'(u)$ and IRLS weight $\psi(u) / u$ | Dimensionless |
# | $\kappa$ | Huber finite-sample correction factor $1 + (p/n)\operatorname{Var}(\psi')/(\bar{\psi}')^2$ | Dimensionless |
# | $\tau$ | Target conditional quantile probability | Dimensionless in $(0, 1)$ |
# | $\rho_{\tau}(e)$ | Asymmetric check loss $e(\tau - \mathbb{I}\{e < 0\})$ | $[y]$ |
# | $\varepsilon_k$ | Continuation smoothing parameter in Hunter–Lange MM majorisation | $[y]$ |

# %%
from engregress import datasets, models
from engregress import linear as lm
from engregress import nonlinear as nl
from engregress import robust as rb
from engregress import special as sf

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `engregress.robust`, we build both core solvers from scratch in pure NumPy:
#
# 1. **IRLS Huber M-estimator** with exact MAD rescaling and the $(n - p)$ finite-sample H1 covariance matrix on an outlier-contaminated dataset (`n = 80`, 6 points shifted by $+25$ ).
# 2. **Hunter–Lange continuation MM quantile solver** across a 9-stage geometric $\varepsilon_k$ schedule on a monotonically heteroscedastic dataset over $x \in [0, 4]$ at $\tau = 0.90$.

# %%
d_cont = models.contaminated(80, R(0), n_outliers=6, shift=25.0)
X_cont, y_cont = lm.design(d_cont["x"]), d_cont["y"]


def huber_irls_np(X: np.ndarray, y: np.ndarray, c: float = 1.345, tol: float = 1e-9) -> dict:
    """From-scratch IRLS Huber M-estimator with exact H1 (n - p) covariance."""
    n, p = X.shape
    q75 = float(sf.norm_ppf(0.75))
    ls0 = lm.solve_ls(X, y)
    b = ls0["coef"].copy()
    for _ in range(200):
        e = y - X @ b
        s = float(np.median(np.abs(e - np.median(e))) / q75)
        u = e / s
        w = np.where(np.abs(u) <= c, 1.0, c / np.maximum(np.abs(u), 1e-300))
        b_new = lm.wls(X, y, np.maximum(w, 1e-12))["coef"]
        if float(np.max(np.abs(b_new - b))) < tol * (1.0 + float(np.max(np.abs(b)))):
            b = b_new
            break
        b = b_new
    e = y - X @ b
    s = float(np.median(np.abs(e - np.median(e))) / q75)
    u = e / s
    w = np.where(np.abs(u) <= c, 1.0, c / np.maximum(np.abs(u), 1e-300))
    psi = u * w
    psi_p = (np.abs(u) <= c).astype(float)
    m_bar = float(np.mean(psi_p))
    k_corr = 1.0 + (p / n) * float(np.var(psi_p)) / (m_bar**2)
    vcov = (k_corr**2) * (s**2) * (float(np.sum(psi**2)) / (n - p)) / (m_bar**2) * ls0["XtX_inv"]
    return {"coef": b, "se": np.sqrt(np.diag(vcov)), "vcov": vcov, "scale": s}


def quantile_mm_np(X: np.ndarray, y: np.ndarray, tau: float = 0.90, tol: float = 1e-11, eps: float = 1e-9) -> dict:
    """From-scratch Hunter-Lange (2000) continuation MM quantile regression."""
    y_scale = max(float(np.std(y)), float(np.max(np.abs(y))), 1e-300)
    b = lm.fit(X, y)["coef"].copy()
    schedule = np.geomspace(1e-1 * y_scale, eps * y_scale, 9)
    shift = 2.0 * tau - 1.0
    for eps_cur in schedule:
        stage_tol = max(tol, 1e-3 * (eps_cur / y_scale))
        for _ in range(200):
            e = y - X @ b
            denom = eps_cur + np.abs(e)
            w = 0.5 / denom
            y_pseudo = y + shift * denom
            b_new = lm.wls(X, y_pseudo, w)["coef"]
            err = float(np.max(np.abs(b_new - b)))
            b = b_new
            if err < stage_tol * (y_scale + float(np.max(np.abs(b)))):
                break
    e = y - X @ b
    loss = float(np.sum(np.where(e > 0.0, tau * e, (tau - 1.0) * e)))
    return {"coef": b, "loss": loss}


man_hub = huber_irls_np(X_cont, y_cont)
ref_hub = rb.m_estimate(X_cont, y_cont, "huber")

het_data = models.heteroscedastic(220, R(3), beta=(1.0, 2.0), sd_fn=lambda t: 0.3 + 0.8 * np.abs(t), domain=(0.0, 4.0))
X_het, y_het = lm.design(het_data["x"]), het_data["y"]
man_q90 = quantile_mm_np(X_het, y_het, tau=0.90)
ref_q90 = rb.quantile(X_het, y_het, tau=0.90)

err_hub_b = float(np.max(np.abs(man_hub["coef"] - ref_hub["coef"])))
err_hub_se = float(np.max(np.abs(man_hub["se"] - ref_hub["se"])))
err_q90_b = float(np.max(np.abs(man_q90["coef"] - ref_q90["coef"])))
err_q90_loss = abs(man_q90["loss"] - ref_q90["loss"])

assert err_hub_b < 1e-12, f"Huber IRLS coef mismatch: {err_hub_b}"
assert err_hub_se < 1e-12, f"Huber H1 SE mismatch: {err_hub_se}"
assert err_q90_b < 1e-11, f"Quantile MM coef mismatch: {err_q90_b}"
assert err_q90_loss < 1e-10, f"Quantile check-loss mismatch: {err_q90_loss}"

print(f"Huber IRLS vs rb.m_estimate: max |d_coef| = {err_hub_b:.2e}, max |d_H1_SE| = {err_hub_se:.2e}")
print(f"Quantile MM (tau = 0.90) vs rb.quantile: max |d_coef| = {err_q90_b:.2e}, |d_loss| = {err_q90_loss:.2e}")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Non-convexity of redescending M-estimators:** Tukey's biweight objective has flat plateaux beyond $\lvert u \rvert > 4.685$ and can trap IRLS in spurious local minima if started from outlier-corrupted OLS. Always warm-start redescending estimators from a globally convex estimator such as Huber (`rb.m_estimate(..., "tukey")` does this automatically).
# 2. **Zero-residual collapse in naive quantile IRLS:** Directly setting $w_i = 1 / (2\lvert e_i \rvert)$ divides by zero as soon as the fitted hyperplane interpolates $p$ exact data points (a necessary optimality property of check-loss vertices). Graduated continuation $\varepsilon_k \downarrow 10^{-9} s_y$ maintains finite weights until the active vertex is locked in.
# 3. **Symmetric domains mask linear quantile fans:** If heteroscedastic spread is symmetric around $x = 0$, e.g. $\sigma(x) = 0.3 + 0.8\lvert x \rvert$ on $[-2, 2]$, the true conditional $\tau$ quantile curve is V-shaped rather than a straight line, causing linear quantile fits to appear nearly parallel. Linear quantile regression requires monotonic conditional quantiles (such as $x \in [0, 4]$ below) or basis expansions in $x$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### 4.1 Vertical Outliers, Breakdown Limits, and Monotonic Quantile Fans
#
# We first compare OLS, Huber, Tukey biweight, and LAD on the contaminated benchmark ( $y = 1 + 2x + \varepsilon$ with 6 of 80 observations shifted by $+25$ ), and evaluate empirical breakdown across contamination fractions from $0\%$ to $45\%$ (`rb.breakdown_demo`). Next, on the monotonically heteroscedastic domain $x \in [0, 4]$ with $\sigma(x) = 0.3 + 0.8x$, we fit $\tau \in \{0.10, 0.25, 0.50, 0.75, 0.90\}$ and verify strictly increasing fan slopes against the analytical population slopes $2 + 0.8\Phi^{-1}(\tau)$.

# %%
fit_ols_c = lm.fit(X_cont, y_cont)
fit_hub_c = rb.m_estimate(X_cont, y_cont, "huber")
fit_tuk_c = rb.m_estimate(X_cont, y_cont, "tukey")
fit_lad_c = rb.lad(X_cont, y_cont)
fit_ts_c = rb.theil_sen(d_cont["x"], y_cont)

est_rows = [
    ("OLS (quadratic loss)", fit_ols_c["coef"][0], fit_ols_c["coef"][1], fit_ols_c["se"][1]),
    ("Huber M-est. (c = 1.345)", fit_hub_c["coef"][0], fit_hub_c["coef"][1], fit_hub_c["se"][1]),
    ("Tukey biweight (c = 4.685)", fit_tuk_c["coef"][0], fit_tuk_c["coef"][1], fit_tuk_c["se"][1]),
    ("LAD median (tau = 0.50)", fit_lad_c["coef"][0], fit_lad_c["coef"][1], float("nan")),
    ("Theil-Sen pairwise median", fit_ts_c["intercept"], fit_ts_c["slope"], float("nan")),
]
print("Contaminated benchmark (n = 80, 6 vertical outliers shifted +25; true beta = [1.0, 2.0]):")
table(est_rows, ["Estimator", "Intercept", "Slope", "Slope SE"], fmt="%.4f")

assert abs(fit_tuk_c["coef"][1] - 2.0) < 0.08, "Tukey biweight should recover true slope ~ 2.0"
assert fit_tuk_c["se"][1] < 0.25 * fit_ols_c["se"][1], "Robust H1 SE should be > 4x smaller than outlier-inflated OLS SE"
assert int(np.sum(fit_tuk_c["weights"] == 0.0)) == 6, "Tukey biweight must assign exact zero weight to the 6 shifted outliers"

# Breakdown experiment across 0%..40% upward-shifted vertical contamination
g_bd = R(1)
x_bd = g_bd.uniform(0.0, 10.0, 100)
y_bd = 1.0 + 2.0 * x_bd + g_bd.normal(size=100)
X_bd = lm.design(x_bd)
fracs = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.40])
bd_rows = []
for nm, fn in (
    ("OLS", lambda A, b: lm.fit(A, b)["coef"][1]),
    ("Huber", lambda A, b: rb.m_estimate(A, b, "huber")["coef"][1]),
    ("Tukey", lambda A, b: rb.m_estimate(A, b, "tukey")["coef"][1]),
    ("Theil-Sen", lambda A, b: rb.theil_sen(A[:, 1], b)["slope"]),
):
    sl = rb.breakdown_demo(X_bd, y_bd, fn, lambda ys, r_: ys + 30.0, fracs, R(2))
    bd_rows.append((nm, *sl))
print("\nSlope drift under vertical +30 contamination fraction (truth = 2.00):")
table(bd_rows, ["Estimator"] + [f"{int(round(100 * f))}%" for f in fracs], fmt="%.3f")

# Monotonic heteroscedastic quantile fan on x in [0, 4]
taus = (0.10, 0.25, 0.50, 0.75, 0.90)
q_fits = {tau: rb.quantile(X_het, y_het, tau) for tau in taus}
q_rows = []
for tau in taus:
    z_tau = float(sf.norm_ppf(tau))
    b0_th = 1.0 + 0.3 * z_tau
    b1_th = 2.0 + 0.8 * z_tau
    c_hat = q_fits[tau]["coef"]
    q_rows.append((tau, b0_th, c_hat[0], b1_th, c_hat[1]))

print("\nMonotonic heteroscedastic quantile fan on x in [0, 4] (sigma(x) = 0.3 + 0.8 x, n = 220):")
table(q_rows, ["Quantile tau", "Theory b0(tau)", "Fitted b0(tau)", "Theory b1(tau)", "Fitted b1(tau)"], fmt="%.3f")

fitted_q_slopes = [float(q_fits[t]["coef"][1]) for t in taus]
assert all(fitted_q_slopes[k] < fitted_q_slopes[k + 1] for k in range(len(taus) - 1)), (
    f"Quantile slopes must strictly fan out with tau on [0, 4], got {fitted_q_slopes}"
)
assert fitted_q_slopes[-1] - fitted_q_slopes[0] > 1.5, "90th vs 10th percentile slope spread must exceed 1.5"

# %% [markdown]
# ### 4.2 Auditing the Mistyped Replicate in `enzyme.csv`
#
# Robust concepts extend directly to nonlinear models. In `enzyme.csv` at $T = 25\ ^\circ\text{C}$ ( $n = 24$ initial reaction-rate measurements across 8 substrate concentrations with 3 replicates each), one replicate was mistyped by a factor of ten. Fitting `nonlinear.michaelis_menten` to all 24 points distorts $\hat{V}_{\max}$ and $\hat{K}_m$ and triples $\hat{\sigma}$, whereas inspecting standardised residuals against replicate neighbours immediately isolates the decimal-point transcription error so it can be documented and excluded.

# %%
ez_df = pd.read_csv(datasets.path("enzyme.csv"), comment="#")
e25 = ez_df[ez_df["temp_C"] == 25.0]
s_25 = e25["substrate_mM"].to_numpy(float)
v_25 = e25["rate"].to_numpy(float)

fit_mm_raw = nl.fit(nl.michaelis_menten, s_25, v_25, nl.start_michaelis_menten(s_25, v_25))
z_mm = fit_mm_raw["resid"] / fit_mm_raw["sigma"]
bad_idx = int(np.argmax(np.abs(z_mm)))
sib_mask = (s_25 == s_25[bad_idx]) & (np.arange(len(s_25)) != bad_idx)
sib_rates = v_25[sib_mask]

keep_mask = np.arange(len(s_25)) != bad_idx
fit_mm_clean = nl.fit(nl.michaelis_menten, s_25[keep_mask], v_25[keep_mask], fit_mm_raw["coef"])

mm_rows = [
    ("Raw 24-pt fit (with x10 typo)", fit_mm_raw["coef"][0], fit_mm_raw["se"][0], fit_mm_raw["coef"][1], fit_mm_raw["se"][1], fit_mm_raw["sigma"]),
    ("Screened 23-pt fit (typo removed)", fit_mm_clean["coef"][0], fit_mm_clean["se"][0], fit_mm_clean["coef"][1], fit_mm_clean["se"][1], fit_mm_clean["sigma"]),
]
print(
    f"Flagged observation #{bad_idx} at S = {s_25[bad_idx]:.2f} mM: rate = {v_25[bad_idx]:.4f} umol/min "
    f"(z = {z_mm[bad_idx]:.2f}; sibling replicates = {sib_rates.round(4).tolist()})\n"
)
table(mm_rows, ["Dataset (25 C; truth Vmax=1.80, Km=0.45)", "Vmax", "SE(Vmax)", "Km (mM)", "SE(Km)", "Resid. SD"], fmt="%.4f")

assert z_mm[bad_idx] > 4.0, "Mistyped x10 replicate must produce a > 4-sigma residual"
assert abs(fit_mm_clean["coef"][0] - 1.80) < 0.08 and abs(fit_mm_clean["coef"][1] - 0.45) < 0.06
assert fit_mm_clean["sigma"] < 0.15 * fit_mm_raw["sigma"], "Removing the x10 typo should drop residual SD by > 6x"

# %%
# Figure 1: Contaminated regression fits and Huber vs Tukey IRLS weight curves
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

out_idx = d_cont["outliers"]
in_mask = np.ones(len(y_cont), dtype=bool)
in_mask[out_idx] = False
xx_c = np.linspace(0.0, 10.0, 100)

ax1.scatter(d_cont["x"][in_mask], y_cont[in_mask], s=18, color="#666666", alpha=0.8, label="Clean data (74)")
ax1.scatter(d_cont["x"][out_idx], y_cont[out_idx], s=30, marker="^", color=COLORS["crimson"], label="Shifted +25 (6)", zorder=4)
ax1.plot(xx_c, fit_ols_c["coef"][0] + fit_ols_c["coef"][1] * xx_c, "--", color=COLORS["coral"], lw=1.6, label=f"OLS (slope {fit_ols_c['coef'][1]:.2f})")
ax1.plot(xx_c, fit_hub_c["coef"][0] + fit_hub_c["coef"][1] * xx_c, "-.", color=COLORS["cerulean"], lw=1.6, label=f"Huber (slope {fit_hub_c['coef'][1]:.2f})")
ax1.plot(xx_c, fit_tuk_c["coef"][0] + fit_tuk_c["coef"][1] * xx_c, "-", color=COLORS["cobalt"], lw=1.8, label=f"Tukey (slope {fit_tuk_c['coef'][1]:.2f})")
ax1.set_xlabel(r"Predictor $x$ (-)")
ax1.set_ylabel(r"Response $y$ (-)")
ax1.legend(loc="upper left", fontsize=7.3)
panel_label(ax1, "(a)", x=0.86, y=0.16)

u_grid = np.linspace(-8.0, 28.0, 500)
ax2.plot(u_grid, rb.huber_weights(u_grid, 1.345), "-.", color=COLORS["cerulean"], lw=1.6, label="Huber $w_{\\mathrm{H}}(u)$")
ax2.plot(u_grid, rb.tukey_weights(u_grid, 4.685), "-", color=COLORS["cobalt"], lw=1.7, label="Tukey $w_{\\mathrm{T}}(u)$")
u_emp = fit_tuk_c["resid"] / fit_tuk_c["scale"]
ax2.scatter(u_emp[in_mask], fit_tuk_c["weights"][in_mask], s=16, color="#444444", zorder=3)
ax2.scatter(u_emp[out_idx], fit_tuk_c["weights"][out_idx], s=28, marker="^", color=COLORS["crimson"], zorder=4, label="6 outliers ($w=0$)")
ax2.set_xlabel(r"Scaled residual $u_i = e_i / s$ (-)")
ax2.set_ylabel(r"IRLS weight $w(u_i)$ (-)")
ax2.set_xlim(-6.0, 28.0)
ax2.set_ylim(-0.06, 1.12)
ax2.legend(loc="center right", fontsize=7.4)
panel_label(ax2, "(b)", x=0.86, y=0.95)

show_figure(fig, "ch11_m_estimation_and_weights")

# %%
# Figure 2: Monotonic conditional quantile fan on [0, 4] and enzyme kinetics outlier audit
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

xx_h = np.linspace(0.0, 4.0, 100)
q_cols = palette(len(taus))
ax1.scatter(het_data["x"], y_het, s=13, color="#888888", alpha=0.55)
for tau, col in zip(taus, q_cols):
    c_q = q_fits[tau]["coef"]
    ls_q = "-" if tau in (0.10, 0.50, 0.90) else "--"
    lw_q = 1.7 if tau in (0.10, 0.50, 0.90) else 1.25
    ax1.plot(xx_h, c_q[0] + c_q[1] * xx_h, ls=ls_q, color=col, lw=lw_q, label=rf"$\tau={tau:.2f}$ ($b_1={c_q[1]:.2f}$)")

ax1.set_xlabel(r"Operating variable $x$ (-)")
ax1.set_ylabel(r"Response $y$ (-)")
ax1.set_xlim(-0.12, 4.15)
ax1.set_ylim(-3.5, 19.5)
ax1.legend(loc="upper left", fontsize=7.1)
panel_label(ax1, "(a)", x=0.86, y=0.16)

s_dense = np.linspace(0.0, 6.6, 200)
ax2.scatter(s_25[keep_mask], v_25[keep_mask], s=22, color="#444444", label="23 valid assays", zorder=3)
ax2.scatter([s_25[bad_idx]], [v_25[bad_idx]], s=42, marker="X", color=COLORS["crimson"], label="x10 typo (S=0.4)", zorder=5)
ax2.plot(s_dense, nl.michaelis_menten(fit_mm_raw["coef"], s_dense), "--", color=COLORS["coral"], lw=1.5, label="Raw 24-pt fit")
ax2.plot(s_dense, nl.michaelis_menten(fit_mm_clean["coef"], s_dense), "-", color=COLORS["cobalt"], lw=1.8, label="Screened 23-pt fit")
ax2.set_xlabel(r"Substrate concentration $S$ ($\mathrm{mM}$)")
ax2.set_ylabel(r"Initial rate $v$ ($\mathrm{\mu mol\ min^{-1}}$)")
ax2.set_xlim(-0.2, 6.7)
ax2.set_ylim(-0.3, 9.2)
ax2.legend(loc="upper right", fontsize=7.3)
panel_label(ax2, "(b)", x=0.86, y=0.52)

show_figure(fig, "ch11_quantile_fan_and_enzyme")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a)–(b) — Monotone vs. redescending M-estimation (`Tier 2` synthetic recovery):** In panel `(a)`, the six crimson triangles shifted by $+25$ pull the dashed coral OLS line upward (intercept $3.78$, slope $1.82$, slope SE $0.255$ ). Huber's monotone weight curve $1.345 / \lvert u \rvert$ in panel `(b)` limits their pull, while Tukey's redescending biweight assigns $w_{\mathrm{T}}(u_i) = 0$ to all six points near $u_i \approx 24$, recovering the clean slope $1.968 \pm 0.038$.
# - **Figure 2(a) — Monotonic conditional quantile fan (`domain = (0, 4)`):** Because noise standard deviation $\sigma(x) = 0.3 + 0.8x$ grows linearly across $x \in [0, 4]$, the five fitted quantile lines fan out cleanly from $\hat{\beta}_1(0.10) = 1.15$ (plum lower 10th-percentile envelope) through $\hat{\beta}_1(0.50) = 2.06$ (cerulean median) to $\hat{\beta}_1(0.90) = 2.76$ (carmine upper 90th-percentile envelope), closely tracking the theoretical Gaussian slopes $2 + 0.8\Phi^{-1}(\tau)$.
# - **Figure 2(b) — Auditing a gross error in `enzyme.csv` ( $25\ ^\circ\text{C}$ ):** One replicate at $S = 0.40\text{ mM}$ reads $8.654\ \mu\text{mol min}^{-1}$ while its two replicate neighbours read $0.833$ and $0.725\ \mu\text{mol min}^{-1}$. Including the decimal-point error pulls the dashed coral Michaelis–Menten curve upward across low concentrations ( $\hat{K}_m = 0.133\text{ mM}$ vs. truth $0.45\text{ mM}$ ); documenting and removing that single point restores the cobalt curve ( $\hat{V}_{\max} = 1.789$, $\hat{K}_m = 0.438\text{ mM}$, $\hat{\sigma} = 0.0653$ ).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Bounded vs. redescending influence:** Huber M-estimation is globally convex and down-weights vertical outliers without deleting them; Tukey's biweight completely rejects gross vertical outliers beyond $4.685 s$ once warm-started from Huber.
# - **M-estimation does not guard predictor leverage:** Outliers in $\mathbf{x}$ bend the fitted hyperplane toward themselves, shrinking their own residuals $e_i$ and escaping residual-based down-weighting; always screen $h_{ii}$ first.
# - **Quantile regression reveals dispersion structure:** Conditional quantiles $\hat{\boldsymbol{\beta}}(\tau)$ directly estimate design percentiles (such as 10th-percentile minimum strength or 90th-percentile peak load) without assuming Gaussian or homoscedastic errors.
#
# ### Self-Check Questions
#
# 1. **Question:** Why must the residual scale $s$ inside IRLS M-estimation be estimated by the normal-consistent MAD rather than the sample standard deviation of residuals?
#    **Answer:** The sample standard deviation has zero breakdown point: a single $+25$ outlier inflates $\hat{\sigma}$, shrinking $u_i = e_i / \hat{\sigma}$ back inside the cutoff $c$ and masking the very outlier IRLS is meant to down-weight. The MAD has a $50\%$ breakdown point and dividing by $\Phi^{-1}(0.75) \approx 0.6745$ makes it consistent for $\sigma$ under normal errors.
#
# 2. **Question:** Under what circumstance should an outlier be explicitly removed and documented rather than left to an automatic robust estimator?
#    **Answer:** When independent physical or replicate evidence proves an unambiguous recording or instrument fault — such as the $\times 10$ decimal-point error at $S = 0.4\text{ mM}$ in `enzyme.csv` or the psi-unit entries in `concrete.csv`. Automatic robust fits serve as diagnostics and safeguards when tail contamination cannot be traced to a specific transcription mistake.
#
# 3. **Question:** Why do the fitted quantile slopes $\hat{\beta}_1(\tau)$ increase with $\tau$ when $\sigma(x) = 0.3 + 0.8x$ on $x \in [0, 4]$?
#    **Answer:** Because $Q_{\tau}(Y \mid X = x) = \mu(x) + \Phi^{-1}(\tau)\sigma(x) = (1 + 0.3\Phi^{-1}(\tau)) + (2 + 0.8\Phi^{-1}(\tau))x$; for $\tau > 0.5$, $\Phi^{-1}(\tau) > 0$ adds to the mean slope $2$, whereas for $\tau < 0.5$, $\Phi^{-1}(\tau) < 0$ subtracts from $2$.

# %% [markdown]
# ## 6. Exercises
#
# 1. **High-leverage contamination vs. hat-matrix screening:** Generate $n = 60$ clean observations from $y = 1 + 2x + \varepsilon$ on $x \in [0, 10]$ (`R(0)`) and append three high-leverage bad points at $x \in \{30.0, 30.5, 31.0\}$ shifted $-35$ units below the true line. Compare the fitted slopes of OLS, Huber, Tukey biweight, and Theil–Sen, explain why leverage defeats Huber (and when it also defeats Tukey), then flag observations exceeding the leverage threshold $h_{ii} > 2p / n$ and refit OLS on the screened sample.
# 2. **Specification quantiles for concrete compressive strength (`concrete.csv`):** On the cleaned `concrete.csv` dataset (removing duplicates, `strength_MPa >= 1000`, and `water_cement <= 0`), fit conditional quantile regressions of `strength_MPa` on $\ln(\text{age})$ and $(\text{w/c} - 0.5)$ at $\tau \in \{0.10, 0.25, 0.50, 0.75, 0.90\}$ alongside OLS. Compare how the water–cement sensitivity $\hat{\beta}_{\mathrm{w/c}}(\tau)$ varies from lower to upper quantiles and explain why structural design codes specify the $\tau = 0.10$ (or $\tau = 0.05$ ) characteristic curve.
# 3. **Implement Theil–Sen from scratch and bootstrap its standard error:** Write a pure-NumPy function computing all distinct pairwise slopes $(y_j - y_i)/(x_j - x_i)$ via `np.triu_indices` (handling tied $x$ values safely during resampling), verify exact agreement with `rb.theil_sen` on the leverage-contaminated dataset from Exercise 1, and estimate its slope standard error via 600 pairs-bootstrap replicates (`resampling.bootstrap`).
#
# [Worked Solutions](../solutions/11_solutions.ipynb)
