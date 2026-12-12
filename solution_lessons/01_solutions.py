# %% [markdown]
# # Solutions · 01 — Simple Linear Regression and Statistical Inference: Uncertainty, Bands, and Coverage
#
# Worked quantitative solutions to the exercises in [Chapter 01](../notebooks/01_simple_regression_and_inference.ipynb). Attempt each problem independently before consulting the derivations, verification code, and figures below.

# %%
from engregress import linear as lm
from engregress import models
from engregress import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Using `models.norris()`, compute separate two-sided $t$ tests for $H_0 : \beta_0 = 0$ and $H_0 : \beta_1 = 1$, then test the joint null $H_0 : [\beta_0, \beta_1]^{\top} = [0, 1]^{\top}$ via `lm.linear_hypothesis`. Compute the sampling correlation $\operatorname{Corr}(\hat{\beta}_0, \hat{\beta}_1)$ from `r["vcov"]`, plot the 95% joint confidence ellipse around $(\hat{\beta}_0, \hat{\beta}_1)$, and explain why the joint p-value differs from the product of the marginal p-values.

# %%
nr = models.norris()
fit_nr = lm.fit(lm.design(nr["x"]), nr["y"], names=["intercept", "slope"])
df_nr = fit_nr["df_resid"]

t_int = float(fit_nr["coef"][0] / fit_nr["se"][0])
p_int = float(2.0 * sf.t_sf(abs(t_int), df_nr))
t_slp = float((fit_nr["coef"][1] - 1.0) / fit_nr["se"][1])
p_slp = float(2.0 * sf.t_sf(abs(t_slp), df_nr))
joint_nr = lm.linear_hypothesis(fit_nr, np.eye(2), [0.0, 1.0])

corr_b0_b1 = float(fit_nr["vcov"][0, 1] / math.sqrt(fit_nr["vcov"][0, 0] * fit_nr["vcov"][1, 1]))

ex1_rows = [
    ("Marginal H0: beta_0 = 0 (t, df=34)", f"t = {t_int:+.4f}", f"{p_int:.4e}"),
    ("Marginal H0: beta_1 = 1 (t, df=34)", f"t = {t_slp:+.4f}", f"{p_slp:.4e}"),
    ("Joint H0: (beta_0, beta_1) = (0, 1) (F, df=2, 34)", f"F = {joint_nr['F']:.4f}", f"{joint_nr['p']:.4e}"),
    ("Naive product p_int * p_slp (invalid)", "-", f"{p_int * p_slp:.4e}"),
]
table(ex1_rows, ["Hypothesis test", "Statistic", "p-value"])
print(f"\nSampling correlation Corr(b0_hat, b1_hat) = {corr_b0_b1:.4f}")

assert abs(t_int - (-1.1267)) < 1e-3 and p_int > 0.20, "Norris intercept should not reject 0 marginally"
assert abs(t_slp - 4.9252) < 1e-3 and p_slp < 1e-4, "Norris slope must reject 1.0 at +4.93 SE"
assert abs(joint_nr["F"] - 21.110) < 0.01 and joint_nr["p"] < 1e-5, "Joint F test must equal 21.11"
assert corr_b0_b1 < -0.75, f"Expected strong negative intercept-slope correlation, got {corr_b0_b1}"

# %% [markdown]
# **Interpretation:** Because all ozone concentrations satisfy $x_i > 0$ ( $\bar{x} = 442.99\text{ ppb}$ ), any upward perturbation of the slope $\hat{\beta}_1$ pivots the fitted line around $(\bar{x}, \bar{y})$ and pushes the intercept $\hat{\beta}_0 = \bar{y} - \hat{\beta}_1\bar{x}$ downward, creating strong negative correlation $\operatorname{Corr}(\hat{\beta}_0, \hat{\beta}_1) = -0.7889$. Consequently, the two marginal $t$ statistics are dependent variables sharing the same denominator $s$, and the joint statistic $F = \frac{1}{2}(\hat{\boldsymbol{\beta}} - \boldsymbol{\beta}_0)^{\top}\widehat{\operatorname{Cov}}(\hat{\boldsymbol{\beta}})^{-1}(\hat{\boldsymbol{\beta}} - \boldsymbol{\beta}_0) = 21.11$ ( $p = 1.10 \times 10^{-6}$ ) measures Mahalanobis distance along the tilted covariance ellipse shown in Figure 1(a) below—which rejects $(0, 1)$ even more strongly than the marginal slope test ( $p = 2.15 \times 10^{-5}$ ) because $(0, 1)$ lies off the major correlation axis of $(\hat{\beta}_0, \hat{\beta}_1)$.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Simulate $1500$ replications of $y = 3 + 0.8 x + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, 1)$ with $n = 20$ uniform predictors on $[0, 1]$ versus $[0, 10]$. Compare average $\operatorname{SE}(\hat{\beta}_1)$, average 95% PI width at the interval midpoint, 95% slope CI coverage, and 95% midpoint PI coverage, explaining algebraically why $\operatorname{SE}(\hat{\beta}_1)$ scales by $10\times$ while coverage remains $0.95$.

# %%
def span_experiment(span_len: float, n_rep: int = 1500, n_obs: int = 20) -> dict:
    """Monte Carlo precision and coverage comparison as predictor span scales."""
    hit_b1, hit_pi = 0, 0
    se_list, pi_w_list = [], []
    x_mid = 0.5 * span_len
    for k in range(n_rep):
        gk = R(20_000 + k)
        xs = gk.uniform(0.0, span_len, n_obs)
        ys = 3.0 + 0.8 * xs + gk.normal(size=n_obs)
        rk = lm.fit(lm.design(xs), ys)
        se_list.append(float(rk["se"][1]))
        hit_b1 += int(rk["ci"][1, 0] <= 0.8 <= rk["ci"][1, 1])

        pi_mid = lm.predict(rk, [[1.0, x_mid]])["pi"][0]
        pi_w_list.append(float(pi_mid[1] - pi_mid[0]))
        y_new = 3.0 + 0.8 * x_mid + float(gk.normal())
        hit_pi += int(pi_mid[0] <= y_new <= pi_mid[1])

    return {
        "span": span_len,
        "mean_se": float(np.mean(se_list)),
        "mean_pi_w": float(np.mean(pi_w_list)),
        "cov_b1": hit_b1 / n_rep,
        "cov_pi": hit_pi / n_rep,
    }


res_s1 = span_experiment(1.0)
res_s10 = span_experiment(10.0)

ex2_rows = [
    ("[0, 1]", res_s1["mean_se"], res_s1["mean_pi_w"], res_s1["cov_b1"], res_s1["cov_pi"]),
    ("[0, 10]", res_s10["mean_se"], res_s10["mean_pi_w"], res_s10["cov_b1"], res_s10["cov_pi"]),
]
table(ex2_rows, ["Design box", "Mean SE(b1)", "Mean PI width at L/2", "Slope CI cov", "Midpoint PI cov"], fmt="%.4f")
se_ratio = res_s1["mean_se"] / res_s10["mean_se"]
print(f"\nObserved SE(b1) ratio (span 1 / span 10) = {se_ratio:.6f} (exact theoretical ratio = 10.0)")

assert abs(se_ratio - 10.0) < 1e-12, f"Same-seed uniform rescaling must yield exact 10x SE ratio, got {se_ratio}"
assert 0.925 <= res_s1["cov_b1"] <= 0.975 and 0.925 <= res_s10["cov_b1"] <= 0.975, "Slope CI coverage must remain ~0.95"
assert 0.925 <= res_s1["cov_pi"] <= 0.975 and 0.925 <= res_s10["cov_pi"] <= 0.975, "Midpoint PI coverage must remain ~0.95"

# %% [markdown]
# **Interpretation:** Under $X_i = L U_i$ with $U_i \sim \mathcal{U}(0, 1)$, centered sum of squares scales quadratically as $S_{xx}(L) = L^2 S_{uu}$, so $\operatorname{SE}(\hat{\beta}_1) = s / \sqrt{S_{xx}(L)}$ scales as $1/L$: shrinking the span from $[0, 10]$ to $[0, 1]$ multiplies mean $\operatorname{SE}(\hat{\beta}_1)$ by exactly $10.000000$ (`0.7959` vs. `0.0796`). Meanwhile, at the domain midpoint $x_0 = L/2$, $(L/2 - \bar{x})^2 / S_{xx}(L) = (1/2 - \bar{u})^2 / S_{uu}$ is scale-invariant, so midpoint PI width (`4.3490`) is identical in both designs. Coverage holds at $95.0\%$ (`0.9507` and `0.9467`) in both cases because the Student $t$ pivot $(\hat{\beta}_1 - \beta_1)/\operatorname{SE}(\hat{\beta}_1) = (\mathbf{u}_c^{\top}\boldsymbol{\varepsilon}) / (s\sqrt{S_{uu}})$ cancels $L$ identically between numerator and denominator.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a pure-NumPy function using `sf.t_ppf` that takes an `lm.fit` dictionary and query vector `x_new` and returns `mean`, `se_mean`, `se_pred`, `ci`, and `pi` via $h_0 = 1/n + (x_0 - \bar{x})^2 / S_{xx}$. Verify agreement to `< 1e-12` against `lm.predict` on the 25-point dilatometer dataset at $x_0 \in \{2.0, 5.0, 15.0\}\text{ K}$, and report the fraction $h_0 / (1 + h_0)$ of total prediction variance contributed by line-estimation uncertainty at each query point.

# %%
def simple_predict_manual(fit_dict: dict, x_new, level: float = 0.95) -> dict:
    """Pointwise confidence and prediction intervals from scratch for 1-D OLS."""
    x_obs = fit_dict["X"][:, 1]
    x_q = np.asarray(x_new, dtype=float).ravel()
    n_obs = fit_dict["n"]
    x_bar = float(np.mean(x_obs))
    s_xx = float(np.sum((x_obs - x_bar) ** 2))
    h0 = 1.0 / n_obs + ((x_q - x_bar) ** 2) / s_xx

    s_val = fit_dict["sigma"]
    q_t = float(sf.t_ppf(0.5 + 0.5 * level, fit_dict["df_resid"]))
    mean_hat = fit_dict["coef"][0] + fit_dict["coef"][1] * x_q
    se_m = s_val * np.sqrt(h0)
    se_p = s_val * np.sqrt(1.0 + h0)
    return {
        "mean": mean_hat,
        "h0": h0,
        "se_mean": se_m,
        "se_pred": se_p,
        "ci": np.column_stack([mean_hat - q_t * se_m, mean_hat + q_t * se_m]),
        "pi": np.column_stack([mean_hat - q_t * se_p, mean_hat + q_t * se_p]),
    }


g_ex3 = R(1)
x_d3 = np.sort(g_ex3.uniform(0.0, 10.0, 25))
y_d3 = 3.0 + 0.8 * x_d3 + 1.5 * g_ex3.normal(size=25)
fit_d3 = lm.fit(lm.design(x_d3), y_d3)

xq_3 = np.array([2.0, 5.0, 15.0])
man_3 = simple_predict_manual(fit_d3, xq_3)
lib_3 = lm.predict(fit_d3, lm.design(xq_3))

ex3_rows = []
for idx, xv in enumerate(xq_3):
    h_v = float(man_3["h0"][idx])
    frac_est = h_v / (1.0 + h_v)
    ex3_rows.append(
        (
            xv,
            h_v,
            100.0 * frac_est,
            f"[{man_3['pi'][idx, 0]:.3f}, {man_3['pi'][idx, 1]:.3f}]",
            f"{abs(man_3['pi'][idx, 0] - lib_3['pi'][idx, 0]):.2e}",
        )
    )
table(ex3_rows, ["x0 (K)", "h0 (-)", "Line var share (%)", "95% PI (um)", "Diff vs lm.predict"], fmt="%.4f")

assert float(np.max(np.abs(man_3["ci"] - lib_3["ci"]))) < 1e-12, "Manual CI mismatch vs lm.predict"
assert float(np.max(np.abs(man_3["pi"] - lib_3["pi"]))) < 1e-12, "Manual PI mismatch vs lm.predict"
assert man_3["h0"][2] / (1.0 + man_3["h0"][2]) > 0.32, "Extrapolation at x0=15 must have >32% estimation variance share"

# %%
# Publication figure: (a) Norris 95% joint confidence ellipse vs marginal CIs; (b) Variance decomposition vs query x0
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

theta = np.linspace(0.0, 2.0 * math.pi, 300)
f_crit_nr = float(sf.f_ppf(0.95, 2, df_nr))
eig_vals, eig_vecs = np.linalg.eigh(fit_nr["vcov"])
radii = np.sqrt(2.0 * f_crit_nr * np.maximum(eig_vals, 0.0))
ellipse_pts = fit_nr["coef"][:, None] + eig_vecs @ (radii[:, None] * np.vstack([np.cos(theta), np.sin(theta)]))

ax1.plot(ellipse_pts[0], ellipse_pts[1], color=COLORS["cobalt"], lw=1.7, label="95% joint $F$ ellipse")
ax1.axvline(fit_nr["ci"][0, 0], ls=":", color="#777777", lw=0.9, label="95% marginal $t$ box")
ax1.axvline(fit_nr["ci"][0, 1], ls=":", color="#777777", lw=0.9)
ax1.axhline(fit_nr["ci"][1, 0], ls=":", color="#777777", lw=0.9)
ax1.axhline(fit_nr["ci"][1, 1], ls=":", color="#777777", lw=0.9)
ax1.plot(fit_nr["coef"][0], fit_nr["coef"][1], "o", color=COLORS["cobalt"], ms=5.5)
ax1.plot(0.0, 1.0, "D", color=COLORS["crimson"], ms=6.0, label=r"Null $(0, 1)$")
ax1.set_xlabel(r"Intercept $\beta_0$ (ppb)")
ax1.set_ylabel(r"Gain slope $\beta_1$ (-)")
ax1.legend(loc="lower left", fontsize=7.3)
panel_label(ax1, "(a)", x=0.86, y=0.94)

xx_grid3 = np.linspace(-2.0, 18.0, 250)
m_grid3 = simple_predict_manual(fit_d3, xx_grid3)
share_line = 100.0 * m_grid3["h0"] / (1.0 + m_grid3["h0"])
ax2.plot(xx_grid3, share_line, color=COLORS["crimson"], lw=1.7, label=r"Estimation share $h_0 / (1 + h_0)$")
ax2.axvspan(float(np.min(x_d3)), float(np.max(x_d3)), color=COLORS["ice"], alpha=0.75, label="Measured $x$ span")
ax2.scatter(xq_3, 100.0 * man_3["h0"] / (1.0 + man_3["h0"]), color="#181818", s=28, zorder=4, label="Exercise 3 queries")
ax2.set_xlabel("Query temperature rise $x_0$ (K)")
ax2.set_ylabel("Line-uncertainty share of PI var (%)")
ax2.set_xlim(-2.0, 18.0)
ax2.set_ylim(0.0, 62.0)
ax2.legend(loc="upper left", fontsize=7.3)
panel_label(ax2, "(b)", x=0.86, y=0.16)

show_figure(fig, "sol01_ellipse_and_extrapolation")

# %% [markdown]
# **Interpretation:** Figure 1(a) makes the correlation geometry of Exercise 1 unmistakable: because $\operatorname{Corr}(\hat{\beta}_0, \hat{\beta}_1) = -0.7889$, the 95% joint confidence ellipse tilts steeply downward from top-left to bottom-right, leaving the ideal calibration point $(0, 1)$ (`crimson diamond`) far outside the joint region even though $\beta_0 = 0$ lies comfortably inside the vertical marginal $t$ interval $[-0.735, +0.211]\text{ ppb}$. Figure 1(b) illustrates Exercise 3's variance budget: inside the measured span, line-estimation uncertainty accounts for only $3.8\%$ at $x_0 = 5.0\text{ K}$ and $8.1\%$ at $x_0 = 2.0\text{ K}$ (fresh observation noise $\sigma^2$ dominates), whereas extrapolating to $x_0 = 15.0\text{ K}$ inflates $h_0 = 0.537$ so parameter uncertainty consumes $35.0\%$ of the prediction variance.
