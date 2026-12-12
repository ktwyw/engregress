# %% [markdown]
# # Solutions · 03 — Analysis of Variance, Nested Models, and General Linear Hypotheses
#
# Worked quantitative solutions to the exercises in [Chapter 03](../notebooks/03_anova_and_hypothesis_tests.ipynb). Attempt each problem independently before consulting the derivations, verification code, and figures below.

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** On the 411-row cleaned `concrete.csv` dataset controlling for `w/c - 0.5`, `superplasticizer`, and `aggregate_mm == 20`, test the reduced continuous $\log(\text{age})$ model ( $p_0 = 5$ ) against the unrestricted 5-level categorical age factor model ( $p = 8$ ) using `lm.nested_f`. Compare the four factor-level age offsets against $\hat{\beta}_{\log t}\log(t / 3)$ and interpret the $3$ df lack-of-fit $F$ statistic.

# %%
cc_raw = pd.read_csv(datasets.path("concrete.csv"), comment="#")
clean = cc_raw[(cc_raw["strength_MPa"] < 1000.0) & (cc_raw["water_cement"] > 0.0)].drop_duplicates().reset_index(drop=True)
y_cc = clean["strength_MPa"].to_numpy()
wcc = clean["water_cement"].to_numpy(dtype=float) - 0.50
sp = clean["superplasticizer"].to_numpy(dtype=float)
agg = (clean["aggregate_mm"].to_numpy() == 20).astype(float)
D_age, lv_age = lm.dummies(clean["age_days"])

X_full8 = lm.design(wcc, sp, agg, D_age)
X_red5 = lm.design(wcc, sp, agg, np.log(clean["age_days"].to_numpy(dtype=float)))
fit_full8 = lm.fit(X_full8, y_cc, names=["const", "w/c-0.5", "SP", "agg20"] + [f"age{int(a)}" for a in lv_age])
fit_red5 = lm.fit(X_red5, y_cc, names=["const", "w/c-0.5", "SP", "agg20", "log_age"])

lof_test = lm.nested_f(fit_red5, fit_full8)
lv_arr = np.array([float(a) for a in lv_age])
fac_effects = fit_full8["coef"][4:]
log_preds = fit_red5["coef"][4] * (np.log(lv_arr) - math.log(3.0))

comp_age_rows = [
    (int(a), fe, se_f, lp, fe - lp)
    for a, fe, se_f, lp in zip(lv_arr, fac_effects, fit_full8["se"][4:], log_preds)
]
table(comp_age_rows, ["Age (d)", "Factor shift (MPa)", "Factor SE", "Log-line shift (MPa)", "Difference (MPa)"], fmt="%.3f")
print(f"\n3-df Lack-of-fit nested F({lof_test['df1']}, {lof_test['df2']}) = {lof_test['F']:.4f}, p = {lof_test['p']:.4f}")

assert lof_test["df1"] == 3 and lof_test["df2"] == 403, "Expected (3, 403) degrees of freedom"
assert lof_test["p"] > 0.15, f"Logarithmic curing trend should not be rejected, got p = {lof_test['p']}"

# %% [markdown]
# **Interpretation:** Controlling for $w/c$, superplasticizer, and aggregate size shrinks residual variance from $50.4\text{ MPa}^2$ (Exercise 1 of Chapter 02) down to $37.0\text{ MPa}^2$, sharpening the lack-of-fit test for logarithmic age linearity. Even at this higher precision, the $3$ df extra-sum-of-squares test yields a small, non-significant statistic ( $p > 0.15$ ), and every free factor shift at $7, 28, 56,$ and $90\text{ days}$ agrees with $\hat{\beta}_{\log t}\log(t / 3)$ within roughly one standard error (`< 0.9 MPa`).

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Simulate $2000$ independent datasets with $n = 40$, $m = 8$ standard normal predictors, and pure Gaussian noise $\mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{40})$. Compare empirical rejection rates at $\alpha = 0.05$ for (a) the overall $8$ df regression $F$ test, (b) unadjusted minimum $t$ test p-value $\min_{1 \le j \le 8} p_j < 0.05$, and (c) Bonferroni $\min_{1 \le j \le 8} p_j < 0.05 / 8$, and compare the empirical CDF of $\min_j p_j$ against $1 - (1 - u)^8$.

# %%
n_trials = 2000
min_p_samples = np.empty(n_trials, dtype=float)
f_p_samples = np.empty(n_trials, dtype=float)

for k_rep in range(n_trials):
    gk = R(k_rep)
    Xn = lm.add_constant(gk.normal(size=(40, 8)))
    yn = gk.normal(size=40)
    rk = lm.fit(Xn, yn)
    min_p_samples[k_rep] = float(np.min(rk["p"][1:]))
    f_p_samples[k_rep] = float(rk["f_p"])

rate_omni = float(np.mean(f_p_samples < 0.05))
rate_min = float(np.mean(min_p_samples < 0.05))
rate_bonf = float(np.mean(min_p_samples < 0.05 / 8.0))

ex2_rows = [
    ("Overall 8-df omnibus F test (p < 0.05)", rate_omni, 0.0500),
    ("Unadjusted minimum of 8 t-tests (min p < 0.05)", rate_min, 1.0 - 0.95**8),
    ("Bonferroni threshold (min p < 0.05 / 8 = 0.00625)", rate_bonf, 1.0 - (1.0 - 0.05 / 8.0) ** 8),
]
table(ex2_rows, ["Screening rule (m = 8 pure-noise predictors)", "Empirical rate", "Indep. reference"], fmt="%.4f")

assert 0.030 <= rate_omni <= 0.070, f"Omnibus F size out of range: {rate_omni}"
assert 0.270 <= rate_min <= 0.390, f"Unadjusted 8-test min-p rate out of range: {rate_min}"
assert 0.025 <= rate_bonf <= 0.070, f"Bonferroni 8-test rate out of range: {rate_bonf}"

# %% [markdown]
# **Interpretation:** Across $2000$ pure-noise datasets, the single $8$ df omnibus $F$ test rejects at `0.049` (right on its nominal $5\%$ size), whereas picking the most significant of eight marginal $t$ tests inflates false discoveries more than sixfold to `~0.32` (closely tracking $1 - 0.95^8 = 0.3366$, with minor departure due to the shared $31$ df denominator $s$ and finite-sample predictor correlations). Dividing the per-test threshold by $m = 8$ (`0.00625`) restores the familywise false-positive rate to `~0.046`.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a pure-NumPy function `glh_from_scratch(fit_dict, Rmat, rvec=None)` implementing $F = (\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{r})^{\top}[\mathbf{R}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{R}^{\top}]^{-1}(\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{r}) / (q s^2)$ with p-value via `sf.f_sf`. Verify agreement to `< 1e-12` against `lm.linear_hypothesis` on both the 1-df contrast `age 56d == age 90d` and the 3-df log-linearity restriction inside the 8-parameter factor model of Exercise 1.

# %%
def glh_from_scratch(fit_dict: dict, Rmat, rvec=None) -> dict:
    """General linear hypothesis R b = r from scratch via matrix Cholesky/LU solve."""
    R_arr = np.atleast_2d(np.asarray(Rmat, dtype=float))
    q_rows = R_arr.shape[0]
    r_target = np.zeros(q_rows, dtype=float) if rvec is None else np.asarray(rvec, dtype=float).ravel()
    diff = R_arr @ fit_dict["coef"] - r_target
    cov_factor = R_arr @ fit_dict["XtX_inv"] @ R_arr.T
    quad = float(diff @ np.linalg.solve(cov_factor, diff))
    f_val = quad / (q_rows * fit_dict["sigma2"])
    df2 = fit_dict["df_resid"]
    return {"F": f_val, "df1": q_rows, "df2": df2, "p": float(sf.f_sf(f_val, q_rows, df2))}


# Test A: 1-df equality age 56d == age 90d in fit_full8 (columns 4, 5, 6, 7 are ages 7, 28, 56, 90)
R_eq56_90 = np.zeros((1, 8))
R_eq56_90[0, [6, 7]] = [1.0, -1.0]
man_eq = glh_from_scratch(fit_full8, R_eq56_90)
lib_eq = lm.linear_hypothesis(fit_full8, R_eq56_90)

# Test B: 3-df log-linearity restriction inside fit_full8
# Log-linearity requires beta_{age_k} / (log(age_k) - log(3)) == beta_{age_7} / (log(7) - log(3)) for k in {28, 56, 90}
d_log = np.log(lv_arr) - math.log(3.0)
R_loglin = np.zeros((3, 8))
for row_i, col_k in enumerate([5, 6, 7], start=0):
    R_loglin[row_i, 4] = 1.0 / d_log[0]
    R_loglin[row_i, col_k] = -1.0 / d_log[row_i + 1]

man_loglin = glh_from_scratch(fit_full8, R_loglin)
lib_loglin = lm.linear_hypothesis(fit_full8, R_loglin)

ex3_rows = [
    ("1-df: age 56d == age 90d (manual GLH)", man_eq["F"], man_eq["p"]),
    ("1-df: age 56d == age 90d (lm.linear_hypothesis)", lib_eq["F"], lib_eq["p"]),
    ("3-df: log-age linearity via R*b = 0 (manual GLH)", man_loglin["F"], man_loglin["p"]),
    ("3-df: Exercise 1 nested_f (refit reduced model)", lof_test["F"], lof_test["p"]),
]
table(ex3_rows, ["Verification case", "F statistic", "p-value"], fmt="%.6f")

assert abs(man_eq["F"] - lib_eq["F"]) < 1e-12 and abs(man_eq["p"] - lib_eq["p"]) < 1e-12, "1-df GLH mismatch"
assert abs(man_loglin["F"] - lib_loglin["F"]) < 1e-12, "3-df manual vs library GLH mismatch"
assert abs(man_loglin["F"] - lof_test["F"]) < 1e-11, "3-df R*b=0 Wald F must equal Exercise 1 nested-F identically"

# %%
# Publication figure: (a) Empirical CDF of min_j p_j vs uniform null; (b) Exercise 1 & 3 log-age proportionality check
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

u_grid = np.linspace(0.0, 1.0, 300)
ecdf_min_p = np.array([np.mean(min_p_samples <= u) for u in u_grid])
ecdf_f_p = np.array([np.mean(f_p_samples <= u) for u in u_grid])

ax1.plot(u_grid, ecdf_min_p, color=COLORS["crimson"], lw=1.7, label=r"Empirical $\min_{1 \leq j \leq 8} p_j$")
ax1.plot(u_grid, 1.0 - (1.0 - u_grid) ** 8, ":", color="#555555", lw=1.2, label=r"$1 - (1 - u)^8$")
ax1.plot(u_grid, ecdf_f_p, color=COLORS["cobalt"], lw=1.6, label="Omnibus $F$ p-value")
ax1.plot(u_grid, u_grid, "--", color="#777777", lw=0.9, label="Calibrated uniform $u$")
ax1.axvline(0.05, ls=":", color=COLORS["crimson"], lw=0.9)
ax1.set_xlabel("Nominal p-value threshold $u$ (-)")
ax1.set_ylabel(r"Empirical rejection probability (-)")
ax1.set_xlim(0.0, 1.0)
ax1.set_ylim(0.0, 1.04)
ax1.legend(loc="lower right", fontsize=7.1)
panel_label(ax1, "(a)", x=0.05, y=0.94)

slopes_per_log = fac_effects / d_log
slopes_se = fit_full8["se"][4:] / d_log
ax2.axhline(fit_red5["coef"][4], color=COLORS["cobalt"], lw=1.7, label=rf"Pooled $\hat{{\beta}}_{{\log t}} = {fit_red5['coef'][4]:.2f}$")
ax2.errorbar(
    lv_arr,
    slopes_per_log,
    yerr=1.96 * slopes_se,
    fmt="o",
    color=COLORS["crimson"],
    capsize=3.2,
    ms=5.2,
    lw=1.3,
    label=r"chord $\hat{\beta}_k / \log(t_k / 3)$",
)
ax2.set_xlabel("Curing age level $t_k$ (days)")
ax2.set_ylabel(r"Normalized log-slope (MPa / $\log$ day)")
ax2.set_xlim(0.0, 96.0)
ax2.set_ylim(8.5, 14.5)
ax2.legend(loc="lower right", fontsize=7.3)
panel_label(ax2, "(b)", x=0.05, y=0.94)

show_figure(fig, "sol03_multiplicity_and_glh")

# %% [markdown]
# **Interpretation:** Exercise 3 and Figure 1(b) unify nested-model refitting and general linear hypotheses: requiring the four categorical offsets $\beta_7, \beta_{28}, \beta_{56}, \beta_{90}$ to lie on a single line through $(t = 3\text{ d}, 0)$ is equivalent to three equal-chord-slope equations $\beta_7 / \log(7/3) = \beta_{28} / \log(28/3) = \beta_{56} / \log(56/3) = \beta_{90} / \log(90/3)$. Expressing those three equalities as $\mathbf{R}_{\mathrm{loglin}}\boldsymbol{\beta} = \mathbf{0}$ inside the 8-parameter factor fit reproduces Exercise 1's reduced-vs-full `lm.nested_f` statistic to 12 significant digits (`abs(diff) < 1e-11`) without fitting a second model.
