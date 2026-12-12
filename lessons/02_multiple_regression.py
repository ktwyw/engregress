# %% [markdown]
# # 02 · Multiple Linear Regression: Partial Effects, Categories, and Interactions
#
# In multivariable engineering systems, regressing a response on one variable at a time answers the wrong physical question: whenever two operating variables covary across historical runs, a simple slope conflates direct causation with correlated variation in omitted variables. Multiple linear regression isolates *partial* (ceteris paribus) effects through subspace residualization—formalized by the Frisch–Waugh–Lovell theorem—and extends the linear framework to categorical factors, cross-term interactions, and nonlinear basis transformations. This chapter derives omitted-variable bias and Frisch–Waugh–Lovell projection in matrix form, cleans documented measurement faults in the course's 420-specimen concrete-strength dataset, quantifies curing-age by water-to-cement interactions, and contrasts physically grounded logarithmic kinetics against unstable polynomial extrapolation.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part I: Linear Models and Diagnostics
#
# **Prerequisites:** Chapters 00 and 01 (QR projection, hat matrices, and Student $t$ inference).
#
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive** the exact omitted-variable bias formula and verify the Frisch–Waugh–Lovell theorem ( $\hat{\beta}_j = \tilde{\mathbf{x}}_j^{\top}\tilde{\mathbf{y}} / \lVert \tilde{\mathbf{x}}_j \rVert_2^2$ ) from scratch in pure NumPy.
# 2. **Construct** full-rank design matrices containing treatment-coded categorical indicators, centered main effects, and multiplicative interaction columns without triggering rank deficiency.
# 3. **Audit** raw laboratory records (`concrete.csv`) on documented physical grounds—removing unit-mismatch entries, zero-coded missing values, and duplicate rows—before fitting regression models.
# 4. **Compare** domain-informed transformations ( $\log t$ ) against raw polynomials when interpolating and extrapolating material property curves.
#
# ### Engineering Context
#
# Compressive strength of Portland-cement concrete depends simultaneously on water-to-cement mass ratio ( $w/c$, governing capillary porosity via Abrams's law), hydration age, superplasticizer admixture, cement dosage, and aggregate size. In routine plant logs, batches tested at early ages ( $3$ or $7\text{ days}$ ) often have different mix proportions than long-term qualification cylinders, and transcribed spreadsheets routinely contain unit mix-ups (`psi` pasted into an `MPa` column). Multiple regression—preceded by disciplined physical data hygiene and centered parameterization—separates mix chemistry from hydration kinetics.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Partition a full $n \times p$ linear model into two predictor blocks $\mathbf{X} = [\mathbf{X}_1, \mathbf{X}_2]$ with $\mathbf{X}_1 \in \mathbb{R}^{n \times p_1}$, $\mathbf{X}_2 \in \mathbb{R}^{n \times p_2}$ ( $p_1 + p_2 = p$ ):
#
# $$
# \mathbf{y} = \mathbf{X}_1\boldsymbol{\beta}_1 + \mathbf{X}_2\boldsymbol{\beta}_2 + \boldsymbol{\varepsilon}, \qquad \mathbb{E}[\boldsymbol{\varepsilon} \mid \mathbf{X}] = \mathbf{0}, \qquad \operatorname{Cov}(\boldsymbol{\varepsilon} \mid \mathbf{X}) = \sigma^2 \mathbf{I}_n.
# $$
#
# ### Omitted-Variable Bias
#
# Suppose an analyst omits $\mathbf{X}_2$ and fits the reduced model $\tilde{\boldsymbol{\beta}}_1 = (\mathbf{X}_1^{\top}\mathbf{X}_1)^{-1}\mathbf{X}_1^{\top}\mathbf{y}$. Substituting $\mathbf{y} = \mathbf{X}_1\boldsymbol{\beta}_1 + \mathbf{X}_2\boldsymbol{\beta}_2 + \boldsymbol{\varepsilon}$ yields both an exact sample algebraic identity and its conditional expectation:
#
# $$
# \tilde{\boldsymbol{\beta}}_1 = \hat{\boldsymbol{\beta}}_1 + (\mathbf{X}_1^{\top}\mathbf{X}_1)^{-1}\mathbf{X}_1^{\top}\mathbf{X}_2\hat{\boldsymbol{\beta}}_2, \qquad \mathbb{E}\left[\tilde{\boldsymbol{\beta}}_1 \mid \mathbf{X}\right] = \boldsymbol{\beta}_1 + \underbrace{(\mathbf{X}_1^{\top}\mathbf{X}_1)^{-1}\mathbf{X}_1^{\top}\mathbf{X}_2}_{\boldsymbol{\Gamma}_{2 \mid 1}}\boldsymbol{\beta}_2.
# $$
#
# Here $\boldsymbol{\Gamma}_{2 \mid 1}$ is the matrix of auxiliary regression coefficients of $\mathbf{X}_2$ on $\mathbf{X}_1$. Omitting $\mathbf{X}_2$ leaves $\tilde{\boldsymbol{\beta}}_1$ unbiased *only* when $\mathbf{X}_1^{\top}\mathbf{X}_2 = \mathbf{0}$ (orthogonal experimental design) or $\boldsymbol{\beta}_2 = \mathbf{0}$.
#
# ### The Frisch–Waugh–Lovell (FWL) Theorem
#
# To isolate a single column $\mathbf{x}_j$ against all remaining columns $\mathbf{X}_{-j} \in \mathbb{R}^{n \times (p - 1)}$, let $\mathbf{H}_{-j} = \mathbf{X}_{-j}(\mathbf{X}_{-j}^{\top}\mathbf{X}_{-j})^{-1}\mathbf{X}_{-j}^{\top}$ denote orthogonal projection onto $\mathcal{C}(\mathbf{X}_{-j})$, and define the residualized predictor and response
#
# $$
# \tilde{\mathbf{x}}_j = (\mathbf{I}_n - \mathbf{H}_{-j})\mathbf{x}_j, \qquad \tilde{\mathbf{y}} = (\mathbf{I}_n - \mathbf{H}_{-j})\mathbf{y}.
# $$
#
# By the Frisch–Waugh–Lovell theorem (Frisch and Waugh 1933; Lovell 1963), the $j\text{th}$ coordinate of the full OLS vector $\hat{\boldsymbol{\beta}}$ and the full residual vector $\mathbf{e} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}$ satisfy identically:
#
# $$
# \hat{\beta}_j = (\tilde{\mathbf{x}}_j^{\top}\tilde{\mathbf{x}}_j)^{-1}\tilde{\mathbf{x}}_j^{\top}\tilde{\mathbf{y}} = \frac{\tilde{\mathbf{x}}_j^{\top}\tilde{\mathbf{y}}}{\lVert \tilde{\mathbf{x}}_j \rVert_2^2}, \qquad \mathbf{e} = \tilde{\mathbf{y}} - \hat{\beta}_j \tilde{\mathbf{x}}_j.
# $$
#
# Plotting $\tilde{y}_i$ against $\tilde{x}_{ij}$ forms the **added-variable (partial-regression) plot**, whose simple-regression slope through the origin equals $\hat{\beta}_j$ and whose vertical distances from the line equal the full-model residuals $e_i$.
#
# ### Categorical Treatment Coding and Centered Interactions
#
# - **Categorical factors:** A qualitative factor $g_i \in \{c_1, \dots, c_L\}$ with $L$ levels is represented under **treatment coding** by dropping reference level $c_1$ and appending $L - 1$ binary indicators $D_{i,\ell} = \mathbb{I}(g_i = c_{\ell})$ for $\ell = 2, \dots, L$. Keeping all $L$ indicators alongside $\mathbf{1}$ violates full column rank because $\sum_{\ell=1}^L \mathbf{d}_{\ell} = \mathbf{1}$ (the *dummy-variable trap*).
# - **Centered interactions:** For two continuous predictors centered at physical reference points $(z_{1,0}, z_{2,0})$, let $u_1 = z_1 - z_{1,0}$ and $u_2 = z_2 - z_{2,0}$. In
#
# $$
# \mathbb{E}[Y \mid z_1, z_2] = \beta_0 + \beta_1 u_1 + \beta_2 u_2 + \beta_{12} u_1 u_2, \qquad \frac{\partial \mathbb{E}[Y \mid z_1, z_2]}{\partial z_2} = \beta_2 + \beta_{12}(z_1 - z_{1,0}),
# $$
#
# $\beta_2$ measures the partial slope with respect to $z_2$ at the reference state $z_1 = z_{1,0}$ (rather than at an unreachable uncentered origin $z_1 = 0$ ), and $\beta_{12}$ measures how strongly that slope shifts per unit of $z_1$.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\mathbf{X}_{-j}, \mathbf{H}_{-j}$ | Design matrix omitting column $j$ and its $n \times n$ projection matrix | $\mathbf{H}_{-j}$ dimensionless `(-)` |
# | $\tilde{\mathbf{x}}_j, \tilde{\mathbf{y}}$ | FWL residualized predictor $(\mathbf{I}_n - \mathbf{H}_{-j})\mathbf{x}_j$ and response $(\mathbf{I}_n - \mathbf{H}_{-j})\mathbf{y}$ | Units of $x_j$ and $y$ |
# | $\boldsymbol{\Gamma}_{2 \mid 1}$ | Auxiliary regression matrix $(\mathbf{X}_1^{\top}\mathbf{X}_1)^{-1}\mathbf{X}_1^{\top}\mathbf{X}_2$ in omitted-variable bias | Units of $X_2$ per unit $X_1$ |
# | $D_{i,\ell}$ | Treatment indicator $\mathbb{I}(g_i = c_{\ell})$ for non-reference category $\ell \in \{2, \dots, L\}$ | Dimensionless $\{0, 1\}$ |
# | $w/c, t$ | Water-to-cement mass ratio and concrete hydration age | $w/c$ dimensionless; $t$ in days |
# | $f_c$ | Concrete cylinder compressive strength response | Megapascals `(MPa)` |

# %%
from engregress import datasets
from engregress import diagnostics as dg
from engregress import linear as lm

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before analyzing `concrete.csv`, we verify both the **omitted-variable bias identity** and the **Frisch–Waugh–Lovell projection** from scratch in pure NumPy on a controlled 200-specimen confounded curing dataset (`Tier 2` synthetic recovery). In this synthetic plant log, early-age cylinders ( $t < 10\text{ days}$ ) were systematically mixed wetter ( $+0.10$ higher $w/c$ ), inducing negative correlation between $w/c$ and $\log t$ while the true data-generating law is $y = 10 + 11\log t - 50(w/c - 0.5) + \varepsilon$ with $\sigma = 2\text{ MPa}$.

# %%
rng2 = R(0)
n_sim = 200
age_sim = rng2.choice([3.0, 7.0, 28.0, 90.0], size=n_sim)
log_age_sim = np.log(age_sim)
wc_sim = rng2.uniform(0.35, 0.65, size=n_sim) + 0.10 * (age_sim < 10.0)
y_sim = 10.0 + 11.0 * log_age_sim - 50.0 * (wc_sim - 0.5) + 2.0 * rng2.normal(size=n_sim)

# Full 3-column design X = [1, wc, log(age)] and reduced 2-column design X1 = [1, wc]
X1_red = np.column_stack([np.ones(n_sim), wc_sim])
x2_omitted = log_age_sim
X_full_sim = np.column_stack([X1_red, x2_omitted])

# Pure-NumPy QR solves for full, reduced, and auxiliary regressions
Q_f, R_f = np.linalg.qr(X_full_sim)
b_full_np = np.linalg.solve(R_f, Q_f.T @ y_sim)

Q_1, R_1 = np.linalg.qr(X1_red)
b_red_np = np.linalg.solve(R_1, Q_1.T @ y_sim)
gamma_aux = np.linalg.solve(R_1, Q_1.T @ x2_omitted)

# 1. Exact sample omitted-variable bias decomposition: b_tilde_1 == b_hat_1 + gamma_aux * b_hat_2
ovb_reconstructed = b_full_np[:2] + gamma_aux * b_full_np[2]

# 2. Frisch-Waugh-Lovell residualization for column j = 1 (w/c) controlling for X_{-1} = [1, log(age)]
X_other = X_full_sim[:, [0, 2]]
Q_o, _ = np.linalg.qr(X_other)
x_wc_tilde = wc_sim - Q_o @ (Q_o.T @ wc_sim)
y_tilde = y_sim - Q_o @ (Q_o.T @ y_sim)
b_wc_fwl = float((x_wc_tilde @ y_tilde) / (x_wc_tilde @ x_wc_tilde))
e_fwl = y_tilde - b_wc_fwl * x_wc_tilde

# Cross-check against engregress
fit_full_lib = lm.fit(X_full_sim, y_sim, names=["const", "w/c", "log_age"])
av_lib = dg.added_variable(X_full_sim, y_sim, j=1)

assert float(np.max(np.abs(ovb_reconstructed - b_red_np))) < 1e-12, "Exact sample OVB identity failed"
assert abs(b_wc_fwl - fit_full_lib["coef"][1]) < 1e-12, "Manual FWL slope must match lm.fit partial coefficient"
assert abs(b_wc_fwl - av_lib["slope"]) < 1e-12, "Manual FWL slope must match dg.added_variable"
assert float(np.max(np.abs(e_fwl - fit_full_lib["resid"]))) < 1e-12, "FWL residuals must match full OLS residuals"
assert abs(b_red_np[1] - (-50.0)) > 15.0 and abs(b_wc_fwl - (-50.0)) < 5.0, "Confounded marginal slope must be biased"

print("True partial w/c slope                 : -50.000 MPa")
print(f"Confounded simple slope (age omitted)  : {b_red_np[1]:.3f} MPa (bias term gamma*b2 = {gamma_aux[1] * b_full_np[2]:.3f} MPa)")
print(f"FWL partial slope (controlling log age): {b_wc_fwl:.3f} MPa (lm.fit = {fit_full_lib['coef'][1]:.3f} MPa)")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **The dummy-variable trap:** Passing `drop_first=False` to `lm.dummies` alongside an intercept column produces exact linear dependence $\sum_{\ell=1}^L \mathbf{d}_{\ell} = \mathbf{1}$. `lm.solve_ls` inspects the diagonal of $\mathbf{R}$ against $\max \lvert R_{ij} \rvert \cdot \max(n, p)\varepsilon_{\mathrm{mach}}$ and raises `np.linalg.LinAlgError` rather than returning garbage $\mathcal{O}(10^{16})$ coefficients.
# 2. **Uncentered main effects in interaction models:** In $y = \beta_0 + \beta_1 \log t + \beta_2 (w/c) + \beta_{12} (w/c)\log t$, $\beta_1$ is the effect of $\log t$ at $w/c = 0$ (dry unhydrated powder), and $\beta_2$ is the effect of $w/c$ at $\log t = 0 \iff t = 1\text{ day}$. Centering at $(\overline{\log t}, 0.50)$ anchors main effects inside the operating window and sharply reduces artificial collinearity between main and product columns (`dg.vif` drops from $> 25$ to $\approx 1.0$ ).
# 3. **Polynomial basis blow-up and boundary oscillation:** Raw monomials $[t, t^2, t^3]$ span $150^3 = 3.38 \times 10^6$ over $150\text{ days}$ and exhibit non-monotone Runge-like turnover immediately past the oldest observed age ( $90\text{ days}$ ), violating hydration physics where strength cannot spontaneously collapse after $90\text{ days}$ of moist curing.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now execute the documented engineering workflow on `datasets.path("concrete.csv")` (`Tier 3` domain dataset audit and physical regression modeling):
#
# 1. **Data-hygiene audit:** Profile minimum, maximum, and duplicate counts to identify and remove physically impossible or unit-corrupted rows on explicit, reproducible rules.
# 2. **Categorical vs. centered interaction modeling:** Fit treatment-coded curing-age dummies (`lm.dummies`), then fit centered continuous $\log t$ with centered $(w/c - 0.50)$ and test their multiplicative interaction via `lm.nested_f`.
# 3. **Extrapolation sanity check:** Compare degrees $1, 2, 3$ polynomial fits (`lm.polynomial`) against $\log t$ across $[1, 150]\text{ days}$.

# %%
cc_raw = pd.read_csv(datasets.path("concrete.csv"), comment="#")
n_psi = int((cc_raw["strength_MPa"] >= 1000.0).sum())
n_zero_wc = int((cc_raw["water_cement"] <= 0.0).sum())
n_dup = int(cc_raw.duplicated().sum())

clean_cc = cc_raw[(cc_raw["strength_MPa"] < 1000.0) & (cc_raw["water_cement"] > 0.0)].drop_duplicates().reset_index(drop=True)

audit_rows = [
    ("Raw records loaded", len(cc_raw)),
    ("Removed: strength >= 1000 (recorded in psi, not MPa)", n_psi),
    ("Removed: water_cement <= 0 (missing-value sentinel)", n_zero_wc),
    ("Removed: exact duplicate rows", n_dup),
    ("Clean analysis records retained", len(clean_cc)),
]
table(audit_rows, ["Concrete data-hygiene step", "Row count"])

y_cc = clean_cc["strength_MPa"].to_numpy()
age_cc = clean_cc["age_days"].to_numpy(dtype=float)
log_age_cc = np.log(age_cc)
log_age_mean = float(np.mean(log_age_cc))
lac_cc = log_age_cc - log_age_mean
wcc_cc = clean_cc["water_cement"].to_numpy(dtype=float) - 0.50
sp_cc = clean_cc["superplasticizer"].to_numpy(dtype=float)
cem_c = clean_cc["cement_kg_m3"].to_numpy(dtype=float) - 360.0
agg20 = (clean_cc["aggregate_mm"].to_numpy() == 20).astype(float)

# Categorical age factor model (reference = 3 days)
D_age, age_levels = lm.dummies(clean_cc["age_days"])
X_cat = lm.design(wcc_cc, D_age, sp_cc, cem_c, agg20)
names_cat = ["const", "w/c - 0.5"] + [f"age {int(lv)}d" for lv in age_levels] + ["SP", "cem - 360", "agg 20mm"]
fit_cat = lm.fit(X_cat, y_cc, names=names_cat)

# Centered additive vs interaction models with continuous log(age)
X_add = lm.design(lac_cc, wcc_cc, sp_cc, cem_c, agg20)
X_int = np.column_stack([X_add, lm.interaction(lac_cc, wcc_cc)])
names_int = ["const", "log_age_c", "w/c - 0.5", "SP", "cem - 360", "agg 20mm", "log_age x w/c"]
fit_add = lm.fit(X_add, y_cc)
fit_int = lm.fit(X_int, y_cc, names=names_int)
f_inter = lm.nested_f(fit_add, fit_int)

print("\n" + lm.summary(fit_int))
print(
    f"\nInteraction nested-F test: F({f_inter['df1']}, {f_inter['df2']}) = {f_inter['F']:.2f}, "
    f"p = {f_inter['p']:.2e}, partial R2 = {lm.partial_r2(fit_add, fit_int):.4f}"
)

assert len(clean_cc) == 411 and n_psi == 4 and n_zero_wc == 2 and n_dup == 3, "Unexpected concrete cleaning counts"
assert f_inter["F"] > 250.0 and f_inter["p"] < 1e-40, "log(age) x (w/c) interaction must be highly significant"
assert fit_int["adj_r2"] > 0.95, f"Expected cleaned interaction model adj_R2 > 0.95, got {fit_int['adj_r2']}"

# %%
# Figure 1: (a) FWL added-variable partial regression vs confounded marginal fit; (b) Concrete age x w/c interaction
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

xx_av = np.linspace(float(np.min(x_wc_tilde)) - 0.02, float(np.max(x_wc_tilde)) + 0.02, 100)
ax1.scatter(x_wc_tilde, y_tilde, color="#333333", alpha=0.75, s=16, zorder=3, label="Residualized data")
ax1.plot(xx_av, b_wc_fwl * xx_av, color=COLORS["cobalt"], lw=1.8, label=rf"FWL partial slope ({b_wc_fwl:.1f})")
ax1.plot(xx_av, b_red_np[1] * xx_av, "--", color=COLORS["crimson"], lw=1.4, label=rf"Omitted-age slope ({b_red_np[1]:.1f})")
ax1.set_xlabel(r"Residualized $\tilde{x}_{w/c}$ (-)")
ax1.set_ylabel(r"Residualized strength $\tilde{y}$ (MPa)")
ax1.legend(loc="upper right", fontsize=7.2)
panel_label(ax1, "(a)", x=0.04, y=0.16)

ages_plot = np.array([3.0, 7.0, 14.0, 28.0, 56.0, 90.0])
lac_plot = np.log(ages_plot) - log_age_mean
wc_curves = [(0.40, COLORS["cobalt"], "o-"), (0.50, COLORS["cerulean"], "s-"), (0.60, COLORS["crimson"], "D-")]
for wc_val, col_hex, style_str in wc_curves:
    w_shift = np.full_like(lac_plot, wc_val - 0.50)
    z_zero = np.zeros_like(lac_plot)
    X_curve = lm.design(lac_plot, w_shift, z_zero, z_zero, z_zero, lac_plot * w_shift)
    p_curve = lm.predict(fit_int, X_curve)
    ax2.plot(ages_plot, p_curve["mean"], style_str, color=col_hex, lw=1.6, ms=4.5, label=f"$w/c = {wc_val:.2f}$")
    ax2.fill_between(ages_plot, p_curve["ci"][:, 0], p_curve["ci"][:, 1], color=col_hex, alpha=0.14)

ax2.set_xscale("log")
ax2.set_xticks([3, 7, 14, 28, 56, 90])
ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax2.set_xlabel("Curing age $t$ (days, log scale)")
ax2.set_ylabel("Fitted strength $f_c$ (MPa)")
ax2.set_ylim(14.0, 82.0)
ax2.legend(loc="upper left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.86, y=0.16)

show_figure(fig, "ch02_fwl_and_interaction")

# %%
# Figure 2: (a) Treatment-coded categorical age steps vs continuous log(age); (b) Polynomial vs log(age) extrapolation
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

all_ages = np.array([3.0] + [float(lv) for lv in age_levels])
cat_means = np.r_[fit_cat["coef"][0], fit_cat["coef"][0] + fit_cat["coef"][2:6]]
cat_ses = np.r_[fit_cat["se"][0], fit_cat["se"][2:6]]
t_grid_dense = np.linspace(2.8, 95.0, 200)
X_cont_ref = lm.design(np.log(t_grid_dense) - log_age_mean, np.zeros(200), np.zeros(200), np.zeros(200), np.zeros(200))
y_cont_ref = lm.predict(fit_add, X_cont_ref)["mean"]

ax1.plot(t_grid_dense, y_cont_ref, color=COLORS["cobalt"], lw=1.7, label=r"Continuous $\log(t)$ fit")
ax1.errorbar(
    all_ages,
    cat_means,
    yerr=1.96 * cat_ses,
    fmt="o",
    color=COLORS["crimson"],
    capsize=3.0,
    ms=5.0,
    lw=1.2,
    label=r"Factor levels ($\pm 1.96$ SE)",
)
ax1.set_xlabel("Curing age $t$ (days)")
ax1.set_ylabel("Mean strength at $w/c = 0.5$ (MPa)")
ax1.set_xlim(0.0, 96.0)
ax1.set_ylim(21.5, 68.0)
ax1.legend(loc="lower right", fontsize=7.4)
panel_label(ax1, "(a)", x=0.05, y=0.94)

tt_extrap = np.linspace(2.0, 150.0, 300)
ax2.scatter(age_cc, y_cc, color="#888888", alpha=0.28, s=10, label="411 specimens")
poly_styles = [(1, COLORS["cerulean"], ":"), (2, COLORS["coral"], "-."), (3, COLORS["crimson"], "-")]
for deg, col_p, ls_p in poly_styles:
    fit_p = lm.fit(lm.add_constant(lm.polynomial(age_cc, deg)), y_cc)
    yp_ext = lm.add_constant(lm.polynomial(tt_extrap, deg)) @ fit_p["coef"]
    ax2.plot(tt_extrap, yp_ext, ls=ls_p, color=col_p, lw=1.5, label=f"Poly deg {deg} ($R^2_{{\\mathrm{{adj}}}}={fit_p['adj_r2']:.2f}$)")

fit_log1 = lm.fit(lm.design(np.log(age_cc)), y_cc)
ax2.plot(
    tt_extrap,
    fit_log1["coef"][0] + fit_log1["coef"][1] * np.log(tt_extrap),
    "--",
    color=COLORS["cobalt"],
    lw=1.8,
    label=f"Log kinetics ($R^2_{{\\mathrm{{adj}}}}={fit_log1['adj_r2']:.2f}$)",
)
ax2.axvline(90.0, ls=":", color="#444444", lw=0.9)
ax2.set_xlabel("Curing age $t$ (days)")
ax2.set_ylabel("Compressive strength $f_c$ (MPa)")
ax2.set_xlim(0.0, 152.0)
ax2.set_ylim(5.0, 92.0)
ax2.legend(loc="lower right", fontsize=7.0)
panel_label(ax2, "(b)", x=0.05, y=0.94)

show_figure(fig, "ch02_categorical_and_extrapolation")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Frisch–Waugh–Lovell unmasks confounding:** Because early-age cylinders in the synthetic plant log were mixed wetter, simple regression on $w/c$ (`dashed crimson line`, slope $-112.6\text{ MPa}$ ) mistakenly blames water content for the low strength of young concrete. Projecting both $\mathbf{y}$ and $\mathbf{x}_{w/c}$ orthogonal to $[\mathbf{1}, \log t]$ aligns the added-variable cloud (`solid cobalt line`) right along the true physical partial slope ( $-51.3\text{ MPa}$ vs. $-50.0\text{ MPa}$ truth).
# - **Figure 1(b) — Physical meaning of the $\log t \times (w/c - 0.50)$ interaction:** On logarithmic time axes, each fixed $w/c$ mix follows a straight line whose slope is $\hat{\beta}_{\log t} + \hat{\beta}_{12}(w/c - 0.50) = 11.38 - 24.33(w/c - 0.50)$. A low-porosity $w/c = 0.40$ mix (`cobalt circles`) gains $13.81\text{ MPa}$ per unit $\log t$, whereas a wet $w/c = 0.60$ mix (`crimson diamonds`) gains only $8.95\text{ MPa}$ per unit $\log t$, widening the strength penalty of excess mix water from $3\text{ days}$ to $90\text{ days}$ ( $F = 286.23$, $p = 6.32 \times 10^{-49}$ ).
# - **Figure 2(a) & 2(b) — Categorical validation and danger of polynomial extrapolation:** In panel `(a)`, the unconstrained treatment-coded age estimates (`crimson circles`) sit directly on the single-parameter $\log t$ curve (`cobalt curve`), confirming logarithmic hydration kinetics across $[3, 90]\text{ days}$. In panel `(b)`, quadratic and cubic polynomials reach $R^2_{\mathrm{adj}} = 0.81$ and $0.83$ inside $[3, 90]\text{ days}$ (left of the dotted divider, comparable to $0.84$ for single-term $\log t$ ), yet diverge wildly past $90\text{ days}$ — the quadratic turning downward toward $37\text{ MPa}$ and the cubic shooting past $90\text{ MPa}$ — illustrating why mechanistic functional form governs extrapolation.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Partial slopes residualize all other predictors:** By Frisch–Waugh–Lovell, $\hat{\beta}_j$ in multiple regression equals the simple slope of residualized response $\tilde{\mathbf{y}}$ on residualized predictor $\tilde{\mathbf{x}}_j$, eliminating omitted-variable bias from observed confounders.
# - **Center continuous predictors before forming interactions:** Centering at physical reference levels (such as $w/c = 0.50$ and mean $\log t$ ) makes main effects directly interpretable at the operating center and suppresses artificial multicollinearity.
# - **Audit physical bounds and functional form before trusting $R^2$:** Data cleaning on documented unit/sentinel rules and physically monotone transformations ( $\log t$ ) prevent severe distortion from entry errors and polynomial boundary runoff.
#
# ### Self-Check Questions
#
# 1. **Question:** Under what two conditions does omitting predictor $\mathbf{x}_2$ leave the simple OLS slope $\tilde{\beta}_1$ unbiased for $\beta_1$?
#
#    **Answer:** From $\mathbb{E}[\tilde{\boldsymbol{\beta}}_1 \mid \mathbf{X}] = \boldsymbol{\beta}_1 + (\mathbf{X}_1^{\top}\mathbf{X}_1)^{-1}\mathbf{X}_1^{\top}\mathbf{x}_2 \beta_2$, omission bias vanishes either when $\beta_2 = 0$ ( $\mathbf{x}_2$ has no true partial effect on $y$ ) or when $\mathbf{X}_1^{\top}\mathbf{x}_2 = \mathbf{0}$ ( $\mathbf{x}_2$ has zero sample covariance with $\mathbf{x}_1$, as in a balanced factorial experiment).
#
# 2. **Question:** In the categorical age model `fit_cat` (reference level $3\text{ days}$, with $w/c$ centered at $0.50$, cement centered at $360\text{ kg/m}^3$, `SP = 0`, `agg20 = 0`), what physical specimen does the intercept $\hat{\beta}_0$ represent?
#
#    **Answer:** Because all continuous covariates are centered at $(w/c = 0.50, \text{cement} = 360\text{ kg/m}^3)$ and all binary indicators equal zero at (`age = 3 d`, `SP = 0`, `aggregate != 20 mm`), $\hat{\beta}_0 = 28.59\text{ MPa}$ is the directly interpretable mean 3-day compressive strength of that baseline mix.
#
# 3. **Question:** Why does centering $u_1 = z_1 - z_{1,0}$ and $u_2 = z_2 - z_{2,0}$ leave the interaction coefficient $\hat{\beta}_{12}$, fitted values $\hat{\mathbf{y}}$, and $R^2$ completely unchanged while changing $\hat{\beta}_1$ and $\hat{\beta}_2$?
#
#    **Answer:** Expanding $(z_1 - z_{1,0})(z_2 - z_{2,0}) = z_1 z_2 - z_{2,0} z_1 - z_{1,0} z_2 + z_{1,0} z_{2,0}$ shows that centering applies an invertible triangular basis transformation within the exact same 4-column subspace $\mathcal{C}([\mathbf{1}, \mathbf{z}_1, \mathbf{z}_2, \mathbf{z}_1 \odot \mathbf{z}_2])$, preserving the projection $\hat{\mathbf{y}}$ and highest-order coefficient $\hat{\beta}_{12}$.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Factor-level age vs. continuous $\log(\text{age})$ nesting test:** On the 411-row cleaned `concrete.csv` dataset, fit strength on $(w/c - 0.50)$ plus treatment-coded age dummies ( $p = 6$ parameters) and compare it against strength on $(w/c - 0.50)$ plus $\log(\text{age})$ ( $p = 3$ parameters). Verify algebraically that the $\log(\text{age})$ column lies strictly inside the column space of $[\mathbf{1}, \mathbf{D}_{\mathrm{age}}]$ (so the continuous log model is genuinely nested inside the factor model), run `lm.nested_f`, compare $R^2_{\mathrm{adj}}$ and $\mathrm{AIC}$, and state which model you would report.
# 2. **Testing a superplasticizer-by-water/cement interaction:** Starting from Chapter 02's 7-parameter centered concrete model `X_int`, append the interaction column $\mathrm{SP} \times (w/c - 0.50)$ and test whether superplasticizer alters the $w/c$ slope via `lm.nested_f`. Plot fitted strength at mean $\log(\text{age})$ across $w/c \in [0.35, 0.65]$ for `SP = 0` and `SP = 1` with 95% confidence bands.
# 3. **Treatment dummy encoder and dummy-trap rank verification from scratch:** Write a pure-NumPy function `dummies_from_scratch(categories, drop_first=True)` returning `(D, used_levels)` with sorted unique categories and first-level reference coding. Verify exact array equality with `lm.dummies(clean_cc["age_days"])`, verify that row sums of `D` equal $\mathbb{I}(\text{age} > 3)$, and confirm that passing `drop_first=False` into `lm.fit(lm.design(D_full), y_cc)` raises `np.linalg.LinAlgError`.
#
# [Worked Solutions](../solutions/02_solutions.ipynb)
