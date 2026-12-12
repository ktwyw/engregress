# %% [markdown]
# # 08 · Transformations, Polynomials, and Regression Splines
#
# "Linear regression" requires linearity in the unknown parameters $\boldsymbol{\beta}$, not a straight-line relationship between raw physical variables. Through nonlinear response transformations and flexible basis expansions $\boldsymbol{\phi}(x) = [\phi_1(x), \dots, \phi_m(x)]^{\top}$, the QR linear solver accommodates power laws, saturation curves, and regime transitions such as building heating/cooling balance temperatures. This chapter derives the Box–Cox profile log-likelihood (`tr.box_cox_search`) and exposes when a response transform trades variance stability against mean-function linearity; contrasts global orthogonal polynomials (`lm.polynomial(..., orthogonal=True)`) and Runge boundary oscillation against local B-splines (`tr.bspline`), natural cubic splines (`tr.natural_spline`), and piecewise-linear hinges (`tr.piecewise_linear`); and selects basis complexity via exact leave-one-out PRESS cross-validation (`sel.loocv`).
#
# **Course:** *Regression Analysis from Scratch in Python* — Part II: Assumptions, Structure, and Selection
# **Prerequisites:** Chapter 04 (RESET and Residual Tests), Chapter 05 (Variance Modeling), and Chapter 07 (Basis Conditioning).
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive** and maximize the Jacobian-adjusted Box–Cox profile log-likelihood (`tr.box_cox_loglik`, `tr.box_cox_search`) and test whether a power transform repairs variance and normality without breaking mean linearity (`dg.reset`).
# 2. **Construct** out-of-sample orthonormal polynomials via the three-term Stieltjes recurrence (`lm.polynomial(..., orthogonal=True, return_basis=True)`), decoupling numerical Vandermonde conditioning from global Runge boundary oscillation.
# 3. **Build** piecewise-linear hinges, Cox–de Boor B-splines (`tr.bspline`), and boundary-linearized natural cubic splines (`tr.natural_spline`), selecting interior knot counts by exact PRESS leave-one-out cross-validation (`sel.loocv`).
# 4. **Distinguish** monotonically non-increasing residual sum of squares ( $\mathrm{RSS}$ ) on nested bases from the in-sample residual standard deviation $s = \sqrt{\mathrm{RSS} / (n - p)}$, which can tick upward when added knots do not justify lost degrees of freedom.
#
# ### Engineering Context
#
# Engineers face two distinct nonlinear modeling decisions. First, on `concrete.csv`, technicians often apply $\ln(\text{strength})$ reflexively to stabilize constant-CV scatter — yet if mix predictors act additively in $\mathrm{MPa}$, taking logarithms warps the physical mean surface into false interactions and curvature. Second, in thermal energy auditing (`energy.csv`), heating and cooling equipment turns on sharply across deadband balance temperatures ( $T_{\mathrm{H}} \approx 15\ ^\circ\mathrm{C}$, $T_{\mathrm{C}} \approx 22\ ^\circ\mathrm{C}$ ); comparing an unconstrained natural cubic spline against a two-knot broken-stick hinge tests the physical deadband hypothesis directly before interpreting slope coefficients.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# ### Box–Cox Power Transformations and the Change-of-Variables Jacobian
#
# For strictly positive responses $y_i > 0$, Box and Cox (1964) defined the continuous one-parameter family
#
# $$
# z_i^{(\lambda)} = \begin{cases} \dfrac{y_i^{\lambda} - 1}{\lambda}, & \lambda \ne 0, \\[8pt] \ln y_i, & \lambda = 0. \end{cases}
# $$
#
# Assuming the transformed vector satisfies the homoscedastic normal linear model $\mathbf{z}^{(\lambda)} \sim \mathcal{N}(\mathbf{X}\boldsymbol{\beta}, \sigma^2 \mathbf{I}_n)$, the joint density of the *original* observations $\mathbf{y}$ requires multiplying by the Jacobian determinant $\prod_{i=1}^n \lvert \mathrm{d}z_i^{(\lambda)} / \mathrm{d}y_i \rvert = \prod_{i=1}^n y_i^{\lambda - 1}$. Profiling out $(\hat{\boldsymbol{\beta}}(\lambda), \hat{\sigma}_{\mathrm{ML}}^2(\lambda))$ with $\hat{\sigma}_{\mathrm{ML}}^2(\lambda) = \mathrm{RSS}(\lambda) / n$ yields (up to an additive constant independent of $\lambda$ ) the **Box–Cox profile log-likelihood**:
#
# $$
# \ell_p(\lambda) = -\frac{n}{2}\ln\left(\frac{\mathrm{RSS}(\lambda)}{n}\right) + (\lambda - 1)\sum_{i=1}^n \ln y_i.
# $$
#
# By Wilk's likelihood-ratio theorem, an asymptotic $1 - \alpha$ confidence region for $\lambda$ is $\{\lambda : \ell_p(\lambda) \ge \ell_p(\hat{\lambda}) - \frac{1}{2}\chi_{1, 1-\alpha}^2\}$.
#
# ### Stieltjes Orthonormal Polynomials vs. Piecewise Cubic Splines
#
# Raw monomial columns $[1, x, x^2, \dots, x^d]$ rapidly lose numerical rank on $[0, 1]$ because high powers look nearly parallel (the Hilbert/Vandermonde conditioning trap). The **three-term Stieltjes recurrence** generates degree $k$ polynomials $q_k(x)$ that are discrete-orthonormal on the training abscissas $\{x_i\}_{i=1}^n$ ( $\mathbf{Q}^{\top}\mathbf{Q} = \mathbf{I}_{d+1}$ with $q_0(x) \equiv n^{-1/2}$ ):
#
# $$
# v_{k+1}(x) = (x - \alpha_k) q_k(x) - \beta_k q_{k-1}(x), \qquad q_{k+1}(x) = \frac{v_{k+1}(x)}{\gamma_k}, \qquad \alpha_k = \sum_{i=1}^n x_i q_k(x_i)^2,
# $$
#
# where $\gamma_k = \lVert v_{k+1}(\mathbf{x}_{\mathrm{train}}) \rVert_2$ and $\beta_k = \gamma_{k-1}$ ( $\beta_0 = 0$ ). Storing $(\{\alpha_k\}, \{\beta_k\}, \{\gamma_k\}, n)$ evaluates the exact same basis at arbitrary test locations $x_{\mathrm{new}}$ (`lm.polynomial(x_new, basis=basis)`). Orthonormalization cures **numerical** ill-conditioning ( $\kappa = 1$ ), yet $\operatorname{span}\{1, x, \dots, x^d\}$ remains a *global* polynomial space subject to **Runge boundary oscillation**.
#
# **Regression splines** eliminate global coupling by joining low-degree polynomials across $K$ interior knots $\xi_1 < \dots < \xi_K$ inside boundary knots $[\xi_0, \xi_{K+1}]$:
#
# - **Cubic spline space ( $K + 4$ total parameters):** Piecewise cubics with continuous value, first derivative, and second derivative ( $C^2$ ) across every interior knot, represented either by the poorly conditioned truncated-power basis $[1, x, x^2, x^3, (x - \xi_1)_+^3, \dots, (x - \xi_K)_+^3]$ or by the compactly supported, well-conditioned **B-spline basis** $B_{j, 3}(x)$ (`tr.bspline`) built via the Cox–de Boor recursion.
# - **Natural cubic spline ( $K + 2$ total parameters):** Enforces zero second and third derivatives outside $[\xi_0, \xi_{K+1}]$ so the fitted curve extrapolates *linearly* beyond both boundary knots (`tr.natural_spline`), saving two boundary parameters and cutting endpoint variance dramatically:
#
# $$
# N_1(x) = 1, \qquad N_2(x) = x, \qquad N_{j+2}(x) = d_j(x) - d_K(x) \quad (j = 1, \dots, K),
# $$
#
# where $d_j(x) = \left[(x - \xi_j)_+^3 - (x - \xi_{K+1})_+^3\right] / (\xi_{K+1} - \xi_j)$ for knots $\xi_0 < \xi_1 < \dots < \xi_K < \xi_{K+1}$ (with $\xi_0, \xi_{K+1}$ playing the role of the $K + 2$ total knots in Hastie, Tibshirani, and Friedman's indexing).
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\lambda, z_i^{(\lambda)}$ | Box–Cox power exponent and transformed response | Dimensionless, $y^{\lambda}$ units |
# | $\ell_p(\lambda)$ | Jacobian-corrected Box–Cox profile log-likelihood | Dimensionless log-density |
# | $\alpha_k, \beta_k, \gamma_k$ | Stieltjes three-term recurrence shifts and step norms | Predictor units |
# | $\xi_1 < \dots < \xi_K$ | Interior spline knot locations inside boundary $[\xi_0, \xi_{K+1}]$ | Predictor units |
# | $B_{j, d}(x), N_j(x)$ | Degree $d$ B-spline basis and natural cubic spline basis columns | Dimensionless / predictor units |
# | $\mathrm{RSS}, s$ | Residual sum of squares and unbiased residual SD $\sqrt{\mathrm{RSS}/(n - p)}$ | Response$^2$, response units |

# %%
from engregress import datasets, models, robust
from engregress import diagnostics as dg
from engregress import linear as lm
from engregress import selection as sel
from engregress import transforms as tr

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We verify three core algorithms from scratch in pure NumPy before running the full `engregress` workflow:
#
# 1. **Box–Cox profile log-likelihood** $\ell_p(\lambda)$ at $\lambda = 0.30$ on the cleaned `concrete.csv` dataset ( $n = 411$ ).
# 2. **Out-of-sample Stieltjes orthonormal polynomial recurrence** (`degree = 10`) on $n = 120$ draws of `models.nonlinear_truth`, checking training-set orthonormality $\mathbf{P}^{\top}\mathbf{P} = \mathbf{I}_{10}$, out-of-sample evaluation on a dense test grid against `lm.polynomial(xx, basis=basis)`, and condition-number improvement over raw Vandermonde powers.
# 3. **Natural cubic spline truncated-power construction** against `tr.natural_spline`.

# %%
cc_df = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
clean_cc = cc_df[(cc_df.strength_MPa < 1000.0) & (cc_df.water_cement > 0.0)].reset_index(drop=True)
y_cc = clean_cc.strength_MPa.to_numpy(float)
la_cc = np.log(clean_cc.age_days.to_numpy(float))
lac_cc = la_cc - la_cc.mean()
wcc_cc = clean_cc.water_cement.to_numpy(float) - 0.50
X_cc = lm.design(
    lac_cc,
    wcc_cc,
    clean_cc.superplasticizer.to_numpy(float),
    clean_cc.cement_kg_m3.to_numpy(float) - 360.0,
    (clean_cc.aggregate_mm == 20).to_numpy(float),
    lac_cc * wcc_cc,
)

# Step 1: Pure-NumPy Box-Cox profile log-likelihood at lambda = 0.30
lam_test = 0.30
z_bc_np = np.expm1(lam_test * np.log(y_cc)) / lam_test
Q_cc, R_cc = np.linalg.qr(X_cc)
b_bc_np = np.linalg.solve(R_cc, Q_cc.T @ z_bc_np)
rss_bc_np = float(np.sum((z_bc_np - X_cc @ b_bc_np) ** 2))
ll_bc_np = -0.5 * len(y_cc) * math.log(rss_bc_np / len(y_cc)) + (lam_test - 1.0) * float(np.sum(np.log(y_cc)))
err_bc = abs(ll_bc_np - tr.box_cox_loglik(X_cc, y_cc, lam_test))

# Step 2: Pure-NumPy Stieltjes three-term recurrence with out-of-sample test evaluation (degree = 10)
sim_nl = models.nonlinear_truth(120, R(1), sd=0.25)
x_nl, y_nl = sim_nl["x"], sim_nl["y"]
xx_grid = np.linspace(0.0, 1.0, 301)
deg_st = 10

n_tr = len(x_nl)
q0_tr = np.full(n_tr, 1.0 / math.sqrt(n_tr))
q_prev_tr, q_curr_tr = np.zeros(n_tr), q0_tr.copy()
alphas_np, betas_np, norms_np, cols_tr = [], [], [], []
for k_idx in range(deg_st):
    alpha_k = float(np.dot(x_nl * q_curr_tr, q_curr_tr))
    beta_k = 0.0 if k_idx == 0 else norms_np[-1]
    v_vec = (x_nl - alpha_k) * q_curr_tr - beta_k * q_prev_tr
    v_vec = v_vec - float(np.dot(v_vec, q0_tr)) * q0_tr
    for prev_c in cols_tr:
        v_vec = v_vec - float(np.dot(v_vec, prev_c)) * prev_c
    gamma_k = float(np.linalg.norm(v_vec))
    q_next_tr = v_vec / gamma_k
    alphas_np.append(alpha_k)
    betas_np.append(beta_k)
    norms_np.append(gamma_k)
    cols_tr.append(q_next_tr)
    q_prev_tr, q_curr_tr = q_curr_tr, q_next_tr
P_tr_np = np.column_stack(cols_tr)

# Evaluate stored Stieltjes recurrence out-of-sample on xx_grid
q_prev_te = np.zeros_like(xx_grid)
q_curr_te = np.full_like(xx_grid, 1.0 / math.sqrt(n_tr))
cols_te = []
for k_idx in range(deg_st):
    v_te = (xx_grid - alphas_np[k_idx]) * q_curr_te - betas_np[k_idx] * q_prev_te
    q_next_te = v_te / norms_np[k_idx]
    cols_te.append(q_next_te)
    q_prev_te, q_curr_te = q_curr_te, q_next_te
P_te_np = np.column_stack(cols_te)

P_tr_ref, basis_ref = lm.polynomial(x_nl, deg_st, orthogonal=True, return_basis=True)
P_te_ref = lm.polynomial(xx_grid, basis=basis_ref)
orth_err = float(np.max(np.abs(P_tr_np.T @ P_tr_np - np.eye(deg_st))))
err_st_te = float(np.max(np.abs(P_te_np - P_te_ref)))

cond_vand = dg.condition_number(lm.add_constant(lm.polynomial(x_nl, deg_st, orthogonal=False)))["kappa"]
cond_stieltjes = dg.condition_number(lm.add_constant(P_tr_ref))["kappa"]

# Step 3: Pure-NumPy natural cubic spline basis vs tr.natural_spline
knots_4 = tr.quantile_knots(x_nl, 4)
all_k = np.r_[0.0, np.sort(knots_4), 1.0]
K_tot = len(all_k)
d_fn = lambda j_idx, pts: (np.maximum(pts - all_k[j_idx], 0.0) ** 3 - np.maximum(pts - all_k[K_tot - 1], 0.0) ** 3) / (
    all_k[K_tot - 1] - all_k[j_idx]
)
ns_np = np.column_stack([xx_grid] + [d_fn(j_idx, xx_grid) - d_fn(K_tot - 2, xx_grid) for j_idx in range(K_tot - 2)])
err_ns = float(np.max(np.abs(ns_np - tr.natural_spline(xx_grid, knots_4, boundary=(0.0, 1.0)))))

assert err_bc < 1e-12, f"Box-Cox loglik mismatch: {err_bc}"
assert orth_err < 1e-14 and err_st_te < 1e-13, f"Stieltjes polynomial mismatch: {orth_err}, {err_st_te}"
assert cond_stieltjes < 1.01 and cond_vand > 1e5, f"Expected Stieltjes kappa ~ 1 vs Vandermonde > 1e5: {cond_stieltjes}, {cond_vand}"
assert err_ns < 1e-14, f"Natural cubic spline basis mismatch: {err_ns}"

print(f"Box-Cox profile loglik (lam = 0.30): manual = {ll_bc_np:.4f}, diff vs library = {err_bc:.2e}")
print(f"Stieltjes degree-10 training ||P^T P - I||_max = {orth_err:.2e}; out-of-sample max diff = {err_st_te:.2e}")
print(f"Degree-10 scaled condition number: raw Vandermonde = {cond_vand:.1e}, Stieltjes orthogonal = {cond_stieltjes:.4f}")
print(f"Natural cubic spline basis max diff vs tr.natural_spline = {err_ns:.2e}")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Never refit orthogonal polynomials independently on test points:** Calling `lm.polynomial(x_test, deg, orthogonal=True)` *without* passing `basis=basis` orthogonalizes with respect to the *test* distribution rather than the training inner product, scrambling every column scale and shift $(\alpha_k, \beta_k, \gamma_k)$. Always capture `P_tr, basis = lm.polynomial(x_train, deg, orthogonal=True, return_basis=True)` and evaluate `lm.polynomial(x_test, basis=basis)`.
# 2. **Omitting the Box–Cox Jacobian invalidates $\lambda$ comparisons:** Minimizing raw $\mathrm{RSS}(z^{(\lambda)})$ without $+(\lambda - 1)\sum\ln y_i$ favors values of $\lambda$ that compress the numerical variance of $z^{(\lambda)}$ artificially.
# 3. **Collinearity of the B-spline partition of unity with an intercept:** Because B-spline columns satisfy $\sum_{j=1}^{K + d + 1} B_{j, d}(x) \equiv 1$ everywhere (`tr.bspline`), prepending a constant intercept column creates exact rank deficiency unless one B-spline column is dropped (`tr.bspline(...)[:, 1:]`) or `intercept=False` is used.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We execute three empirical and synthetic studies:
#
# 1. **Box–Cox compromise on `concrete.csv`:** Finding $\hat{\lambda}$ and its $95\%$ profile-likelihood interval with `tr.box_cox_search`, then testing variance stability (`dg.breusch_pagan`), functional-form linearity (`dg.reset`), and normality (`dg.jarque_bera`) across $\lambda \in \{1.0, 0.5, 0.0\}$.
# 2. **Polynomials vs. splines and knot selection by PRESS LOOCV:** Comparing Stieltjes polynomials (`deg = 3, 6, 12`) against 4-knot B-splines and natural cubic splines on `models.nonlinear_truth`, and tabulating `RSS`, `in-sample residual SD`, and `LOOCV RMSE` across $K = 1 \dots 12$ interior knots.
# 3. **Broken-stick degree-day hinges vs. unconstrained natural spline on `energy.csv`:** Using the covariate-adjusted Tukey-cleaned building energy record ( $n = 714$ clean days after removing exact doubled week `610..616`), scanning candidate heating/cooling balance temperatures $(T_{\mathrm{H}}, T_{\mathrm{C}})$ and comparing the best hinge model against a 5-knot natural cubic spline in temperature.

# %%
bc_res = tr.box_cox_search(X_cc, y_cc)
print(f"Concrete Box-Cox MLE: lambda_hat = {bc_res['lambda']:.2f}, 95% profile-likelihood CI = ({bc_res['ci'][0]:.2f}, {bc_res['ci'][1]:.2f})\n")

scale_rows = []
for lam_v, label in ((1.0, "Raw strength (lam = 1.0)"), (bc_res["lambda"], f"Box-Cox MLE (lam = {bc_res['lambda']:.2f})"), (0.5, "Square-root (lam = 0.5)"), (0.0, "Log strength (lam = 0.0)")):
    r_lam = lm.fit(X_cc, tr.box_cox(y_cc, lam_v))
    bp_p = dg.breusch_pagan(r_lam, lm.design(r_lam["fitted"]))["p"]
    reset_p = dg.reset(r_lam)["p"]
    jb_p = dg.jarque_bera(r_lam["resid"])["p"]
    scale_rows.append((label, bp_p, reset_p, jb_p))

table(scale_rows, ["Response transformation", "Breusch-Pagan p (variance)", "RESET p (mean linearity)", "Jarque-Bera p (normality)"], fmt="%.3e")

# Knot selection across K = 1..10 quantile interior knots + nested dyadic comparison
knot_rows = []
for K_int in range(1, 11):
    kn_q = tr.quantile_knots(x_nl, K_int)
    B_ns = lm.add_constant(tr.natural_spline(x_nl, kn_q, boundary=(0.0, 1.0)))
    fit_ns = lm.fit(B_ns, y_nl)
    loo_ns = sel.loocv(B_ns, y_nl)
    knot_rows.append((K_int, B_ns.shape[1], fit_ns["rss"], fit_ns["sigma"], loo_ns["rmse"]))

print("\nNatural cubic spline complexity scan on nonlinear_truth (true noise SD = 0.2500):")
table(knot_rows, ["Interior knots K", "Params p", "In-sample RSS", "Residual SD s", "LOOCV RMSE"], fmt="%.4f")

# Verify strictly nested knot sets decrease RSS monotonically while residual SD s ticks upward
nested_k1 = [0.20, 0.40, 0.60, 0.80]
nested_k2 = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
r_nest1 = lm.fit(lm.add_constant(tr.natural_spline(x_nl, nested_k1, boundary=(0.0, 1.0))), y_nl)
r_nest2 = lm.fit(lm.add_constant(tr.natural_spline(x_nl, nested_k2, boundary=(0.0, 1.0))), y_nl)
print(
    f"\nStrictly nested knots (4 -> 9): RSS drops {r_nest1['rss']:.4f} -> {r_nest2['rss']:.4f}, "
    f"while residual SD s = sqrt(RSS/(n-p)) ticks up {r_nest1['sigma']:.4f} -> {r_nest2['sigma']:.4f}"
)

# Broken-stick hinge scan and natural-spline check on Tukey-cleaned energy.csv
en_obs = pd.read_csv(datasets.path("energy.csv"), comment="#").dropna().reset_index(drop=True)
X0_en = lm.design(
    np.maximum(15.0 - en_obs.temp_C, 0.0),
    np.maximum(en_obs.temp_C - 22.0, 0.0),
    en_obs.weekday,
    en_obs.holiday,
)
rb_en = robust.m_estimate(X0_en, en_obs.energy_kWh.to_numpy(float), "tukey")
en_clean = en_obs.loc[rb_en["weights"] > 0.0].reset_index(drop=True)

hinge_rows = []
for th, tc in ((12.0, 20.0), (15.0, 22.0), (17.0, 24.0), (15.0, 25.0)):
    Xh_en = lm.design(
        np.maximum(th - en_clean.temp_C.to_numpy(float), 0.0),
        np.maximum(en_clean.temp_C.to_numpy(float) - tc, 0.0),
        en_clean.weekday,
        en_clean.holiday,
    )
    rh_en = lm.fit(Xh_en, en_clean.energy_kWh.to_numpy(float))
    hinge_rows.append((th, tc, rh_en["rss"], rh_en["coef"][1], rh_en["coef"][2]))

print("\nDegree-day balance-temperature hinge scan on Tukey-cleaned energy.csv (n = 714):")
table(hinge_rows, ["Heating base (C)", "Cooling base (C)", "OLS RSS (kWh^2)", "Heating slope", "Cooling slope"], fmt="%.4g")

assert 0.50 < bc_res["lambda"] < 0.85 and bc_res["ci"][0] > 0.0 and bc_res["ci"][1] < 1.0, (
    "Concrete Box-Cox 95% CI should exclude both log (0) and raw (1) scales"
)
assert scale_rows[0][2] > 0.10 and scale_rows[-1][2] < 1e-10, "Raw scale passes RESET (> 0.10) while log scale fails RESET (< 1e-10)"
assert r_nest2["rss"] <= r_nest1["rss"] and r_nest2["sigma"] > r_nest1["sigma"], (
    "Nested spline bases must never increase RSS, while residual SD s ticks up when extra knots add < s^2 reduction"
)
assert min(knot_rows, key=lambda r_k: r_k[4])[0] in (2, 3, 4), "LOOCV should select a parsimonious 2-to-4 interior knot spline"
assert min(hinge_rows, key=lambda r_h: r_h[2])[:2] == (15.0, 22.0), "Hinge RSS scan must prefer true (15 C, 22 C) balance points"

# %%
# Figure 1: (a) Concrete Box-Cox profile log-likelihood; (b) Broken-stick hinge vs 5-knot natural spline on energy.csv
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

ll_shift = bc_res["loglik"] - float(np.max(bc_res["loglik"]))
ax1.axvspan(bc_res["ci"][0], bc_res["ci"][1], color=COLORS["peach"], alpha=0.90, label="95% profile CI")
ax1.axhline(-0.5 * 3.841459, ls=":", color="#555555", lw=1.0, label=r"$-\frac{1}{2}\chi_{1,0.95}^2$ cutoff")
ax1.axvline(0.0, ls="--", color=COLORS["cerulean"], lw=1.1, label=r"Log ($\lambda = 0$)")
ax1.axvline(1.0, ls="-.", color=COLORS["cobalt"], lw=1.1, label=r"Raw ($\lambda = 1$)")
ax1.plot(bc_res["lambdas"], ll_shift, "-", color=COLORS["crimson"], lw=1.8)
ax1.set_xlabel(r"Box–Cox power parameter $\lambda$ (-)")
ax1.set_ylabel(r"Relative profile $\ell_p(\lambda) - \ell_{\max}$ (-)")
ax1.set_xlim(-0.64, 1.42)
ax1.set_ylim(-38.0, 2.5)
ax1.legend(loc="lower left", fontsize=7.4)
panel_label(ax1, "(a)", x=0.88, y=0.95)

B_temp_tr = tr.natural_spline(en_clean.temp_C.to_numpy(float), [5.0, 10.0, 15.0, 20.0, 25.0], boundary=(-10.0, 32.0))
X_ns_en = np.column_stack([lm.add_constant(B_temp_tr), en_clean.weekday.to_numpy(float), en_clean.holiday.to_numpy(float)])
r_ns_en = lm.fit(X_ns_en, en_clean.energy_kWh.to_numpy(float))

X_hg_en = lm.design(
    np.maximum(15.0 - en_clean.temp_C.to_numpy(float), 0.0),
    np.maximum(en_clean.temp_C.to_numpy(float) - 22.0, 0.0),
    en_clean.weekday,
    en_clean.holiday,
)
r_hg_en = lm.fit(X_hg_en, en_clean.energy_kWh.to_numpy(float))

t_grid_en = np.linspace(-8.0, 30.0, 220)
y_ns_curve = lm.add_constant(tr.natural_spline(t_grid_en, [5.0, 10.0, 15.0, 20.0, 25.0], boundary=(-10.0, 32.0))) @ r_ns_en["coef"][:7]
y_hg_curve = (
    r_hg_en["coef"][0]
    + r_hg_en["coef"][1] * np.maximum(15.0 - t_grid_en, 0.0)
    + r_hg_en["coef"][2] * np.maximum(t_grid_en - 22.0, 0.0)
)
y_en_adj = (
    en_clean.energy_kWh.to_numpy(float)
    - r_ns_en["coef"][-2] * en_clean.weekday.to_numpy(float)
    - r_ns_en["coef"][-1] * en_clean.holiday.to_numpy(float)
)

ax2.scatter(en_clean.temp_C, y_en_adj, s=9, color=COLORS["cerulean"], alpha=0.35, edgecolors="none", label="Cleaned days (714)")
ax2.plot(t_grid_en, y_ns_curve, "-", color=COLORS["cobalt"], lw=1.8, label="5-knot natural spline")
ax2.plot(t_grid_en, y_hg_curve, "--", color=COLORS["crimson"], lw=1.6, label="Hinge (15 C, 22 C)")
ax2.axvline(15.0, ls=":", color="#666666", lw=0.9)
ax2.axvline(22.0, ls=":", color="#666666", lw=0.9)
ax2.set_xlabel(r"Outdoor temperature $T_t$ ($^\circ\mathrm{C}$)")
ax2.set_ylabel("Occupancy-adjusted load (kWh)")
ax2.set_xlim(-9.0, 31.0)
ax2.set_ylim(230.0, 820.0)
ax2.legend(loc="upper right", fontsize=7.4)
panel_label(ax2, "(b)", x=0.04, y=0.18)

show_figure(fig, "ch08_boxcox_and_energy_hinge")

# %%
# Figure 2: (a) Out-of-sample Stieltjes orthogonal polynomials (Runge oscillation); (b) B-spline vs natural cubic spline
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

y_true_grid = sim_nl["f"](xx_grid)
ax1.scatter(x_nl, y_nl, s=11, color="#888888", alpha=0.55, edgecolors="none")
ax1.plot(xx_grid, y_true_grid, "k:", lw=1.3, label="True curve")
poly_specs = ((3, COLORS["cerulean"], "--"), (6, COLORS["cobalt"], "-"), (12, COLORS["crimson"], "-."))
for deg_p, col_p, ls_p in poly_specs:
    P_tr_p, b_info_p = lm.polynomial(x_nl, deg_p, orthogonal=True, return_basis=True)
    r_p = lm.fit(lm.add_constant(P_tr_p), y_nl)
    y_hat_p = lm.add_constant(lm.polynomial(xx_grid, basis=b_info_p)) @ r_p["coef"]
    ax1.plot(xx_grid, y_hat_p, ls=ls_p, color=col_p, lw=1.5, label=f"Stieltjes deg {deg_p}")
ax1.set_xlabel("Predictor $x$ (-)")
ax1.set_ylabel("Response $y$ (-)")
ax1.set_xlim(-0.02, 1.02)
ax1.set_ylim(-1.85, 2.35)
ax1.legend(loc="upper right", fontsize=7.4)
panel_label(ax1, "(a)", x=0.04, y=0.95)

ax2.scatter(x_nl, y_nl, s=11, color="#888888", alpha=0.55, edgecolors="none")
ax2.plot(xx_grid, y_true_grid, "k:", lw=1.3, label="True curve")
B_bs_tr = lm.add_constant(tr.bspline(x_nl, knots_4, degree=3, boundary=(0.0, 1.0))[:, 1:])
B_bs_te = lm.add_constant(tr.bspline(xx_grid, knots_4, degree=3, boundary=(0.0, 1.0))[:, 1:])
r_bs = lm.fit(B_bs_tr, y_nl)
pred_bs = lm.predict(r_bs, B_bs_te)

B_ns_tr = lm.add_constant(tr.natural_spline(x_nl, knots_4, boundary=(0.0, 1.0)))
B_ns_te = lm.add_constant(tr.natural_spline(xx_grid, knots_4, boundary=(0.0, 1.0)))
r_ns = lm.fit(B_ns_tr, y_nl)
pred_ns = lm.predict(r_ns, B_ns_te)

ax2.fill_between(xx_grid, pred_ns["ci"][:, 0], pred_ns["ci"][:, 1], color=COLORS["ice"], alpha=0.95, label="Natural 95% CI")
ax2.plot(xx_grid, pred_bs["mean"], "--", color=COLORS["coral"], lw=1.6, label=f"Cubic B-spline (p={r_bs['n_params']})")
ax2.plot(xx_grid, pred_ns["mean"], "-", color=COLORS["cobalt"], lw=1.7, label=f"Natural spline (p={r_ns['n_params']})")
for kn_v in knots_4:
    ax2.axvline(kn_v, ymax=0.07, color="#444444", lw=1.0)
ax2.set_xlabel("Predictor $x$ (-)")
ax2.set_ylabel("Response $y$ (-)")
ax2.set_xlim(-0.02, 1.02)
ax2.set_ylim(-1.85, 2.35)
ax2.legend(loc="upper right", fontsize=7.3)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "ch08_runge_polynomials_vs_splines")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Box–Cox diagnoses a mean-variance conflict on `concrete.csv`:** The profile log-likelihood peaks at $\hat{\lambda} = 0.68$ with $95\%$ interval $(0.57, 0.80)$, rejecting both the raw scale ( $\lambda = 1$ ) and the logarithmic scale ( $\lambda = 0$ ). The companion specification table explains why: on the raw $\mathrm{MPa}$ scale, the additive mean specification is well specified (`RESET p = 0.259`) while variance grows with the mean (`Breusch-Pagan p = 2.22e-12`), whereas taking $\ln y$ bends the additive mean severely (`RESET p = 5.12e-39`). When a transformation breaks mean linearity to calm variance, keeping the physical $\mathrm{MPa}$ scale and applying Weighted Least Squares (Chapter 05) is superior.
# - **Figure 1(b) — Nonparametric validation of a physical hinge law:** On the $714$ Tukey-cleaned days of `energy.csv`, the unconstrained 5-knot natural cubic spline (solid cobalt) recovers the flat comfort deadband between $15\ ^\circ\mathrm{C}$ and $22\ ^\circ\mathrm{C}$ and linear heating/cooling ramps on either side, matching the physical two-hinge degree-day curve (dashed crimson) without prior knowledge of the balance temperatures.
# - **Figure 2(a) & (b) — Global polynomials vs. local splines:** Using Stieltjes orthonormal polynomials eliminates numerical ill-conditioning ( $\kappa = 1.00$ ), proving that the degree-12 boundary whip near $x = 0$ and $x = 1$ in Panel `(a)` is genuine Runge oscillation of global polynomial spaces. In Panel `(b)` (with the four interior quantile knots marked by short ticks along the bottom spine), both 4-knot splines track $\sin(2\pi x) + 0.5x$ accurately, while the natural cubic spline ( $p = 6$ ) avoids the cubic B-spline's ( $p = 8$ ) endpoint flare near $x = 0$ and $x = 1$.
# - **RSS vs. Residual SD in the knot-selection table:** Notice two subtle behaviors in the `K = 1..10` table. First, consecutive quantile knot sets (e.g. tertiles at $K = 2$ vs. quartiles at $K = 3$ ) are *not* nested subspaces, so `In-sample RSS` can bump slightly ( $6.787 \to 7.183$ ). Second, even when knot sets are strictly nested (`4 -> 9` uniform knots), `RSS` necessarily falls whereas the residual standard deviation $s = \sqrt{\mathrm{RSS}/(n - p)}$ ticks **upward** (and likewise climbs from $0.2428$ at $K = 4$ to $0.2485$ at $K = 10$ ) whenever the dropped RSS is smaller than $s^2$ per lost degree of freedom. `LOOCV RMSE` reaches its minimum at $K = 2$ ( $0.2466$, matching the true noise SD $0.2500$ ).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Check mean linearity after any Box–Cox transform:** Profile likelihood balances variance stabilization, skewness reduction, and mean linearity simultaneously; always run `dg.reset` and `dg.breusch_pagan` before adopting $\hat{\lambda}$.
# - **Separate basis conditioning from approximation geometry:** Stieltjes orthogonal polynomials (`lm.polynomial(..., orthogonal=True, return_basis=True)`) cure Vandermonde conditioning for out-of-sample evaluation, whereas regression splines (`tr.bspline`, `tr.natural_spline`) cure global Runge boundary oscillation via local piecewise support.
# - **Match knot count to distinct design levels and PRESS LOOCV:** Choose interior knot counts by `sel.loocv` (or 10-fold CV) and verify physical monotonicity or boundary extrapolation rather than placing knots blindly on sparse discrete experimental levels.
#
# ### Self-Check Questions
#
# 1. **Question:** Why does a cubic B-spline with $K$ interior knots have $K + 4$ parameters (including the intercept space), whereas a natural cubic spline with the same $K$ interior knots has $K + 2$ parameters?
#    **Answer:** Across $K + 1$ intervals, $K + 1$ unconstrained cubics start with $4(K + 1)$ coefficients; enforcing $C^0, C^1, C^2$ continuity at $K$ interior knots imposes $3K$ constraints, leaving $4K + 4 - 3K = K + 4$ degrees of freedom. A natural cubic spline additionally sets the second derivative to zero at both boundary knots $\xi_0$ and $\xi_{K+1}$ (forcing linear tails outside $[\xi_0, \xi_{K+1}]$ ), removing $2$ more degrees of freedom to leave $K + 2$.
#
# 2. **Question:** Why can we not compare AIC or raw RSS directly between `lm.fit(X, y)` and `lm.fit(X, np.log(y))` without a Jacobian adjustment?
#    **Answer:** `y` is measured in $\mathrm{MPa}$ while `np.log(y)` is dimensionless; their residual sums of squares and Gaussian log-densities live on different response measures until $-\sum_{i=1}^n \ln y_i$ (the $\lambda = 0$ Jacobian) maps the log-normal density back onto $\mathrm{d}y$.
#
# 3. **Question:** Under what exact algebraic condition on the extra-sum-of-squares $F$ statistic does adding one nested knot cause the in-sample residual SD $s = \sqrt{\mathrm{RSS}/(n - p)}$ to *increase*?
#    **Answer:** Whenever the single-degree-of-freedom $F$ statistic for the added knot satisfies $F = (\mathrm{RSS}_{\mathrm{red}} - \mathrm{RSS}_{\mathrm{full}}) / s_{\mathrm{full}}^2 < 1$ (equivalently $\lvert t \rvert < 1$ ).

# %% [markdown]
# ## 6. Exercises
#
# 1. **Discrete design levels, over-knotting oscillation, and curing extrapolation on `concrete.csv`:** Notice that `concrete.csv` tests specimens at only five discrete curing ages (`{3, 7, 28, 56, 90}` days). Controlling for centered `w/c`, `superplasticizer`, centered `cement`, and `20 mm` aggregate on $\ln(\text{strength})$, compare four age specifications across $1$ to $365$ days: (a) linear $\ln(\text{age})$; (b) a 3-knot raw-age natural spline (`knots=[7, 28, 56]`, `boundary=(3, 90)`); (c) a 2-knot raw-age natural spline (`knots=[14, 56]`, `boundary=(3, 90)`); and (d) a parsimonious 1-knot natural spline in $\ln(\text{age})$ (`knots=[np.log(28)]`, `boundary=(np.log(3), np.log(90))`). Compare `LOOCV RMSE`, check whether each fitted curing curve is monotonically increasing on $[3, 90]$ and $[1, 365]$, and explain why placing $3$ interior knots on $5$ discrete age levels causes unphysical oscillation.
# 2. **Exact subspace equivalence vs. conditioning of truncated-power and B-spline bases:** For $n = 200$ sorted uniform points on $[0, 1]$ and interior knots `[0.25, 0.50, 0.75]`, construct the intercept-augmented cubic truncated-power matrix `[1, tr.truncated_power(x, knots, 3)]` and the cubic B-spline matrix `tr.bspline(x, knots, 3, boundary=(0, 1))`. Prove computationally that both $200 \times 7$ matrices span the identical 7-dimensional function space by regressing every column of each basis onto the other, and compare their singular-value condition numbers.
# 3. **Implement it yourself — Cox–de Boor cubic B-spline recursion:** Write a self-contained pure-NumPy function `cox_de_boor_cubic(x, knots, lo=0.0, hi=1.0)` implementing the degree $0$ to degree $3$ Cox–de Boor triangular recurrence (including right-endpoint closure at `x == hi` and partition of unity $\sum_j B_{j,3}(x) = 1$ ). Verify machine-precision agreement ( $< 10^{-14}$ ) against `tr.bspline(x, knots, degree=3, boundary=(lo, hi))` for four interior knots `[0.2, 0.4, 0.6, 0.8]` on a 101-point grid over $[0, 1]$.
#
# [Worked Solutions](../solutions/08_solutions.ipynb)
