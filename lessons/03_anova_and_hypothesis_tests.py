# %% [markdown]
# # 03 · Analysis of Variance, Nested Models, and General Linear Hypotheses
#
# Individual Student $t$ statistics test one coordinate of $\boldsymbol{\beta}$ at a time, leaving broader engineering questions unanswered: does a multi-level categorical factor matter as a whole, do two curing ages deliver equal strength, does a linear constraint $\mathbf{R}\boldsymbol{\beta} = \mathbf{r}$ hold simultaneously across several parameters, and how large an experiment is required to detect a specified effect with $80\%$ power? Every one of these questions reduces geometrically to comparing the residual sum of squares of a full linear subspace against a restricted subspace. This chapter derives sequential (Type I) and marginal (Type II/nested) sum-of-squares decompositions, constructs the general linear hypothesis Wald/extra-SS $F$ test from scratch, analyzes power via the noncentral $F$ distribution (`engregress.special.ncf_cdf`), and quantifies false-positive inflation under multi-predictor p-value screening.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part I: Linear Models and Diagnostics
#
# **Prerequisites:** Chapters 00–02 (projection subspaces, Student $t$ pivots, and categorical design matrices).
#
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Partition** total variation sequentially ( $\operatorname{TSS} = \sum_g \Delta \operatorname{RSS}_g + \operatorname{RSS}_{\mathrm{full}}$ ) and explain why correlated predictors cause Type I sums of squares to depend sharply on variable entry order while marginal nested $F$ sums of squares do not.
# 2. **Implement** the extra-sum-of-squares nested $F$ test and the general linear hypothesis test $H_0 : \mathbf{R}\boldsymbol{\beta} = \mathbf{r}$ from scratch in pure NumPy, verifying algebraic equivalence between restricted projection and the quadratic Wald form.
# 3. **Estimate** linear contrasts $\mathbf{c}^{\top}\boldsymbol{\beta}$ with exact Student $t$ confidence intervals and verify $T^2 = F$ for single-constraint hypotheses ( $q = 1$ ).
# 4. **Compute** statistical power curves from the noncentral $F_{q, n - p}(\lambda)$ distribution and control familywise Type I error when screening $m$ candidate predictors simultaneously.
#
# ### Engineering Context
#
# In clinker calorimetry (Hald's Portland-cement heat-of-hydration dataset, where four mineral phase weight percentages sum to nearly $100\%$ ) and concrete mix qualification (`concrete.csv`), engineers test multi-degree-of-freedom physical hypotheses: whether an entire multi-level curing factor vanishes, whether late-age hydration slows to zero between $56$ and $90\text{ days}$, or how many test cylinders must be cast to detect a $5\%$ shift in explained variance before committing laboratory budget.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Let $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ with $\boldsymbol{\varepsilon} \mid \mathbf{X} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}_n)$ and $\operatorname{rank}(\mathbf{X}) = p < n$.
#
# ### Nested Subspaces and the Extra-Sum-of-Squares $F$ Statistic
#
# Let $\mathcal{C}(\mathbf{X}_0) \subset \mathcal{C}(\mathbf{X})$ be a reduced linear subspace of dimension $p_0 < p$ testing $q = p - p_0$ linearly independent restrictions, with residual sums of squares $\operatorname{RSS}_0 = \lVert (\mathbf{I}_n - \mathbf{H}_0)\mathbf{y} \rVert_2^2 \ge \operatorname{RSS} = \lVert (\mathbf{I}_n - \mathbf{H})\mathbf{y} \rVert_2^2$. Because $\mathbf{H} - \mathbf{H}_0$ and $\mathbf{I}_n - \mathbf{H}$ are orthogonal projections onto mutually perpendicular subspaces of dimensions $q$ and $n - p$ ( $\mathbf{H}\mathbf{H}_0 = \mathbf{H}_0$ ), Cochran's theorem implies that $(\operatorname{RSS}_0 - \operatorname{RSS})/\sigma^2$ and $\operatorname{RSS}/\sigma^2$ are independent chi-square random variables, yielding the **extra-sum-of-squares $F$ statistic**:
#
# $$
# F = \frac{(\operatorname{RSS}_0 - \operatorname{RSS}) / q}{\operatorname{RSS} / (n - p)} \sim F_{q, n - p}(\lambda), \qquad \lambda = \frac{\lVert (\mathbf{H} - \mathbf{H}_0)\mathbf{X}\boldsymbol{\beta} \rVert_2^2}{\sigma^2}.
# $$
#
# Under the null hypothesis $\mathbf{X}\boldsymbol{\beta} \in \mathcal{C}(\mathbf{X}_0)$, the noncentrality parameter vanishes ( $\lambda = 0$ ) and $F$ follows the central $F_{q, n - p}$ distribution. Under a true physical alternative ( $\lambda > 0$ ), test power at level $\alpha$ is $1 - F_{q, n - p}(F_{1 - \alpha, q, n - p}; \lambda)$.
#
# ### Sequential (Type I) vs. Marginal (Type II) Sums of Squares
#
# Adding ordered predictor blocks $\mathbf{X}_{(1)}, \dots, \mathbf{X}_{(G)}$ after the intercept defines a nested chain $\mathcal{C}(\mathbf{1}) = \mathcal{V}_0 \subset \mathcal{V}_1 \subset \dots \subset \mathcal{V}_G = \mathcal{C}(\mathbf{X})$ whose telescopic differences sum exactly to $\operatorname{ESS}$:
#
# $$
# \operatorname{SS}_{\mathrm{seq}}(g) = \operatorname{RSS}(\mathcal{V}_{g - 1}) - \operatorname{RSS}(\mathcal{V}_g), \qquad \operatorname{TSS} = \sum_{g=1}^G \operatorname{SS}_{\mathrm{seq}}(g) + \operatorname{RSS}(\mathcal{V}_G).
# $$
#
# By contrast, the **marginal** drop-one sum of squares $\operatorname{SS}_{\mathrm{marg}}(g) = \operatorname{RSS}(\mathbf{X}_{-g}) - \operatorname{RSS}(\mathbf{X})$ adjusts block $g$ for *all* other blocks regardless of listing order, but $\sum_{g=1}^G \operatorname{SS}_{\mathrm{marg}}(g) \ne \operatorname{ESS}$ unless the blocks are mutually orthogonal.
#
# ### General Linear Hypotheses and Contrasts
#
# For any full-row-rank restriction matrix $\mathbf{R} \in \mathbb{R}^{q \times p}$ ( $\operatorname{rank}(\mathbf{R}) = q \le p$ ) and target vector $\mathbf{r} \in \mathbb{R}^q$, minimizing $\lVert \mathbf{y} - \mathbf{X}\mathbf{b} \rVert_2^2$ subject to $\mathbf{R}\mathbf{b} = \mathbf{r}$ by Lagrange multipliers yields $\operatorname{RSS}_0 - \operatorname{RSS} = (\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{r})^{\top}[\mathbf{R}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{R}^{\top}]^{-1}(\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{r})$, giving the exact finite-sample Wald/extra-SS statistic
#
# $$
# F = \frac{(\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{r})^{\top}\left[\mathbf{R}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{R}^{\top}\right]^{-1}(\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{r})}{q s^2} \sim F_{q, n - p}(\lambda), \qquad \lambda = \frac{(\mathbf{R}\boldsymbol{\beta} - \mathbf{r})^{\top}\left[\mathbf{R}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{R}^{\top}\right]^{-1}(\mathbf{R}\boldsymbol{\beta} - \mathbf{r})}{\sigma^2}.
# $$
#
# When $q = 1$ with single row $\mathbf{c}^{\top}$, the **linear contrast** $\hat{\psi} = \mathbf{c}^{\top}\hat{\boldsymbol{\beta}}$ has $\operatorname{SE}(\hat{\psi}) = s\sqrt{\mathbf{c}^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{c}}$, Student $t$ pivot $T = (\hat{\psi} - r_1)/\operatorname{SE}(\hat{\psi}) \sim t_{n - p}$, and satisfies $T^2 = F_{1, n - p}$ identically.
#
# ### Multiplicity and Familywise Error Rate
#
# Testing $m$ independent null hypotheses each at level $\alpha$ yields a familywise probability $1 - (1 - \alpha)^m$ of at least one false rejection. By the union bound (Boole's inequality), rejecting individual tests only when $p_j \le \alpha / m$ (**Bonferroni correction**) guarantees familywise Type I error $\le \alpha$ under arbitrary predictor correlation.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\operatorname{RSS}_0, \operatorname{RSS}$ | Residual sum of squares of reduced ( $p_0$ ) and full ( $p$ ) models | Squared response units |
# | $q, \nu$ | Numerator restrictions $p - p_0$ and denominator residual df $n - p$ | Integer counts `(-)` |
# | $\mathbf{R} \in \mathbb{R}^{q \times p}, \mathbf{r} \in \mathbb{R}^q$ | Full-row-rank linear restriction matrix and hypothesized right-hand vector | Units of $\mathbf{R}\boldsymbol{\beta}$ |
# | $\hat{\psi}, \mathbf{c} \in \mathbb{R}^p$ | Scalar contrast estimate $\mathbf{c}^{\top}\hat{\boldsymbol{\beta}}$ and contrast weight vector | Units of $\mathbf{c}^{\top}\boldsymbol{\beta}$ |
# | $\lambda$ | Noncentrality parameter of $F_{q, \nu}(\lambda)$ under a true alternative | Dimensionless `(-)` |
# | $m, \alpha / m$ | Number of screened hypotheses and Bonferroni per-test threshold | $m$ integer; $\alpha/m$ dimensionless |

# %%
from engregress import datasets, models
from engregress import linear as lm
from engregress import special as sf

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `lm.anova`, `lm.nested_f`, or `lm.linear_hypothesis`, we implement both the constrained least-squares Lagrange projection $\hat{\boldsymbol{\beta}}_{\mathrm{RLS}} = \hat{\boldsymbol{\beta}} - (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{R}^{\top}[\mathbf{R}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{R}^{\top}]^{-1}(\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{r})$ and the quadratic Wald $F$ formula from scratch in pure NumPy on the cleaned concrete dataset, proving to machine precision that $\lVert \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}_{\mathrm{RLS}} \rVert_2^2 - \operatorname{RSS}$ equals the Wald numerator quadratic form.

# %%
cc_raw = pd.read_csv(datasets.path("concrete.csv"), comment="#")
clean_cc = cc_raw[(cc_raw["strength_MPa"] < 1000.0) & (cc_raw["water_cement"] > 0.0)].drop_duplicates().reset_index(drop=True)
y_cc = clean_cc["strength_MPa"].to_numpy()
wcc = clean_cc["water_cement"].to_numpy(dtype=float) - 0.50
sp = clean_cc["superplasticizer"].to_numpy(dtype=float)
agg20 = (clean_cc["aggregate_mm"].to_numpy() == 20).astype(float)
D_age, age_lv = lm.dummies(clean_cc["age_days"])

X_fac = lm.design(wcc, D_age, sp, agg20)
names_fac = ["const", "w/c - 0.5"] + [f"age {int(a)}d" for a in age_lv] + ["SP", "agg20"]
fit_fac = lm.fit(X_fac, y_cc, names=names_fac)

# Pure-NumPy restricted least squares (RLS) & Wald F test for H0: all 4 age dummy coefficients == 0
R_age4 = np.zeros((4, X_fac.shape[1]), dtype=float)
R_age4[np.arange(4), 2 + np.arange(4)] = 1.0
r_zero4 = np.zeros(4, dtype=float)

b_ols = fit_fac["coef"]
XtX_inv = fit_fac["XtX_inv"]
gap_vec = R_age4 @ b_ols - r_zero4
M_middle = R_age4 @ XtX_inv @ R_age4.T
lagrange_mult = np.linalg.solve(M_middle, gap_vec)

b_rls_manual = b_ols - XtX_inv @ (R_age4.T @ lagrange_mult)
rss_rls_manual = float(np.sum((y_cc - X_fac @ b_rls_manual) ** 2))
extra_ss_rls = rss_rls_manual - fit_fac["rss"]
quad_wald = float(gap_vec @ lagrange_mult)

q_df = R_age4.shape[0]
f_manual = quad_wald / (q_df * fit_fac["sigma2"])
p_manual = float(sf.f_sf(f_manual, q_df, fit_fac["df_resid"]))

# Cross-check against reduced fit (dropping columns 2..5) and lm.linear_hypothesis
fit_no_age = lm.fit(X_fac[:, [0, 1, 6, 7]], y_cc)
nest_lib = lm.nested_f(fit_no_age, fit_fac)
glh_lib = lm.linear_hypothesis(fit_fac, R_age4, r_zero4)

assert abs(extra_ss_rls - quad_wald) < 1e-9, f"RLS extra SS and Wald quadratic form diverged: {abs(extra_ss_rls - quad_wald)}"
assert abs(rss_rls_manual - fit_no_age["rss"]) < 1e-9, "Constrained RLS RSS must equal reduced-subspace OLS RSS"
assert abs(f_manual - glh_lib["F"]) < 1e-11 and abs(f_manual - nest_lib["F"]) < 1e-11, "Manual F must match library"

print(f"Extra SS via constrained RLS = {extra_ss_rls:.6f} MPa^2; via Wald quadratic form = {quad_wald:.6f} MPa^2")
print(f"4-df Age F statistic         = {f_manual:.4f} (nested_f = {nest_lib['F']:.4f}, linear_hypothesis = {glh_lib['F']:.4f})")
print(f"Upper-tail p-value           = {p_manual:.3e}")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Always put the *full* model's $\hat{\sigma}^2$ in the $F$ denominator:** Under a false reduced model ( $H_1$ ), $\operatorname{RSS}_0 / (n - p_0)$ is positively biased by the omitted signal $\lambda \sigma^2 / (n - p_0)$, whereas the full model's $s^2 = \operatorname{RSS} / (n - p)$ remains an unbiased estimator of $\sigma^2$ under both $H_0$ and $H_1$. Notice in `lm.anova` that every row divides its sequential mean square by `full["sigma2"]`, never by an intermediate submodel's residual variance.
# 2. **Rank-deficient restriction matrices $\mathbf{R}$:** Adding a redundant row such as $\beta_2 - \beta_4 = 0$ on top of $\beta_2 - \beta_3 = 0$ and $\beta_3 - \beta_4 = 0$ makes $\mathbf{R}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{R}^{\top}$ singular. `lm.linear_hypothesis` checks `np.linalg.matrix_rank(Rmat) == q` upfront and solves `np.linalg.solve(M, d)` rather than forming `inv(M)`.
# 3. **Reading sequential (Type I) ANOVA tables on observational collinear data:** When predictors share strong correlation, whichever column is listed first absorbs all shared explained variance, potentially making the second column look non-significant in Type I ANOVA even when both predictors carry shared physical signal.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now combine four `engregress` hypothesis-testing and experimental-design workflows:
#
# 1. **Ordering sensitivity on Hald's Portland-cement calorimetry data (`models.hald()`, `Tier 3` classical collinearity benchmark):** In Woods, Steinour, and Starke (1932), clinker phases $x_2$ ( $\text{3CaO}\cdot\text{SiO}_2$ ) and $x_4$ ( $\text{2CaO}\cdot\text{SiO}_2$ ) trade off nearly one-for-one ( $r = -0.973$ ). We contrast `lm.anova` in orders $(x_1, x_2, x_4)$ versus $(x_1, x_4, x_2)$ against marginal drop-one `lm.nested_f` sums of squares.
# 2. **General linear hypotheses and curing-age contrast on `concrete.csv`:** Test multi-df factor significance, late-age plateau ( $56\text{ d} = 90\text{ d}$ ), and hypothesized $w/c$ slope ( $-40\text{ MPa}$ ), alongside `lm.contrast` for the $56\text{ d} \to 90\text{ d}$ strength gain.
# 3. **Noncentral $F$ power planning (`sf.ncf_cdf`) & multiplicity control (`Tier 1/2` exact vs. Monte Carlo verification):** Compute exact power curves across sample sizes $n \in [16, 120]$ for $q = 3$ tested parameters at Cohen's effect sizes $f^2 \in \{0.08, 0.16, 0.32\}$ ( $\lambda = n f^2$ ), cross-checked against $2000$ Monte Carlo trials at $n = 40$, and evaluate familywise false-positive rates across $m \in \{1, 2, 4, 8, 12\}$ pure-noise predictors.

# %%
# 1. Hald cement sequential (Type I) vs marginal (Type II) sums of squares
hd = models.hald()
X_h_124 = lm.design(hd["X"][:, 0], hd["X"][:, 1], hd["X"][:, 3])
X_h_142 = lm.design(hd["X"][:, 0], hd["X"][:, 3], hd["X"][:, 1])
an_124 = lm.anova(X_h_124, hd["y"], names=["x1 (C3A)", "x2 (C3S)", "x4 (C2S)"])
an_142 = lm.anova(X_h_142, hd["y"], names=["x1 (C3A)", "x4 (C2S)", "x2 (C3S)"])

fit_h_full = lm.fit(X_h_124, hd["y"])
ss_marg_x1 = lm.fit(X_h_124[:, [0, 2, 3]], hd["y"])["rss"] - fit_h_full["rss"]
ss_marg_x2 = lm.fit(X_h_124[:, [0, 1, 3]], hd["y"])["rss"] - fit_h_full["rss"]
ss_marg_x4 = lm.fit(X_h_124[:, [0, 1, 2]], hd["y"])["rss"] - fit_h_full["rss"]

hald_comp_rows = [
    ("x1 (3CaO.Al2O3)", an_124["table"][0]["ss"], an_142["table"][0]["ss"], ss_marg_x1),
    ("x2 (3CaO.SiO2)", an_124["table"][1]["ss"], an_142["table"][2]["ss"], ss_marg_x2),
    ("x4 (2CaO.SiO2)", an_124["table"][2]["ss"], an_142["table"][1]["ss"], ss_marg_x4),
]
table(hald_comp_rows, ["Clinker phase", "Type I SS (x1,x2,x4)", "Type I SS (x1,x4,x2)", "Type II marginal SS"], fmt="%.2f")

# 2. General linear hypotheses and contrast on concrete strength
R_56_90 = np.zeros((1, X_fac.shape[1]))
R_56_90[0, [4, 5]] = [1.0, -1.0]
R_wc_40 = np.zeros((1, X_fac.shape[1]))
R_wc_40[0, 1] = 1.0

h_all_age = lm.linear_hypothesis(fit_fac, R_age4)
h_56_90 = lm.linear_hypothesis(fit_fac, R_56_90)
h_wc_40 = lm.linear_hypothesis(fit_fac, R_wc_40, [-40.0])
c_90_56 = lm.contrast(fit_fac, [0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0])

print()
glh_rows = [
    ("All 4 age effects == 0", h_all_age["df1"], f"{h_all_age['F']:.2f}", f"{h_all_age['p']:.2e}"),
    ("Age 56 d == Age 90 d", h_56_90["df1"], f"{h_56_90['F']:.2f}", f"{h_56_90['p']:.2e}"),
    ("w/c slope == -40 MPa", h_wc_40["df1"], f"{h_wc_40['F']:.4f}", f"{h_wc_40['p']:.4f}"),
]
table(glh_rows, ["Linear hypothesis R b = r", "q (df1)", "F statistic", "p-value"])
print(
    f"\nContrast (90 d - 56 d): {c_90_56['estimate']:+.2f} +- {c_90_56['se']:.2f} MPa, "
    f"95% CI [{c_90_56['ci'][0]:.2f}, {c_90_56['ci'][1]:.2f}] MPa (t^2 = {c_90_56['t']**2:.2f} == F)"
)

assert an_124["table"][1]["ss"] > 40.0 * an_142["table"][2]["ss"], "Hald x2 Type I SS must shift >40x upon reordering"
assert abs(an_142["table"][2]["ss"] - ss_marg_x2) < 1e-10, "Last-entered Type I SS must equal Type II marginal SS"
assert abs(c_90_56["t"] ** 2 - h_56_90["F"]) < 1e-9, "1-df linear hypothesis F must equal contrast t^2"

# %%
# 3. Exact noncentral-F power calculation + Monte Carlo check & multiplicity screening simulation
def exact_f_power(n_arr: np.ndarray, q_num: int, p_tot: int, f2_effect: float, alpha: float = 0.05) -> np.ndarray:
    """Exact statistical power 1 - F_{q, n-p}(F_crit; lambda = n * f2_effect) via engregress.special."""
    out = np.empty(len(n_arr), dtype=float)
    for idx, n_i in enumerate(n_arr):
        df2 = int(n_i) - p_tot
        f_crit = float(sf.f_ppf(1.0 - alpha, q_num, df2))
        lam = float(n_i) * f2_effect
        out[idx] = 1.0 - float(sf.ncf_cdf(f_crit, q_num, df2, lam))
    return out


n_grid = np.arange(16, 124, 4)
pow_small = exact_f_power(n_grid, q_num=3, p_tot=5, f2_effect=0.08)
pow_med = exact_f_power(n_grid, q_num=3, p_tot=5, f2_effect=0.16)
pow_large = exact_f_power(n_grid, q_num=3, p_tot=5, f2_effect=0.32)

# Cross-check exact noncentral-F power at n = 40, q = 3, p = 5 against 2000 fixed-design Monte Carlo draws
rng_pw = R(42)
X_pw = lm.add_constant(rng_pw.normal(size=(40, 4)))
X_pw_red = X_pw[:, :2]
# Construct beta_alt orthogonal to X_pw_red so true noncentrality lambda = ||(H - H0) X b||^2 / sigma^2 == 40 * 0.16 = 6.4
Q_red_pw, _ = np.linalg.qr(X_pw_red)
u_orth = X_pw[:, 2] - Q_red_pw @ (Q_red_pw.T @ X_pw[:, 2])
signal_vec = u_orth * math.sqrt(40.0 * 0.16 / float(u_orth @ u_orth))

mc_hits_pw = 0
for rep in range(2000):
    y_pw = signal_vec + R(30_000 + rep).normal(size=40)
    f_rep = lm.nested_f(lm.fit(X_pw_red, y_pw), lm.fit(X_pw, y_pw))
    mc_hits_pw += int(f_rep["p"] < 0.05)
mc_power_40 = mc_hits_pw / 2000.0
exact_power_40 = float(exact_f_power(np.array([40]), q_num=3, p_tot=5, f2_effect=0.16)[0])

# Multiplicity screening across m in (1, 2, 4, 8, 12) pure-noise predictors at n = 40
m_grid = [1, 2, 4, 8, 12]
fwer_min_p, fwer_bonf, fwer_omni = [], [], []
for m_pred in m_grid:
    hit_min, hit_bonf, hit_f = 0, 0, 0
    for rep in range(800):
        gk = R(50_000 + 2000 * m_pred + rep)
        Xm = lm.add_constant(gk.normal(size=(40, m_pred)))
        ym = gk.normal(size=40)
        rm = lm.fit(Xm, ym)
        min_pv = float(np.min(rm["p"][1:]))
        hit_min += int(min_pv < 0.05)
        hit_bonf += int(min_pv < 0.05 / m_pred)
        hit_f += int(rm["f_p"] < 0.05)
    fwer_min_p.append(hit_min / 800.0)
    fwer_bonf.append(hit_bonf / 800.0)
    fwer_omni.append(hit_f / 800.0)

print(f"Power verification at (n=40, q=3, lambda=6.4): exact ncf_cdf = {exact_power_40:.4f}, 2000-trial MC = {mc_power_40:.4f}")
print(
    f"At m = 8 noise predictors: unadjusted min-p false-positive rate = {fwer_min_p[3]:.3f}, "
    f"Bonferroni = {fwer_bonf[3]:.3f}, omnibus F = {fwer_omni[3]:.3f}"
)

assert abs(mc_power_40 - exact_power_40) < 0.035, f"MC power {mc_power_40} diverged from exact ncf_cdf {exact_power_40}"
assert fwer_min_p[3] > 0.25, "Screening 8 pure-noise t-tests unadjusted must exceed 25% false-positive rate"
assert 0.025 <= fwer_bonf[3] <= 0.075 and 0.025 <= fwer_omni[3] <= 0.075, "Bonferroni and omnibus F must control size ~0.05"

# %%
# Figure 1: (a) Hald sequential (Type I) vs marginal (Type II) SS; (b) Central vs noncentral F density & critical region
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

x_idx = np.arange(3)
w_bar = 0.25
ss_o1 = [r[1] for r in hald_comp_rows]
ss_o2 = [r[2] for r in hald_comp_rows]
ss_mg = [r[3] for r in hald_comp_rows]

ax1.bar(x_idx - w_bar, ss_o1, width=w_bar, color=COLORS["cobalt"], label="Type I: $(x_1, x_2, x_4)$")
ax1.bar(x_idx, ss_o2, width=w_bar, color=COLORS["coral"], label="Type I: $(x_1, x_4, x_2)$")
ax1.bar(x_idx + w_bar, ss_mg, width=w_bar, color=COLORS["crimson"], label="Type II: Marginal")
ax1.set_xticks(x_idx)
ax1.set_xticklabels(["$x_1$ (C3A)", "$x_2$ (C3S)", "$x_4$ (C2S)"])
ax1.set_xlabel("Hald clinker predictor (-)")
ax1.set_ylabel(r"Explained SS $(\mathrm{cal/g})^2$")
ax1.set_ylim(0.0, 1680.0)
ax1.legend(loc="upper right", fontsize=7.2)
panel_label(ax1, "(a)", x=0.04, y=0.94)

ff = np.linspace(0.02, 10.0, 400)
df1_d, df2_d, lam_d = 3, 35, 10.0
f_crit_d = float(sf.f_ppf(0.95, df1_d, df2_d))
# Finite-difference density from exact CDFs for clean visual overlay
df_step = ff[1] - ff[0]
cdf_null = np.asarray(sf.f_cdf(ff, df1_d, df2_d), dtype=float)
cdf_alt = np.asarray(sf.ncf_cdf(ff, df1_d, df2_d, lam_d), dtype=float)
pdf_null = np.gradient(cdf_null, df_step)
pdf_alt = np.gradient(cdf_alt, df_step)

ax2.plot(ff, pdf_null, color=COLORS["cobalt"], lw=1.7, label=r"Null $F_{3,35}$ ($\lambda = 0$)")
ax2.plot(ff, pdf_alt, "--", color=COLORS["crimson"], lw=1.7, label=r"Alt. $F_{3,35}$ ($\lambda = 10$)")
mask_rej = ff >= f_crit_d
ax2.fill_between(ff[mask_rej], 0.0, pdf_alt[mask_rej], color=COLORS["peach"], alpha=0.88, label=r"Power ($1 - \beta = 0.72$)")
ax2.axvline(f_crit_d, ls=":", color="#333333", lw=1.1, label=rf"$F_{{0.95}} = {f_crit_d:.2f}$")
ax2.set_xlabel("Test statistic $F$ (-)")
ax2.set_ylabel("Probability density (-)")
ax2.set_xlim(0.0, 10.0)
ax2.set_ylim(0.0, 0.78)
ax2.legend(loc="upper right", fontsize=7.1)
panel_label(ax2, "(b)", x=0.04, y=0.94)

show_figure(fig, "ch03_sequential_vs_marginal_ss")

# %%
# Figure 2: (a) Noncentral-F power curves vs sample size n; (b) Familywise Type I error vs number of screened predictors m
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

ax1.plot(n_grid, pow_small, "o-", color=COLORS["cerulean"], lw=1.5, ms=3.6, label=r"Small ($f^2 = 0.08$)")
ax1.plot(n_grid, pow_med, "s-", color=COLORS["cobalt"], lw=1.6, ms=3.6, label=r"Medium ($f^2 = 0.16$)")
ax1.plot(n_grid, pow_large, "D-", color=COLORS["crimson"], lw=1.6, ms=3.6, label=r"Large ($f^2 = 0.32$)")
ax1.plot(40, mc_power_40, "*", color="#111111", ms=8.5, zorder=5, label="MC check ($n=40$)")
ax1.axhline(0.80, ls="--", color="#555555", lw=0.9, label="Target 0.80 power")
ax1.set_xlabel("Total sample size $n$ (-)")
ax1.set_ylabel(r"Statistical power $1 - \beta$ (-)")
ax1.set_xlim(14.0, 122.0)
ax1.set_ylim(0.0, 1.04)
ax1.legend(loc="lower right", fontsize=7.1)
panel_label(ax1, "(a)", x=0.04, y=0.94)

m_dense = np.linspace(1.0, 12.0, 120)
ax2.plot(m_dense, 1.0 - (1.0 - 0.05) ** m_dense, ":", color="#666666", lw=1.2, label=r"$1 - 0.95^m$ (indep.)")
ax2.plot(m_grid, fwer_min_p, "D-", color=COLORS["crimson"], lw=1.6, ms=4.8, label=r"Unadjusted $\min_j p_j < 0.05$")
ax2.plot(m_grid, fwer_omni, "o-", color=COLORS["cobalt"], lw=1.5, ms=4.6, label="Single omnibus $F$ test")
ax2.plot(m_grid, fwer_bonf, "s--", color=COLORS["cerulean"], lw=1.5, ms=4.6, label=r"Bonferroni $p_j < 0.05/m$")
ax2.axhline(0.05, ls="--", color="#444444", lw=0.9)
ax2.set_xlabel("Screened pure-noise predictors $m$ (-)")
ax2.set_ylabel("Familywise false-positive rate (-)")
ax2.set_xlim(0.5, 12.5)
ax2.set_ylim(0.0, 0.54)
ax2.legend(loc="upper left", fontsize=7.1)
panel_label(ax2, "(b)", x=0.86, y=0.18)

show_figure(fig, "ch03_power_and_multiplicity")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Why Type I ANOVA depends on entry order:** On Hald's clinker data, entering $x_2$ ( $\text{C}_3\text{S}$ ) ahead of $x_4$ ( $\text{C}_2\text{S}$ ) assigns $1207.8\text{ (cal/g)}^2$ to $x_2$ and only $9.93\text{ (cal/g)}^2$ to $x_4$ (`cobalt bars`); swapping their order (`coral bars`) hands $1190.9\text{ (cal/g)}^2$ to $x_4$ and leaves $26.79\text{ (cal/g)}^2$ to $x_2$. Marginal Type II sums of squares (`crimson bars`, $26.79$ and $9.93$ ) evaluate each predictor last—measuring only the unique variation unexplained by the remaining phases.
# - **Figure 1(b) — Noncentral $F$ hypothesis geometry:** The vertical dotted threshold $F_{0.95, 3, 35} = 2.87$ clips the upper $5\%$ tail of the solid cobalt central $F_{3, 35}$ density. When a real physical effect shifts noncentrality to $\lambda = 10.0$ (`dashed crimson density`), the peach shaded area right of $F_{0.95}$ gives the exact detection power $1 - \beta = 0.719$.
# - **Figure 2(a) & 2(b) — Sample-size planning and multiplicity discipline:** In panel `(a)`, detecting a medium $q = 3$ block effect ( $f^2 = 0.16$ ) with $80\%$ power requires $n \approx 72$ specimens, whereas a large effect ( $f^2 = 0.32$ ) reaches $80\%$ power by $n = 38$; the black star at $n = 40$ ( $0.506$ MC vs. $0.504$ exact `ncf_cdf`) confirms the analytical noncentral $F$ engine. In panel `(b)`, scanning the smallest of $m = 8$ unadjusted $t$ test p-values (`crimson diamonds`) triggers false discoveries on roughly one-third of pure-noise datasets, whereas both the single omnibus $F$ test (`cobalt circles`) and Bonferroni threshold $0.05/m$ (`cerulean squares`) hold false positives right at the nominal $5\%$ line.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **One unified subspace geometry:** Overall regression $F$ tests, sequential ANOVA rows, drop-one marginal tests, and general linear hypotheses $\mathbf{R}\boldsymbol{\beta} = \mathbf{r}$ all compare restricted and unrestricted projections against the full model's unbiased residual variance $s^2$.
# - **Order matters under collinearity:** Sequential (Type I) sums of squares partition $\operatorname{ESS}$ additively in entry order; marginal (Type II/nested $F$ ) sums of squares measure unique incremental information after all other predictors.
# - **Design for power and adjust for multiplicity:** Noncentral $F$ power sizing prevents underpowered experiments, while joint $F$ tests or Bonferroni thresholds prevent data-dredging false positives across $m$ screened predictors.
#
# ### Self-Check Questions
#
# 1. **Question:** When does a sequential (Type I) ANOVA table become completely invariant to the order in which predictor columns are entered?
#
#    **Answer:** When the centered predictor blocks are mutually orthogonal ( $\mathbf{X}_{(g), c}^{\top}\mathbf{X}_{(h), c} = \mathbf{0}$ for all $g \ne h$ ), as in a balanced orthogonal factorial design; then $\operatorname{SS}_{\mathrm{seq}}(g) = \operatorname{SS}_{\mathrm{marg}}(g)$ for every block and the marginal sums of squares add up exactly to $\operatorname{ESS}$.
#
# 2. **Question:** Why does testing $H_0 : \beta_{56\text{d}} = \beta_{90\text{d}}$ via `lm.linear_hypothesis` give $F = 104.65$, while `lm.contrast` for $\beta_{90\text{d}} - \beta_{56\text{d}}$ gives $t = +10.230$ with identical p-value $5.45 \times 10^{-22}$?
#
#    **Answer:** For a single linear restriction ( $q = 1$ ), $\mathbf{R} = \mathbf{c}^{\top}$ is a $1 \times p$ row vector, so the scalar matrix inverse $[\mathbf{c}^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{c}]^{-1}$ reduces the quadratic Wald statistic directly to $(\mathbf{c}^{\top}\hat{\boldsymbol{\beta}})^2 / \operatorname{SE}(\mathbf{c}^{\top}\hat{\boldsymbol{\beta}})^2 = T^2$, and the square of a $t_{\nu}$ random variable has an exact $F_{1, \nu}$ distribution.
#
# 3. **Question:** On `concrete.csv`, why could we not test $H_0 : \beta_{56\text{d}} = \beta_{90\text{d}}$ simply by looking at the individual $t$ statistics reported for `age 56d` and `age 90d` in `lm.summary(fit_fac)`?
#
#    **Answer:** Each coefficient in `lm.summary(fit_fac)` measures contrast against the $3\text{ d}$ reference baseline ( $\beta_{56\text{d}}$ and $\beta_{90\text{d}}$ are both $\gg 0$ relative to $3\text{ d}$ ). Testing whether $90\text{ d}$ exceeds $56\text{ d}$ requires $\operatorname{Var}(\hat{\beta}_{90\text{d}} - \hat{\beta}_{56\text{d}}) = \operatorname{Var}(\hat{\beta}_{90\text{d}}) + \operatorname{Var}(\hat{\beta}_{56\text{d}}) - 2\operatorname{Cov}(\hat{\beta}_{90\text{d}}, \hat{\beta}_{56\text{d}})$, which uses the off-diagonal covariance entry in `fit_fac["vcov"]`.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Testing logarithmic curing linearity via multi-covariate nested $F$:** On the 411-row cleaned `concrete.csv` dataset controlling for `w/c - 0.5`, `superplasticizer`, and `aggregate_mm == 20`, test the reduced continuous $\log(\text{age})$ model ( $p_0 = 5$ ) against the unrestricted 5-level categorical age factor model ( $p = 8$ ) using `lm.nested_f`. Compare the four factor-level age offsets against $\hat{\beta}_{\log t}\log(t / 3)$ and interpret the $3$ df lack-of-fit $F$ statistic.
# 2. **Multiplicity audit across 2000 pure-noise 8-predictor datasets:** Simulate $2000$ independent datasets with $n = 40$, $m = 8$ standard normal predictors, and pure Gaussian noise $\mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{40})$. Compare empirical rejection rates at $\alpha = 0.05$ for (a) the overall $8$ df regression $F$ test, (b) unadjusted minimum $t$ test p-value $\min_{1 \le j \le 8} p_j < 0.05$, and (c) Bonferroni $\min_{1 \le j \le 8} p_j < 0.05 / 8$, and compare empirical $\min_j p_j$ quantiles against the exact theoretical curve $1 - (1 - u)^8$ (approximately; under common $s^2$ dependence).
# 3. **General linear hypothesis solver from scratch and simultaneous multi-contrast verification:** Write a pure-NumPy function `glh_from_scratch(fit_dict, Rmat, rvec=None)` implementing $F = (\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{r})^{\top}[\mathbf{R}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{R}^{\top}]^{-1}(\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{r}) / (q s^2)$ with p-value via `sf.f_sf`. Verify agreement to `< 1e-12` against `lm.linear_hypothesis` on both the 1-df contrast `age 56d == age 90d` and the 3-df log-linearity restriction inside the 8-parameter factor model of Exercise 1 (showing that an explicit $3 \times 8$ restriction matrix $\mathbf{R}$ reproduces Exercise 1's nested $F$ statistic without refitting the reduced model).
#
# [Worked Solutions](../solutions/03_solutions.ipynb)
