# %% [markdown]
# # 15 · Nonlinear Regression: Levenberg–Marquardt, Profile Likelihood, and Reparameterization
#
# Kinetic rate laws, enzymatic saturation curves, and sigmoidal growth models enter engineering conservation equations nonlinearly in their physical parameters. Algebraic linearizations such as double-reciprocal or unweighted logarithmic transforms turn curved manifolds into straight lines only by distorting the observational error variance across orders of magnitude. This chapter develops damped Gauss–Newton (Levenberg–Marquardt) optimization from scratch, contrasts symmetric Wald approximations against exact root-bisected profile-likelihood intervals on Michaelis–Menten enzyme kinetics, and resolves the near-singular Fisher information of the Arrhenius rate law through variance-consistent weighting and harmonic-temperature centering.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part IV: Nonlinear, Hierarchical, Nonparametric, and Multivariate Regression
#
# **Prerequisites:** Chapters 01 (Ordinary Least Squares via QR), 05 (Weighted Least Squares), and 12 (Bootstrap Resampling).
#
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Formulate** weighted nonlinear least squares via first-order Taylor expansion of $f(\boldsymbol{\beta}, \mathbf{x})$ and derive Marquardt's scale-invariant damped normal equations.
# 2. **Implement** a finite-difference Jacobian and Levenberg–Marquardt solver in pure NumPy from Lineweaver–Burk starting values, verifying exact agreement with `engregress.nonlinear.fit`.
# 3. **Compare** delta-method confidence and prediction bands, symmetric Wald $t$ intervals, pairs-bootstrap standard errors, and asymmetric $F$ profile-likelihood intervals (`nonlinear.profile_ci`).
# 4. **Reparameterize** ill-conditioned Arrhenius rate data by matching constant-relative-error weights $w_i = 1 / k_i^2$ with harmonic-mean reference centering $1 / T_{\mathrm{ref}} = \operatorname{mean}(1 / T)$ to orthogonalize the sensitivity Jacobian.
#
# ### Engineering Context
#
# Two laboratory regression problems anchor this chapter. First, in `enzyme.csv`, initial catalytic rates $v$ ( $\mu\mathrm{mol/min}$ ) are measured across eight substrate concentrations $s \in [0.05, 6.4]\ \mathrm{mM}$ in triplicate at $37\ ^\circ\mathrm{C}$. Taking reciprocals ( $1/v$ against $1/s$ ) inflates noise on the smallest rates by $1 / v^4$, biasing both the maximum velocity $V_{\max}$ and the half-saturation constant $K_m$. Second, in thermally activated reaction kinetics $k(T) = A \exp(-E_a / (R T))$ over $T \in [298, 335]\ \mathrm{K}$, estimating the pre-exponential factor $A$ extrapolates from $1/T \approx 3.17 \times 10^{-3}\ \mathrm{K}^{-1}$ all the way to infinite temperature ( $1/T = 0$ ), inducing parameter correlation above $0.999$ unless both the error weighting and reference temperature are chosen consistently with the Fisher information matrix.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Consider $n$ observations $( \mathbf{x}_i, y_i )$ governed by a smooth mechanistic response function $f(\boldsymbol{\beta}, \mathbf{x}_i)$ depending nonlinearly on $p$ physical parameters $\boldsymbol{\beta} \in \mathbb{R}^p$:
#
# $$
# y_i = f(\boldsymbol{\beta}, \mathbf{x}_i) + \varepsilon_i, \qquad \mathbb{E}[\varepsilon_i] = 0, \qquad \operatorname{Var}(\varepsilon_i) = \frac{\sigma^2}{w_i},
# $$
#
# with known positive weights $w_i > 0$ ( $w_i = 1$ for homoscedastic unweighted nonlinear least squares). Minimizing the weighted residual sum of squares
#
# $$
# S(\boldsymbol{\beta}) = \sum_{i=1}^n w_i \left(y_i - f(\boldsymbol{\beta}, \mathbf{x}_i)\right)^2 = \lVert \tilde{\mathbf{r}}(\boldsymbol{\beta}) \rVert_2^2, \qquad \tilde{r}_i(\boldsymbol{\beta}) = \sqrt{w_i}\left(y_i - f(\boldsymbol{\beta}, \mathbf{x}_i)\right),
# $$
#
# requires iterative refinement because $\partial f / \partial \boldsymbol{\beta}$ still depends on $\boldsymbol{\beta}$.
#
# ### Local Linearization, Levenberg–Marquardt Damping, and Asymptotic Inference
#
# Linearizing $f$ around the current iterate $\boldsymbol{\beta}^{(k)}$ with sensitivity Jacobian $J_{ij}(\boldsymbol{\beta}) = \partial f(\boldsymbol{\beta}, \mathbf{x}_i) / \partial \beta_j$ and whitened Jacobian $\tilde{\mathbf{J}} = \mathbf{W}^{1/2}\mathbf{J}$ gives $\tilde{\mathbf{r}}(\boldsymbol{\beta}^{(k)} + \boldsymbol{\delta}) \approx \tilde{\mathbf{r}}(\boldsymbol{\beta}^{(k)}) - \tilde{\mathbf{J}}\boldsymbol{\delta}$. Pure Gauss–Newton solves $\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{J}}\boldsymbol{\delta} = \tilde{\mathbf{J}}^{\top}\tilde{\mathbf{r}}$, which can overshoot or become singular when parameter scales differ or curvature is strong. Marquardt (1963) adds a positive diagonal ridge scaled to the column norms of $\tilde{\mathbf{J}}$:
#
# $$
# \left(\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{J}} + \mu \mathbf{D}\right)\boldsymbol{\delta} = \tilde{\mathbf{J}}^{\top}\tilde{\mathbf{r}}, \qquad D_{jj} = \max\left((\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{J}})_{jj}, 10^{-6}\right).
# $$
#
# When $S(\boldsymbol{\beta}^{(k)} + \boldsymbol{\delta}) < S(\boldsymbol{\beta}^{(k)})$, the step is accepted and $\mu$ decreases toward the quadratic Gauss–Newton regime; otherwise $\mu$ increases to steer $\boldsymbol{\delta}$ along scaled steepest descent. At convergence $\hat{\boldsymbol{\beta}}$, first-order asymptotic theory approximates the estimator covariance and delta-method predictive variance at $\mathbf{x}_0$ (with gradient $\mathbf{g}_0 = \nabla_{\boldsymbol{\beta}} f(\hat{\boldsymbol{\beta}}, \mathbf{x}_0)$ and new-observation weight $w_0$ ) by
#
# $$
# \widehat{\operatorname{Cov}}(\hat{\boldsymbol{\beta}}) = s^2 \left(\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{J}}\right)^{-1}, \qquad s^2 = \frac{S(\hat{\boldsymbol{\beta}})}{n - p}, \qquad \operatorname{SE}_{\mathrm{pred}}(\mathbf{x}_0) = \sqrt{\mathbf{g}_0^{\top}\widehat{\operatorname{Cov}}(\hat{\boldsymbol{\beta}})\mathbf{g}_0 + \frac{s^2}{w_0}}.
# $$
#
# Because curved $S(\boldsymbol{\beta})$ contours violate the parabolic assumption behind symmetric Wald intervals $\hat{\beta}_j \pm t_{n-p, 1-\alpha/2}\operatorname{SE}(\hat{\beta}_j)$, the profile-likelihood $1 - \alpha$ confidence region inverts the exact extra-sum-of-squares $F$ threshold:
#
# $$
# \mathcal{C}_{1-\alpha}(\beta_j) = \left\{\beta_j : S_{\mathrm{prof}}(\beta_j) \le S(\hat{\boldsymbol{\beta}})\left(1 + \frac{F_{1, n-p}(1-\alpha)}{n - p}\right)\right\}, \qquad S_{\mathrm{prof}}(\beta_j) = \min_{\boldsymbol{\beta}_{-j}} S(\beta_j, \boldsymbol{\beta}_{-j}).
# $$
#
# ### Fisher-Information Conditioning of the Arrhenius Rate Law
#
# Reparameterize the Arrhenius law around a reference temperature $T_{\mathrm{ref}}$ as
#
# $$
# k(T) = \exp\left(\beta_0 - \frac{E_a}{R}\left(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\right)\right), \qquad \beta_0 = \ln k(T_{\mathrm{ref}}),
# $$
#
# which reduces to the uncentered form $(\ln A, E_a)$ in the limit $1 / T_{\mathrm{ref}} \to 0$. Differentiating with respect to $(\beta_0, E_a)$ yields $\mathbf{J}_{i,:} = k(T_i)\left[1,\ -R^{-1}(T_i^{-1} - T_{\mathrm{ref}}^{-1})\right]$, so the off-diagonal entry of the weighted Fisher information matrix is
#
# $$
# \left(\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{J}}\right)_{01} = -\frac{1}{R}\sum_{i=1}^n w_i k(T_i)^2 \left(\frac{1}{T_i} - \frac{1}{T_{\mathrm{ref}}}\right).
# $$
#
# Two distinct physical and numerical consequences follow immediately from this sum:
#
# 1. **Why arithmetic centering under unweighted NLS fails to orthogonalize:** When $w_i = 1$, each temperature is weighted by $k(T_i)^2$. Across $298\ \mathrm{K}$ to $335\ \mathrm{K}$ at $E_a = 55\ \mathrm{kJ/mol}$, $k(335) / k(298) \approx 11.6$ and $k(335)^2 / k(298)^2 \approx 135$, skewing the effective information center to the $k(T)^2$ weighted harmonic mean $T_{\mathrm{eff}} = \left(\sum_i k(T_i)^2 T_i^{-1} / \sum_i k(T_i)^2\right)^{-1} \approx 329.8\ \mathrm{K}$. Centering naively at $T_{\mathrm{ref}} = 315.0\ \mathrm{K}$ leaves the $T_i > 315\ \mathrm{K}$ terms dominant, making $(\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{J}})_{01} > 0$ and leaving a strong negative estimator correlation ( $\approx -0.89$ ).
# 2. **Physical relative-error weighting with harmonic-mean centering:** Kinetic rate determinations typically exhibit constant relative uncertainty ( $\operatorname{SD}(\varepsilon_i) = \sigma_{\mathrm{rel}} k(T_i)$, matching log-Arrhenius variance). Supplying the physical inverse-variance weights $w_i = 1 / k_i^2 \approx 1 / k(T_i)^2$ cancels $k(T_i)^2$ so $w_i k(T_i)^2 \approx 1$, and choosing the harmonic-mean reference temperature
#
# $$
# \frac{1}{T_{\mathrm{ref}}} = \frac{1}{n}\sum_{i=1}^n \frac{1}{T_i}
# $$
#
# drives $(\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{J}})_{01} \to 0$, orthogonalizing $\ln k_{\mathrm{ref}}$ and $E_a$.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $s, v$ | Substrate concentration and initial enzymatic reaction rate | $\mathrm{mM}$, $\mu\mathrm{mol\ min^{-1}}$ |
# | $V_{\max}, K_m$ | Maximum enzymatic velocity and Michaelis half-saturation constant | $\mu\mathrm{mol\ min^{-1}}$, $\mathrm{mM}$ |
# | $T, T_{\mathrm{ref}}$ | Absolute reaction temperature and reference centering temperature | $\mathrm{K}$ |
# | $k(T), A$ | First-order kinetic rate constant and Arrhenius pre-exponential factor | $\mathrm{s^{-1}}$ |
# | $E_a, R$ | Molar activation energy and universal gas constant ( $8.31446\ \mathrm{J\ mol^{-1}\ K^{-1}}$ ) | $\mathrm{J\ mol^{-1}}$, $\mathrm{J\ mol^{-1}\ K^{-1}}$ |
# | $\mathbf{J}, \tilde{\mathbf{J}}$ | Raw $(n \times p)$ sensitivity Jacobian and whitened Jacobian $\mathbf{W}^{1/2}\mathbf{J}$ | Response per parameter unit |
# | $\mu, \mathbf{D}$ | Marquardt damping scalar and positive diagonal scaling matrix | Dimensionless, Jacobian-squared units |
# | $S(\boldsymbol{\beta}), S_{\mathrm{prof}}(\beta_j)$ | Weighted residual sum of squares and profiled minimum over $\boldsymbol{\beta}_{-j}$ | Weighted squared response units |

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import nonlinear as nl
from engregress import resampling as rs
from engregress import special as sf

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `engregress.nonlinear`, we implement central-difference Jacobian evaluation and Marquardt's damped Gauss–Newton loop in pure NumPy on the $37\ ^\circ\mathrm{C}$ subset of `enzyme.csv` ( $n = 24$ replicates across $8$ substrate levels) for the Michaelis–Menten rate law $f(\boldsymbol{\beta}, s) = V_{\max} s / (K_m + s)$. We obtain starting values from the Lineweaver–Burk regression $1/v = (1/V_{\max}) + (K_m / V_{\max})(1/s)$, run Levenberg–Marquardt to convergence, and verify coefficients, standard errors, and residual sum of squares against `nl.fit`.

# %%
ez_all = pd.read_csv(datasets.path("enzyme.csv"), comment="#")
e37 = ez_all[ez_all.temp_C == 37.0]
s37 = e37.substrate_mM.to_numpy()
v37 = e37.rate.to_numpy()


def mm_func(beta: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Michaelis-Menten rate law v = Vmax * s / (Km + s)."""
    return beta[0] * s / (beta[1] + s)


def central_jacobian_np(f, beta: np.ndarray, x: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Central-difference sensitivity matrix df(beta, x)/dbeta in pure NumPy."""
    b = np.asarray(beta, float)
    J = np.empty((len(x), len(b)))
    for j in range(len(b)):
        h = eps * max(1.0, abs(b[j]))
        bp, bm = b.copy(), b.copy()
        bp[j] += h
        bm[j] -= h
        J[:, j] = (f(bp, x) - f(bm, x)) / (2.0 * h)
    return J


# Step 1: Raw Lineweaver-Burk OLS and safeguarded physical starting values (matching nl.start_michaelis_menten)
A_lb = np.column_stack([np.ones_like(s37), 1.0 / s37])
c_lb = np.linalg.lstsq(A_lb, 1.0 / v37, rcond=None)[0]
b_lb_raw = np.array([1.0 / c_lb[0], c_lb[1] / c_lb[0]])
rss_lb_raw = float(np.sum((v37 - mm_func(b_lb_raw, s37)) ** 2))

vmax_init = max(1.0 / c_lb[0], float(np.max(v37)))
km_init = max(c_lb[1] * vmax_init, float(np.median(s37)) * 0.1)
b0_manual = np.array([vmax_init, km_init])

# Step 2: Safeguarded Levenberg-Marquardt iteration in pure NumPy
b_cur = b0_manual.copy()
r_cur = v37 - mm_func(b_cur, s37)
rss_cur = float(r_cur @ r_cur)
mu_lm, nu_lm = 1e-3, 2.0
rss_trace = [rss_cur]

for _ in range(200):
    J_cur = central_jacobian_np(mm_func, b_cur, s37)
    g_cur = J_cur.T @ r_cur
    if float(np.max(np.abs(g_cur))) <= 1e-10 * max(1.0, math.sqrt(rss_cur)):
        break
    A_mat = J_cur.T @ J_cur
    d_diag = np.maximum(np.diag(A_mat), 1e-6)
    step_vec = np.zeros_like(b_cur)
    accepted = False
    while mu_lm <= 1e12:
        step_vec = np.linalg.solve(A_mat + mu_lm * np.diag(d_diag), g_cur)
        f_try = mm_func(b_cur + step_vec, s37)
        if np.all(np.isfinite(f_try)):
            r_try = v37 - f_try
            rss_try = float(r_try @ r_try)
            if rss_try < rss_cur:
                b_cur, r_cur, rss_cur = b_cur + step_vec, r_try, rss_try
                mu_lm = max(mu_lm / 3.0, 1e-12)
                nu_lm = 2.0
                accepted = True
                break
        mu_lm *= nu_lm
        nu_lm *= 2.0
    if not accepted:
        break
    rss_trace.append(rss_cur)
    if abs(rss_trace[-2] - rss_cur) < 1e-10 * rss_cur and float(np.max(np.abs(step_vec))) < 1e-10 * (
        1.0 + float(np.max(np.abs(b_cur)))
    ):
        break

J_final = central_jacobian_np(mm_func, b_cur, s37)
s2_manual = rss_cur / (len(v37) - len(b_cur))
se_manual = np.sqrt(np.diag(s2_manual * np.linalg.inv(J_final.T @ J_final)))

# Step 3: Cross-check against engregress.nonlinear
b0_lib = nl.start_michaelis_menten(s37, v37)
r_mm = nl.fit(nl.michaelis_menten, s37, v37, b0_lib, names=["Vmax", "Km"])

coef_diff = float(np.max(np.abs(b_cur - r_mm["coef"])))
se_diff = float(np.max(np.abs(se_manual - r_mm["se"])))
assert np.allclose(b0_manual, b0_lib, atol=1e-12), "Starting values must match Lineweaver-Burk initialization"
assert coef_diff < 1e-10, f"Coefficient mismatch vs nl.fit: {coef_diff}"
assert se_diff < 1e-10, f"Standard error mismatch vs nl.fit: {se_diff}"
assert rss_cur < rss_lb_raw * 0.5, "NLS must reduce raw Lineweaver-Burk RSS by >50%"

table(
    [
        ("Raw Lineweaver-Burk (1/v vs 1/s)", b_lb_raw[0], math.nan, b_lb_raw[1], math.nan, rss_lb_raw),
        ("Manual NumPy Levenberg-Marquardt", b_cur[0], se_manual[0], b_cur[1], se_manual[1], rss_cur),
        ("engregress nl.fit", r_mm["coef"][0], r_mm["se"][0], r_mm["coef"][1], r_mm["se"][1], r_mm["rss"]),
    ],
    ["Estimator", "Vmax (umol/min)", "SE(Vmax)", "Km (mM)", "SE(Km)", "RSS"],
    fmt="%.5f",
)
print(f"\nIterations: {r_mm['iterations']}; corr(Vmax, Km) = {r_mm['corr'][0, 1]:.4f}; max |coef diff| = {coef_diff:.2e}")

# %% [markdown]
# Lineweaver–Burk regression underestimates both parameters ( $V_{\max} = 2.9222\ \mu\mathrm{mol/min}$ and $K_m = 0.5382\ \mathrm{mM}$, yielding an untransformed $\operatorname{RSS} = 0.48205$ ) because the three $s = 0.05\ \mathrm{mM}$ replicates sit near $v \approx 0.25\ \mu\mathrm{mol/min}$, where $1/v \approx 4$ amplifies minor rate fluctuations enormously. Five damped Gauss–Newton steps reduce $\operatorname{RSS}$ to $0.17954$ and recover $V_{\max} = 3.2018 \pm 0.0544\ \mu\mathrm{mol/min}$ and $K_m = 0.6201 \pm 0.0350\ \mathrm{mM}$.
#
# ### Numerical Watch-Outs
#
# 1. **Variance distortion in algebraic linearizations:** By error propagation, $\operatorname{Var}(1 / y_i) \approx \operatorname{Var}(y_i) / \mu_i^4$. Use linearized regressions (`nl.start_michaelis_menten`, `nl.start_exponential`) strictly to generate basin-safe initial guesses $\boldsymbol{\beta}^{(0)}$, never as final estimators unless transformed weights $w_i \propto \mu_i^4$ are supplied.
# 2. **Flat asymptotes and safeguarded diagonal scaling:** Far into a saturation plateau, a column of $\tilde{\mathbf{J}}$ can nearly vanish; flooring $D_{jj} = \max((\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{J}})_{jj}, 10^{-6})$ prevents a zero diagonal entry in $\mu \mathbf{D}$ from leaving $\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{J}} + \mu \mathbf{D}$ singular when $\mu$ grows.
# 3. **Weighting–centering coupling in exponential rate laws:** Reparameterizing $1/T - 1/T_{\mathrm{ref}}$ removes parameter correlation only when $1/T_{\mathrm{ref}}$ equals the $w_i k(T_i)^2$ weighted average of $1/T_i$; changing the weights without matching $T_{\mathrm{ref}}$ (or centering at $\operatorname{mean}(T)$ under unweighted NLS) leaves severe residual collinearity.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now exercise the complete `engregress.nonlinear` inference workflow on two benchmarks:
#
# 1. **Exact root-bisected profile likelihood vs. Wald and bootstrap inference (`Tier 3` catalytic rate data, `enzyme.csv` at $37\ ^\circ\mathrm{C}$ ):** We compare `nl.profile_ci` against symmetric Wald intervals and 400 pairs-bootstrap replicates (`rs.bootstrap`), and compute delta-method 95% confidence and prediction bands via `nl.predict`.
# 2. **Arrhenius reparameterization and relative-error weighting (`Tier 2` synthetic recovery):** Across seven temperatures $T \in \{298, 305, 310, 315, 320, 328, 335\}\ \mathrm{K}$ generated from $A = 2.0 \times 10^9\ \mathrm{s^{-1}}$ and $E_a = 55{,}000\ \mathrm{J/mol}$ with $4\%$ multiplicative measurement noise, we compare unweighted uncentered $(A, E_a)$, unweighted arithmetic-centered $(\ln k_{315}, E_a)$ at $T_{\mathrm{ref}} = 315.0\ \mathrm{K}$, relative-error weighted uncentered $(\ln A, E_a)$ (`weights=1.0 / k_rates**2`), and relative-error weighted harmonic-centered $(\ln k_{\mathrm{ref}}, E_a)$ at $1/T_{\mathrm{ref}} = \operatorname{mean}(1/T)$ ( $T_{\mathrm{ref}} = 315.41\ \mathrm{K}$ ).

# %%
# Part A: Profile likelihood vs Wald and pairs bootstrap on enzyme.csv (37 C)
pc_vmax = nl.profile_ci(r_mm, 0, n_grid=81)
pc_km = nl.profile_ci(r_mm, 1, n_grid=81)
boot_mm = rs.bootstrap(
    s37[:, None],
    v37,
    400,
    R(0),
    method="pairs",
    statistic=lambda S_, V_: nl.fit(nl.michaelis_menten, S_[:, 0], V_, r_mm["coef"])["coef"],
)

mm_ci_rows = [
    (
        "Vmax (umol/min)",
        r_mm["coef"][0],
        r_mm["se"][0],
        boot_mm["se"][0],
        pc_vmax["wald_ci"][0],
        pc_vmax["wald_ci"][1],
        pc_vmax["ci"][0],
        pc_vmax["ci"][1],
    ),
    (
        "Km (mM)",
        r_mm["coef"][1],
        r_mm["se"][1],
        boot_mm["se"][1],
        pc_km["wald_ci"][0],
        pc_km["wald_ci"][1],
        pc_km["ci"][0],
        pc_km["ci"][1],
    ),
]
table(
    mm_ci_rows,
    ["Parameter", "Estimate", "Asymp SE", "Boot SE", "Wald 95% lo", "Wald 95% hi", "Profile 95% lo", "Profile 95% hi"],
    fmt="%.4f",
)

km_hat = float(r_mm["coef"][1])
km_lo_half = km_hat - pc_km["ci"][0]
km_hi_half = pc_km["ci"][1] - km_hat
assert km_hi_half > km_lo_half + 0.002, "Profile CI for Km must skew rightward toward higher Km"
assert np.allclose(boot_mm["se"], r_mm["se"], rtol=0.25), "Pairs bootstrap SEs should corroborate asymptotic SEs"

# Part B: Arrhenius Fisher-information conditioning and weighted harmonic centering
RGAS = 8.314462618
T_arr = np.array([298.0, 305.0, 310.0, 315.0, 320.0, 328.0, 335.0])
k_true = 2.0e9 * np.exp(-55_000.0 / (RGAS * T_arr))
k_rates = k_true * (1.0 + 0.04 * R(1).normal(size=len(T_arr)))

T_arith = 315.0
inv_T_harm = float(np.mean(1.0 / T_arr))
T_harm = 1.0 / inv_T_harm
T_eff_unw = 1.0 / float(np.sum((k_rates**2) / T_arr) / np.sum(k_rates**2))
w_rel = 1.0 / (k_rates**2)

fit_raw_unw = nl.fit(
    lambda b, t: b[0] * np.exp(-b[1] / (RGAS * t)),
    T_arr,
    k_rates,
    [1.0e9, 50_000.0],
    names=["A", "Ea"],
    max_iter=500,
)
fit_c315_unw = nl.fit(
    lambda b, t: np.exp(b[0] - (b[1] / RGAS) * (1.0 / t - 1.0 / T_arith)),
    T_arr,
    k_rates,
    [math.log(float(np.mean(k_rates))), 50_000.0],
    names=["ln k(315 K)", "Ea"],
)
fit_ln_w = nl.fit(
    nl.arrhenius,
    T_arr,
    k_rates,
    [math.log(1.0e9), 50_000.0],
    weights=w_rel,
    names=["ln A", "Ea"],
)
fit_charm_w = nl.fit(
    lambda b, t: np.exp(b[0] - (b[1] / RGAS) * (1.0 / t - inv_T_harm)),
    T_arr,
    k_rates,
    [float(np.mean(np.log(k_rates))), 50_000.0],
    weights=w_rel,
    names=["ln k_ref", "Ea"],
)

corr_unw_raw = float(fit_raw_unw["corr"][0, 1])
corr_unw_315 = float(fit_c315_unw["corr"][0, 1])
corr_w_raw = float(fit_ln_w["corr"][0, 1])
corr_centered = float(fit_charm_w["corr"][0, 1])

print(
    f"\nArrhenius temperatures: range [298, 335] K | harmonic T_ref = {T_harm:.2f} K | "
    f"unweighted k^2-effective center T_eff = {T_eff_unw:.2f} K\n"
)
table(
    [
        ("Unweighted raw (A, Ea)", fit_raw_unw["iterations"], fit_raw_unw["coef"][1], fit_raw_unw["se"][1], corr_unw_raw),
        ("Unweighted centered (T_ref = 315.0 K)", fit_c315_unw["iterations"], fit_c315_unw["coef"][1], fit_c315_unw["se"][1], corr_unw_315),
        ("Weighted 1/k^2 uncentered (ln A, Ea)", fit_ln_w["iterations"], fit_ln_w["coef"][1], fit_ln_w["se"][1], corr_w_raw),
        ("Weighted 1/k^2 harmonic T_ref = 315.41 K", fit_charm_w["iterations"], fit_charm_w["coef"][1], fit_charm_w["se"][1], corr_centered),
    ],
    ["Arrhenius Formulation", "Iters", "Ea_hat (J/mol)", "SE(Ea)", "Param Corr r_01"],
    fmt="%.4f",
)

assert abs(corr_w_raw) > 0.999, f"Expected near-unit correlation without centering, got {corr_w_raw}"
assert corr_unw_315 < -0.80, f"Unweighted centering at 315 K remains strongly negatively correlated: {corr_unw_315}"
assert abs(corr_centered) < 0.05, f"Weighted harmonic-centered correlation must vanish (< 0.05), got {corr_centered}"
assert np.isclose(fit_charm_w["coef"][1], fit_ln_w["coef"][1], rtol=1e-6), (
    "Reparameterization must preserve the weighted Ea estimate"
)

# %%
# Figure 1: Michaelis-Menten delta-method bands and root-bisected profile likelihood for Km
s_grid = np.linspace(0.02, 6.8, 250)
pred_mm = nl.predict(r_mm, s_grid)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

ax1.fill_between(s_grid, pred_mm["pi"][:, 0], pred_mm["pi"][:, 1], color=COLORS["ice"], alpha=0.75, label="95% prediction band")
ax1.fill_between(s_grid, pred_mm["ci"][:, 0], pred_mm["ci"][:, 1], color=COLORS["sky"], alpha=0.85, label="95% confidence band")
ax1.plot(s_grid, pred_mm["mean"], color=COLORS["cobalt"], lw=1.7, label="NLS fit")
ax1.plot(s_grid, mm_func(b_lb_raw, s_grid), "--", color=COLORS["coral"], lw=1.3, label="Lineweaver-Burk OLS")
ax1.scatter(s37, v37, color="#222222", s=18, zorder=4, label=r"$37\ ^\circ\mathrm{C}$ data ($n=24$)")
ax1.set_xlabel("Substrate concentration $s$ (mM)")
ax1.set_ylabel(r"Initial rate $v$ ($\mu$mol/min)")
ax1.set_xlim(-0.2, 6.8)
ax1.set_ylim(0.0, 3.65)
ax1.legend(loc="lower right", fontsize=7.6)
panel_label(ax1, "(a)", x=0.04, y=0.95)

# Quadratic Wald parabola vs exact profile RSS curve for Km
f_crit_1 = float(sf.f_ppf(0.95, 1, r_mm["df_resid"]))
rss_wald_parabola = r_mm["rss"] * (
    1.0 + ((pc_km["grid"] - r_mm["coef"][1]) / r_mm["se"][1]) ** 2 / r_mm["df_resid"]
)
ax2.axvspan(pc_km["ci"][0], pc_km["ci"][1], color=COLORS["peach"], alpha=0.80, label="Profile 95% CI")
ax2.plot(pc_km["grid"], pc_km["rss"], color=COLORS["crimson"], lw=1.7, label=r"Profile $S_{\mathrm{prof}}(K_m)$")
ax2.plot(pc_km["grid"], rss_wald_parabola, "--", color=COLORS["cobalt"], lw=1.3, label="Wald parabola")
ax2.axhline(pc_km["critical"], ls=":", color="#333333", lw=1.1, label=r"$F_{1,22}(0.95)$ cutoff")
ax2.axvline(pc_km["wald_ci"][0], ls="--", color=COLORS["cobalt"], lw=0.8, alpha=0.7)
ax2.axvline(pc_km["wald_ci"][1], ls="--", color=COLORS["cobalt"], lw=0.8, alpha=0.7)
ax2.set_xlabel(r"Michaelis constant $K_m$ (mM)")
ax2.set_ylabel(r"Residual sum of squares ($\mu\mathrm{mol/min})^2$")
ax2.set_xlim(pc_km["grid"][0], pc_km["grid"][-1])
ax2.set_ylim(0.172, 0.315)
ax2.legend(loc="upper center", fontsize=7.5)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "ch15_mm_bands_and_profile")

# %%
# Figure 2: Arrhenius exponential weighting skew and standardized 95% confidence ellipses
T_dense = np.linspace(295.0, 337.0, 220)
k_mean_dense = fit_charm_w["f"](fit_charm_w["coef"], T_dense)
pred_arr_w = nl.predict(fit_charm_w, T_dense, weights=1.0 / (k_mean_dense**2))

fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

ax1.fill_between(
    T_dense,
    pred_arr_w["pi"][:, 0],
    pred_arr_w["pi"][:, 1],
    color=COLORS["ice"],
    alpha=0.90,
    label=r"Weighted 95% PI ($w_i = 1/k^2$)",
)
ax1.plot(T_dense, pred_arr_w["mean"], color=COLORS["cobalt"], lw=1.7, label="Weighted Arrhenius fit")
ax1.scatter(T_arr, k_rates, color="#111111", s=24, zorder=4, label="Synthetic rates (4% CV)")
ax1.axvline(T_harm, ls="-.", color=COLORS["crimson"], lw=1.2, label=rf"Harmonic $T_{{\mathrm{{ref}}}}={T_harm:.1f}$ K")
ax1.axvline(T_eff_unw, ls=":", color=COLORS["plum"], lw=1.3, label=rf"Unweighted $T_{{\mathrm{{eff}}}}={T_eff_unw:.1f}$ K")
ax1.set_xlabel("Reaction temperature $T$ (K)")
ax1.set_ylabel(r"Rate constant $k(T)$ ($\mathrm{s^{-1}}$)")
ax1.set_xlim(295.0, 337.0)
ax1.legend(loc="upper left", fontsize=7.3)
panel_label(ax1, "(a)", x=0.88, y=0.16)

# Standardized 95% joint confidence ellipses (z0, z1) satisfying [z0, z1] Corr^-1 [z0, z1]^T = 2 F_{2, 5}(0.95)
rad_95 = math.sqrt(2.0 * float(sf.f_ppf(0.95, 2, len(T_arr) - 2)))
ang = np.linspace(0.0, 2.0 * math.pi, 361)
u_circ = np.vstack([np.cos(ang), np.sin(ang)])

for r_val, col, ls_style, lbl in (
    (corr_w_raw, COLORS["coral"], "--", f"Weighted uncentered (r = {corr_w_raw:+.3f})"),
    (corr_unw_315, COLORS["plum"], "-.", f"Unweighted 315 K (r = {corr_unw_315:+.3f})"),
    (corr_centered, COLORS["cobalt"], "-", f"Weighted harmonic (r = {corr_centered:+.3f})"),
):
    chol_corr = np.linalg.cholesky(np.array([[1.0, r_val], [r_val, 1.0]]))
    pts = rad_95 * (chol_corr @ u_circ)
    ax2.plot(pts[0], pts[1], ls=ls_style, color=col, lw=1.6, label=lbl)

ax2.axhline(0.0, color="#cccccc", lw=0.7, zorder=1)
ax2.axvline(0.0, color="#cccccc", lw=0.7, zorder=1)
ax2.set_xlabel(r"Standardized intercept $(\beta_0 - \hat{\beta}_0) / \mathrm{SE}(\hat{\beta}_0)$ (-)")
ax2.set_ylabel(r"Standardized $(E_a - \hat{E}_a) / \mathrm{SE}(\hat{E}_a)$ (-)")
ax2.set_xlim(-4.5, 4.5)
ax2.set_ylim(-5.95, 4.3)
ax2.legend(loc="lower right", fontsize=7.0)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "ch15_arrhenius_reparameterization")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Enzymatic saturation and delta-method bands:** The solid cobalt curve traces the converged Michaelis–Menten NLS fit ( $V_{\max} = 3.2018\ \mu\mathrm{mol/min}$, $K_m = 0.6201\ \mathrm{mM}$ ), flanked by the sky-blue 95% mean confidence band and pale-ice 95% single-replicate prediction band (`nl.predict`). The dashed coral curve plots the initial Lineweaver–Burk transform fit, visibly sagging below the high-substrate replicates because double-reciprocal OLS over-weighted the noisy $s = 0.05\ \mathrm{mM}$ points.
# - **Figure 1(b) — Exact profile RSS vs. Wald parabola:** Fixing $K_m$ across an 81-point grid and re-optimizing $V_{\max}$ produces the asymmetric crimson curve $S_{\mathrm{prof}}(K_m)$, which rises more steeply on the left ( $K_m \to 0$ ) than on the right ( $K_m$ large). Bisecting its intersections with the dotted $F_{1, 22}(0.95)$ cutoff yields the peach-shaded profile 95% interval $[0.5516, 0.6971]\ \mathrm{mM}$, shifted rightward relative to the symmetric cobalt Wald interval $[0.5475, 0.6928]\ \mathrm{mM}$.
# - **Figure 2(a) — Exponential rate growth and effective temperature center:** Over $[298, 335]\ \mathrm{K}$, $k(T)$ grows more than elevenfold (from $0.45\ \mathrm{s^{-1}}$ to $5.44\ \mathrm{s^{-1}}$ ), so unweighted NLS weights $335\ \mathrm{K}$ roughly $135\times$ more heavily than $298\ \mathrm{K}$ in $\mathbf{J}^{\top}\mathbf{J}$, pulling the unweighted orthogonality point to $T_{\mathrm{eff}} = 329.8\ \mathrm{K}$ (plum dotted line). Weighting by $w_i = 1 / k_i^2$ restores constant-CV balance across all seven temperatures (reflected in the fan-shaped MPa-analogous relative prediction ribbon) and places the exact orthogonality center at the harmonic mean $T_{\mathrm{ref}} = 315.41\ \mathrm{K}$ (crimson dash-dotted line).
# - **Figure 2(b) — Parameter orthogonalization in standardized coordinates:** Without centering, $(\ln A, E_a)$ collapses into a razor-thin diagonal needle ( $r = +0.9993$, dashed coral). Unweighted centering at $315.0\ \mathrm{K}$ flips and retains strong correlation ( $r = -0.8866$, dash-dotted plum). Matching `weights=1.0 / k_rates**2` with $1/T_{\mathrm{ref}} = \operatorname{mean}(1/T)$ produces an axis-aligned circular confidence region ( $r = +0.0001$, solid cobalt), reducing $\operatorname{SE}(\hat{E}_a)$ from $2219\ \mathrm{J/mol}$ (unweighted) to $858\ \mathrm{J/mol}$ while recovering $E_a = 55{,}322\ \mathrm{J/mol}$ (within $0.4\ \mathrm{SE}$ of the $55{,}000\ \mathrm{J/mol}$ truth).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Linearize the step, not the response:** Transforming $y$ to force a linear model alters the error distribution; Levenberg–Marquardt instead linearizes $f(\boldsymbol{\beta}, \mathbf{x})$ iteratively around $\boldsymbol{\beta}^{(k)}$ on the physical error scale.
# - **Profile likelihood respects parameter-effects curvature:** Symmetric Wald intervals rely on a local quadratic Taylor expansion of $S(\boldsymbol{\beta})$ at $\hat{\boldsymbol{\beta}}$, whereas `nl.profile_ci` traces the true ridge of $S_{\mathrm{prof}}(\beta_j)$ and detects asymmetric or even unbounded confidence limits near saturation plateaus.
# - **Centering must match the Fisher-information weights:** In exponential laws $k(T) = \exp(\beta_0 - E_a (T^{-1} - T_{\mathrm{ref}}^{-1}) / R)$, the Jacobian columns are orthogonal if and only if $T_{\mathrm{ref}}^{-1}$ equals the $w_i k(T_i)^2$ weighted mean of $T_i^{-1}$. Under constant relative kinetic error ( $w_i = 1 / k_i^2$ ), that optimal center is the harmonic mean temperature $1 / \operatorname{mean}(1 / T)$.
#
# ### Self-Check Questions
#
# 1. **Question:** Why is the uncentered correlation between $\ln A$ and $E_a$ in `nl.arrhenius` positive ( $r = +0.9993$ ), whereas in a linear regression $y = \beta_0 + \beta_1 x$ with $x > 0$ the correlation between $\hat{\beta}_0$ and $\hat{\beta}_1$ is negative?
#    **Answer:** On the Arrhenius plot $\ln k = \ln A - (E_a / R)(1 / T)$, the slope with respect to $1 / T > 0$ is $-E_a / R$. A steeper negative slope (larger positive $E_a$ ) requires a *higher* intercept $\ln A$ at $1 / T = 0$ to pass through the positive $1/T$ data cloud, making $\operatorname{corr}(\widehat{\ln A}, \hat{E}_a) > 0$.
#
# 2. **Question:** When Marquardt's damping parameter $\mu$ is very large compared with the eigenvalues of $\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{J}}$, what direction does the trial step $\boldsymbol{\delta}$ take?
#    **Answer:** As $\mu \to \infty$, $(\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{J}} + \mu \mathbf{D})\boldsymbol{\delta} \approx \mu \mathbf{D}\boldsymbol{\delta} = \tilde{\mathbf{J}}^{\top}\tilde{\mathbf{r}} = -\frac{1}{2}\nabla S(\boldsymbol{\beta})$, so $\boldsymbol{\delta} \approx \mu^{-1}\mathbf{D}^{-1}\tilde{\mathbf{J}}^{\top}\tilde{\mathbf{r}}$ is a short, diagonally scaled steepest-descent step that decreases $S(\boldsymbol{\beta})$ whenever the gradient is nonzero.
#
# 3. **Question:** Does reparameterizing `nl.arrhenius` from $(\ln A, E_a)$ to $(\ln k_{\mathrm{ref}}, E_a)$ under identical weights $w_i = 1 / k_i^2$ change the fitted curve $\hat{k}(T)$, the minimum weighted $\operatorname{RSS}$, or $\operatorname{SE}(\hat{E}_a)$?
#    **Answer:** None of the three changes: $(\ln k_{\mathrm{ref}}, E_a)$ is an invertible affine reparameterization of $(\ln A, E_a)$ ( $\ln k_{\mathrm{ref}} = \ln A - E_a / (R T_{\mathrm{ref}})$ ), so the model manifold, converged weighted $\operatorname{RSS}$, and marginal inference on $E_a$ are invariant, while the intercept moves from an extrapolated $T \to \infty$ quantity to an orthogonal rate at $T_{\mathrm{ref}}$.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Joint two-temperature Michaelis–Menten test on `enzyme.csv`:** Inspect the $25\ ^\circ\mathrm{C}$ subset of `enzyme.csv` to identify and remove the single $10\times$ mistyped replicate (`abs(resid) / sigma > 3.5`), leaving $n = 47$ valid rates across $25\ ^\circ\mathrm{C}$ and $37\ ^\circ\mathrm{C}$. Fit a 3-parameter shared $K_m$ model $(V_{\max, 25}, V_{\max, 37}, K_m)$ and a 4-parameter separate $K_m$ model $(V_{\max, 25}, V_{\max, 37}, K_{m, 25}, K_{m, 37})$, and compare the extra-sum-of-squares $F$ test under unweighted NLS versus two-pass constant-CV relative-error weights $w_i = 1 / \hat{v}_i^2$.
# 2. **Logistic growth plateau identifiability — Wald vs. profile likelihood:** Simulate 30 observations from `nl.logistic_growth` with true parameters $(K, r, t_0) = (10.0, 0.6, 7.0)$ and $3\%$ multiplicative noise (`R(1)`) under three observation windows: full plateau $t \in [0, 20]$, inflection-truncated $t \in [0, 8]$, and pre-inflection $t \in [0, 3.5]$. Fit all three with `nl.fit` and compare the symmetric Wald 95% interval against `nl.profile_ci` for the carrying capacity $K$, verifying unbounded upper-asymptote detection ( $+\infty$ ) when data stop before inflection.
# 3. **Implement weighted Levenberg–Marquardt from scratch:** Write a self-contained weighted central-difference Jacobian and Levenberg–Marquardt solver `lm_weighted_scratch(f, x, y, b0, weights=None)` in pure NumPy. Verify that its converged parameter vector and Gauss–Newton standard errors match `nl.fit` to better than $10^{-9}$ on both the cleaned $25\ ^\circ\mathrm{C}$ Michaelis–Menten dataset and the weighted harmonic-centered Arrhenius dataset.
#
# [Worked Solutions](../solutions/15_solutions.ipynb)
