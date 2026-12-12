# %% [markdown]
# # 12 · Bootstrap and Resampling Inference
#
# Classical regression standard errors and $t$ intervals rely on analytical covariance formulas derived under specific error assumptions, and even asymptotic delta-method approximations become cumbersome or skewed for nonlinear combinations of parameters such as kinetic efficiency ratios $V_{\max} / K_m$ or differences in $R^2$. Resampling replaces closed-form variance algebra with repeated refitting on synthetic datasets generated directly from the observed sample — provided the resampling mechanism faithfully mirrors the data-generating dependence and variance structure. This chapter formulates pairs, residual, and Rademacher wild bootstraps, constructs percentile, basic, and bias-corrected accelerated (BCa) intervals, derives partial-residual permutation tests in the presence of nuisance covariates, and benchmarks finite-sample coverage under heteroscedasticity.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part III: Regularisation, Robustness, and GLMs
# **Prerequisites:** [Chapter 05](05_heteroscedasticity_wls_and_robust_errors.ipynb) (HC3 sandwich covariance) and [Chapter 11](11_robust_and_quantile_regression.ipynb) (robust and nonlinear functionals).
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Formulate** pairs, leverage-rescaled residual, and Rademacher wild bootstrap schemes, identifying the exact error-exchangeability and regressor assumptions encoded by each.
# 2. **Implement** the Rademacher wild bootstrap, Efron's jackknife-accelerated BCa confidence interval, and partial-residual predictor permutation tests from scratch in NumPy.
# 3. **Diagnose** why the residual bootstrap undercovers under heteroscedasticity while the wild and pairs bootstraps match HC3 nominal coverage.
# 4. **Quantify** uncertainty and skewness for non-linear engineering functionals without closed-form variance formulas, such as the catalytic specificity ratio $V_{\max} / K_m$ in `enzyme.csv`.
#
# ### Engineering Context
#
# Process and materials engineers frequently report derived performance metrics — catalytic efficiency $V_{\max} / K_m$, optimal operating temperature $-\beta_1 / (2\beta_2)$, or incremental variance explained $\Delta R^2$ — whose finite-sample distributions are asymmetric and lack exact Student $t$ pivots. Resampling delivers calibrated standard errors, bias/skewness-adjusted intervals, and distribution-free hypothesis tests using the exact same fitting routine developed for point estimation.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# ### 2.1 Three Regression Bootstraps: Pairs, Residual, and Wild
#
# Let $\hat{\boldsymbol{\beta}} = (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{y}$ denote the OLS fit on $n$ observations with fitted values $\hat{\mathbf{y}} = \mathbf{X}\hat{\boldsymbol{\beta}}$, raw residuals $e_i = y_i - \hat{y}_i$, and hat-matrix leverages $h_{ii} = \mathbf{x}_i^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{x}_i$. Because $\operatorname{Var}(e_i) = (1 - h_{ii})\sigma^2$ under spherical errors, raw residuals are slightly shrunk at high-leverage points; dividing by $\sqrt{1 - h_{ii}}$ restores constant variance:
#
# $$
# \tilde{e}_i = \frac{e_i}{\sqrt{1 - h_{ii}}}, \qquad \tilde{e}_{c,i} = \tilde{e}_i - \frac{1}{n}\sum_{m=1}^n \tilde{e}_m.
# $$
#
# For any target statistic $\hat{\boldsymbol{\theta}} = T(\mathbf{X}, \mathbf{y}) \in \mathbb{R}^q$, generating $B$ synthetic samples $(\mathbf{X}^{\ast(b)}, \mathbf{y}^{\ast(b)})$ produces an empirical distribution $\{\hat{\boldsymbol{\theta}}^{\ast(b)}\}_{b=1}^B$ under three distinct data-generating assumptions (Efron and Tibshirani, 1993; Davison and Hinkley, 1997):
#
# 1. **Pairs (case) bootstrap (`method="pairs"`):** Draw row indices $i_1^{\ast}, \dots, i_n^{\ast} \stackrel{\mathrm{i.i.d.}}{\sim} \operatorname{Uniform}\{1, \dots, n\}$ and refit $\hat{\boldsymbol{\theta}}^{\ast(b)} = T(\mathbf{X}^{\ast}, \mathbf{y}^{\ast})$. Treats $(\mathbf{x}_i, y_i)$ as i.i.d. draws from a joint population without assuming homoscedasticity or even linear conditional expectations.
# 2. **Residual bootstrap (`method="residual"`):** Hold $\mathbf{X}$ fixed (conditioning on the experimental design) and draw $e_1^{\ast}, \dots, e_n^{\ast}$ with replacement from $\{\tilde{e}_{c,1}, \dots, \tilde{e}_{c,n}\}$ to form $y_i^{\ast} = \hat{y}_i + e_i^{\ast}$. Valid and efficient when errors are i.i.d. exchangeable across all $\mathbf{x}_i$, but invalid under heteroscedasticity because large residuals from high-variance regions are shuffled onto low-variance design points.
# 3. **Rademacher wild bootstrap (`method="wild"`):** Hold $\mathbf{X}$ fixed and perturb each observation's own rescaled residual by an independent Rademacher random sign $v_i^{\ast} \in \{-1, +1\}$ with $\mathbb{P}(v_i^{\ast} = +1) = \mathbb{P}(v_i^{\ast} = -1) = 1/2$:
#
# $$
# y_i^{\ast} = \hat{y}_i + \tilde{e}_i v_i^{\ast}, \qquad \mathbb{E}\left[\tilde{e}_i v_i^{\ast} \mid \mathcal{D}\right] = 0, \qquad \operatorname{Var}\left(\tilde{e}_i v_i^{\ast} \mid \mathcal{D}\right) = \tilde{e}_i^2 = \frac{e_i^2}{1 - h_{ii}}.
# $$
#
# Because observation $i$ retains its own local squared error $\tilde{e}_i^2$ at $\mathbf{x}_i$, the wild bootstrap reproduces heteroscedastic variance profiles in close correspondence with MacKinnon–White HC2/HC3 sandwich covariances.
#
# ### 2.2 Percentile, Basic, and BCa Confidence Intervals
#
# For scalar component $\theta$ at confidence level $1 - \alpha$ with empirical bootstrap quantiles $q_p = Q_p(\{\hat{\theta}^{\ast(b)}\}_{b=1}^B)$:
#
# - **Percentile interval:** $[q_{\alpha/2}, q_{1 - \alpha/2}]$.
# - **Basic (pivotal reflected) interval:** $[2\hat{\theta} - q_{1 - \alpha/2}, 2\hat{\theta} - q_{\alpha/2}]$, derived by approximating the pivot $\hat{\theta} - \theta$ by $\hat{\theta}^{\ast} - \hat{\theta}$.
# - **Bias-corrected and accelerated (BCa) interval (Efron, 1987):** Second-order accurate $[q_{\alpha_1}, q_{\alpha_2}]$ correcting both median bias $\hat{z}_0$ and skewness/variance-mean acceleration $\hat{a}$ estimated from the $n$ leave-one-out jackknife replicates $\hat{\theta}_{(-i)}$:
#
# $$
# \alpha_p = \Phi\left( \hat{z}_0 + \frac{\hat{z}_0 + z_p}{1 - \hat{a}(\hat{z}_0 + z_p)} \right), \qquad \hat{z}_0 = \Phi^{-1}\left( \frac{1}{B}\sum_{b=1}^B \mathbb{I}\{\hat{\theta}^{\ast(b)} < \hat{\theta}\} \right), \qquad \hat{a} = \frac{\sum_{i=1}^n d_i^3}{6\left(\sum_{i=1}^n d_i^2\right)^{3/2}},
# $$
#
# where $z_p = \Phi^{-1}(p)$ for $p \in \{\alpha/2, 1 - \alpha/2\}$ and $d_i = \bar{\theta}_{(\cdot)} - \hat{\theta}_{(-i)}$ with $\bar{\theta}_{(\cdot)} = \frac{1}{n}\sum_{i=1}^n \hat{\theta}_{(-i)}$.
#
# ### 2.3 Partial-Residual Predictor Permutation Test
#
# To test $H_0 : \beta_j = 0$ in multiple regression $\mathbf{y} = \mathbf{X}_{-j}\boldsymbol{\beta}_{-j} + \mathbf{x}_j \beta_j + \boldsymbol{\varepsilon}$, permuting $\mathbf{y}$ directly would destroy the genuine association between $\mathbf{y}$ and the nuisance covariates $\mathbf{X}_{-j}$. Instead, `resampling.permutation_test` residualises column $\mathbf{x}_j$ on $\mathbf{X}_{-j}$ via OLS projection $\mathbf{x}_j = \hat{\mathbf{x}}_j + \mathbf{r}_j$, permutes the orthogonal component $\mathbf{r}_j^{\pi} = \boldsymbol{\Pi}\mathbf{r}_j$ across $M$ random permutations to form $\mathbf{x}_j^{\pi} = \hat{\mathbf{x}}_j + \mathbf{r}_j^{\pi}$, and evaluates the two-sided Phipson–Smyth Monte Carlo $p$ value:
#
# $$
# p_{\mathrm{perm}} = \frac{1 + \sum_{m=1}^M \mathbb{I}\left\{\lvert t_j(\mathbf{X}^{\pi(m)}, \mathbf{y}) \rvert \ge \lvert t_j(\mathbf{X}, \mathbf{y}) \rvert\right\}}{M + 1}.
# $$
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $B, M$ | Number of bootstrap resamples and Monte Carlo permutations | Integer counts |
# | $h_{ii}, \tilde{e}_i$ | Leverage $\mathbf{x}_i^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{x}_i$ and rescaled residual $e_i / \sqrt{1 - h_{ii}}$ | Dimensionless, $[y]$ |
# | $v_i^{\ast}$ | Rademacher random sign in $\{-1, +1\}$ with equal probability $1/2$ | Dimensionless |
# | $\hat{\theta}, \hat{\theta}^{\ast(b)}$ | Full-sample parameter functional and bootstrap replicate $b$ | $[\theta]$ |
# | $\hat{z}_0, \hat{a}$ | BCa median-bias correction and jackknife skewness acceleration | Dimensionless |
# | $\hat{\theta}_{(-i)}$ | Leave-one-out jackknife estimate omitting observation $i$ | $[\theta]$ |
# | $p_{\mathrm{perm}}$ | Finite-sample permutation $p$ value $(1 + \#\{\lvert t^{\ast} \rvert \ge \lvert t_0 \rvert\})/(M + 1)$ | Probability in $(0, 1]$ |

# %%
from engregress import datasets, models
from engregress import errors as er
from engregress import linear as lm
from engregress import nonlinear as nl
from engregress import resampling as rs
from engregress import special as sf

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `engregress.resampling`, we build three resampling primitives from scratch in pure NumPy on a small synthetic dataset $(n = 45)$:
#
# 1. **Rademacher wild bootstrap** on leverage-rescaled residuals $\tilde{e}_i = e_i / \sqrt{1 - h_{ii}}$.
# 2. **BCa confidence interval** from leave-one-out jackknife differences $d_i = \bar{\theta}_{(\cdot)} - \hat{\theta}_{(-i)}$.
# 3. **Partial-residual predictor permutation test** for a single covariate conditional on remaining columns.

# %%
g_v = R(7)
x1_v = g_v.uniform(0.0, 5.0, 45)
x2_v = 0.4 * x1_v + g_v.normal(size=45)
y_v = 1.0 + 1.5 * x1_v + 0.45 * x2_v + (0.4 + 0.35 * x1_v) * g_v.normal(size=45)
X_v = lm.design(x1_v, x2_v)


def wild_boot_np(X: np.ndarray, y: np.ndarray, n_boot: int, rng) -> np.ndarray:
    """Rademacher wild bootstrap on leverage-rescaled residuals in pure NumPy."""
    r0 = lm.fit(X, y)
    e_scaled = r0["resid"] / np.sqrt(np.maximum(1.0 - r0["hat"], 1e-15))
    n = len(y)
    coefs = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        v_sign = rng.choice([-1.0, 1.0], n)
        coefs[b] = lm.fit(X, r0["fitted"] + e_scaled * v_sign)["coef"]
    return coefs


def bca_ci_np(boot_1d: np.ndarray, est: float, jack_1d: np.ndarray, level: float = 0.95) -> np.ndarray:
    """Scalar Efron (1987) BCa interval in pure NumPy."""
    alpha = (1.0 - level) / 2.0
    prop_below = float(np.clip(np.mean(boot_1d < est), 1e-6, 1.0 - 1e-6))
    z0 = float(sf.norm_ppf(prop_below))
    d = jack_1d.mean() - jack_1d
    s2 = float(np.sum(d**2))
    acc = float(np.sum(d**3) / (6.0 * (s2**1.5))) if s2 > 0.0 else 0.0
    probs = [float(sf.norm_cdf(z0 + (z0 + float(sf.norm_ppf(q))) / (1.0 - acc * (z0 + float(sf.norm_ppf(q)))))) for q in (alpha, 1.0 - alpha)]
    return np.quantile(boot_1d, probs)


def perm_test_np(X: np.ndarray, y: np.ndarray, j: int, n_perm: int, rng) -> dict:
    """Partial-residual permutation test of H0: beta_j = 0 in pure NumPy."""
    t0 = abs(float(lm.fit(X, y)["t"][j]))
    others = [k for k in range(X.shape[1]) if k != j]
    xj_res = lm.fit(X[:, others], X[:, j])["resid"]
    xj_fit = X[:, j] - xj_res
    exceed = 0
    for _ in range(n_perm):
        Xp = X.copy()
        Xp[:, j] = xj_fit + rng.permutation(xj_res)
        exceed += abs(float(lm.fit(Xp, y)["t"][j])) >= t0
    return {"t": t0, "p": (exceed + 1) / (n_perm + 1)}


B_chk = 500
man_wild = wild_boot_np(X_v, y_v, B_chk, R(11))
ref_wild = rs.bootstrap(X_v, y_v, B_chk, R(11), method="wild")

jk_v = rs.jackknife(X_v, y_v)
man_bca_b1 = bca_ci_np(ref_wild["coef"][:, 1], float(ref_wild["estimate"][1]), jk_v[:, 1])
ref_bca_b1 = rs.bca_ci(ref_wild["coef"], ref_wild["estimate"], jk_v)[1]

man_perm = perm_test_np(X_v, y_v, j=2, n_perm=499, rng=R(19))
ref_perm = rs.permutation_test(X_v, y_v, j=2, n_perm=499, rng=R(19))

err_wild = float(np.max(np.abs(man_wild - ref_wild["coef"])))
err_bca = float(np.max(np.abs(man_bca_b1 - ref_bca_b1)))
err_perm_p = abs(man_perm["p"] - ref_perm["p"])

assert err_wild < 1e-13, f"Wild bootstrap replicate mismatch: {err_wild}"
assert err_bca < 1e-13, f"BCa interval mismatch: {err_bca}"
assert err_perm_p == 0.0 and abs(man_perm["t"] - ref_perm["t"]) < 1e-13, "Permutation test mismatch"

print(f"Wild bootstrap (B = {B_chk}) max |d_coef| vs rs.bootstrap: {err_wild:.2e}")
print(f"BCa 95% CI for beta_1: manual = [{man_bca_b1[0]:.5f}, {man_bca_b1[1]:.5f}], library = [{ref_bca_b1[0]:.5f}, {ref_bca_b1[1]:.5f}] (err = {err_bca:.2e})")
print(f"Permutation test on x_2 (M = 499): |t_0| = {man_perm['t']:.4f}, manual p = {man_perm['p']:.4f}, library p = {ref_perm['p']:.4f}")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Collinear rank collapse in pairs bootstrap on sparse dummies:** When a binary indicator has only $2\text{–}3$ active rows in a small sample, resampling rows with replacement can draw all zeros in $\mathbf{X}^{\ast}$, making $\mathbf{X}^{\ast\top}\mathbf{X}^{\ast}$ singular. `rs.bootstrap(..., method="pairs")` catches `LinAlgError` cleanly, whereas fixed-design wild and residual bootstraps preserve $\mathbf{X}$ identically on every replicate.
# 2. **BCa tail quantile precision requires sufficient $B$:** Because BCa shifts the nominal $0.025$ and $0.975$ quantiles to $\alpha_1$ and $\alpha_2$ (which can reach $0.008$ or $0.992$ on skewed ratios), using $B < 500$ estimates extreme order statistics noisily; use $B \ge 1000$ whenever reporting BCa endpoints.
# 3. **Include the observed sample in permutation $p$ values:** Reporting $\#\{\lvert t^{\ast} \rvert \ge \lvert t_0 \rvert\} / M$ can return an impossible $p = 0$ that wrecks multiple-testing adjustments; adding $+1$ to numerator and denominator (`(count + 1) / (n_perm + 1)`) guarantees valid exact Type I error control (Phipson and Smyth, 2010).

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### 4.1 Homoscedastic Agreement vs. Heteroscedastic Coverage Breakdown
#
# Under homoscedastic Gaussian noise ( $n = 50$, $\sigma = 1.5$ ), classical $t$, pairs, residual, and wild bootstrap intervals agree closely. Under strong heteroscedasticity ( $\sigma(x) = 0.25 + 1.4\lvert x \rvert$ on $x \in [-2, 2]$, $n = 50$ ), however, we evaluate empirical $95\%$ slope-interval coverage across $140$ simulated datasets ( $B = 300$ bootstrap resamples per dataset, `Tier 2` coverage audit) to verify which resampling schemes honour the heteroscedastic error structure.

# %%
g_h0 = R(0)
x_hom = g_h0.uniform(0.0, 10.0, 50)
y_hom = 1.0 + 2.0 * x_hom + 1.5 * g_h0.normal(size=50)
X_hom = lm.design(x_hom)
ols_hom = lm.fit(X_hom, y_hom)

hom_rows = [("Classical Student t", ols_hom["se"][1], ols_hom["ci"][1, 0], ols_hom["ci"][1, 1])]
for m_name in ("pairs", "residual", "wild"):
    b_res = rs.bootstrap(X_hom, y_hom, 1200, R(1), method=m_name)
    ci_p = rs.percentile_ci(b_res["coef"])[1]
    hom_rows.append((f"{m_name.capitalize()} bootstrap (B=1200)", b_res["se"][1], ci_p[0], ci_p[1]))

print("Homoscedastic benchmark (n = 50, true slope = 2.0, hat_b1 =", round(float(ols_hom["coef"][1]), 4), "):")
table(hom_rows, ["Inference method", "Slope SE", "95% CI low", "95% CI high"], fmt="%.4f")

# Heteroscedastic coverage simulation across M_sim = 140 datasets (n = 50, B = 300)
M_sim = 140
B_cov = 300
sd_het_fn = lambda t: 0.25 + 1.4 * np.abs(t)
het_datasets = [models.heteroscedastic(50, R(100 + k), sd_fn=sd_het_fn) for k in range(M_sim)]

cov_counts = {"Classical t": 0, "Residual bootstrap": 0, "Pairs bootstrap": 0, "Wild bootstrap": 0, "HC3 sandwich": 0}
mean_widths = {k: 0.0 for k in cov_counts}

fast_ols_coef = lambda A, b: lm.solve_ls(A, b)["coef"]
for k, d_k in enumerate(het_datasets):
    Xk = lm.design(d_k["x"])
    yk = d_k["y"]
    rk = lm.fit(Xk, yk)
    hck = er.hc(rk, "HC3")

    for lbl, ci_2 in (("Classical t", rk["ci"][1]), ("HC3 sandwich", hck["ci"][1])):
        cov_counts[lbl] += int(ci_2[0] <= 2.0 <= ci_2[1])
        mean_widths[lbl] += float(ci_2[1] - ci_2[0])

    for m_key, lbl in (("residual", "Residual bootstrap"), ("pairs", "Pairs bootstrap"), ("wild", "Wild bootstrap")):
        bk = rs.bootstrap(Xk, yk, B_cov, R(1000 + 3 * k + len(m_key)), method=m_key, statistic=fast_ols_coef)
        cik = rs.percentile_ci(bk["coef"])[1]
        cov_counts[lbl] += int(cik[0] <= 2.0 <= cik[1])
        mean_widths[lbl] += float(cik[1] - cik[0])

cov_rates = {lbl: cov_counts[lbl] / M_sim for lbl in cov_counts}
cov_rows = [(lbl, cov_rates[lbl], mean_widths[lbl] / M_sim) for lbl in cov_counts]
print(f"\nEmpirical 95% CI coverage under heteroscedasticity ({M_sim} datasets, n = 50, B = {B_cov}):")
table(cov_rows, ["Interval method", "Empirical coverage (nominal 0.95)", "Mean CI width"], fmt="%.3f")

assert cov_rates["Wild bootstrap"] > cov_rates["Residual bootstrap"] + 0.04, (
    f"Wild bootstrap ({cov_rates['Wild bootstrap']:.3f}) must improve over residual bootstrap ({cov_rates['Residual bootstrap']:.3f})"
)
assert cov_rates["Wild bootstrap"] >= 0.89 and cov_rates["HC3 sandwich"] >= 0.90, "Wild and HC3 coverage must stay near nominal 0.95"
assert cov_rates["Residual bootstrap"] < 0.89, "Residual bootstrap must exhibit heteroscedastic undercoverage"

# %% [markdown]
# ### 4.2 Non-Closed-Form Kinetic Ratios (`enzyme.csv`) and Partial-Residual Permutations (`concrete.csv`)
#
# Next, we analyse the $T = 37\ ^\circ\text{C}$ assays in `enzyme.csv` ( $n = 24$ clean replicates, true $V_{\max} = 3.10\ \mu\text{mol min}^{-1}$, $K_m = 0.60\text{ mM}$ ) to estimate the **catalytic specificity constant** $\eta_{\mathrm{cat}} = V_{\max} / K_m$ ( $\mu\text{mol min}^{-1}\text{ mM}^{-1}$ ), comparing delta-method linearisation against pairs bootstrap ( $B = 1200$ ) percentile, basic, and BCa intervals. Finally, we run partial-residual permutation tests (`M = 999`) on `concrete.csv` (`log(strength)` model) for `superplasticizer` and `20 mm` aggregate size.

# %%
ez_all = pd.read_csv(datasets.path("enzyme.csv"), comment="#")
e37 = ez_all[ez_all["temp_C"] == 37.0]
s37 = e37["substrate_mM"].to_numpy(float)
v37 = e37["rate"].to_numpy(float)

fit_e37 = nl.fit(nl.michaelis_menten, s37, v37, nl.start_michaelis_menten(s37, v37))


def mm_with_efficiency(S_mat: np.ndarray, v_vec: np.ndarray) -> np.ndarray:
    rr = nl.fit(nl.michaelis_menten, S_mat[:, 0], v_vec, fit_e37["coef"])
    return np.r_[rr["coef"], rr["coef"][0] / rr["coef"][1]]


boot_e37 = rs.bootstrap(s37[:, None], v37, 1200, R(2), method="pairs", statistic=mm_with_efficiency)
jk_e37 = rs.jackknife(s37[:, None], v37, statistic=mm_with_efficiency)
ci_perc = rs.percentile_ci(boot_e37["coef"])
ci_basic = rs.basic_ci(boot_e37["coef"], boot_e37["estimate"])
ci_bca = rs.bca_ci(boot_e37["coef"], boot_e37["estimate"], jk_e37)

vm_hat, km_hat = float(fit_e37["coef"][0]), float(fit_e37["coef"][1])
eff_hat = vm_hat / km_hat
grad_eff = np.array([1.0 / km_hat, -vm_hat / (km_hat**2)])
delta_se_eff = float(np.sqrt(grad_eff @ fit_e37["vcov"] @ grad_eff))

kin_rows = [
    ("Vmax (umol/min)", vm_hat, fit_e37["se"][0], boot_e37["se"][0], ci_perc[0, 0], ci_perc[0, 1], ci_bca[0, 0], ci_bca[0, 1]),
    ("Km (mM)", km_hat, fit_e37["se"][1], boot_e37["se"][1], ci_perc[1, 0], ci_perc[1, 1], ci_bca[1, 0], ci_bca[1, 1]),
    ("Vmax / Km (efficiency)", eff_hat, delta_se_eff, boot_e37["se"][2], ci_perc[2, 0], ci_perc[2, 1], ci_bca[2, 0], ci_bca[2, 1]),
]
table(
    kin_rows,
    ["Parameter (37 C)", "Estimate", "Asymp./Delta SE", "Boot SE", "Perc. lo", "Perc. hi", "BCa lo", "BCa hi"],
    fmt="%.4f",
)
print(f"Basic 95% CI for Vmax/Km: [{ci_basic[2, 0]:.4f}, {ci_basic[2, 1]:.4f}]")

assert abs(boot_e37["se"][2] - delta_se_eff) < 0.08, "Bootstrap SE and delta-method SE for Vmax/Km should be consistent"
assert (ci_bca[2, 1] - eff_hat) > (eff_hat - ci_bca[2, 0]), "Right-skewed Vmax/Km ratio should produce an upper-skewed BCa interval"

# Partial-residual permutation tests on concrete.csv
cc_df = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
cc_clean = cc_df[(cc_df["strength_MPa"] < 1000.0) & (cc_df["water_cement"] > 0.0)]
X_conc = lm.design(
    np.log(cc_clean["age_days"].to_numpy(float)),
    cc_clean["water_cement"].to_numpy(float) - 0.50,
    cc_clean["superplasticizer"].to_numpy(float),
    (cc_clean["aggregate_mm"] == 20).to_numpy(float),
)
y_conc_log = np.log(cc_clean["strength_MPa"].to_numpy(float))
fit_conc = lm.fit(X_conc, y_conc_log, ["const", "log age", "w/c - 0.5", "SP", "20 mm"])

perm_sp = rs.permutation_test(X_conc, y_conc_log, j=3, n_perm=999, rng=R(3))
perm_agg = rs.permutation_test(X_conc, y_conc_log, j=4, n_perm=999, rng=R(4))

print(f"\nConcrete partial-residual permutation tests (n = {len(y_conc_log)}, M = 999):")
print(f"  Superplasticizer (j=3): |t| = {abs(fit_conc['t'][3]):.3f}, t-test p = {fit_conc['p'][3]:.4f}, perm p = {perm_sp['p']:.4f}")
print(f"  20 mm aggregate  (j=4): |t| = {abs(fit_conc['t'][4]):.3f}, t-test p = {fit_conc['p'][4]:.4f}, perm p = {perm_agg['p']:.4f}")

assert perm_sp["p"] <= 0.005, "Superplasticizer effect must reject H0 at p <= 0.005"
assert abs(perm_agg["p"] - fit_conc["p"][4]) < 0.015, "Large-sample permutation p-value for 20 mm aggregate should track t-test p-value"

# %%
# Figure 1: Empirical heteroscedastic coverage comparison and bootstrap distribution of Vmax / Km
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

lbls_plot = ["Residual\nboot", "Classical\nt", "Pairs\nboot", "Wild\nboot", "HC3\nsandwich"]
keys_plot = ["Residual bootstrap", "Classical t", "Pairs bootstrap", "Wild bootstrap", "HC3 sandwich"]
bar_cols = [COLORS["coral"], COLORS["salmon"], COLORS["cerulean"], COLORS["cobalt"], COLORS["indigo"]]
vals_plot = [cov_rates[k] for k in keys_plot]

ax1.axhline(0.95, ls="--", color=COLORS["crimson"], lw=1.2, label="Nominal 0.95")
bars = ax1.bar(range(len(lbls_plot)), vals_plot, width=0.58, color=bar_cols, edgecolor="#222222", linewidth=0.7)
for idx_b, v_b in enumerate(vals_plot):
    ax1.text(idx_b, v_b + 0.012, f"{v_b:.2f}", ha="center", va="bottom", fontsize=7.8)

ax1.set_xticks(range(len(lbls_plot)))
ax1.set_xticklabels(lbls_plot, fontsize=7.8)
ax1.set_ylabel("Empirical 95% CI coverage (-)")
ax1.set_ylim(0.70, 1.07)
ax1.legend(loc="upper center", bbox_to_anchor=(0.42, 0.99), fontsize=7.6)
panel_label(ax1, "(a)", x=0.04, y=0.95)

eff_draws = boot_e37["coef"][:, 2]
ax2.hist(eff_draws, bins=28, density=True, color=COLORS["ice"], edgecolor=COLORS["cobalt"], linewidth=0.6, label="Pairs boot ($B=1200$)")
ax2.axvline(eff_hat, color="#111111", lw=1.5, label=rf"$\hat{{V}}_{{\max}}/\hat{{K}}_m = {eff_hat:.2f}$")
ax2.axvline(ci_perc[2, 0], ls="--", color=COLORS["cerulean"], lw=1.3, label="Percentile 95% CI")
ax2.axvline(ci_perc[2, 1], ls="--", color=COLORS["cerulean"], lw=1.3)
ax2.axvline(ci_bca[2, 0], ls="-.", color=COLORS["crimson"], lw=1.4, label="BCa 95% CI")
ax2.axvline(ci_bca[2, 1], ls="-.", color=COLORS["crimson"], lw=1.4)
ax2.set_xlabel(r"Specificity $V_{\max}/K_m$ ($\mathrm{\mu mol\ min^{-1}\ mM^{-1}}$)")
ax2.set_ylabel("Bootstrap density (-)")
ax2.set_xlim(4.52, 6.22)
ax2.legend(loc="upper right", fontsize=7.1)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "ch12_bootstrap_coverage_and_efficiency")

# %%
# Figure 2: Freedman-Lane partial-residual permutation null distribution for 20 mm aggregate (concrete.csv)
others_agg = [0, 1, 2, 3]
x_agg_res = lm.fit(X_conc[:, others_agg], X_conc[:, 4])["resid"]
x_agg_fit = X_conc[:, 4] - x_agg_res
g_null = R(4)
t_null_draws = np.empty(999)
for m in range(999):
    Xp_m = X_conc.copy()
    Xp_m[:, 4] = x_agg_fit + g_null.permutation(x_agg_res)
    t_null_draws[m] = float(lm.fit(Xp_m, y_conc_log)["t"][4])

t_obs_agg = float(fit_conc["t"][4])
tt_grid = np.linspace(-4.2, 4.2, 300)
df_conc = fit_conc["df_resid"]
t_pdf_th = np.exp(
    math.lgamma((df_conc + 1.0) / 2.0)
    - math.lgamma(df_conc / 2.0)
    - 0.5 * math.log(df_conc * math.pi)
    - 0.5 * (df_conc + 1.0) * np.log1p((tt_grid**2) / df_conc)
)

fig, ax = figure(width=6.2, height=2.7)
ax.hist(t_null_draws, bins=32, density=True, color=COLORS["ice"], edgecolor=COLORS["cobalt"], linewidth=0.6, label="999 partial-residual permutations")
ax.plot(tt_grid, t_pdf_th, "--", color="#333333", lw=1.3, label=rf"Student $t_{{{df_conc}}}$ null density")
ax.axvline(t_obs_agg, color=COLORS["crimson"], lw=1.7, label=rf"Observed $t = {t_obs_agg:.2f}$ ($p_{{\mathrm{{perm}}}} = {perm_agg['p']:.4f}$)")
ax.axvline(-t_obs_agg, ls=":", color=COLORS["crimson"], lw=1.3, label=rf"Two-sided mirror $|t| = {abs(t_obs_agg):.2f}$")
ax.set_xlabel(r"Partial-residual $t$ statistic for 20 mm aggregate (-)")
ax.set_ylabel("Probability density (-)")
ax.set_xlim(-4.2, 4.2)
ax.legend(loc="upper right", fontsize=7.6)

show_figure(fig, "ch12_permutation_null")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Heteroscedastic coverage audit (`Tier 2` simulation, 140 datasets):** Shuffling residuals across unequal-variance design points causes the residual bootstrap to undercover just like the classical homoscedastic $t$ interval ( $0.87\text{–}0.88$ vs. nominal $0.95$ ). Multiplying each residual in place by a Rademacher sign (`Wild boot`, $0.94$ ) or resampling `(x_i, y_i)` rows (`Pairs boot`, $0.94$ ) restores nominal coverage alongside the analytical `HC3` sandwich interval ( $0.96$ ).
# - **Figure 1(b) — Non-linear kinetic specificity $V_{\max} / K_m$ (`enzyme.csv`, $37\ ^\circ\text{C}$ ):** Because dividing by $\hat{K}_m$ creates right skewness, the jackknife-accelerated BCa interval (`[4.82, 5.68]`, crimson dash-dotted lines) shifts rightward relative to the uncorrected percentile interval (`[4.77, 5.61]`, cerulean dashed lines) around the point estimate $5.163\ \mu\text{mol min}^{-1}\text{ mM}^{-1}$.
# - **Figure 2 — Partial-residual permutation null (`concrete.csv`):** Permuting the residualised `20 mm` indicator while preserving its projection onto `log(age)`, `w/c`, and `superplasticizer` generates an empirical null histogram that overlays the exact $t_{406}$ curve; only $4$ of $999$ permutations exceed $\lvert t_{\mathrm{obs}} \rvert = 2.94$ ( $p_{\mathrm{perm}} = 0.0050$ vs. parametric $p = 0.0035$ ).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **A bootstrap is only as valid as its resampling model:** Residual resampling assumes i.i.d. homoscedastic errors; wild and pairs resampling preserve heteroscedasticity without requiring an explicit parametric variance model.
# - **One loop handles arbitrary derived functionals:** Ratios, optima, quantiles, and model-comparison differences $\Delta R^2$ inherit standard errors and BCa skewness corrections directly from refitting $T(\mathbf{X}^{\ast}, \mathbf{y}^{\ast})$.
# - **Nuisance covariates require partial-residual permutation:** Testing $\beta_j = 0$ in multiple regression permutes the orthogonal residual $\mathbf{x}_j - \hat{\mathbf{x}}_j$ rather than raw $\mathbf{y}$.
#
# ### Self-Check Questions
#
# 1. **Question:** Why does `resampling.bootstrap` divide raw residuals by $\sqrt{1 - h_{ii}}$ before running the residual or wild bootstrap?
#    **Answer:** Because OLS projection shrinks residual variance at high-leverage points according to $\operatorname{Var}(e_i) = (1 - h_{ii})\sigma^2$. Rescaling by $(1 - h_{ii})^{-1/2}$ prevents systematic downward bias in bootstrap standard errors, playing the same finite-sample role as the $(1 - h_{ii})^{-1}$ factor in HC2/HC3 sandwich estimators.
#
# 2. **Question:** When does the BCa interval reduce identically to the ordinary percentile interval?
#    **Answer:** Whenever both the median-bias correction $\hat{z}_0 = 0$ (exactly half of the bootstrap replicates fall below $\hat{\theta}$ ) and the jackknife skewness acceleration $\hat{a} = 0$, giving $\alpha_p = \Phi(z_p) = p$.
#
# 3. **Question:** Why is the wild bootstrap preferred over the pairs bootstrap in small designed experiments with fixed factor levels?
#    **Answer:** Pairs resampling randomly drops and duplicates rows of $\mathbf{X}$, altering the experimental design balance (and occasionally producing singular sub-designs), whereas the wild bootstrap holds $\mathbf{X}$ fixed while still accommodating arbitrary observation-specific variance.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Bootstrapping $R^2$ and incremental $\Delta R^2$ for the concrete interaction (`concrete.csv`):** On the cleaned `concrete.csv` dataset (`strength_MPa` regressed on centred `log(age)`, `w/c - 0.5`, `superplasticizer`, `cement - 360`, and `20 mm`), use $B = 1000$ pairs-bootstrap resamples (`R(0)`) to compute $95\%$ percentile and BCa intervals simultaneously for (a) $R^2$ of the interaction model adding `log(age) * (w/c - 0.5)` and (b) the gain $\Delta R^2 = R_{\mathrm{full}}^2 - R_{\mathrm{reduced}}^2$. Verify whether the $\Delta R^2$ interval excludes zero and compare with `linear.nested_f`.
# 2. **Small-sample scale coverage — bootstrap vs. exact $\chi^2$ (`n = 15`):** Across $150$ simulated Gaussian linear datasets of size $n = 15$ with true $\sigma^{\ast} = 2.0$, compare empirical $95\%$ interval coverage for $\sigma$ using pairs-bootstrap percentile intervals ( $B = 350$ ), pairs-bootstrap BCa intervals, and the exact normal-theory pivot $\left[\hat{\sigma}\sqrt{(n-p)/\chi_{n-p, 0.975}^2}, \hat{\sigma}\sqrt{(n-p)/\chi_{n-p, 0.025}^2}\right]$ (`special.chi2_ppf`). Explain why nonparametric row resampling undercovers scale parameters at $n = 15$.
# 3. **Implement Rademacher wild bootstrap and benchmark against HC3 across datasets:** Write a pure-NumPy Rademacher wild bootstrap function ( $B = 250$ ) and evaluate its slope standard error alongside `errors.hc(..., "HC3")["se"][1]` and classical OLS `se[1]` across $80$ independent heteroscedastic datasets (`models.heteroscedastic(60, R(k))`). Verify their dataset-by-dataset correlation and plot wild bootstrap SE against HC3 SE.
#
# [Worked Solutions](../solutions/12_solutions.ipynb)
