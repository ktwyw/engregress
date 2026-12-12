# %% [markdown]
# # Solutions · 16 — Linear Mixed Models: Batch Hierarchy, REML Variance Components, and Empirical-Bayes Shrinkage
#
# Worked quantitative solutions to the exercises in [Chapter 16](../notebooks/16_mixed_models.ipynb). Attempt each problem independently before consulting the derivations and verification code below.

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import mixed as mm
from engregress import nonlinear as nl
from engregress import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Using the converged random-slope mixed model (`rs_fit`, $Z = [1, L]$ ) on `batches.csv`, remove the shared quadratic curvature $y_{ij}^{\mathrm{lin}} = y_{ij} - \hat{\beta}_2 L_{ij}^2$ and compute per-batch linear OLS slopes (`mm.group_ols(lm.design(L_vec), y_lin, grp_bt)`). Compare those 20 unpooled slopes against the empirical-Bayes batch slopes $\hat{\beta}_1 + \hat{u}_{1i}$, quantifying how strongly the two $n_i = 3$ batches shrink relative to the $n_i = 8$ batches.

# %%
bt = pd.read_csv(datasets.path("batches.csv"), comment="#")
L_vec = bt.loading.to_numpy()
X_bt = lm.design(L_vec, L_vec**2)
Z_bt = lm.design(L_vec)
y_bt = bt["yield"].to_numpy()
grp_bt = bt.batch.to_numpy()

rs_fit = mm.fit(X_bt, y_bt, grp_bt, Z=Z_bt, names=["const", "loading", "loading^2"])
y_lin = y_bt - rs_fit["coef"][2] * (L_vec**2)
go_lin = mm.group_ols(Z_bt, y_lin, grp_bt)

ols_slopes = go_lin["coef"][:, 1]
eb_slopes = rs_fit["coef"][1] + rs_fit["blups"][:, 1]
sizes = go_lin["sizes"]
mask_3 = sizes == 3
mask_8 = sizes == 8

sd_ols_all = float(np.std(ols_slopes, ddof=1))
sd_eb_all = float(np.std(eb_slopes, ddof=1))

# Effective slope retention ratio |eb - beta_1| / |ols - beta_1| on n_i = 3 vs n_i = 8
b1_hat = float(rs_fit["coef"][1])
rows_ex1 = []
for idx_s in np.flatnonzero(mask_3):
    bid = int(go_lin["levels"][idx_s])
    rows_ex1.append(
        (
            f"Batch {bid} (n_i = 3)",
            ols_slopes[idx_s],
            eb_slopes[idx_s],
            ols_slopes[idx_s] - b1_hat,
            eb_slopes[idx_s] - b1_hat,
        )
    )

print(
    f"Population fixed slope beta_1 = {b1_hat:.4f} %/wt% | estimated random-slope SD = {rs_fit['sd_slope']:.4f} %/wt%\n"
    f"Sample SD across 20 batches: unpooled OLS slopes = {sd_ols_all:.4f}, empirical-Bayes slopes = {sd_eb_all:.4f}\n"
)
table(
    rows_ex1,
    ["Sparse Batch", "Unpooled OLS slope", "Mixed BLUP slope", "OLS dev from beta_1", "BLUP dev from beta_1"],
    fmt="%.4f",
)

# Regression slope of (eb_slopes - b1_hat) on (ols_slopes - b1_hat) within n_i = 8 vs n_i = 3
ratio_8 = float(np.dot(ols_slopes[mask_8] - b1_hat, eb_slopes[mask_8] - b1_hat) / np.sum((ols_slopes[mask_8] - b1_hat) ** 2))
max_abs_dev_3_ols = float(np.max(np.abs(ols_slopes[mask_3] - b1_hat)))
max_abs_dev_3_eb = float(np.max(np.abs(eb_slopes[mask_3] - b1_hat)))
print(f"\nAverage slope retention on n_i = 8 batches: {ratio_8:.3f}; max |dev| on n_i = 3: {max_abs_dev_3_ols:.3f} -> {max_abs_dev_3_eb:.3f}")

assert sd_eb_all < sd_ols_all, "Empirical-Bayes slope dispersion must be smaller than unpooled OLS slope dispersion"
assert max_abs_dev_3_eb < 0.5 * max_abs_dev_3_ols, "n_i = 3 slope deviations must shrink by more than 50%"

# %% [markdown]
# **Interpretation:** Subtracting the shared quadratic term $\hat{\beta}_2 L_{ij}^2$ isolates linear loading sensitivity on a common footing. For an $n_i = 8$ batch spanning $[0.5, 4.0]\ \mathrm{wt\%}$, $\sum (L_{ij} - \bar{L}_i)^2 = 10.5\ \mathrm{wt\%^2}$ constrains the within-batch slope well ( $\operatorname{SE}_{\mathrm{OLS}} \approx 1.12 / \sqrt{10.5} = 0.34\ \mathrm{\%/wt\%}$ vs. $\hat{\sigma}_s = 0.82\ \mathrm{\%/wt\%}$ ), so $n_i = 8$ slopes retain roughly $83\%$ of their OLS deviation from $\hat{\beta}_1 = 2.9105\ \mathrm{\%/wt\%}$. By contrast, the **two** $n_i = 3$ batches span only $[0.5, 1.5]\ \mathrm{wt\%}$ where $\sum (L_{ij} - \bar{L}_i)^2 = 0.50\ \mathrm{wt\%^2}$ ( $21\times$ less lever arm), yielding noisy unpooled slopes ( $\operatorname{SE}_{\mathrm{OLS}} \approx 1.58\ \mathrm{\%/wt\%}$ ) that empirical-Bayes partial pooling shrinks aggressively back toward $\hat{\beta}_1$, compressing overall 20-batch slope SD from $0.9163$ to $0.7131\ \mathrm{\%/wt\%}$.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Simulate $250$ independent datasets of $m = 10$ batches with $n_i = 5$ runs each from a null model with zero between-batch variance ( $\sigma_g = 0$, $y = 1 + x + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, 1)$ ). Fit `mm.fit(..., reml=False)` and `mm.lr_test_random_effect` on each replicate; report the fraction of boundary estimates ( $\hat{\sigma}_g < 10^{-3}$ ) and compare the empirical Type I error rate at $\alpha = 0.05$ under the $0.5\chi_1^2$ mixture $p$ value versus a naive $\chi_1^2$ $p$ value.

# %%
n_rep = 250
grp_sim = np.repeat(np.arange(10), 5)
sd_hats = np.empty(n_rep)
lr_stats = np.empty(n_rep)
p_mixture = np.empty(n_rep)
p_naive = np.empty(n_rep)

for k_sim in range(n_rep):
    g_sim = R(k_sim)
    x_sim = g_sim.uniform(0.0, 1.0, 50)
    y_sim = 1.0 + x_sim + g_sim.standard_normal(50)
    X_sim = lm.design(x_sim)
    res_lr = mm.lr_test_random_effect(X_sim, y_sim, grp_sim)
    sd_hats[k_sim] = res_lr["sd_group"]
    lr_stats[k_sim] = res_lr["LR"]
    p_mixture[k_sim] = res_lr["p"]
    p_naive[k_sim] = 1.0 if res_lr["LR"] <= 1e-12 else float(sf.chi2_sf(res_lr["LR"], 1))

frac_boundary = float(np.mean(sd_hats < 1e-3))
frac_lr_zero = float(np.mean(lr_stats <= 1e-6))
alpha_mix = float(np.mean(p_mixture < 0.05))
alpha_naive = float(np.mean(p_naive < 0.05))

table(
    [
        ("Boundary point mass (sd_group < 1e-3)", frac_boundary, ">= 0.50 (finite-sample ML > 0.5)"),
        ("Boundary LR == 0 mass (LR <= 1e-6)", frac_lr_zero, ">= 0.50"),
        ("Type I error (0.5 * chi2(1) mixture p < 0.05)", alpha_mix, "Nominal <= 0.05"),
        ("Type I error (naive chi2(1) p < 0.05)", alpha_naive, "Over-conservative (~0.02)"),
    ],
    ["Null Diagnostic (250 replicates, true sd_group = 0)", "Empirical Rate", "Theoretical Benchmark"],
    fmt="%.4f",
)

assert 0.45 <= frac_boundary <= 0.80, f"Expected boundary point mass >= ~0.5 under H0, got {frac_boundary}"
assert alpha_naive <= alpha_mix <= 0.09, f"Mixture Type I error out of multi-SE nominal range: {alpha_mix}"

# %% [markdown]
# **Interpretation:** When the true between-batch variance is $\sigma_g^2 = 0$, maximum likelihood lands directly on the boundary $\hat{\sigma}_g \approx 0$ ( $\operatorname{LR} = 0$ ) in more than half of finite-sample datasets ( $65.6\%$ at $m = 10, n_i = 5$, approaching $50\%$ asymptotically as $m \to \infty$; Crainiceanu and Ruppert, 2004, show finite-sample ML puts slightly more than $0.5$ mass at zero). Consequently, a naive $\chi_1^2$ cutoff ( $\operatorname{LR} > 3.841$ ) is overly conservative ( $1.6\%$ rejection at nominal $5\%$ ), whereas `mm.lr_test_random_effect`'s $0.5\chi_1^2$ boundary rule ( $\operatorname{LR} > 2.706$ ) brings the empirical rejection rate ( $3.6\%$ ) much closer to the nominal $5\%$ level.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a self-contained pure-NumPy function evaluating the blockwise Cholesky REML criterion for $q = 2$ over $\boldsymbol{\theta} = (\ln(\sigma_g / \sigma), \ln(\sigma_s / \sigma), \operatorname{atanh}(\rho))$, optimize it with multi-start `nl.nelder_mead`, and verify that $(\hat{\boldsymbol{\beta}}, \hat{\sigma}_g, \hat{\sigma}_s, \hat{\rho}, \hat{\sigma}, \ell_{\mathrm{REML}})$ reproduce `mm.fit(X_bt, y_bt, grp_bt, Z=lm.design(L_vec))` to $< 10^{-7}$.

# %%
levels_u = np.unique(grp_bt)
blocks_u = [np.flatnonzero(grp_bt == lv) for lv in levels_u]


def reml_q2_scratch(theta: np.ndarray) -> tuple[float, np.ndarray, float, np.ndarray]:
    t0 = float(np.clip(theta[0], -25.0, 25.0))
    t1 = float(np.clip(theta[1], -25.0, 25.0))
    s1, s2 = math.exp(t0), math.exp(t1)
    rho = math.tanh(float(np.clip(theta[2], -18.0, 18.0)))
    G_rel = np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]])

    n_tot, p_col = X_bt.shape
    XtVX = np.zeros((p_col, p_col))
    XtVy = np.zeros(p_col)
    ytVy = 0.0
    logdet_V = 0.0
    for b_idx in blocks_u:
        Xi, yi, Zi = X_bt[b_idx], y_bt[b_idx], Z_bt[b_idx]
        Vi = np.eye(len(b_idx)) + Zi @ G_rel @ Zi.T
        L_c = np.linalg.cholesky(Vi)
        Xs = np.linalg.solve(L_c, Xi)
        ys = np.linalg.solve(L_c, yi)
        XtVX += Xs.T @ Xs
        XtVy += Xs.T @ ys
        ytVy += float(ys @ ys)
        logdet_V += 2.0 * float(np.sum(np.log(np.diag(L_c))))
    beta = np.linalg.solve(XtVX, XtVy)
    rss = max(float(ytVy - XtVy @ beta), 1e-300)
    s2_hat = rss / (n_tot - p_col)
    val = logdet_V + (n_tot - p_col) * math.log(s2_hat) + (n_tot - p_col) + float(np.linalg.slogdet(XtVX)[1])
    return val, beta, s2_hat, G_rel * s2_hat


best_q2 = None
for st in ([0.0, 0.0, 0.0], [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]):
    cand = nl.nelder_mead(lambda th: reml_q2_scratch(th)[0], np.array(st, float), tol=1e-12, step=0.5)
    if best_q2 is None or cand["fun"] < best_q2["fun"]:
        best_q2 = cand

val_h, beta_h, s2_h, G_h = reml_q2_scratch(best_q2["x"])
sd_g_h = math.sqrt(G_h[0, 0])
sd_s_h = math.sqrt(G_h[1, 1])
corr_h = G_h[0, 1] / (sd_g_h * sd_s_h)
sigma_h = math.sqrt(s2_h)
ll_h = -0.5 * (val_h + (len(y_bt) - X_bt.shape[1]) * math.log(2.0 * math.pi))

comp_q2 = [
    ("Scratch q = 2 REML", sd_g_h, sd_s_h, corr_h, sigma_h, ll_h),
    ("engregress mm.fit", rs_fit["sd_group"], rs_fit["sd_slope"], rs_fit["corr"], rs_fit["sigma"], rs_fit["loglik"]),
]
table(comp_q2, ["Implementation", "sd_group (%)", "sd_slope (%/wt%)", "corr(u0, u1)", "sigma (%)", "REML loglik"], fmt="%.6f")

max_err_q2 = max(
    float(np.max(np.abs(beta_h - rs_fit["coef"]))),
    abs(sd_g_h - rs_fit["sd_group"]),
    abs(sd_s_h - rs_fit["sd_slope"]),
    abs(corr_h - rs_fit["corr"]),
    abs(sigma_h - rs_fit["sigma"]),
    abs(ll_h - rs_fit["loglik"]),
)
print(f"\nMaximum discrepancy across all q = 2 REML estimates: {max_err_q2:.2e}")
assert max_err_q2 < 1e-7, f"Scratch q = 2 REML must match mm.fit within 1e-7, got {max_err_q2}"

# %%
# Publication figure summarizing Exercise 1 (slope shrinkage) and Exercise 2 (boundary LR survival distribution)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

lo_s = min(float(ols_slopes.min()), 0.5) - 0.35
hi_s = max(float(ols_slopes.max()), 4.6) + 0.35
s_lim = np.linspace(lo_s, hi_s, 100)
ax1.plot(s_lim, s_lim, ":", color="#666666", lw=1.1, label="Unshrunk 1:1 line")
ax1.axhline(b1_hat, ls="-.", color="#888888", lw=0.9, label=rf"Fixed $\hat{{\beta}}_1 = {b1_hat:.2f}$")
ax1.scatter(ols_slopes[mask_8], eb_slopes[mask_8], color=COLORS["cobalt"], marker="o", s=28, zorder=4, label=r"Full batches ($n_i=8$)")
ax1.scatter(
    ols_slopes[mask_3],
    eb_slopes[mask_3],
    color=COLORS["crimson"],
    marker="D",
    s=42,
    edgecolors="#111111",
    linewidths=0.6,
    zorder=5,
    label=r"Batches 7, 15 ($n_i=3$)",
)
ax1.set_xlabel(r"Curvature-adjusted group-OLS slope (%/wt%)")
ax1.set_ylabel(r"Mixed slope $\hat{\beta}_1 + \hat{u}_{1i}$ (%/wt%)")
ax1.set_xlim(lo_s, hi_s)
ax1.set_ylim(lo_s, hi_s)
ax1.legend(loc="upper left", fontsize=7.2)
panel_label(ax1, "(a)", x=0.86, y=0.16)

# Empirical survival function P(LR >= x) vs chi2(1) and 0.5 * chi2(1)
x_lr = np.linspace(0.02, 6.5, 200)
emp_surv = np.array([np.mean(lr_stats >= xv) for xv in x_lr])
ax2.semilogy(x_lr, sf.chi2_sf(x_lr, 1), "--", color=COLORS["coral"], lw=1.4, label=r"Standard $\chi_1^2$ tail")
ax2.semilogy(x_lr, 0.5 * sf.chi2_sf(x_lr, 1), "-", color=COLORS["cobalt"], lw=1.6, label=r"Asymptotic $0.5\,\chi_1^2$ mixture")
ax2.semilogy(x_lr, np.maximum(emp_surv, 2e-3), "-", color=COLORS["crimson"], lw=1.6, label="Empirical null (250 sims)")
ax2.axhline(0.05, ls=":", color="#444444", lw=1.0, label=r"Nominal $\alpha = 0.05$")
ax2.set_xlabel("ML likelihood-ratio statistic LR (-)")
ax2.set_ylabel(r"Exceedance probability $P(\mathrm{LR} \geq x)$ (-)")
ax2.set_xlim(0.0, 6.5)
ax2.set_ylim(3e-3, 1.0)
ax2.legend(loc="upper right", fontsize=7.0)
panel_label(ax2, "(b)", x=0.04, y=0.18)

show_figure(fig, "sol16_slope_shrinkage_and_boundary_lr")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:** Profiling out $\boldsymbol{\beta}$ and $\sigma^2$ reduces the $q = 2$ mixed-model optimization to a smooth three-parameter Nelder–Mead search that reproduces `mm.fit` identically (`0.00e+00` discrepancy). Figure 1(a) highlights how the two $n_i = 3$ batches (crimson diamonds) are pulled horizontally toward the horizontal dash-dotted population slope $\hat{\beta}_1 = 2.91\ \mathrm{\%/wt\%}$ far more strongly than the 18 $n_i = 8$ batches, while Figure 1(b) confirms that the empirical exceedance curve $\mathbb{P}(\operatorname{LR} \ge x)$ drops immediately below $0.35$ at $x = 0^{+}$ and tracks the $0.5\chi_1^2$ boundary curve rather than the standard $\chi_1^2$ tail.
