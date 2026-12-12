# %% [markdown]
# # Solutions · 12 — Bootstrap and Resampling Inference
#
# Worked quantitative solutions to the exercises in [Chapter 12](../notebooks/12_bootstrap_and_resampling_inference.ipynb). Attempt each problem independently before consulting the verification code and diagnostic figures below.

# %%
from engregress import datasets, models
from engregress import errors as er
from engregress import linear as lm
from engregress import resampling as rs
from engregress import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** On the cleaned `concrete.csv` dataset (`strength_MPa` regressed on centred `log(age)`, `w/c - 0.5`, `superplasticizer`, `cement - 360`, and `20 mm`), use $B = 1000$ pairs-bootstrap resamples (`R(0)`) to compute $95\%$ percentile and BCa intervals simultaneously for (a) $R^2$ of the interaction model adding `log(age) * (w/c - 0.5)` and (b) the gain $\Delta R^2 = R_{\mathrm{full}}^2 - R_{\mathrm{reduced}}^2$. Verify whether the $\Delta R^2$ interval excludes zero and compare with `lm.nested_f`.

# %%
cc_raw = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
cc = cc_raw[(cc_raw["strength_MPa"] < 1000.0) & (cc_raw["water_cement"] > 0.0)]

y_cc = cc["strength_MPa"].to_numpy(float)
la = np.log(cc["age_days"].to_numpy(float))
la = la - la.mean()
wcc = cc["water_cement"].to_numpy(float) - 0.50

X_red = lm.design(la, wcc, cc["superplasticizer"].to_numpy(float), cc["cement_kg_m3"].to_numpy(float) - 360.0, (cc["aggregate_mm"] == 20).to_numpy(float))
X_full = np.column_stack([X_red, la * wcc])


def r2_and_gain(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    r_f = lm.fit(A, b)["r2"]
    r_r = lm.fit(A[:, :6], b)["r2"]
    return np.array([r_f, r_f - r_r])


boot_r2 = rs.bootstrap(X_full, y_cc, 1000, R(0), method="pairs", statistic=r2_and_gain)
jk_r2 = rs.jackknife(X_full, y_cc, statistic=r2_and_gain)
ci_p_r2 = rs.percentile_ci(boot_r2["coef"])
ci_bca_r2 = rs.bca_ci(boot_r2["coef"], boot_r2["estimate"], jk_r2)
f_nested = lm.nested_f(lm.fit(X_red, y_cc), lm.fit(X_full, y_cc))

rows_ex1 = [
    ("Full interaction R^2", boot_r2["estimate"][0], boot_r2["se"][0], ci_p_r2[0, 0], ci_p_r2[0, 1], ci_bca_r2[0, 0], ci_bca_r2[0, 1]),
    ("Interaction gain Delta R^2", boot_r2["estimate"][1], boot_r2["se"][1], ci_p_r2[1, 0], ci_p_r2[1, 1], ci_bca_r2[1, 0], ci_bca_r2[1, 1]),
]
table(rows_ex1, ["Functional (B = 1000)", "Estimate", "Boot SE", "Perc. lo", "Perc. hi", "BCa lo", "BCa hi"], fmt="%.4f")
print(f"\nNested F test for log(age) * (w/c - 0.5): F = {f_nested['F']:.2f} on ({f_nested['df1']}, {f_nested['df2']}) df, p = {f_nested['p']:.3e}")

assert ci_p_r2[1, 0] > 0.015 and ci_bca_r2[1, 0] > 0.012, "95% bootstrap intervals for Delta R^2 must exclude zero by a wide margin"
assert f_nested["F"] > 100.0, "Interaction F statistic must strongly confirm the bootstrap Delta R^2 gain"

# %% [markdown]
# **Interpretation:** Adding the physical curing-rate interaction `log(age) * (w/c - 0.5)` lifts $R^2$ by $\Delta R^2 = 0.0305$ (bootstrap $\text{SE} = 0.0038$, percentile $95\%$ CI $[0.0227, 0.0374]$, BCa $95\%$ CI $[0.0239, 0.0389]$ ). Notice how BCa adjusts the percentile endpoints slightly upward to account for finite-sample median bias and skewness while excluding zero by nearly eight standard errors, in full agreement with the nested $F$ statistic ( $F = 286.23$ ).

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Across $150$ simulated Gaussian linear datasets of size $n = 15$ with true $\sigma^{\ast} = 2.0$, compare empirical $95\%$ interval coverage for $\sigma$ using pairs-bootstrap percentile intervals ( $B = 350$ ), pairs-bootstrap BCa intervals, and the exact normal-theory pivot $\left[\hat{\sigma}\sqrt{(n-p)/\chi_{n-p, 0.975}^2}, \hat{\sigma}\sqrt{(n-p)/\chi_{n-p, 0.025}^2}\right]$ (`sf.chi2_ppf`). Explain why nonparametric row resampling undercovers scale parameters at $n = 15$.

# %%
M_s2 = 150
n_small = 15
df_small = n_small - 2
sigma_true = 2.0
q_chi_lo = float(sf.chi2_ppf(0.025, df_small))
q_chi_hi = float(sf.chi2_ppf(0.975, df_small))

cov_perc_s = 0
cov_bca_s = 0
cov_exact_s = 0
def fast_sigma(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    c = lm.solve_ls(A, b)["coef"]
    r = b - A @ c
    return np.array([math.sqrt(float(r @ r) / (len(b) - A.shape[1]))])


stat_sigma = fast_sigma

for k in range(M_s2):
    gk = R(k)
    xk = gk.normal(size=n_small)
    yk = 1.0 + xk + sigma_true * gk.normal(size=n_small)
    Xk = lm.design(xk)

    s_hat = float(lm.fit(Xk, yk)["sigma"])
    ci_chi = (s_hat * math.sqrt(df_small / q_chi_hi), s_hat * math.sqrt(df_small / q_chi_lo))
    cov_exact_s += int(ci_chi[0] <= sigma_true <= ci_chi[1])

    bt = rs.bootstrap(Xk, yk, 350, R(2000 + k), method="pairs", statistic=stat_sigma)
    jk = rs.jackknife(Xk, yk, statistic=stat_sigma)
    pc = rs.percentile_ci(bt["coef"])[0]
    bc = rs.bca_ci(bt["coef"], bt["estimate"], jk)[0]
    cov_perc_s += int(pc[0] <= sigma_true <= pc[1])
    cov_bca_s += int(bc[0] <= sigma_true <= bc[1])

rows_ex2 = [
    ("Pairs bootstrap percentile", cov_perc_s / M_s2),
    ("Pairs bootstrap BCa", cov_bca_s / M_s2),
    ("Exact normal-theory chi-square", cov_exact_s / M_s2),
]
table(rows_ex2, ["95% interval for sigma (n = 15, 150 trials)", "Empirical coverage"], fmt="%.3f")

assert cov_exact_s / M_s2 > 0.90, "Exact chi-square interval must achieve near-nominal 0.95 coverage"
assert cov_perc_s / M_s2 < 0.88, "Small-sample n=15 pairs bootstrap for sigma is expected to undercover"

# %% [markdown]
# **Interpretation:** At $n = 15$ ( $n - p = 13$ ), a pairs-bootstrap resample draws only $1 - (1 - 1/15)^{15} \approx 64.5\%$ distinct rows on average, duplicating roughly five observations per resample and systematically shrinking residual dispersion $\hat{\sigma}^{\ast}$ downward relative to $\hat{\sigma}$, while kurtosis uncertainty of the empirical error distribution remains large. Consequently, both percentile ( $0.787$ ) and BCa ( $0.833$ ) intervals undercover noticeably below $0.95$, whereas the exact $\chi_{13}^2$ pivot achieves $0.947$. Nonparametric resampling is not a magic substitute for exact small-sample pivots when $n \le 20$ on second-moment scale parameters.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a pure-NumPy Rademacher wild bootstrap function ( $B = 250$ ) and evaluate its slope standard error alongside `er.hc(..., "HC3")["se"][1]` and classical OLS `se[1]` across $80$ independent heteroscedastic datasets (`models.heteroscedastic(60, R(k))`). Verify their dataset-by-dataset correlation and plot wild bootstrap SE against HC3 SE.

# %%
def wild_slope_se_np(X: np.ndarray, y: np.ndarray, n_boot: int, rng) -> float:
    """Slope SE via Rademacher wild bootstrap on leverage-rescaled residuals."""
    r0 = lm.fit(X, y)
    e_tilde = r0["resid"] / np.sqrt(np.maximum(1.0 - r0["hat"], 1e-15))
    n = len(y)
    slopes = np.empty(n_boot)
    for b in range(n_boot):
        v = rng.choice([-1.0, 1.0], n)
        slopes[b] = lm.solve_ls(X, r0["fitted"] + e_tilde * v)["coef"][1]
    return float(np.std(slopes, ddof=1))


se_triplets = []
for k in range(80):
    dk = models.heteroscedastic(60, R(k))
    Xk = lm.design(dk["x"])
    rk = lm.fit(Xk, dk["y"])
    w_se = wild_slope_se_np(Xk, dk["y"], 250, R(8000 + k))
    hc3_se = float(er.hc(rk, "HC3")["se"][1])
    ols_se = float(rk["se"][1])
    se_triplets.append((w_se, hc3_se, ols_se))

se_mat = np.array(se_triplets)
corr_wild_hc3 = float(np.corrcoef(se_mat[:, 0], se_mat[:, 1])[0, 1])

rows_ex3 = [
    ("Rademacher wild bootstrap (B = 250)", float(se_mat[:, 0].mean()), float(se_mat[:, 0].std(ddof=1))),
    ("Analytical HC3 sandwich", float(se_mat[:, 1].mean()), float(se_mat[:, 1].std(ddof=1))),
    ("Classical homoscedastic OLS", float(se_mat[:, 2].mean()), float(se_mat[:, 2].std(ddof=1))),
]
table(rows_ex3, ["Standard-error estimator (80 datasets, n = 60)", "Mean slope SE", "SD across datasets"], fmt="%.4f")
print(f"\nDataset-by-dataset correlation(wild SE, HC3 SE) = {corr_wild_hc3:.4f}")

assert corr_wild_hc3 > 0.94, f"Expected strong dataset-by-dataset correlation (> 0.94) between wild SE and HC3 SE, got {corr_wild_hc3:.4f}"
assert float(se_mat[:, 0].mean()) > 1.15 * float(se_mat[:, 2].mean()), "Wild and HC3 SEs must correct downward bias of homoscedastic OLS SE"

# %%
# Publication figure: Concrete Delta R^2 bootstrap distribution (Ex 1) and Wild SE vs HC3 SE parity (Ex 3)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

dr2_draws = boot_r2["coef"][:, 1]
ax1.hist(dr2_draws, bins=28, density=True, color=COLORS["ice"], edgecolor=COLORS["cobalt"], linewidth=0.6, label="Pairs boot ($B=1000$)")
ax1.axvline(0.0, ls=":", color="#444444", lw=1.1, label=r"Null $\Delta R^2 = 0$")
ax1.axvline(boot_r2["estimate"][1], color="#111111", lw=1.5, label=rf"$\widehat{{\Delta R^2}} = {boot_r2['estimate'][1]:.4f}$")
ax1.axvline(ci_bca_r2[1, 0], ls="-.", color=COLORS["crimson"], lw=1.3, label="BCa 95% CI")
ax1.axvline(ci_bca_r2[1, 1], ls="-.", color=COLORS["crimson"], lw=1.3)
ax1.set_xlabel(r"Interaction gain $\Delta R^2$ (-)")
ax1.set_ylabel("Bootstrap density (-)")
ax1.set_xlim(-0.002, 0.056)
ax1.legend(loc="upper left", fontsize=7.2)
panel_label(ax1, "(a)", x=0.86, y=0.95)

lo_hi = [0.16, 0.50]
ax2.plot(lo_hi, lo_hi, "--", color="#555555", lw=1.0, label="1:1 parity")
ax2.scatter(se_mat[:, 1], se_mat[:, 0], s=22, color=COLORS["cobalt"], alpha=0.85, label="Wild vs. HC3", zorder=3)
ax2.scatter(se_mat[:, 1], se_mat[:, 2], s=18, marker="^", color=COLORS["coral"], alpha=0.75, label="OLS SE vs. HC3", zorder=2)
ax2.set_xlabel("Analytical HC3 slope SE (-)")
ax2.set_ylabel("Estimated slope SE (-)")
ax2.set_xlim(lo_hi)
ax2.set_ylim(lo_hi)
ax2.legend(loc="upper left", fontsize=7.5)
panel_label(ax2, "(b)", x=0.86, y=0.16)

show_figure(fig, "sol12_delta_r2_and_wild_vs_hc3")

# %% [markdown]
# **Interpretation:** In Figure 1(a), the entire bootstrap distribution of $\Delta R^2$ sits well to the right of the vertical dotted null line at $\Delta R^2 = 0$. In Figure 1(b), the cobalt circles (`Wild SE` vs. `HC3 SE`, $r \approx 0.97$ ) align tightly along the 1:1 parity diagonal — with HC3 slightly larger by the extra $(1 - h_{ii})^{-1/2}$ factor between $(1 - h_{ii})^{-2}$ in HC3 and $(1 - h_{ii})^{-1}$ in `_rescaled_residuals` — whereas homoscedastic `OLS SE` (coral triangles) systematically underestimates slope uncertainty by $\approx 25\%$.
