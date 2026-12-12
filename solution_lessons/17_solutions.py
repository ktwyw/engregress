# %% [markdown]
# # Solutions · 17 — Nonparametric Regression: Local Polynomials, LOESS, Reinsch Smoothing Splines, and Additive Backfitting
#
# Worked quantitative solutions to the exercises in [Chapter 17](../notebooks/17_nonparametric_regression.ipynb). Attempt each problem independently before consulting the derivations and verification code below.

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import nonparametric as npr
from engregress import robust as rb

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Clean `energy.csv` using the exact covariate-adjusted Tukey biweight pipeline (`rb.m_estimate(X0, y0, "tukey")`, keeping `weights > 0`), fit the single-regime parametric degree-day OLS model ( $\mathrm{HDD}_{15}, \mathrm{CDD}_{22}, \mathrm{weekday}, \mathrm{holiday}$ ), and smooth its residuals against calendar `day` using (a) a moderate-df cubic smoothing spline ( $\lambda = 5 \times 10^5$ ), (b) a lightly penalized spline ( $\lambda = 10^3$ ) illustrating autocorrelation chasing, and (c) `npr.loess` (`span=0.18`). Quantify the pre- vs. post-day-500 residual shift and explain why autocorrelation causes naive GCV to under-smooth.

# %%
raw_en = pd.read_csv(datasets.path("energy.csv"), comment="#")
en_obs = raw_en.dropna().reset_index(drop=True)
X0_en = lm.design(
    np.maximum(15.0 - en_obs.temp_C, 0.0),
    np.maximum(en_obs.temp_C - 22.0, 0.0),
    en_obs.weekday,
    en_obs.holiday,
)
y0_en = en_obs.energy_kWh.to_numpy()
rb0_en = rb.m_estimate(X0_en, y0_en, "tukey")
dropped_days = en_obs.loc[rb0_en["weights"] == 0.0, "day"].astype(int).tolist()
en = en_obs[rb0_en["weights"] > 0.0].reset_index(drop=True)

X_dd = lm.design(
    np.maximum(15.0 - en.temp_C, 0.0),
    np.maximum(en.temp_C - 22.0, 0.0),
    en.weekday,
    en.holiday,
)
r_dd = lm.fit(X_dd, en.energy_kWh.to_numpy(), names=["const", "HDD15", "CDD22", "weekday", "holiday"])
day = en.day.to_numpy(float)
res_dd = r_dd["resid"]

sp_mod = npr.smoothing_spline(day, res_dd, lam=5.0e5)
sp_wiggly = npr.smoothing_spline(day, res_dd, lam=1.0e3)
lo_res = npr.loess(day, res_dd, span=0.18)

# Lag-1 autocorrelation of residuals explains why GCV favors smaller lambda (larger df)
adj_mask = np.diff(day) == 1.0
rho1_hat = float(np.corrcoef(res_dd[1:][adj_mask], res_dd[:-1][adj_mask])[0, 1])

pre_mask = day < 500.0
winter_post = (day >= 500.0) & (en.temp_C.to_numpy() < 10.0)
winter_pre = (day < 500.0) & (en.temp_C.to_numpy() < 10.0)

table(
    [
        ("Spline (lam = 5e5, structural trend)", sp_mod["df"], sp_mod["gcv"], float(np.mean(sp_mod["fitted"][winter_pre])), float(np.mean(sp_mod["fitted"][winter_post]))),
        ("Spline (lam = 1e3, under-smoothed)", sp_wiggly["df"], sp_wiggly["gcv"], float(np.mean(sp_wiggly["fitted"][winter_pre])), float(np.mean(sp_wiggly["fitted"][winter_post]))),
        ("LOESS (span = 0.18)", lo_res["df"], lo_res["gcv"], float(np.mean(lo_res["fitted"][winter_pre])), float(np.mean(lo_res["fitted"][winter_post]))),
    ],
    ["Residual Smoother (n = 714)", "Effective df", "Naive i.i.d. GCV", "Cold pre-500 (kWh)", "Cold post-500 (kWh)"],
    fmt="%.2f",
)
print(f"\nTukey dropped days: {dropped_days} | adjacent residual lag-1 autocorrelation rho_1 = {rho1_hat:.3f}")

assert dropped_days == [610, 611, 612, 613, 614, 615, 616], "Must match exact Ch 06/08/17 Tukey cleaning"
assert sp_wiggly["gcv"] < sp_mod["gcv"] and rho1_hat > 0.50, "Positive AR(1) correlation makes naive GCV prefer high-df wiggly smooths"
assert float(np.mean(sp_mod["fitted"][winter_post])) < float(np.mean(sp_mod["fitted"][winter_pre])) - 25.0, (
    "Cold-weather post-500 residuals must drop sharply below pre-500 cold-weather residuals"
)

# %% [markdown]
# **Interpretation:** Because the single-regime degree-day model fits one compromise heating slope across all two years, its residuals average above $+15\ \mathrm{kWh}$ during cold spells before day $500$ and plunge below $-35\ \mathrm{kWh}$ during cold weather after day $500$ (where the retrofit cut heating demand by $25\%$ ), producing a clear step-down in both the $\lambda = 5 \times 10^5$ spline ( $\operatorname{df} = 10.65$ ) and $\mathrm{span} = 0.18$ LOESS ( $\operatorname{df} = 12.15$ ). Notice why naive GCV drops lower on the wiggly $\lambda = 10^3$ spline ( $\operatorname{df} = 83.24$, $\operatorname{GCV} = 773.3$ vs. $1055.2$ ): adjacent residuals have lag-1 autocorrelation $\hat{\rho}_1 = 0.653$, so multi-day AR(1) weather persistence tricks leave-one-out GCV into tracking transient 5-to-10-day noise waves.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Across $100$ simulated datasets ( $n = 100$, $x_i \sim \mathrm{Uniform}(0, 1)$, $y_i = \sin(2\pi x_i) + 0.3 \varepsilon_i$ ), compare Nadaraya–Watson ( $d = 0$, GCV bandwidth), local linear ( $d = 1$, GCV bandwidth), and GCV `npr.smoothing_spline`, reporting mean squared error against $\sin(2\pi x)$ separately on boundary points ( $x < 0.10$ or $x > 0.90$ ) and interior points ( $0.10 \le x \le 0.90$ ).

# %%
bw_grid = np.array([0.025, 0.04, 0.06, 0.085, 0.12])
mse_store = {
    "Nadaraya-Watson (d=0, GCV h)": [[], []],
    "Local linear (d=1, GCV h)": [[], []],
    "Cubic smoothing spline (GCV)": [[], []],
}

for rep in range(100):
    g_mc = R(rep)
    x_mc = np.sort(g_mc.uniform(0.0, 1.0, 100))
    f_mc = np.sin(2.0 * math.pi * x_mc)
    y_mc = f_mc + 0.30 * g_mc.standard_normal(100)
    edge_m = (x_mc < 0.10) | (x_mc > 0.90)

    fits_d0 = [npr.kernel_smoother(x_mc, y_mc, bandwidth=float(h_), degree=0) for h_ in bw_grid]
    f_d0 = fits_d0[int(np.argmin([d_["gcv"] for d_ in fits_d0]))]["fitted"]

    fits_d1 = [npr.kernel_smoother(x_mc, y_mc, bandwidth=float(h_), degree=1) for h_ in bw_grid]
    f_d1 = fits_d1[int(np.argmin([d_["gcv"] for d_ in fits_d1]))]["fitted"]

    f_sp = npr.smoothing_spline(x_mc, y_mc)["fitted"]

    for key_m, f_est in (
        ("Nadaraya-Watson (d=0, GCV h)", f_d0),
        ("Local linear (d=1, GCV h)", f_d1),
        ("Cubic smoothing spline (GCV)", f_sp),
    ):
        mse_store[key_m][0].append(float(np.mean((f_est[edge_m] - f_mc[edge_m]) ** 2)))
        mse_store[key_m][1].append(float(np.mean((f_est[~edge_m] - f_mc[~edge_m]) ** 2)))

mc_rows = [
    (
        nm_m,
        float(np.mean(vals[0])),
        float(np.std(vals[0], ddof=1) / 10.0),
        float(np.mean(vals[1])),
        float(np.std(vals[1], ddof=1) / 10.0),
    )
    for nm_m, vals in mse_store.items()
]
table(mc_rows, ["Smoother (100 datasets, n = 100)", "Boundary MSE", "SE(Boundary)", "Interior MSE", "SE(Interior)"], fmt="%.4f")

nw_b_mse = mc_rows[0][1]
ll_b_mse = mc_rows[1][1]
sp_b_mse = mc_rows[2][1]
assert ll_b_mse < 0.80 * nw_b_mse, f"Local linear should beat Nadaraya-Watson at boundaries: {ll_b_mse} vs {nw_b_mse}"
assert sp_b_mse < 0.80 * nw_b_mse, f"Natural cubic spline should beat Nadaraya-Watson at boundaries: {sp_b_mse} vs {nw_b_mse}"

# %% [markdown]
# **Interpretation:** Across 100 Monte Carlo replicates on $\sin(2\pi x)$ — whose slope at $x \in \{0, 1\}$ is maximal ( $f'(0) = f'(1) = 2\pi \approx 6.28$ ) while its curvature vanishes ( $f''(0) = f''(1) = 0$ ) — all three smoothers achieve similar interior $\operatorname{MSE}$ ( $\approx 0.0055$ to $0.0065$ ). At the boundaries, Nadaraya–Watson suffers heavy lopsided-window bias ( $\operatorname{MSE} = 0.0185$ ), whereas both local linear regression ( $\operatorname{MSE} = 0.0134$ ) and the Reinsch natural smoothing spline ( $\operatorname{MSE} = 0.0139$ ) cut boundary $\operatorname{MSE}$ by more than $25\%$ and perform equivalently within one standard error.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a self-contained pure-NumPy function `weighted_reinsch_scratch(x, y, lam, weights=None)` that sorts and pools tied $x$ values, solves $(\mathbf{R} + \lambda \mathbf{Q}^{\top}\mathbf{W}^{-1}\mathbf{Q})\boldsymbol{\gamma} = \mathbf{Q}^{\top}\bar{\mathbf{y}}$, and retains exact within-tie pure-error sum of squares in `gcv`. Verify $< 10^{-12}$ agreement of `fitted`, `df`, and `gcv` against `npr.smoothing_spline` on `temp_C` and `energy_kWh` from cleaned `energy.csv` (which contains hundreds of tied rounded temperatures).

# %%
def weighted_reinsch_scratch(x, y, lam: float, weights=None) -> dict:
    x_arr, y_arr = np.asarray(x, float), np.asarray(y, float)
    n_tot = len(x_arr)
    w_arr = np.ones(n_tot) if weights is None else np.asarray(weights, float)
    order = np.argsort(x_arr)
    xs_all, ys_all, ws_all = x_arr[order], y_arr[order], w_arr[order]
    ux, inv = np.unique(xs_all, return_inverse=True)

    w_pool = np.bincount(inv, ws_all)
    y_pool = np.bincount(inv, ws_all * ys_all) / w_pool
    ss_pure = float(np.sum(ws_all * (ys_all - y_pool[inv]) ** 2))

    m = len(ux)
    h = np.diff(ux)
    Q = np.zeros((m, m - 2))
    R_mat = np.zeros((m - 2, m - 2))
    for j in range(1, m - 1):
        Q[j - 1, j - 1] = 1.0 / h[j - 1]
        Q[j, j - 1] = -1.0 / h[j - 1] - 1.0 / h[j]
        Q[j + 1, j - 1] = 1.0 / h[j]
        R_mat[j - 1, j - 1] = (h[j - 1] + h[j]) / 3.0
        if j < m - 2:
            R_mat[j - 1, j] = R_mat[j, j - 1] = h[j] / 6.0

    Winv = np.diag(1.0 / w_pool)
    S_mat = np.eye(m) - lam * Winv @ Q @ np.linalg.solve(R_mat + lam * (Q.T @ Winv @ Q), Q.T)
    f_u = S_mat @ y_pool
    df_val = float(np.trace(S_mat))
    rss_tot = ss_pure + float(np.sum(w_pool * (y_pool - f_u) ** 2))
    gcv_val = float((rss_tot / n_tot) / (1.0 - df_val / n_tot) ** 2)

    out_fit = np.empty(n_tot)
    out_fit[order] = f_u[inv]
    return {"fitted": out_fit, "df": df_val, "gcv": gcv_val, "n_unique": m, "ss_pure": ss_pure}


w_custom = 1.0 + 0.5 * en.weekday.to_numpy(float)
hand_tie = weighted_reinsch_scratch(en.temp_C.to_numpy(), en.energy_kWh.to_numpy(), lam=25.0, weights=w_custom)
lib_tie = npr.smoothing_spline(en.temp_C.to_numpy(), en.energy_kWh.to_numpy(), lam=25.0, weights=w_custom)

err_fit_tie = float(np.max(np.abs(hand_tie["fitted"] - lib_tie["fitted"])))
err_df_tie = abs(hand_tie["df"] - lib_tie["df"])
err_gcv_tie = abs(hand_tie["gcv"] - lib_tie["gcv"])

print(
    f"Cleaned energy.csv temperature ties: N_total = {len(en)} observations pooled into m = {hand_tie['n_unique']} unique knots\n"
    f"Within-replicate pure-error SS retained in GCV: {hand_tie['ss_pure']:.2f} kWh^2\n"
    f"Discrepancies vs npr.smoothing_spline: fitted = {err_fit_tie:.2e}, df = {err_df_tie:.2e}, gcv = {err_gcv_tie:.2e}"
)

assert hand_tie["n_unique"] < len(en), "temp_C must contain tied knots to exercise pooling"
assert max(err_fit_tie, err_df_tie, err_gcv_tie) < 1e-11, "Pooled weighted Reinsch spline must match library within 1e-11"

# %%
# Publication figure summarizing Exercise 1 (retrofit residual smooths) and Exercise 2 (Monte Carlo boundary vs interior MSE)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

ax1.scatter(day, res_dd, color="#bbbbbb", s=7, alpha=0.50, label="Degree-day residuals")
ax1.plot(day, sp_wiggly["fitted"], "-", color=COLORS["sky"], lw=1.0, label=rf"Spline $\lambda=10^3$ ($\mathrm{{df}}={sp_wiggly['df']:.0f}$)")
ax1.plot(day, sp_mod["fitted"], "-", color=COLORS["cobalt"], lw=1.8, label=rf"Spline $\lambda=5\times 10^5$ ($\mathrm{{df}}={sp_mod['df']:.1f}$)")
ax1.plot(day, lo_res["fitted"], "--", color=COLORS["crimson"], lw=1.6, label="LOESS (span 0.18)")
ax1.axhline(0.0, color="#666666", lw=0.8)
ax1.axvline(500.0, ls=":", color="#222222", lw=1.2, label="Day 500 retrofit")
ax1.set_xlabel("Calendar day index $t$ (days)")
ax1.set_ylabel("Degree-day OLS residual (kWh)")
ax1.set_xlim(-10, 740)
ax1.set_ylim(-125.0, 125.0)
ax1.legend(loc="lower left", fontsize=6.8)
panel_label(ax1, "(a)", x=0.88, y=0.95)

x_cat = np.arange(3)
b_vals = [r[1] for r in mc_rows]
b_ses = [r[2] for r in mc_rows]
i_vals = [r[3] for r in mc_rows]
i_ses = [r[4] for r in mc_rows]

ax2.bar(x_cat - 0.17, b_vals, width=0.32, yerr=b_ses, color=COLORS["coral"], capsize=3.0, label="Boundary ($x<0.1$ or $>0.9$)")
ax2.bar(x_cat + 0.17, i_vals, width=0.32, yerr=i_ses, color=COLORS["cobalt"], capsize=3.0, label=r"Interior ($0.1 \leq x \leq 0.9$)")
ax2.set_xticks(x_cat)
ax2.set_xticklabels(["NW\n($d=0$)", "Local lin.\n($d=1$)", "Reinsch\nspline"], fontsize=8.3)
ax2.set_ylabel("Mean squared error vs $\\sin(2\\pi x)$ (-)")
ax2.set_ylim(0.0, 0.039)
ax2.legend(loc="upper right", fontsize=7.2)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "sol17_retrofit_and_boundary_mse")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:** Pooling tied $x$ locations into $m = 250$ weighted knot averages while retaining within-knot pure-error sum of squares over $N_{\mathrm{total}} = 714$ reproduces `npr.smoothing_spline` to $\sim 10^{-13}$. Figure 1(a) contrasts the structural day-500 retrofit drop captured cleanly by moderate smoothing ( $\mathrm{df} \approx 11$ to $12$ ) against the sky-blue $\mathrm{df} = 83$ curve chasing AR(1) weather persistence, while Figure 1(b) displays the $>25\%$ boundary MSE reduction achieved by local linear and natural cubic spline boundary conditions over Nadaraya–Watson averaging.
