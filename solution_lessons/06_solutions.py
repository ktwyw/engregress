# %% [markdown]
# # Solutions · 06 — Correlated Errors and Time-Series Regression
#
# Worked quantitative solutions to the exercises in [Chapter 06](../notebooks/06_correlated_errors_and_time_series_regression.ipynb). Attempt each problem independently before consulting the derivations and verification code below.

# %%
from engregress import datasets, models, robust
from engregress import diagnostics as dg
from engregress import errors as er
from engregress import linear as lm

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** On the Tukey-cleaned `energy.csv` series (including the post-retrofit heating interaction), add yesterday's electricity reading $y_{t-1}$ as an extra regressor strictly on rows where `day.diff() == 1`. Compare the short-run heating slope $\hat{\beta}_{\mathrm{H}}$, the autoregressive coefficient $\hat{\phi}$ on $y_{t-1}$, the implied steady-state multiplier $\hat{\beta}_{\mathrm{H}} / (1 - \hat{\phi})$, and the Durbin–Watson statistic against the static OLS and gap-aware AR(1) GLS fits, explaining when each formulation is appropriate.

# %%
en_raw = pd.read_csv(datasets.path("energy.csv"), comment="#")
en_obs = en_raw.dropna().reset_index(drop=True)
X0_scr = lm.design(
    np.maximum(15.0 - en_obs.temp_C, 0.0),
    np.maximum(en_obs.temp_C - 22.0, 0.0),
    en_obs.weekday,
    en_obs.holiday,
)
rb0 = robust.m_estimate(X0_scr, en_obs.energy_kWh.to_numpy(float), "tukey")
en_clean = en_obs.loc[rb0["weights"] > 0.0].copy().reset_index(drop=True)

en_clean["hdd"] = np.maximum(15.0 - en_clean.temp_C.to_numpy(float), 0.0)
en_clean["cdd"] = np.maximum(en_clean.temp_C.to_numpy(float) - 22.0, 0.0)
en_clean["ret_hdd"] = (en_clean.day.to_numpy(float) >= 490.0).astype(float) * en_clean["hdd"]

# Restrict lagged-y fit strictly to genuinely consecutive calendar days (day_t - day_{t-1} == 1)
en_clean["y_lag1"] = en_clean.energy_kWh.shift(1)
adj_rows = en_clean.y_lag1.notna() & (en_clean.day.diff() == 1)
sub = en_clean.loc[adj_rows].reset_index(drop=True)

X_static = lm.design(sub.hdd, sub.cdd, sub.weekday, sub.holiday, sub.ret_hdd)
X_lagged = np.column_stack([X_static, sub.y_lag1.to_numpy(float)])
y_sub = sub.energy_kWh.to_numpy(float)
t_sub = sub.day.to_numpy(float)

r_stat_ols = lm.fit(X_static, y_sub)
co_stat = er.cochrane_orcutt(X_static, y_sub, times=t_sub)
r_stat_gls = er.gls(X_static, y_sub, er.ar1_covariance_times(t_sub, co_stat["rho"]))
r_lag_ols = lm.fit(X_lagged, y_sub)

phi_hat = float(r_lag_ols["coef"][-1])
short_run_hdd = float(r_lag_ols["coef"][1])
long_run_hdd = short_run_hdd / (1.0 - phi_hat)

ex1_rows = [
    ("Static OLS (adjacent subset)", r_stat_ols["coef"][1], 0.0, r_stat_ols["coef"][1], dg.durbin_watson(r_stat_ols["resid"])),
    ("Gap-aware AR(1) GLS", r_stat_gls["coef"][1], co_stat["rho"], r_stat_gls["coef"][1], dg.durbin_watson(r_stat_gls["resid_weighted"])),
    ("Lagged-y OLS (ARDL(1,0))", short_run_hdd, phi_hat, long_run_hdd, dg.durbin_watson(r_lag_ols["resid"])),
]
table(ex1_rows, ["Specification", "Direct HDD slope", "rho or phi_lag", "Steady-state HDD", "Durbin-Watson"], fmt="%.3f")

assert len(sub) == 711, f"Expected 711 consecutive lag-1 pairs across 714 clean days (2 gaps + day 0), got {len(sub)}"
assert short_run_hdd < 0.90 * r_stat_gls["coef"][1], "Short-run lagged-y HDD slope must be attenuated relative to static slope"
assert dg.durbin_watson(r_lag_ols["resid"]) > dg.durbin_watson(r_stat_ols["resid"]) + 0.20, (
    "Including y_{t-1} must absorb part of the residual autocorrelation"
)

# %% [markdown]
# **Interpretation:** Examining the $711$ genuinely consecutive day pairs reveals why adding $y_{t-1}$ changes the structural meaning of every slope:
#
# - In `Lagged-y OLS`, $\hat{\beta}_{\mathrm{H}}$ drops from $18.16$ to $16.07\text{ kWh/HDD}$ ( $\hat{\phi} = 0.129$ ), while dividing by $1 - \hat{\phi}$ yields an implied steady-state multiplier of $18.45\text{ kWh/HDD}$ close to the static GLS estimate ( $18.07\text{ kWh/HDD}$ ).
# - Notice, however, that the `Lagged-y OLS` Durbin–Watson statistic rises only partway from $0.735$ to $1.020$ rather than reaching $2.0$ (unlike whitened AR(1) GLS at $\mathrm{DW} = 1.951$ ). Why? Under the true data-generating model $y_t = \mathbf{x}_t^{\top}\boldsymbol{\beta} + e_t$ with $e_t = \rho e_{t-1} + z_t$, algebraically substituting $e_{t-1} = y_{t-1} - \mathbf{x}_{t-1}^{\top}\boldsymbol{\beta}$ gives $y_t = \rho y_{t-1} + \mathbf{x}_t^{\top}\boldsymbol{\beta} - \rho \mathbf{x}_{t-1}^{\top}\boldsymbol{\beta} + z_t$. Adding $y_{t-1}$ *without* the lagged covariates $-\rho \mathbf{x}_{t-1}^{\top}\boldsymbol{\beta}$ omits negatively weighted yesterday's temperature and weekday indicators (notice that a Monday's $y_{t-1}$ is a low Sunday load), biasing $\hat{\phi}$ downward ( $0.129$ vs. $\hat{\rho} = 0.637$ ) and leaving substantial serial correlation in the residuals. For structural physical questions ("how many $\mathrm{kWh}$ does one degree-day cost?"), the AR(1) error model (`er.gls` / `er.cochrane_orcutt`) is both cleaner and unbiased.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Simulate $500$ datasets each at $n = 50$ and $n = 500$ from `models.autocorrelated(n, R(k), rho=0.8)` (true slope $\beta_1 = 0.5$ on a linear trend $x \in [0, 10]$ ). Compare empirical 95% confidence interval coverage of $\beta_1$ across naive OLS, Newey–West `er.hac`, Cochrane–Orcutt, and Prais–Winsten, explaining finite-sample behavior at $n = 50$ versus $n = 500$.

# %%
n_mc_ar = 500
ar_rows = []
cov_by_n = {}
rho_bias_by_n = {}

for n_val in (50, 500):
    c_ols = c_hac = c_co = c_pw = 0
    rho_hats = []
    for rep in range(n_mc_ar):
        d_ar = models.autocorrelated(n_val, R(10_000 * n_val + rep), rho=0.8)
        X_ar = lm.design(d_ar["x"])
        y_ar = d_ar["y"]
        r_o = lm.fit(X_ar, y_ar)
        h_o = er.hac(r_o)
        r_c = er.cochrane_orcutt(X_ar, y_ar)
        r_p = er.cochrane_orcutt(X_ar, y_ar, prais_winsten=True)

        c_ols += int(r_o["ci"][1, 0] <= 0.5 <= r_o["ci"][1, 1])
        c_hac += int(h_o["ci"][1, 0] <= 0.5 <= h_o["ci"][1, 1])
        c_co += int(r_c["ci"][1, 0] <= 0.5 <= r_c["ci"][1, 1])
        c_pw += int(r_p["ci"][1, 0] <= 0.5 <= r_p["ci"][1, 1])
        rho_hats.append(r_p["rho"])

    cov_tuple = (c_ols / n_mc_ar, c_hac / n_mc_ar, c_co / n_mc_ar, c_pw / n_mc_ar)
    cov_by_n[n_val] = cov_tuple
    rho_bias_by_n[n_val] = float(np.mean(rho_hats))
    ar_rows.append((n_val, *cov_tuple, rho_bias_by_n[n_val]))

table(ar_rows, ["n", "OLS cov", "HAC cov", "Cochrane-Orcutt cov", "Prais-Winsten cov", "Mean est. rho"], fmt="%.3f")

assert cov_by_n[50][0] < 0.60 and cov_by_n[500][0] < 0.60, "OLS must severely undercover (~0.50) under rho = 0.8 trend"
assert cov_by_n[50][1] < cov_by_n[500][1], "HAC coverage must improve substantially from n = 50 to n = 500"
assert min(cov_by_n[50][2], cov_by_n[50][3]) > cov_by_n[50][1] + 0.12, (
    "At n = 50, parametric AR(1) CO and PW must substantially outperform default-bandwidth HAC"
)
assert cov_by_n[500][3] > 0.90, f"At n = 500, Prais-Winsten coverage should approach 0.95, got {cov_by_n[500][3]}"
assert rho_bias_by_n[50] < 0.75 < rho_bias_by_n[500], "Estimated rho exhibits classic downward Hurwicz/Marriott-Pope bias at n = 50"

# %% [markdown]
# **Interpretation:** When a pure linear trend $x \in [0, 10]$ ( $r_x(\ell) \approx 1$ ) faces strong AR(1) persistence ( $\rho = 0.8$, theoretical asymptotic SE inflation $\sqrt{(1 + 0.8)/(1 - 0.8)} = 3.0$ ):
#
# - Naive OLS understates the slope SE by roughly a factor of $3$, yielding dismal $44.0\%$ and $52.6\%$ coverage at $n = 50$ and $n = 500$.
# - Newey–West HAC with default plug-in bandwidth $L = \lfloor 4(n/100)^{2/9}\rfloor$ uses only $L = 3$ lags at $n = 50$ (where $0.8^4 = 0.41$ correlation still remains beyond the truncation cutoff, and Bartlett weights downweight lags $1..3$ ), covering just $62.0\%$ at $n = 50$ and climbing to $78.4\%$ at $n = 500$ ( $L = 5$ ).
# - Parametric AR(1) estimation performs far better at both sample sizes: Cochrane–Orcutt and Prais–Winsten reach $83.0\%$ and $81.6\%$ coverage at $n = 50$ (improving over HAC by roughly $20$ percentage points) and converge to $92.2\%$ and $93.0\%$ at $n = 500$. The remaining small-sample shortfall at $n = 50$ reflects classic downward Hurwicz / Marriott–Pope bias in residual-based $\hat{\rho}$ (mean $\hat{\rho} = 0.692$ vs. true $0.800$, compared with $0.790$ at $n = 500$ ).

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a self-contained function `newey_west_qr(X, y, L)` using `np.linalg.qr` (without `np.linalg.inv`) that computes Bartlett-weighted HAC standard errors for any integer lag $L \ge 0$. Verify agreement to $< 10^{-12}$ against `er.hac(r_ret_ols, lags=L)` for $L \in \{0, 3, 6, 12, 24\}$ and against `er.hc(r_ret_ols, "HC0")` at $L = 0$, and show how low-frequency vs. high-frequency predictor SEs evolve with $L$.

# %%
def newey_west_qr(X_mat: np.ndarray, y_vec: np.ndarray, L_lags: int) -> np.ndarray:
    """Pure-NumPy QR Newey-West HAC standard errors with Bartlett kernel weights."""
    _, p_cols = X_mat.shape
    Q_mat, R_mat = np.linalg.qr(X_mat)
    coef = np.linalg.solve(R_mat, Q_mat.T @ y_vec)
    resid = y_vec - X_mat @ coef

    U_mat = X_mat * resid[:, None]
    S_meat = U_mat.T @ U_mat
    for lag in range(1, min(L_lags + 1, len(y_vec))):
        weight = 1.0 - lag / (L_lags + 1.0)
        G_cross = U_mat[lag:].T @ U_mat[:-lag]
        S_meat = S_meat + weight * (G_cross + G_cross.T)

    R_inv = np.linalg.solve(R_mat, np.eye(p_cols))
    B_bread = R_inv @ R_inv.T
    vcov = B_bread @ S_meat @ B_bread
    return np.sqrt(np.maximum(np.diag(vcov), 0.0))


X_full = lm.design(en_clean.hdd, en_clean.cdd, en_clean.weekday, en_clean.holiday, en_clean.ret_hdd)
y_full = en_clean.energy_kWh.to_numpy(float)
r_full_ols = lm.fit(X_full, y_full, ["base", "HDD", "CDD", "weekday", "holiday", "retrofit x HDD"])

lag_list = (0, 3, 6, 12, 24)
bw_rows = []
for L_val in lag_list:
    se_mine = newey_west_qr(X_full, y_full, L_val)
    se_lib = er.hac(r_full_ols, lags=L_val)["se"]
    max_err = float(np.max(np.abs(se_mine - se_lib)))
    assert max_err < 1e-12, f"HAC mismatch at L = {L_val}: {max_err}"
    if L_val == 0:
        err_hc0 = float(np.max(np.abs(se_mine - er.hc(r_full_ols, "HC0")["se"])))
        assert err_hc0 < 1e-12, f"L = 0 HAC must equal HC0, got diff {err_hc0}"
    bw_rows.append((L_val, se_mine[1], se_mine[5], se_mine[3], max_err))

table(bw_rows, ["Bartlett lags L", "SE(HDD) [low-freq]", "SE(retrofit) [step]", "SE(weekday) [high-freq]", "Max diff vs er.hac"], fmt="%.4f")

# %%
# Publication figure: (a) AR(1) Monte Carlo coverage at n = 50 vs 500; (b) HAC SE evolution with Bartlett lag L
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.9)

labels_ar = ["OLS", "HAC", "CO", "PW"]
x_idx = np.arange(len(labels_ar))
ax1.axhline(0.95, ls=":", color="#444444", lw=1.1, label="Nominal 0.95")
ax1.bar(x_idx - 0.17, cov_by_n[50], width=0.32, color=COLORS["coral"], edgecolor="#222222", linewidth=0.5, label="$n = 50$")
ax1.bar(x_idx + 0.17, cov_by_n[500], width=0.32, color=COLORS["cobalt"], edgecolor="#222222", linewidth=0.5, label="$n = 500$")
ax1.set_xticks(x_idx)
ax1.set_xticklabels(labels_ar)
ax1.set_ylabel(r"Empirical 95% CI coverage ($\rho = 0.8$)")
ax1.set_ylim(0.35, 1.02)
ax1.legend(loc="upper left", fontsize=7.8)
panel_label(ax1, "(a)", x=0.88, y=0.95)

L_arr = np.array(lag_list, float)
hdd_ratio = np.array([row[1] / r_full_ols["se"][1] for row in bw_rows])
ret_ratio = np.array([row[2] / r_full_ols["se"][5] for row in bw_rows])
wk_ratio = np.array([row[3] / r_full_ols["se"][3] for row in bw_rows])

ax2.axhline(1.0, ls=":", color="#555555", lw=1.0, label="Naive OLS SE = 1.0")
ax2.plot(L_arr, hdd_ratio, "o-", color=COLORS["crimson"], lw=1.6, ms=4.8, label="HDD slope (seasonal)")
ax2.plot(L_arr, ret_ratio, "D-", color=COLORS["coral"], lw=1.6, ms=4.6, label="Retrofit step")
ax2.plot(L_arr, wk_ratio, "s--", color=COLORS["cobalt"], lw=1.6, ms=4.6, label="Weekday flag (oscillating)")
ax2.set_xlabel("Newey–West Bartlett truncation lag $L$ (d)")
ax2.set_ylabel("Ratio HAC SE / Naive OLS SE (-)")
ax2.set_xlim(-1.0, 25.0)
ax2.set_ylim(0.80, 2.25)
ax2.legend(loc="upper left", fontsize=7.4)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "sol06_ar1_coverage_and_hac_bandwidth")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:**
#
# - `newey_west_qr` matches `er.hac` to machine zero ( $< 10^{-15}$ ) at all bandwidths and reduces identically to `HC0` at $L = 0$.
# - Figure 1(b) makes the spectral contrast unmistakable: as Bartlett lag $L$ increases from $0$ to $24\text{ d}$ to capture multi-day residual persistence, the HAC standard-error multiplier climbs to $1.83\times$ naive OLS for seasonal `HDD` (at $L = 12$ ) and $2.06\times$ for the `retrofit` step (at $L = 24$ ), whereas for the rapidly alternating `weekday` indicator it *falls* gently from $0.99\times$ to $0.88\times$ naive OLS because weekend/weekday transitions exhibit negative autocorrelation across multi-day lags.
