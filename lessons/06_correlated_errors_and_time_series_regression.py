# %% [markdown]
# # 06 · Correlated Errors and Time-Series Regression
#
# Measurements recorded sequentially across time rarely fail independently from step to step. In building energy monitoring, chemical reactor telemetry, and environmental sensing, unmodeled disturbances — multi-day weather fronts, thermal mass storage, occupancy drift, and control-valve hysteresis — persist across consecutive timestamps. Positive serial correlation leaves ordinary least squares unbiased when predictors are exogenous, yet invalidates classical standard errors and forfeits efficiency. This chapter screens time-series telemetry faults using covariate-adjusted robust regression, diagnoses serial correlation via Durbin–Watson, Breusch–Godfrey, and the residual ACF, repairs OLS inference with Newey–West HAC covariances (`er.hac`), and performs gap-aware AR(1) estimation via Cochrane–Orcutt, Prais–Winsten, and exact Cholesky GLS (`er.cochrane_orcutt`, `er.gls`).
#
# **Course:** *Regression Analysis from Scratch in Python* — Part II: Assumptions, Structure, and Selection
# **Prerequisites:** Chapter 05 (Non-Spherical Covariance and Whitening) and Chapter 04 (Specification Tests).
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Screen** telemetry faults in seasonal engineering records using covariate-adjusted Tukey biweight M-estimation (`robust.m_estimate`) while preserving irregular timestamp indices across sensor outages.
# 2. **Detect** serial correlation in regression residuals using the Durbin–Watson statistic (`dg.durbin_watson`), the Breusch–Godfrey Lagrange-multiplier test (`dg.breusch_godfrey`), and the sample autocorrelation function (`er.acf`).
# 3. **Implement** Newey–West Bartlett-kernel HAC covariances and gap-aware AR(1) Cochrane–Orcutt / Cholesky GLS from scratch in NumPy, accounting accurately for multi-day outage gaps $\Delta t > 1$.
# 4. **Explain** from spectral principles why positive AR(1) correlation inflates uncertainty on slowly varying predictors (degree days, structural step shifts) while *tightening* GLS precision on rapidly oscillating predictors (`weekday`).
#
# ### Engineering Context
#
# We analyze two years ( $730$ calendar days) of daily electricity consumption for a university building (`energy.csv`) driven by outdoor temperature $T_t$, weekday occupancy, and academic holidays. Two documented telemetry faults contaminate the raw log: a $9$ day meter outage (`days 300` through `308`, recorded as `NaN`) and a $7$ day cumulative-meter misread (`days 610` through `616`, where daily readings were accidentally doubled). Mid-record, facilities engineers also completed a heating-system retrofit whose date and energy savings must be quantified with honest uncertainty.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# A piecewise-linear **degree-day thermal balance** relates daily electricity use $y_t$ ( $\mathrm{kWh}$ ) on calendar day $t$ to heating degree days $\mathrm{HDD}_t = \max(15 - T_t, 0)$, cooling degree days $\mathrm{CDD}_t = \max(T_t - 22, 0)$, a binary weekday indicator $w_t \in \{0, 1\}$, and a holiday indicator $h_t \in \{0, 1\}$:
#
# $$
# y_t = \beta_0 + \beta_{\mathrm{H}} \mathrm{HDD}_t + \beta_{\mathrm{C}} \mathrm{CDD}_t + \beta_{\mathrm{wk}} w_t + \beta_{\mathrm{hol}} h_t + e_t.
# $$
#
# Because building envelope thermal inertia and unmeasured weather persistence carry over from day to day, the disturbance $e_t$ follows a stationary first-order autoregressive **AR(1)** process in continuous integer calendar time:
#
# $$
# e_t = \rho e_{t - 1} + z_t, \qquad \lvert \rho \rvert < 1, \qquad z_t \stackrel{\mathrm{i.i.d.}}{\sim} (0, \sigma_z^2),
# $$
#
# with marginal variance $\sigma_e^2 = \sigma_z^2 / (1 - \rho^2)$. Across $n$ observed timestamps $t_1 < t_2 < \dots < t_n$ (which may contain missing-data gaps $\Delta t_i = t_i - t_{i-1} > 1$ ), the exact error covariance is $\operatorname{Cov}(\mathbf{e} \mid \mathbf{X}) = \sigma_e^2 \boldsymbol{\Sigma}(\rho)$ where
#
# $$
# \Sigma_{ij}(\rho) = \rho^{\lvert t_i - t_j \rvert}.
# $$
#
# ### Spectral Interaction Between Predictor Frequency and AR(1) Errors
#
# Under general non-spherical covariance $\sigma_e^2 \boldsymbol{\Sigma}$, the true OLS covariance is $\sigma_e^2 (\mathbf{X}^{\top}\mathbf{X})^{-1}(\mathbf{X}^{\top}\boldsymbol{\Sigma}\mathbf{X})(\mathbf{X}^{\top}\mathbf{X})^{-1}$. For a scalar centered predictor $x_t$ with lag $\ell$ sample autocorrelation $r_x(\ell)$, the asymptotic variance inflation of OLS relative to naive $\sigma_e^2 (\mathbf{X}^{\top}\mathbf{X})^{-1}$ is
#
# $$
# \frac{\operatorname{Var}(\hat{\beta}_{\mathrm{OLS}})}{\operatorname{Var}_{\mathrm{naive}}(\hat{\beta}_{\mathrm{OLS}})} \approx 1 + 2\sum_{\ell=1}^{\infty} \rho^{\ell} r_x(\ell).
# $$
#
# Meanwhile, Generalized Least Squares whitens the series via $\mathbf{L}^{-1}\mathbf{y} = \mathbf{L}^{-1}\mathbf{X}\boldsymbol{\beta} + \mathbf{L}^{-1}\mathbf{e}$ using the Cholesky factor $\boldsymbol{\Sigma}(\rho) = \mathbf{L}\mathbf{L}^{\top}$ (for consecutive timestamps $\Delta t_i = 1$, interior rows satisfy the **quasi-difference** $y_{t_i} - \rho y_{t_i - 1}$ while row $1$ is scaled by $\sqrt{1 - \rho^2}$, known as the **Prais–Winsten** transformation). Notice the striking contrast when $\rho > 0$:
#
# - **Low-frequency / persistent predictors ( $r_x(1) > 0$, such as seasonal $\mathrm{HDD}_t$ or a post-retrofit step indicator):** Positive $\rho^{\ell} r_x(\ell)$ terms accumulate, so naive OLS standard errors severely **understate** uncertainty (up to a factor of $\sqrt{(1 + \rho)/(1 - \rho)}$ as $r_x(\ell) \to 1$ ).
# - **High-frequency / oscillating predictors ( $r_x(\ell)$ alternating or transient, such as `weekday` or isolated `holiday` spikes):** In GLS, quasi-differencing $x_t - \rho x_{t-1}$ preserves or amplifies rapid day-to-day transitions while canceling the slowly drifting background error $e_t - \rho e_{t-1} = z_t$ (reducing innovation variance by $1 - \rho^2$ ). Consequently, GLS achieves **smaller** standard errors than naive OLS on high-frequency contrasts.
#
# ### Newey–West HAC Covariance and Autocorrelation Tests
#
# When the parametric time-series order of $e_t$ is unspecified, **Newey and West (1987)** estimate $\mathbf{X}^{\top}\operatorname{Cov}(\mathbf{e})\mathbf{X}$ nonparametrically up to bandwidth $L = \lfloor 4(n/100)^{2/9} \rfloor$ using positive-semidefinite Bartlett triangular weights $w_{\ell} = 1 - \ell / (L + 1)$ on score vectors $\mathbf{u}_i = \hat{e}_i \mathbf{x}_i$:
#
# $$
# \widehat{\operatorname{Cov}}_{\mathrm{HAC}}(\hat{\boldsymbol{\beta}}_{\mathrm{OLS}}) = (\mathbf{X}^{\top}\mathbf{X})^{-1} \left[ \sum_{i=1}^n \mathbf{u}_i \mathbf{u}_i^{\top} + \sum_{\ell=1}^L \left(1 - \frac{\ell}{L + 1}\right)\sum_{i=\ell+1}^n \left(\mathbf{u}_i \mathbf{u}_{i-\ell}^{\top} + \mathbf{u}_{i-\ell}\mathbf{u}_i^{\top}\right) \right] (\mathbf{X}^{\top}\mathbf{X})^{-1}.
# $$
#
# Serial correlation is tested via the **Durbin–Watson** ratio $\mathrm{DW} = \sum_{i=2}^n (\hat{e}_i - \hat{e}_{i-1})^2 / \sum_{i=1}^n \hat{e}_i^2 \approx 2(1 - \hat{\rho}_1)$ and the **Breusch–Godfrey** test $\mathrm{LM} = n R_{\mathrm{aux}}^2 \stackrel{d}{\to} \chi_m^2$ from regressing $\hat{e}_i$ on $[\mathbf{X}, \hat{e}_{i-1}, \dots, \hat{e}_{i-m}]$.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $y_t, T_t$ | Daily building electricity demand and outdoor air temperature | $\mathrm{kWh}$, $^\circ\mathrm{C}$ |
# | $\mathrm{HDD}_t, \mathrm{CDD}_t$ | Heating $\max(15 - T_t, 0)$ and cooling $\max(T_t - 22, 0)$ degree days | $^\circ\mathrm{C}\cdot\mathrm{day}$ |
# | $\rho$ | Lag-1 autoregressive correlation of daily thermal disturbances | Dimensionless, $(-1, 1)$ |
# | $\Delta t_i$ | Calendar timestamp step $t_i - t_{i-1}$ across observed records | $\mathrm{day}$ |
# | $\boldsymbol{\Sigma}(\rho)$ | Gap-aware AR(1) correlation matrix with entries $\rho^{\lvert t_i - t_j \rvert}$ | Dimensionless ( $n \times n$ ) |
# | $L, w_{\ell}$ | Newey–West truncation lag and Bartlett kernel weight $1 - \ell/(L+1)$ | Integer lag, dimensionless |
# | $\mathrm{DW}$ | Durbin–Watson statistic ( $\approx 2$ under white noise, $\to 0$ as $\rho \to 1$ ) | Dimensionless, $[0, 4]$ |

# %%
from engregress import datasets, robust
from engregress import diagnostics as dg
from engregress import errors as er
from engregress import linear as lm

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# First, we clean `energy.csv` properly and contrast covariate-adjusted Tukey screening against a naive rolling-median filter. Why does a raw rolling-median ratio (`energy_kWh / rolling(31).median() > 1.5`) fail on building energy telemetry? Because raw load blends meter errors with legitimate weather and calendar swings: on a bitter winter Monday (`day 140`, $T = -6.8\ ^\circ\mathrm{C}$ ), legitimate heating load spikes above $1.5\times$ the local median (a **false positive**), whereas on a mild doubled Sunday (`day 612`, $T = 18.8\ ^\circ\mathrm{C}$, zero degree days and no weekday load), doubling a low weekend base load stays *below* $1.5\times$ the weekday-dominated 31-day median (a **false negative**). Conditioning first on $(\mathrm{HDD}_t, \mathrm{CDD}_t, w_t, h_t)$ via redescending Tukey biweight M-estimation (`robust.m_estimate(..., "tukey")`) strips out weather and calendar effects so all seven doubled days (`610` through `616`) receive exact weight $0.0$ with zero false positives.
#
# Next, on the $n = 714$ cleaned records with irregular calendar days `times` (spanning the `300..308` outage where $t_{300} - t_{299} = 309 - 299 = 10$ days), we implement from scratch in pure NumPy:
#
# 1. **Newey–West Bartlett HAC covariance** via QR solve.
# 2. **Gap-aware iterated Cochrane–Orcutt**, estimating $\hat{\rho}$ and quasi-differencing strictly over genuinely consecutive pairs $\Delta t_i = 1$ (`712` pairs across `714` observations because both the `299 -> 309` outage jump and the `609 -> 617` doubled-week jump have $\Delta t > 1$ ).

# %%
en_raw = pd.read_csv(datasets.path("energy.csv"), comment="#")
na_days = en_raw.loc[en_raw.energy_kWh.isna(), "day"].astype(int).tolist()

# Contrast naive raw rolling-median screening against covariate-adjusted Tukey biweight screening
raw_ratio = en_raw.energy_kWh / en_raw.energy_kWh.rolling(31, center=True, min_periods=10).median()
naive_flagged = en_raw.loc[raw_ratio > 1.5, "day"].astype(int).tolist()

en_obs = en_raw.dropna().reset_index(drop=True)
X0_screen = lm.design(
    np.maximum(15.0 - en_obs.temp_C, 0.0),
    np.maximum(en_obs.temp_C - 22.0, 0.0),
    en_obs.weekday,
    en_obs.holiday,
)
rb0 = robust.m_estimate(X0_screen, en_obs.energy_kWh.to_numpy(float), "tukey")
doubled_mask = rb0["weights"] == 0.0
tukey_flagged = en_obs.loc[doubled_mask, "day"].astype(int).tolist()

assert na_days == list(range(300, 309)), f"Expected outage days 300..308, got {na_days}"
assert tukey_flagged == list(range(610, 617)), f"Expected exact doubled week 610..616, got {tukey_flagged}"
assert 140 in naive_flagged and 612 not in naive_flagged, "Naive rolling ratio falsely flags day 140 and misses day 612"

d_en = en_obs.loc[~doubled_mask].copy().reset_index(drop=True)
d_en["hdd"] = np.maximum(15.0 - d_en.temp_C.to_numpy(float), 0.0)
d_en["cdd"] = np.maximum(d_en.temp_C.to_numpy(float) - 22.0, 0.0)
times_en = d_en["day"].to_numpy(float)
X_en = lm.design(d_en.hdd, d_en.cdd, d_en.weekday, d_en.holiday)
y_en = d_en.energy_kWh.to_numpy(float)
names_en = ["base", "heating per HDD", "cooling per CDD", "weekday", "holiday"]

# Step 1: Pure-NumPy QR OLS + Newey-West Bartlett HAC
n_en, p_en = X_en.shape
Q_en, R_en = np.linalg.qr(X_en)
b_ols_en = np.linalg.solve(R_en, Q_en.T @ y_en)
e_ols_en = y_en - X_en @ b_ols_en
Rinv_en = np.linalg.solve(R_en, np.eye(p_en))
XtX_inv_en = Rinv_en @ Rinv_en.T

L_bw = int(math.floor(4.0 * ((n_en / 100.0) ** (2.0 / 9.0))))
U_scores = X_en * e_ols_en[:, None]
S_hac = U_scores.T @ U_scores
for lag in range(1, L_bw + 1):
    w_bart = 1.0 - lag / (L_bw + 1.0)
    G_lag = U_scores[lag:].T @ U_scores[:-lag]
    S_hac = S_hac + w_bart * (G_lag + G_lag.T)
se_hac_np = np.sqrt(np.diag(XtX_inv_en @ S_hac @ XtX_inv_en))

# Step 2: Pure-NumPy gap-aware iterated Cochrane-Orcutt
adj_mask = np.isclose(np.diff(times_en), 1.0)
b_co_np = b_ols_en.copy()
rho_np = 0.0
for _ in range(50):
    e_cur = y_en - X_en @ b_co_np
    e_curr, e_prev = e_cur[1:][adj_mask], e_cur[:-1][adj_mask]
    rho_next = float((e_curr @ e_prev) / (e_prev @ e_prev))
    X_qd = X_en[1:][adj_mask] - rho_next * X_en[:-1][adj_mask]
    y_qd = y_en[1:][adj_mask] - rho_next * y_en[:-1][adj_mask]
    Q_qd, R_qd = np.linalg.qr(X_qd)
    b_co_np = np.linalg.solve(R_qd, Q_qd.T @ y_qd)
    if abs(rho_next - rho_np) < 1e-8:
        rho_np = rho_next
        break
    rho_np = rho_next

r_en = lm.fit(X_en, y_en, names_en)
hac_ref = er.hac(r_en)
co_ref = er.cochrane_orcutt(X_en, y_en, names_en, times=times_en)

err_hac = float(np.max(np.abs(se_hac_np - hac_ref["se"])))
err_co_b = float(np.max(np.abs(b_co_np - co_ref["coef"])))
err_co_rho = abs(rho_np - co_ref["rho"])

assert err_hac < 1e-12, f"HAC SE discrepancy: {err_hac}"
assert err_co_b < 1e-12 and err_co_rho < 1e-12, f"Gap-aware CO discrepancy: {err_co_b}, {err_co_rho}"

print(f"Missing outage days (9)       : {na_days[0]}..{na_days[-1]}")
print(f"Naive rolling-ratio flags     : {naive_flagged} (falsely flags day 140, misses Sunday day 612)")
print(f"Covariate-adjusted Tukey flags: {tukey_flagged} (exact 7 doubled days, 0 false positives)")
print(f"Cleaned series: n = {n_en} observations, {int(np.sum(adj_mask))} adjacent lag-1 pairs (2 multi-day gaps)")
print(f"Max |manual HAC SE - er.hac|  = {err_hac:.2e} (bandwidth L = {L_bw})")
print(f"Gap-aware CO rho = {rho_np:.5f} (diff = {err_co_rho:.2e}); max |coef diff| = {err_co_b:.2e}")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Quasi-differencing across missing-data gaps:** After removing the $9$ outage days (`300..308`) and $7$ doubled days (`610..616`), row index $299$ (`day 299`) is followed immediately in the array by `day 309` ( $\Delta t = 10$, correlation $\rho^{10} \approx 0.027$ ), and `day 609` is followed by `day 617` ( $\Delta t = 8$, correlation $\rho^8 \approx 0.056$ ). Calling `er.cochrane_orcutt(X, y)` or `er.ar1_covariance(n, rho)` *without* `times=times` treats a 10-day gap as a 1-day step, corrupting quasi-differences at the gap boundaries. Always pass `times=d["day"].to_numpy()` and `er.ar1_covariance_times(times, rho)`.
# 2. **Searching an unknown change-point date inflates naive significance:** Scanning candidate retrofit days $t_c \in [200, 600]$ to minimize RSS maximizes a $t$ or $F$ statistic over a family of correlated tests. Report the GLS parameter estimate and confidence interval alongside the profile-RSS uncertainty window rather than treating the post-search $p$ value as a pre-specified single-hypothesis test.
# 3. **Covariate conditioning before outlier rejection:** Raw univariate or rolling-window outlier rules should never be applied to strongly seasonal time series before accounting for known physical drivers (`HDD`, `CDD`, occupancy).

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We first diagnose serial correlation on the unsegmented degree-day OLS model using `dg.durbin_watson`, `dg.breusch_godfrey`, and `er.acf`, and compare OLS, Newey–West HAC (`er.hac`), gap-aware Cochrane–Orcutt, gap-aware Prais–Winsten, and exact Cholesky GLS (`er.gls` with `er.ar1_covariance_times`). Next, we scan candidate retrofit days $t_c \in [200, 600]$ for a structural shift in heating sensitivity $\Delta\beta_{\mathrm{H}} \mathbb{I}(t \ge t_c)\mathrm{HDD}_t$ and inspect the resulting GLS retrofit estimates and frequency-dependent standard errors.

# %%
dw_ols = dg.durbin_watson(r_en["resid"])
bg_ols = dg.breusch_godfrey(r_en, lags=3)
pw_ref = er.cochrane_orcutt(X_en, y_en, names_en, prais_winsten=True, times=times_en)
Sigma_ar1 = er.ar1_covariance_times(times_en, co_ref["rho"])
gls_ref = er.gls(X_en, y_en, Sigma_ar1, names=names_en)
dw_gls = dg.durbin_watson(gls_ref["resid_weighted"])

print(f"Baseline OLS Durbin-Watson = {dw_ols:.3f}; Breusch-Godfrey (3 lags) LM = {bg_ols['LM']:.1f}, p = {bg_ols['p']:.2e}")
print(f"Whitened GLS Durbin-Watson = {dw_gls:.3f}; estimated AR(1) rho: CO = {co_ref['rho']:.4f}, PW = {pw_ref['rho']:.4f}\n")

base_rows = [
    (nm, b_o, se_o, se_h, b_c, se_c, b_g, se_g)
    for nm, b_o, se_o, se_h, b_c, se_c, b_g, se_g in zip(
        names_en,
        r_en["coef"],
        r_en["se"],
        hac_ref["se"],
        co_ref["coef"],
        co_ref["se"],
        gls_ref["coef"],
        gls_ref["se"],
    )
]
table(
    base_rows,
    ["Term (pre-retrofit fit)", "OLS b", "OLS SE", f"HAC SE (L={hac_ref['lags']})", "CO b", "CO SE", "GLS b", "GLS SE"],
    fmt="%.3f",
)

# Scan candidate retrofit days t_c in 200..685 (5-day grid) and refit gap-aware GLS at the minimum
cut_grid = list(range(200, 690, 5))
profile_rows = []
for cut in cut_grid:
    after = (times_en >= cut).astype(float)
    X_cut = np.column_stack([X_en, after * d_en.hdd.to_numpy(float)])
    r_cut = lm.fit(X_cut, y_en)
    profile_rows.append((cut, r_cut["rss"], r_cut["coef"][-1]))

best_cut, min_rss_ols, _ = min(profile_rows, key=lambda row: row[1])
after_best = (times_en >= best_cut).astype(float)
X_ret = np.column_stack([X_en, after_best * d_en.hdd.to_numpy(float)])
names_ret = names_en + ["retrofit x HDD"]

r_ret_ols = lm.fit(X_ret, y_en, names_ret)
hac_ret = er.hac(r_ret_ols)
co_ret = er.cochrane_orcutt(X_ret, y_en, names_ret, times=times_en)
gls_ret = er.gls(X_ret, y_en, er.ar1_covariance_times(times_en, co_ret["rho"]), names_ret)

pct_saving = 100.0 * abs(gls_ret["coef"][-1]) / gls_ret["coef"][1]
print(
    f"\nRetrofit scan minimum at day {best_cut} (late-spring zero-HDD plateau spans ~days 490-505); "
    f"post-retrofit AR(1) rho = {co_ret['rho']:.3f}"
)
print(
    f"GLS heating slope drops from {gls_ret['coef'][1]:.2f} to {gls_ret['coef'][1] + gls_ret['coef'][-1]:.2f} kWh/HDD "
    f"(change = {gls_ret['coef'][-1]:.2f} +- {gls_ret['se'][-1]:.2f} kWh/HDD, a {pct_saving:.1f}% reduction)\n"
)

ret_rows = [
    (nm, bo, so, sh, bg, sg, sg / so)
    for nm, bo, so, sh, bg, sg in zip(
        names_ret,
        r_ret_ols["coef"],
        r_ret_ols["se"],
        hac_ret["se"],
        gls_ret["coef"],
        gls_ret["se"],
    )
]
table(
    ret_rows,
    ["Term (with retrofit)", "OLS b", "OLS SE", "HAC SE", "GLS b", "GLS SE", "GLS SE / OLS SE"],
    fmt="%.3f",
)

assert dw_ols < 1.0 and bg_ols["p"] < 1e-40, "Unwhitened OLS residuals must show strong positive AR(1) correlation"
assert 1.80 < dw_gls < 2.20, f"Whitened GLS innovations should have DW near 2.0, got {dw_gls}"
assert 485 <= best_cut <= 510, f"Expected retrofit change point near day 500, got {best_cut}"
assert gls_ret["se"][1] > 1.4 * r_ret_ols["se"][1], "Low-frequency HDD slope must have larger GLS SE than naive OLS SE"
assert gls_ret["se"][-1] > 1.4 * r_ret_ols["se"][-1], "Low-frequency retrofit step must have larger GLS SE than naive OLS SE"
assert gls_ret["se"][3] < 0.85 * r_ret_ols["se"][3], "High-frequency weekday indicator must enjoy smaller GLS SE than OLS SE"

# %%
# Figure 1: (a) Telemetry fault screening on energy.csv; (b) Residual ACF before and after gap-aware GLS whitening
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

ax1.axvspan(300, 308, color=COLORS["ice"], alpha=0.95, label="Outage (300-308)")
ax1.plot(d_en.day, d_en.energy_kWh, "-", color=COLORS["cobalt"], lw=0.75, alpha=0.85, label="Cleaned series (714 d)")
ax1.scatter(
    en_obs.loc[doubled_mask, "day"],
    en_obs.loc[doubled_mask, "energy_kWh"],
    marker="^",
    s=30,
    color=COLORS["crimson"],
    zorder=5,
    label="Tukey doubled (610-616)",
)
day140 = d_en.loc[d_en.day == 140]
ax1.scatter(
    day140.day,
    day140.energy_kWh,
    marker="D",
    s=28,
    color=COLORS["coral"],
    edgecolors="#222222",
    linewidths=0.5,
    zorder=5,
    label="Cold Mon (day 140)",
)
ax1.set_xlabel("Calendar day $t$ (d)")
ax1.set_ylabel("Daily electricity $y_t$ (kWh)")
ax1.set_xlim(-10, 740)
ax1.set_ylim(180, 1180)
ax1.legend(loc="upper left", fontsize=7.2)
panel_label(ax1, "(a)", x=0.88, y=0.95)

lags_20 = np.arange(21)
acf_ols = er.acf(r_ret_ols["resid"], 20)
acf_gls = er.acf(gls_ret["resid_weighted"], 20)
ci_acf = 1.96 / math.sqrt(len(y_en))

ax2.axhspan(-ci_acf, ci_acf, color=COLORS["ice"], alpha=0.90, label=r"$\pm 1.96 / \sqrt{n}$ band")
ax2.axhline(0.0, color="#555555", lw=0.8)
ax2.plot(lags_20 - 0.12, acf_ols, "o-", color=COLORS["coral"], lw=1.4, ms=4.2, label="OLS residuals")
ax2.plot(lags_20 + 0.12, acf_gls, "s--", color=COLORS["cobalt"], lw=1.3, ms=4.0, label="GLS whitened innovations")
ax2.set_xlabel("Lag $k$ (d)")
ax2.set_ylabel("Sample autocorrelation (-)")
ax2.set_xlim(-0.6, 20.6)
ax2.set_ylim(-0.22, 1.08)
ax2.legend(loc="upper right", fontsize=7.6)
panel_label(ax2, "(b)", x=0.88, y=0.56)

show_figure(fig, "ch06_energy_faults_and_acf")

# %%
# Figure 2: (a) Change-point RSS profile across days 200..600; (b) Pre- vs post-retrofit thermal response curve
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

cuts_arr = np.array([row[0] for row in profile_rows], float)
rss_arr = np.array([row[1] for row in profile_rows], float) / 1e5

ax1.plot(cuts_arr, rss_arr, "-", color=COLORS["cobalt"], lw=1.7, label="Profile OLS RSS")
ax1.axvline(best_cut, ls="--", color=COLORS["crimson"], lw=1.2, label=f"Min RSS (day {best_cut})")
ax1.axvspan(488, 506, color=COLORS["peach"], alpha=0.85, label="Spring HDD=0 window")
ax1.set_xlabel(r"Candidate retrofit day $t_c$ (d)")
ax1.set_ylabel(r"Residual sum of squares ($10^5\ \mathrm{kWh}^2$)")
ax1.set_xlim(190, 700)
ax1.set_ylim(7.2, 10.6)
ax1.legend(loc="lower left", fontsize=7.4)
panel_label(ax1, "(a)", x=0.88, y=0.95)

# Adjust daily electricity for weekday and holiday effects to isolate pure temperature response
y_occ_adj = y_en - gls_ret["coef"][3] * d_en.weekday.to_numpy(float) - gls_ret["coef"][4] * d_en.holiday.to_numpy(float)
pre_mask = times_en < best_cut
post_mask = ~pre_mask
temp_grid = np.linspace(-8.0, 30.0, 200)
hdd_g = np.maximum(15.0 - temp_grid, 0.0)
cdd_g = np.maximum(temp_grid - 22.0, 0.0)
mu_pre = gls_ret["coef"][0] + gls_ret["coef"][1] * hdd_g + gls_ret["coef"][2] * cdd_g
mu_post = mu_pre + gls_ret["coef"][-1] * hdd_g

ax2.scatter(d_en.temp_C[pre_mask], y_occ_adj[pre_mask], s=11, color=COLORS["cobalt"], alpha=0.40, edgecolors="none", label="Pre-retrofit days")
ax2.scatter(d_en.temp_C[post_mask], y_occ_adj[post_mask], s=11, color=COLORS["coral"], alpha=0.45, edgecolors="none", label="Post-retrofit days")
ax2.plot(temp_grid, mu_pre, "-", color=COLORS["indigo"], lw=1.8, label=f"Pre GLS ({gls_ret['coef'][1]:.1f} kWh/HDD)")
ax2.plot(temp_grid, mu_post, "--", color=COLORS["crimson"], lw=1.8, label=f"Post GLS ({gls_ret['coef'][1] + gls_ret['coef'][-1]:.1f} kWh/HDD)")
ax2.set_xlabel(r"Mean outdoor temperature $T_t$ ($^\circ\mathrm{C}$)")
ax2.set_ylabel("Occupancy-adjusted load (kWh)")
ax2.set_xlim(-9.0, 31.0)
ax2.set_ylim(230.0, 820.0)
ax2.legend(loc="upper right", fontsize=7.3)
panel_label(ax2, "(b)", x=0.04, y=0.20)

show_figure(fig, "ch06_retrofit_profile_and_fit")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Covariate-adjusted fault screening:** The pale-ice vertical band marks the 9-day outage (`days 300–308`), while the seven crimson triangles (`days 610–616`) mark the doubled cumulative-meter week isolated by Tukey biweight M-estimation — including Sunday `day 612` ( $602.6\text{ kWh}$ ), which sits below the winter heating peaks and escapes raw rolling-median thresholding, whereas the legitimate cold-snap Monday `day 140` (coral diamond, $569.1\text{ kWh}$ surrounded by mild spring days) is preserved.
# - **Figure 1(b) — Geometric AR(1) decay vs. GLS whitening:** Raw OLS residuals (coral circles) exhibit textbook geometric decay $\hat{\rho}_k \approx 0.635^k$ out to lag $8\text{ d}$, whereas the Cholesky-whitened GLS innovations $\mathbf{L}^{-1}\hat{\mathbf{e}}_{\mathrm{GLS}}$ (cobalt squares) remain confined inside the $\pm 1.96/\sqrt{714} = \pm 0.073$ white-noise band at all positive lags ( $\mathrm{DW} = 2.07$ ).
# - **Figure 2(a) & (b) — Retrofit localization and physical savings:** Profile RSS drops steeply into a spring-summer basin starting around `day 490` (the generator's true retrofit occurred on `day 500`, inside the warm May–September season where $T_t \ge 15\ ^\circ\mathrm{C}$ sets $\mathrm{HDD}_t = 0$ on most days, keeping RSS flat across summer until autumn heating resumes past `day 620`). Below the $15\ ^\circ\mathrm{C}$ balance point in Panel `(b)`, the post-retrofit GLS slope flattens from $18.12$ to $13.93\text{ kWh}/(^\circ\mathrm{C}\cdot\mathrm{d})$, confirming a $23.2\%$ reduction in heating sensitivity.
# - **Frequency-dependent standard errors in the retrofit table:** Look closely at the `GLS SE / OLS SE` column (`[1.328, 1.550, 0.641, 0.766, 0.775, 1.583]`). It is **not** true that positive AR(1) autocorrelation inflates every OLS standard error: slowly varying predictors (`base`, seasonal `heating per HDD`, and the `retrofit x HDD` step) suffer $33\%$ to $59\%$ SE inflation (`OLS` was severely overconfident), whereas rapidly switching or transient predictors (`weekday`, `holiday`, and hot-day `cooling per CDD` spikes) have `GLS SE / OLS SE < 0.78` because quasi-differencing cancels multi-day background drift while sharpening day-to-day contrasts.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Clean conditioned on physics, and preserve timestamps:** Screen telemetry outliers after adjusting for physical covariates (`robust.m_estimate(..., "tukey")`), and pass calendar `times` to `er.cochrane_orcutt` and `er.ar1_covariance_times` so missing-data gaps $\Delta t > 1$ are never treated as consecutive days.
# - **Predictor spectrum governs precision under AR(1) noise:** Under $\rho > 0$, naive OLS severely understates standard errors on persistent trends, seasonal waves, and structural breaks, whereas GLS actually improves precision over OLS on high-frequency alternating indicators such as `weekday`.
# - **HAC vs. AR(1) GLS:** Newey–West (`er.hac`) protects asymptotic OLS inference against arbitrary short-memory serial correlation and heteroscedasticity without modeling the error process; Cochrane–Orcutt, Prais–Winsten, and Cholesky GLS exploit the AR(1) structure directly to deliver higher finite-sample efficiency.
#
# ### Self-Check Questions
#
# 1. **Question:** What error occurs if you drop the nine `NaN` outage rows (`days 300..308`) and call `er.ar1_covariance(len(y), rho)` instead of `er.ar1_covariance_times(times, rho)`?
#    **Answer:** `ar1_covariance` indexes rows by array position $0, 1, \dots, n-1$, assigning correlation $\rho^1 \approx 0.64$ between `day 299` and `day 309` instead of the true 10-day decay $\rho^{10} \approx 0.011$, which distorts the Cholesky whitening step right across the outage boundary.
#
# 2. **Question:** How does Prais–Winsten (`prais_winsten=True`) differ from classical Cochrane–Orcutt on a gap-free series of length $n$?
#    **Answer:** Classical Cochrane–Orcutt drops observation $t = 1$ and fits OLS to the $n - 1$ quasi-differences $y_t - \rho y_{t-1}$, whereas Prais–Winsten retains observation $t = 1$ scaled by $\sqrt{1 - \rho^2}$ (and when irregular gaps exist, `engregress` upgrades `prais_winsten=True` to exact $n \times n$ Cholesky GLS via `ar1_covariance_times`), matching full Gaussian GLS without losing degrees of freedom.
#
# 3. **Question:** Why does setting bandwidth $L = 0$ in `er.hac(r, lags=0)` reproduce White's `HC0` standard errors identically?
#    **Answer:** At $L = 0$, the Bartlett lag sum is empty and the middle matrix reduces to $\sum_{i=1}^n \mathbf{u}_i \mathbf{u}_i^{\top} = \mathbf{X}^{\top}\operatorname{diag}(\hat{e}_i^2)\mathbf{X}$, which is White's `HC0` meat matrix.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Lagged response predictor vs. AR(1) error model on `energy.csv`:** On the Tukey-cleaned building energy series (with the day-490 retrofit interaction included), add yesterday's electricity reading $y_{t-1}$ as an extra regressor strictly on rows where `day.diff() == 1`. Compare the short-run heating slope $\hat{\beta}_{\mathrm{H}}$, the autoregressive coefficient $\hat{\phi}$ on $y_{t-1}$, the implied steady-state multiplier $\hat{\beta}_{\mathrm{H}} / (1 - \hat{\phi})$, and the Durbin–Watson statistic against the static OLS and AR(1) GLS fits, explaining when a lagged-dependent-variable model is appropriate and why it alters coefficient meaning.
# 2. **Finite-sample coverage under strong persistence ( $\rho = 0.8$ ):** Simulate $500$ datasets each at $n = 50$ and $n = 500$ from `models.autocorrelated(n, R(k), rho=0.8)` (true slope $\beta_1 = 0.5$ on a slow linear trend $x \in [0, 10]$ ). Compare empirical 95% confidence interval coverage of $\beta_1$ across naive OLS, Newey–West `er.hac`, Cochrane–Orcutt, and Prais–Winsten, explaining why HAC undercovers at $n = 50$ and why estimating $\hat{\rho}$ from OLS residuals remains downward-biased in small samples.
# 3. **Implement it yourself — QR Newey–West HAC across bandwidths:** Write a self-contained function `newey_west_qr(X, y, L)` using `np.linalg.qr` (without `np.linalg.inv`) that computes Bartlett-weighted HAC standard errors for any integer lag $L \ge 0$. Verify agreement to $< 10^{-12}$ against `er.hac(r_ret_ols, lags=L)` for $L \in \{0, 3, 6, 12, 24\}$ and against `er.hc(r_ret_ols, "HC0")` at $L = 0$, and show how low-frequency vs. high-frequency predictor SEs evolve with $L$.
#
# [Worked Solutions](../solutions/06_solutions.ipynb)
