# %% [markdown]
# # Solutions · 11 — Robust and Quantile Regression
#
# Worked quantitative solutions to the exercises in [Chapter 11](../notebooks/11_robust_and_quantile_regression.ipynb). Attempt each problem independently before consulting the verification code and diagnostic plots below.

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import resampling as rs
from engregress import robust as rb

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Generate $n = 60$ clean observations from $y = 1 + 2x + \varepsilon$ on $x \in [0, 10]$ (`R(0)`) and append three high-leverage bad points at $x \in \{30.0, 30.5, 31.0\}$ shifted $-35$ units below the true line. Compare the fitted slopes of OLS, Huber, Tukey biweight, and Theil–Sen, explain why leverage defeats Huber (and when it also defeats Tukey), then flag observations exceeding the leverage threshold $h_{ii} > 2p / n$ and refit OLS on the screened sample.

# %%
g0 = R(0)
x_clean = g0.uniform(0.0, 10.0, 60)
y_clean = 1.0 + 2.0 * x_clean + g0.normal(size=60)

x_lev = np.r_[x_clean, 30.0, 30.5, 31.0]
y_lev = np.r_[y_clean, 1.0 + 2.0 * 30.0 - 35.0, 1.0 + 2.0 * 30.5 - 35.0, 1.0 + 2.0 * 31.0 - 35.0]
X_lev = lm.design(x_lev)

fit_ols_l = lm.fit(X_lev, y_lev)
fit_hub_l = rb.m_estimate(X_lev, y_lev, "huber")
fit_tuk_l = rb.m_estimate(X_lev, y_lev, "tukey")
fit_ts_l = rb.theil_sen(x_lev, y_lev)

hat_vals = fit_ols_l["hat"]
lev_cut = 2.0 * X_lev.shape[1] / len(y_lev)
lev_flag = hat_vals > lev_cut
fit_screened = lm.fit(X_lev[~lev_flag], y_lev[~lev_flag])

rows_ex1 = [
    ("OLS (unscreened)", fit_ols_l["coef"][0], fit_ols_l["coef"][1]),
    ("Huber M-estimator", fit_hub_l["coef"][0], fit_hub_l["coef"][1]),
    ("Tukey biweight", fit_tuk_l["coef"][0], fit_tuk_l["coef"][1]),
    ("Theil-Sen pairwise median", fit_ts_l["intercept"], fit_ts_l["slope"]),
    ("OLS after hat-matrix screen", fit_screened["coef"][0], fit_screened["coef"][1]),
]
table(rows_ex1, ["Estimator (truth b0 = 1, b1 = 2)", "Intercept", "Slope"], fmt="%.4f")
print(f"\nLeverage cutoff 2p/n = {lev_cut:.4f}; flagged indices = {np.flatnonzero(lev_flag).tolist()} with h_ii = {hat_vals[lev_flag].round(3).tolist()}")

assert np.flatnonzero(lev_flag).tolist() == [60, 61, 62], "Hat matrix must isolate the three x ~ 30 leverage points"
assert abs(fit_ols_l["coef"][1] - 2.0) > 0.7, "High-leverage cluster must severely tilt unscreened OLS"
assert abs(fit_hub_l["coef"][1] - 2.0) > 0.3, "Bounded-psi Huber cannot reject high-leverage bad points"
assert abs(fit_screened["coef"][1] - 2.0) < 0.10, "Leverage-screened OLS must recover true slope ~ 2.0"

# %% [markdown]
# **Interpretation:** Because the three points sit three domain-widths out at $x \approx 30$ ( $h_{ii} \approx 0.253\text{–}0.273$, quadruple the $2p/n = 0.0635$ cutoff), they pull OLS down to slope $0.926$ and drag monotone Huber to $1.679$: Huber weights depend only on $\lvert e_i \rvert / s$, and high-leverage points shrink their own residuals by tilting the line toward themselves while continuing to exert unbounded torque $\psi_{\mathrm{H}}(u_i) x_i$. Tukey's biweight ( $1.993$ ) and Theil–Sen ( $1.923$ ) survive this $-35$ shift only because the initial Huber residuals at $x \approx 30$ still exceed $4.685 s$ (and $3 \times 60 = 180$ corrupted pairs represent only $9.2\%$ of all $\binom{63}{2} = 1953$ Theil–Sen pairs). Screening $h_{ii} > 2p/n$ directly diagnoses predictor extremeness and restores OLS to $1.993$.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** On the cleaned `concrete.csv` dataset (removing duplicates, `strength_MPa >= 1000`, and `water_cement <= 0`), fit conditional quantile regressions of `strength_MPa` on $\ln(\text{age})$ and $(\text{w/c} - 0.5)$ at $\tau \in \{0.10, 0.25, 0.50, 0.75, 0.90\}$ alongside OLS. Compare how the water–cement sensitivity $\hat{\beta}_{\mathrm{w/c}}(\tau)$ varies from lower to upper quantiles and explain why structural design codes specify the $\tau = 0.10$ characteristic curve.

# %%
cc_raw = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
cc = cc_raw[(cc_raw["strength_MPa"] < 1000.0) & (cc_raw["water_cement"] > 0.0)]
y_c = cc["strength_MPa"].to_numpy(float)
X_c = lm.design(np.log(cc["age_days"].to_numpy(float)), cc["water_cement"].to_numpy(float) - 0.50)

taus_c = (0.10, 0.25, 0.50, 0.75, 0.90)
q_concrete = {t: rb.quantile(X_c, y_c, t)["coef"] for t in taus_c}
ols_concrete = lm.fit(X_c, y_c)["coef"]

rows_ex2 = [(f"Quantile tau = {t:.2f}", c[0], c[1], c[2]) for t, c in q_concrete.items()]
rows_ex2.append(("OLS (conditional mean)", ols_concrete[0], ols_concrete[1], ols_concrete[2]))
table(rows_ex2, ["Model", "Intercept (MPa)", "Slope log(age)", "Slope (w/c - 0.5)"], fmt="%.3f")

assert q_concrete[0.90][1] > q_concrete[0.10][1], "Upper quantile log(age) slope must exceed lower quantile under multiplicative scatter"
assert abs(q_concrete[0.90][2]) > abs(q_concrete[0.10][2]), "Water-cement penalty magnitude must be steeper at tau = 0.90 than tau = 0.10"

# %% [markdown]
# **Interpretation:** Because concrete strength scatter scales multiplicatively with mean strength (constant coefficient of variation $\approx 6\%$ ), stronger mixes (low `w/c`, mature `age`) exhibit wider absolute MPa dispersion than weak mixes. Consequently, comparing $\tau = 0.10$ against $\tau = 0.90$, the `log(age)` slope rises from $+11.27$ to $+11.52\text{ MPa}$ and the `w/c` slope steepens in magnitude from $-36.03$ to $-41.65\text{ MPa}$. Structural engineers writing characteristic strength specifications must guarantee that $90\%$ (or $95\%$ ) of poured cylinders exceed the rated load; modelling $\tau = 0.10$ directly predicts that lower specification boundary without assuming Gaussian homoscedastic residuals around OLS.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a pure-NumPy function computing all distinct pairwise slopes $(y_j - y_i)/(x_j - x_i)$ via `np.triu_indices` (handling tied $x$ values safely during resampling), verify exact agreement with `rb.theil_sen` on the leverage-contaminated dataset from Exercise 1, and estimate its slope standard error via 600 pairs-bootstrap replicates (`rs.bootstrap`).

# %%
def theil_sen_np(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Pairwise-median Theil-Sen slope and median-residual intercept in pure NumPy."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    i_idx, j_idx = np.triu_indices(len(x), 1)
    dx = x[j_idx] - x[i_idx]
    valid = dx != 0.0
    slope = float(np.median((y[j_idx] - y[i_idx])[valid] / dx[valid]))
    intercept = float(np.median(y - slope * x))
    return intercept, slope


b0_man, b1_man = theil_sen_np(x_lev, y_lev)
ref_ts = rb.theil_sen(x_lev, y_lev)
err_ts = max(abs(b0_man - ref_ts["intercept"]), abs(b1_man - ref_ts["slope"]))

boot_ts = rs.bootstrap(
    x_lev[:, None],
    y_lev,
    600,
    R(3),
    method="pairs",
    statistic=lambda A, b: np.array(theil_sen_np(A[:, 0], b)),
)
ci_ts = rs.percentile_ci(boot_ts["coef"])

print(f"Manual Theil-Sen vs rb.theil_sen max discrepancy: {err_ts:.2e}")
print(f"Theil-Sen slope on leverage-contaminated data: {b1_man:.4f}, pairs-bootstrap SE = {boot_ts['se'][1]:.4f}, 95% CI = [{ci_ts[1, 0]:.4f}, {ci_ts[1, 1]:.4f}]")

assert err_ts < 1e-14, f"Theil-Sen mismatch: {err_ts}"
assert 0.02 < boot_ts["se"][1] < 0.15, f"Unexpected bootstrap SE for Theil-Sen slope: {boot_ts['se'][1]}"
assert ci_ts[1, 0] <= 2.0 <= ci_ts[1, 1], "95% pairs-bootstrap CI for Theil-Sen slope should cover true slope 2.0"

# %%
# Publication figure: Leverage failure & hat screening (Ex 1) and Concrete quantile fan vs w/c at 28 days (Ex 2)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

xx_l = np.linspace(0.0, 32.0, 100)
ax1.scatter(x_lev[~lev_flag], y_lev[~lev_flag], s=18, color="#555555", label="Clean x in [0, 10] (60)")
ax1.scatter(x_lev[lev_flag], y_lev[lev_flag], s=34, marker="X", color=COLORS["crimson"], label="Bad leverage (3)", zorder=4)
ax1.plot(xx_l, fit_ols_l["coef"][0] + fit_ols_l["coef"][1] * xx_l, "--", color=COLORS["coral"], lw=1.5, label=f"OLS ({fit_ols_l['coef'][1]:.2f})")
ax1.plot(xx_l, fit_hub_l["coef"][0] + fit_hub_l["coef"][1] * xx_l, "-.", color=COLORS["cerulean"], lw=1.5, label=f"Huber ({fit_hub_l['coef'][1]:.2f})")
ax1.plot(xx_l, b0_man + b1_man * xx_l, "-", color=COLORS["cobalt"], lw=1.7, label=f"Theil-Sen ({b1_man:.2f})")
ax1.set_xlabel(r"Predictor $x$ (-)")
ax1.set_ylabel(r"Response $y$ (-)")
ax1.legend(loc="upper left", fontsize=7.2)
panel_label(ax1, "(a)", x=0.86, y=0.16)

mask_28d = cc["age_days"].to_numpy() == 28
wc_grid = np.linspace(0.34, 0.66, 100)
log28 = math.log(28.0)
ax2.scatter(cc["water_cement"].to_numpy()[mask_28d], y_c[mask_28d], s=18, color="#777777", alpha=0.65, label="28-day specimens")
for t_val, col, ls_v in ((0.10, COLORS["plum"], "-"), (0.50, COLORS["cobalt"], "-"), (0.90, COLORS["crimson"], "--")):
    cq = q_concrete[t_val]
    ax2.plot(wc_grid, cq[0] + cq[1] * log28 + cq[2] * (wc_grid - 0.50), ls=ls_v, color=col, lw=1.7, label=rf"$\tau = {t_val:.2f}$")

ax2.set_xlabel(r"Water-cement ratio $w/c$ (-)")
ax2.set_ylabel("28-day strength (MPa)")
ax2.legend(loc="upper right", fontsize=7.5)
panel_label(ax2, "(b)", x=0.04, y=0.16)

show_figure(fig, "sol11_leverage_and_concrete_quantiles")

# %% [markdown]
# **Interpretation:** Figure 1(a) illustrates why residual-only M-estimation (`Huber`, dash-dotted cerulean) bends halfway toward the three distant $x \approx 30$ leverage points, whereas pairwise-median `Theil-Sen` (solid cobalt) and hat-screened OLS resist the lever arm. Figure 1(b) slices the fitted concrete quantile surfaces at curing age $28\text{ days}$, showing how the $\tau = 0.10$ plum curve forms a conservative lower design bound whose vertical separation from $\tau = 0.90$ widens at low water–cement ratios ( $w/c \approx 0.35$ ) where mean compressive strength is highest.
