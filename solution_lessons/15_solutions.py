# %% [markdown]
# # Solutions · 15 — Nonlinear Regression: Levenberg–Marquardt, Profile Likelihood, and Reparameterization
#
# Worked quantitative solutions to the exercises in [Chapter 15](../notebooks/15_nonlinear_regression.ipynb). Attempt each problem independently before consulting the derivations and verification code below.

# %%
from engregress import datasets
from engregress import nonlinear as nl
from engregress import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Inspect the $25\ ^\circ\mathrm{C}$ subset of `enzyme.csv` to identify and remove the single $10\times$ mistyped replicate (`abs(resid) / sigma > 3.5`), leaving $n = 47$ valid rates across $25\ ^\circ\mathrm{C}$ and $37\ ^\circ\mathrm{C}$. Fit a 3-parameter shared $K_m$ model $(V_{\max, 25}, V_{\max, 37}, K_m)$ and a 4-parameter separate $K_m$ model $(V_{\max, 25}, V_{\max, 37}, K_{m, 25}, K_{m, 37})$, and compare the extra-sum-of-squares $F$ test under unweighted NLS versus two-pass constant-CV relative-error weights $w_i = 1 / \hat{v}_i^2$.

# %%
ez_raw = pd.read_csv(datasets.path("enzyme.csv"), comment="#")
e25_raw = ez_raw[ez_raw.temp_C == 25.0].reset_index(drop=True)
s25_raw, v25_raw = e25_raw.substrate_mM.to_numpy(), e25_raw.rate.to_numpy()

# Screen 25 C replicates with robust median-based relative comparison and preliminary NLS fit
r25_init = nl.fit(nl.michaelis_menten, s25_raw, v25_raw, [1.5, 0.4])
bad_mask_25 = np.abs(r25_init["resid"]) / r25_init["sigma"] >= 3.5
bad_rows = e25_raw[bad_mask_25]
print(
    f"Flagged 25 C outlier count: {int(bad_mask_25.sum())} "
    f"(substrate = {float(bad_rows.substrate_mM.iloc[0]):.2f} mM, mistyped rate = {float(bad_rows.rate.iloc[0]):.4f} umol/min)\n"
)

ez_clean = pd.concat([e25_raw[~bad_mask_25], ez_raw[ez_raw.temp_C == 37.0]], ignore_index=True)
s_all = ez_clean.substrate_mM.to_numpy()
v_all = ez_clean.rate.to_numpy()
is_37 = (ez_clean.temp_C.to_numpy() == 37.0).astype(float)
X_enz = np.column_stack([s_all, is_37])


def mm_shared_km(b, X_):
    vmax = np.where(X_[:, 1] > 0.5, b[1], b[0])
    return vmax * X_[:, 0] / (b[2] + X_[:, 0])


def mm_separate_km(b, X_):
    vmax = np.where(X_[:, 1] > 0.5, b[1], b[0])
    km = np.where(X_[:, 1] > 0.5, b[3], b[2])
    return vmax * X_[:, 0] / (km + X_[:, 0])


# 1. Unweighted joint NLS fits
r3_unw = nl.fit(mm_shared_km, X_enz, v_all, [1.8, 3.1, 0.50], names=["Vmax25", "Vmax37", "Km"])
r4_unw = nl.fit(mm_separate_km, X_enz, v_all, [1.8, 3.1, 0.45, 0.60], names=["Vmax25", "Vmax37", "Km25", "Km37"])
F_unw = ((r3_unw["rss"] - r4_unw["rss"]) / 1.0) / (r4_unw["rss"] / r4_unw["df_resid"])
p_unw = float(sf.f_sf(F_unw, 1, r4_unw["df_resid"]))

# 2. Constant-CV relative-error weighted NLS fits (weights fixed from separate-Km fitted rates so RSS shares common weights)
w_enz = 1.0 / (nl.fit(mm_separate_km, X_enz, v_all, r4_unw["coef"], weights=1.0 / (r4_unw["fitted"] ** 2))["fitted"] ** 2)
r3_w = nl.fit(mm_shared_km, X_enz, v_all, r3_unw["coef"], weights=w_enz, names=["Vmax25", "Vmax37", "Km"])
r4_w = nl.fit(mm_separate_km, X_enz, v_all, r4_unw["coef"], weights=w_enz, names=["Vmax25", "Vmax37", "Km25", "Km37"])
F_w = ((r3_w["rss"] - r4_w["rss"]) / 1.0) / (r4_w["rss"] / r4_w["df_resid"])
p_w = float(sf.f_sf(F_w, 1, r4_w["df_resid"]))

table(
    [
        ("Unweighted NLS", r3_unw["coef"][2], r4_unw["coef"][2], r4_unw["coef"][3], F_unw, p_unw),
        ("Weighted NLS (1 / v_hat^2)", r3_w["coef"][2], r4_w["coef"][2], r4_w["coef"][3], F_w, p_w),
    ],
    ["Weighting Scheme (n = 47)", "Shared Km", "Km (25 C)", "Km (37 C)", "Extra-SS F(1, 43)", "p-value"],
    fmt="%.4f",
)

assert len(ez_clean) == 47 and int(bad_mask_25.sum()) == 1, "Cleaning must remove exactly 1 mistyped replicate"
assert p_w < p_unw and p_w < 0.01, f"Relative-error weighting should sharpen detection of Km shift: p_w = {p_w}"

# %% [markdown]
# **Interpretation:** Removing the single $10\times$ mistyped entry at $25\ ^\circ\mathrm{C}$ ( $s = 0.40\ \mathrm{mM}$, recorded as $7.8350\ \mu\mathrm{mol/min}$ instead of $\approx 0.78\ \mu\mathrm{mol/min}$ ) leaves $n = 47$ observations. Because `enzyme.csv` has multiplicative $6\%$ rate scatter, unweighted NLS blurs low-substrate precision where $K_m$ is most identifiable, yielding $K_{m,25} = 0.4530\ \mathrm{mM}$ vs. $K_{m,37} = 0.6201\ \mathrm{mM}$ with a borderline extra-sum-of-squares $F(1, 43) = 4.5446$ ( $p = 0.0388$ ). Supplying physical constant-CV weights $w_i = 1 / \hat{v}_i^2$ sharpens low-concentration sensitivity and decisively resolves the true generating shift ( $0.45\ \mathrm{mM}$ vs. $0.60\ \mathrm{mM}$ ), raising $F(1, 43)$ to $19.9922$ ( $p = 5.5 \times 10^{-5}$ ).

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Simulate 30 observations from `nl.logistic_growth` with true parameters $(K, r, t_0) = (10.0, 0.6, 7.0)$ and $3\%$ multiplicative noise (`R(1)`) under three observation windows: full plateau $t \in [0, 20]$, inflection-truncated $t \in [0, 8]$, and pre-inflection $t \in [0, 3.5]$. Fit all three with `nl.fit` and compare the symmetric Wald 95% interval against `nl.profile_ci` for the carrying capacity $K$, verifying unbounded upper-asymptote detection ( $+\infty$ ) when data stop before inflection.

# %%
theta_true_log = np.array([10.0, 0.6, 7.0])
windows = [
    ("Full plateau [0, 20]", np.linspace(0.0, 20.0, 30), 4.0),
    ("Past inflection [0, 8]", np.linspace(0.0, 8.0, 30), 6.0),
    ("Pre-inflection [0, 3.5]", np.linspace(0.0, 3.5, 30), 6.0),
]

log_rows = []
saved_profiles = {}
for idx_w, (label_w, t_vec, span_w) in enumerate(windows):
    eps_w = R(1 + idx_w).normal(size=len(t_vec))
    y_log = nl.logistic_growth(theta_true_log, t_vec) * (1.0 + 0.03 * eps_w)
    r_log = nl.fit(nl.logistic_growth, t_vec, y_log, [8.0, 0.5, 6.0], names=["K", "r", "t0"], max_iter=400)
    pc_K = nl.profile_ci(r_log, 0, n_grid=71, span=span_w)
    saved_profiles[label_w] = (r_log, pc_K)
    log_rows.append(
        (
            label_w,
            f"{r_log['coef'][0]:.3f}",
            f"[{pc_K['wald_ci'][0]:.3f}, {pc_K['wald_ci'][1]:.3f}]",
            f"[{pc_K['ci'][0]:.3f}, {pc_K['ci'][1]:.3f}]",
        )
    )

table(log_rows, ["Sampling Window (n = 30)", "K_hat", "Symmetric Wald 95% CI", "Profile-Likelihood 95% CI"])

_, pc_full = saved_profiles["Full plateau [0, 20]"]
r_mid, pc_mid = saved_profiles["Past inflection [0, 8]"]
_, pc_pre = saved_profiles["Pre-inflection [0, 3.5]"]

assert abs(pc_full["ci"][1] - pc_full["wald_ci"][1]) < 0.05, "Plateau-resolved Wald and profile CIs must agree closely"
assert (pc_mid["ci"][1] - r_mid["coef"][0]) > 1.3 * (r_mid["coef"][0] - pc_mid["ci"][0]), (
    "Truncated [0, 8] profile CI must skew upward toward larger carrying capacities"
)
assert math.isinf(pc_pre["ci"][1]) and pc_pre["ci"][1] > 0, "Pre-inflection window must yield +inf upper profile bound"

# %% [markdown]
# **Interpretation:** The three sampling windows demonstrate why `nl.profile_ci` is indispensable for saturating nonlinear models:
#
# - **Full plateau ( $t \in [0, 20]$ ):** Observations extend well past $t_0 = 7.0$ onto the upper asymptote $K = 10.0$; $S_{\mathrm{prof}}(K)$ is nearly quadratic and the symmetric Wald interval agrees with the profile interval to the second decimal place.
# - **Truncated just past inflection ( $t \in [0, 8]$ ):** Curvature begins to bend, bounding $K$ tightly from below (a smaller $K$ cannot reach the observed values near $t = 8$ ) but weakly from above, skewing the profile upper limit noticeably higher than the symmetric Wald interval.
# - **Pre-inflection ( $t \in [0, 3.5]$ ):** On the early exponential toe, $K / (1 + \exp(-r(t - t_0))) \approx [K \exp(-r t_0)] \exp(r t)$ depends only on the product $K \exp(-r t_0)$: increasing $K$ arbitrarily while shifting $t_0$ rightward leaves the curve indistinguishable on $[0, 3.5]$. While the Wald interval prints a deceptively finite symmetric range ( $[-4.36, 24.62]$, including negative values when $\operatorname{SE}(\hat{K})$ explodes), `nl.profile_ci` detects that $S_{\mathrm{prof}}(K)$ never crosses the $F$ threshold on the right and honestly reports $[4.37, +\infty)$.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a self-contained weighted central-difference Jacobian and Levenberg–Marquardt solver `lm_weighted_scratch(f, x, y, b0, weights=None)` in pure NumPy. Verify that its converged parameter vector and Gauss–Newton standard errors match `nl.fit` to better than $10^{-9}$ on both the cleaned $25\ ^\circ\mathrm{C}$ Michaelis–Menten dataset and the weighted harmonic-centered Arrhenius dataset.

# %%
def jac_scratch(f, b: np.ndarray, x: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    b = np.asarray(b, float)
    f0 = np.atleast_1d(np.asarray(f(b, x), float))
    J = np.empty((len(f0), len(b)))
    for j in range(len(b)):
        h = eps * max(1.0, abs(b[j]))
        bp, bm = b.copy(), b.copy()
        bp[j] += h
        bm[j] -= h
        J[:, j] = (np.atleast_1d(f(bp, x)) - np.atleast_1d(f(bm, x))) / (2.0 * h)
    return J


def lm_weighted_scratch(f, x, y, b0, weights=None, max_iter: int = 200, tol: float = 1e-10) -> dict:
    x_arr, y_arr = np.asarray(x, float), np.asarray(y, float)
    b = np.array(b0, float).ravel()
    w = np.ones(len(y_arr)) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(w)
    r = sw * (y_arr - f(b, x_arr))
    rss = float(r @ r)
    mu, nu = 1e-3, 2.0
    for _ in range(max_iter):
        J = sw[:, None] * jac_scratch(f, b, x_arr)
        g = J.T @ r
        if float(np.max(np.abs(g))) <= tol * max(1.0, math.sqrt(rss)):
            break
        A = J.T @ J
        d_diag = np.maximum(np.diag(A), 1e-6)
        accepted = False
        d = np.zeros_like(b)
        while mu <= 1e12:
            d = np.linalg.solve(A + mu * np.diag(d_diag), g)
            f_new = np.asarray(f(b + d, x_arr), float)
            if np.all(np.isfinite(f_new)):
                r_new = sw * (y_arr - f_new)
                rss_new = float(r_new @ r_new)
                if rss_new < rss:
                    rss_prev = rss
                    b, r, rss = b + d, r_new, rss_new
                    mu = max(mu / 3.0, 1e-12)
                    nu = 2.0
                    accepted = True
                    break
            mu *= nu
            nu *= 2.0
        if not accepted:
            break
        if abs(rss_prev - rss) < tol * rss and float(np.max(np.abs(d))) < tol * (1.0 + float(np.max(np.abs(b)))):
            break
    J = sw[:, None] * jac_scratch(f, b, x_arr)
    s2 = rss / (len(y_arr) - len(b))
    se = np.sqrt(np.diag(s2 * np.linalg.inv(J.T @ J)))
    return {"coef": b, "se": se, "rss": rss}


# Benchmark 1: Cleaned 25 C Michaelis-Menten dataset
s25_clean = e25_raw.loc[~bad_mask_25, "substrate_mM"].to_numpy()
v25_clean = e25_raw.loc[~bad_mask_25, "rate"].to_numpy()
res_mm_hand = lm_weighted_scratch(nl.michaelis_menten, s25_clean, v25_clean, [1.0, 1.0])
res_mm_lib = nl.fit(nl.michaelis_menten, s25_clean, v25_clean, [1.0, 1.0])

# Benchmark 2: Weighted harmonic-centered Arrhenius dataset
RGAS = 8.314462618
T_arr = np.array([298.0, 305.0, 310.0, 315.0, 320.0, 328.0, 335.0])
k_arr = 2.0e9 * np.exp(-55_000.0 / (RGAS * T_arr)) * (1.0 + 0.04 * R(1).normal(size=len(T_arr)))
inv_Tr = float(np.mean(1.0 / T_arr))
f_arr_c = lambda b, t: np.exp(b[0] - (b[1] / RGAS) * (1.0 / t - inv_Tr))
w_arr = 1.0 / (k_arr**2)
b0_arr = [float(np.mean(np.log(k_arr))), 50_000.0]

res_arr_hand = lm_weighted_scratch(f_arr_c, T_arr, k_arr, b0_arr, weights=w_arr)
res_arr_lib = nl.fit(f_arr_c, T_arr, k_arr, b0_arr, weights=w_arr)

err_mm_c = float(np.max(np.abs(res_mm_hand["coef"] - res_mm_lib["coef"])))
err_mm_s = float(np.max(np.abs(res_mm_hand["se"] - res_mm_lib["se"])))
err_arr_c = float(np.max(np.abs(res_arr_hand["coef"] - res_arr_lib["coef"])))
err_arr_s = float(np.max(np.abs(res_arr_hand["se"] - res_arr_lib["se"])))

table(
    [
        ("25 C Michaelis-Menten (unweighted)", f"{err_mm_c:.2e}", f"{err_mm_s:.2e}", f"{res_mm_hand['rss']:.6f}"),
        ("Centered Arrhenius (w = 1 / k^2)", f"{err_arr_c:.2e}", f"{err_arr_s:.2e}", f"{res_arr_hand['rss']:.6f}"),
    ],
    ["Verification Case", "Max |coef diff|", "Max |SE diff|", "Converged weighted RSS"],
)

assert max(err_mm_c, err_mm_s, err_arr_c, err_arr_s) < 1e-9, "Scratch weighted LM must match nl.fit within 1e-9"

# %%
# Publication figure summarizing Exercise 1 (two-temperature enzyme kinetics) and Exercise 2 (logistic profile RSS)
s_plot = np.linspace(0.02, 6.6, 220)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

e25_c = e25_raw[~bad_mask_25]
e37_c = ez_raw[ez_raw.temp_C == 37.0]
ax1.scatter(e25_c.substrate_mM, e25_c.rate, color=COLORS["cobalt"], s=18, label=r"$25\ ^\circ\mathrm{C}$ data ($n=23$)")
ax1.scatter(e37_c.substrate_mM, e37_c.rate, color=COLORS["crimson"], marker="s", s=18, label=r"$37\ ^\circ\mathrm{C}$ data ($n=24$)")
ax1.plot(s_plot, nl.michaelis_menten(r4_w["coef"][[0, 2]], s_plot), color=COLORS["cobalt"], lw=1.6, label=r"Separate $K_m$ ($25\ ^\circ\mathrm{C}$)")
ax1.plot(s_plot, nl.michaelis_menten(r4_w["coef"][[1, 3]], s_plot), color=COLORS["crimson"], lw=1.6, label=r"Separate $K_m$ ($37\ ^\circ\mathrm{C}$)")
ax1.plot(s_plot, nl.michaelis_menten(r3_w["coef"][[0, 2]], s_plot), "--", color=COLORS["cerulean"], lw=1.2)
ax1.plot(s_plot, nl.michaelis_menten(r3_w["coef"][[1, 2]], s_plot), "--", color=COLORS["coral"], lw=1.2, label=r"Shared $K_m$ (dashed)")
ax1.set_xlabel("Substrate concentration $s$ (mM)")
ax1.set_ylabel(r"Initial rate $v$ ($\mu$mol/min)")
ax1.set_xlim(-0.2, 6.6)
ax1.set_ylim(0.0, 3.45)
ax1.legend(loc="lower right", fontsize=7.0)
panel_label(ax1, "(a)", x=0.04, y=0.95)

# Normalized profile RSS ratio S_prof(K) / S_crit(0.95) so all three windows share threshold y = 1.0
for lbl_w, col_w, ls_w in (
    ("Full plateau [0, 20]", COLORS["cobalt"], "-"),
    ("Past inflection [0, 8]", COLORS["coral"], "-."),
    ("Pre-inflection [0, 3.5]", COLORS["crimson"], "--"),
):
    _, pc_w = saved_profiles[lbl_w]
    mask_pos = pc_w["grid"] > 1.5
    ax2.plot(pc_w["grid"][mask_pos], pc_w["rss"][mask_pos] / pc_w["critical"], ls=ls_w, color=col_w, lw=1.6, label=lbl_w)

ax2.axhline(1.0, ls=":", color="#222222", lw=1.1, label="95% F-threshold (= 1)")
ax2.axvline(10.0, ls=":", color="#777777", lw=0.9)
ax2.set_xlabel("Logistic carrying capacity $K$ (-)")
ax2.set_ylabel(r"Normalized profile $S_{\mathrm{prof}}(K) / S_{\mathrm{crit}}$ (-)")
ax2.set_xlim(4.0, 22.0)
ax2.set_ylim(0.75, 1.55)
ax2.legend(loc="upper right", fontsize=7.2)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "sol15_joint_mm_and_logistic_profile")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:** Premultiplying both the central-difference Jacobian rows and the residual vector by $\sqrt{w_i}$ reduces weighted nonlinear least squares to the exact same safeguarded Marquardt algebra as unweighted NLS, reproducing `nl.fit` to machine precision ( $\sim 10^{-16}$ to $10^{-13}$ ). Visually, Figure 1(a) shows the weighted separate $K_m$ curves tracking the low-concentration knee at $25\ ^\circ\mathrm{C}$ and $37\ ^\circ\mathrm{C}$ more faithfully than the dashed shared $K_m$ compromise, while Figure 1(b) shows $S_{\mathrm{prof}}(K) / S_{\mathrm{crit}}$ flattening permanently below $1.0$ as $K \to \infty$ once observations stop at $t = 3.5$ prior to inflection.
