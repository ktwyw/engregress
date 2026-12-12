# %% [markdown]
# # Solutions · 05 — Heteroscedasticity: Weighted Least Squares and Robust Standard Errors
#
# Worked quantitative solutions to the exercises in [Chapter 05](../notebooks/05_heteroscedasticity_wls_and_robust_errors.ipynb). Attempt each problem independently before consulting the derivations and verification code below.

# %%
from engregress import datasets, models
from engregress import diagnostics as dg
from engregress import errors as er
from engregress import linear as lm

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Fit Weighted Least Squares on the cleaned `concrete.csv` design matrix with weights $w_i = \hat{y}_{\mathrm{OLS}, i}^{-k}$ for $k \in \{0, 1, 2, 3\}$. Tabulate the reported WLS standard error of `w/c`, weighted centered $R_w^2$, exact Gaussian log-likelihood `rw["loglik"]` (and AIC), and Koenker's Breusch–Pagan $p$ value on the whitened residuals against `rw["fitted"]`. Identify which exponent $k$ renders the whitened errors homoscedastic and maximizes the physical-scale log-likelihood, and explain why choosing $k$ by the smallest reported standard error is invalid.

# %%
cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
clean = cc[(cc.strength_MPa < 1000.0) & (cc.water_cement > 0.0)].reset_index(drop=True)
y = clean.strength_MPa.to_numpy(float)
la = np.log(clean.age_days.to_numpy(float))
lac = la - la.mean()
wcc = clean.water_cement.to_numpy(float) - 0.50
X = lm.design(
    lac,
    wcc,
    clean.superplasticizer.to_numpy(float),
    clean.cement_kg_m3.to_numpy(float) - 360.0,
    (clean.aggregate_mm == 20).to_numpy(float),
    lac * wcc,
)
r0 = lm.fit(X, y)

rows_ex1 = []
fits_k = {}
for k in (0, 1, 2, 3):
    w_k = 1.0 / (r0["fitted"] ** k)
    rw_k = lm.wls(X, y, w_k)
    bp_k = dg.breusch_pagan(rw_k, lm.design(rw_k["fitted"]))
    fits_k[k] = (rw_k, bp_k)
    rows_ex1.append((k, rw_k["se"][2], rw_k["r2"], rw_k["loglik"], rw_k["aic"], bp_k["LM"], bp_k["p"]))

table(
    rows_ex1,
    ["Exponent k", "Reported SE(w/c)", "Weighted R2", "Log-likelihood", "AIC", "BP LM", "BP p-value"],
    fmt="%.4f",
)

best_ll_k = max(fits_k, key=lambda k_val: fits_k[k_val][0]["loglik"])
best_bp_k = max(fits_k, key=lambda k_val: fits_k[k_val][1]["p"])
min_se_k = min(fits_k, key=lambda k_val: fits_k[k_val][0]["se"][2])

assert best_ll_k == 2 and best_bp_k == 2, f"Expected k = 2 to maximize loglik and BP p-value, got {best_ll_k}, {best_bp_k}"
assert fits_k[2][1]["p"] > 0.50, f"Expected k = 2 whitened residuals to be homoscedastic, got p = {fits_k[2][1]['p']}"
assert all(fits_k[k_other][1]["p"] < 1e-4 for k_other in (0, 1, 3)), "Exponents k != 2 should fail Breusch-Pagan"
assert min_se_k == 1, "Smallest reported SE occurs at misspecified k = 1, illustrating why reported SE is not a selection criterion"

# %% [markdown]
# **Interpretation:** Both the whitened Breusch–Pagan test and the Jacobian-corrected Gaussian log-likelihood select $k = 2$ ( $w_i = \hat{y}_i^{-2}$, constant coefficient of variation):
#
# - At $k = 0$ (OLS) and $k = 1$, under-weighting low-strength specimens leaves positive variance growth with $\hat{y}$ ( $\mathrm{LM} = 49.28$ and $20.51$, both $p < 10^{-5}$ ). At $k = 3$, over-weighting low-strength specimens over-corrects and creates *decreasing* whitened variance with $\hat{y}$ ( $\mathrm{LM} = 18.76$, $p < 10^{-4}$ ). Only $k = 2$ stabilizes the whitened variance ( $\mathrm{LM} = 0.11$, $p = 0.7419$ ) and achieves the highest physical-scale log-likelihood ( $\ell = -1007.52$, $\mathrm{AIC} = 2029.04$, improving over OLS $\mathrm{AIC} = 2113.91$ by $84.9$ units).
# - Notice that $k = 1$ reports a slightly smaller nominal standard error for `w/c` ( $1.7435$ vs. $1.8082$ at $k = 2$ ). That smaller number is an artifact of evaluating $\hat{\sigma}_w^2 (\mathbf{X}^{\top}\mathbf{W}\mathbf{X})^{-1}$ under a *false* variance assumption ( $k = 1$ fails Breusch–Pagan with $p = 5.9 \times 10^{-6}$ ). Variance weights must always be validated by whitened residual diagnostics or physical-scale likelihood, never by chasing the smallest self-reported SE.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Simulate $1000$ datasets of size $n = 20$ from `models.heteroscedastic(20, R(k), sd_fn=lambda t: 0.2 + 1.5 * np.abs(t))` (true slope $\beta_1 = 2.0$ ). Compare empirical 95% confidence interval coverage and mean interval half-width across naive OLS, `HC0`, `HC1`, `HC2`, `HC3`, and exact WLS, explaining the monotonic progression from `HC0` to `HC3`.

# %%
n_small = 20
n_mc = 1000
methods = ("OLS", "HC0", "HC1", "HC2", "HC3", "Exact WLS")
cov_counts = {m: 0 for m in methods}
half_widths = {m: 0.0 for m in methods}

for rep in range(n_mc):
    d20 = models.heteroscedastic(n_small, R(rep), sd_fn=lambda t: 0.2 + 1.5 * np.abs(t))
    X20 = lm.design(d20["x"])
    y20 = d20["y"]
    r20 = lm.fit(X20, y20)
    w20 = lm.wls(X20, y20, 1.0 / ((0.2 + 1.5 * np.abs(d20["x"])) ** 2))

    ests = {
        "OLS": r20["ci"][1],
        "HC0": er.hc(r20, "HC0")["ci"][1],
        "HC1": er.hc(r20, "HC1")["ci"][1],
        "HC2": er.hc(r20, "HC2")["ci"][1],
        "HC3": er.hc(r20, "HC3")["ci"][1],
        "Exact WLS": w20["ci"][1],
    }
    for m, ci_vec in ests.items():
        cov_counts[m] += int(ci_vec[0] <= 2.0 <= ci_vec[1])
        half_widths[m] += 0.5 * float(ci_vec[1] - ci_vec[0])

rows_ex2 = [(m, cov_counts[m] / n_mc, half_widths[m] / n_mc) for m in methods]
table(rows_ex2, ["Method (n = 20)", "Empirical 95% coverage", "Mean CI half-width"], fmt="%.4f")

cov_vals = {m: cov_counts[m] / n_mc for m in methods}
assert cov_vals["OLS"] < cov_vals["HC0"] < cov_vals["HC1"] <= cov_vals["HC2"] < cov_vals["HC3"], (
    f"Expected monotonic finite-sample coverage progression OLS < HC0 < HC1 <= HC2 < HC3, got {cov_vals}"
)
assert abs(cov_vals["HC3"] - 0.95) < 0.025, f"HC3 coverage should be close to 0.95 at n = 20, got {cov_vals['HC3']}"
assert abs(cov_vals["Exact WLS"] - 0.95) < 0.025, f"Exact WLS coverage should be near 0.95, got {cov_vals['Exact WLS']}"
assert half_widths["Exact WLS"] < half_widths["HC3"], "Exact WLS must have narrower valid intervals than OLS+HC3"

# %% [markdown]
# **Interpretation:** At $n = 20$ with steep boundary heteroscedasticity $\sigma(x) = 0.2 + 1.5\lvert x \rvert$:
#
# - Naive OLS covers only $84.9\%$ of datasets (mean half-width $0.7599$ ) because the noisiest points sit near $\lvert x \rvert \approx 2$ where simple-regression leverage $h_{ii} = \frac{1}{n} + (x_i - \bar{x})^2 / S_{xx}$ peaks.
# - Unadjusted White `HC0` lifts coverage to $90.4\%$, still nearly five percentage points below nominal because high leverage shrinks raw OLS residuals ( $\hat{e}_i^2$ underestimates $\sigma_i^2$ ). A global degrees-of-freedom factor $n / (n - p) = 20 / 18$ (`HC1`, $91.2\%$ ) applies the same multiplier everywhere instead of targeting high-leverage observations; point-specific leverage rescaling $(1 - h_{ii})^{-1}$ (`HC2`, $91.5\%$ ) and the leave-one-out PRESS multiplier $(1 - h_{ii})^{-2}$ (`HC3`, $93.8\%$, mean half-width $1.0542$ ) progressively close the small-sample gap.
# - Exact WLS achieves $95.1\%$ coverage with a substantially narrower mean half-width ( $0.8405$, over $20\%$ tighter than `HC3`) because inverse-variance weighting extracts slope information primarily from the quiet interior near $x = 0$.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a self-contained function `wls_qr(X, y, w, X_new, w_new)` using `np.linalg.qr` (without calling `lm.wls` or `np.linalg.inv`) that returns `coef`, `se`, `fitted`, weighted centered `r2`, exact Gaussian `loglik`, and new-observation `se_pred`. Verify agreement to $< 10^{-12}$ against `lm.wls` and `lm.predict(..., weights=w_new)` on `concrete.csv`, and confirm scale invariance when weights are multiplied by $500$.

# %%
def wls_qr(X_mat: np.ndarray, y_vec: np.ndarray, w_vec: np.ndarray, X_new: np.ndarray, w_new: np.ndarray) -> dict:
    """Pure-NumPy QR Weighted Least Squares with weighted R2, Jacobian loglik, and heteroscedastic se_pred."""
    n_obs, p_cols = X_mat.shape
    sw = np.sqrt(w_vec)
    Xw = sw[:, None] * X_mat
    yw = sw * y_vec

    Q_mat, R_mat = np.linalg.qr(Xw)
    coef = np.linalg.solve(R_mat, Q_mat.T @ yw)
    fitted = X_mat @ coef
    resid_w = yw - Xw @ coef
    rss_w = float(resid_w @ resid_w)
    sigma2_w = rss_w / (n_obs - p_cols)

    R_inv = np.linalg.solve(R_mat, np.eye(p_cols))
    vcov = sigma2_w * (R_inv @ R_inv.T)
    se = np.sqrt(np.diag(vcov))

    y_bar_w = float(np.sum(w_vec * y_vec) / np.sum(w_vec))
    tss_w = float(np.sum(w_vec * ((y_vec - y_bar_w) ** 2)))
    r2_w = 1.0 - rss_w / tss_w
    loglik = -0.5 * n_obs * (math.log(2.0 * math.pi * rss_w / n_obs) + 1.0) + 0.5 * float(np.sum(np.log(w_vec)))

    var_mean_new = np.sum((X_new @ vcov) * X_new, axis=1)
    se_pred = np.sqrt(var_mean_new + sigma2_w / w_new)
    return {"coef": coef, "se": se, "fitted": fitted, "r2": r2_w, "loglik": loglik, "se_pred": se_pred}


w_base = 1.0 / (r0["fitted"] ** 2)
X_test = X[:10]
w_test = w_base[:10]

mine_1 = wls_qr(X, y, w_base, X_test, w_test)
mine_500 = wls_qr(X, y, 500.0 * w_base, X_test, 500.0 * w_test)
lib_w = lm.wls(X, y, w_base)
lib_p = lm.predict(lib_w, X_test, weights=w_test)

diffs = {
    "coef": float(np.max(np.abs(mine_1["coef"] - lib_w["coef"]))),
    "se": float(np.max(np.abs(mine_1["se"] - lib_w["se"]))),
    "fitted": float(np.max(np.abs(mine_1["fitted"] - lib_w["fitted"]))),
    "r2": abs(mine_1["r2"] - lib_w["r2"]),
    "loglik": abs(mine_1["loglik"] - lib_w["loglik"]),
    "se_pred": float(np.max(np.abs(mine_1["se_pred"] - lib_p["se_pred"]))),
    "scale_500": max(
        float(np.max(np.abs(mine_1["se"] - mine_500["se"]))),
        abs(mine_1["r2"] - mine_500["r2"]),
        abs(mine_1["loglik"] - mine_500["loglik"]),
        float(np.max(np.abs(mine_1["se_pred"] - mine_500["se_pred"]))),
    ),
}
for key, val in diffs.items():
    print(f"Max discrepancy [{key:<9s}] = {val:.3e}")
    assert val < 1e-11, f"Discrepancy too large for {key}: {val}"

# %%
# Publication figure summarizing Exercise 1 (variance power selection) and Exercise 2 (n = 20 sandwich hierarchy)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.9)

ks = np.array([r[0] for r in rows_ex1], int)
lls = np.array([r[3] for r in rows_ex1], float)
bp_ps = np.array([r[6] for r in rows_ex1], float)

ax1.plot(ks, lls, "o-", color=COLORS["cobalt"], lw=1.7, ms=5.5, label="Gaussian log-likelihood")
ax1.axvline(2, ls=":", color=COLORS["crimson"], lw=1.1)
for k_val, ll_val, p_val in zip(ks, lls, bp_ps):
    x_off = -10.0 if k_val == 3 else (12.0 if k_val == 0 else (-6.0 if k_val == 1 else 0.0))
    y_off = -13.0 if k_val == 3 else 7.0
    ax1.annotate(
        f"BP p={p_val:.2g}",
        xy=(k_val, ll_val),
        xytext=(x_off, y_off),
        textcoords="offset points",
        ha="center",
        fontsize=7.3,
        color="#333333",
    )
ax1.set_xticks(ks)
ax1.set_xlabel(r"Weight exponent $k$ in $w_i = \hat{y}_i^{-k}$ (-)")
ax1.set_ylabel("Physical-scale log-likelihood (-)")
ax1.set_xlim(-0.72, 3.75)
ax1.set_ylim(-1060.0, -998.0)
ax1.legend(loc="lower center", fontsize=7.8)
panel_label(ax1, "(a)", x=0.04, y=0.95)

x_pos = np.arange(len(methods))
cov_arr = np.array([cov_vals[m] for m in methods])
hw_arr = np.array([half_widths[m] / n_mc for m in methods])
bar_colors = [COLORS["coral"], COLORS["sky"], COLORS["cerulean"], COLORS["cobalt"], COLORS["indigo"], COLORS["crimson"]]

ax2.axhline(0.95, ls=":", color="#444444", lw=1.1, label="Nominal 0.95")
ax2.bar(x_pos, cov_arr, width=0.58, color=bar_colors, edgecolor="#222222", linewidth=0.6)
for idx, (c_v, hw_v) in enumerate(zip(cov_arr, hw_arr)):
    ax2.text(idx, c_v + 0.006, f"{hw_v:.2f}", ha="center", va="bottom", fontsize=7.4, color="#222222")
ax2.set_xticks(x_pos)
ax2.set_xticklabels(["OLS", "HC0", "HC1", "HC2", "HC3", "WLS"], fontsize=8.2)
ax2.set_ylabel("Empirical 95% CI coverage (-)")
ax2.set_ylim(0.76, 1.00)
ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.6)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "sol05_power_weights_and_hc_coverage")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:**
#
# - Transforming $(\mathbf{X}, \mathbf{y}) \mapsto (\mathbf{W}^{1/2}\mathbf{X}, \mathbf{W}^{1/2}\mathbf{y})$ reduces Weighted Least Squares to a thin QR solve while preserving full conditioning. Pairing $+\frac{1}{2}\sum\ln w_i$ in `loglik` with $\hat{\sigma}_w^2 / w_{\mathrm{new}}$ in `se_pred` guarantees machine-precision invariance ( $< 3 \times 10^{-13}$ ) when weights are multiplied by $500$.
# - Figure 1(a) visually confirms that physical-scale Gaussian log-likelihood peaks sharply at $k = 2$ ( $\ell = -1007.52$ ), the sole exponent for which whitened Breusch–Pagan accepts homoscedasticity ( $p = 0.74$ ). Figure 1(b) (with mean 95% CI half-widths printed above each bar) summarizes the core practical lesson of Chapter 05: `HC3` buys honest small-sample coverage ( $0.938$ ) at the cost of wider intervals ( $1.05$ ), whereas a validated variance model (`WLS`) delivers nominal coverage ( $0.951$ ) with $20\%$ tighter precision ( $0.84$ ).
