# %% [markdown]
# # Solutions · 04 — Regression Diagnostics: Residuals, Leverage, and Case Influence
#
# Worked quantitative solutions to the exercises in [Chapter 04](../notebooks/04_diagnostics_residuals_leverage_influence.ipynb). Attempt each problem independently before consulting the derivations, verification code, and figures below.

# %%
from engregress import datasets, models
from engregress import diagnostics as dg
from engregress import linear as lm
from engregress import robust as rb

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Compute leverage $h_{ii}$, externally studentized residuals $t_i$, and Cook's distance $D_i$ on Anscombe's third dataset (`models.anscombe()`). Identify the flagged observation ( $D_i > 4/n$ ), refit OLS without it, and compare the deleted-case OLS slope against `engregress.robust.m_estimate(..., kind="tukey")` fitted to all 11 points (inspecting the IRLS weight assigned to the outlier).

# %%
an = models.anscombe()
x3, y3 = an["x3"], an["y3"]
X3 = lm.design(x3)
fit_ols_all = lm.fit(X3, y3)
res3 = dg.residuals(fit_ols_all)
inf3 = dg.influence(fit_ols_all)

j_out = int(np.argmax(inf3["cooks_d"]))
fit_ols_drop = lm.fit(np.delete(X3, j_out, axis=0), np.delete(y3, j_out))
fit_tukey = rb.m_estimate(X3, y3, kind="tukey")

ex1_rows = [
    ("Full OLS (all 11 points)", fit_ols_all["coef"][0], fit_ols_all["coef"][1], fit_ols_all["sigma"]),
    ("Deleted-case OLS (drop idx 2)", fit_ols_drop["coef"][0], fit_ols_drop["coef"][1], fit_ols_drop["sigma"]),
    ("Tukey biweight M-estimator (all 11)", fit_tukey["coef"][0], fit_tukey["coef"][1], fit_tukey["scale"]),
]
table(ex1_rows, ["Estimator on Anscombe III", "Intercept b0", "Slope b1", "Scale / SD"], fmt="%.5f")
print(
    f"\nFlagged observation idx = {j_out} (x = {x3[j_out]:.0f}, y = {y3[j_out]:.2f}): "
    f"h = {inf3['hat'][j_out]:.4f}, ext. t = {res3['studentized_external'][j_out]:.2f}, "
    f"Cook's D = {inf3['cooks_d'][j_out]:.4f} (4/n = {4.0 / len(y3):.4f})"
)
print(f"Tukey biweight assigned to idx {j_out}: w = {fit_tukey['weights'][j_out]:.6f}")

assert j_out == 2 and inf3["cooks_d"][j_out] > 1.3, "Anscombe III outlier at index 2 must exceed Cook's D > 1.3"
assert abs(fit_ols_drop["coef"][1] - fit_tukey["coef"][1]) < 1e-3, "Deleted OLS and Tukey biweight slopes must agree"
assert fit_tukey["weights"][j_out] == 0.0, "Redescending Tukey biweight must assign exact zero weight to gross outlier"

# %% [markdown]
# **Interpretation:** Observation `2` $(x = 13, y = 12.74)$ jumps off the nearly exact 10-point line $y \approx 4.0056 + 0.3454 x$ ( $s_{(2)} = 0.00296$ ), generating $t_2 = +1203.54$ and Cook's distance $D_2 = 1.3928 > 1$. Deleting index `2` shifts the OLS slope from $0.4997$ down to $0.34539$, and redescending Tukey biweight M-estimation (`c = 4.685`) reaches $0.34539$ automatically on the full dataset by assigning exact weight `0.000000` to observation `2`. Notice the complementary value of both tools: robust estimation resists contamination automatically, while deletion diagnostics identify *which specific laboratory record* needs physical investigation.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** On the 411-specimen cleaned concrete interaction model, extract the five specimens with the largest $\lvert \operatorname{DFBETAS}_{i, 2} \rvert$ for the `w/c - 0.5` coefficient. Inspect their mix proportions (`age_days`, `water_cement`, `strength_MPa`), explain why extreme $w/c$ values dominate $\operatorname{DFBETAS}_{i, 2}$, and compute how many standard errors $\hat{\beta}_{w/c}$ shifts when all five specimens are removed simultaneously.

# %%
cc_raw = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
clean = cc_raw[(cc_raw["strength_MPa"] < 1000.0) & (cc_raw["water_cement"] > 0.0)].reset_index(drop=True)
y_cc = clean["strength_MPa"].to_numpy(dtype=float)
la = np.log(clean["age_days"].to_numpy(dtype=float))
lac = la - float(np.mean(la))
wcc = clean["water_cement"].to_numpy(dtype=float) - 0.50
X_cc = lm.design(
    lac,
    wcc,
    clean["superplasticizer"].to_numpy(dtype=float),
    clean["cement_kg_m3"].to_numpy(dtype=float) - 360.0,
    (clean["aggregate_mm"].to_numpy() == 20).astype(float),
    lac * wcc,
)
fit_cc = lm.fit(X_cc, y_cc)
inf_cc = dg.influence(fit_cc)

dfb_wc = inf_cc["dfbetas"][:, 2]
top5_wc = np.argsort(-np.abs(dfb_wc))[:5]

dfb_rows = [
    (
        int(idx),
        int(clean["age_days"].iloc[idx]),
        float(clean["water_cement"].iloc[idx]),
        float(y_cc[idx]),
        float(dfb_wc[idx]),
    )
    for idx in top5_wc
]
table(dfb_rows, ["Row idx", "Age (d)", "w/c", "Strength (MPa)", "DFBETAS(w/c)"], fmt="%.3f")

fit_drop5 = lm.fit(np.delete(X_cc, top5_wc, axis=0), np.delete(y_cc, top5_wc))
se_shift5 = abs(float(fit_cc["coef"][2] - fit_drop5["coef"][2])) / float(fit_cc["se"][2])
print(
    f"\nw/c slope: full sample = {fit_cc['coef'][2]:.3f} +- {fit_cc['se'][2]:.3f} MPa; "
    f"without top-5 DFBETAS rows = {fit_drop5['coef'][2]:.3f} MPa (shift = {se_shift5:.3f} SE)"
)

assert np.all(np.abs(clean["water_cement"].iloc[top5_wc].to_numpy() - 0.50) > 0.08), (
    "Top DFBETAS(w/c) cases must sit near upper or lower edges of the w/c domain"
)
assert se_shift5 < 1.0, f"Dropping top 5 clean specimens should shift w/c slope by < 1.0 SE, got {se_shift5}"

# %% [markdown]
# **Interpretation:** Because $\operatorname{DFBETAS}_{i, 2}$ is proportional to the $2\text{nd}$ coordinate of $(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{x}_i e_{(i)}$ — which by Frisch–Waugh–Lovell scales directly with the residualized lever arm $\tilde{x}_{i, w/c}$ — every one of the five largest $\lvert \operatorname{DFBETAS}_{i, 2} \rvert$ specimens sits near the dry (`w/c <= 0.38`) or wet (`w/c >= 0.62`) boundaries of the mix window. Even when all five extreme-DFBETAS specimens are deleted together, $\hat{\beta}_{w/c}$ shifts by less than one standard error (`0.837 SE`), confirming high structural stability of the $-41.2\text{ MPa}$ water-to-cement sensitivity.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write an explicit $n$ refit loop over the first $25$ rows of cleaned `concrete.csv` that fits $(\mathbf{X}_{(i)}, \mathbf{y}_{(i)})$ without row $i$ and evaluates $t_i = (y_i - \mathbf{x}_i^{\top}\hat{\boldsymbol{\beta}}_{(i)}) / [s_{(i)}\sqrt{1 + \mathbf{x}_i^{\top}(\mathbf{X}_{(i)}^{\top}\mathbf{X}_{(i)})^{-1}\mathbf{x}_i}]$. Prove algebraically via Sherman–Morrison that $1 + \mathbf{x}_i^{\top}(\mathbf{X}_{(i)}^{\top}\mathbf{X}_{(i)})^{-1}\mathbf{x}_i = 1 / (1 - h_{ii})$, and verify numerical agreement with `dg.residuals(fit_cc)["studentized_external"][:25]` to `< 1e-12`.

# %%
t_ext_loop = np.empty(25, dtype=float)
sherman_gap = np.empty(25, dtype=float)
h_full = fit_cc["hat"]

for i_idx in range(25):
    ri = lm.fit(np.delete(X_cc, i_idx, axis=0), np.delete(y_cc, i_idx))
    xi = X_cc[i_idx]
    h_loo = float(xi @ ri["XtX_inv"] @ xi)
    sherman_gap[i_idx] = abs((1.0 + h_loo) - 1.0 / (1.0 - h_full[i_idx]))
    pred_i = float(xi @ ri["coef"])
    t_ext_loop[i_idx] = (y_cc[i_idx] - pred_i) / (ri["sigma"] * math.sqrt(1.0 + h_loo))

t_ext_lib25 = dg.residuals(fit_cc)["studentized_external"][:25]
max_t_diff = float(np.max(np.abs(t_ext_loop - t_ext_lib25)))
max_sm_diff = float(np.max(sherman_gap))

print(f"Max Sherman-Morrison leverage identity gap |(1 + h_(i)) - 1/(1 - h_ii)| = {max_sm_diff:.2e}")
print(f"Max |loop t_ext - dg.residuals t_ext| across 25 LOO refits              = {max_t_diff:.2e}")

assert max_sm_diff < 1e-13, f"Sherman-Morrison leverage identity gap exceeded 1e-13: {max_sm_diff}"
assert max_t_diff < 1e-12, f"Brute-force LOO t_ext diverged from closed-form dg.residuals: {max_t_diff}"

# %%
# Publication figure: (a) Anscombe III OLS vs deleted-OLS & Tukey biweight; (b) DFBETAS(w/c) vs centered w/c lever arm
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

xx3 = np.linspace(3.5, 14.8, 100)
ax1.plot(xx3, fit_ols_all["coef"][0] + fit_ols_all["coef"][1] * xx3, "--", color=COLORS["crimson"], lw=1.6, label=f"Full OLS ($b_1={fit_ols_all['coef'][1]:.3f}$)")
ax1.plot(xx3, fit_ols_drop["coef"][0] + fit_ols_drop["coef"][1] * xx3, color=COLORS["cobalt"], lw=1.8, label=f"Drop #2 / Tukey ($b_1={fit_tukey['coef'][1]:.3f}$)")
keep3 = np.arange(len(x3)) != j_out
ax1.scatter(x3[keep3], y3[keep3], color="#222222", s=26, zorder=3, label="10 inliers")
ax1.scatter([x3[j_out]], [y3[j_out]], marker="D", color=COLORS["crimson"], s=42, zorder=4, label="Outlier ($D_2 = 1.39$)")
ax1.set_xlabel("Predictor $x$ (-)")
ax1.set_ylabel("Response $y$ (-)")
ax1.set_xlim(3.2, 15.0)
ax1.set_ylim(4.5, 13.8)
ax1.legend(loc="upper left", fontsize=7.2)
panel_label(ax1, "(a)", x=0.86, y=0.16)

thresh_dfb = 2.0 / math.sqrt(len(y_cc))
ax2.axhline(0.0, color="#555555", lw=0.9)
ax2.axhline(thresh_dfb, ls="--", color=COLORS["crimson"], lw=0.9, label=rf"$\pm 2/\sqrt{{n}} = \pm {thresh_dfb:.3f}$")
ax2.axhline(-thresh_dfb, ls="--", color=COLORS["crimson"], lw=0.9)
ax2.scatter(clean["water_cement"], dfb_wc, color=COLORS["cerulean"], edgecolor=COLORS["indigo"], linewidths=0.35, alpha=0.72, s=16)
ax2.scatter(clean["water_cement"].iloc[top5_wc], dfb_wc[top5_wc], marker="D", color=COLORS["crimson"], s=28, zorder=4, label="Top 5 |DFBETAS|")
ax2.set_xlabel("Water-to-cement ratio $w/c$ (-)")
ax2.set_ylabel(r"$\mathrm{DFBETAS}_{i, w/c}$ (-)")
ax2.set_xlim(0.33, 0.67)
ax2.set_ylim(-0.39, 0.28)
ax2.legend(loc="lower right", fontsize=7.2)
panel_label(ax2, "(b)", x=0.86, y=0.94)

show_figure(fig, "sol04_anscombe3_and_dfbetas")

# %% [markdown]
# **Interpretation:** Algebraically, letting $\mathbf{A} = \mathbf{X}^{\top}\mathbf{X}$, Sherman–Morrison gives $(\mathbf{A} - \mathbf{x}_i \mathbf{x}_i^{\top})^{-1}\mathbf{x}_i = \mathbf{A}^{-1}\mathbf{x}_i / (1 - h_{ii})$, so $1 + \mathbf{x}_i^{\top}(\mathbf{X}_{(i)}^{\top}\mathbf{X}_{(i)})^{-1}\mathbf{x}_i = 1 + h_{ii}/(1 - h_{ii}) = 1/(1 - h_{ii})$ (`max_sm_diff < 1e-13`). Substituting $y_i - \mathbf{x}_i^{\top}\hat{\boldsymbol{\beta}}_{(i)} = e_i / (1 - h_{ii})$ cancels one factor of $(1 - h_{ii})^{-1/2}$ to yield $t_i = e_i / (s_{(i)}\sqrt{1 - h_{ii}})$, confirming to $10^{-13}$ that an externally studentized residual is simply the Student $t$ out-of-sample prediction test of case $i$ against the model fitted without case $i$. Meanwhile, Figure 1(b) displays the classic bow-tie envelope of $\operatorname{DFBETAS}_{i, w/c}$ across $w/c$: mixes near $w/c = 0.50$ have zero lever arm on the $w/c$ slope regardless of residual size, whereas mixes at $w/c \approx 0.35$ or $0.65$ exert maximum rotational leverage.
