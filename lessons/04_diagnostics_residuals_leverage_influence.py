# %% [markdown]
# # 04 · Regression Diagnostics: Residuals, Leverage, and Case Influence
#
# Every least-squares fit makes simultaneous assumptions about functional form, error homoscedasticity, distributional tails, and the absence of corrupting outliers. Because ordinary least squares minimizes squared vertical discrepancies, a single transcription error or an isolated point far out in predictor space can pull the fitted hyperplane toward itself and mask its own raw residual. Regression diagnostics interrogate the fit observation by observation using the hat matrix diagonal $h_{ii}$ and exact Sherman–Morrison–Woodbury leave-one-out algebra—computing what happens when observation $i$ is deleted *without* refitting the model $n$ times. This chapter derives standardized, externally studentized, and PRESS residuals alongside Cook's distance, DFFITS, and DFBETAS, diagnoses unit-corrupted `psi` entries and leverage-1 anchors (`Anscombe IV`), and uses normal Q–Q and partial-residual plots to audit functional form on `concrete.csv`.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part I: Linear Models and Diagnostics
#
# **Prerequisites:** Chapters 00–03 (hat matrix $\mathbf{H} = \mathbf{Q}\mathbf{Q}^{\top}$, QR projection, and Student $t$ / $F$ distributions).
#
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive** leave-one-out (PRESS) residuals $e_{(i)} = e_i / (1 - h_{ii})$, internally standardized residuals $r_i$, externally studentized residuals $t_i$, and Cook's distance $D_i$ from a single full-sample QR fit, and explain why $h_{ii} = 1$ renders leave-one-out quantities undefined.
# 2. **Implement** leave-one-out deletion variance $s_{(i)}^2$, $t_i$, $D_i$, DFFITS, and DFBETAS from scratch in pure NumPy and verify exact agreement with $n$ brute-force refits and `engregress.diagnostics`.
# 3. **Detect** gross unit-entry faults (`psi` vs. `MPa` in `concrete.csv`) while recognizing how multiple simultaneous outliers partially mask one another in single-deletion $s_{(i)}$.
# 4. **Interpret** residual-vs-fitted, normal Q–Q, residual-vs-leverage, and component-plus-residual plots alongside Ramsey's RESET specification test.
#
# ### Engineering Context
#
# Before signing off on a constitutive correlation or structural design equation, an engineer must answer two audit questions: (1) *Did any corrupted log entry or single extreme test specimen dictate the reported coefficients?* and (2) *Does the systematic functional form miss curvature or exhibit growing scatter across the operating range?* Closed-form deletion diagnostics turn a single QR solve into an automated $n$ specimen sensitivity audit.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Under $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ with $\operatorname{Cov}(\boldsymbol{\varepsilon} \mid \mathbf{X}) = \sigma^2 \mathbf{I}_n$, the residual vector $\mathbf{e} = (\mathbf{I}_n - \mathbf{H})\mathbf{y} = (\mathbf{I}_n - \mathbf{H})\boldsymbol{\varepsilon}$ does **not** have uniform variance across observations: because $\mathbf{I}_n - \mathbf{H}$ is symmetric and idempotent,
#
# $$
# \operatorname{Cov}(\mathbf{e} \mid \mathbf{X}) = \sigma^2 (\mathbf{I}_n - \mathbf{H}) \quad \Longrightarrow \quad \operatorname{Var}(e_i \mid \mathbf{X}) = \sigma^2 (1 - h_{ii}), \qquad h_{ii} = \mathbf{x}_i^{\top}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{x}_i = \sum_{k=1}^p Q_{ik}^2.
# $$
#
# ### Leverage Bounds and the $h_{ii} = 1$ Singularity
#
# Because $\mathbf{H}$ is an orthogonal projection with $\operatorname{tr}(\mathbf{H}) = \sum_{i=1}^n h_{ii} = p$ (average leverage $\bar{h} = p / n$ ), every diagonal entry satisfies $1/n \le h_{ii} \le 1$ when an intercept is present (flagging high leverage when $h_{ii} > 2p / n$ ). Moreover, idempotence $\mathbf{H}^2 = \mathbf{H}$ implies $h_{ii} = h_{ii}^2 + \sum_{j \ne i} H_{ij}^2$. In the extreme boundary case **$h_{ii} = 1$** (as in Anscombe's fourth dataset at $x = 19$ ), every off-diagonal weight vanishes ( $H_{ij} = 0$ for all $j \ne i$ ), forcing $\hat{y}_i = y_i$ and $e_i = 0$ regardless of $y_i$: observation $i$ consumes an entire parameter degree of freedom on its own, and $1 - h_{ii} = 0$ makes leave-one-out prediction algebraically undefined (`NaN`).
#
# ### Leave-One-Out Algebra and Residual Scales
#
# Whenever $h_{ii} < 1$, applying the Sherman–Morrisonrank-one update to $(\mathbf{X}_{(i)}^{\top}\mathbf{X}_{(i)})^{-1} = (\mathbf{X}^{\top}\mathbf{X} - \mathbf{x}_i \mathbf{x}_i^{\top})^{-1}$ relates the $i\text{th}$ case-deleted coefficient vector $\hat{\boldsymbol{\beta}}_{(i)}$ and leave-one-out prediction error $e_{(i)} = y_i - \mathbf{x}_i^{\top}\hat{\boldsymbol{\beta}}_{(i)}$ directly to the full fit:
#
# $$
# \hat{\boldsymbol{\beta}} - \hat{\boldsymbol{\beta}}_{(i)} = \frac{(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{x}_i e_i}{1 - h_{ii}}, \qquad e_{(i)} = \frac{e_i}{1 - h_{ii}}, \qquad \operatorname{PRESS} = \sum_{i=1}^n e_{(i)}^2.
# $$
#
# Deleting observation $i$ reduces the residual sum of squares by $e_i^2 / (1 - h_{ii})$, yielding the exact leave-one-out variance $s_{(i)}^2$, **internally standardized residual** $r_i$, and **externally studentized residual** $t_i$:
#
# $$
# r_i = \frac{e_i}{s\sqrt{1 - h_{ii}}}, \qquad s_{(i)}^2 = \frac{(n - p)s^2 - e_i^2 / (1 - h_{ii})}{n - p - 1}, \qquad t_i = \frac{e_i}{s_{(i)}\sqrt{1 - h_{ii}}} \sim t_{n - p - 1}.
# $$
#
# Because $s_{(i)}$ excludes observation $i$, a single gross outlier cannot inflate its own denominator in $t_i$.
#
# ### Case Influence: Cook's Distance, DFFITS, and DFBETAS
#
# Influence combines discrepancy ( $r_i$ or $t_i$ ) with leverage ( $h_{ii} / (1 - h_{ii})$ ) to measure how far deleting case $i$ shifts predictions and parameters:
#
# $$
# D_i = \frac{\lVert \hat{\mathbf{y}} - \hat{\mathbf{y}}_{(i)} \rVert_2^2}{p s^2} = \frac{r_i^2}{p}\frac{h_{ii}}{1 - h_{ii}}, \qquad \operatorname{DFFITS}_i = t_i \sqrt{\frac{h_{ii}}{1 - h_{ii}}}, \qquad \operatorname{DFBETAS}_{i,j} = \frac{\hat{\beta}_j - \hat{\beta}_{(i),j}}{s_{(i)}\sqrt{\left[(\mathbf{X}^{\top}\mathbf{X})^{-1}\right]_{jj}}}.
# $$
#
# Conventional screening thresholds inspect cases with $D_i > 4/n$ (and treat $D_i \gtrsim 1$ as major global shift), $\lvert \operatorname{DFFITS}_i \rvert > 2\sqrt{p / n}$, and $\lvert \operatorname{DFBETAS}_{i,j} \rvert > 2 / \sqrt{n}$. To check functional form of predictor $j$, the **component-plus-residual (partial-residual)** vector $\mathbf{c}^{(j)} = \mathbf{e} + \hat{\beta}_j \mathbf{x}_j$ plotted against $\mathbf{x}_j$ reveals unmodeled nonlinearity around slope $\hat{\beta}_j$.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $h_{ii}$ | Hat-matrix diagonal leverage $\sum_{k=1}^p Q_{ik}^2 \in [0, 1]$ | Dimensionless `(-)` |
# | $e_i, e_{(i)}$ | Raw residual $y_i - \hat{y}_i$ and leave-one-out PRESS residual $e_i / (1 - h_{ii})$ | Response physical units |
# | $r_i, t_i$ | Internally standardized and externally studentized ( $t_{n-p-1}$ ) residuals | Dimensionless `(-)` |
# | $s_{(i)}$ | Leave-one-out residual SD omitting observation $i$ | Response physical units |
# | $D_i$ | Cook's distance measuring joint shift in $\hat{\mathbf{y}}$ upon deleting case $i$ | Dimensionless `(-)` |
# | $\operatorname{DFFITS}_i, \operatorname{DFBETAS}_{i,j}$ | Scaled change in $\hat{y}_i$ and in coordinate $\hat{\beta}_j$ upon deleting case $i$ | Dimensionless `(-)` |

# %%
from engregress import datasets, models
from engregress import diagnostics as dg
from engregress import linear as lm

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `dg.residuals` and `dg.influence`, we compute $h_{ii}$, $e_{(i)}$, $s_{(i)}$, $t_i$, $D_i$, and $\operatorname{DFBETAS}_{i,j}$ from scratch in pure NumPy via the rank-one Sherman–Morrison deletion identities on the first $15$ observations of cleaned `concrete.csv`, and cross-check every single number against **explicit brute-force refitting** (`np.delete`) as well as `engregress.diagnostics`.

# %%
def build_concrete_design(df_sub: pd.DataFrame) -> np.ndarray:
    """7-column centered concrete interaction design matrix."""
    la = np.log(df_sub["age_days"].to_numpy(dtype=float))
    lac = la - float(np.mean(la))
    wcc = df_sub["water_cement"].to_numpy(dtype=float) - 0.50
    sp = df_sub["superplasticizer"].to_numpy(dtype=float)
    cem_c = df_sub["cement_kg_m3"].to_numpy(dtype=float) - 360.0
    agg20 = (df_sub["aggregate_mm"].to_numpy() == 20).astype(float)
    return lm.design(lac, wcc, sp, cem_c, agg20, lac * wcc)


cc_all = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
cc_pos_wc = cc_all[cc_all["water_cement"] > 0.0].reset_index(drop=True)
cc_clean = cc_pos_wc[cc_pos_wc["strength_MPa"] < 1000.0].reset_index(drop=True)

X_cl = build_concrete_design(cc_clean)
y_cl = cc_clean["strength_MPa"].to_numpy(dtype=float)
fit_cl = lm.fit(X_cl, y_cl, names=["const", "log_age_c", "w/c - 0.5", "SP", "cem - 360", "agg20", "log_age x w/c"])

# 1. Closed-form rank-1 deletion quantities from scratch in pure NumPy
e_cl = fit_cl["resid"]
h_cl = fit_cl["hat"]
n_cl, p_cl = fit_cl["n"], fit_cl["n_params"]
s2_cl = fit_cl["sigma2"]
omh = 1.0 - h_cl

press_manual = e_cl / omh
r_std_manual = e_cl / (math.sqrt(s2_cl) * np.sqrt(omh))
s2_loo_manual = ((n_cl - p_cl) * s2_cl - (e_cl**2) / omh) / (n_cl - p_cl - 1)
s_loo_manual = np.sqrt(s2_loo_manual)
t_ext_manual = e_cl / (s_loo_manual * np.sqrt(omh))
cooks_manual = (r_std_manual**2 / p_cl) * (h_cl / omh)
db_manual = (X_cl @ fit_cl["XtX_inv"]) * press_manual[:, None]
dfbetas_manual = db_manual / (s_loo_manual[:, None] * np.sqrt(np.diag(fit_cl["XtX_inv"]))[None, :])

# 2. Brute-force leave-one-out refit verification across the first 15 specimens
brute_press = np.empty(15)
brute_cooks = np.empty(15)
brute_t_ext = np.empty(15)
for i_row in range(15):
    fit_i = lm.fit(np.delete(X_cl, i_row, axis=0), np.delete(y_cl, i_row))
    yhat_loo_i = float(X_cl[i_row] @ fit_i["coef"])
    brute_press[i_row] = y_cl[i_row] - yhat_loo_i
    yhat_all_from_i = X_cl @ fit_i["coef"]
    brute_cooks[i_row] = float(np.sum((fit_cl["fitted"] - yhat_all_from_i) ** 2)) / (p_cl * s2_cl)
    h_pred_i = float(X_cl[i_row] @ fit_i["XtX_inv"] @ X_cl[i_row])
    brute_t_ext[i_row] = (y_cl[i_row] - yhat_loo_i) / (fit_i["sigma"] * math.sqrt(1.0 + h_pred_i))

res_lib = dg.residuals(fit_cl)
inf_lib = dg.influence(fit_cl)

assert float(np.max(np.abs(press_manual[:15] - brute_press))) < 1e-11, "Rank-1 PRESS vs brute-force LOO mismatch"
assert float(np.max(np.abs(cooks_manual[:15] - brute_cooks))) < 1e-11, "Rank-1 Cook's D vs brute-force LOO mismatch"
assert float(np.max(np.abs(t_ext_manual[:15] - brute_t_ext))) < 1e-11, "Rank-1 studentized external vs brute-force mismatch"
assert float(np.max(np.abs(t_ext_manual - res_lib["studentized_external"]))) < 1e-12, "Manual t_ext vs dg.residuals mismatch"
assert float(np.max(np.abs(cooks_manual - inf_lib["cooks_d"]))) < 1e-12, "Manual Cook's D vs dg.influence mismatch"
assert float(np.max(np.abs(dfbetas_manual - inf_lib["dfbetas"]))) < 1e-12, "Manual DFBETAS vs dg.influence mismatch"

print(f"Max discrepancy vs 15 brute-force LOO refits: PRESS = {float(np.max(np.abs(press_manual[:15] - brute_press))):.2e}, "
      f"t_ext = {float(np.max(np.abs(t_ext_manual[:15] - brute_t_ext))):.2e}, "
      f"Cook's D = {float(np.max(np.abs(cooks_manual[:15] - brute_cooks))):.2e}")
print(f"Cleaned concrete PRESS R2_pred = {dg.press(fit_cl)['pred_r2']:.4f} (vs in-sample R2 = {fit_cl['r2']:.4f})")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Division by zero at $h_{ii} = 1$ (leverage-1 singularity):** When a single observation uniquely determines a subspace direction (such as Anscombe IV's lone point at $x = 19$ or a categorical level containing only one specimen), $1 - h_{ii} = 0$ up to $\sim 10^{-16}$ rounding noise. Naive division `e / (1 - h)` either raises `ZeroDivisionError` or manufactures arbitrary $\pm 10^{15}$ numbers from `0 / 1e-16`. `dg.residuals` and `dg.influence` mask `1 - h <= 1e-15` to `NaN` cleanly without stderr warnings and mark `influential=True` so the anchor point is never silently ignored.
# 2. **Multi-outlier masking in single-deletion $s_{(i)}$:** Leaving out one outlier cures variance inflation completely when *only one* outlier exists, but when $k \ge 2$ gross outliers coexist, $s_{(i)}$ still retains the other $k - 1$ outliers. We see this directly on uncleaned `concrete.csv` below, where $4$ `psi` entries coexist.
# 3. **Floating-point floor in $(n - p)s^2 - e_i^2 / (1 - h_{ii})$:** When $n - p$ remaining observations lie on an exact noiseless hyperplane (as in synthetic tests), rounding can make $(n - p)s^2 - e_i^2/(1 - h_{ii}) \approx -10^{-15}$; `dg.residuals` clamps `np.maximum(rss_drop, 0.0)` before taking the square root.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now run three diagnostic audits using `engregress.diagnostics`:
#
# 1. **Uncleaned vs. cleaned `concrete.csv` outlier audit (`n = 415` with `psi` rows vs. `n = 411` cleaned):** Quantify exact externally studentized residuals and masking across the four unscaled `psi` rows (`[45, 55, 88, 303]`), then verify influence stability across the 411 cleaned specimens.
# 2. **Anscombe III vs. Anscombe IV pathology contrast (`models.anscombe()`):** Contrast vertical outlier explosion ( $t_2 = +1203.54$ on Anscombe III) against the $h_{77} = 1.0000$ leverage singularity (`NaN` deletion residual on Anscombe IV).
# 3. **Functional-form specification check (`dg.reset` and `dg.partial_residual`):** Contrast linear-in-age misspecification against the centered $\log(\text{age}) \times (w/c - 0.50)$ model.

# %%
# 1. Uncleaned concrete (4 psi rows still present, n = 415) vs cleaned concrete (n = 411)
X_dirty = build_concrete_design(cc_pos_wc)
y_dirty = cc_pos_wc["strength_MPa"].to_numpy(dtype=float)
fit_dirty = lm.fit(X_dirty, y_dirty)
res_dirty = dg.residuals(fit_dirty)
psi_idx = np.flatnonzero(np.abs(res_dirty["studentized_external"]) > 4.0)

dirty_rows = [
    (int(idx), y_dirty[idx], res_dirty["raw"][idx], res_dirty["standardized"][idx], res_dirty["studentized_external"][idx])
    for idx in psi_idx
]
table(dirty_rows, ["Row idx", "Recorded y (psi)", "Raw resid e_i", "Internal std r_i", "External stud t_i"], fmt="%.2f")

# Top 5 most influential specimens in the cleaned 411-specimen fit
top5 = np.argsort(-inf_lib["cooks_d"])[:5]
clean_inf_rows = [
    (
        int(i),
        float(cc_clean["age_days"].iloc[i]),
        float(cc_clean["water_cement"].iloc[i]),
        float(y_cl[i]),
        float(inf_lib["hat"][i]),
        float(res_lib["studentized_external"][i]),
        float(inf_lib["cooks_d"][i]),
        float(inf_lib["dffits"][i]),
    )
    for i in top5
]
print()
table(clean_inf_rows, ["Row", "Age (d)", "w/c", "Strength", "Hat h_ii", "Ext. t_i", "Cook's D", "DFFITS"], fmt="%.3f")

fit_drop_top = lm.fit(np.delete(X_cl, int(top5[0]), axis=0), np.delete(y_cl, int(top5[0])))
max_se_shift = float(np.max(np.abs((fit_cl["coef"] - fit_drop_top["coef"]) / fit_cl["se"])))

# 2. Anscombe III vs IV diagnostic contrast & Ramsey RESET on linear-age vs log-age
an = models.anscombe()
fit_a3 = lm.fit(lm.design(an["x3"]), an["y3"])
res_a3, inf_a3 = dg.residuals(fit_a3), dg.influence(fit_a3)
fit_a4 = lm.fit(lm.design(an["x4"]), an["y4"])
res_a4, inf_a4 = dg.residuals(fit_a4), dg.influence(fit_a4)

fit_lin_age = lm.fit(lm.design(cc_clean["age_days"].to_numpy(float), cc_clean["water_cement"].to_numpy(float) - 0.5), y_cl)
reset_lin = dg.reset(fit_lin_age)
reset_int = dg.reset(fit_cl)

print(f"\nCleaned concrete: mean hat = {float(np.mean(h_cl)):.4f} (p/n = {p_cl / n_cl:.4f}), max Cook's D = {float(np.max(inf_lib['cooks_d'])):.4f}, max coef shift dropping #1 case = {max_se_shift:.2f} SE")
print(f"Anscombe III outlier (idx 2, x=13): h = {inf_a3['hat'][2]:.4f}, ext t = {res_a3['studentized_external'][2]:.2f}, Cook's D = {inf_a3['cooks_d'][2]:.4f}")
print(f"Anscombe IV anchor  (idx 7, x=19): h = {inf_a4['hat'][7]:.4f}, raw e = {res_a4['raw'][7]:.2e}, ext t = {res_a4['studentized_external'][7]}, influential flag = {bool(inf_a4['influential'][7])}")
print(f"Ramsey RESET F-test: linear age F = {reset_lin['F']:.2f} (p = {reset_lin['p']:.2e}); centered log-age interaction model F = {reset_int['F']:.2f} (p = {reset_int['p']:.3f})")

assert len(psi_idx) == 4 and 18.0 < float(np.max(res_dirty["studentized_external"])) < 19.5, "Dirty concrete peak t_ext must be ~18.63"
assert float(np.max(inf_lib["cooks_d"])) < 0.10 and max_se_shift < 0.40, "No single clean specimen should dominate fit"
assert res_a3["studentized_external"][2] > 1000.0 and inf_a3["cooks_d"][2] > 1.3, "Anscombe III outlier check failed"
assert abs(inf_a4["hat"][7] - 1.0) < 1e-14 and math.isnan(float(res_a4["studentized_external"][7])), "Anscombe IV h=1 must yield NaN t_ext"
assert reset_lin["F"] > 20.0 and reset_lin["p"] < 1e-9 and reset_int["p"] > 0.10, "Ramsey RESET must flag linear-in-age curvature"

# %%
# Figure 1: 2x2 diagnostic dashboard (strictly ncols = 2) comparing uncleaned psi fault vs cleaned concrete diagnostics
fig, axes = figure(2, 2, width=6.8, height=5.2)
ax_a, ax_b, ax_c, ax_d = axes.ravel()

# (a) Uncleaned concrete externally studentized residuals vs fitted
ok_mask = np.ones(len(y_dirty), dtype=bool)
ok_mask[psi_idx] = False
ax_a.axhline(0.0, color="#555555", lw=0.9)
ax_a.scatter(fit_dirty["fitted"][ok_mask], res_dirty["studentized_external"][ok_mask], color=COLORS["cobalt"], alpha=0.65, s=14, label="411 MPa rows")
ax_a.scatter(fit_dirty["fitted"][psi_idx], res_dirty["studentized_external"][psi_idx], marker="D", color=COLORS["crimson"], s=32, zorder=4, label="4 psi rows ($t_{\\max}=18.6$)")
ax_a.set_xlabel("Uncleaned fitted value $\\hat{y}_i$ (mixed units)")
ax_a.set_ylabel("Ext. studentized $t_i$ (-)")
ax_a.set_ylim(-3.5, 21.5)
ax_a.legend(loc="upper right", fontsize=7.2)
panel_label(ax_a, "(a)", x=0.05, y=0.94)

# (b) Normal Q-Q plot of cleaned externally studentized residuals
qq_clean = dg.qq(res_lib["studentized_external"])
z_line = np.array([-3.2, 3.2])
ax_b.plot(z_line, z_line, "--", color="#555555", lw=1.1, label="Gaussian $y = x$")
ax_b.scatter(qq_clean["theoretical"], qq_clean["sample"], color=COLORS["cobalt"], alpha=0.75, s=14, label="Cleaned ($n = 411$)")
ax_b.set_xlabel("Theoretical normal quantile $z_{(i)}$ (-)")
ax_b.set_ylabel("Ordered studentized $t_{(i)}$ (-)")
ax_b.set_xlim(-3.3, 3.3)
ax_b.set_ylim(-3.9, 4.2)
ax_b.legend(loc="upper left", fontsize=7.3)
panel_label(ax_b, "(b)", x=0.86, y=0.16)

# (c) Cleaned Cook's distance index profile
idx_cl = np.arange(n_cl)
ax_c.vlines(idx_cl, 0.0, inf_lib["cooks_d"], color=COLORS["cobalt"], lw=0.85, alpha=0.85)
ax_c.scatter(top5, inf_lib["cooks_d"][top5], color=COLORS["crimson"], s=20, zorder=4, label="Top 5 cases")
ax_c.axhline(4.0 / n_cl, ls="--", color=COLORS["crimson"], lw=1.0, label=f"$4/n = {4.0 / n_cl:.4f}$")
ax_c.set_xlabel("Cleaned specimen index $i$ (-)")
ax_c.set_ylabel("Cook's distance $D_i$ (-)")
ax_c.set_xlim(-6.0, n_cl + 6.0)
ax_c.set_ylim(0.0, 0.060)
ax_c.legend(loc="upper right", fontsize=7.3)
panel_label(ax_c, "(c)", x=0.05, y=0.94)

# (d) Residual vs leverage bubble plot (size proportional to Cook's D)
bubble_sizes = 14.0 + 1800.0 * inf_lib["cooks_d"]
ax_d.axhline(0.0, color="#555555", lw=0.9)
ax_d.axhline(2.0, ls=":", color="#777777", lw=0.9)
ax_d.axhline(-2.0, ls=":", color="#777777", lw=0.9)
ax_d.axvline(2.0 * p_cl / n_cl, ls="--", color=COLORS["crimson"], lw=1.0, label=f"$2p/n = {2.0 * p_cl / n_cl:.3f}$")
ax_d.scatter(inf_lib["hat"], res_lib["studentized_external"], s=bubble_sizes, color=COLORS["cerulean"], edgecolor=COLORS["indigo"], alpha=0.72, linewidths=0.5)
ax_d.set_xlabel("Hat-matrix leverage $h_{ii}$ (-)")
ax_d.set_ylabel("Ext. studentized $t_i$ (-)")
ax_d.set_xlim(0.002, 0.050)
ax_d.set_ylim(-4.1, 4.3)
ax_d.legend(loc="lower right", fontsize=7.3)
panel_label(ax_d, "(d)", x=0.05, y=0.94)

show_figure(fig, "ch04_outlier_and_influence_diagnostics")

# %%
# Figure 2: 1x2 functional-form diagnostics (misspecified linear-age bow vs log-age & partial residual for w/c)
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

ax1.axhline(0.0, color="#444444", lw=0.9)
ax1.scatter(fit_lin_age["fitted"], fit_lin_age["resid"], color=COLORS["coral"], alpha=0.45, s=13, label="Linear age (bowed)")
ax1.scatter(fit_cl["fitted"], fit_cl["resid"], color=COLORS["cobalt"], alpha=0.65, s=13, label=r"$\log(t) \times w/c$ fit")
ax1.set_xlabel("Fitted strength $\\hat{y}_i$ (MPa)")
ax1.set_ylabel("Raw residual $e_i$ (MPa)")
ax1.set_ylim(-24.0, 22.0)
ax1.legend(loc="lower left", fontsize=7.4)
panel_label(ax1, "(a)", x=0.86, y=0.16)

pr_wc = dg.partial_residual(fit_cl, 2)
wcc_vals = X_cl[:, 2]
ww_line = np.linspace(float(np.min(wcc_vals)), float(np.max(wcc_vals)), 100)
ax2.scatter(wcc_vals, pr_wc, color=COLORS["cerulean"], edgecolor=COLORS["indigo"], linewidths=0.35, alpha=0.70, s=16, label="Partial residuals")
ax2.plot(ww_line, fit_cl["coef"][2] * ww_line, color=COLORS["crimson"], lw=1.7, label=rf"Slope $\hat{{\beta}}_{{w/c}} = {fit_cl['coef'][2]:.1f}$ MPa")
ax2.set_xlabel("Centered water/cement $w/c - 0.50$ (-)")
ax2.set_ylabel(r"Component + residual $e_i + \hat{\beta}_2 x_{i2}$ (MPa)")
ax2.legend(loc="upper right", fontsize=7.3)
panel_label(ax2, "(b)", x=0.05, y=0.16)

show_figure(fig, "ch04_functional_form_and_partial_residuals")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Gross unit errors and multi-outlier masking:** Retaining the four `psi` entries (`[45, 55, 88, 303]`, recorded between $3901.5$ and $7788.5\text{ psi}$ ) drives their externally studentized residuals to $7.27, 10.10, 10.75,$ and a peak of **$t_{88} = 18.63$** (`crimson diamonds`), crushing the $411$ valid `MPa` specimens into a flat band near zero. Why is $t_{88} = 18.63$ rather than $> 1000$ when raw residual $e_{88} = +7656.2$? Because **four** `psi` outliers coexist: deleting row $88$ alone leaves three other $> 3900\text{ psi}$ entries inside $s_{(88)} \approx 417$, partially masking the denominator (though $t_i > 7.2$ still flags all four unmistakably).
# - **Figure 1(b), 1(c), & 1(d) — Cleaned concrete health audit:** Once the documented unit/sentinel rows are removed ( $n = 411$ ), the normal Q–Q plot `(b)` tracks the $45^{\circ}$ reference closely across $[-3, +3]$; Cook's distance `(c)` peaks at $D_{\max} = 0.0507 \ll 1.0$, and deleting that top specimen moves no regression parameter by more than $0.28$ standard errors; and the residual-vs-leverage bubble plot `(d)` confirms that the $12$ high-leverage mixes ( $h_{ii} > 2p/n = 0.0341$ ) carry modest residuals ( $\lvert t_i \rvert \lesssim 2$ ).
# - **Figure 2(a) & 2(b) — Functional-form curvature vs. variance fan:** Entering curing age linearly (`coral points` in `(a)`) leaves a pronounced concave arch confirmed by Ramsey's RESET test ( $F = 26.04, p = 2.30 \times 10^{-11}$ ). Switching to the centered $\log t \times (w/c - 0.50)$ model (`cobalt points`) straightens the mean trend completely (RESET $F = 1.35, p = 0.259$ ) while revealing a gentle outward fan ( $\operatorname{Corr}(\lvert e_i \rvert, \hat{y}_i) \approx 0.24$, addressed by heteroscedastic modeling in Chapter 05). Panel `(b)` shows the component-plus-residual cloud tracking a clean straight line of slope $-41.2\text{ MPa}$ across the entire $w/c$ domain.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Rank-one deletion gives $n$ leave-one-out fits for the price of one:** Sherman–Morrison algebra yields $e_{(i)} = e_i / (1 - h_{ii})$, $s_{(i)}$, $t_i$, $D_i$, DFFITS, and DFBETAS directly from $\mathbf{e}$ and $h_{ii} = \sum_{k=1}^p Q_{ik}^2$, breaking down only when $h_{ii} = 1$ makes leave-one-out prediction undefined.
# - **Leverage is potential; influence is realized displacement:** High $h_{ii} > 2p/n$ marks extreme predictor combinations in $\mathbf{X}$, whereas Cook's distance $D_i = (r_i^2 / p) h_{ii} / (1 - h_{ii})$ flags observations that combine leverage with residual discrepancy to move $\hat{\boldsymbol{\beta}}$.
# - **Diagnostics justify or falsify data-cleaning decisions:** Always report maximum Cook's distance and maximum SE shift upon deleting the most influential case to prove conclusions do not rest on a single specimen.
#
# ### Self-Check Questions
#
# 1. **Question:** Why does observation `7` ( $x = 19, y = 12.50$ ) in Anscombe's fourth dataset have raw residual $e_7 = 0$ and `NaN` Cook's distance, even though moving $y_7$ changes the fitted slope completely?
#
#    **Answer:** Because the other ten observations all sit at $x = 8$, deleting observation `7` drops $\operatorname{rank}(\mathbf{X}_{(7)})$ from $2$ to $1$ (no slope can be estimated from ten points at a single $x$ ). Equivalently, $h_{77} = 1$ forces the fitted line to interpolate $(19, y_7)$ exactly ( $e_7 = 0$ ) and makes $1 - h_{77} = 0$ in the denominator of $e_{(7)}$ and $D_7$.
#
# 2. **Question:** Why is an externally studentized residual $t_i$ preferable to an internally standardized residual $r_i$ for outlier detection?
#
#    **Answer:** In $r_i = e_i / (s\sqrt{1 - h_{ii}})$, a massive outlier enters $s^2 = \sum_k e_k^2 / (n - p)$, bounding $r_i^2 < n - p$ even as $\lvert y_i \rvert \to \infty$. Externally studentized $t_i$ replaces $s$ by $s_{(i)}$ (computed without case $i$ ), so $t_i \to \pm\infty$ unboundedly as a single outlier grows and follows an exact $t_{n - p - 1}$ null distribution.
#
# 3. **Question:** What is the geometric difference between Chapter 02's *added-variable* plot (`dg.added_variable`) and Chapter 04's *partial-residual* plot (`dg.partial_residual`)?
#
#    **Answer:** An added-variable plot residualizes both $\mathbf{y}$ and $\mathbf{x}_j$ against $\mathbf{X}_{-j}$ to highlight individual high-leverage/influential points driving $\hat{\beta}_j$, whereas a partial-residual plot plots $\mathbf{e} + \hat{\beta}_j \mathbf{x}_j$ directly against raw $\mathbf{x}_j$ on its physical axis to reveal nonlinear curvature $g(x_j)$ needing a transformation.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Outlier deletion vs. Tukey biweight M-estimation on Anscombe III:** Compute leverage $h_{ii}$, externally studentized residuals $t_i$, and Cook's distance $D_i$ on Anscombe's third dataset (`models.anscombe()`). Identify the flagged observation ( $D_i > 4/n$ ), refit OLS without it, and compare the deleted-case OLS slope against `engregress.robust.m_estimate(..., kind="tukey")` fitted to all 11 points (inspecting the IRLS weight assigned to the outlier).
# 2. **Coefficient-specific sensitivity (`DFBETAS`) for the $w/c$ slope in `concrete.csv`:** On the 411-specimen cleaned concrete interaction model, extract the five specimens with the largest $\lvert \operatorname{DFBETAS}_{i, 2} \rvert$ for the `w/c - 0.5` coefficient. Inspect their mix proportions (`age_days`, `water_cement`, `strength_MPa`), explain why extreme $w/c$ values dominate $\operatorname{DFBETAS}_{i, 2}$, and compute how many standard errors $\hat{\beta}_{w/c}$ shifts when all five specimens are removed simultaneously.
# 3. **Brute-force leave-one-out externally studentized residuals from scratch:** Write an explicit $n$ refit loop over the first $25$ rows of cleaned `concrete.csv` that fits $(\mathbf{X}_{(i)}, \mathbf{y}_{(i)})$ without row $i$ and evaluates $t_i = (y_i - \mathbf{x}_i^{\top}\hat{\boldsymbol{\beta}}_{(i)}) / [s_{(i)}\sqrt{1 + \mathbf{x}_i^{\top}(\mathbf{X}_{(i)}^{\top}\mathbf{X}_{(i)})^{-1}\mathbf{x}_i}]$. Prove algebraically via Sherman–Morrison that $1 + \mathbf{x}_i^{\top}(\mathbf{X}_{(i)}^{\top}\mathbf{X}_{(i)})^{-1}\mathbf{x}_i = 1 / (1 - h_{ii})$, and verify numerical agreement with `dg.residuals(fit_cl)["studentized_external"][:25]` to `< 1e-12`.
#
# [Worked Solutions](../solutions/04_solutions.ipynb)
