# %% [markdown]
# # Solutions · 19 — Capstone Project: Predicting Concrete Compressive Strength with Calibrated Uncertainty
#
# Worked quantitative solutions to the exercises in [Chapter 19](../notebooks/19_project_concrete_strength.ipynb). Attempt each problem independently before consulting the derivations and verification code below.

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import selection as sel
from engregress import transforms as tr

# %%
cc_raw = pd.read_csv(datasets.path("concrete.csv"), comment="#")
dup_mask = cc_raw.duplicated()
psi_mask = cc_raw.strength_MPa > 1000.0
zero_wc_mask = cc_raw.water_cement == 0.0
NAMES_6 = ["const", "log age", "w/c", "SP", "cement", "20 mm", "log age x w/c"]


def prepare_concrete(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    y_v = df.strength_MPa.to_numpy(float)
    la_v = np.log(df.age_days.to_numpy(float))
    la_bar = float(la_v.mean())
    lac_v = la_v - la_bar
    wcc_v = df.water_cement.to_numpy(float) - 0.50
    X_v = lm.design(
        lac_v,
        wcc_v,
        df.superplasticizer.to_numpy(float),
        df.cement_kg_m3.to_numpy(float) - 360.0,
        (df.aggregate_mm.to_numpy() == 20).astype(float),
        lac_v * wcc_v,
    )
    return X_v, y_v, la_bar


def fit_two_pass_wls(X_mat: np.ndarray, y_vec: np.ndarray, names=None) -> dict:
    r0 = lm.fit(X_mat, y_vec, names)
    r1 = lm.wls(X_mat, y_vec, 1.0 / (r0["fitted"] ** 2), names)
    return lm.wls(X_mat, y_vec, 1.0 / (r1["fitted"] ** 2), names)

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Instead of dropping the four specimens recorded in $\mathrm{psi}$ (`strength_MPa > 1000`), convert them to $\mathrm{MPa}$ by dividing by $145.038\ \mathrm{psi/MPa}$ ( $n = 415$ specimens), refit the two-pass 6-predictor WLS model, and compute $(\hat{\beta}_{\mathrm{conv}} - \hat{\beta}_{\mathrm{drop}}) / \operatorname{SE}_{\mathrm{drop}}$ across all 7 coefficients plus 28-day prediction intervals via `lm.predict`. Assess whether the cleaning decision alters engineering conclusions here and why provenance still dictates documenting both options.

# %%
df_drop = cc_raw[~dup_mask & ~psi_mask & ~zero_wc_mask].copy()
df_conv = cc_raw[~dup_mask & ~zero_wc_mask].copy()
df_conv.loc[df_conv.strength_MPa > 1000.0, "strength_MPa"] /= 145.038

X_drop, y_drop, lam_drop = prepare_concrete(df_drop)
X_conv, y_conv, lam_conv = prepare_concrete(df_conv)

rw_drop = fit_two_pass_wls(X_drop, y_drop, NAMES_6)
rw_conv = fit_two_pass_wls(X_conv, y_conv, NAMES_6)

std_shifts = (rw_conv["coef"] - rw_drop["coef"]) / rw_drop["se"]
coef_comp_rows = [
    (nm, rw_drop["coef"][j], rw_conv["coef"][j], rw_drop["se"][j], std_shifts[j])
    for j, nm in enumerate(NAMES_6)
]
table(coef_comp_rows, ["Term", "Dropped (n=411)", "Converted (n=415)", "SE (dropped)", "(Conv - Drop) / SE"], fmt="%.4f")

x_new_drop = np.array([[1.0, math.log(28.0) - lam_drop, 0.0, 0.0, 0.0, 1.0, 0.0]])
x_new_conv = np.array([[1.0, math.log(28.0) - lam_conv, 0.0, 0.0, 0.0, 1.0, 0.0]])
mu_d = float((x_new_drop @ rw_drop["coef"])[0])
mu_c = float((x_new_conv @ rw_conv["coef"])[0])
p_drop = lm.predict(rw_drop, x_new_drop, weights=1.0 / (mu_d**2))
p_conv = lm.predict(rw_conv, x_new_conv, weights=1.0 / (mu_c**2))

print(
    f"\n28-day standard w/c = 0.50 prediction:\n"
    f"  Dropped   (n = 411): {mu_d:.2f} MPa, 95% PI [{p_drop['pi'][0, 0]:.2f}, {p_drop['pi'][0, 1]:.2f}] MPa\n"
    f"  Converted (n = 415): {mu_c:.2f} MPa, 95% PI [{p_conv['pi'][0, 0]:.2f}, {p_conv['pi'][0, 1]:.2f}] MPa"
)

max_abs_shift_se = float(np.max(np.abs(std_shifts)))
assert len(df_drop) == 411 and len(df_conv) == 415, "Sample counts must be 411 and 415"
assert max_abs_shift_se < 0.50, f"Unit-converted rows should shift coefficients by < 0.50 SE, got {max_abs_shift_se}"
assert abs(mu_d - mu_c) < 0.25, "28-day MPa predictions must agree within 0.25 MPa"

# %% [markdown]
# **Interpretation:** Dividing the four $>1000$ entries (`[5468.0, 3902.0, 7788.5, 5178.0]`) by $145.038$ yields physically ordinary cylinder strengths (`[37.7, 26.9, 53.7, 35.7] MPa`) that shift every slope coefficient by at most $0.16\ \mathrm{SE}$ (and the centered intercept by $0.39\ \mathrm{SE}$ due to the tiny shift in $\overline{\ln t}$ ) and alter the 28-day $w/c = 0.50$ design prediction by only $0.02\ \mathrm{MPa}$ ( $50.47$ vs. $50.49\ \mathrm{MPa}$, 95% PI $[44.23, 56.71]$ vs. $[44.27, 56.71]\ \mathrm{MPa}$ ). While the design office receives identical engineering numbers under either choice here, running and reporting this sensitivity audit is mandatory practice: without laboratory notebook confirmation that the unit error affected *only* the strength column, dropping the four rows remains the conservative primary analysis, and confirming invariance proves the decision did not drive the result.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Using the 411-specimen WLS model, evaluate the formal prediction and 95% single-specimen prediction interval (`lm.predict(..., weights=1.0 / yhat_new**2)`) at $t = 365\ \mathrm{days}$ for a standard $w/c = 0.50, 360\ \mathrm{kg/m^3}, 20\ \mathrm{mm}$ mix without superplasticizer. Compare its unweighted and whitened leverages against the 411-specimen training maxima, explaining physically and geometrically why the 365-day interval cannot be trusted despite benign leverage.

# %%
x_365 = np.array([[1.0, math.log(365.0) - lam_drop, 0.0, 0.0, 0.0, 1.0, 0.0]])
mu_365 = float((x_365 @ rw_drop["coef"])[0])
pred_365 = lm.predict(rw_drop, x_365, weights=1.0 / (mu_365**2))

r_ols_drop = lm.fit(X_drop, y_drop, NAMES_6)
lev_unw_365 = float((x_365 @ r_ols_drop["XtX_inv"] @ x_365.T)[0, 0])
lev_wls_365 = float((x_365 @ rw_drop["XtX_inv"] @ x_365.T)[0, 0] / (mu_365**2))

table(
    [
        ("365-day query (w/c = 0.50)", mu_365, pred_365["pi"][0, 0], pred_365["pi"][0, 1], lev_unw_365, lev_wls_365),
        ("411-specimen training maximum", float(y_drop.max()), math.nan, math.nan, float(r_ols_drop["hat"].max()), float(rw_drop["hat"].max())),
    ],
    ["Benchmark Point", "Strength (MPa)", "95% PI lo", "95% PI hi", "Unweighted hat h_00", "Whitened WLS hat"],
    fmt="%.4f",
)
print(
    f"\nRaw age comparison: query t = 365 d vs tested [3, 90] d (4.06x beyond max age), "
    f"yet ln(365) = {math.log(365.0):.2f} vs ln(90) = {math.log(90.0):.2f}"
)

assert lev_unw_365 < float(r_ols_drop["hat"].max()), "Unweighted leverage at 365 d sits below training max hat"
assert lev_wls_365 < float(rw_drop["hat"].max()), "Whitened leverage at 365 d sits well below training max hat"

# %% [markdown]
# **Interpretation:** At $t = 365\ \mathrm{days}$ — more than four times the oldest tested curing age ( $90\ \mathrm{days}$ ) — the algebraic formula prints a narrow, authoritative-looking prediction of $79.7\ \mathrm{MPa}$ with 95% PI $[69.8, 89.5]\ \mathrm{MPa}$. Physically, Portland cement clinker hydration approaches an asymptotic degree-of-hydration ceiling once unhydrated cement grains are exhausted, whereas $\beta_0 + \beta_a \ln t$ diverges unboundedly as $t \to \infty$; the data contain zero evidence about whether logarithmic growth persists past $90\ \mathrm{days}$. Geometrically, neither unweighted leverage ( $0.0235 < 0.0329$ ) nor whitened WLS leverage ( $0.0080 < 0.0442$ ) sounds an alarm because (1) $\ln(365) - \overline{\ln t} = 2.92$ is less than twice $\ln(90) - \overline{\ln t} = 1.52$ while all other centered covariates sit right at zero ( $w/c = 0.50, \mathrm{cement} = 360$ ), and (2) WLS divides new-point leverage by $\hat{y}_{365}^2 \approx 6347\ \mathrm{MPa}^2$. Prediction intervals quantify parameter-plus-noise uncertainty *assuming the functional form holds*; domain validity must be enforced on raw physical variables.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a self-contained 5-fold weighted cross-validation function `weighted_cv_rel(X, y, k=5, rng=R(0))` that fits two-pass WLS ( $w_i = 1 / \hat{y}_i^2$ ) inside each training fold and scores out-of-fold relative root-mean-squared error $\sqrt{\operatorname{mean}(((y_{\mathrm{test}} - \hat{y}_{\mathrm{test}}) / \hat{y}_{\mathrm{test}})^2)}$ alongside fold-RMSE standard errors. Compare the 6-predictor `log(age) x w/c` model ( $p = 7$ ) against a flexible natural-cubic-spline interaction model `tr.natural_spline(age, [7, 28, 56], boundary=(3, 90))` crossed with $w/c$ ( $p = 13$ ) and apply the 1-SE parsimony principle.

# %%
age_raw = df_drop.age_days.to_numpy(float)
wcc_drop = df_drop.water_cement.to_numpy(float) - 0.50
NS_age = tr.natural_spline(age_raw, knots=[7.0, 28.0, 56.0], boundary=(3.0, 90.0))
X_spline = lm.design(
    NS_age,
    wcc_drop,
    df_drop.superplasticizer.to_numpy(float),
    df_drop.cement_kg_m3.to_numpy(float) - 360.0,
    (df_drop.aggregate_mm.to_numpy() == 20).astype(float),
    NS_age * wcc_drop[:, None],
)


def weighted_cv_rel(X_mat: np.ndarray, y_vec: np.ndarray, k: int = 5, rng=None) -> dict:
    folds = sel.kfold_indices(len(y_vec), k, rng if rng is not None else R(0))
    fold_rel_mse = np.empty(k)
    all_rel_sq = np.empty(len(y_vec))
    for f_i, te_f in enumerate(folds):
        tr_f = np.setdiff1d(np.arange(len(y_vec)), te_f)
        rw_tr = fit_two_pass_wls(X_mat[tr_f], y_vec[tr_f])
        pred_f = X_mat[te_f] @ rw_tr["coef"]
        rel_sq = ((y_vec[te_f] - pred_f) / pred_f) ** 2
        all_rel_sq[te_f] = rel_sq
        fold_rel_mse[f_i] = float(np.mean(rel_sq))
    fold_rel_rmse = np.sqrt(fold_rel_mse)
    return {
        "rel_mse": float(np.mean(all_rel_sq)),
        "se_mse": float(np.std(fold_rel_mse, ddof=1) / math.sqrt(k)),
        "rel_rmse": float(math.sqrt(np.mean(all_rel_sq))),
        "se_rmse": float(np.std(fold_rel_rmse, ddof=1) / math.sqrt(k)),
    }


wcv_log = weighted_cv_rel(X_drop, y_drop, k=5, rng=R(0))
wcv_spl = weighted_cv_rel(X_spline, y_drop, k=5, rng=R(0))

chosen_par = sel.one_se_rule(
    [X_drop.shape[1], X_spline.shape[1]],
    [wcv_log["rel_mse"], wcv_spl["rel_mse"]],
    [wcv_log["se_mse"], wcv_spl["se_mse"]],
)

table(
    [
        ("Parametric log(age) x w/c WLS", X_drop.shape[1], 100.0 * wcv_log["rel_rmse"], 100.0 * wcv_log["se_rmse"]),
        ("Natural-spline age x w/c WLS", X_spline.shape[1], 100.0 * wcv_spl["rel_rmse"], 100.0 * wcv_spl["se_rmse"]),
    ],
    ["Candidate Model (5-fold weighted CV)", "Parameters p", "Relative RMSE (%)", "SE_RMSE (%)"],
    fmt="%.3f",
)
print(f"\n1-SE rule selected parameter count: p = {chosen_par} (irreducible laboratory CV ~ 6.16%)")

assert chosen_par == 7, f"1-SE rule must select the parsimonious 7-parameter log-age model, got p = {chosen_par}"
assert wcv_log["rel_rmse"] <= wcv_spl["rel_rmse"] + wcv_spl["se_rmse"], "Log-age model must beat or tie spline within 1 SE"

# %%
# Publication figure summarizing Exercise 1 (psi sensitivity shifts) and Exercise 2 (365-day extrapolation beyond 90 d)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

y_idx = np.arange(len(NAMES_6))
ax1.axvline(0.0, color="#333333", lw=0.9)
ax1.axvspan(-0.5, 0.5, color=COLORS["ice"], alpha=0.85, label=r"$\pm 0.5\,\mathrm{SE}$ insensitivity zone")
ax1.barh(y_idx, std_shifts, height=0.52, color=COLORS["cobalt"], label="Converted vs dropped")
ax1.set_yticks(y_idx)
ax1.set_yticklabels(NAMES_6, fontsize=8.0)
ax1.set_xlabel(r"Standardized shift $(\hat{\beta}_{\mathrm{conv}} - \hat{\beta}_{\mathrm{drop}}) / \mathrm{SE}$ (-)")
ax1.set_xlim(-0.60, 0.68)
ax1.set_ylim(-0.6, 7.25)
ax1.legend(loc="upper right", fontsize=6.8)
panel_label(ax1, "(a)", x=0.04, y=0.95)

t_valid = np.linspace(3.0, 90.0, 120)
t_extrap = np.linspace(90.0, 365.0, 140)
for t_seg, ls_seg, fill_col, line_col, lbl_seg in (
    (t_valid, "-", COLORS["ice"], COLORS["cobalt"], "Validated [3, 90] d ($w/c=0.5$)"),
    (t_extrap, "--", COLORS["peach"], COLORS["crimson"], "Extrapolated (90-365 d)"),
):
    X_seg = lm.design(
        np.log(t_seg) - lam_drop,
        np.zeros_like(t_seg),
        np.zeros_like(t_seg),
        np.zeros_like(t_seg),
        np.ones_like(t_seg),
        np.zeros_like(t_seg),
    )
    mu_seg = X_seg @ rw_drop["coef"]
    p_seg = lm.predict(rw_drop, X_seg, weights=1.0 / (mu_seg**2))
    ax2.fill_between(t_seg, p_seg["pi"][:, 0], p_seg["pi"][:, 1], color=fill_col, alpha=0.85)
    ax2.plot(t_seg, p_seg["mean"], ls=ls_seg, color=line_col, lw=1.7, label=lbl_seg)

ax2.axvline(90.0, ls=":", color="#333333", lw=1.1)
ax2.scatter([365.0], [mu_365], color=COLORS["crimson"], marker="D", s=32, zorder=5)
ax2.set_xscale("log")
ax2.set_xlabel("Curing age $t$ (days, log scale)")
ax2.set_ylabel("Predicted strength (MPa)")
ax2.set_xlim(2.6, 420.0)
ax2.set_ylim(10.0, 94.0)
ax2.legend(loc="upper left", fontsize=7.0)
panel_label(ax2, "(b)", x=0.86, y=0.16)

show_figure(fig, "sol19_psi_sensitivity_and_extrapolation")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:** Scored on out-of-fold relative root-mean-squared error — the exact homoscedastic loss induced by constant-CV testing noise — the 7-parameter `log(age) x w/c` WLS model achieves $6.231 \pm 0.145\%$ (right at the $6.0\%$ laboratory noise floor), whereas doubling the parameter count to $p = 13$ with natural cubic splines in `age x w/c` degrades out-of-fold relative error slightly to $6.305 \pm 0.148\%$. Both minimum-CV and `sel.one_se_rule` select the physical 7-parameter logarithmic hydration law. Figure 1(a) visually confirms that converting versus dropping the four `psi` records perturbs all 7 parameters by less than $0.40\ \mathrm{SE}$, while Figure 1(b) illustrates the unvalidated logarithmic climb from $90$ to $365\ \mathrm{days}$ despite low hat-matrix leverage.
