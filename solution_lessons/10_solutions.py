# %% [markdown]
# # Solutions · 10 — Ridge, Lasso, and the Elastic Net
#
# Worked quantitative solutions to the exercises in [Chapter 10](../notebooks/10_ridge_lasso_and_elastic_net.ipynb). Attempt each derivation and implementation independently before inspecting the verification code below.

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import multivariate as mv
from engregress import regularized as rg
from engregress import selection as sel

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Load `concrete.csv`, remove duplicate rows, psi-unit faults (`strength_MPa >= 1000`), and missing water-cement entries (`water_cement <= 0`), and form the eight candidate predictors (`log age`, `w/c`, `SP`, `cement`, `20 mm`, `age x w/c`, `w/c^2`, `age^2`). Compute `rg.path` with `standardize=True` and `standardize=False`, list the variable entry order along each path, and explain quantitatively why unstandardised penalisation distorts selection.

# %%
cc_raw = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
cc = cc_raw[(cc_raw["strength_MPa"] < 1000.0) & (cc_raw["water_cement"] > 0.0)]

y_cc = cc["strength_MPa"].to_numpy(float)
la = np.log(cc["age_days"].to_numpy(float))
la = la - la.mean()
wcc = cc["water_cement"].to_numpy(float) - 0.50

cand_dict = {
    "log age": la,
    "w/c": wcc,
    "SP": cc["superplasticizer"].to_numpy(float),
    "cement": cc["cement_kg_m3"].to_numpy(float) - 360.0,
    "20 mm": (cc["aggregate_mm"] == 20).to_numpy(float),
    "age x w/c": la * wcc,
    "w/c^2": wcc**2,
    "age^2": la**2,
}
names_cc = list(cand_dict.keys())
X_cc = np.column_stack(list(cand_dict.values()))

scale_rows = [(nm, float(X_cc[:, j].std(ddof=0)), float(lm.fit(lm.add_constant(X_cc), y_cc)["coef"][j + 1])) for j, nm in enumerate(names_cc)]
table(scale_rows, ["Predictor", "Column SD s_j", "Full OLS slope b_j"], fmt="%.4f")

entry_orders = {}
for std_flag in (True, False):
    pth = rg.path(X_cc, y_cc, alpha=1.0, n_lams=80, ratio=1e-4, standardize=std_flag)
    order = []
    for coef_vec in pth["coefs"][:, 1:]:
        for j in np.flatnonzero(coef_vec != 0.0):
            if names_cc[j] not in order:
                order.append(names_cc[j])
    entry_orders[std_flag] = order
    print(f"\nstandardize={str(std_flag):<5} entry order: {order}")

assert entry_orders[False][0] == "cement", f"Unstandardised path must enter 'cement' first, got {entry_orders[False][0]}"
assert entry_orders[True][0] in ("log age", "w/c"), f"Standardised path must enter primary strength driver first, got {entry_orders[True][0]}"
assert entry_orders[True] != entry_orders[False], "Standardised and unstandardised entry sequences must differ"

# %% [markdown]
# **Interpretation:** Examining the column standard deviations explains the distortion immediately. Under `standardize=False`, the first variable to enter at $\lambda_{\max} = \max_j \lvert \mathbf{x}_{c,j}^{\top}\mathbf{y}_c \rvert / n$ is the predictor with the largest raw inner product $\lvert \operatorname{Cov}(x_j, y) \rvert = s_{x,j} s_y \lvert r_{x_j, y} \rvert$. Because `cement` spans $\pm 80\text{ kg m}^{-3}$ ( $s_{x,\mathrm{cement}} = 54.98\text{ kg m}^{-3}$, OLS slope $\hat{\beta} = 0.0215\text{ MPa m}^3\text{ kg}^{-1}$ ), a small physical effect requires a tiny coefficient $\lvert \hat{\beta}_j \rvert$ that suffers almost zero $\ell_1$ penalty $\lambda \lvert \beta_j \rvert$, entering *first* ahead of `log age` and `w/c`. Conversely, `w/c` varies over $\pm 0.15$ ( $s_{x,\mathrm{w/c}} = 0.0859$, OLS slope $\hat{\beta} = -41.23\text{ MPa}$ ), so its large numerical slope is heavily penalised and delayed until fourth place. Standardising every column to unit variance ( $s_{x,j} = 1$ ) ranks entry by pure correlation $\lvert r_{x_j, y} \rvert$, placing `log age` and `w/c` first where physical mix mechanics belong.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Across 10 independent 70/30 train/test splits (`R(0)` through `R(9)`) of the 78 non-saturated NIR spectra in `spectra.csv`, compare held-out `conc_A` test RMSE for GCV ridge (`rg.ridge_gcv`), cross-validated lasso (`rg.lasso`), and 3-component partial least squares (`mv.pls`). Report the mean and sample standard deviation of test RMSE across splits and assess whether split-to-split variability dominates method differences.

# %%
sp_df = pd.read_csv(datasets.path("spectra.csv"), comment="#")
A_all = sp_df.filter(like="a1").to_numpy(float)
ok_sp = A_all.max(axis=1) < 0.9 - 1e-9
A_sp, cA_sp = A_all[ok_sp], sp_df["conc_A"].to_numpy(float)[ok_sp]

rmse_splits = {"Ridge (GCV)": [], "Lasso (CV)": [], "PLS (3 comp.)": []}
for split_id in range(10):
    tr_i, te_i = sel.train_test_split(len(cA_sp), 0.30, R(split_id))
    Atr, ytr, Ate, yte = A_sp[tr_i], cA_sp[tr_i], A_sp[te_i], cA_sp[te_i]

    fit_r = rg.ridge_gcv(Atr, ytr)["fit"]
    rmse_splits["Ridge (GCV)"].append(float(np.sqrt(np.mean((yte - lm.add_constant(Ate) @ fit_r["coef"]) ** 2))))

    lams_l = rg.lambda_max(Atr, ytr, alpha=1.0) * np.logspace(0.0, -1.85, 12)
    lam_l = rg.cv_penalty(Atr, ytr, lams_l, alpha=1.0, k=3, rng=R(100 + split_id))["lam_min"]
    fit_l = rg.lasso(Atr, ytr, lam_l)
    rmse_splits["Lasso (CV)"].append(float(np.sqrt(np.mean((yte - lm.add_constant(Ate) @ fit_l["coef"]) ** 2))))

    fit_pls = mv.pls(Atr, ytr, 3)
    pred_pls = fit_pls["intercept"] + Ate @ fit_pls["coef"]
    rmse_splits["PLS (3 comp.)"].append(float(np.sqrt(np.mean((yte - pred_pls) ** 2))))

summary_sp = [
    (m_name, float(np.mean(vals)), float(np.std(vals, ddof=1)), float(np.min(vals)), float(np.max(vals)))
    for m_name, vals in rmse_splits.items()
]
table(summary_sp, ["Method (10 splits)", "Mean RMSE (g/L)", "SD across splits", "Min RMSE", "Max RMSE"], fmt="%.4f")

for m_name, vals in rmse_splits.items():
    assert float(np.mean(vals)) < 0.12, f"{m_name} mean test RMSE unexpectedly high: {np.mean(vals):.4f}"

# %% [markdown]
# **Interpretation:** Across the 10 random 70/30 splits, all three regularised / latent-variable methods achieve held-out prediction accuracy between $0.015$ and $0.045\text{ g L}^{-1}$ — comparable to the inherent baseline-drift and detector-noise floor of `spectra.csv`. Notice that the pairwise difference between Ridge, Lasso, and 3-component PLS is comparable to or smaller than the split-to-split standard deviation ( $\approx 0.004\text{–}0.008\text{ g L}^{-1}$ ), demonstrating why single-split rankings should never be over-interpreted without repeated resampling.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a pure-NumPy function using `np.linalg.svd` that evaluates standardised ridge coefficients $\tilde{\boldsymbol{\beta}}(\lambda)$, original-scale coefficients $\hat{\boldsymbol{\beta}}(\lambda)$, effective degrees of freedom $\operatorname{df}(\lambda) = 1 + \sum_j s_j^2/(s_j^2 + \lambda)$, and $\operatorname{GCV}(\lambda)$ across $\lambda \in [10^{-2}, 10^4]$ on the eight-predictor concrete matrix, verifying agreement with `rg.ridge` to $10^{-12}$ and plotting $\operatorname{df}(\lambda)$ alongside $\operatorname{GCV}(\lambda)$.

# %%
def ridge_grid_svd(X: np.ndarray, y: np.ndarray, lams: np.ndarray) -> dict:
    """Vectorised SVD ridge path returning coef_std, coef, df (with intercept), and GCV."""
    mx, my = X.mean(axis=0), float(y.mean())
    sx = X.std(axis=0, ddof=0)
    Xs = (X - mx) / sx
    yc = y - my
    n = len(y)
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    uty = U.T @ yc

    # Broadcast over lambda grid: shape (n_lams, r)
    lams = np.asarray(lams, float)
    filt = s[None, :] / (s[None, :] ** 2 + lams[:, None])
    b_std_all = (filt * uty[None, :]) @ Vt
    slopes_all = b_std_all / sx[None, :]
    intercepts = my - slopes_all @ mx
    coefs_all = np.column_stack([intercepts, slopes_all])

    df_all = 1.0 + np.sum((s[None, :] ** 2) / (s[None, :] ** 2 + lams[:, None]), axis=1)
    fitted_all = b_std_all @ Xs.T + my
    rss_all = np.sum((y[None, :] - fitted_all) ** 2, axis=1)
    gcv_all = (rss_all / n) / (1.0 - df_all / n) ** 2
    return {"lams": lams, "coef_std": b_std_all, "coef": coefs_all, "df": df_all, "gcv": gcv_all}


lam_sweep = np.logspace(-2, 4, 85)
man_sweep = ridge_grid_svd(X_cc, y_cc, lam_sweep)
ref_list = [rg.ridge(X_cc, y_cc, float(lv)) for lv in lam_sweep]

max_std_err = max(float(np.max(np.abs(man_sweep["coef_std"][i] - ref_list[i]["coef_std"]))) for i in range(len(lam_sweep)))
max_coef_err = max(float(np.max(np.abs(man_sweep["coef"][i] - ref_list[i]["coef"]))) for i in range(len(lam_sweep)))
max_df_err = max(abs(float(man_sweep["df"][i]) - ref_list[i]["df"]) for i in range(len(lam_sweep)))
max_gcv_err = max(abs(float(man_sweep["gcv"][i]) - ref_list[i]["gcv"]) for i in range(len(lam_sweep)))

i_best = int(np.argmin(man_sweep["gcv"]))
print(f"Max discrepancy across 85-point grid: coef_std = {max_std_err:.2e}, coef = {max_coef_err:.2e}, df = {max_df_err:.2e}, GCV = {max_gcv_err:.2e}")
print(f"GCV-optimal concrete ridge: lambda* = {lam_sweep[i_best]:.4f}, df(lambda*) = {man_sweep['df'][i_best]:.3f} (full OLS df = {X_cc.shape[1] + 1}), min GCV = {man_sweep['gcv'][i_best]:.4f}")

assert max_std_err < 1e-12 and max_coef_err < 1e-12, "SVD ridge coefficients diverged from rg.ridge"
assert max_df_err < 1e-12 and max_gcv_err < 1e-11, "SVD ridge df/GCV diverged from rg.ridge"

# %%
# Publication figure: 10-split chemometric RMSE comparison (Ex 2) and SVD Ridge df / GCV curves (Ex 3)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

method_labels = ["Ridge\n(GCV)", "Lasso\n(CV)", "PLS\n(3 comp.)"]
method_keys = ["Ridge (GCV)", "Lasso (CV)", "PLS (3 comp.)"]
cols_ex2 = palette(3)
for idx, (m_key, col) in enumerate(zip(method_keys, cols_ex2)):
    vals = np.array(rmse_splits[m_key])
    jitter = np.linspace(-0.10, 0.10, len(vals))
    ax1.scatter(np.full_like(vals, idx) + jitter, vals, s=22, color=col, alpha=0.82, zorder=3)
    mu_v, sd_v = float(np.mean(vals)), float(np.std(vals, ddof=1))
    ax1.errorbar(idx, mu_v, yerr=sd_v, fmt="D", color="#111111", ms=4.5, lw=1.2, capsize=3.5, zorder=4)

ax1.set_xticks(range(3))
ax1.set_xticklabels(method_labels, fontsize=8.4)
ax1.set_ylabel(r"Held-out test RMSE for $c_A$ ($\mathrm{g\ L^{-1}}$)")
ax1.set_ylim(0.008, 0.068)
panel_label(ax1, "(a)", x=0.04, y=0.95)

ax2.plot(lam_sweep, man_sweep["gcv"], color=COLORS["cobalt"], lw=1.7, label=r"$\mathrm{GCV}(\lambda)$ ($\mathrm{MPa}^2$)")
ax2.axvline(lam_sweep[i_best], ls="--", color=COLORS["crimson"], lw=1.1, label=rf"$\lambda^{{\ast}} = {lam_sweep[i_best]:.2f}$")
ax2.set_xscale("log")
ax2.set_xlabel(r"Ridge penalty $\lambda$ (-)")
ax2.set_ylabel(r"$\mathrm{GCV}(\lambda)$ ($\mathrm{MPa}^2$)", color=COLORS["cobalt"])

ax2_r = ax2.twinx()
ax2_r.plot(lam_sweep, man_sweep["df"], "-.", color=COLORS["carmine"], lw=1.4, label=r"$\mathrm{df}(\lambda)$")
ax2_r.set_ylabel(r"Effective $\mathrm{df}(\lambda)$ (-)", color=COLORS["carmine"])
ax2_r.set_ylim(0.5, 9.8)
ax2.legend(loc="center left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.04, y=0.76)

show_figure(fig, "sol10_spectra_splits_and_svd_gcv")

# %% [markdown]
# **Interpretation:** In Figure 1(a), the black diamonds and error bars ( $\text{mean} \pm 1\text{ SD}$ over 10 splits) confirm low test RMSE across Ridge ( $0.0194 \pm 0.0025\text{ g L}^{-1}$ ), 3-component PLS ( $0.0157 \pm 0.0038\text{ g L}^{-1}$ ), and sparse Lasso ( $0.0432 \pm 0.0052\text{ g L}^{-1}$ ). In Figure 1(b), the thin SVD factorisation computes all 85 penalty values without a single matrix inversion: as $\lambda$ increases from $10^{-2}$ to $10^4$, effective degrees of freedom decay smoothly from $\operatorname{df} \approx 9.0$ ( $1$ intercept $+ 8$ slopes) toward $1.0$, while $\operatorname{GCV}(\lambda)$ identifies the mild optimal shrinkage $\lambda^{\ast} \approx 0.27$ before underfitting sets in above $\lambda > 20$.
