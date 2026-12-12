# %% [markdown]
# # 09 · Model Selection, Cross-Validation, and Post-Selection Inference
#
# Appending any linearly independent column to a design matrix $\mathbf{X}$ expands its column space and can never increase the in-sample residual sum of squares $\mathrm{RSS}$. In-sample fit alone would therefore always select the most saturated model available, fitting measurement noise and degrading out-of-sample predictions. Principled model selection estimates out-of-sample risk either analytically — penalizing $\mathrm{RSS}$ or log-likelihood by parameter count $p$ via adjusted $R^2$, Mallows' $C_p$, AIC, and BIC (`sel.criteria`, `sel.best_subset`, `sel.stepwise`) — or directly by held-out resampling via $k$ fold and PRESS leave-one-out cross-validation (`sel.cross_validate`, `sel.loocv`, `sel.one_se_rule`). This chapter unifies these tools under the bias–variance decomposition (`sel.bias_variance`) and demonstrates why testing hypotheses on the same dataset used to select predictors severely inflates false-discovery rates unless sample splitting (`sel.train_test_split`) is enforced.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part II: Assumptions, Structure, and Selection
# **Prerequisites:** Chapters 02–04 (Multiple Regression, Nested $F$ Tests, Leverage, and PRESS Residuals).
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Formulate** adjusted $R^2$, Mallows' $C_p$, AIC, and BIC from unified complexity-penalty principles and compare their selection behavior across exhaustive (`sel.best_subset`) and greedy (`sel.stepwise`) searches.
# 2. **Derive** and verify the Sherman–Morrison–Woodbury PRESS shortcut $\hat{e}_{(i)} = \hat{e}_i / (1 - h_{ii})$ that computes exact $n$ fold leave-one-out OLS cross-validation from a single QR factorization (`sel.loocv`).
# 3. **Apply** $k$ fold cross-validation (`sel.cross_validate`) and the parsimonious 1-SE rule (`sel.one_se_rule`) consistently on the mean-squared-error scale while reporting physical-unit $\mathrm{RMSE} \pm \mathrm{SE}_{\mathrm{RMSE}}$.
# 4. **Quantify** the bias–variance trade-off (`sel.bias_variance`) and prevent Freedman's post-selection $p$ value inflation via held-out validation splits (`sel.train_test_split`).
#
# ### Engineering Context
#
# Suppose a concrete technologist starts with the six established physical terms on `concrete.csv` ( $\ln\text{age}$, $w/c$, superplasticizer, cement content, aggregate size, and $\ln\text{age} \times w/c$ ) and tests four plausible candidate additions: quadratic curvature in water-to-cement ratio and log-age ( $(w/c)^2$, $(\ln\text{age})^2$ ) plus two uninformative batch covariates (`noise1`, `noise2`). We need a reproducible protocol that recovers parsimonious predictive equations, quantifies fold-to-fold uncertainty in $\mathrm{MPa}$, and avoids reporting illusory significance on data-mined terms.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# ### The Bias–Variance Decomposition of Out-of-Sample Prediction Error
#
# Let $y_0 = f(\mathbf{x}_0) + e_0$ be a fresh observation at $\mathbf{x}_0$ with $\mathbb{E}[e_0] = 0$ and $\operatorname{Var}(e_0) = \sigma^2$, independent of the training sample $\mathcal{D}$ used to fit $\hat{f}_{\mathcal{D}}(\mathbf{x}_0)$. Expanding $\mathbb{E}_{\mathcal{D}, e_0}\left[(y_0 - \hat{f}_{\mathcal{D}}(\mathbf{x}_0))^2\right]$ yields three non-negative components:
#
# $$
# \operatorname{MSE}(\mathbf{x}_0) = \underbrace{\left(\mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(\mathbf{x}_0)] - f(\mathbf{x}_0)\right)^2}_{\operatorname{Bias}^2(\mathbf{x}_0)} + \underbrace{\mathbb{E}_{\mathcal{D}}\left[\left(\hat{f}_{\mathcal{D}}(\mathbf{x}_0) - \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(\mathbf{x}_0)]\right)^2\right]}_{\operatorname{Var}(\mathbf{x}_0)} + \underbrace{\sigma^2}_{\text{irreducible noise}}.
# $$
#
# For a correctly specified $p$ parameter linear model averaged over the $n$ training design points, $\frac{1}{n}\sum_{i=1}^n \operatorname{Var}(\mathbf{x}_i^{\top}\hat{\boldsymbol{\beta}}) = \frac{\sigma^2}{n}\operatorname{tr}(\mathbf{H}) = \frac{p}{n}\sigma^2$, whereas average in-sample residual energy $\mathbb{E}[\mathrm{RSS}/n] = \frac{n - p}{n}\sigma^2$ underestimates out-of-sample risk by $\frac{2p}{n}\sigma^2$.
#
# ### Penalized In-Sample Selection Criteria
#
# Adding back an optimism penalty for model dimension $p$ (counting the intercept) produces four classical criteria:
#
# $$
# C_p = \frac{\mathrm{RSS}}{\hat{\sigma}_{\mathrm{full}}^2} - n + 2p, \qquad \bar{R}^2 = 1 - \frac{\mathrm{RSS} / (n - p)}{\mathrm{TSS} / (n - 1)},
# $$
#
# $$
# \mathrm{AIC} = -2\ell_{\max} + 2p = n\left[\ln\left(\frac{2\pi \mathrm{RSS}}{n}\right) + 1\right] + 2p, \qquad \mathrm{BIC} = -2\ell_{\max} + p\ln n,
# $$
#
# where $\hat{\sigma}_{\mathrm{full}}^2$ is the unbiased residual variance of the full candidate model (`engregress` follows the `statsmodels` convention of counting $p$ regression coefficients in AIC and BIC). For $n \ge 8$, $\ln n > 2$, so BIC imposes a heavier per-parameter penalty than AIC and $C_p$ and achieves **model-selection consistency** as $n \to \infty$, whereas AIC and $C_p$ target minimax prediction risk.
#
# ### Exact PRESS Leave-One-Out Identity, $k$ Fold CV, and the 1-SE Rule
#
# Let $\hat{\boldsymbol{\beta}}_{(-i)}$ denote the OLS vector fitted after deleting row $(\mathbf{x}_i^{\top}, y_i)$. Applying the Sherman–Morrison rank-1 update to $(\mathbf{X}^{\top}\mathbf{X} - \mathbf{x}_i \mathbf{x}_i^{\top})^{-1}$ shows that the exact out-of-sample leave-one-out residual $\hat{e}_{(i)} = y_i - \mathbf{x}_i^{\top}\hat{\boldsymbol{\beta}}_{(-i)}$ requires **zero refitting**:
#
# $$
# \hat{e}_{(i)} = \frac{y_i - \mathbf{x}_i^{\top}\hat{\boldsymbol{\beta}}}{1 - h_{ii}} = \frac{\hat{e}_i}{1 - h_{ii}}, \qquad \mathrm{LOOCV\ MSE} = \frac{1}{n}\sum_{i=1}^n \left(\frac{\hat{e}_i}{1 - h_{ii}}\right)^2 = \frac{\mathrm{PRESS}}{n}.
# $$
#
# In **$k$ fold cross-validation** (`sel.cross_validate`), $\{1, \dots, n\}$ is partitioned randomly into $k$ disjoint folds $\mathcal{F}_1, \dots, \mathcal{F}_k$. Fitting on $\{1, \dots, n\} \setminus \mathcal{F}_m$ produces fold mean squared errors $M_m = \frac{1}{\lvert \mathcal{F}_m \rvert}\sum_{i \in \mathcal{F}_m} \hat{e}_i^{\mathrm{cv} 2}$, overall $\mathrm{CV\ MSE} = \frac{1}{n}\sum_{i=1}^n \hat{e}_i^{\mathrm{cv} 2}$, and fold-level standard error **on the MSE scale**:
#
# $$
# \mathrm{SE}_{\mathrm{MSE}} = \frac{\operatorname{SD}(M_1, \dots, M_k)}{\sqrt{k}}, \qquad \mathrm{SE}_{\mathrm{RMSE}} = \frac{\operatorname{SD}(\sqrt{M_1}, \dots, \sqrt{M_k})}{\sqrt{k}}.
# $$
#
# Given candidate model sizes $s_1 < s_2 < \dots < s_J$ with minimum CV MSE at index $j^{\ast} = \arg\min_j \mathrm{MSE}_j$, Breiman's **1-SE rule** (`sel.one_se_rule`) chooses the smallest size satisfying
#
# $$
# s_{\mathrm{1SE}} = \min\left\{ s_j : \mathrm{MSE}_j \le \mathrm{MSE}_{j^{\ast}} + \mathrm{SE}_{\mathrm{MSE}, j^{\ast}} \right\}.
# $$
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $p, k_{\mathrm{terms}}$ | Total parameter count (with intercept) and non-intercept predictor count $p - 1$ | Integer count |
# | $C_p, \mathrm{AIC}, \mathrm{BIC}$ | Mallows' $C_p$, Akaike, and Schwarz Bayesian information criteria | Dimensionless |
# | $\hat{e}_{(i)}$ | Exact leave-one-out PRESS prediction error $\hat{e}_i / (1 - h_{ii})$ | Response units ( $\mathrm{MPa}$ ) |
# | $M_m$ | Out-of-fold mean squared prediction error on fold $m \in \{1, \dots, k\}$ | Squared response units ( $\mathrm{MPa}^2$ ) |
# | $\mathrm{SE}_{\mathrm{MSE}}, \mathrm{SE}_{\mathrm{RMSE}}$ | Fold standard errors of CV MSE (`cv["se"]`) and CV RMSE (`cv["se_rmse"]`) | $\mathrm{MPa}^2$, $\mathrm{MPa}$ |

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import selection as sel

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Using the $10$ candidate `concrete.csv` design ( $n = 411$, $6$ physical terms + $2$ quadratics + $2$ pure Gaussian noise columns), we verify two algorithms from scratch in pure NumPy before invoking `sel`:
#
# 1. **Exact PRESS shortcut vs. $411$ explicit leave-one-out QR refits** on the 6-term physical model (`[const, log age, w/c, SP, cement, 20 mm, log age x w/c]`).
# 2. **Manual 10-fold CV (`mse`, `se`, `rmse`, `se_rmse`) and `one_se_rule`** on shared fold indices across two candidate models, confirming unit consistency on the $\mathrm{MPa}^2$ scale.

# %%
cc_df = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
clean = cc_df[(cc_df.strength_MPa < 1000.0) & (cc_df.water_cement > 0.0)].reset_index(drop=True)
y_cc = clean.strength_MPa.to_numpy(float)
la = np.log(clean.age_days.to_numpy(float))
lac = la - la.mean()
wcc = clean.water_cement.to_numpy(float) - 0.50

cand_dict = {
    "log age": lac,
    "w/c": wcc,
    "SP": clean.superplasticizer.to_numpy(float),
    "cement": clean.cement_kg_m3.to_numpy(float) - 360.0,
    "20 mm": (clean.aggregate_mm == 20).to_numpy(float),
    "log age x w/c": lac * wcc,
    "w/c^2": wcc**2,
    "log age^2": lac**2,
    "noise1": R(1).normal(size=len(y_cc)),
    "noise2": R(2).normal(size=len(y_cc)),
}
X_all = lm.design(*cand_dict.values())
col_names = ["const", *cand_dict.keys()]

# Step 1: Single-QR PRESS shortcut vs 411 brute-force leave-one-out QR refits on columns 0..6
X_phys = X_all[:, :7]
n_c = len(y_cc)
Q_ph, R_ph = np.linalg.qr(X_phys)
b_ph = np.linalg.solve(R_ph, Q_ph.T @ y_cc)
e_ph = y_cc - X_phys @ b_ph
h_ph = np.sum(Q_ph * Q_ph, axis=1)
loo_shortcut = e_ph / (1.0 - h_ph)

loo_bruteforce = np.empty(n_c)
all_idx = np.arange(n_c)
for i_obs in range(n_c):
    keep_i = all_idx != i_obs
    Qi, Ri = np.linalg.qr(X_phys[keep_i])
    bi = np.linalg.solve(Ri, Qi.T @ y_cc[keep_i])
    loo_bruteforce[i_obs] = y_cc[i_obs] - float(X_phys[i_obs] @ bi)

rmse_loo_np = float(np.sqrt(np.mean(loo_shortcut**2)))
err_press_vs_refit = float(np.max(np.abs(loo_shortcut - loo_bruteforce)))
err_press_vs_lib = abs(rmse_loo_np - sel.loocv(X_phys, y_cc)["rmse"])

# Step 2: Manual 10-fold CV MSE, SE(MSE), RMSE, and SE(RMSE) on shared folds
folds_10 = sel.kfold_indices(n_c, 10, R(3))
errs_cv_np = np.empty(n_c)
fold_mses_np = []
for f_test in folds_10:
    f_train = np.setdiff1d(all_idx, f_test)
    Qf, Rf = np.linalg.qr(X_phys[f_train])
    bf = np.linalg.solve(Rf, Qf.T @ y_cc[f_train])
    errs_cv_np[f_test] = y_cc[f_test] - X_phys[f_test] @ bf
    fold_mses_np.append(float(np.mean(errs_cv_np[f_test] ** 2)))

fm_arr = np.array(fold_mses_np)
mse_cv_np = float(np.mean(errs_cv_np**2))
se_mse_np = float(np.std(fm_arr, ddof=1) / math.sqrt(len(folds_10)))
rmse_cv_np = math.sqrt(mse_cv_np)
se_rmse_np = float(np.std(np.sqrt(fm_arr), ddof=1) / math.sqrt(len(folds_10)))

cv_lib = sel.cross_validate(X_phys, y_cc, folds=folds_10)
err_cv = max(
    abs(mse_cv_np - cv_lib["mse"]),
    abs(se_mse_np - cv_lib["se"]),
    abs(rmse_cv_np - cv_lib["rmse"]),
    abs(se_rmse_np - cv_lib["se_rmse"]),
)

assert err_press_vs_refit < 1e-12, f"Sherman-Morrison PRESS vs 411 refits mismatch: {err_press_vs_refit}"
assert err_press_vs_lib < 1e-14, f"LOOCV RMSE mismatch vs sel.loocv: {err_press_vs_lib}"
assert err_cv < 1e-13, f"Manual 10-fold CV mismatch vs sel.cross_validate: {err_cv}"

print(f"Max |PRESS shortcut - 411 explicit QR refits| = {err_press_vs_refit:.2e} MPa")
print(f"6-term LOOCV RMSE = {rmse_loo_np:.5f} MPa (diff vs sel.loocv = {err_press_vs_lib:.2e})")
print(
    f"6-term 10-fold CV : MSE = {mse_cv_np:.4f} +- {se_mse_np:.4f} MPa^2 | "
    f"RMSE = {rmse_cv_np:.4f} +- {se_rmse_np:.4f} MPa (diff = {err_cv:.2e})"
)

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Scale consistency in `sel.one_se_rule` (`MSE` vs. `RMSE`):** In `sel.cross_validate`, `cv["se"]` ( $\approx 0.65\text{ MPa}^2$ ) is already the standard error of the fold **mean squared errors** `cv["fold_mse"]`, whereas `cv["se_rmse"]` ( $\approx 0.105\text{ MPa}$ ) is the standard error on the square-root `RMSE` scale (note the delta-method relation $\mathrm{SE}_{\mathrm{MSE}} \approx 2 \mathrm{RMSE}\cdot\mathrm{SE}_{\mathrm{RMSE}}$ ). Always pass `[c["mse"] for c in cvs]` and `[c["se"] for c in cvs]` directly into `sel.one_se_rule(sizes, mses, ses)` — multiplying `cv["se"]` by $2 \mathrm{RMSE}$ a second time inflates the 1-SE tolerance by $2 \mathrm{RMSE} \approx 6.3\times$ and under-fits.
# 2. **Data leakage inside cross-validation:** Any data-dependent preprocessing — target scaling, feature selection, PCA loadings, or spline knot quantiles — must be recomputed *inside* each training fold (`fit_fn`), never once on the full dataset prior to splitting. Notice that `sel.loocv(X, y)` is exact only for a *fixed* linear design matrix `X`.
# 3. **Information criteria across different sample sizes or response transforms:** AIC, BIC, and $C_p$ values are comparable only when evaluated on the exact same response vector $\mathbf{y}$ of length $n$ (or with explicit transformation Jacobians included).

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now combine four complementary analyses on `concrete.csv` and controlled simulations:
#
# 1. **Exhaustive `best_subset` vs. bidirectional `stepwise`** across all four criteria (`aic`, `bic`, `cp`, `adj_r2`) over the $2^{10} = 1024$ candidate models.
# 2. **10-fold CV, PRESS LOOCV, and the MSE-scale 1-SE rule** across the best subsets of size $k_{\mathrm{terms}} = 0 \dots 10$ using a shared 10-fold partition so fold-sampling noise cancels across model comparisons.
# 3. **Monte Carlo bias–variance decomposition** (`sel.bias_variance`) on $f(x) = \sin(2\pi x) + 0.5x$ ( $n = 40$, $\sigma = 0.30$, $250$ replicates) using Stieltjes orthonormal polynomials across degrees $1 \dots 8$.
# 4. **Freedman's post-selection inference test:** Simulating $150$ pure-noise datasets ( $n = 60$, $10$ independent standard-normal predictors, $\boldsymbol{\beta}_{\mathrm{slopes}} = \mathbf{0}$ ) to contrast naive post-stepwise-AIC $F$ tests against 50/50 train/test sample splitting (`sel.train_test_split`).

# %%
bs_bic = sel.best_subset(X_all, y_cc, criterion="bic")
by_size = bs_bic["best_by_size"]
all_subsets = bs_bic["all"]
crit_keys = {
    "bic": lambda d: d["bic"],
    "aic": lambda d: d["aic"],
    "cp": lambda d: d["cp"],
    "adj_r2": lambda d: -d["adj_r2"],
}

crit_rows = []
for crit in ("bic", "aic", "cp", "adj_r2"):
    best_exh = min(all_subsets, key=crit_keys[crit])
    step_both = sel.stepwise(X_all, y_cc, criterion=crit, direction="both")
    exh_terms = [col_names[j] for j in best_exh["columns"][1:]]
    step_terms = [col_names[j] for j in step_both["columns"][1:]]
    crit_rows.append((crit.upper(), len(exh_terms), best_exh[crit], exh_terms == step_terms, ", ".join(exh_terms)))

table(crit_rows, ["Criterion", "Selected terms", "Best score", "Stepwise == Exhaustive", "Chosen predictors"], fmt="%.3f")

# Shared 10-fold partition across model sizes k = 0..10 for variance-reduced CV comparison
shared_folds = sel.kfold_indices(n_c, 10, R(3))
cvs_by_size = [sel.cross_validate(X_all[:, d["columns"]], y_cc, folds=shared_folds) for d in by_size]
loos_by_size = [sel.loocv(X_all[:, d["columns"]], y_cc) for d in by_size]

sizes_list = [d["size"] for d in by_size]
mses_list = [c["mse"] for c in cvs_by_size]
ses_mse_list = [c["se"] for c in cvs_by_size]
best_cv_size = sizes_list[int(np.argmin(mses_list))]
chosen_1se_size = sel.one_se_rule(sizes_list, mses_list, ses_mse_list)

cv_rows = []
for d_sub, cv_d, loo_d in zip(by_size, cvs_by_size, loos_by_size):
    r_sub = lm.fit(X_all[:, d_sub["columns"]], y_cc)
    cv_rows.append(
        (
            d_sub["size"],
            r_sub["sigma"],
            cv_d["mse"],
            cv_d["se"],
            cv_d["rmse"],
            cv_d["se_rmse"],
            loo_d["rmse"],
        )
    )

print("\nCross-validation profile across best subsets of size 0..10:")
table(
    cv_rows,
    ["Terms k", "In-sample SD", "CV MSE (MPa^2)", "SE(MSE)", "CV RMSE (MPa)", "SE(RMSE)", "LOOCV RMSE"],
    fmt="%.4f",
)
min_idx = int(np.argmin(mses_list))
print(
    f"\nMinimum 10-fold CV MSE at k = {best_cv_size} terms ({mses_list[min_idx]:.4f} +- {ses_mse_list[min_idx]:.4f} MPa^2, "
    f"1-SE cutoff = {mses_list[min_idx] + ses_mse_list[min_idx]:.4f} MPa^2) -> 1-SE rule selects k = {chosen_1se_size} terms"
)

# Bias-variance decomposition via Stieltjes orthogonal polynomials (degrees 1..9)
truth_fn = lambda t: np.sin(2.0 * np.pi * t) + 0.5 * t
x_eval = np.linspace(0.04, 0.96, 60)


def stieltjes_fit_predict(deg_val: int):
    def _runner(x_tr, y_tr, x_g):
        P_tr_b, b_inf = lm.polynomial(x_tr, deg_val, orthogonal=True, return_basis=True)
        fit_b = lm.fit(lm.add_constant(P_tr_b), y_tr)
        return lm.add_constant(lm.polynomial(x_g, basis=b_inf)) @ fit_b["coef"]

    return _runner


degs_bv = (1, 2, 3, 4, 5, 6, 8)
bv_rows = []
for deg_v in degs_bv:
    bv_res = sel.bias_variance(truth_fn, x_eval, stieltjes_fit_predict(deg_v), n=40, noise_sd=0.30, n_rep=250, rng=R(40 + deg_v))
    bv_rows.append((deg_v, bv_res["mean_bias2"], bv_res["mean_variance"], bv_res["mean_bias2"] + bv_res["mean_variance"] + 0.09))

print("\nSimulated bias-variance trade-off (n = 40, noise variance sigma^2 = 0.0900):")
table(bv_rows, ["Polynomial degree", "Mean Bias^2", "Mean Variance", "Expected Prediction MSE"], fmt="%.4f")

# Freedman post-selection inference simulation (150 pure-noise datasets, n = 60, 10 noise candidates)
n_freed = 150
pvals_naive, pvals_split = [], []
for rep in range(n_freed):
    g_rep = R(1000 + rep)
    X_noise = lm.add_constant(g_rep.normal(size=(60, 10)))
    y_noise = g_rep.normal(size=60)

    cols_full = sel.stepwise(X_noise, y_noise, "aic", direction="forward")["columns"]
    p_naive = lm.fit(X_noise[:, cols_full], y_noise)["f_p"] if len(cols_full) > 1 else 1.0
    pvals_naive.append(p_naive)

    tr_idx, te_idx = sel.train_test_split(60, 0.50, g_rep)
    cols_tr = sel.stepwise(X_noise[tr_idx], y_noise[tr_idx], "aic", direction="forward")["columns"]
    p_split = lm.fit(X_noise[te_idx][:, cols_tr], y_noise[te_idx])["f_p"] if len(cols_tr) > 1 else 1.0
    pvals_split.append(p_split)

rate_naive = float(np.mean(np.array(pvals_naive) < 0.05))
rate_split = float(np.mean(np.array(pvals_split) < 0.05))
print(
    f"\nFreedman pure-noise false-discovery rate (nominal 5.0%): "
    f"in-sample post-AIC = {100 * rate_naive:.1f}%, split-sample held-out = {100 * rate_split:.1f}%"
)

assert bs_bic["best"]["columns"] == [0, 1, 2, 3, 4, 5, 6], "BIC must recover the exact 6 true concrete predictors"
assert all(row[3] for row in crit_rows), "Bidirectional stepwise should match exhaustive best_subset on all 4 criteria"
assert chosen_1se_size == 5 and best_cv_size in (6, 7), f"Expected 1-SE size = 5 and min CV size in (6, 7), got {chosen_1se_size}, {best_cv_size}"
assert rate_naive > 0.30 and rate_split < 0.10, f"Post-selection inflation vs split calibration failed: {rate_naive}, {rate_split}"

# %%
# Figure 1: (a) Relative AIC and BIC curves across model sizes; (b) 10-fold CV MSE +- SE with the 1-SE rule cutoff
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

k_sub = np.array([d["size"] for d in by_size if d["size"] >= 2], int)
aic_sub = np.array([d["aic"] for d in by_size if d["size"] >= 2], float)
bic_sub = np.array([d["bic"] for d in by_size if d["size"] >= 2], float)

ax1.plot(k_sub, bic_sub - bic_sub.min(), "o-", color=COLORS["cobalt"], lw=1.7, ms=4.8, label=r"$\Delta\mathrm{BIC}$ (min at $k=6$)")
ax1.plot(k_sub, aic_sub - aic_sub.min(), "s--", color=COLORS["coral"], lw=1.5, ms=4.5, label=r"$\Delta\mathrm{AIC}$ (min at $k=7$)")
ax1.axvline(6, ls=":", color=COLORS["cobalt"], lw=1.1)
ax1.set_xticks(k_sub)
ax1.set_xlabel("Number of predictors $k$ (-)")
ax1.set_ylabel("Criterion above minimum (-)")
ax1.set_xlim(1.6, 10.4)
ax1.set_ylim(-14.0, 395.0)
ax1.legend(loc="upper right", fontsize=7.6)
panel_label(ax1, "(a)", x=0.88, y=0.58)

k_cv = np.array(sizes_list[2:], int)
mse_cv_sub = np.array(mses_list[2:], float)
se_cv_sub = np.array(ses_mse_list[2:], float)
cutoff_1se = mses_list[min_idx] + ses_mse_list[min_idx]

ax2.axhline(cutoff_1se, ls="--", color=COLORS["crimson"], lw=1.2, label=f"1-SE cutoff ({cutoff_1se:.2f})")
ax2.errorbar(
    k_cv,
    mse_cv_sub,
    yerr=se_cv_sub,
    fmt="o-",
    color=COLORS["cobalt"],
    ecolor=COLORS["cerulean"],
    elinewidth=1.2,
    capsize=3.0,
    lw=1.6,
    ms=4.6,
    label=r"10-fold CV MSE $\pm$ SE",
)
ax2.scatter([chosen_1se_size], [mses_list[chosen_1se_size]], s=58, facecolors="none", edgecolors=COLORS["crimson"], linewidths=1.8, zorder=5, label=f"1-SE choice ($k={chosen_1se_size}$)")
ax2.set_xticks(k_cv)
ax2.set_xlabel("Number of predictors $k$ (-)")
ax2.set_ylabel(r"10-fold CV MSE ($\mathrm{MPa}^2$)")
ax2.set_xlim(1.6, 10.4)
ax2.set_ylim(8.8, 27.5)
ax2.legend(loc="upper right", fontsize=7.4)
panel_label(ax2, "(b)", x=0.88, y=0.56)

show_figure(fig, "ch09_subset_criteria_and_cv_1se")

# %%
# Figure 2: (a) Simulated bias-variance decomposition; (b) Freedman post-selection vs split-sample p-value ECDF
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.9)

deg_arr = np.array([r[0] for r in bv_rows], int)
bias2_arr = np.array([r[1] for r in bv_rows], float)
var_arr = np.array([r[2] for r in bv_rows], float)
mse_bv_arr = np.array([r[3] for r in bv_rows], float)

ax1.axhline(0.09, ls=":", color="#666666", lw=1.0, label=r"Noise $\sigma^2 = 0.09$")
ax1.plot(deg_arr, bias2_arr, "s--", color=COLORS["cerulean"], lw=1.5, ms=4.3, label=r"Mean $\mathrm{Bias}^2$")
ax1.plot(deg_arr, var_arr, "^-.", color=COLORS["coral"], lw=1.5, ms=4.3, label="Mean Variance")
ax1.plot(deg_arr, mse_bv_arr, "o-", color=COLORS["crimson"], lw=1.7, ms=4.6, label="Total test MSE")
ax1.set_xticks(deg_arr)
ax1.set_xlabel("Stieltjes polynomial degree $d$ (-)")
ax1.set_ylabel("Expected squared error (-)")
ax1.set_xlim(0.6, 8.4)
ax1.set_ylim(-0.01, 0.56)
ax1.legend(loc="upper center", fontsize=7.4)
panel_label(ax1, "(a)", x=0.04, y=0.95)

u_grid = np.linspace(0.0, 1.0, 201)
p_naive_sorted = np.sort(pvals_naive)
p_split_sorted = np.sort(pvals_split)
ecdf_y = np.arange(1, n_freed + 1) / n_freed

ax2.plot(u_grid, u_grid, "k:", lw=1.1, label="Uniform null")
ax2.axvline(0.05, ls="--", color="#666666", lw=0.9)
ax2.step(p_naive_sorted, ecdf_y, where="post", color=COLORS["crimson"], lw=1.7, label=f"Post-AIC ({100 * rate_naive:.0f}%)")
ax2.step(p_split_sorted, ecdf_y, where="post", color=COLORS["cobalt"], lw=1.6, label=f"Split test ({100 * rate_split:.0f}%)")
ax2.set_xlabel("Nominal overall $F$ test $p$ value (-)")
ax2.set_ylabel("Empirical cumulative fraction (-)")
ax2.set_xlim(0.0, 1.0)
ax2.set_ylim(0.0, 1.03)
ax2.legend(loc="lower right", fontsize=7.3)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "ch09_bias_variance_and_freedman")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Consistency of BIC vs. permissive prediction penalty of AIC:** Both $\Delta\mathrm{BIC}$ and $\Delta\mathrm{AIC}$ plunge steeply as the first five major mix effects enter and reach a flat valley across $k = 5, 6, 7$. Because $\ln(411) = 6.02 > 2$, BIC achieves its strict global minimum at $k = 6$ (recovering the exact six generating predictors and rejecting both quadratic and pure-noise candidates), whereas AIC's $2p$ penalty allows `noise1` (whose random draw happened to yield $\lvert t \rvert = 1.48 > \sqrt{2}$ ) to nudge $k = 7$ slightly below $k = 6$.
# - **Figure 1(b) — The MSE-scale 1-SE rule in action:** Ten-fold CV MSE reaches its numerical minimum at $k = 7$ ( $10.0368 \pm 0.6554\text{ MPa}^2$, corresponding to $3.1681 \pm 0.1055\text{ MPa}$ ). Drawing the horizontal dashed crimson cutoff at $10.0368 + 0.6554 = 10.6922\text{ MPa}^2$ shows immediately that $k = 4$ ( $11.6382\text{ MPa}^2$ ) sits *above* the cutoff while $k = 5$ ( $10.3064\text{ MPa}^2$, circled in crimson) sits *inside* one standard error, selecting the parsimonious $5$ predictor model (`log age, w/c, SP, cement, log age x w/c`, omitting only the minor $1\text{ MPa}$ `20 mm` aggregate shift).
# - **Figure 2(a) & (b) — Bias–variance valley and Freedman's selection-bias warning:** In Panel `(a)`, squared approximation bias collapses at degree $3$ ( $\overline{\operatorname{Bias}^2} = 0.0028$ ) while estimation variance climbs steadily with degree, placing minimum test risk at $d = 3$ ( $0.105$ ). In Panel `(b)`, forward AIC selection on pure Gaussian noise causes the in-sample $F$ test ECDF (crimson step curve) to surge far above the nominal $5\%$ level at $p = 0.05$, whereas testing the training-selected subset on the independent held-out half (cobalt step curve) stays calibrated near the dotted $45^{\circ}$ uniform line (notice the vertical step at $p = 1.0$ when AIC retains the intercept-only null model).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Penalty hierarchy governs sparsity:** Per added parameter, adjusted $R^2$ improves whenever $\lvert t \rvert > 1$, Mallows' $C_p$ and large $n$ AIC improve whenever $\lvert t \rvert > \sqrt{2} \approx 1.414$, and BIC improves only when $\lvert t \rvert > \sqrt{\ln n}$ ( $\approx 2.45$ at $n = 411$ ).
# - **PRESS makes OLS leave-one-out exact and instantaneous:** Dividing raw residuals by $1 - h_{ii}$ evaluates all $n$ out-of-sample OLS predictions from one QR factorization (`sel.loocv`), while 10-fold CV (`sel.cross_validate`) generalizes to arbitrary nonlinear or two-stage `fit_fn` pipelines and supplies a fold-level standard error for `sel.one_se_rule`.
# - **Never trust nominal $p$ values computed after variable selection on the same data:** Either split into dedicated selection and inference samples (`sel.train_test_split`) or disclose the full search space and report out-of-sample cross-validated intervals.
#
# ### Self-Check Questions
#
# 1. **Question:** When can greedy forward or backward `sel.stepwise` miss the global optimum found by `sel.best_subset`?
#    **Answer:** Whenever two correlated or interacting predictors have weak marginal associations individually yet explain substantial variance jointly (or cancel a shared confounder), forward selection may fail to enter either variable first, while backward elimination can remain competitive; exhaustive `best_subset` avoids path dependence up to $\approx 15$ to $20$ candidates.
#
# 2. **Question:** Why is it important to pass the *same* `folds = sel.kfold_indices(n, 10, rng)` list when comparing candidate models $M_1, \dots, M_J$ with `sel.cross_validate`?
#    **Answer:** Sharing identical train/test partitions pairs the fold errors across models, preventing random fold-assignment jitter from masquerading as a genuine difference in predictive risk.
#
# 3. **Question:** For the full candidate model containing all $p_{\mathrm{full}}$ columns, what exact value does Mallows' $C_p$ take by definition?
#    **Answer:** Because $\hat{\sigma}_{\mathrm{full}}^2 = \mathrm{RSS}_{\mathrm{full}} / (n - p_{\mathrm{full}})$, substituting $\mathrm{RSS}_{\mathrm{full}} / \hat{\sigma}_{\mathrm{full}}^2 = n - p_{\mathrm{full}}$ yields $C_p(\text{full}) = (n - p_{\mathrm{full}}) - n + 2p_{\mathrm{full}} = p_{\mathrm{full}}$ identically.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Exact penalty thresholds across `adj_r2`, `cp`, `aic`, and `bic` on `concrete.csv`:** Compare the models chosen by `sel.best_subset` and `sel.stepwise` under `adj_r2`, `cp`, `aic`, and `bic` on the $10$ candidate concrete matrix. Compute the exact single-term $t$ statistic of `noise1` when added to the $6$ term physical model, derive the theoretical $\lvert t \rvert$ entry threshold for each criterion at $n = 411$, and explain quantitatively why three criteria keep `noise1` while `bic` rejects it.
# 2. **Fold-assignment jitter vs. the within-run 1-SE margin:** Repeat 10-fold cross-validation across $10$ independent random fold assignments (`R(100 + s)` for $s = 0 \dots 9$ ) across all best-subset sizes $k = 0 \dots 10$ on `concrete.csv`. Compare the across-seed standard deviation of `cv["mse"]` and `cv["rmse"]` at $k = 6$ against the single-run within-CV standard errors `cv["se"]` and `cv["se_rmse"]`, and record which model sizes `sel.one_se_rule(sizes, mses, ses)` selects across the $10$ partitions.
# 3. **Implement it yourself — $k$ fold OLS cross-validation and 1-SE selection:** Write self-contained pure-NumPy functions `kfold_ols_qr(X, y, folds)` (computing out-of-fold `errors`, `fold_mse`, `mse`, `se`, `rmse`, and `se_rmse` via `np.linalg.qr`) and `one_se_select(sizes, mses, ses)`. Verify machine-precision agreement ( $< 10^{-13}$ ) against `sel.cross_validate` and `sel.one_se_rule` across all $11$ best-subset sizes on `concrete.csv`.
#
# [Worked Solutions](../solutions/09_solutions.ipynb)
