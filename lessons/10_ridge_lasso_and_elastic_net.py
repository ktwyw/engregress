# %% [markdown]
# # 10 · Ridge, Lasso, and the Elastic Net
#
# Among linear unbiased estimators under spherical errors, ordinary least squares achieves minimum variance by the Gauss–Markov theorem, yet unbiasedness becomes an expensive luxury when predictors are strongly collinear or outnumber observations $(p > n)$. Introducing a convex coefficient penalty trades a controlled shrinkage bias for a substantial reduction in estimation variance, and when the penalty has a non-differentiable corner at the origin it performs continuous variable selection simultaneously. This chapter formulates $\ell_2$ (ridge), $\ell_1$ (lasso), and hybrid $\ell_1/\ell_2$ (elastic net) penalised regression, builds singular-value and cyclic coordinate-descent solvers from scratch in NumPy, reconciles the two standard penalty scalings used across statistical software, and calibrates near-infrared absorbance spectra where $p = 100$ wavelengths exceed the training sample size.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part III: Regularisation, Robustness, and GLMs
# **Prerequisites:** [Chapter 07](07_multicollinearity.ipynb) (collinearity and singular values) and [Chapter 09](09_model_selection_and_cross_validation.ipynb) (cross-validation and the bias–variance trade-off).
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Formulate** ridge, lasso, and elastic-net objectives on centred and standardised predictors, distinguishing the unscaled sum-of-squares ridge convention from the $1/(2n)$ `glmnet` scaling.
# 2. **Implement** closed-form SVD ridge regression (including effective degrees of freedom and generalised cross-validation) and soft-thresholded cyclic coordinate descent from scratch in NumPy.
# 3. **Quantify** the bias–variance trade-off on collinear designs and select penalty parameters via GCV and $k$ fold cross-validation using both the minimum-MSE rule and the parsimonious one-standard-error rule.
# 4. **Calibrate** ill-posed spectroscopic models with $p > n$ wavelengths after screening instrument saturation faults, interpreting how $\ell_1$, $\ell_2$, and elastic-net penalties allocate weights across correlated absorption bands.
#
# ### Engineering Context
#
# Modern process analytics routinely record high-dimensional correlated sensor channels: a near-infrared (NIR) spectrometer samples $p = 100$ wavelengths across $1100\text{–}1700\text{ nm}$ on $n = 55$ calibration mixtures, while multi-zone reactors log dozens of thermally coupled thermocouples. In both settings $\mathbf{X}^{\top}\mathbf{X}$ is either nearly singular or strictly rank-deficient, so ordinary least squares explodes or fails to exist. Penalised regression restores well-posedness and separates physical absorption peaks from baseline noise.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Because shrinkage penalties depend on coefficient magnitudes, penalising raw predictors would make the fit depend arbitrarily on whether concentration is recorded in $\text{g L}^{-1}$ or $\text{mg L}^{-1}$, while penalising the intercept would shift predictions whenever the response zero-point changes. Given raw predictors $\mathbf{X} \in \mathbb{R}^{n \times p}$ and response $\mathbf{y} \in \mathbb{R}^n$, we first centre $\mathbf{y}$ and standardise each predictor column by its population root-mean-square deviation:
#
# $$
# \mathbf{y}_c = \mathbf{y} - \bar{y}\mathbf{1}_n, \qquad x_{s,ij} = \frac{x_{ij} - \bar{x}_j}{s_{x,j}}, \qquad s_{x,j} = \sqrt{\frac{1}{n}\sum_{i=1}^n (x_{ij} - \bar{x}_j)^2}.
# $$
#
# Once standardised slope estimates $\tilde{\boldsymbol{\beta}} \in \mathbb{R}^p$ are obtained, coefficients on the original physical scale follow by affine back-transformation:
#
# $$
# \hat{\beta}_j = \frac{\tilde{\beta}_j}{s_{x,j}} \quad (j = 1, \dots, p), \qquad \hat{\beta}_0 = \bar{y} - \sum_{j=1}^p \bar{x}_j \hat{\beta}_j.
# $$
#
# ### Two Standard Penalty Scalings in `engregress.regularized`
#
# Statistical libraries use two distinct loss prefactors that differ by a factor of $n$ (and $1/2$ ). `engregress.regularized` preserves exact compatibility with both reference ecosystems:
#
# 1. **Ridge regression (`regularized.ridge`):** Minimises the unscaled residual sum of squares plus an $\ell_2$ penalty (Hoerl and Kennard, 1970; matching `sklearn.linear_model.Ridge`):
#
# $$
# \tilde{\boldsymbol{\beta}}_{\mathrm{ridge}}(\lambda) = \arg\min_{\tilde{\boldsymbol{\beta}} \in \mathbb{R}^p} \left\{ \lVert \mathbf{y}_c - \mathbf{X}_s \tilde{\boldsymbol{\beta}} \rVert_2^2 + \lambda \lVert \tilde{\boldsymbol{\beta}} \rVert_2^2 \right\}, \qquad \lambda \ge 0.
# $$
#
# Taking the thin singular value decomposition $\mathbf{X}_s = \mathbf{U}\mathbf{S}\mathbf{V}^{\top}$ with singular values $s_1 \ge \dots \ge s_r > 0$ diagonalises the normal equations $(\mathbf{X}_s^{\top}\mathbf{X}_s + \lambda \mathbf{I}_p)\tilde{\boldsymbol{\beta}} = \mathbf{X}_s^{\top}\mathbf{y}_c$ into spectral Wiener filters:
#
# $$
# \tilde{\boldsymbol{\beta}}_{\mathrm{ridge}}(\lambda) = \mathbf{V}\operatorname{diag}\left(\frac{s_j}{s_j^2 + \lambda}\right)\mathbf{U}^{\top}\mathbf{y}_c, \qquad \hat{\mathbf{y}}(\lambda) = \bar{y}\mathbf{1}_n + \sum_{j=1}^r \frac{s_j^2}{s_j^2 + \lambda}\mathbf{u}_j (\mathbf{u}_j^{\top}\mathbf{y}_c).
# $$
#
# Directions with small singular values $s_j^2 \ll \lambda$ (collinear combinations) are strongly damped, whereas well-conditioned directions $s_j^2 \gg \lambda$ pass nearly untouched. The trace of the full hat matrix $\mathbf{H}_{\lambda}$ (including the $+1$ degree of freedom of the unpenalised intercept $\bar{y}$ ) defines the **effective degrees of freedom** and the **generalised cross-validation (GCV)** score (Golub, Heath, and Wahba, 1979):
#
# $$
# \operatorname{df}(\lambda) = \operatorname{tr}(\mathbf{H}_{\lambda}) = 1 + \sum_{j=1}^r \frac{s_j^2}{s_j^2 + \lambda}, \qquad \operatorname{GCV}(\lambda) = \frac{\operatorname{RSS}(\lambda) / n}{\left(1 - \operatorname{df}(\lambda) / n\right)^2}.
# $$
#
# 2. **Elastic net and lasso (`regularized.elastic_net`, `regularized.lasso`):** Minimises the sample-averaged `glmnet` objective (Tibshirani, 1996; Zou and Hastie, 2005; Friedman, Hastie, and Tibshirani, 2010):
#
# $$
# \tilde{\boldsymbol{\beta}}_{\mathrm{enet}}(\lambda, \alpha) = \arg\min_{\tilde{\boldsymbol{\beta}} \in \mathbb{R}^p} \left\{ \frac{1}{2n}\lVert \mathbf{y}_c - \mathbf{X}_s \tilde{\boldsymbol{\beta}} \rVert_2^2 + \lambda \left( \alpha \lVert \tilde{\boldsymbol{\beta}} \rVert_1 + \frac{1 - \alpha}{2}\lVert \tilde{\boldsymbol{\beta}} \rVert_2^2 \right) \right\}, \qquad \alpha \in [0, 1].
# $$
#
# Setting $\alpha = 1$ yields the **lasso**; setting $\alpha = 0$ yields pure ridge regression with the exact parameter correspondence $\lambda_{\mathrm{ridge}} = n \lambda$. Holding all coordinates fixed except $\tilde{\beta}_j$, subdifferential optimality yields the closed-form cyclic coordinate-descent update via the soft-thresholding operator $\mathcal{S}(z, \gamma) = \operatorname{sign}(z)\max(\lvert z \rvert - \gamma, 0)$:
#
# $$
# \tilde{\beta}_j \leftarrow \frac{\mathcal{S}(\rho_j, \lambda \alpha)}{c_j + \lambda (1 - \alpha)}, \qquad \rho_j = \frac{1}{n}\mathbf{x}_{s,j}^{\top}\mathbf{r} + c_j \tilde{\beta}_j^{\mathrm{old}}, \qquad c_j = \frac{1}{n}\lVert \mathbf{x}_{s,j} \rVert_2^2,
# $$
#
# where $\mathbf{r} = \mathbf{y}_c - \mathbf{X}_s \tilde{\boldsymbol{\beta}}$ is updated in $\mathcal{O}(n)$ operations whenever $\tilde{\beta}_j$ changes. For $\alpha > 0$, every slope remains identically zero above the entry threshold $\lambda_{\max}(\alpha) = \max_{1 \le j \le p} \lvert \mathbf{x}_{s,j}^{\top}\mathbf{y}_c \rvert / (n\alpha)$.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\mathbf{X}_s, \mathbf{y}_c$ | Standardised predictor matrix and centred response vector | Dimensionless, $[y]$ |
# | $s_{x,j}$ | Population column standard deviation of predictor $j$ | $[x_j]$ |
# | $\tilde{\boldsymbol{\beta}}, \hat{\boldsymbol{\beta}}$ | Standardised slope vector and original-scale coefficient vector $(\hat{\beta}_0, \dots, \hat{\beta}_p)^{\top}$ | $[y]$, $[y]/[x_j]$ |
# | $\lambda$ | Non-negative regularisation penalty parameter | Dimensionless (`ridge`) or $[y]^2$ (`elastic_net` on unit-variance $\mathbf{X}_s$ ) |
# | $\alpha$ | Elastic-net mixing weight between $\ell_1$ $(\alpha = 1)$ and $\ell_2$ $(\alpha = 0)$ | Dimensionless in $[0, 1]$ |
# | $s_j$ | Singular values of $\mathbf{X}_s$ $(j = 1, \dots, r)$ | Dimensionless |
# | $\operatorname{df}(\lambda)$ | Effective degrees of freedom $1 + \sum_{j=1}^r s_j^2 / (s_j^2 + \lambda)$ | Parameter count in $[1, r + 1]$ |
# | $\operatorname{GCV}(\lambda)$ | Generalised cross-validation prediction-error estimate | $[y]^2$ |
# | $\mathcal{S}(z, \gamma)$ | Soft-thresholding operator $\operatorname{sign}(z)\max(\lvert z \rvert - \gamma, 0)$ | $[y]$ |

# %%
from engregress import datasets, models
from engregress import linear as lm
from engregress import regularized as rg
from engregress import selection as sel

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `regularized`, we implement both core algorithms from scratch in pure NumPy on a sparse design $(n = 100, p = 12)$ with three active signals $\boldsymbol{\beta}_{1:3}^{\ast} = (3.0, -2.0, 1.5)^{\top}$:
#
# 1. **SVD ridge solver** returning original-scale coefficients, $\operatorname{df}(\lambda) = 1 + \sum_j s_j^2 / (s_j^2 + \lambda)$, and $\operatorname{GCV}(\lambda)$.
# 2. **Cyclic coordinate descent** for the elastic net, verifying both $\alpha = 0.5$ against `rg.elastic_net` and the scaling bridge $\alpha = 0$ at $\lambda$ against `rg.ridge` at $\lambda_{\mathrm{ridge}} = n \lambda$.

# %%
g_alg = R(1)
n_syn, p_syn = 100, 12
X_syn = g_alg.normal(size=(n_syn, p_syn))
beta_true_syn = np.r_[3.0, -2.0, 1.5, np.zeros(p_syn - 3)]
y_syn = 1.25 + X_syn @ beta_true_syn + g_alg.normal(size=n_syn)


def ridge_svd_np(X: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """Closed-form ridge regression via thin SVD on standardised predictors."""
    mx, my = X.mean(axis=0), float(y.mean())
    sx = X.std(axis=0, ddof=0)
    Xs = (X - mx) / sx
    yc = y - my
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    b_std = Vt.T @ ((s / (s**2 + lam)) * (U.T @ yc))
    coef_slopes = b_std / sx
    coef = np.r_[my - mx @ coef_slopes, coef_slopes]
    fitted = Xs @ b_std + my
    rss = float(np.sum((y - fitted) ** 2))
    df = 1.0 + float(np.sum(s**2 / (s**2 + lam)))
    gcv = (rss / len(y)) / (1.0 - df / len(y)) ** 2
    return {"coef": coef, "coef_std": b_std, "df": df, "gcv": gcv}


def elastic_net_cd_np(X: np.ndarray, y: np.ndarray, lam: float, alpha: float, tol: float = 1e-11) -> np.ndarray:
    """Cyclic coordinate descent on the glmnet objective in pure NumPy."""
    mx, my = X.mean(axis=0), float(y.mean())
    sx = X.std(axis=0, ddof=0)
    Xs = (X - mx) / sx
    yc = y - my
    n, p = Xs.shape
    b = np.zeros(p)
    r = yc.copy()
    col_ss = np.sum(Xs**2, axis=0) / n
    denom = col_ss + lam * (1.0 - alpha)
    thr = lam * alpha
    tol_scaled = tol * float(np.mean(yc**2))
    for _ in range(5000):
        max_change = 0.0
        for j in range(p):
            b_old = b[j]
            rho = float(Xs[:, j] @ r) / n + col_ss[j] * b_old
            b_new = float(np.sign(rho) * max(abs(rho) - thr, 0.0) / denom[j])
            if b_new != b_old:
                r += Xs[:, j] * (b_old - b_new)
                b[j] = b_new
                max_change = max(max_change, col_ss[j] * (b_new - b_old) ** 2)
        if max_change < tol_scaled:
            break
    coef_slopes = b / sx
    return np.r_[my - mx @ coef_slopes, coef_slopes]


lam_test = 8.0
man_ridge = ridge_svd_np(X_syn, y_syn, lam_test)
ref_ridge = rg.ridge(X_syn, y_syn, lam_test)

lam_enet = 0.18
man_enet = elastic_net_cd_np(X_syn, y_syn, lam_enet, alpha=0.5, tol=1e-13)
ref_enet = rg.elastic_net(X_syn, y_syn, lam_enet, alpha=0.5, tol=1e-13)

# Verify exact alpha = 0 scaling equivalence: elastic_net(lam, alpha=0) == ridge(n * lam)
enet_alpha0 = rg.elastic_net(X_syn, y_syn, lam_enet, alpha=0.0, tol=1e-12)
ridge_nlam = rg.ridge(X_syn, y_syn, n_syn * lam_enet)

err_ridge_coef = float(np.max(np.abs(man_ridge["coef"] - ref_ridge["coef"])))
err_ridge_df = abs(man_ridge["df"] - ref_ridge["df"])
err_ridge_gcv = abs(man_ridge["gcv"] - ref_ridge["gcv"])
err_enet_coef = float(np.max(np.abs(man_enet - ref_enet["coef"])))
err_scaling = float(np.max(np.abs(enet_alpha0["coef"] - ridge_nlam["coef"])))

assert err_ridge_coef < 1e-13, f"SVD ridge coef mismatch: {err_ridge_coef}"
assert err_ridge_df < 1e-13, f"SVD ridge df mismatch: {err_ridge_df}"
assert err_ridge_gcv < 1e-13, f"SVD ridge GCV mismatch: {err_ridge_gcv}"
assert err_enet_coef < 1e-6, f"Coordinate-descent elastic net mismatch: {err_enet_coef}"
assert err_scaling < 1e-6, f"Penalty scaling bridge (alpha=0 vs n*lam) mismatch: {err_scaling}"

print(f"SVD ridge vs rg.ridge (lam = {lam_test}): max |d_coef| = {err_ridge_coef:.2e}, |d_df| = {err_ridge_df:.2e}, |d_GCV| = {err_ridge_gcv:.2e}")
print(f"Ridge effective df at lam = {lam_test}: {ref_ridge['df']:.4f} (1 intercept + {ref_ridge['df_slopes']:.4f} slope df out of {p_syn})")
print(f"CD elastic net vs rg.elastic_net (lam = {lam_enet}, alpha = 0.5): max |d_coef| = {err_enet_coef:.2e}")
print(f"Scaling identity elastic_net(lam={lam_enet}, alpha=0) vs ridge(n*lam={n_syn * lam_enet}): max |d_coef| = {err_scaling:.2e}")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Reconciling penalty scalings across solvers:** Passing the same numerical $\lambda$ to `rg.ridge` and `rg.elastic_net(..., alpha=0.0)` applies penalties that differ by $n$. Always multiply the `glmnet` $\lambda$ by the training sample size $n$ when translating to unscaled sum-of-squares ridge regression, and note that $\operatorname{df}(\lambda) = 1 + \sum_{j=1}^r s_j^2 / (s_j^2 + \lambda)$ counts the unpenalised intercept so $\operatorname{df}(0) = p + 1$ for full-rank designs with $n > p$.
# 2. **Standardisation and intercept neutrality:** Calling `rg.lasso(..., standardize=False)` penalises coefficients in inverse proportion to predictor numerical ranges, causing high-magnitude variables (such as cement content in $\text{kg m}^{-3}$ ) to enter artificially early while unit-scale ratios are suppressed (Exercise 1). Standardise inside each cross-validation fold (`rg.cv_penalty` does this automatically) to avoid test-fold leakage.
# 3. **Instability of pure $\ell_1$ on near-duplicate sensor channels:** When $m$ predictors measure nearly the same physical mode, pure lasso $(\alpha = 1)$ selects one channel semi-randomly across resamples, whereas the elastic net's strictly convex quadratic term $(\alpha < 1)$ shares weight evenly across the correlated group.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### 4.1 Bias–Variance Trade-Off on Collinear Designs and Correlated Grouping
#
# First, we evaluate `rg.ridge` on `models.collinear(60, rng, corr=0.97)` with true slopes $\boldsymbol{\beta}_{1:2}^{\ast} = (2.0, -1.0)^{\top}$ across 400 Monte Carlo replications (`Tier 2` synthetic recovery). Because $\boldsymbol{\beta}_{1:2}^{\ast}$ has a large component along the ill-conditioned difference eigenvector $(1, -1)^{\top}/\sqrt{2}$ where $s_2^2 \approx n(1 - \rho) = 1.80$, overly aggressive penalties $(\lambda \ge 4)$ accumulate squared shrinkage bias faster than they shed variance, whereas moderate interior penalties $(\lambda \in \{0.25, 0.50\})$ strictly reduce total parameter mean-squared error $\mathbb{E}\lVert \hat{\boldsymbol{\beta}}_{1:2}(\lambda) - \boldsymbol{\beta}_{1:2}^{\ast} \rVert_2^2$ below unbiased OLS $(\lambda = 0)$. Second, we demonstrate how lasso, elastic net, and ridge partition weight across four noisy copies of a single latent signal.

# %%
lam_grid_bv = (0.0, 0.25, 0.50, 1.0, 4.0, 15.0)
n_mc = 400
beta_col_true = np.array([2.0, -1.0])
draws_col = [models.collinear(60, R(k), corr=0.97) for k in range(n_mc)]

bv_rows = []
mse_by_lam = {}
for lv in lam_grid_bv:
    ests = np.array([rg.ridge(d["X"], d["y"], lv)["coef"][1:] for d in draws_col])
    mean_est = ests.mean(axis=0)
    bias2 = float(np.sum((mean_est - beta_col_true) ** 2))
    var_sum = float(np.sum(ests.var(axis=0, ddof=0)))
    total_mse = float(np.mean(np.sum((ests - beta_col_true) ** 2, axis=1)))
    df_rep = rg.ridge(draws_col[0]["X"], draws_col[0]["y"], lv)["df"]
    mse_by_lam[lv] = total_mse
    bv_rows.append((lv, df_rep, mean_est[0], ests[:, 0].std(ddof=1), bias2, var_sum, total_mse))

table(
    bv_rows,
    ["lambda", "df (1+slopes)", "Mean b1", "SD(b1)", "||Bias||^2", "tr(Cov)", "Total E||b - b*||^2"],
    fmt="%.4f",
)

assert mse_by_lam[0.25] < mse_by_lam[0.0], (
    f"Expected interior ridge penalty lam=0.25 MSE ({mse_by_lam[0.25]:.4f}) < OLS MSE ({mse_by_lam[0.0]:.4f})"
)
assert mse_by_lam[0.50] < mse_by_lam[0.0], "Expected lam=0.50 total parameter MSE to beat OLS"
assert mse_by_lam[15.0] > mse_by_lam[0.0], "Large penalty lam=15.0 should be bias-dominated above OLS MSE"

# Grouping effect on four nearly identical sensor channels
g_grp = R(3)
Z_lat = g_grp.normal(size=(100, 3))
X_grp = np.column_stack([Z_lat[:, [0]] + 0.05 * g_grp.normal(size=(100, 4)), Z_lat[:, 1:]])
y_grp = 2.0 * Z_lat[:, 0] + Z_lat[:, 1] + g_grp.normal(size=100)

print("\nCorrelated sensor group (four near-copies of Z_1 with true total effect = 2.0):")
grp_rows = []
for alpha_val, label in ((1.0, "Lasso (alpha = 1.0)"), (0.5, "Elastic net (alpha = 0.5)"), (0.0, "Ridge limit (alpha = 0.0)")):
    fit_g = rg.elastic_net(X_grp, y_grp, 0.25, alpha=alpha_val)
    c4 = fit_g["coef"][1:5]
    grp_rows.append((label, c4[0], c4[1], c4[2], c4[3], float(np.sum(c4))))
table(grp_rows, ["Estimator (lam = 0.25)", "Copy 1", "Copy 2", "Copy 3", "Copy 4", "Group sum"], fmt="%.3f")

# %% [markdown]
# ### 4.2 Regularisation Paths, Cross-Validation, and High-Dimensional NIR Spectra $(p > n)$
#
# Next, we compute the lasso regularisation path (`rg.path`) and 10-fold cross-validation curve (`rg.cv_penalty`) on the 12-predictor sparse benchmark, contrasting $\lambda_{\min}$ against $\lambda_{\mathrm{1se}}$. We then load `spectra.csv` (80 mixtures measured across $p = 100$ NIR wavelengths from $1100$ to $1700\text{ nm}$ ). As documented in `datasets.describe("spectra.csv")`, two spectra suffer detector saturation clipped at absorbance $0.9$; removing those two faulty records leaves 78 valid mixtures, which we split into $n_{\mathrm{train}} = 55$ calibration samples $(p = 100 > n_{\mathrm{train}})$ and $n_{\mathrm{test}} = 23$ validation mixtures.

# %%
pth_syn = rg.path(X_syn, y_syn, alpha=1.0, n_lams=60)
cv_syn = rg.cv_penalty(X_syn, y_syn, pth_syn["lams"], alpha=1.0, k=10, rng=R(2))
fit_lmin = rg.lasso(X_syn, y_syn, cv_syn["lam_min"])
fit_l1se = rg.lasso(X_syn, y_syn, cv_syn["lam_1se"])

print(
    f"12-predictor sparse benchmark: lam_min = {cv_syn['lam_min']:.4f} ({fit_lmin['n_nonzero']} nonzero, "
    f"spurious = {int(np.sum(fit_lmin['coef'][4:] != 0))}); "
    f"lam_1se = {cv_syn['lam_1se']:.4f} ({fit_l1se['n_nonzero']} nonzero, "
    f"spurious = {int(np.sum(fit_l1se['coef'][4:] != 0))})"
)
assert fit_l1se["n_nonzero"] <= fit_lmin["n_nonzero"], "1-SE lasso model must be at least as sparse as lam_min"
assert np.all(fit_l1se["coef"][1:4] != 0.0), "1-SE lasso must retain all three true active signals"

# Load and screen NIR spectra (p = 100 wavelengths, remove 2 detector-saturated spectra clipped at 0.9)
sp_df = pd.read_csv(datasets.path("spectra.csv"), comment="#")
A_raw = sp_df.filter(like="a1").to_numpy()
wl_nm = np.array([int(col[1:]) for col in sp_df.filter(like="a1").columns])
clean_mask = A_raw.max(axis=1) < 0.9 - 1e-9
n_saturated = int(np.sum(~clean_mask))
A_clean = A_raw[clean_mask]
conc_A = sp_df["conc_A"].to_numpy()[clean_mask]

tr_idx, te_idx = sel.train_test_split(len(conc_A), 0.30, R(4))
A_tr, y_tr = A_clean[tr_idx], conc_A[tr_idx]
A_te, y_te = A_clean[te_idx], conc_A[te_idx]

fit_sp_ridge = rg.ridge_gcv(A_tr, y_tr)["fit"]
lams_sp_l = rg.lambda_max(A_tr, y_tr, alpha=1.0) * np.logspace(0.0, -2.6, 26)
cv_sp_lasso = rg.cv_penalty(A_tr, y_tr, lams_sp_l, alpha=1.0, k=5, rng=R(5))
fit_sp_lasso = rg.lasso(A_tr, y_tr, cv_sp_lasso["lam_1se"])
lams_sp_e = rg.lambda_max(A_tr, y_tr, alpha=0.5) * np.logspace(0.0, -2.6, 26)
cv_sp_enet = rg.cv_penalty(A_tr, y_tr, lams_sp_e, alpha=0.5, k=5, rng=R(5))
fit_sp_enet = rg.elastic_net(A_tr, y_tr, cv_sp_enet["lam_min"], alpha=0.5)

spec_rows = []
preds_te = {}
for name, fit_obj in (
    ("Ridge (GCV)", fit_sp_ridge),
    ("Elastic net (alpha = 0.5, CV)", fit_sp_enet),
    ("Lasso (alpha = 1.0, CV 1-SE)", fit_sp_lasso),
):
    pred_y = lm.add_constant(A_te) @ fit_obj["coef"]
    preds_te[name] = pred_y
    rmse_te = float(np.sqrt(np.mean((y_te - pred_y) ** 2)))
    nnz = int(np.sum(np.abs(fit_obj["coef"][1:]) > 1e-10))
    spec_rows.append((name, fit_obj["lam"], nnz, rmse_te))

print(f"\nNIR spectra screened: removed {n_saturated} clipped samples; n_train = {len(y_tr)}, n_test = {len(y_te)}, p = {A_tr.shape[1]}")
table(spec_rows, ["Calibration model (p = 100 > n = 55)", "Selected lambda", "Active wavelengths", "Test RMSE (g/L)"], fmt="%.4f")

assert n_saturated == 2, f"Expected 2 saturated spectra, found {n_saturated}"
assert A_tr.shape[1] > A_tr.shape[0], "Training split must be high-dimensional (p > n_train)"
for _, _, _, rmse_val in spec_rows:
    assert rmse_val < 0.15, f"Expected NIR test RMSE < 0.15 g/L, got {rmse_val:.4f}"
assert int(np.sum(fit_sp_lasso["coef"][1:] != 0)) < 20, "1-SE lasso should select a sparse wavelength subset"

# %%
# Figure 1: Lasso path and 10-fold CV curve on the 12-predictor sparse benchmark
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

sig_colors = [COLORS["cobalt"], COLORS["crimson"], COLORS["cerulean"]]
sig_names = [r"Signal $x_1$ ($\beta_1^{\ast}=3$)", r"Signal $x_2$ ($\beta_2^{\ast}=-2$)", r"Signal $x_3$ ($\beta_3^{\ast}=1.5$)"]
noise_labeled = False
for j in range(p_syn):
    if j < 3:
        ax1.plot(pth_syn["lams"], pth_syn["coefs"][:, j + 1], color=sig_colors[j], lw=1.7, label=sig_names[j])
    else:
        lbl = "9 noise predictors" if not noise_labeled else None
        ax1.plot(pth_syn["lams"], pth_syn["coefs"][:, j + 1], color="#999999", lw=0.8, alpha=0.8, label=lbl)
        noise_labeled = True

ax1.axvline(cv_syn["lam_min"], ls="--", color="#444444", lw=1.0)
ax1.axvline(cv_syn["lam_1se"], ls=":", color=COLORS["plum"], lw=1.2)
ax1.axhline(0.0, color="#333333", lw=0.6)
ax1.set_xscale("log")
ax1.invert_xaxis()
ax1.set_xlabel(r"Penalty $\lambda$ (decreasing $\rightarrow$)")
ax1.set_ylabel(r"Slope estimate $\hat{\beta}_j$ (-)")
ax1.set_ylim(-4.15, 3.5)
ax1.legend(loc="lower left", fontsize=7.3)
panel_label(ax1, "(a)", x=0.04, y=0.95)

ax2.fill_between(
    cv_syn["lams"],
    cv_syn["mse"] - cv_syn["se"],
    cv_syn["mse"] + cv_syn["se"],
    color=COLORS["ice"],
    alpha=0.95,
    label=r"10-fold CV $\pm 1\mathrm{SE}$",
)
ax2.plot(cv_syn["lams"], cv_syn["mse"], "o-", color=COLORS["cobalt"], lw=1.5, ms=2.6, label="Mean CV MSE")
i_min = int(np.argmin(cv_syn["mse"]))
ax2.axhline(cv_syn["mse"][i_min] + cv_syn["se"][i_min], ls="-.", color="#777777", lw=0.9)
ax2.axvline(cv_syn["lam_min"], ls="--", color="#444444", lw=1.0, label=rf"$\lambda_{{\min}} = {cv_syn['lam_min']:.3f}$")
ax2.axvline(cv_syn["lam_1se"], ls=":", color=COLORS["plum"], lw=1.3, label=rf"$\lambda_{{\mathrm{{1se}}}} = {cv_syn['lam_1se']:.3f}$")
ax2.set_xscale("log")
ax2.invert_xaxis()
ax2.set_xlabel(r"Penalty $\lambda$ (decreasing $\rightarrow$)")
ax2.set_ylabel(r"10-fold CV MSE (-)")
ax2.legend(loc="upper right", fontsize=7.4)
panel_label(ax2, "(b)", x=0.05, y=0.22)

show_figure(fig, "ch10_lasso_path_and_cv")

# %%
# Figure 2: Spectral wavelength weights (p = 100 > n = 55) and held-out concentration predictions
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

ax1.axhline(0.0, color="#555555", lw=0.7)
ax1.axvspan(1225, 1275, color=COLORS["peach"], alpha=0.65, label="Analyte A bands")
ax1.axvspan(1510, 1590, color=COLORS["peach"], alpha=0.65)
ax1.plot(wl_nm, fit_sp_enet["coef"][1:], "-", color=COLORS["cobalt"], lw=1.4, label="Elastic net (0.5)")
nz_idx = np.flatnonzero(np.abs(fit_sp_lasso["coef"][1:]) > 1e-10)
ax1.vlines(wl_nm[nz_idx], 0.0, fit_sp_lasso["coef"][1:][nz_idx], color=COLORS["crimson"], lw=1.6)
ax1.plot(wl_nm[nz_idx], fit_sp_lasso["coef"][1:][nz_idx], "o", color=COLORS["crimson"], ms=4.2, label="Lasso (1-SE)")
ax1.set_xlabel("Wavelength (nm)")
ax1.set_ylabel(r"Slope $\hat{\beta}(\lambda)$ ($\mathrm{g\ L^{-1}}$ / abs.)")
ax1.set_xlim(1090, 1710)
ax1.legend(loc="upper right", fontsize=7.4)
panel_label(ax1, "(a)", x=0.04, y=0.95)

lims = [0.3, 5.2]
ax2.plot(lims, lims, "--", color="#555555", lw=1.0, label="1:1 ideal line")
ax2.scatter(y_te, preds_te["Ridge (GCV)"], s=26, color=COLORS["cobalt"], label="Ridge (GCV)", zorder=3)
ax2.scatter(
    y_te,
    preds_te["Lasso (alpha = 1.0, CV 1-SE)"],
    s=26,
    marker="^",
    color=COLORS["crimson"],
    label="Lasso (1-SE)",
    zorder=4,
)
ax2.set_xlabel(r"True concentration $c_A$ ($\mathrm{g\ L^{-1}}$)")
ax2.set_ylabel(r"Predicted $\hat{c}_A$ ($\mathrm{g\ L^{-1}}$)")
ax2.set_xlim(lims)
ax2.set_ylim(lims)
ax2.legend(loc="upper left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.86, y=0.16)

show_figure(fig, "ch10_spectra_calibration")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Lasso regularisation path (`Tier 2` synthetic recovery):** As $\lambda$ decreases from $\lambda_{\max}$ (left) toward zero (right), the three true signals (cobalt, crimson, cerulean) enter sequentially ahead of the nine gray noise variables. The vertical dashed line marks $\lambda_{\min}$ and the plum dotted line marks $\lambda_{\mathrm{1se}}$, where noise variables remain pinned at zero at the price of mild downward amplitude shrinkage on $\hat{\beta}_{1:3}$.
# - **Figure 1(b) — Ten-fold cross-validation curve:** The horizontal dash-dotted line sits one standard error above the minimum CV MSE. Choosing the largest penalty below that threshold ( $\lambda_{\mathrm{1se}} = 0.264$ ) eliminates spurious noise features without statistically distinguishable loss in out-of-sample accuracy.
# - **Figure 2(a) — High-dimensional NIR wavelength allocation (`spectra.csv`, $p = 100 > n_{\mathrm{train}} = 55$ ):** Shaded peach bands indicate analyte A's true Gaussian absorption centres at $1250\text{ nm}$ and $1550\text{ nm}$ (with analyte B interfering at $1420\text{ nm}$ and $1600\text{ nm}$ ). The 1-SE lasso (crimson pins) concentrates positive weight onto a handful of channels at $1250\text{ nm}$ and $1550\text{ nm}$ plus negative baseline/interference cancellation channels near $1325\text{ nm}$ and $1125\text{ nm}$, whereas the elastic net (cobalt curve) distributes smooth weights across adjacent correlated wavelengths.
# - **Figure 2(b) — Held-out validation parity:** Both dense GCV ridge and sparse 1-SE lasso predict the 23 held-out mixtures tightly along the 1:1 diagonal with test RMSE of $0.016\text{–}0.023\text{ g L}^{-1}$, rescuing a problem where unpenalised OLS has infinitely many interpolating solutions.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Spectral filtering vs. soft thresholding:** Ridge regression damps ill-conditioned singular directions smoothly by $s_j^2 / (s_j^2 + \lambda)$ without ever setting coefficients to zero, whereas the lasso's non-differentiable $\ell_1$ corner soft-thresholds small inner products to exact zeros.
# - **Scaling discipline:** Always check whether a solver penalises $\lVert \mathbf{y}_c - \mathbf{X}_s \tilde{\boldsymbol{\beta}} \rVert_2^2$ (`rg.ridge`) or $\frac{1}{2n}\lVert \mathbf{y}_c - \mathbf{X}_s \tilde{\boldsymbol{\beta}} \rVert_2^2$ (`rg.elastic_net`), related at $\alpha = 0$ by $\lambda_{\mathrm{ridge}} = n \lambda$.
# - **Correlated blocks favour the elastic net:** When physical measurements arrive as smooth spectra or redundant sensor groups, $0 < \alpha < 1$ stabilises variable selection while preserving group sharing.
#
# ### Self-Check Questions
#
# 1. **Question:** Why does `rg.ridge` report $\operatorname{df}(0) = p + 1$ (when $n > p$ and $\mathbf{X}$ has full column rank) rather than $p$, and what does $\lim_{\lambda \to \infty} \operatorname{df}(\lambda)$ equal?
#    **Answer:** Because the centred mean $\bar{y}$ estimates the unpenalised intercept without shrinkage, contributing $1$ degree of freedom at every $\lambda \ge 0$. As $\lambda \to 0$, each $s_j^2 / (s_j^2 + \lambda) \to 1$ giving $1 + p$; as $\lambda \to \infty$, all slope terms vanish and $\operatorname{df}(\lambda) \to 1$ (the intercept-only model).
#
# 2. **Question:** Why is ordinary least squares on the post-lasso active set slightly biased for $p$ values and confidence intervals if evaluated on the same data used to select $\lambda$?
#    **Answer:** Variable selection conditions on the event that surviving predictors had unusually large sample correlations with $\mathbf{y}$; refitting OLS on the same sample removes shrinkage bias in magnitude but still suffers selection-induced optimism (Chapter 09).
#
# 3. **Question:** In the collinear Monte Carlo study of Section 4.1, why did $\lambda = 0.25$ beat OLS in parameter MSE whereas $\lambda = 15$ performed much worse than OLS?
#    **Answer:** At small $\lambda$, the derivative of variance with respect to $\lambda$ at $\lambda = 0$ is strictly negative while squared bias grows as $\mathcal{O}(\lambda^2)$, guaranteeing an interior MSE minimum (Hoerl and Kennard, 1970). At $\lambda = 15 \gg s_2^2$, shrinking the true signal $\beta_1^{\ast} - \beta_2^{\ast} = 3$ toward zero creates large squared bias that swamps the bounded variance reduction.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Why predictor standardisation is mandatory:** Load `concrete.csv`, remove duplicate rows, psi-unit faults (`strength_MPa >= 1000`), and missing water-cement entries (`water_cement <= 0`), and form the eight candidate predictors (`log age`, `w/c`, `SP`, `cement`, `20 mm`, `age x w/c`, `w/c^2`, `age^2`). Compute `rg.path` with `standardize=True` and `standardize=False`, list the variable entry order along each path, and explain quantitatively why unstandardised penalisation distorts selection.
# 2. **Multi-split chemometric benchmark (`spectra.csv`):** Across 10 independent 70/30 train/test splits (`R(0)` through `R(9)`) of the 78 non-saturated NIR spectra, compare held-out `conc_A` test RMSE for GCV ridge (`rg.ridge_gcv`), cross-validated lasso (`rg.lasso`), and 3-component partial least squares (`multivariate.pls`). Report the mean and sample standard deviation of test RMSE across splits and assess whether split-to-split variability dominates method differences.
# 3. **Implement SVD ridge and effective degrees of freedom across a penalty grid:** Write a pure-NumPy function using `np.linalg.svd` that evaluates standardised ridge coefficients $\tilde{\boldsymbol{\beta}}(\lambda)$, original-scale coefficients $\hat{\boldsymbol{\beta}}(\lambda)$, effective degrees of freedom $\operatorname{df}(\lambda) = 1 + \sum_j s_j^2/(s_j^2 + \lambda)$, and $\operatorname{GCV}(\lambda)$ across $\lambda \in [10^{-2}, 10^4]$ on the eight-predictor concrete matrix, verifying agreement with `rg.ridge` to $10^{-12}$ and plotting $\operatorname{df}(\lambda)$ alongside $\operatorname{GCV}(\lambda)$.
#
# [Worked Solutions](../solutions/10_solutions.ipynb)
