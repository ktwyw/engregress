# %% [markdown]
# # 18 · Chemometrics and Bayesian Shrinkage: PCA, PCR, Partial Least Squares, and Conjugate Priors
#
# Optical, infrared, and mass spectra record hundreds of tightly collinear channels per sample while the analytical chemist seeks one or two species concentrations. When predictors outnumber observations ( $p > n$ ) or exhibit near-rank-deficiency, ordinary least squares fails; the regression must regularize either by projecting $\mathbf{X}$ onto a low-dimensional latent subspace or by placing an explicit prior distribution on $\boldsymbol{\beta}$. This chapter builds principal component regression (PCR), NIPALS partial least squares (PLS1), and cancellation-free conjugate Normal–Inverse-Gamma Bayesian linear regression from scratch, demonstrating chemometric calibration on `spectra.csv` and exact 15-digit bridges between Bayesian posteriors, frequentist OLS, and ridge shrinkage.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part IV: Nonlinear, Hierarchical, Nonparametric, and Multivariate Regression
#
# **Prerequisites:** Chapters 07 (Collinearity and SVD Conditioning), 09 (Cross-Validation), and 10 (Ridge and Penalized Regression).
#
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Decompose** collinear spectral matrices via singular value decomposition (PCA) and contrast unsupervised variance compression (PCR) against response-guided covariance projection (PLS1).
# 2. **Implement** the NIPALS PLS1 algorithm from scratch in pure NumPy and verify exact agreement of latent weights, loadings, scores, and wavelength regression vectors with `engregress.multivariate.pls`.
# 3. **Select** latent component dimension by $K$ fold cross-validated $\operatorname{RMSECV}$ (`multivariate.cv_components`) and interpret regression coefficient vectors physically against Beer–Lambert absorption bands.
# 4. **Unify** frequentist OLS, ridge regularization, and Bayesian model comparison using `multivariate.bayesian_linear` under Jeffreys' reference prior, unpenalized-intercept Gaussian ridge priors, and marginal-likelihood Bayes factors.
#
# ### Engineering Context
#
# In `spectra.csv`, near-infrared (NIR) absorbance spectra of $80$ two-analyte liquid mixtures are sampled across $p = 100$ wavelengths ( $\lambda \in [1100, 1700]\ \mathrm{nm}$ in $6\ \mathrm{nm}$ steps) alongside reference concentrations `conc_A` and `conc_B` ( $\mathrm{g/L}$ ). Analyte A absorbs around $1250\ \mathrm{nm}$ and $1550\ \mathrm{nm}$; Analyte B absorbs around $1420\ \mathrm{nm}$ and $1600\ \mathrm{nm}$; every scan is perturbed by random baseline offset and linear tilt; and two samples saturated the photodetector at $0.90\ \mathrm{AU}$. After screening out the two clipped scans, $n = 78$ calibration mixtures remain with $p = 100$ correlated wavelengths — a classic $p > n$ inverse problem where latent-variable projection and shrinkage priors excel.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Under the additive Beer–Lambert law, a centered $(n \times p)$ spectral matrix $\mathbf{X}_c = \mathbf{X} - \mathbf{1}_n\bar{\mathbf{x}}^{\top}$ and centered concentration vector $\mathbf{y}_c = \mathbf{y} - \bar{y}\mathbf{1}_n$ obey $\mathbf{y}_c = \mathbf{X}_c \boldsymbol{\beta} + \boldsymbol{\varepsilon}$. Thin singular value decomposition factors $\mathbf{X}_c = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\top}$ into orthogonal score columns $\mathbf{T} = \mathbf{U}\mathbf{\Sigma}$ and orthonormal spectral loadings $\mathbf{V}$ ( $\mathbf{V}^{\top}\mathbf{V} = \mathbf{I}$ ), with sample variance along component $h$ equal to $\sigma_h^2 / (n - 1)$.
#
# ### Principal Component Regression (PCR) vs. Partial Least Squares (PLS1)
#
# - **PCR (unsupervised subspace):** Retains the first $a$ singular vectors $\mathbf{V}_a$ maximizing $\operatorname{Var}(\mathbf{X}_c \mathbf{v}_h)$ without consulting $\mathbf{y}_c$, regresses $\mathbf{y}_c$ on $\mathbf{T}_a = \mathbf{X}_c \mathbf{V}_a$, and maps back to wavelength space:
#
# $$
# \hat{\boldsymbol{\beta}}_{\mathrm{PCR}}(a) = \mathbf{V}_a \left(\mathbf{T}_a^{\top}\mathbf{T}_a\right)^{-1}\mathbf{T}_a^{\top}\mathbf{y}_c = \sum_{h=1}^a \frac{\mathbf{u}_h^{\top}\mathbf{y}_c}{\sigma_h}\mathbf{v}_h, \qquad \hat{\beta}_0 = \bar{y} - \bar{\mathbf{x}}^{\top}\hat{\boldsymbol{\beta}}_{\mathrm{PCR}}(a).
# $$
#
# - **PLS1 via NIPALS (supervised covariance subspace):** At deflation stage $h = 1, \dots, a$ (starting from $\mathbf{X}_0 = \mathbf{X}_c, \mathbf{y}_0 = \mathbf{y}_c$ ), NIPALS chooses unit weight vector $\mathbf{w}_h$ to maximize squared sample covariance with the deflated response:
#
# $$
# \mathbf{w}_h = \frac{\mathbf{X}_{h-1}^{\top}\mathbf{y}_{h-1}}{\lVert \mathbf{X}_{h-1}^{\top}\mathbf{y}_{h-1} \rVert_2}, \qquad \mathbf{t}_h = \mathbf{X}_{h-1}\mathbf{w}_h, \qquad \mathbf{p}_h = \frac{\mathbf{X}_{h-1}^{\top}\mathbf{t}_h}{\mathbf{t}_h^{\top}\mathbf{t}_h}, \qquad q_h = \frac{\mathbf{y}_{h-1}^{\top}\mathbf{t}_h}{\mathbf{t}_h^{\top}\mathbf{t}_h},
# $$
#
# followed by rank-one deflation $\mathbf{X}_h = \mathbf{X}_{h-1} - \mathbf{t}_h \mathbf{p}_h^{\top}$ and $\mathbf{y}_h = \mathbf{y}_{h-1} - q_h \mathbf{t}_h$. Collecting $\mathbf{W}_a = [\mathbf{w}_1, \dots, \mathbf{w}_a]$, $\mathbf{P}_a = [\mathbf{p}_1, \dots, \mathbf{p}_a]$, and $\mathbf{q}_a = [q_1, \dots, q_a]^{\top}$ yields the closed-form original-variable regression vector
#
# $$
# \hat{\boldsymbol{\beta}}_{\mathrm{PLS}}(a) = \mathbf{W}_a \left(\mathbf{P}_a^{\top}\mathbf{W}_a\right)^{-1}\mathbf{q}_a, \qquad \hat{\beta}_0 = \bar{y} - \bar{\mathbf{x}}^{\top}\hat{\boldsymbol{\beta}}_{\mathrm{PLS}}(a).
# $$
#
# ### Conjugate Normal–Inverse-Gamma Bayesian Linear Regression
#
# Assigning the conjugate prior $\boldsymbol{\beta} \mid \sigma^2 \sim \mathcal{N}(\mathbf{m}_0, \sigma^2 \mathbf{V}_0)$ and $\sigma^2 \sim \operatorname{InvGamma}(a_0, b_0)$ to $\mathbf{y} \mid \boldsymbol{\beta}, \sigma^2 \sim \mathcal{N}(\mathbf{X}\boldsymbol{\beta}, \sigma^2 \mathbf{I}_n)$ yields an exact Normal–Inverse-Gamma posterior with precision $\mathbf{V}_n^{-1} = \mathbf{V}_0^{-1} + \mathbf{X}^{\top}\mathbf{X}$, posterior mean $\mathbf{m}_n = \mathbf{V}_n(\mathbf{V}_0^{-1}\mathbf{m}_0 + \mathbf{X}^{\top}\mathbf{y})$, shape $a_n = a_0 + n / 2$, and cancellation-free positive scale parameter
#
# $$
# b_n = b_0 + \frac{1}{2}\left(\lVert \mathbf{y} - \mathbf{X}\mathbf{m}_n \rVert_2^2 + (\mathbf{m}_n - \mathbf{m}_0)^{\top}\mathbf{V}_0^{-1}(\mathbf{m}_n - \mathbf{m}_0)\right).
# $$
#
# Integrating out $\sigma^2$ produces a marginal Student $t$ posterior $\beta_j \mid \mathbf{y} \sim t_{2 a_n}\left(m_{n, j}, s_{n, j}^2\right)$ with scale $s_{n, j} = \sqrt{(b_n / a_n)(\mathbf{V}_n)_{jj}}$, and (whenever $a_0 > 0, b_0 > 0, \mathbf{V}_0^{-1} \succ \mathbf{0}$ ) the closed-form log marginal likelihood
#
# $$
# \ln p(\mathbf{y}) = \frac{1}{2}\ln\left(\det \mathbf{V}_n \det \mathbf{V}_0^{-1}\right) + a_0 \ln b_0 - a_n \ln b_n + \ln\Gamma(a_n) - \ln\Gamma(a_0) - \frac{n}{2}\ln(2\pi).
# $$
#
# Two exact analytical limits bridge Bayesian and frequentist regression:
#
# 1. **Improper Jeffreys reference prior ( $\mathbf{V}_0^{-1} = \mathbf{0}$, $a_0 = -p/2$, $b_0 = 0$ ):** Gives $\mathbf{m}_n = (\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}\mathbf{y}$, degrees of freedom $2 a_n = n - p$, and Student $t$ scale $\sqrt{(\operatorname{RSS} / (n - p))((\mathbf{X}^{\top}\mathbf{X})^{-1})_{jj}}$, matching frequentist OLS estimates, standard errors, and $t$ confidence intervals identically.
# 2. **Unpenalized-intercept Gaussian ridge prior ( $\mathbf{m}_0 = \mathbf{0}$, $\mathbf{V}_0^{-1} = \operatorname{diag}(0, \lambda, \dots, \lambda)$ ):** Leaves the intercept unpenalized and sets $\mathbf{m}_n$ identically equal to unstandardized ridge regression minimizing $\lVert \mathbf{y} - \beta_0\mathbf{1}_n - \mathbf{X}_{\mathrm{slopes}}\boldsymbol{\beta}_{\mathrm{slopes}} \rVert_2^2 + \lambda \lVert \boldsymbol{\beta}_{\mathrm{slopes}} \rVert_2^2$.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\lambda, A(\lambda)$ | Near-infrared wavelength and decadic absorbance $\log_{10}(I_0 / I)$ | $\mathrm{nm}$, absorbance units ( $\mathrm{AU}$ ) |
# | $c_A, c_B$ | Reference liquid concentrations of Analytes A and B | $\mathrm{g\ L^{-1}}$ |
# | $\mathbf{X}_c, \mathbf{y}_c$ | Mean-centered $(n \times p)$ spectral matrix and centered response vector | $\mathrm{AU}$, $\mathrm{g\ L^{-1}}$ |
# | $\mathbf{T}_a, \mathbf{P}_a, \mathbf{W}_a$ | Latent $(n \times a)$ scores, $(p \times a)$ loadings, and $(p \times a)$ PLS weights | $\mathrm{AU}$, dimensionless, dimensionless |
# | $a, \operatorname{RMSECV}$ | Number of retained latent components and $K$ fold CV root-mean-square error | Integer count, $\mathrm{g\ L^{-1}}$ |
# | $\mathbf{V}_0^{-1}, \mathbf{V}_n^{-1}$ | Prior and posterior relative precision matrices $(\mathbf{V}_n^{-1} = \mathbf{V}_0^{-1} + \mathbf{X}^{\top}\mathbf{X})$ | Inverse squared predictor units |
# | $a_0, b_0, a_n, b_n$ | Prior and posterior Inverse-Gamma shape and scale hyperparameters | Dimensionless, squared response units |
# | $B_{12}$ | Bayes factor $p(\mathbf{y} \mid \mathcal{M}_1) / p(\mathbf{y} \mid \mathcal{M}_2)$ comparing models $\mathcal{M}_1, \mathcal{M}_2$ | Dimensionless odds ratio |

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import multivariate as mv
from engregress import regularized as rg
from engregress import selection as sel

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before running the full library calibration, we verify two core algorithms from scratch in pure NumPy:
#
# 1. **4-component NIPALS PLS1 on `spectra.csv`:** After removing the two detector-saturated scans (`absorbance >= 0.9`), we run four NIPALS deflation steps in pure NumPy on $n = 78$ spectra ( $p = 100$ wavelengths) for `conc_A` ( $\mathrm{g/L}$ ) and cross-check weights, loadings, scores, and wavelength regression coefficients against `mv.pls`.
# 2. **Exact Bayesian–frequentist identities in `mv.bayesian_linear`:** On a two-predictor benchmark where $x_1$ carries true signal and $x_2$ is pure noise, we verify 15-digit agreement between Jeffreys' reference prior and `lm.fit`, 15-digit agreement between the unpenalized-intercept Gaussian ridge prior and `rg.ridge(..., standardize=False)`, and Bayes-factor model selection via `log_marginal`.

# %%
sp_df = pd.read_csv(datasets.path("spectra.csv"), comment="#")
A_raw = sp_df.filter(like="a1").to_numpy()
wl = np.array([int(col[1:]) for col in sp_df.filter(like="a1").columns])
sat_mask = A_raw.max(axis=1) >= 0.9 - 1e-9
sat_indices = np.flatnonzero(sat_mask).tolist()

A_clean = A_raw[~sat_mask]
cA_clean = sp_df.conc_A.to_numpy()[~sat_mask]
cB_clean = sp_df.conc_B.to_numpy()[~sat_mask]

# Part 1: 4-component NIPALS PLS1 from scratch in pure NumPy
mu_x = A_clean.mean(axis=0)
mu_y = float(cA_clean.mean())
Xr = A_clean - mu_x
yr = cA_clean - mu_y

W_list, P_list, Q_list, T_list = [], [], [], []
for _ in range(4):
    w_vec = Xr.T @ yr
    w_vec = w_vec / float(np.linalg.norm(w_vec))
    t_vec = Xr @ w_vec
    tt = float(t_vec @ t_vec)
    p_vec = (Xr.T @ t_vec) / tt
    q_val = float((yr @ t_vec) / tt)
    Xr = Xr - np.outer(t_vec, p_vec)
    yr = yr - q_val * t_vec
    W_list.append(w_vec)
    P_list.append(p_vec)
    Q_list.append(q_val)
    T_list.append(t_vec)

W_np = np.column_stack(W_list)
P_np = np.column_stack(P_list)
q_np = np.array(Q_list)
coef_pls_np = W_np @ np.linalg.solve(P_np.T @ W_np, q_np)
intercept_pls_np = float(mu_y - mu_x @ coef_pls_np)

pls4_lib = mv.pls(A_clean, cA_clean, 4)
pls_coef_err = float(np.max(np.abs(coef_pls_np - pls4_lib["coef"])))
pls_int_err = abs(intercept_pls_np - pls4_lib["intercept"])

assert sat_indices == [17, 52], f"Expected saturated samples [17, 52], got {sat_indices}"
assert pls_coef_err < 1e-13 and pls_int_err < 1e-13, f"NIPALS scratch mismatch: {pls_coef_err}"

# Part 2: Conjugate Bayesian linear regression identities and Bayes factor
g_bay = R(2)
n_bay = 25
x1_b = g_bay.standard_normal(n_bay)
x2_b = g_bay.standard_normal(n_bay)
y_bay = 2.0 + 1.2 * x1_b + 0.6 * g_bay.standard_normal(n_bay)

X_slopes_raw = np.column_stack([x1_b, x2_b])
X_full_b = lm.design(x1_b, x2_b)
X_red_b = lm.design(x1_b)

# (a) Improper Jeffreys reference prior (prior_precision=0.0, a0=-p/2, b0=0.0) vs frequentist OLS
ols_ref = lm.fit(X_full_b, y_bay)
bay_jeff = mv.bayesian_linear(X_full_b, y_bay, prior_precision=0.0, a0=-X_full_b.shape[1] / 2.0, b0=0.0)

jeff_coef_err = float(np.max(np.abs(bay_jeff["mean"] - ols_ref["coef"])))
jeff_se_err = float(np.max(np.abs(bay_jeff["se"] - ols_ref["se"])))
jeff_ci_err = float(np.max(np.abs(bay_jeff["credible"] - ols_ref["ci"])))

# (b) Proper unpenalized-intercept Gaussian ridge prior [0.0, lam, lam] vs regularized.ridge(..., standardize=False)
lam_pen = 14.0
bay_ridge = mv.bayesian_linear(X_full_b, y_bay, prior_precision=np.array([0.0, lam_pen, lam_pen]), a0=2.0, b0=1.0)
freq_ridge = rg.ridge(X_slopes_raw, y_bay, lam_pen, standardize=False)
ridge_coef_err = float(np.max(np.abs(bay_ridge["mean"] - freq_ridge["coef"])))

# (c) Proper diffuse prior (V0 = 25 I, a0 = 2, b0 = 1) Bayes factor comparing M1 (x1 only) vs M12 (x1 + noise x2)
bay_m1 = mv.bayesian_linear(X_red_b, y_bay, prior_precision=np.full(2, 0.04), a0=2.0, b0=1.0)
bay_m12 = mv.bayesian_linear(X_full_b, y_bay, prior_precision=np.full(3, 0.04), a0=2.0, b0=1.0)
bf_1_over_12 = math.exp(bay_m1["log_marginal"] - bay_m12["log_marginal"])

print(f"Screened saturated spectra (max absorbance >= 0.90 AU): indices {sat_indices} -> {len(A_clean)} clean samples")
print(f"NIPALS 4-comp max discrepancy vs mv.pls: coef = {pls_coef_err:.2e}, intercept = {pls_int_err:.2e}\n")
table(
    [
        ("Frequentist OLS (lm.fit)", ols_ref["coef"][0], ols_ref["coef"][1], ols_ref["coef"][2], ols_ref["se"][1], ols_ref["ci"][1, 0], ols_ref["ci"][1, 1]),
        ("Bayesian Jeffreys (tau=0, a0=-p/2, b0=0)", bay_jeff["mean"][0], bay_jeff["mean"][1], bay_jeff["mean"][2], bay_jeff["se"][1], bay_jeff["credible"][1, 0], bay_jeff["credible"][1, 1]),
        ("Frequentist Ridge (lam=14, unstd)", freq_ridge["coef"][0], freq_ridge["coef"][1], freq_ridge["coef"][2], math.nan, math.nan, math.nan),
        ("Bayesian Ridge prior [0, 14, 14]", bay_ridge["mean"][0], bay_ridge["mean"][1], bay_ridge["mean"][2], bay_ridge["se"][1], bay_ridge["credible"][1, 0], bay_ridge["credible"][1, 1]),
    ],
    ["Estimator (n = 25)", "beta_0", "beta_1 (signal)", "beta_2 (noise)", "Scale / SE(b1)", "95% lo (b1)", "95% hi (b1)"],
    fmt="%.6f",
)
print(
    f"\n15-digit identity checks: Jeffreys max |coef/se/CI diff| = {max(jeff_coef_err, jeff_se_err, jeff_ci_err):.2e}; "
    f"Unpenalized-intercept ridge max |coef diff| = {ridge_coef_err:.2e}\n"
    f"Marginal log-likelihoods: M1 (x1 only) = {bay_m1['log_marginal']:.3f}, M12 (x1 + noise x2) = {bay_m12['log_marginal']:.3f} "
    f"-> Bayes factor B_1,12 = {bf_1_over_12:.2f} in favor of parsimonious M1"
)

assert max(jeff_coef_err, jeff_se_err, jeff_ci_err) < 1e-14, "Jeffreys prior must match OLS to 15 digits"
assert ridge_coef_err < 1e-14, "Unpenalized-intercept Gaussian prior must match rg.ridge to 15 digits"
assert bf_1_over_12 > 3.0, f"Bayes factor should favor true model M1 over noise-augmented M12, got {bf_1_over_12}"

# %% [markdown]
# Notice why `prior_precision=[0.0, lam, lam]` matches `rg.ridge(..., standardize=False)` to $4.4 \times 10^{-16}$ without even centering `x1` and `x2` beforehand: setting the prior precision on the intercept column to $0.0$ enforces the exact normal equation $\mathbf{1}_n^{\top}(\mathbf{y} - \mathbf{X}\mathbf{m}_n) = 0$, eliminating intercept shrinkage automatically while penalizing only the slope coefficients by $\lambda \mathbf{I}_{p-1}$.
#
# ### Numerical Watch-Outs
#
# 1. **Detector saturation destroys Beer–Lambert additivity:** Clipped flat-top absorbance peaks (`max >= 0.90 AU` on samples `17` and `52`) introduce severe nonlinear kink artifacts into linear latent projections; screen raw spectra for saturation ceilings and score-space leverage before fitting calibration models.
# 2. **Unsupervised variance vs. analyte signal:** A broad baseline offset carries large Euclidean norm across all 100 wavelengths and therefore dominates PC1 in PCA, even if it has near-zero correlation with `conc_A`. Never truncate PCR purely by an arbitrary "$95\%$ of $\mathbf{X}$ variance" rule without cross-validating prediction error on $\mathbf{y}$.
# 3. **Cancellation-free $b_n$ and improper-prior marginal likelihoods:** Computing $b_n$ via $\mathbf{y}^{\top}\mathbf{y} - \mathbf{m}_n^{\top}\mathbf{V}_n^{-1}\mathbf{m}_n$ suffers catastrophic floating-point cancellation on tight fits (`R2 -> 1`) and can turn negative; the positive quadratic identity $\lVert \mathbf{y} - \mathbf{X}\mathbf{m}_n \rVert_2^2 + (\mathbf{m}_n - \mathbf{m}_0)^{\top}\mathbf{V}_0^{-1}(\mathbf{m}_n - \mathbf{m}_0)$ guarantees $b_n \ge b_0 \ge 0$. Conversely, when any column has zero prior precision ( $\det \mathbf{V}_0^{-1} = 0$ ), the marginal likelihood is undefined (`NaN`) because an improper flat prior spreads unit probability mass over infinite volume (Bartlett's / Jeffreys–Lindley paradox).

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# Returning to the $n = 78$ clean NIR mixtures in `spectra.csv` (`Tier 3` spectroscopic calibration dataset), we compare PCA variance concentration against PLS1 response variance capture, select component counts via 10-fold cross-validation (`mv.cv_components`), and benchmark out-of-sample test $\operatorname{RMSEP}$ ( $\mathrm{g/L}$ ) across 4-component PLS, 4-component PCR, and GCV-tuned ridge regression (`rg.ridge_gcv`) on a $70 / 30$ train/test split.

# %%
pca_clean = mv.pca(A_clean)
cv_pcr = mv.cv_components(A_clean, cA_clean, 10, k=10, rng=R(0), method="pcr")
cv_pls = mv.cv_components(A_clean, cA_clean, 10, k=10, rng=R(0), method="pls")

# Compare per-component % X variance and % y variance for PCA/PCR vs PLS1 across components 1..4
T_pca4 = lm.add_constant(pca_clean["scores"][:, :4])
pcr_y_pct = [100.0 * lm.fit(T_pca4[:, [0, k]], cA_clean)["r2"] for k in range(1, 5)]
pca_x_pct = 100.0 * pca_clean["explained_ratio"][:4]
pls_x_pct = 100.0 * pls4_lib["x_explained"]
pls_y_pct = 100.0 * pls4_lib["y_explained"]

comp_var_rows = [
    (
        k + 1,
        pca_x_pct[k],
        pcr_y_pct[k],
        cv_pcr["rmsecv"][k],
        pls_x_pct[k],
        pls_y_pct[k],
        cv_pls["rmsecv"][k],
    )
    for k in range(4)
]
table(
    comp_var_rows,
    ["Comp a", "PCA X-var (%)", "PCR y-var (%)", "PCR RMSECV (g/L)", "PLS X-var (%)", "PLS y-var (%)", "PLS RMSECV (g/L)"],
    fmt="%.4f",
)

# Held-out 30% test split comparing 4-comp PLS, 4-comp PCR, and GCV Ridge
tr_idx, te_idx = sel.train_test_split(len(cA_clean), 0.30, R(1))
m_pls_tr = mv.pls(A_clean[tr_idx], cA_clean[tr_idx], 4)
m_pcr_tr = mv.pcr(A_clean[tr_idx], cA_clean[tr_idx], 4)
m_rdg_gcv = rg.ridge_gcv(A_clean[tr_idx], cA_clean[tr_idx])
m_rdg_tr = m_rdg_gcv["fit"]

pred_pls_te = mv.pls_predict(m_pls_tr, A_clean[te_idx])
pred_pcr_te = A_clean[te_idx] @ m_pcr_tr["coef"] + m_pcr_tr["intercept"]
pred_rdg_te = lm.add_constant(A_clean[te_idx]) @ m_rdg_tr["coef"]

bench_rows = []
for name_m, p_te in (
    ("PLS1 (4 components)", pred_pls_te),
    ("PCR (4 components)", pred_pcr_te),
    (f"Ridge (GCV lam = {m_rdg_gcv['lam']:.4g})", pred_rdg_te),
):
    rmsep = float(np.sqrt(np.mean((cA_clean[te_idx] - p_te) ** 2)))
    r2_te = float(1.0 - np.sum((cA_clean[te_idx] - p_te) ** 2) / np.sum((cA_clean[te_idx] - cA_clean[te_idx].mean()) ** 2))
    bench_rows.append((name_m, rmsep, r2_te))

print(f"\n10-fold CV optimal components: PCR = {cv_pcr['best']}, PLS = {cv_pls['best']}\n")
table(bench_rows, ["Calibration Model (55 train / 23 test)", "Test RMSEP (g/L)", "Test R2 (-)"], fmt="%.4f")

assert cv_pcr["best"] == 4 and cv_pls["best"] == 4, "4 physical sources (2 analytes + offset + tilt) require 4 components"
assert pls_y_pct[0] > 80.0 and pls_y_pct[0] > pcr_y_pct[0] + 20.0, "PLS component 1 must capture far more y-variance than PC1"
assert cv_pls["rmsecv"][0] < cv_pcr["rmsecv"][0] * 0.65, "1-component PLS must outperform 1-component PCR substantially"
assert bench_rows[0][1] < 0.03, f"Held-out PLS test RMSEP should approach reference noise (<0.03 g/L), got {bench_rows[0][1]}"

# %%
# Figure 1: Raw NIR spectra (highlighting saturated scans) and 10-fold RMSECV component selection
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

ax1.plot(wl, A_clean.T, color=COLORS["cerulean"], lw=0.55, alpha=0.45)
ax1.plot([], [], color=COLORS["cerulean"], lw=1.4, label="Clean spectra (78)")
ax1.plot(wl, A_raw[sat_mask].T, color=COLORS["crimson"], lw=1.4)
ax1.plot([], [], color=COLORS["crimson"], lw=1.5, label="Saturated [17, 52]")
ax1.axhline(0.90, ls=":", color="#333333", lw=1.0, label="0.90 AU clip")
ax1.set_xlabel("Wavelength $\\lambda$ (nm)")
ax1.set_ylabel("Absorbance $A(\\lambda)$ (AU)")
ax1.set_xlim(1100, 1700)
ax1.set_ylim(0.02, 1.24)
ax1.legend(loc="upper right", fontsize=7.3)
panel_label(ax1, "(a)", x=0.04, y=0.95)

ax2.plot(cv_pcr["components"], cv_pcr["rmsecv"], "o--", color=COLORS["coral"], lw=1.5, ms=4.5, label="PCR (10-fold CV)")
ax2.plot(cv_pls["components"], cv_pls["rmsecv"], "D-", color=COLORS["cobalt"], lw=1.7, ms=4.5, label="PLS1 (10-fold CV)")
ax2.axvline(4, ls=":", color="#444444", lw=1.0, label="Optimal $a = 4$")
ax2.set_xlabel("Number of latent components $a$ (-)")
ax2.set_ylabel("Analyte A RMSECV (g/L)")
ax2.set_xticks(np.arange(1, 11))
ax2.set_xlim(0.6, 10.4)
ax2.set_ylim(0.0, 0.96)
ax2.legend(loc="upper right", fontsize=7.5)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "ch18_spectra_and_cv")

# %%
# Figure 2: Chemical interpretation of 4-component PLS coefficients and held-out test calibration (g/L)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

ax1.axhline(0.0, color="#aaaaaa", lw=0.8)
ax1.plot(wl, pls4_lib["coef"], color=COLORS["cobalt"], lw=1.7, label="PLS1 ($a = 4$)")
for w_a, lbl_a in ((1250, "A bands (1250, 1550 nm)"), (1550, None)):
    ax1.axvline(w_a, ls="--", color=COLORS["cobalt"], lw=1.0, alpha=0.75, label=lbl_a)
for w_b, lbl_b in ((1420, "B bands (1420, 1600 nm)"), (1600, None)):
    ax1.axvline(w_b, ls=":", color=COLORS["crimson"], lw=1.1, alpha=0.85, label=lbl_b)
ax1.set_xlabel("Wavelength $\\lambda$ (nm)")
ax1.set_ylabel(r"PLS coefficient $\hat{\beta}(\lambda)$ (g/L per AU)")
ax1.set_xlim(1100, 1700)
ax1.legend(loc="upper right", fontsize=7.1)
panel_label(ax1, "(a)", x=0.04, y=0.95)

c_lim = np.array([0.3, 5.2])
ax2.plot(c_lim, c_lim, "--", color="#555555", lw=1.1, label="1:1 ideal calibration")
ax2.scatter(
    cA_clean[tr_idx],
    mv.pls_predict(m_pls_tr, A_clean[tr_idx]),
    color=COLORS["sky"],
    s=22,
    alpha=0.85,
    label="Training mixtures (55)",
)
ax2.scatter(
    cA_clean[te_idx],
    pred_pls_te,
    color=COLORS["crimson"],
    marker="D",
    s=28,
    edgecolors="#111111",
    linewidths=0.5,
    zorder=4,
    label=f"Held-out test (RMSEP = {bench_rows[0][1]:.3f} g/L)",
)
ax2.set_xlabel("Reference Analyte A concentration (g/L)")
ax2.set_ylabel("Predicted Analyte A concentration (g/L)")
ax2.set_xlim(0.3, 5.2)
ax2.set_ylim(0.3, 5.2)
ax2.legend(loc="upper left", fontsize=7.1)
panel_label(ax2, "(b)", x=0.86, y=0.16)

show_figure(fig, "ch18_pls_coefficients_and_pred")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Raw NIR scans and detector clipping:** The 78 cerulean curves show smooth overlapping Gaussian overtone peaks riding on sample-specific vertical offsets and gentle tilts, whereas samples `17` and `52` (crimson) slam flat against the $0.90\ \mathrm{AU}$ saturation ceiling across 1220 to $1460\ \mathrm{nm}$.
# - **Figure 1(b) — Covariance-guided vs. variance-guided compression:** At $a = 1$, PCR's first score (62.4% of spectral variance, mostly baseline plus mixed total absorbance) leaves $\operatorname{RMSECV} = 0.8755\ \mathrm{g/L}$, whereas PLS1 tilts its first weight vector directly toward `conc_A` (capturing $85.2\%$ of `conc_A` variance immediately) and cuts $\operatorname{RMSECV}$ to $0.5149\ \mathrm{g/L}$. Both methods converge at $a = 4$ ( $\operatorname{RMSECV} = 0.0138\ \mathrm{g/L}$ ), the exact rank of the four systematic physical variations (Analyte A, Analyte B, baseline offset, and baseline slope), after which components $5 \dots 10$ merely fit $0.004\ \mathrm{AU}$ detector noise.
# - **Figure 2(a) — Regression vector as a net analyte spectrum:** Plotting $\hat{\beta}_{\mathrm{PLS}}(\lambda)$ against wavelength confirms chemical validity: positive peaks align with Analyte A's chromophores at $1250\ \mathrm{nm}$ and $1550\ \mathrm{nm}$, negative lobes at $1420\ \mathrm{nm}$ and $1600\ \mathrm{nm}$ subtract Analyte B cross-interference, and the integral and first moment of $\hat{\beta}_{\mathrm{PLS}}(\lambda)$ nearly vanish so baseline offset and linear drift cancel out.
# - **Figure 2(b) — Out-of-sample calibration accuracy:** Across the $23$ held-out test mixtures, 4-component PLS achieves $\operatorname{RMSEP} = 0.0120\ \mathrm{g/L}$ and $R^2 = 0.9999$, tightly tracking the $1:1$ diagonal across the full 0.5 to $5.0\ \mathrm{g/L}$ operating range.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Subspace compression resolves $p > n$ collinearity:** Both PCR and PLS map $p$ correlated wavelengths onto $a \ll \min(n, p)$ orthogonal score vectors; PCR orders directions by predictor variance $\operatorname{Var}(\mathbf{X}_c\mathbf{v})$, whereas PLS orders them by predictor–response covariance $\operatorname{Cov}(\mathbf{X}_c\mathbf{w}, \mathbf{y}_c)^2$ and reaches predictive plateaus in fewer or better-focused components.
# - **Latent rank reflects physical degrees of freedom:** By Beer–Lambert additivity, $M$ absorbing species plus $B$ linear baseline modes span an $(M + B)$ dimensional signal subspace ( $2 + 2 = 4$ components in `spectra.csv`).
# - **Conjugate Bayesian regression unifies OLS, ridge, and Occam's razor:** `mv.bayesian_linear` recovers frequentist OLS under Jeffreys' improper prior, unstandardized ridge point estimates under unpenalized-intercept Gaussian priors, and automatic complexity penalties through the marginal likelihood $p(\mathbf{y} \mid \mathcal{M})$.
#
# ### Self-Check Questions
#
# 1. **Question:** When $a = \operatorname{rank}(\mathbf{X}_c)$ (retaining *all* nonzero components on $n > p$ full-rank data), how do $\hat{\boldsymbol{\beta}}_{\mathrm{PCR}}(a)$ and $\hat{\boldsymbol{\beta}}_{\mathrm{PLS}}(a)$ compare with ordinary least squares?
#    **Answer:** At $a = \operatorname{rank}(\mathbf{X}_c)$, both $\mathbf{V}_a$ and $\mathbf{W}_a$ span the entire row space of $\mathbf{X}_c$, so $\hat{\boldsymbol{\beta}}_{\mathrm{PCR}}(a) = \hat{\boldsymbol{\beta}}_{\mathrm{PLS}}(a) = \hat{\boldsymbol{\beta}}_{\mathrm{OLS}}$ (or the minimum-norm pseudoinverse solution when $p > n$ ). Regularization comes strictly from truncating $a < \operatorname{rank}(\mathbf{X}_c)$.
#
# 2. **Question:** Why do `mv.bayesian_linear`'s `"se"` and `"posterior_sd"` differ by a factor of $\sqrt{a_n / (a_n - 1)}$?
#    **Answer:** Integrating out $\sigma^2 \sim \operatorname{InvGamma}(a_n, b_n)$ yields a Student $t$ distribution with $\nu = 2 a_n$ degrees of freedom and scale parameter $s_j = \sqrt{(b_n / a_n)(\mathbf{V}_n)_{jj}}$ (`"se"`, which multiplies $t_{\nu, 1-\alpha/2}$ to form exact credible intervals), whereas the variance of a $t_\nu$ random variable is $\frac{\nu}{\nu - 2} s_j^2 = \frac{a_n}{a_n - 1} s_j^2$ (`"posterior_sd"`).
#
# 3. **Question:** Why did standardized preprocessing (`scale=False` by default in `mv.pca` and `mv.pls`) suit NIR absorbance spectra better than dividing every wavelength by its sample standard deviation?
#    **Answer:** All 100 NIR channels share common dimensionless absorbance units ( $\mathrm{AU}$ ) and roughly uniform detector noise ( $0.004\ \mathrm{AU}$ ); auto-scaling baseline-only dead-zone wavelengths to unit variance would amplify pure detector noise to equal weight with genuine absorption peaks.

# %% [markdown]
# ## 6. Exercises
#
# 1. **PLS calibration and spectral verification for Analyte B:** On the $78$ clean mixtures of `spectra.csv`, run 10-fold `mv.cv_components` for `conc_B` ( $\mathrm{g/L}$ ) across $a = 1 \dots 8$ components, fit `mv.pls` at the optimal component count, verify that $\hat{\beta}_{\mathrm{PLS}}(\lambda)$ peaks positively near Analyte B's bands ( $1420\ \mathrm{nm}$ and $1600\ \mathrm{nm}$ ) and negatively near Analyte A's bands ( $1250\ \mathrm{nm}$ and $1550\ \mathrm{nm}$ ), and report held-out test $\operatorname{RMSEP}$ ( $\mathrm{g/L}$ ).
# 2. **Quantifying calibration corruption from saturated spectra and score-space outlier screening:** Using the same $70 / 30$ split of the 78 clean spectra for `conc_A`, compare test-set $\operatorname{RMSEP}$ ( $\mathrm{g/L}$ ) on clean test mixtures when 4-component PLS is trained on clean training spectra alone versus adding the two clipped spectra (`[17, 52]`) into the training set. Compute the Mahalanobis score leverage $D_i^2 = \sum_{h=1}^4 t_{ih}^2 / s_h^2$ from `mv.pca` on all 80 spectra to show how outlier screening flags both saturated scans *before* any reference concentration is measured.
# 3. **Implement SVD Principal Component Regression from scratch:** Write a self-contained pure-NumPy function `pcr_scratch(X, y, n_components)` using `np.linalg.svd`, centered score regression, and back-transformation to original predictor units. Verify machine-precision agreement ( $< 10^{-13}$ ) against `mv.pcr(A_clean, cA_clean, k)` for $k \in \{2, 3, 4\}$.
#
# [Worked Solutions](../solutions/18_solutions.ipynb)
