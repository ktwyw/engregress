# %% [markdown]
# # 07 · Multicollinearity: Geometry, Diagnostics, and Subspace Stabilization
#
# When experimental or observational predictors satisfy one or more near-linear constraints — oxide mass fractions summing to nearly $100\text{ wt\%}$ in cement chemistry, adjacent absorbance wavelengths in near-infrared spectroscopy, or uncentered powers $x, x^2, x^3$ over an elevated temperature interval — the columns of $\mathbf{X}$ span a nearly rank-deficient subspace. Least-squares projections onto $\operatorname{col}(\mathbf{X})$ remain well-behaved inside the observed design cloud, yet decomposing that projection into individual coordinates $\hat{\beta}_j$ becomes severely ill-conditioned. This chapter connects variance inflation factors (`dg.vif`), Belsley's scaled condition number (`dg.condition_number`), and correlation-matrix eigendecompositions to physical conservation laws, distinguishes coefficient instability from predictive stability, and stabilizes rank-deficient spectroscopy designs via Principal Component Regression (`mv.pca`, `mv.pcr`).
#
# **Course:** *Regression Analysis from Scratch in Python* — Part II: Assumptions, Structure, and Selection
# **Prerequisites:** Chapter 02 (Multiple Regression and Partial Effects) and Chapter 04 (Regression Diagnostics).
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Quantify** collinearity using Variance Inflation Factors (`dg.vif`), column-equilibrated singular-value condition numbers (`dg.condition_number`), and correlation-matrix eigenvalues.
# 2. **Recover** the physical conservation law behind a near-dependency by rescaling the smallest correlation-matrix eigenvector by column standard deviations ( $\mathbf{v}_{\min} / \mathbf{s}$ ).
# 3. **Contrast** parameter-space variance explosion along ill-determined directions against prediction-space stability inside the observed predictor manifold.
# 4. **Implement** SVD-based Principal Component Regression (`mv.pcr`) from scratch in NumPy to calibrate $p > n$ near-infrared absorbance spectra after screening detector-saturation faults.
#
# ### Engineering Context
#
# Two classic materials and chemical engineering problems anchor this chapter. First, in the Woods–Steinour–Starke (Hald) Portland cement dataset (`models.hald()`, $n = 13$ clinker mixes), four major clinker phases ( $3\mathrm{CaO}\cdot\mathrm{Al}_2\mathrm{O}_3$, $3\mathrm{CaO}\cdot\mathrm{SiO}_2$, $4\mathrm{CaO}\cdot\mathrm{Al}_2\mathrm{O}_3\cdot\mathrm{Fe}_2\mathrm{O}_3$, and $2\mathrm{CaO}\cdot\mathrm{SiO}_2$ ) explain $98.24\%$ of the heat of hydration ( $F = 111.5$ ), yet *no single phase* reaches $5\%$ statistical significance when all four enter together because their weight percentages sum to $95$ to $99\text{ wt\%}$. Second, in `spectra.csv`, $100$ strongly correlated near-infrared wavelengths are measured on only $78$ valid liquid mixtures ( $p = 100 > n = 78$ ), making unregularized OLS algebraically impossible without orthogonal subspace reduction.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Partition an intercept-inclusive design matrix $\mathbf{X} = [\mathbf{1}, \mathbf{X}_{\mathrm{pred}}] \in \mathbb{R}^{n \times p}$ ( $p = d + 1$ ), and let $\mathbf{Z} \in \mathbb{R}^{n \times d}$ denote the centered, unit-variance predictor matrix with entries $Z_{ij} = (X_{ij} - \bar{X}_j) / s_j$, sample standard deviations $s_j = \sqrt{\sum_{i=1}^n (X_{ij} - \bar{X}_j)^2 / (n - 1)}$, and sample correlation matrix $\mathbf{R} = \mathbf{Z}^{\top}\mathbf{Z} / (n - 1)$.
#
# ### Variance Inflation Factors and Spectral Decomposition
#
# By the Frisch–Waugh–Lovell theorem, the OLS sampling variance of slope $\hat{\beta}_j$ ( $j = 1, \dots, d$ ) under homoscedastic noise $\sigma^2$ is
#
# $$
# \operatorname{Var}(\hat{\beta}_j \mid \mathbf{X}) = \frac{\sigma^2}{(n - 1) s_j^2} \cdot \frac{1}{1 - R_j^2} = \frac{\sigma^2}{(n - 1) s_j^2} \cdot \mathrm{VIF}_j,
# $$
#
# where $R_j^2$ is the centered coefficient of determination from regressing column $\mathbf{x}_j$ on the remaining $d - 1$ predictors and an intercept. By block-matrix inversion of $\mathbf{Z}^{\top}\mathbf{Z} = (n - 1)\mathbf{R}$, $\mathrm{VIF}_j$ equals the $j$ th diagonal entry of $\mathbf{R}^{-1}$. Writing the symmetric eigendecomposition $\mathbf{R} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{\top}$ with eigenvalues $0 < \lambda_1 \le \lambda_2 \le \dots \le \lambda_d$ and orthonormal eigenvectors $\mathbf{v}_1, \dots, \mathbf{v}_d$ reveals how a single near-zero eigenvalue $\lambda_1 \ll 1$ dominates variance inflation:
#
# $$
# \mathrm{VIF}_j = (\mathbf{R}^{-1})_{jj} = \sum_{m=1}^d \frac{v_{jm}^2}{\lambda_m} \approx \frac{v_{j1}^2}{\lambda_1}.
# $$
#
# Moreover, $\mathbf{Z}\mathbf{v}_1$ has sample variance $\mathbf{v}_1^{\top}\mathbf{R}\mathbf{v}_1 = \lambda_1 \approx 0$. Translating $\mathbf{Z}\mathbf{v}_1 \approx \mathbf{0}$ back from standardized units $Z_{ij} = (X_{ij} - \bar{X}_j) / s_j$ into physical engineering units yields
#
# $$
# \sum_{j=1}^d \left(\frac{v_{j1}}{s_j}\right)(X_{ij} - \bar{X}_j) \approx 0 \implies \mathbf{w}_{\mathrm{phys}} = \frac{\mathbf{v}_1 / \mathbf{s}}{\lVert \mathbf{v}_1 / \mathbf{s} \rVert_2}.
# $$
#
# Dividing $\mathbf{v}_1$ elementwise by $\mathbf{s}$ is essential whenever predictors have unequal dynamic ranges: in standardized coordinates, variables with wider spread $s_j$ carry proportionally larger entries $v_{j1} \propto s_j w_{\mathrm{phys}, j}$.
#
# ### Scaled Condition Number, Predictive Stability, and Principal Component Regression
#
# To diagnose collinearity involving the intercept column as well as slopes, Belsley, Kuh, and Welsch (1980) scale every column of $\mathbf{X}$ to unit Euclidean norm, $\tilde{\mathbf{X}} = \mathbf{X}\operatorname{diag}(\lVert \mathbf{x}_0 \rVert_2^{-1}, \dots, \lVert \mathbf{x}_d \rVert_2^{-1})$, and compute the **scaled condition number** from its singular values $\sigma_1 \ge \dots \ge \sigma_p > 0$:
#
# $$
# \kappa(\tilde{\mathbf{X}}) = \frac{\sigma_1(\tilde{\mathbf{X}})}{\sigma_p(\tilde{\mathbf{X}})},
# $$
#
# where $\kappa > 30$ indicates strong collinearity. Crucially, for any query $\mathbf{x}_{\ast} = [1, \mathbf{x}_{\mathrm{pred},\ast}^{\top}]^{\top}$ whose standardized deviation $\mathbf{z}_{\ast}$ lies **inside the well-sampled subspace** ( $\mathbf{z}_{\ast}^{\top}\mathbf{v}_1 \approx 0$, obeying the same physical constraint as the training data), the $\lambda_1^{-1}$ term cancels out of the predictive mean variance:
#
# $$
# \operatorname{Var}(\mathbf{x}_{\ast}^{\top}\hat{\boldsymbol{\beta}} \mid \mathbf{X}) = \sigma^2 \left[ \frac{1}{n} + \frac{1}{n - 1}\sum_{m=1}^d \frac{(\mathbf{z}_{\ast}^{\top}\mathbf{v}_m)^2}{\lambda_m} \right].
# $$
#
# Conversely, extrapolating off the training manifold ( $\mathbf{z}_{\ast}^{\top}\mathbf{v}_1 \ne 0$ ) multiplies $\lambda_1^{-1}$ by $(\mathbf{z}_{\ast}^{\top}\mathbf{v}_1)^2$ and blows up predictive uncertainty. When $d$ is large or $p > n$, **Principal Component Regression** (`mv.pcr`) factors the centered predictor matrix $\mathbf{X}_c = \mathbf{U}\mathbf{S}\mathbf{V}^{\top}$, retains only the top $k \ll \min(n, d)$ orthogonal score columns $\mathbf{T}_k = \mathbf{U}_k \mathbf{S}_k$, regresses $\mathbf{y}$ on $[\mathbf{1}, \mathbf{T}_k]$, and maps slopes back via $\hat{\boldsymbol{\beta}}_{\mathrm{PCR}}^{(k)} = \mathbf{V}_k (\mathbf{T}_k^{\top}\mathbf{T}_k)^{-1}\mathbf{T}_k^{\top}\mathbf{y} = \mathbf{V}_k \mathbf{S}_k^{-1}\mathbf{U}_k^{\top}\mathbf{y}$.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\mathbf{X}, \tilde{\mathbf{X}}$ | Raw $n \times p$ design matrix and unit-column-norm scaled design | Predictor units, dimensionless |
# | $\mathbf{R}, \lambda_m, \mathbf{v}_m$ | $d \times d$ predictor correlation matrix, eigenvalues, and eigenvectors | Dimensionless |
# | $\mathrm{VIF}_j$ | Variance Inflation Factor $(1 - R_j^2)^{-1} = (\mathbf{R}^{-1})_{jj}$ | Dimensionless, $[1, \infty)$ |
# | $\kappa(\tilde{\mathbf{X}})$ | Belsley scaled condition number $\sigma_{\max}(\tilde{\mathbf{X}}) / \sigma_{\min}(\tilde{\mathbf{X}})$ | Dimensionless, $[1, \infty)$ |
# | $\mathbf{w}_{\mathrm{phys}}$ | Physical linear-constraint direction $(\mathbf{v}_1 / \mathbf{s}) / \lVert \mathbf{v}_1 / \mathbf{s} \rVert_2$ | Inverse predictor units (normalized) |
# | $\mathbf{T}_k, \mathbf{V}_k$ | Top $k$ PCA score matrix ( $n \times k$ ) and loading matrix ( $d \times k$ ) | Predictor units, dimensionless |

# %%
from engregress import datasets, models
from engregress import diagnostics as dg
from engregress import linear as lm
from engregress import multivariate as mv

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We construct three collinearity and subspace tools from scratch in pure NumPy before calling `engregress`:
#
# 1. **Equivalence of auxiliary $R_j^2$ VIF and spectral $(\mathbf{R}^{-1})_{jj}$** on Hald cement (`models.hald()`), together with the standard-deviation rescaling $\mathbf{v}_1 / \mathbf{s}$ that uncovers the four-clinker mass balance.
# 2. **Belsley's column-equilibrated SVD condition number** $\kappa(\tilde{\mathbf{X}})$.
# 3. **SVD Principal Component Regression** on the $78$ unsaturated NIR mixtures of `spectra.csv` ( $d = 100$ wavelengths).

# %%
hd = models.hald()
X_hald_raw = hd["X"]
y_hald = hd["y"]
Xh = lm.add_constant(X_hald_raw)

# Step 1: Pure-NumPy correlation matrix, spectral VIF = diag(R^-1), and physical constraint vector v_1 / s
n_h, d_h = X_hald_raw.shape
s_hald = X_hald_raw.std(axis=0, ddof=1)
Z_hald = (X_hald_raw - X_hald_raw.mean(axis=0)) / s_hald
R_corr = (Z_hald.T @ Z_hald) / (n_h - 1)
eigvals, eigvecs = np.linalg.eigh(R_corr)

# Spectral inverse R^-1 = V diag(1/eigvals) V^T (no direct matrix inversion needed)
R_inv_spec = (eigvecs / eigvals[None, :]) @ eigvecs.T
vif_spectral = np.diag(R_inv_spec)

v_min = eigvecs[:, 0]
w_phys = (v_min / s_hald) / np.linalg.norm(v_min / s_hald)

# Step 2: Belsley's column-normalized SVD condition number
col_norms = np.linalg.norm(Xh, axis=0)
sv_scaled = np.linalg.svd(Xh / col_norms[None, :], compute_uv=False)
kappa_np = float(sv_scaled[0] / sv_scaled[-1])

# Step 3: Pure-NumPy SVD Principal Component Regression on spectra.csv (k = 3 components)
sp_df = pd.read_csv(datasets.path("spectra.csv"), comment="#")
A_all = sp_df.filter(like="a1").to_numpy(float)
unsat_mask = A_all.max(axis=1) < 0.90 - 1e-9
A_clean = A_all[unsat_mask]
cA_clean = sp_df.conc_A.to_numpy(float)[unsat_mask]

mu_spec = A_clean.mean(axis=0)
U_sp, s_sp, Vt_sp = np.linalg.svd(A_clean - mu_spec, full_matrices=False)
k_pcr = 3
V_k = Vt_sp[:k_pcr].T
coef_pcr_np = V_k @ ((U_sp[:, :k_pcr].T @ cA_clean) / s_sp[:k_pcr])
intercept_pcr_np = float(cA_clean.mean() - mu_spec @ coef_pcr_np)

# Cross-check all three against engregress
vif_ref = dg.vif(Xh)[1:]
cond_ref = dg.condition_number(Xh)
pcr_ref = mv.pcr(A_clean, cA_clean, k_pcr)

err_vif = float(np.max(np.abs(vif_spectral - vif_ref)))
err_kappa = abs(kappa_np - cond_ref["kappa"])
err_pcr_b = float(np.max(np.abs(coef_pcr_np - pcr_ref["coef"])))
err_pcr_int = abs(intercept_pcr_np - pcr_ref["intercept"])

assert err_vif < 1e-9, f"Spectral VIF vs dg.vif mismatch: {err_vif}"
assert err_kappa < 1e-9, f"Scaled condition number mismatch: {err_kappa}"
assert err_pcr_b < 1e-12 and err_pcr_int < 1e-12, f"SVD PCR vs mv.pcr mismatch: {err_pcr_b}, {err_pcr_int}"
assert np.allclose(w_phys, 0.50, atol=0.015), f"Physical weights should all equal ~0.50, got {w_phys}"

print("Hald correlation eigenvalues          :", [round(float(v), 5) for v in eigvals])
print("Smallest correlation eigenvector v_1  :", [round(float(v), 4) for v in v_min])
print("Clinker column SDs s (wt%)            :", [round(float(v), 3) for v in s_hald])
print("Rescaled physical constraint v_1 / s  :", [round(float(v), 4) for v in w_phys], "(equal-weight mixture sum)")
print(f"Hald VIFs = {[round(float(v), 1) for v in vif_spectral]} (max diff vs dg.vif = {err_vif:.2e})")
print(f"Hald Belsley scaled condition number  = {kappa_np:.2f} (diff vs dg.condition_number = {err_kappa:.2e})")
print(f"NIR spectra: {len(A_clean)} clean samples ({int(np.sum(~unsat_mask))} saturated removed), {A_clean.shape[1]} wavelengths")
print(f"Max |manual SVD PCR - mv.pcr|         = {max(err_pcr_b, err_pcr_int):.2e}")

# %% [markdown]
# Look at how cleanly the unit conversion resolves an apparent puzzle in the correlation-matrix eigenvector: in standardized coordinates, $\mathbf{v}_1 = [0.2411, 0.6418, 0.2685, 0.6767]^{\top}$ appears dominated by $x_2$ and $x_4$ only because $3\mathrm{CaO}\cdot\mathrm{SiO}_2$ ( $s_2 = 15.56\text{ wt\%}$ ) and $2\mathrm{CaO}\cdot\mathrm{SiO}_2$ ( $s_4 = 16.74\text{ wt\%}$ ) vary across more than twice the range of the aluminate phases ( $s_1 = 5.88$, $s_3 = 6.41\text{ wt\%}$ ). Dividing by $\mathbf{s}$ and normalizing immediately yields $\mathbf{w}_{\mathrm{phys}} = [0.4980, 0.5012, 0.5094, 0.4913]^{\top}$ — equal weights of $0.50$ on all four clinker oxides, corresponding to the physical mass balance $x_1 + x_2 + x_3 + x_4 \approx 97.4\text{ wt\%}$ (row sums range only from $95$ to $99\text{ wt\%}$, the remainder being gypsum and trace oxides). Notice also that the single rank-1 term $v_{j1}^2 / \lambda_1$ with $\lambda_1 = 0.001624$ accounts for $0.6767^2 / 0.001624 = 281.9$ of $x_4$'s total $\mathrm{VIF}_4 = 282.5$.
#
# ### Numerical Watch-Outs
#
# 1. **Pairwise correlations miss multi-way simplex constraints:** Four mixture components summing to $100\text{ wt\%}$ can exhibit moderate pairwise correlations (for symmetric Dirichlet mixtures, $\operatorname{Corr}(x_j, x_k) = -1/3$ ), yet their joint VIF is infinite and $\lambda_1 = 0$. Always inspect `dg.vif(X)` and `dg.condition_number(X)` rather than scanning pairwise $r_{jk}$ entries alone.
# 2. **Normal equations square the condition number:** Forming $\mathbf{X}^{\top}\mathbf{X}$ squares $\kappa(\mathbf{X}) \mapsto \kappa(\mathbf{X})^2$. On NIST's collinear Longley benchmark ( $\kappa(\tilde{\mathbf{X}}) \approx 4.33 \times 10^4$ ), unscaled $\mathbf{X}^{\top}\mathbf{X}$ reaches condition numbers near $10^{19}$ and loses double-precision digits, whereas `lm.fit` solves thin QR directly on $\mathbf{X}$.
# 3. **Unsupervised variance ordering in PCR:** Principal Component Regression ranks directions strictly by predictor variance $\sigma_m^2$ without consulting $\mathbf{y}$. Always select the component count $k$ via out-of-fold cross-validation (`mv.cv_components`), never by a fixed $90\%$ predictor-variance rule, because a minor $1\%$ spectral mode can carry a major analyte band.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now demonstrate three practical lessons with `engregress`:
#
# 1. **Hald cement subset stabilization:** Comparing the full four-clinker fit ( $R^2 = 0.9824$, $\kappa = 249.6$, zero individual $t$ statistics significant at $\alpha = 0.05$ ) against three-clinker specifications that drop one redundant silicate phase (`drop x4` or `drop x2`), collapsing $\max_j \mathrm{VIF}_j$ from $282.5$ down to $\approx 3.3$.
# 2. **Parameter instability vs. in-manifold predictive precision:** Simulating $300$ replicates of `models.collinear(60, R(k), corr=r)` (true $\boldsymbol{\beta} = [1.0, 2.0, -1.0]^{\top}$ ) across $r \in \{0.0, 0.9, 0.99, 0.999\}$ to verify that $\operatorname{SD}(\hat{\beta}_1)$ blows up as $\sqrt{\mathrm{VIF}}$ while the in-cloud prediction $\hat{y}(1, 1)$ stays rock-steady.
# 3. **Cross-validated PCR calibration on `spectra.csv`:** Selecting the optimal latent dimension $k$ by 10-fold cross-validation (`mv.cv_components(..., method="pcr")`) on the $78$ unsaturated mixtures.

# %%
r_hald_full = lm.fit(Xh, y_hald, hd["names"])
print(lm.summary(r_hald_full))
print(f"\nHald clinker row sums (wt%): {[int(v) for v in X_hald_raw.sum(axis=1)]} (mean = {X_hald_raw.sum(axis=1).mean():.1f} wt%)")
print(f"Scaled condition number kappa(Xh) = {cond_ref['kappa']:.1f}\n")

hald_comp_rows = []
hald_vifs_dict = {}
for drop_idx, label in ((None, "All 4 clinkers"), (4, "Drop x4 (2CaO.SiO2)"), (2, "Drop x2 (3CaO.SiO2)")):
    keep_cols = [j for j in range(5) if j != drop_idx]
    r_sub = lm.fit(Xh[:, keep_cols], y_hald)
    v_sub = dg.vif(Xh[:, keep_cols])[1:]
    k_sub = dg.condition_number(Xh[:, keep_cols])["kappa"]
    hald_vifs_dict[label] = (keep_cols[1:], v_sub)
    max_p_slope = float(np.max(r_sub["p"][1:]))
    hald_comp_rows.append((label, r_sub["adj_r2"], r_sub["sigma"], float(np.max(v_sub)), k_sub, max_p_slope))

table(
    hald_comp_rows,
    ["Hald specification", "Adj. R2", "Residual SD", "Max VIF", "Scaled kappa", "Max slope p-val"],
    fmt="%.4f",
)

# Simulation: coefficient variance explosion vs in-cloud predictive invariance
sim_rows = []
cloud_pts = {}
for corr_val in (0.0, 0.9, 0.99, 0.999):
    b1_samples, b2_samples, pred_in, pred_off = [], [], [], []
    for rep in range(300):
        d_c = models.collinear(60, R(5000 + rep), corr=corr_val)
        r_c = lm.fit(lm.add_constant(d_c["X"]), d_c["y"])
        b1_samples.append(float(r_c["coef"][1]))
        b2_samples.append(float(r_c["coef"][2]))
        pred_in.append(float(np.array([1.0, 1.0, 1.0]) @ r_c["coef"]))
        pred_off.append(float(np.array([1.0, 1.0, -1.0]) @ r_c["coef"]))
    if corr_val in (0.0, 0.99):
        cloud_pts[corr_val] = (np.array(b1_samples), np.array(b2_samples))
    vif_rep = float(dg.vif(lm.add_constant(models.collinear(60, R(0), corr=corr_val)["X"]))[1])
    sim_rows.append(
        (
            corr_val,
            vif_rep,
            float(np.std(b1_samples, ddof=1)),
            float(np.std(pred_in, ddof=1)),
            float(np.std(pred_off, ddof=1)),
        )
    )

print()
table(
    sim_rows,
    ["Corr(x1, x2)", "Sample VIF", "SD(b1) [true=2]", "SD(yhat at (1, 1)) [in-cloud]", "SD(yhat at (1, -1)) [off-cloud]"],
    fmt="%.3f",
)

# PCR component curve and 10-fold CV on spectra.csv
pca_sp = mv.pca(A_clean)
cv_pcr = mv.cv_components(A_clean, cA_clean, max_components=12, k=10, rng=R(7), method="pcr")
rmse_in_pcr = [float(np.sqrt(np.mean(mv.pcr(A_clean, cA_clean, k_c)["resid"] ** 2))) for k_c in range(1, 13)]
print(
    f"\nNIR PCA cumulative variance: 1 PC = {100 * pca_sp['explained_ratio'][0]:.1f}%, "
    f"2 PCs = {100 * pca_sp['explained_ratio'][:2].sum():.1f}%, "
    f"3 PCs = {100 * pca_sp['explained_ratio'][:3].sum():.2f}%"
)
print(
    f"PCR 10-fold RMSECV (g/L): k=1 -> {cv_pcr['rmsecv'][0]:.4f}, k=2 -> {cv_pcr['rmsecv'][1]:.4f}, "
    f"k=3 -> {cv_pcr['rmsecv'][2]:.4f}, min at k={cv_pcr['best']} ({cv_pcr['rmsecv'][cv_pcr['best'] - 1]:.4f})"
)

assert float(np.min(r_hald_full["p"][1:])) > 0.05 and r_hald_full["f_p"] < 1e-6, (
    "Full Hald model has highly significant F test yet zero individually significant slopes at 5%"
)
assert hald_comp_rows[1][3] < 4.0 and hald_comp_rows[2][3] < 4.0, "Dropping x4 or x2 must cut max VIF below 4.0"
assert sim_rows[-1][2] > 20.0 * sim_rows[0][2], "Slope SD must inflate > 20x from r = 0 to r = 0.999"
assert abs(sim_rows[-1][3] - sim_rows[0][3]) < 0.08, "In-cloud prediction SD at (1, 1) must remain stable"
assert cv_pcr["rmsecv"][2] < 0.025, f"3-component PCR RMSECV must resolve analyte A below 0.025 g/L, got {cv_pcr['rmsecv'][2]}"

# %%
# Figure 1: (a) Hald cement VIF collapse upon removing mixture redundancy; (b) Collinear slope cloud (b1, b2)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

clinker_labels = [r"$x_1$ ($\mathrm{C_3A}$)", r"$x_2$ ($\mathrm{C_3S}$)", r"$x_3$ ($\mathrm{C_4AF}$)", r"$x_4$ ($\mathrm{C_2S}$)"]
y_pos = np.arange(4)
vif_all = dg.vif(Xh)[1:]
vif_no4 = np.array([dg.vif(Xh[:, [0, 1, 2, 3]])[1], dg.vif(Xh[:, [0, 1, 2, 3]])[2], dg.vif(Xh[:, [0, 1, 2, 3]])[3], np.nan])
vif_no2 = np.array([dg.vif(Xh[:, [0, 1, 3, 4]])[1], np.nan, dg.vif(Xh[:, [0, 1, 3, 4]])[2], dg.vif(Xh[:, [0, 1, 3, 4]])[3]])

ax1.axvline(10.0, ls=":", color="#555555", lw=1.0, label="VIF = 10")
ax1.barh(y_pos + 0.24, vif_all, height=0.22, color=COLORS["crimson"], label="All 4 clinkers")
ax1.barh(np.array([0, 1, 2]), vif_no4[:3], height=0.22, color=COLORS["cobalt"], label=r"Drop $x_4$")
ax1.barh(np.array([0, 2, 3]) - 0.24, [vif_no2[0], vif_no2[2], vif_no2[3]], height=0.22, color=COLORS["cerulean"], label=r"Drop $x_2$")
ax1.set_xscale("log")
ax1.set_yticks(y_pos)
ax1.set_yticklabels(clinker_labels)
ax1.set_xlabel("Variance Inflation Factor (log scale)")
ax1.set_xlim(0.8, 1100.0)
ax1.legend(loc="lower right", fontsize=7.4)
panel_label(ax1, "(a)", x=0.88, y=0.95)

b1_r99, b2_r99 = cloud_pts[0.99]
b1_r00, b2_r00 = cloud_pts[0.0]
b_line = np.linspace(-1.4, 5.4, 100)
ax2.plot(b_line, 1.0 - b_line, "--", color="#666666", lw=1.0, label=r"$\hat{\beta}_1 + \hat{\beta}_2 = 1$")
ax2.scatter(b1_r99, b2_r99, s=13, color=COLORS["coral"], alpha=0.55, edgecolors="none", label="$r = 0.99$ (VIF = 39)")
ax2.scatter(b1_r00, b2_r00, s=14, color=COLORS["cobalt"], alpha=0.75, edgecolors="none", label="$r = 0.00$ (VIF = 1)")
ax2.scatter([2.0], [-1.0], marker="+", s=70, linewidths=1.8, color="#111111", zorder=5, label=r"True $(2, -1)$")
ax2.set_xlabel(r"Estimated slope $\hat{\beta}_1$ (-)")
ax2.set_ylabel(r"Estimated slope $\hat{\beta}_2$ (-)")
ax2.set_xlim(-1.4, 5.4)
ax2.set_ylim(-4.4, 2.4)
ax2.legend(loc="upper right", fontsize=7.4)
panel_label(ax2, "(b)", x=0.04, y=0.16)

show_figure(fig, "ch07_hald_collinearity_and_ellipse")

# %%
# Figure 2: (a) NIR mixture spectra (p = 100 > n = 78) + saturated fault; (b) PCR in-sample vs 10-fold CV RMSE
wl_nm = np.array([float(col[1:]) for col in sp_df.filter(like="a1").columns])
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.9)

norm_cA = (cA_clean - cA_clean.min()) / (cA_clean.max() - cA_clean.min())
order_cA = np.argsort(cA_clean)
for idx_s in order_cA[::2]:
    ax1.plot(wl_nm, A_clean[idx_s], lw=0.75, alpha=0.75, color=JOSEY_CMAP(float(norm_cA[idx_s])))
sat_idx = int(np.flatnonzero(~unsat_mask)[0])
ax1.plot(wl_nm, A_all[sat_idx], "--", color="#222222", lw=1.3, label="Clipped fault (0.90)")
sm = plt.cm.ScalarMappable(cmap=JOSEY_CMAP, norm=plt.Normalize(vmin=float(cA_clean.min()), vmax=float(cA_clean.max())))
cbar = fig.colorbar(sm, ax=ax1, pad=0.02)
cbar.set_label(r"$c_A$ (g/L)", fontsize=8.5)
ax1.set_xlabel("Wavelength $\\lambda$ (nm)")
ax1.set_ylabel("Absorbance (-)")
ax1.set_xlim(1100.0, 1700.0)
ax1.set_ylim(0.03, 1.09)
ax1.legend(loc="upper right", fontsize=7.5)
panel_label(ax1, "(a)", x=0.04, y=0.95)

comp_axis = cv_pcr["components"]
ax2.semilogy(comp_axis, rmse_in_pcr, "s--", color=COLORS["cerulean"], lw=1.4, ms=4.3, label="In-sample RMSE")
ax2.semilogy(comp_axis, cv_pcr["rmsecv"], "o-", color=COLORS["crimson"], lw=1.7, ms=4.6, label="10-fold RMSECV")
ax2.axvline(3, ls=":", color="#444444", lw=1.1, label="3 latent factors")
ax2.set_xlabel("Retained principal components $k$ (-)")
ax2.set_ylabel("Analyte A error (g/L)")
ax2.set_xlim(0.6, 12.4)
ax2.set_ylim(8e-3, 1.8)
ax2.legend(loc="upper right", fontsize=7.6)
panel_label(ax2, "(b)", x=0.04, y=0.16)

show_figure(fig, "ch07_nir_spectra_and_pcr")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Removing the redundant simplex coordinate on Hald cement:** When all four clinker oxides enter together (crimson bars), $\mathrm{VIF}_2 = 254.4$ and $\mathrm{VIF}_4 = 282.5$ exceed the conventional $\mathrm{VIF} = 10$ threshold by more than $25\times$, inflating standard errors by $\sqrt{282.5} \approx 16.8\times$. Dropping either $x_4$ (cobalt bars) or $x_2$ (cerulean bars) breaks the $\sum_j x_j \approx 97.4\text{ wt\%}$ sum constraint, dropping every remaining VIF below $3.7$, lowering the scaled condition number from $249.6$ to $13.7$ (`drop x4`), and slightly *improving* adjusted $R^2$ from $0.9736$ to $0.9764$.
# - **Figure 1(b) — Why coefficients blow up while in-cloud predictions stay tight:** At $r = 0.99$ (coral cloud), the $300$ OLS estimates $(\hat{\beta}_1, \hat{\beta}_2)$ spread across six units along the diagonal ridge $\hat{\beta}_1 + \hat{\beta}_2 = 1$ ( $\operatorname{SD}(\hat{\beta}_1) = 1.023$ vs. $0.141$ at $r = 0$ ), frequently flipping the sign of $\hat{\beta}_1$ or $\hat{\beta}_2$. Yet perpendicular to that ridge — which determines the in-cloud prediction $\hat{y}(1, 1) = \hat{\beta}_0 + \hat{\beta}_1 + \hat{\beta}_2$ — the coral cloud is *narrower* than the $r = 0$ cobalt circle ( $\operatorname{SD} = 0.192$ vs. $0.242$ ), whereas off-manifold prediction at $(1, -1)$ along $\hat{\beta}_1 - \hat{\beta}_2$ explodes to $\operatorname{SD} = 2.019$.
# - **Figure 2(a) & (b) — Orthogonal subspace calibration for $p > n$ NIR spectra:** Neighboring NIR wavelengths co-vary smoothly across the two Gaussian absorption bands and linear baseline drift (`spectra.csv`, Panel `(a)`), with two detector-clipped faults flatlined at $0.90$ removed prior to calibration. Projecting the $100$ collinear wavelengths onto $k = 3$ orthogonal principal components captures $98.50\%$ of spectral variance and drops 10-fold cross-validated error from $1.21\text{ g/L}$ ( $k = 1$ ) to $0.0162\text{ g/L}$ ( $k = 3$ ) in Panel `(b)`, beyond which additional components merely fit instrumental noise ( $\sigma_{\mathrm{noise}} \approx 0.004$ absorbance units).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Diagnostics name the physics:** $\mathrm{VIF}_j = (\mathbf{R}^{-1})_{jj}$ measures coordinate variance inflation relative to orthogonal predictors, $\kappa(\tilde{\mathbf{X}})$ includes intercept-slope conditioning, and $\mathbf{w}_{\mathrm{phys}} \propto \mathbf{v}_{\min} / \mathbf{s}$ translates the smallest correlation eigenvector directly into the physical conservation or mixture equation.
# - **Interpretation vs. interpolation:** Near-collinearity makes individual partial slopes unidentifiable without domain constraints or prior shrinkage, yet predictions at new operating points *obeying the same predictor correlation structure* remain well-determined.
# - **Remedies match the cause:** Center predictors before forming powers or interactions (curing origin-induced collinearity); drop a reference component or form physically meaningful ratios for compositional mixtures; or project onto cross-validated orthogonal components (`mv.pcr`, Chapter 18 `mv.pls`) or penalized objectives (Chapter 10 Ridge/Lasso) when $p$ is large.
#
# ### Self-Check Questions
#
# 1. **Question:** Why did dropping $x_4$ (`2CaO.SiO2`) from the Hald cement model change the remaining slopes (for example, $\hat{\beta}_1$ moved from $1.55$ to $1.70\text{ cal/g}$ per $\mathrm{wt\%}$ )?
#    **Answer:** In a mixture where $x_1 + x_2 + x_3 + x_4 \approx 97.4\text{ wt\%}$, one cannot increase $x_1$ by $1\text{ wt\%}$ while holding $x_2, x_3, x_4$ fixed unless the unmeasured minor oxides absorb the difference. When $x_4$ is omitted as the reference phase, $\hat{\beta}_1 = 1.70$ cleanly measures the differential heat evolved when $1\text{ wt\%}$ of $x_1$ *replaces* $1\text{ wt\%}$ of $x_4$ ( $\beta_1 - \beta_4$ ).
#
# 2. **Question:** Why must detector-saturated spectra (`max(absorbance) == 0.90`) be removed *before* running PCA in `mv.pcr`?
#    **Answer:** Flat-topped clipping introduces a large nonlinear distortion across peak wavelengths; because PCA maximizes raw spectral variance, even two clipped rows rotate the leading loadings away from the true Beer–Lambert analyte spectra and degrade linear calibration for every remaining sample.
#
# 3. **Question:** If $\kappa(\tilde{\mathbf{X}}) = 249.6$ on Hald cement, why did `lm.fit` still compute accurate OLS coefficients without losing floating-point digits?
#    **Answer:** Double precision provides $\approx 16$ decimal digits ( $\epsilon_{\mathrm{mach}} \approx 2.2 \times 10^{-16}$ ), so thin QR with $\kappa \approx 2.5 \times 10^2$ loses fewer than $3$ digits numerically. The difficulty on Hald is **statistical** amplification of measurement noise ( $\sigma = 2.45\text{ cal/g}$ multiplied by $\sqrt{\mathrm{VIF}} \approx 16.8$ ), not floating-point roundoff.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Origin-induced polynomial collinearity vs. translation-invariant mixture collinearity:** For $x$ equally spaced on $[1, 5]$ ( $n = 60$ ), construct the cubic polynomial design $[1, x, x^2, x^3]$ and compare its VIFs and scaled condition number against the centered cubic design $[1, x - \bar{x}, (x - \bar{x})^2, (x - \bar{x})^3]$. Repeat centering on the four Hald cement ingredients, verify identical fitted values $\hat{\mathbf{y}}$ in both experiments, and explain algebraically why centering cures polynomial VIFs yet leaves Hald's VIFs completely unchanged.
# 2. **In-manifold stability vs. off-simplex extrapolation hazard on Hald cement:** Compare the fitted values and mean-response standard errors `se_mean` of the full four-clinker Hald model (`const, x1, x2, x3, x4`) against the two-clinker model (`const, x1, x2`) across all $13$ observed mixes ( $\sum_j x_j \in [95, 99]\text{ wt\%}$ ), and then evaluate both models at an off-simplex query $(x_1, x_2, x_3, x_4) = (20, 70, 20, 0)\text{ wt\%}$ ( $\sum_j x_j = 110\text{ wt\%}$ ). Explain why the four-clinker `se_mean` explodes while the two-clinker `se_mean` looks deceptively small.
# 3. **Implement it yourself — Belsley's scaled SVD condition number and variance-decomposition proportions:** Write a pure-NumPy function `belsley_diagnostics(X)` using `np.linalg.svd` on unit-length-scaled columns $\tilde{\mathbf{X}}$ that returns `kappa`, the condition indices $\eta_k = \sigma_{\max} / \sigma_k$, and the $p \times p$ variance-decomposition proportion matrix $\Pi_{kj}$ showing which columns share the smallest singular value. Verify `kappa` to $< 10^{-11}$ against `dg.condition_number(X)` on both Hald cement (`249.5783`) and NIST StRD Longley (`43275.0436`).
#
# [Worked Solutions](../solutions/07_solutions.ipynb)
