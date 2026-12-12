# %% [markdown]
# # Solutions · 18 — Chemometrics and Bayesian Shrinkage: PCA, PCR, Partial Least Squares, and Conjugate Priors
#
# Worked quantitative solutions to the exercises in [Chapter 18](../notebooks/18_chemometrics_pcr_and_pls.ipynb). Attempt each problem independently before consulting the derivations and verification code below.

# %%
from engregress import datasets
from engregress import multivariate as mv
from engregress import selection as sel

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** On the $78$ clean mixtures of `spectra.csv`, run 10-fold `mv.cv_components` for `conc_B` ( $\mathrm{g/L}$ ) across $a = 1 \dots 8$ components, fit `mv.pls` at the optimal component count, verify that $\hat{\beta}_{\mathrm{PLS}}(\lambda)$ peaks positively near Analyte B's bands ( $1420\ \mathrm{nm}$ and $1600\ \mathrm{nm}$ ) and negatively near Analyte A's bands ( $1250\ \mathrm{nm}$ and $1550\ \mathrm{nm}$ ), and report held-out test $\operatorname{RMSEP}$ ( $\mathrm{g/L}$ ).

# %%
sp_df = pd.read_csv(datasets.path("spectra.csv"), comment="#")
A_all = sp_df.filter(like="a1").to_numpy()
wl = np.array([int(c[1:]) for c in sp_df.filter(like="a1").columns])
sat_mask = A_all.max(axis=1) >= 0.9 - 1e-9

A_clean = A_all[~sat_mask]
cA_clean = sp_df.conc_A.to_numpy()[~sat_mask]
cB_clean = sp_df.conc_B.to_numpy()[~sat_mask]

cv_b = mv.cv_components(A_clean, cB_clean, 8, k=10, rng=R(0), method="pls")
pls_b = mv.pls(A_clean, cB_clean, cv_b["best"])

tr_idx, te_idx = sel.train_test_split(len(cB_clean), 0.30, R(1))
pls_b_tr = mv.pls(A_clean[tr_idx], cB_clean[tr_idx], cv_b["best"])
pred_b_te = mv.pls_predict(pls_b_tr, A_clean[te_idx])
rmsep_b = float(np.sqrt(np.mean((cB_clean[te_idx] - pred_b_te) ** 2)))

# Locate coefficients nearest the four known chromophore centers (1250, 1550 for A; 1420, 1600 for B)
idx_1250 = int(np.argmin(np.abs(wl - 1250)))
idx_1420 = int(np.argmin(np.abs(wl - 1420)))
idx_1550 = int(np.argmin(np.abs(wl - 1550)))
idx_1600 = int(np.argmin(np.abs(wl - 1600)))

table(
    [(a_k, cv_b["rmsecv"][a_k - 1]) for a_k in range(1, 9)],
    ["Components a", "Analyte B 10-fold RMSECV (g/L)"],
    fmt="%.4f",
)
print(
    f"\nCV-selected components for Analyte B: a = {cv_b['best']} (RMSECV = {cv_b['rmsecv'][cv_b['best'] - 1]:.4f} g/L); "
    f"held-out test RMSEP = {rmsep_b:.4f} g/L\n"
    f"PLS coefficients at B bands: beta(1420 nm) = {pls_b['coef'][idx_1420]:+.2f}, beta(1600 nm) = {pls_b['coef'][idx_1600]:+.2f}\n"
    f"PLS coefficients at A bands: beta(1250 nm) = {pls_b['coef'][idx_1250]:+.2f}, beta(1550 nm) = {pls_b['coef'][idx_1550]:+.2f}"
)

assert cv_b["best"] == 4, f"Expected 4 latent components for Analyte B, got {cv_b['best']}"
assert pls_b["coef"][idx_1420] > 0.6 and pls_b["coef"][idx_1600] > 0.6, "Analyte B bands must carry strong positive weights"
assert pls_b["coef"][idx_1550] < -0.15 and float(np.min(pls_b["coef"])) < -0.25, "Analyte A / baseline interference carries negative lobes"
assert rmsep_b < 0.04, f"Expected Analyte B held-out RMSEP < 0.04 g/L, got {rmsep_b}"

# %% [markdown]
# **Interpretation:** Just like Analyte A, Analyte B selects exactly $a = 4$ latent components (reducing 10-fold $\operatorname{RMSECV}$ from $0.6137\ \mathrm{g/L}$ at $a = 1$ down to $0.0208\ \mathrm{g/L}$ at $a = 4$, and achieving held-out test $\operatorname{RMSEP} = 0.0195\ \mathrm{g/L}$ ) because the same four physical degrees of freedom span the mixture absorbance space regardless of which species is targeted. Chemically, $\hat{\beta}_{\mathrm{PLS}}(\lambda)$ flips polarity relative to Chapter 18's Analyte A spectrum: positive peaks align with Analyte B's $1420\ \mathrm{nm}$ and $1600\ \mathrm{nm}$ bands, while negative lobes at $1250\ \mathrm{nm}$ and $1550\ \mathrm{nm}$ project orthogonally to Analyte A.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Using the same $70 / 30$ split of the 78 clean spectra for `conc_A`, compare test-set $\operatorname{RMSEP}$ ( $\mathrm{g/L}$ ) on clean test mixtures when 4-component PLS is trained on clean training spectra alone versus adding the two clipped spectra (`[17, 52]`) into the training set. Compute the Mahalanobis score leverage $D_i^2 = \sum_{h=1}^4 t_{ih}^2 / s_h^2$ from `mv.pca` on all 80 spectra to show how outlier screening flags both saturated scans *before* any reference concentration is measured.

# %%
cA_all = sp_df.conc_A.to_numpy()
clean_idx = np.flatnonzero(~sat_mask)

fit_clean_only = mv.pls(A_all[clean_idx[tr_idx]], cA_all[clean_idx[tr_idx]], 4)
X_contam = np.vstack([A_all[clean_idx[tr_idx]], A_all[sat_mask]])
y_contam = np.r_[cA_all[clean_idx[tr_idx]], cA_all[sat_mask]]
fit_with_sat = mv.pls(X_contam, y_contam, 4)

X_te_clean = A_all[clean_idx[te_idx]]
y_te_clean = cA_all[clean_idx[te_idx]]
rmsep_clean = float(np.sqrt(np.mean((y_te_clean - mv.pls_predict(fit_clean_only, X_te_clean)) ** 2)))
rmsep_contam = float(np.sqrt(np.mean((y_te_clean - mv.pls_predict(fit_with_sat, X_te_clean)) ** 2)))

# Unsupervised 4-PC Hotelling T^2 / Mahalanobis squared distance on all 80 spectra
pca_all80 = mv.pca(A_all)
T4_all = pca_all80["scores"][:, :4]
var4_all = pca_all80["explained_variance"][:4]
hotelling_t2 = np.sum((T4_all**2) / var4_all[None, :], axis=1)

top2_t2_idx = np.argsort(hotelling_t2)[-2:][::-1].tolist()
max_clean_t2 = float(np.max(hotelling_t2[~sat_mask]))
min_sat_t2 = float(np.min(hotelling_t2[sat_mask]))

table(
    [
        ("4-comp PLS trained on 55 clean spectra", rmsep_clean, 1.00),
        ("4-comp PLS trained on 55 clean + 2 saturated", rmsep_contam, rmsep_contam / rmsep_clean),
    ],
    ["Training Set Composition", "Clean-Test RMSEP (g/L)", "Error Inflation Factor"],
    fmt="%.4f",
)
print(
    f"\n4-PC Hotelling T^2 outlier screening (all 80 scans): top-2 indices = {top2_t2_idx}\n"
    f"Saturated T^2 values = {hotelling_t2[sat_mask].round(2).tolist()} vs max clean T^2 = {max_clean_t2:.2f}"
)

assert rmsep_contam > 4.5 * rmsep_clean, f"Saturated scans should inflate clean-test RMSEP >4.5x: {rmsep_contam} vs {rmsep_clean}"
assert set(top2_t2_idx) == {17, 52} and min_sat_t2 > 2.5 * max_clean_t2, "Hotelling T^2 must separate saturated scans cleanly"

# %% [markdown]
# **Interpretation:** Leaving just two saturated scans ( $3.5\%$ of the training set) inside calibration degrades prediction accuracy on valid unsaturated test mixtures more than fivefold ( $\operatorname{RMSEP}$ jumps from $0.0124\ \mathrm{g/L}$ to $0.0657\ \mathrm{g/L}$, a $5.31\times$ error inflation) because PLS spends latent capacity trying to reconcile clipped $0.90\ \mathrm{AU}$ flat-tops with unclipped concentrations. Unsupervised PCA score diagnostics catch both faults automatically: in 4-component score space, samples `17` and `52` register Hotelling $T^2$ values of $36.89$ and $19.95$ against a clean-mixture maximum of $7.45$, enabling automated spectrometer quality control prior to wet-chemistry assay.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a self-contained pure-NumPy function `pcr_scratch(X, y, n_components)` using `np.linalg.svd`, centered score regression, and back-transformation to original predictor units. Verify machine-precision agreement ( $< 10^{-13}$ ) against `mv.pcr(A_clean, cA_clean, k)` for $k \in \{2, 3, 4\}$.

# %%
def pcr_scratch(X: np.ndarray, y: np.ndarray, n_components: int) -> dict:
    X_arr = np.asarray(X, float)
    y_arr = np.asarray(y, float)
    mu_x = X_arr.mean(axis=0)
    mu_y = float(y_arr.mean())
    Xc = X_arr - mu_x
    yc = y_arr - mu_y
    U, s_vals, Vt = np.linalg.svd(Xc, full_matrices=False)
    T_k = U[:, :n_components] * s_vals[:n_components]
    V_k = Vt[:n_components].T
    # Because T_k columns are orthogonal with T_k^T T_k = diag(s_vals^2), gamma_k = (T_k^T y_c) / s_vals^2
    gamma_k = (T_k.T @ yc) / (s_vals[:n_components] ** 2)
    coef = V_k @ gamma_k
    intercept = float(mu_y - mu_x @ coef)
    return {"coef": coef, "intercept": intercept, "fitted": X_arr @ coef + intercept}


pcr_check_rows = []
for k_comp in (2, 3, 4):
    hand_k = pcr_scratch(A_clean, cA_clean, k_comp)
    lib_k = mv.pcr(A_clean, cA_clean, k_comp)
    c_err = float(np.max(np.abs(hand_k["coef"] - lib_k["coef"])))
    i_err = abs(hand_k["intercept"] - lib_k["intercept"])
    f_err = float(np.max(np.abs(hand_k["fitted"] - lib_k["fitted"])))
    pcr_check_rows.append((k_comp, f"{c_err:.2e}", f"{i_err:.2e}", f"{f_err:.2e}"))
    assert max(c_err, i_err, f_err) < 1e-13, f"PCR scratch mismatch at k = {k_comp}"

table(pcr_check_rows, ["Retained PCs k", "Max |coef diff|", "|intercept diff|", "Max |fitted diff|"])

# %%
# Publication figure summarizing Exercise 1 (Analyte B PLS spectrum) and Exercise 2 (PCA score outlier detection)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

ax1.axhline(0.0, color="#aaaaaa", lw=0.8)
ax1.plot(wl, pls_b["coef"], color=COLORS["crimson"], lw=1.7, label="Analyte B PLS ($a=4$)")
for w_b, lbl_b in ((1420, "B peaks (1420, 1600 nm)"), (1600, None)):
    ax1.axvline(w_b, ls="--", color=COLORS["crimson"], lw=1.0, alpha=0.8, label=lbl_b)
for w_a, lbl_a in ((1250, "A troughs (1250, 1550 nm)"), (1550, None)):
    ax1.axvline(w_a, ls=":", color=COLORS["cobalt"], lw=1.1, alpha=0.8, label=lbl_a)
ax1.set_xlabel("Wavelength $\\lambda$ (nm)")
ax1.set_ylabel(r"PLS coefficient $\hat{\beta}_B(\lambda)$ (g/L per AU)")
ax1.set_xlim(1100, 1700)
ax1.set_ylim(-0.68, 1.56)
ax1.legend(loc="upper left", fontsize=7.0)
panel_label(ax1, "(a)", x=0.88, y=0.95)

ax2.scatter(
    pca_all80["scores"][~sat_mask, 0],
    pca_all80["scores"][~sat_mask, 1],
    color=COLORS["cobalt"],
    s=22,
    alpha=0.80,
    label="Clean spectra (78)",
)
ax2.scatter(
    pca_all80["scores"][sat_mask, 0],
    pca_all80["scores"][sat_mask, 1],
    color=COLORS["crimson"],
    marker="D",
    s=44,
    edgecolors="#111111",
    linewidths=0.6,
    zorder=5,
    label="Saturated [17, 52]",
)
for s_i in np.flatnonzero(sat_mask):
    ax2.annotate(
        f"#{s_i}",
        xy=(pca_all80["scores"][s_i, 0], pca_all80["scores"][s_i, 1]),
        xytext=(8, -3),
        textcoords="offset points",
        fontsize=8.0,
        color=COLORS["crimson"],
    )
ax2.set_xlabel("PC1 score $t_1$ (AU)")
ax2.set_ylabel("PC2 score $t_2$ (AU)")
ax2.legend(loc="upper left", fontsize=7.5)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "sol18_analyte_b_and_saturation")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:** Because singular value decomposition orthogonalizes the score columns ( $\mathbf{T}_k^{\top}\mathbf{T}_k = \operatorname{diag}(\sigma_1^2, \dots, \sigma_k^2)$ ), the score regression requires no matrix inversion at all — dividing $\mathbf{T}_k^{\top}\mathbf{y}_c$ elementwise by $\sigma_h^2$ and multiplying by $\mathbf{V}_k$ reproduces `mv.pcr` to $\sim 10^{-14}$. Figure 1(a) confirms the mirror-image Beer–Lambert selectivity of Analyte B's regression vector, while Figure 1(b) shows samples `#17` and `#52` ejected far outside the 78-sample PC1–PC2 score cloud by detector clipping.
