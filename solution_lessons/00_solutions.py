# %% [markdown]
# # Solutions · 00 — Least Squares from First Principles: Orthogonal Projection and QR Factorization
#
# Worked quantitative solutions to the exercises in [Chapter 00](../notebooks/00_least_squares_from_first_principles.ipynb). Attempt each derivation and implementation independently before checking the verification code and figures below.

# %%
from engregress import diagnostics as dg
from engregress import linear as lm
from engregress import models

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** For the 12-point pressure calibration dataset (`rng = R(0)`), construct the $12 \times 12$ hat matrix $\mathbf{H} = \mathbf{Q}\mathbf{Q}^{\top}$ from the thin QR factor of $\mathbf{X} = [\mathbf{1}, \mathbf{x}]$. Verify numerically to `< 1e-13` that $\mathbf{H}^{\top} = \mathbf{H}$, $\mathbf{H}^2 = \mathbf{H}$, $\operatorname{tr}(\mathbf{H}) = 2$, $(\mathbf{I} - \mathbf{H})\mathbf{H} = \mathbf{0}$, $\mathbf{H}\mathbf{y} = \hat{\mathbf{y}}$, $(\mathbf{I} - \mathbf{H})\mathbf{y} = \mathbf{e}$, and confirm that the eigenvalues of $\mathbf{H}$ consist of two ones and ten zeros.

# %%
rng_ex1 = R(0)
x_ex1 = np.sort(rng_ex1.uniform(0.0, 10.0, 12))
y_ex1 = 2.0 + 1.5 * x_ex1 + 2.0 * rng_ex1.normal(size=12)
X_ex1 = lm.design(x_ex1)

Q_ex1, _ = np.linalg.qr(X_ex1)
H_mat = Q_ex1 @ Q_ex1.T
M_mat = np.eye(len(y_ex1)) - H_mat
fit_ex1 = lm.fit(X_ex1, y_ex1)

sym_err = float(np.max(np.abs(H_mat - H_mat.T)))
idem_err = float(np.max(np.abs(H_mat @ H_mat - H_mat)))
orth_proj_err = float(np.max(np.abs(M_mat @ H_mat)))
trace_val = float(np.trace(H_mat))
fitted_err = float(np.max(np.abs(H_mat @ y_ex1 - fit_ex1["fitted"])))
resid_err = float(np.max(np.abs(M_mat @ y_ex1 - fit_ex1["resid"])))
eig_H = np.sort(np.linalg.eigvalsh(H_mat))[::-1]

proj_rows = [
    ("Symmetry ||H - H^T||_inf", f"{sym_err:.2e}"),
    ("Idempotence ||H^2 - H||_inf", f"{idem_err:.2e}"),
    ("Complementary orthogonality ||(I - H) H||_inf", f"{orth_proj_err:.2e}"),
    ("Trace tr(H) (rank p = 2)", f"{trace_val:.14f}"),
    ("Fitted match ||H y - yhat||_inf", f"{fitted_err:.2e}"),
    ("Residual match ||(I - H) y - e||_inf", f"{resid_err:.2e}"),
]
table(proj_rows, ["Projection identity", "Computed value"])
print("\nSorted eigenvalues of H:", np.round(eig_H, 12).tolist())

assert sym_err < 1e-13 and idem_err < 1e-13 and orth_proj_err < 1e-13, "Projection operator identities failed"
assert abs(trace_val - 2.0) < 1e-13, f"Expected tr(H) = 2, got {trace_val}"
assert fitted_err < 1e-13 and resid_err < 1e-13, "H y and (I - H) y must match fitted and residual vectors"
assert float(np.max(np.abs(eig_H - np.r_[np.ones(2), np.zeros(10)]))) < 1e-13, "Spectrum of H must be {1, 1, 0...0}"

# %% [markdown]
# **Interpretation:** Because $\mathbf{Q} \in \mathbb{R}^{12 \times 2}$ has orthonormal columns ( $\mathbf{Q}^{\top}\mathbf{Q} = \mathbf{I}_2$ ), $\mathbf{H} = \mathbf{Q}\mathbf{Q}^{\top}$ satisfies $\mathbf{H}^2 = \mathbf{Q}(\mathbf{Q}^{\top}\mathbf{Q})\mathbf{Q}^{\top} = \mathbf{H}$ and $\operatorname{tr}(\mathbf{H}) = \operatorname{tr}(\mathbf{Q}^{\top}\mathbf{Q}) = \operatorname{tr}(\mathbf{I}_2) = 2.00000000000000$ to machine precision ( $\le 2.2 \times 10^{-16}$ ). Any symmetric idempotent matrix can only have eigenvalues in $\{0, 1\}$, and the multiplicity of $\lambda = 1$ equals $\operatorname{tr}(\mathbf{H}) = p = 2$ (spanning $\mathcal{C}(\mathbf{X})$ ), while the ten zero eigenvalues span the residual subspace $\mathcal{C}(\mathbf{X})^{\perp}$ of dimension $n - p = 10$.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Load `models.norris()` and fit $y$ against shifted predictor $x_{\Delta} = x + \Delta$ for $\Delta \in \{0, 10^4, 10^6, 10^8\}$ using both `lm.fit` (QR) and `np.linalg.solve(X.T @ X, X.T @ y)`. Tabulate unscaled $\kappa(\mathbf{X}_{\Delta})$ and relative slope error against NIST's certified slope $1.00211681802045$, explaining why the true slope is shift-invariant while normal equations degrade by nearly ten orders of magnitude.

# %%
nr = models.norris()
x_nr, y_nr = nr["x"], nr["y"]
cert_slope = float(nr["certified"]["coef"][1])

shifts = [0.0, 1.0e4, 1.0e6, 1.0e8]
shift_rows = []
qr_errs_shift, ne_errs_shift, kappas_shift = [], [], []

for delta in shifts:
    X_sh = lm.design(x_nr + delta)
    kap = dg.condition_number(X_sh, scale=False)["kappa"]
    b_qr_s = lm.fit(X_sh, y_nr)["coef"]
    b_ne_s = np.linalg.solve(X_sh.T @ X_sh, X_sh.T @ y_nr)
    err_qr = abs(float(b_qr_s[1]) - cert_slope) / cert_slope
    err_ne = abs(float(b_ne_s[1]) - cert_slope) / cert_slope
    kappas_shift.append(kap)
    qr_errs_shift.append(max(err_qr, 1e-16))
    ne_errs_shift.append(max(err_ne, 1e-16))
    shift_rows.append((f"{delta:.0e}", f"{kap:.3e}", f"{kap**2:.3e}", f"{err_qr:.2e}", f"{err_ne:.2e}"))

table(shift_rows, ["Shift Delta", "kappa(X)", "kappa(X)^2", "QR slope rel. err", "Normal-eq slope rel. err"])

assert qr_errs_shift[-1] < 1e-9, f"QR slope relative error at Delta=1e8 exceeded 1e-9: {qr_errs_shift[-1]}"
assert ne_errs_shift[-1] > 1e-6, f"Normal-eq slope error at Delta=1e8 should degrade severely: {ne_errs_shift[-1]}"
assert ne_errs_shift[-1] > 1e5 * qr_errs_shift[-1], "QR must outperform normal equations by > 1e5 at Delta=1e8"

# %% [markdown]
# **Interpretation:** Algebraically, translating $x_{\Delta} = x + \Delta$ applies an invertible upper-triangular column operation $[\mathbf{1}, \mathbf{x} + \Delta\mathbf{1}] = [\mathbf{1}, \mathbf{x}] \begin{bmatrix} 1 & \Delta \\ 0 & 1 \end{bmatrix}$, shifting the intercept to $\beta_0 - \beta_1 \Delta$ while leaving the physical slope $\beta_1 = 1.00211681802045$ invariant. Numerically, however, at $\Delta = 10^8$ the column $\mathbf{x} + 10^8 \mathbf{1}$ becomes nearly parallel to $\mathbf{1}$, driving $\kappa(\mathbf{X}_{\Delta}) = 2.92 \times 10^{13}$ and $\kappa(\mathbf{X}_{\Delta}^{\top}\mathbf{X}_{\Delta}) = 8.50 \times 10^{26} \gg 1/\varepsilon_{\mathrm{mach}}$. Forming $\mathbf{X}_{\Delta}^{\top}\mathbf{X}_{\Delta}$ adds $36 \times 10^{16}$ inside $\sum x_{\Delta, i}^2$, wiping out the $\mathcal{O}(10^6)$ centered variation $S_{xx}$ and inflating the normal-equation slope error from $4.87 \times 10^{-15}$ at $\Delta = 0$ to $2.49 \times 10^{-5}$ at $\Delta = 10^8$, whereas Householder QR stays at $5.81 \times 10^{-12}$ — and centering $x - \bar{x}$ before fitting restores $\kappa \approx 10^3$ immediately.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a pure-NumPy function implementing centered simple linear regression ( $\hat{\beta}_1 = S_{xy}/S_{xx}$, $\hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}$, $\hat{\sigma} = \sqrt{\operatorname{RSS}/(n - 2)}$, and $R^2$ ) and verify all four NIST Norris certified quantities to relative error `< 1e-12`. Then contrast centered $S_{xx} = \sum (x_i - \bar{x})^2$ against the textbook one-pass formula $\sum x_i^2 - n\bar{x}^2$ under the shift $\Delta = 10^8$.

# %%
def simple_ols_centered(x_vec: np.ndarray, y_vec: np.ndarray) -> dict:
    """Two-pass centered simple linear regression in pure NumPy."""
    x_bar = float(np.mean(x_vec))
    y_bar = float(np.mean(y_vec))
    dx = x_vec - x_bar
    dy = y_vec - y_bar
    s_xx = float(dx @ dx)
    s_xy = float(dx @ dy)
    s_yy = float(dy @ dy)
    b1 = s_xy / s_xx
    b0 = y_bar - b1 * x_bar
    resid = y_vec - (b0 + b1 * x_vec)
    rss = float(resid @ resid)
    sigma = math.sqrt(rss / (len(y_vec) - 2))
    r2 = 1.0 - rss / s_yy
    return {"b0": b0, "b1": b1, "sigma": sigma, "r2": r2, "s_xx": s_xx}


hand_nr = simple_ols_centered(x_nr, y_nr)
cert_nr = nr["certified"]

cert_check_rows = [
    ("Intercept b0", hand_nr["b0"], float(cert_nr["coef"][0]), abs(hand_nr["b0"] - cert_nr["coef"][0]) / abs(cert_nr["coef"][0])),
    ("Slope b1", hand_nr["b1"], float(cert_nr["coef"][1]), abs(hand_nr["b1"] - cert_nr["coef"][1]) / abs(cert_nr["coef"][1])),
    ("Residual SD s", hand_nr["sigma"], float(cert_nr["sigma"]), abs(hand_nr["sigma"] - cert_nr["sigma"]) / cert_nr["sigma"]),
    ("R2", hand_nr["r2"], float(cert_nr["r2"]), abs(hand_nr["r2"] - cert_nr["r2"]) / cert_nr["r2"]),
]
table(cert_check_rows, ["Statistic", "Centered formula", "NIST certified", "Relative error"], fmt="%.12g")

# Contrast centered S_xx vs one-pass sum(x^2) - n * xbar^2 under shift Delta = 1e8
x_shifted_1e8 = x_nr + 1.0e8
sxx_true = hand_nr["s_xx"]
sxx_centered_shift = float(np.sum((x_shifted_1e8 - np.mean(x_shifted_1e8)) ** 2))
sxx_onepass_shift = float(np.sum(x_shifted_1e8**2) - len(x_shifted_1e8) * float(np.mean(x_shifted_1e8)) ** 2)

err_sxx_cent = abs(sxx_centered_shift - sxx_true) / sxx_true
err_sxx_onepass = abs(sxx_onepass_shift - sxx_true) / sxx_true
print(f"\nTrue S_xx = {sxx_true:.8f}")
print(f"At Delta = 1e8: two-pass centered rel. err = {err_sxx_cent:.2e}; one-pass formula rel. err = {err_sxx_onepass:.2e}")

for _, _, _, rel_e in cert_check_rows:
    assert rel_e < 1e-12, f"NIST Norris certified check exceeded 1e-12: {rel_e}"
assert err_sxx_cent < 1e-10, "Two-pass centered S_xx must remain accurate at Delta = 1e8"
assert err_sxx_onepass > 1e-6, "One-pass S_xx must exhibit catastrophic cancellation at Delta = 1e8"

# %%
# Publication figure summarizing Exercise 1 (hat-matrix spectrum) and Exercise 2 (origin-shift precision)
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9)

eig_idx = np.arange(1, len(eig_H) + 1)
ax1.plot(eig_idx, eig_H, "o-", color=COLORS["cobalt"], lw=1.4, ms=5.0, label=r"Eigenvalues $\lambda_k(\mathbf{H})$")
ax1.axhline(1.0, ls=":", color=COLORS["crimson"], lw=1.0, label=r"Subspace $\mathcal{C}(\mathbf{X})$ ($\lambda = 1$)")
ax1.axhline(0.0, ls="--", color="#666666", lw=0.9)
ax1.set_xlabel("Eigenvalue index $k$ (-)")
ax1.set_ylabel(r"Hat-matrix eigenvalue $\lambda_k$ (-)")
ax1.set_xlim(0.5, 12.5)
ax1.set_ylim(-0.12, 1.22)
ax1.legend(loc="center right", fontsize=7.6)
panel_label(ax1, "(a)", x=0.86, y=0.94)

ax2.loglog(kappas_shift, ne_errs_shift, "s-", color=COLORS["crimson"], lw=1.6, ms=5.2, label=r"Normal eq. $\mathbf{X}^{\top}\mathbf{X}$")
ax2.loglog(kappas_shift, qr_errs_shift, "o-", color=COLORS["cobalt"], lw=1.6, ms=5.2, label="Householder QR (lm.fit)")
ax2.set_xlabel(r"Unscaled condition number $\kappa(\mathbf{X}_{\Delta})$ (-)")
ax2.set_ylabel("Relative slope error vs. NIST (-)")
ax2.set_ylim(1e-17, 1.0)
ax2.legend(loc="upper left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.86, y=0.16)

show_figure(fig, "sol00_projection_and_shift")

# %% [markdown]
# **Interpretation:** Two-pass centered regression reproduces all four NIST Norris certified benchmarks to better than $2 \times 10^{-13}$ relative error (`b0 = -0.262323073774`, `b1 = 1.00211681802`, `sigma = 0.884796396144`, `R2 = 0.999993745884`). Subtracting $\bar{x}$ *before* squaring cancels the $10^8$ baseline shift in the first pass (`err_sxx_cent < 1e-13`), whereas the pocket-calculator formula $\sum x_i^2 - n\bar{x}^2$ subtracts two nearly equal numbers of magnitude $3.6 \times 10^{17}$ to extract $S_{xx} \approx 3.84 \times 10^6$, losing more than ten digits and suffering the exact same catastrophic cancellation documented by the steep crimson $\kappa^2$ curve in Figure 1(b).
