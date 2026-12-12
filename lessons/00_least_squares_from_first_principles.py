# %% [markdown]
# # 00 · Least Squares from First Principles: Orthogonal Projection and QR Factorization
#
# Every empirical law in engineering data analysis begins with an overdetermined linear system: $n$ noisy measurements $\mathbf{y} \in \mathbb{R}^n$ constrained by $p \le n$ parameters $\boldsymbol{\beta} \in \mathbb{R}^p$ through a design matrix $\mathbf{X} \in \mathbb{R}^{n \times p}$. Ordinary least squares resolves that overdetermination geometrically by projecting $\mathbf{y}$ orthogonally onto the column space of $\mathbf{X}$. Although textbooks write the resulting normal equations as $\mathbf{X}^{\top}\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}^{\top}\mathbf{y}$, forming $\mathbf{X}^{\top}\mathbf{X}$ explicitly in floating-point arithmetic squares the condition number of $\mathbf{X}$ and discards half the available digits on ill-conditioned designs. This opening chapter derives the projection geometry, constructs thin QR least squares from scratch in NumPy, benchmarks QR against normal equations on the NIST StRD Longley reference problem, and uses Anscombe's quartet to establish why algebraic fit summaries never replace visual diagnostics.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part I: Linear Models and Diagnostics
#
# **Prerequisites:** Introductory matrix algebra (inner products, subspaces, triangular systems) and descriptive statistics.
#
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive** the least-squares normal equations $\mathbf{X}^{\top}\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}^{\top}\mathbf{y}$, the symmetric idempotent hat matrix $\mathbf{H}$, and the Pythagorean sum-of-squares decomposition from orthogonal projection in $\mathbb{R}^n$.
# 2. **Implement** thin QR least-squares estimation ( $\mathbf{X} = \mathbf{Q}\mathbf{R}$, $\mathbf{R}\hat{\boldsymbol{\beta}} = \mathbf{Q}^{\top}\mathbf{y}$ ) and leverage extraction ( $h_{ii} = \sum_{k=1}^p Q_{ik}^2$ ) from scratch in pure NumPy without forming or inverting $\mathbf{X}^{\top}\mathbf{X}$.
# 3. **Quantify** floating-point precision loss on the NIST StRD Longley benchmark by contrasting the unscaled design condition number $\kappa(\mathbf{X}) \approx 4.86 \times 10^9$ against Belsley's column-equilibrated condition number $\kappa_{\mathrm{scaled}}(\mathbf{X}) \approx 4.33 \times 10^4$.
# 4. **Explain** through Anscombe's quartet why identical regression coefficients, $R^2$, and residual standard deviations can arise from radically different data mechanisms.
#
# ### Engineering Context
#
# Suppose an instrumentation engineer fits a transducer calibration curve or correlates reactor yield against temperature (in kelvin), pressure (in megapascals), and operating year (such as $2015$ to $2026$ ). When predictors carry large baseline offsets or move nearly in lockstep, the columns of $\mathbf{X}$ point in almost the same direction in $\mathbb{R}^n$. Understanding both the subspace geometry of projection and the numerical stability of orthogonal triangularization ensures that estimated physical constants reflect the measurements rather than floating-point cancellation—and reminds us to plot every fit before trusting its summary numbers.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# Consider $n$ observations of a scalar response $y_i$ paired with $p$ basis functions or predictor columns assembled into $\mathbf{X} \in \mathbb{R}^{n \times p}$ of full column rank $\operatorname{rank}(\mathbf{X}) = p \le n$:
#
# $$
# \mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon},
# $$
#
# where $\boldsymbol{\beta} \in \mathbb{R}^p$ is the unknown parameter vector and $\boldsymbol{\varepsilon} \in \mathbb{R}^n$ represents measurement and modeling discrepancy. For any candidate parameter vector $\mathbf{b} \in \mathbb{R}^p$, the candidate prediction $\mathbf{X}\mathbf{b}$ lies in the $p$ dimensional column space $\mathcal{C}(\mathbf{X}) = \{\mathbf{X}\mathbf{b} : \mathbf{b} \in \mathbb{R}^p\} \subset \mathbb{R}^n$, and the residual vector is $\mathbf{e}(\mathbf{b}) = \mathbf{y} - \mathbf{X}\mathbf{b}$.
#
# ### Orthogonal Projection and the Normal Equations
#
# Ordinary least squares chooses $\hat{\boldsymbol{\beta}}$ to minimize the squared Euclidean length of the residual vector:
#
# $$
# S(\mathbf{b}) = \lVert \mathbf{y} - \mathbf{X}\mathbf{b} \rVert_2^2 = \mathbf{y}^{\top}\mathbf{y} - 2\mathbf{b}^{\top}\mathbf{X}^{\top}\mathbf{y} + \mathbf{b}^{\top}\mathbf{X}^{\top}\mathbf{X}\mathbf{b}.
# $$
#
# Setting the gradient $\nabla_{\mathbf{b}} S(\hat{\boldsymbol{\beta}}) = -2\mathbf{X}^{\top}(\mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}) = \mathbf{0}$ (and noting that the Hessian $2\mathbf{X}^{\top}\mathbf{X}$ is symmetric positive definite whenever $\operatorname{rank}(\mathbf{X}) = p$ ) yields the **orthogonality condition** and the **normal equations**:
#
# $$
# \mathbf{X}^{\top}\mathbf{e} = \mathbf{0} \quad \Longleftrightarrow \quad \mathbf{X}^{\top}\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}^{\top}\mathbf{y}, \qquad \mathbf{e} = \mathbf{y} - \hat{\mathbf{y}}, \qquad \hat{\mathbf{y}} = \mathbf{X}\hat{\boldsymbol{\beta}}.
# $$
#
# Every column of $\mathbf{X}$ is perpendicular to $\mathbf{e}$. When $\mathbf{X}$ contains an intercept column $\mathbf{1} = [1, \dots, 1]^{\top}$, orthogonality $\mathbf{1}^{\top}\mathbf{e} = \sum_{i=1}^n e_i = 0$ forces the residuals to have exact zero mean, and $\hat{\mathbf{y}}^{\top}\mathbf{e} = \hat{\boldsymbol{\beta}}^{\top}\mathbf{X}^{\top}\mathbf{e} = 0$ gives the centered Pythagorean identity
#
# $$
# \underbrace{\sum_{i=1}^n (y_i - \bar{y})^2}_{\operatorname{TSS}} = \underbrace{\sum_{i=1}^n (\hat{y}_i - \bar{y})^2}_{\operatorname{ESS}} + \underbrace{\sum_{i=1}^n e_i^2}_{\operatorname{RSS}}, \qquad R^2 = 1 - \frac{\operatorname{RSS}}{\operatorname{TSS}}.
# $$
#
# The linear operator mapping $\mathbf{y}$ to $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$ is the **hat matrix** $\mathbf{H} = \mathbf{X}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}$, which is symmetric ( $\mathbf{H}^{\top} = \mathbf{H}$ ), idempotent ( $\mathbf{H}^2 = \mathbf{H}$ ), and satisfies $\operatorname{tr}(\mathbf{H}) = p$.
#
# ### Thin QR Factorization and Numerical Conditioning
#
# Factoring $\mathbf{X}$ into an $n \times p$ matrix $\mathbf{Q}$ with orthonormal columns ( $\mathbf{Q}^{\top}\mathbf{Q} = \mathbf{I}_p$ ) and an upper-triangular nonsingular matrix $\mathbf{R} \in \mathbb{R}^{p \times p}$ avoids forming the Gram matrix $\mathbf{X}^{\top}\mathbf{X} = \mathbf{R}^{\top}\mathbf{R}$:
#
# $$
# \mathbf{X} = \mathbf{Q}\mathbf{R} \quad \Longrightarrow \quad \mathbf{R}\hat{\boldsymbol{\beta}} = \mathbf{Q}^{\top}\mathbf{y}, \qquad (\mathbf{X}^{\top}\mathbf{X})^{-1} = \mathbf{R}^{-1}\mathbf{R}^{-\top}, \qquad \mathbf{H} = \mathbf{Q}\mathbf{Q}^{\top}, \qquad h_{ii} = \sum_{k=1}^p Q_{ik}^2.
# $$
#
# Let $\sigma_1(\mathbf{X}) \ge \dots \ge \sigma_p(\mathbf{X}) > 0$ denote the singular values of $\mathbf{X}$. The 2-norm condition number of $\mathbf{X}$ and of its Gram matrix satisfy
#
# $$
# \kappa(\mathbf{X}) = \frac{\sigma_1(\mathbf{X})}{\sigma_p(\mathbf{X})}, \qquad \kappa(\mathbf{X}^{\top}\mathbf{X}) = \frac{\sigma_1(\mathbf{X})^2}{\sigma_p(\mathbf{X})^2} = \kappa(\mathbf{X})^2.
# $$
#
# In IEEE 754 `float64` arithmetic ( $\varepsilon_{\mathrm{mach}} = 2^{-53} \approx 1.11 \times 10^{-16}$ ), Householder QR incurs forward coefficient sensitivity governed primarily by $\kappa(\mathbf{X})\varepsilon_{\mathrm{mach}}$ (plus a $\kappa(\mathbf{X})^2 \varepsilon_{\mathrm{mach}} \lVert \mathbf{e} \rVert_2 / \lVert \hat{\mathbf{y}} \rVert_2$ residual term that stays small on tight fits), whereas forming and solving $\mathbf{X}^{\top}\mathbf{X}\hat{\boldsymbol{\beta}} = \mathbf{X}^{\top}\mathbf{y}$ exposes the calculation directly to $\kappa(\mathbf{X})^2 \varepsilon_{\mathrm{mach}}$ even when $\mathbf{e} = \mathbf{0}$. Because $\kappa(\mathbf{X})$ changes when columns are expressed in disparate physical units, Belsley, Kuh, and Welsch (1980) also define the **column-equilibrated condition number** $\kappa_{\mathrm{scaled}}(\mathbf{X}) = \kappa(\mathbf{X}\mathbf{D}^{-1})$ with $D_{jj} = \lVert \mathbf{x}_j \rVert_2$ to diagnose structural multicollinearity independent of units (values above $30$ indicate strong collinearity).
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\mathbf{X} \in \mathbb{R}^{n \times p}$ | Design matrix of $n$ observations and $p$ columns | Predictor physical units |
# | $\mathbf{y}, \hat{\mathbf{y}}, \mathbf{e} \in \mathbb{R}^n$ | Observed response, fitted projection $\mathbf{X}\hat{\boldsymbol{\beta}}$, and residual $\mathbf{y} - \hat{\mathbf{y}}$ | Response physical units |
# | $\hat{\boldsymbol{\beta}} \in \mathbb{R}^p$ | Ordinary least-squares parameter vector | Response units per predictor unit |
# | $\mathbf{Q} \in \mathbb{R}^{n \times p}, \mathbf{R} \in \mathbb{R}^{p \times p}$ | Orthonormal-column factor ( $\mathbf{Q}^{\top}\mathbf{Q} = \mathbf{I}_p$ ) and upper-triangular factor of $\mathbf{X}$ | $\mathbf{Q}$ dimensionless; $\mathbf{R}$ predictor units |
# | $\mathbf{H}, h_{ii}$ | Hat matrix $\mathbf{Q}\mathbf{Q}^{\top}$ and observation leverage $H_{ii} \in [0, 1]$ | Dimensionless `(-)` |
# | $\kappa(\mathbf{X}), \kappa_{\mathrm{scaled}}(\mathbf{X})$ | Unscaled and unit-column-norm condition numbers $\sigma_1 / \sigma_p$ | Dimensionless `(-)` |
# | $R^2, \hat{\sigma}$ | Coefficient of determination $1 - \operatorname{RSS}/\operatorname{TSS}$ and residual SD $\sqrt{\operatorname{RSS}/(n - p)}$ | $R^2$ dimensionless; $\hat{\sigma}$ response units |

# %%
from engregress import diagnostics as dg
from engregress import linear as lm
from engregress import models

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `engregress.linear.fit`, we build a complete thin QR least-squares solver from scratch in pure NumPy using Modified Gram–Schmidt orthogonalization and backward substitution on the upper-triangular system $\mathbf{R}\hat{\boldsymbol{\beta}} = \mathbf{Q}^{\top}\mathbf{y}$. We test it on a synthetic 12-point pressure-transducer calibration ( $x \in [0, 10]\text{ MPa}$, voltage response $y$ in $\text{mV}$, `Tier 2` synthetic verification) and cross-check against both the centered scalar formula $\hat{\beta}_1 = S_{xy}/S_{xx}$ and `lm.fit`.

# %%
def mgs_qr_ls(X_mat: np.ndarray, y_vec: np.ndarray) -> dict:
    """Thin QR least squares via Modified Gram-Schmidt and backward substitution."""
    n_obs, p_cols = X_mat.shape
    Q_mat = np.zeros((n_obs, p_cols), dtype=float)
    R_mat = np.zeros((p_cols, p_cols), dtype=float)
    V_work = X_mat.astype(float).copy()

    for j in range(p_cols):
        norm_j = float(np.linalg.norm(V_work[:, j]))
        R_mat[j, j] = norm_j
        Q_mat[:, j] = V_work[:, j] / norm_j
        for k in range(j + 1, p_cols):
            R_mat[j, k] = float(Q_mat[:, j] @ V_work[:, k])
            V_work[:, k] -= R_mat[j, k] * Q_mat[:, j]

    # Solve upper-triangular R b = Q^T y by explicit backward substitution
    rhs = Q_mat.T @ y_vec
    b_hat = np.zeros(p_cols, dtype=float)
    for j in range(p_cols - 1, -1, -1):
        tail = float(R_mat[j, j + 1 :] @ b_hat[j + 1 :]) if j + 1 < p_cols else 0.0
        b_hat[j] = (rhs[j] - tail) / R_mat[j, j]

    hat_diag = np.sum(Q_mat * Q_mat, axis=1)
    return {"coef": b_hat, "Q": Q_mat, "R": R_mat, "hat": hat_diag}


rng0 = R(0)
x_cal = np.sort(rng0.uniform(0.0, 10.0, 12))
y_cal = 2.0 + 1.5 * x_cal + 2.0 * rng0.normal(size=12)
X_cal = lm.design(x_cal)

# 1. Centered 1-D closed-form solution
x_cent = x_cal - float(np.mean(x_cal))
b1_scalar = float((x_cent @ (y_cal - float(np.mean(y_cal)))) / (x_cent @ x_cent))
b0_scalar = float(np.mean(y_cal)) - b1_scalar * float(np.mean(x_cal))
b_scalar = np.array([b0_scalar, b1_scalar])

# 2. From-scratch MGS QR + back-substitution vs engregress Householder QR
res_mgs = mgs_qr_ls(X_cal, y_cal)
res_lib = lm.fit(X_cal, y_cal, names=["intercept (mV)", "gain (mV/MPa)"])

yhat_cal = X_cal @ res_mgs["coef"]
e_cal = y_cal - yhat_cal
orth_X = float(np.max(np.abs(X_cal.T @ e_cal)))
orth_yhat = abs(float(yhat_cal @ e_cal))
pythag_gap = abs(
    float(np.sum((y_cal - np.mean(y_cal)) ** 2))
    - (float(np.sum((yhat_cal - np.mean(y_cal)) ** 2)) + float(e_cal @ e_cal))
)

assert float(np.max(np.abs(res_mgs["Q"].T @ res_mgs["Q"] - np.eye(2)))) < 1e-14, "Q columns must be orthonormal"
assert float(np.max(np.abs(res_mgs["coef"] - res_lib["coef"]))) < 1e-13, "MGS QR and lm.fit coefficients must match"
assert float(np.max(np.abs(b_scalar - res_lib["coef"]))) < 1e-13, "Centered scalar formula and lm.fit must match"
assert float(np.max(np.abs(res_mgs["hat"] - res_lib["hat"]))) < 1e-14, "Row norms of Q must match hat diagonal"
assert abs(float(np.sum(res_mgs["hat"])) - 2.0) < 1e-13, "Trace of hat matrix must equal p = 2"
assert orth_X < 1e-12 and orth_yhat < 1e-12 and pythag_gap < 1e-11, "Projection orthogonality violated"

print(f"Estimated coefficients (mV, mV/MPa): {res_mgs['coef'].round(6).tolist()}")
print(f"Max |X^T e| = {orth_X:.2e}, |yhat^T e| = {orth_yhat:.2e}, Pythagorean TSS gap = {pythag_gap:.2e}")
print(f"Sum of leverages sum(h_ii) = {float(np.sum(res_mgs['hat'])):.12f} (exact rank p = {X_cal.shape[1]})")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Squaring the condition number in $\mathbf{X}^{\top}\mathbf{X}$:** Forming `X.T @ X` compresses inner products across wide scale disparities into a single `float64` accumulator before elimination even begins. Whenever $\kappa(\mathbf{X}) \gtrsim 10^8$, $\kappa(\mathbf{X}^{\top}\mathbf{X}) = \kappa(\mathbf{X})^2 \gtrsim 10^{16} \approx 1/\varepsilon_{\mathrm{mach}}$, so normal-equation solvers can lose all remaining digits or fail Cholesky factorization on a full-rank design.
# 2. **Householder reflectors vs. Gram–Schmidt on extreme collinearity:** Modified Gram–Schmidt above is transparent for teaching, but its orthogonality drift scales as $\mathcal{O}(\kappa(\mathbf{X})\varepsilon_{\mathrm{mach}})$. `lm.solve_ls` delegates to `np.linalg.qr` (LAPACK Householder reflectors), whose backward orthogonality error $\lVert \mathbf{Q}^{\top}\mathbf{Q} - \mathbf{I}_p \rVert_2 = \mathcal{O}(\varepsilon_{\mathrm{mach}})$ is independent of $\kappa(\mathbf{X})$.
# 3. **Never invert $\mathbf{X}^{\top}\mathbf{X}$ to solve for $\hat{\boldsymbol{\beta}}$:** Computing `np.linalg.inv(X.T @ X) @ (X.T @ y)` performs roughly three times the floating-point work of a Cholesky solve and remains subject to $\kappa(\mathbf{X})^2$ amplification. Even when the parameter covariance $\hat{\sigma}^2 (\mathbf{X}^{\top}\mathbf{X})^{-1}$ is needed for standard errors, `lm.solve_ls` computes $\mathbf{R}^{-1}$ from the triangular QR factor and forms $\mathbf{R}^{-1}\mathbf{R}^{-\top}$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now execute two complementary verification studies using `engregress`:
#
# 1. **NIST StRD Longley High-Difficulty Benchmark (`Tier 1` certified numerical verification):** Sixteen annual macroeconomic observations ( $1947$ to $1962$ ) with $p = 7$ predictors (intercept, GNP deflator, GNP, unemployed, armed forces, population, and calendar year). We report **both** the unscaled condition number $\kappa(\mathbf{X})$ (which governs raw `float64` matrix arithmetic) and Belsley's column-equilibrated condition number $\kappa_{\mathrm{scaled}}(\mathbf{X})$ (which isolates structural collinearity from heterogeneous column units), and compare `lm.fit` (thin Householder QR) against `np.linalg.solve(Xl.T @ Xl, Xl.T @ y)` against NIST's 15-digit certified coefficients.
# 2. **Anscombe's Quartet (`Tier 3` classical statistical benchmark):** Four $n = 11$ datasets engineered by Anscombe (1973) to yield identical intercept, slope, $R^2$, and residual standard deviation to three significant digits while violating linear-model assumptions in four distinct ways.

# %%
lg = models.longley()
X_longley = lm.add_constant(lg["X"])
y_longley = lg["y"]
cert_coef = lg["certified"]["coef"]

fit_longley = lm.fit(X_longley, y_longley, names=lg["names"])
b_qr_lg = fit_longley["coef"]
b_ne_lg = np.linalg.solve(X_longley.T @ X_longley, X_longley.T @ y_longley)

rel_err_qr = np.abs(b_qr_lg - cert_coef) / np.abs(cert_coef)
rel_err_ne = np.abs(b_ne_lg - cert_coef) / np.abs(cert_coef)

kappa_unscaled = dg.condition_number(X_longley, scale=False)["kappa"]
kappa_scaled = dg.condition_number(X_longley, scale=True)["kappa"]
eps_mach = float(np.finfo(float).eps)

longley_rows = [
    (nm, f"{c:.8g}", f"{eq:.2e}", f"{en:.2e}", f"{en / max(eq, 1e-16):.0f}x")
    for nm, c, eq, en in zip(lg["names"], cert_coef, rel_err_qr, rel_err_ne)
]
table(
    longley_rows,
    ["Term", "NIST certified", "QR rel. error", "Normal-eq rel. error", "Error ratio"],
)
print(
    f"\nUnscaled kappa(X) = {kappa_unscaled:.3e}  ->  kappa(X)^2 = {kappa_unscaled**2:.3e} "
    f"(exceeds 1 / eps_mach = {1.0 / eps_mach:.2e})"
)
print(
    f"Belsley column-scaled kappa_scaled(X) = {kappa_scaled:.3e} "
    "(threshold 30 -> severe structural multicollinearity)"
)

assert 4.0e9 < kappa_unscaled < 6.0e9, f"Unexpected unscaled Longley kappa: {kappa_unscaled}"
assert kappa_unscaled**2 > 1.0 / eps_mach, "Unscaled kappa(X)^2 must exceed 1 / eps_mach on Longley"
assert 3.5e4 < kappa_scaled < 5.0e4, f"Unexpected Belsley scaled Longley kappa: {kappa_scaled}"
assert float(np.max(rel_err_qr)) < 1e-10, f"QR relative error too large: {np.max(rel_err_qr)}"
assert float(np.max(rel_err_ne)) > 1e-9, "Normal equations should exhibit multi-digit precision loss on Longley"
assert float(np.max(rel_err_ne)) > 500.0 * float(np.max(rel_err_qr)), "QR must beat normal equations by > 500x"

# %%
# Figure 1: (a) Orthogonal projection & vertical residuals; (b) Longley QR vs Normal-Equations precision
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

xx_cal = np.linspace(-0.3, 10.3, 200)
ax1.plot(
    xx_cal,
    res_lib["coef"][0] + res_lib["coef"][1] * xx_cal,
    color=COLORS["cobalt"],
    lw=1.7,
    label=r"Projection $\hat{\mathbf{y}} = \mathbf{X}\hat{\boldsymbol{\beta}}$",
)
for idx, (xi, yi, yhi) in enumerate(zip(x_cal, y_cal, yhat_cal)):
    ax1.plot(
        [xi, xi],
        [yhi, yi],
        color=COLORS["crimson"],
        lw=1.1,
         label=r"Residuals $e_i = y_i - \hat{y}_i$" if idx == 0 else None,
    )
ax1.scatter(x_cal, y_cal, color="#181818", s=26, zorder=4, label="Observations")
ax1.scatter(x_cal, yhat_cal, marker="s", facecolor="white", edgecolor=COLORS["cobalt"], s=20, lw=1.0, zorder=3)
ax1.set_xlabel("Applied pressure $x$ (MPa)")
ax1.set_ylabel("Sensor output $y$ (mV)")
ax1.set_xlim(-0.4, 10.5)
ax1.set_ylim(-1.2, 21.5)
ax1.legend(loc="upper left", fontsize=7.6)
panel_label(ax1, "(a)", x=0.86, y=0.16)

idx_terms = np.arange(len(lg["names"]))
short_labels = ["Const", "Defl.", "GNP", "Unemp.", "Forces", "Pop.", "Year"]
ax2.semilogy(
    idx_terms - 0.10,
    rel_err_ne,
    "s",
    color=COLORS["crimson"],
    ms=5.5,
    label=r"Normal eq. $\mathbf{X}^{\top}\mathbf{X}$",
)
ax2.semilogy(
    idx_terms + 0.10,
    rel_err_qr,
    "o",
    color=COLORS["cobalt"],
    ms=5.5,
    label="Householder QR (lm.fit)",
)
for j_idx in idx_terms:
    ax2.plot(
        [j_idx - 0.10, j_idx + 0.10],
        [rel_err_ne[j_idx], rel_err_qr[j_idx]],
        ":",
        color="#888888",
        lw=0.9,
    )
ax2.axhline(eps_mach, ls="--", color="#555555", lw=0.9, label=r"$\varepsilon_{\mathrm{mach}} = 2.2 \times 10^{-16}$")
ax2.set_xticks(idx_terms)
ax2.set_xticklabels(short_labels, rotation=28, ha="right")
ax2.set_xlabel("Longley parameter (-)")
ax2.set_ylabel("Relative error vs. NIST (-)")
ax2.set_ylim(1e-17, 1e-5)
ax2.legend(loc="lower left", fontsize=7.3)
panel_label(ax2, "(b)", x=0.86, y=0.95)

show_figure(fig, "ch00_projection_and_longley")

# %%
# Anscombe's quartet summary table and 2x2 publication visual
an = models.anscombe()
ans_fits = [lm.fit(lm.design(an[f"x{k}"]), an[f"y{k}"]) for k in range(1, 5)]
ans_rows = [
    (f"Dataset {k}", fk["coef"][0], fk["coef"][1], fk["r2"], fk["sigma"])
    for k, fk in enumerate(ans_fits, start=1)
]
table(ans_rows, ["Quartet member", "Intercept b0", "Slope b1", "R2", "Residual SD s"], fmt="%.4f")

for fk in ans_fits:
    assert abs(fk["coef"][0] - 3.00) < 0.01, "Anscombe intercepts must round to 3.00"
    assert abs(fk["coef"][1] - 0.500) < 0.002, "Anscombe slopes must round to 0.500"
    assert abs(fk["r2"] - 0.6665) < 0.001, "Anscombe R2 values must round to 0.667"

fig, axes = figure(2, 2, width=6.8, height=5.2)
descriptions = [
    "I: Homoscedastic linear scatter",
    "II: Deterministic quadratic curve",
    "III: Vertical outlier at x = 13",
    "IV: Single leverage-1 anchor at x = 19",
]
p_labels = ["(a)", "(b)", "(c)", "(d)"]
xx_ans = np.linspace(3.0, 20.0, 100)

for k_idx, (ax, fk, desc, plab) in enumerate(zip(axes.ravel(), ans_fits, descriptions, p_labels), start=1):
    xk = an[f"x{k_idx}"]
    yk = an[f"y{k_idx}"]
    ax.plot(
        xx_ans,
        fk["coef"][0] + fk["coef"][1] * xx_ans,
        color=COLORS["cobalt"],
        lw=1.6,
        label=rf"$\hat{{y}} = {fk['coef'][0]:.2f} + {fk['coef'][1]:.2f}x$",
    )
    ax.scatter(xk, yk, color=COLORS["crimson"], edgecolor="#222222", linewidths=0.5, s=34, zorder=3)
    ax.text(0.05, 0.12, desc, transform=ax.transAxes, fontsize=8.0, color="#333333")
    ax.set_xlim(2.5, 20.5)
    ax.set_ylim(2.2, 14.2)
    ax.set_xlabel(r"Predictor $x$ (-)")
    ax.set_ylabel(r"Response $y$ (-)")
    ax.legend(loc="upper left", fontsize=7.6)
    panel_label(ax, plab, x=0.88, y=0.94)

show_figure(fig, "ch00_anscombe_quartet")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Orthogonal projection in measurement space:** Black circles show the $n = 12$ noisy pressure-transducer readings, open squares mark the projected fitted values $\hat{y}_i$ along the cobalt regression line, and vertical crimson segments display the residuals $e_i = y_i - \hat{y}_i$. Because least squares minimizes $\sum_{i=1}^{12} e_i^2$ vertically (not perpendicularly to the plotted line in the 2-D $(x, y)$ plane), the 12-vector $\mathbf{e} \in \mathbb{R}^{12}$ is orthogonal in $\mathbb{R}^{12}$ to both the constant vector $\mathbf{1}$ and the pressure vector $\mathbf{x}$ ( $\lVert \mathbf{X}^{\top}\mathbf{e} \rVert_{\infty} < 10^{-12}$ ).
# - **Figure 1(b) — Floating-point conditioning on NIST Longley:** Unscaled Longley columns span $[1, 5.55 \times 10^5]$ around a narrow calendar window ( $1947$ to $1962$ ), giving $\kappa(\mathbf{X}) = 4.86 \times 10^9$ and $\kappa(\mathbf{X}^{\top}\mathbf{X}) = 2.36 \times 10^{19} > 1/\varepsilon_{\mathrm{mach}}$. Even after scaling every column to unit Euclidean length, Belsley's $\kappa_{\mathrm{scaled}}(\mathbf{X}) = 4.33 \times 10^4$ confirms severe structural collinearity among post-war macroeconomic series. Consequently, normal equations (`crimson squares`) lose 8 to 9 digits of accuracy—peaking at $4.18 \times 10^{-8}$ relative error on `population`—whereas `lm.fit`'s thin QR solver (`cobalt circles`) stays below $1.18 \times 10^{-11}$, gaining three to four orders of magnitude across every parameter.
# - **Figure 2(a)–(d) — Anscombe's quartet in a uniform $2 \times 2$ coordinate frame:** All four panels share $\hat{\beta}_0 \approx 3.00$, $\hat{\beta}_1 \approx 0.500$, $R^2 \approx 0.667$, and $\hat{\sigma} \approx 1.24$. Panel `(a)` obeys standard linear-model assumptions; panel `(b)` is a noise-free parabola where a linear model misses the functional form; panel `(c)` consists of ten collinear points tilted upward by a single vertical outlier at $x = 13$; and panel `(d)` places ten points at $x = 8$ plus a single extreme anchor at $x = 19$ ( $h_{ii} = 1.0$ ) that dictates the entire slope on its own.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Geometry governs algebra:** Least squares projects $\mathbf{y}$ orthogonally onto $\mathcal{C}(\mathbf{X})$, forcing $\mathbf{X}^{\top}\mathbf{e} = \mathbf{0}$, zero-mean residuals when an intercept is present, and the Pythagorean identity $\operatorname{TSS} = \operatorname{ESS} + \operatorname{RSS}$.
# - **Never form $\mathbf{X}^{\top}\mathbf{X}$ to solve least squares:** Thin Householder QR ( $\mathbf{X} = \mathbf{Q}\mathbf{R}$, $\mathbf{R}\hat{\boldsymbol{\beta}} = \mathbf{Q}^{\top}\mathbf{y}$ ) works directly on $\mathbf{X}$ with conditioning $\kappa(\mathbf{X})$ rather than $\kappa(\mathbf{X})^2$, and delivers leverages $h_{ii} = \sum_{k=1}^p Q_{ik}^2$ at zero extra matrix-inversion cost.
# - **Separate unit scaling from structural collinearity, and always plot:** Unscaled $\kappa(\mathbf{X})$ diagnoses numerical sensitivity in raw arithmetic, Belsley's scaled $\kappa_{\mathrm{scaled}}(\mathbf{X})$ diagnoses structural multicollinearity, and scatter/residual plots expose curvature, outliers, and leverage-1 anchors invisible to $R^2$.
#
# ### Self-Check Questions
#
# 1. **Question:** Why are the vertical line segments in Figure 1(a) drawn parallel to the $y$ axis rather than perpendicular to the fitted line, given that least squares is an "orthogonal projection"?
#
#    **Answer:** The orthogonality holds in the $n$ dimensional observation space $\mathbb{R}^n$, where $\hat{\mathbf{y}} = \mathbf{X}\hat{\boldsymbol{\beta}}$ and $\mathbf{e} = \mathbf{y} - \hat{\mathbf{y}}$ satisfy $\hat{\mathbf{y}}^{\top}\mathbf{e} = 0$, assuming predictor values $\mathbf{X}$ are known without error and noise acts vertically on $\mathbf{y}$. Minimizing perpendicular distances in the 2-D $(x, y)$ plane is total least squares (orthogonal distance regression), covered when both $x$ and $y$ carry measurement noise.
#
# 2. **Question:** If a regression model omits the intercept column ( $\mathbf{1} \notin \mathcal{C}(\mathbf{X})$ ), do the residuals still sum to zero?
#
#    **Answer:** Not in general. Orthogonality guarantees $\mathbf{X}^{\top}\mathbf{e} = \mathbf{0}$ only for vectors inside $\mathcal{C}(\mathbf{X})$; without $\mathbf{1} \in \mathcal{C}(\mathbf{X})$, $\mathbf{1}^{\top}\mathbf{e} = \sum_{i=1}^n e_i$ need not vanish, and uncentered sums of squares $\lVert \mathbf{y} \rVert_2^2 = \lVert \hat{\mathbf{y}} \rVert_2^2 + \lVert \mathbf{e} \rVert_2^2$ replace centered $\operatorname{TSS}$.
#
# 3. **Question:** Why did we report *both* `scale=False` and `scale=True` condition numbers on the Longley design matrix?
#
#    **Answer:** `np.linalg.solve(X.T @ X, X.T @ y)` operates on the unscaled floating-point entries of $\mathbf{X}$, so its digit loss is governed by unscaled $\kappa(\mathbf{X})^2 \approx 2.36 \times 10^{19}$. Column equilibration (`scale=True`, $\kappa_{\mathrm{scaled}} \approx 4.33 \times 10^4$ ) removes unit-mismatch inflation to reveal how much near-linear dependence remains even after optimal column rescaling.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Orthogonal projection properties of the hat matrix:** For the 12-point pressure calibration dataset (`rng = R(0)`), construct the $12 \times 12$ hat matrix $\mathbf{H} = \mathbf{Q}\mathbf{Q}^{\top}$ from the thin QR factor of $\mathbf{X} = [\mathbf{1}, \mathbf{x}]$. Verify numerically to `< 1e-13` that $\mathbf{H}^{\top} = \mathbf{H}$, $\mathbf{H}^2 = \mathbf{H}$, $\operatorname{tr}(\mathbf{H}) = 2$, $(\mathbf{I} - \mathbf{H})\mathbf{H} = \mathbf{0}$, $\mathbf{H}\mathbf{y} = \hat{\mathbf{y}}$, $(\mathbf{I} - \mathbf{H})\mathbf{y} = \mathbf{e}$, and confirm that the eigenvalues of $\mathbf{H}$ consist of two ones and ten zeros.
# 2. **Origin-shift ill-conditioning on NIST Norris:** Load `models.norris()` and fit $y$ against shifted predictor $x_{\Delta} = x + \Delta$ for $\Delta \in \{0, 10^4, 10^6, 10^8\}$ using both `lm.fit` (QR) and `np.linalg.solve(X.T @ X, X.T @ y)`. Tabulate unscaled $\kappa(\mathbf{X}_{\Delta})$, relative slope error against NIST's certified slope $1.00211681802045$, and explain why the true slope is shift-invariant while normal equations degrade by nearly ten orders of magnitude.
# 3. **Centered vs. one-pass simple regression from scratch:** Write a pure-NumPy function implementing centered simple linear regression ( $\hat{\beta}_1 = S_{xy}/S_{xx}$, $\hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}$, $\hat{\sigma} = \sqrt{\operatorname{RSS}/(n - 2)}$, and $R^2$ ) and verify all four NIST Norris certified quantities to relative error `< 1e-12`. Then contrast centered $S_{xx} = \sum (x_i - \bar{x})^2$ against the textbook one-pass formula $\sum x_i^2 - n\bar{x}^2$ under the shift $\Delta = 10^8$.
#
# [Worked Solutions](../solutions/00_solutions.ipynb)
