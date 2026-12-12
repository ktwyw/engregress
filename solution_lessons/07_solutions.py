# %% [markdown]
# # Solutions · 07 — Multicollinearity: Geometry, Diagnostics, and Subspace Stabilization
#
# Worked quantitative solutions to the exercises in [Chapter 07](../notebooks/07_multicollinearity.ipynb). Attempt each problem independently before consulting the derivations and verification code below.

# %%
from engregress import diagnostics as dg
from engregress import linear as lm
from engregress import models

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** For $x$ equally spaced on $[1, 5]$ ( $n = 60$ ), construct the cubic polynomial design $[1, x, x^2, x^3]$ and compare its VIFs and scaled condition number against the centered cubic design $[1, x - \bar{x}, (x - \bar{x})^2, (x - \bar{x})^3]$. Repeat centering on the four Hald cement ingredients, verify identical fitted values $\hat{\mathbf{y}}$ in both experiments, and explain algebraically why centering cures polynomial VIFs yet leaves Hald's VIFs completely unchanged.

# %%
x_poly = np.linspace(1.0, 5.0, 60)
y_poly_demo = 2.0 + 1.5 * x_poly - 0.4 * (x_poly**2) + 0.05 * (x_poly**3)
X_raw_poly = lm.design(x_poly, x_poly**2, x_poly**3)
xc = x_poly - x_poly.mean()
X_cen_poly = lm.design(xc, xc**2, xc**3)

vif_poly_raw = dg.vif(X_raw_poly)[1:]
vif_poly_cen = dg.vif(X_cen_poly)[1:]
kap_poly_raw = dg.condition_number(X_raw_poly)["kappa"]
kap_poly_cen = dg.condition_number(X_cen_poly)["kappa"]
fit_diff_poly = float(np.max(np.abs(lm.fit(X_raw_poly, y_poly_demo)["fitted"] - lm.fit(X_cen_poly, y_poly_demo)["fitted"])))

hd = models.hald()
Xh_raw = lm.add_constant(hd["X"])
Xh_cen = lm.add_constant(hd["X"] - hd["X"].mean(axis=0))
vif_hald_raw = dg.vif(Xh_raw)[1:]
vif_hald_cen = dg.vif(Xh_cen)[1:]
kap_hald_raw = dg.condition_number(Xh_raw)["kappa"]
kap_hald_cen = dg.condition_number(Xh_cen)["kappa"]
fit_diff_hald = float(np.max(np.abs(lm.fit(Xh_raw, hd["y"])["fitted"] - lm.fit(Xh_cen, hd["y"])["fitted"])))

rows_ex1 = [
    ("Cubic polynomial (raw x in [1, 5])", *vif_poly_raw, np.nan, kap_poly_raw),
    ("Cubic polynomial (centered x - 3)", *vif_poly_cen, np.nan, kap_poly_cen),
    ("Hald cement (raw wt%)", *vif_hald_raw, kap_hald_raw),
    ("Hald cement (centered wt%)", *vif_hald_cen, kap_hald_cen),
]
table(rows_ex1, ["Design matrix", "VIF 1", "VIF 2", "VIF 3", "VIF 4", "Scaled kappa"], fmt="%.2f")
print(f"\nMax |fitted diff| after centering: cubic = {fit_diff_poly:.2e}, Hald = {fit_diff_hald:.2e}")

assert float(np.max(vif_poly_raw)) > 2000.0 and float(np.max(vif_poly_cen)) < 10.0, (
    "Centering must collapse cubic polynomial VIFs from > 2000 to < 10"
)
assert float(np.max(np.abs(vif_hald_raw - vif_hald_cen))) < 1e-10, "Hald slope VIFs must be strictly invariant to centering"
assert fit_diff_poly < 1e-12 and fit_diff_hald < 1e-12, "Centering preserves column space and fitted values identically"

# %% [markdown]
# **Interpretation:** Why does centering slash the quadratic term's VIF from $2603.75$ to $1.00$ on $[1, 5]$ while leaving Hald's VIFs (`[38.50, 254.42, 46.87, 282.51]`) unchanged to machine precision, even though `Scaled kappa` on Hald drops from $249.58$ to $37.11$?
#
# - **Nonlinear reparameterization of polynomial columns:** Expanding $(x - \bar{x})^2 = x^2 - 2\bar{x}x + \bar{x}^2$ and $(x - \bar{x})^3 = x^3 - 3\bar{x}x^2 + 3\bar{x}^2 x - \bar{x}^3$ mixes lower-degree slopes into higher-degree columns via a non-diagonal upper-triangular basis transformation. On a strictly positive interval $[1, 5]$ symmetric about $\bar{x} = 3$, raw $x^2$ is nearly linear in $x$ ( $R^2 > 0.9996$ ), whereas $(x - 3)^2$ is an *even* function orthogonal to the *odd* powers $(x - 3)$ and $(x - 3)^3$, driving $\mathrm{VIF}_2 \to 1.00$ identically.
# - **Translation invariance of linear correlation:** On Hald cement, centering merely shifts each column by a constant ( $\mathbf{x}_j \mapsto \mathbf{x}_j - \bar{x}_j \mathbf{1}$ ), leaving the correlation matrix $\mathbf{R}$ — and therefore every $\mathrm{VIF}_j = (\mathbf{R}^{-1})_{jj}$ — strictly invariant. Belsley's `Scaled kappa` drops partway from $249.58$ to $37.11$ only because centering orthogonalizes the four slopes against the *intercept* column $\mathbf{1}$ ( $\hat{\beta}_0$'s SE drops from $70.07$ to $0.678\text{ cal/g}$ ), while $\kappa = 37.11 > 30$ continues to flag the structural clinker sum constraint $\sum_j (x_{ij} - \bar{x}_j) \approx 0$.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Compare the fitted values and mean-response standard errors `se_mean` of the full four-clinker Hald model (`const, x1, x2, x3, x4`) against the two-clinker model (`const, x1, x2`) across all $13$ observed mixes ( $\sum_j x_j \in [95, 99]\text{ wt\%}$ ), and then evaluate both models at an off-simplex query $(x_1, x_2, x_3, x_4) = (20, 70, 20, 0)\text{ wt\%}$ ( $\sum_j x_j = 110\text{ wt\%}$ ). Explain the contrasting behavior of `se_mean`.

# %%
r4 = lm.fit(Xh_raw, hd["y"], hd["names"])
r2 = lm.fit(Xh_raw[:, :3], hd["y"], hd["names"][:3])

p4_in = lm.predict(r4, Xh_raw)
p2_in = lm.predict(r2, Xh_raw[:, :3])

x_off = np.array([[1.0, 20.0, 70.0, 20.0, 0.0]])
p4_off = lm.predict(r4, x_off)
p2_off = lm.predict(r2, x_off[:, :3])

rows_ex2 = [
    ("In-sample mean across 13 mixes (sum 95-99%)", float(p4_in["mean"].mean()), float(p4_in["se_mean"].mean()), float(p2_in["mean"].mean()), float(p2_in["se_mean"].mean())),
    ("In-sample max discrepancy across 13 mixes", float(np.max(np.abs(p4_in["mean"] - p2_in["mean"]))), float(np.max(p4_in["se_mean"])), 0.0, float(np.max(p2_in["se_mean"]))),
    ("Off-simplex query (20, 70, 20, 0; sum 110%)", float(p4_off["mean"][0]), float(p4_off["se_mean"][0]), float(p2_off["mean"][0]), float(p2_off["se_mean"][0])),
]
table(rows_ex2, ["Evaluation regime", "4-var mean", "4-var SE(mean)", "2-var mean", "2-var SE(mean)"], fmt="%.3f")

assert float(np.max(np.abs(p4_in["mean"] - p2_in["mean"]))) < 2.0, "In-simplex predictions should agree within < 2 cal/g"
assert float(p4_off["se_mean"][0]) > 5.0 * float(p4_in["se_mean"].mean()), "Off-simplex 4-var SE must blow up (> 5x)"
assert float(p4_off["se_mean"][0]) > 5.0 * float(p2_off["se_mean"][0]), "Off-simplex 4-var SE must far exceed 2-var SE"

# %% [markdown]
# **Interpretation:** Across the $13$ observed Portland cement mixes (all sitting on the $\sum_j x_j \approx 97.4\text{ wt\%}$ hyperplane), the four-clinker and two-clinker models agree within a maximum discrepancy of $1.64\text{ cal/g}$ (out of $\approx 95\text{ cal/g}$ ) with comparable mean-response standard errors ( $1.489$ vs. $1.124\text{ cal/g}$ ).
#
# At the unphysical query $(20, 70, 20, 0)\text{ wt\%}$ where the ingredients sum to $110\text{ wt\%}$ ( $12.6\text{ wt\%}$ off the training simplex along the ill-determined eigenvector $\mathbf{w}_{\mathrm{phys}}$ ), the four-clinker model's `se_mean` jumps almost seven-fold to $10.305\text{ cal/g}$ because $(\mathbf{z}_{\ast}^{\top}\mathbf{v}_1)^2 / \lambda_1$ is directly excited. Meanwhile, the reduced two-clinker model (`const, x1, x2`) inspects only $x_1 = 20$ and $x_2 = 70$ (both inside their marginal training ranges $[1, 21]$ and $[26, 71]$ ), remains blind to the fact that $x_3 = 20$ violates mass conservation ( $x_1 + x_2 + x_3 = 110 > 100\text{ wt\%}$ ), and reports a deceptively tight standard error of $1.800\text{ cal/g}$. Dropping collinear variables stabilizes inference *on the training manifold*, but it implicitly assumes that future queries continue to obey the omitted conservation law.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a pure-NumPy function `belsley_diagnostics(X)` using `np.linalg.svd` on unit-length-scaled columns $\tilde{\mathbf{X}}$ that returns `kappa`, the condition indices $\eta_k = \sigma_{\max} / \sigma_k$, and the $p \times p$ variance-decomposition proportion matrix $\Pi_{kj}$ showing which columns share the smallest singular value. Verify `kappa` to $< 10^{-11}$ against `dg.condition_number(X)` on both Hald cement (`249.5783`) and NIST StRD Longley (`43275.0436`).

# %%
def belsley_diagnostics(X_mat: np.ndarray) -> dict:
    """Belsley, Kuh, and Welsch (1980) scaled condition indices and variance-decomposition proportions."""
    norms = np.linalg.norm(X_mat, axis=0)
    X_scaled = X_mat / norms[None, :]
    _, s_vals, Vt = np.linalg.svd(X_scaled, full_matrices=False)
    V_mat = Vt.T
    cond_indices = s_vals[0] / s_vals
    # Phi_{jk} = v_{jk}^2 / s_k^2; Pi_{kj} = Phi_{jk} / sum_m Phi_{jm}
    phi = (V_mat**2) / (s_vals[None, :] ** 2)
    pi_matrix = (phi / phi.sum(axis=1, keepdims=True)).T
    return {"kappa": float(cond_indices[-1]), "cond_indices": cond_indices, "vdp": pi_matrix}


lg = models.longley()
X_longley = lm.add_constant(lg["X"])

bel_hald = belsley_diagnostics(Xh_raw)
bel_longley = belsley_diagnostics(X_longley)

err_k_hald = abs(bel_hald["kappa"] - dg.condition_number(Xh_raw)["kappa"])
err_k_long = abs(bel_longley["kappa"] - dg.condition_number(X_longley)["kappa"])

print(f"Hald    scaled kappa = {bel_hald['kappa']:.4f} (diff vs dg.condition_number = {err_k_hald:.2e})")
print(f"Longley scaled kappa = {bel_longley['kappa']:.4f} (diff vs dg.condition_number = {err_k_long:.2e})\n")

print("Hald variance-decomposition proportions Pi_{kj} on the bottom two singular modes:")
vdp_rows = [
    (f"eta_{k_i + 1} = {bel_hald['cond_indices'][k_i]:.1f}", *bel_hald["vdp"][k_i])
    for k_i in (3, 4)
]
table(vdp_rows, ["Mode (cond. index)", *hd["names"]], fmt="%.4f")

assert err_k_hald < 1e-11 and err_k_long < 1e-9, f"Condition number mismatch: {err_k_hald}, {err_k_long}"
assert np.all(bel_hald["vdp"][-1] > 0.92), "All 5 Hald columns (const + 4 clinkers) have > 92% variance in the smallest SVD mode"

# %%
# Publication figure: (a) Polynomial vs Hald VIF before/after centering; (b) Hald in-sample vs off-simplex prediction SE
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.9)

groups = ["Cubic\n(raw)", "Cubic\n(centered)", "Hald\n(raw)", "Hald\n(centered)"]
max_vifs = [float(np.max(vif_poly_raw)), float(np.max(vif_poly_cen)), float(np.max(vif_hald_raw)), float(np.max(vif_hald_cen))]
kappas = [kap_poly_raw, kap_poly_cen, kap_hald_raw, kap_hald_cen]
gx = np.arange(len(groups))

ax1.axhline(10.0, ls=":", color="#555555", lw=1.0, label="Threshold = 10")
ax1.bar(gx - 0.17, max_vifs, width=0.32, color=COLORS["crimson"], edgecolor="#222222", linewidth=0.5, label="Max slope VIF")
ax1.bar(gx + 0.17, kappas, width=0.32, color=COLORS["cobalt"], edgecolor="#222222", linewidth=0.5, label=r"Scaled $\kappa(\tilde{\mathbf{X}})$")
ax1.set_yscale("log")
ax1.set_xticks(gx)
ax1.set_xticklabels(groups, fontsize=8.2)
ax1.set_ylabel("Collinearity metric (log scale)")
ax1.set_ylim(0.8, 12500.0)
ax1.legend(loc="upper right", fontsize=7.5)
panel_label(ax1, "(a)", x=0.04, y=0.95)

mix_idx = np.arange(1, 15)
se4_all = np.r_[p4_in["se_mean"], p4_off["se_mean"]]
se2_all = np.r_[p2_in["se_mean"], p2_off["se_mean"]]

ax2.axvline(13.5, ls="--", color="#555555", lw=1.0)
ax2.plot(mix_idx[:13], se4_all[:13], "o-", color=COLORS["crimson"], lw=1.5, ms=4.5, label="4-clinker model")
ax2.plot(mix_idx[:13], se2_all[:13], "s--", color=COLORS["cobalt"], lw=1.5, ms=4.3, label="2-clinker model")
ax2.plot([14], se4_all[13:], "o", color=COLORS["crimson"], ms=6.5)
ax2.plot([14], se2_all[13:], "s", color=COLORS["cobalt"], ms=6.0)
ax2.annotate("Off-simplex\n(sum 110%)", xy=(14, se4_all[13]), xytext=(9.3, 8.8), arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "#333333"}, fontsize=7.6)
ax2.set_xlabel("Observed mixes 1–13 and query 14 (-)")
ax2.set_ylabel("Mean-response SE (cal/g)")
ax2.set_xlim(0.4, 14.8)
ax2.set_ylim(0.0, 11.6)
ax2.legend(loc="upper left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.04, y=0.72)

show_figure(fig, "sol07_centering_and_hald_extrapolation")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:**
#
# - `belsley_diagnostics` reproduces `dg.condition_number` to machine precision on both Hald (`249.5783`) and NIST Longley (`43275.0436`). Look at the Belsley variance-decomposition row for $\eta_5 = 249.6$: **every single column** — `const` ( $99.99\%$ ) and all four clinker oxides ( $93.2\%$ to $99.7\%$ ) — has over $93\%$ of its sampling variance concentrated in that single smallest singular mode, directly indicting the five-term affine dependency $x_1 + x_2 + x_3 + x_4 - 97.4 \cdot 1 \approx 0$.
# - Figure 1(a) summarizes Exercise 1 visually (both max VIF and $\kappa$ collapse on centered polynomials, whereas Hald's max VIF stays pinned at $282.5$ ), while Figure 1(b) illustrates Exercise 2's sharp boundary between safe in-manifold prediction (mixes `1–13`) and off-simplex extrapolation (query `14`).
