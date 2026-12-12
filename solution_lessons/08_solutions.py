# %% [markdown]
# # Solutions · 08 — Transformations, Polynomials, and Regression Splines
#
# Worked quantitative solutions to the exercises in [Chapter 08](../notebooks/08_transformations_polynomials_and_splines.ipynb). Attempt each problem independently before consulting the derivations and verification code below.

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import selection as sel
from engregress import transforms as tr

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** In `concrete.csv`, specimens are tested at only five discrete curing ages (`{3, 7, 28, 56, 90}` days). Controlling for centered `w/c`, `superplasticizer`, centered `cement`, and `20 mm` aggregate on $\ln(\text{strength})$, compare four age specifications across $1$ to $365$ days: (a) linear $\ln(\text{age})$; (b) a 3-knot raw-age natural spline (`knots=[7, 28, 56]`, `boundary=(3, 90)`); (c) a 2-knot raw-age natural spline (`knots=[14, 56]`, `boundary=(3, 90)`); and (d) a parsimonious 1-knot natural spline in $\ln(\text{age})$ (`knots=[np.log(28)]`, `boundary=(np.log(3), np.log(90))`). Compare `LOOCV RMSE`, test curing monotonicity on $[3, 90]$ and $[1, 365]$, and explain why placing $3$ interior knots on $5$ discrete design levels causes unphysical oscillation.

# %%
cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
clean = cc[(cc.strength_MPa < 1000.0) & (cc.water_cement > 0.0)].reset_index(drop=True)
y_log = np.log(clean.strength_MPa.to_numpy(float))
age = clean.age_days.to_numpy(float)
unique_ages = sorted(float(v) for v in np.unique(age))
print("Distinct curing ages in concrete.csv (days):", unique_ages)

wcc = clean.water_cement.to_numpy(float) - 0.50
other_covs = np.column_stack(
    [
        wcc,
        clean.superplasticizer.to_numpy(float),
        clean.cement_kg_m3.to_numpy(float) - 360.0,
        (clean.aggregate_mm == 20).to_numpy(float),
    ]
)

age_in = np.linspace(3.0, 90.0, 300)
age_ext = np.linspace(1.0, 365.0, 400)

age_models = [
    ("Linear ln(age)", lambda a: np.log(a)[:, None]),
    ("3-knot spline in age [7, 28, 56]", lambda a: tr.natural_spline(a, [7.0, 28.0, 56.0], boundary=(3.0, 90.0))),
    ("2-knot spline in age [14, 56]", lambda a: tr.natural_spline(a, [14.0, 56.0], boundary=(3.0, 90.0))),
    (
        "1-knot spline in ln(age) [ln 28]",
        lambda a: tr.natural_spline(np.log(a), [math.log(28.0)], boundary=(math.log(3.0), math.log(90.0))),
    ),
]

ex1_rows = []
curves_ext = {}
for label, basis_fn in age_models:
    B_tr = basis_fn(age)
    k_b = B_tr.shape[1]
    X_m = lm.design(B_tr, other_covs)
    r_m = lm.fit(X_m, y_log)
    loo_m = sel.loocv(X_m, y_log)["rmse"]

    c_in = r_m["coef"][0] + basis_fn(age_in) @ r_m["coef"][1 : 1 + k_b]
    c_ext = r_m["coef"][0] + basis_fn(age_ext) @ r_m["coef"][1 : 1 + k_b]
    curves_ext[label] = np.exp(c_ext)

    min_diff_in = float(np.min(np.diff(c_in)))
    min_diff_ext = float(np.min(np.diff(c_ext)))
    ex1_rows.append((label, X_m.shape[1], loo_m, min_diff_in, float(np.exp(c_ext[-1]))))

print()
table(
    ex1_rows,
    ["Curing specification", "Params p", "LOOCV RMSE (ln MPa)", "Min step on [3, 90]", "Pred. 365 d (MPa)"],
    fmt="%.5f",
)

assert len(unique_ages) == 5, "Expected exactly 5 discrete curing ages in concrete.csv"
assert ex1_rows[1][3] < 0.0, "Over-parameterized 3-knot raw-age spline dips unphysically on [3, 90] days"
assert ex1_rows[2][3] > 0.0 and ex1_rows[3][3] > 0.0 and ex1_rows[0][3] > 0.0, (
    "Linear ln(age), 2-knot raw-age spline, and 1-knot ln(age) spline must be strictly monotone increasing"
)
assert ex1_rows[3][2] < ex1_rows[0][2], "1-knot spline in ln(age) improves LOOCV over purely linear ln(age)"
assert 60.0 < ex1_rows[3][4] < 100.0 and ex1_rows[2][4] > 180.0, (
    "1-knot ln(age) spline extrapolates realistically (~76 MPa at 365 d) whereas linear-in-age spline explodes (> 180 MPa)"
)

# %% [markdown]
# **Interpretation:** This four-way comparison exposes two fundamental spline design rules:
#
# 1. **Why 3 interior knots on 5 discrete ages oscillate unphysically:** A natural cubic spline with $K = 3$ interior knots `[7, 28, 56]` plus an intercept contributes $K + 2 = 5$ age parameters on a design that contains **only $5$ distinct curing ages** (`{3, 7, 28, 56, 90}`). Just like fitting a degree-4 polynomial through $5$ levels, the spline saturates all $5$ adjusted age-group means; to accommodate steep early hydration between $3$ and $28$ days alongside slower gain from $56$ to $90$ days, the cubic polynomial overshoots between $56$ and $90$ days (`Min step on [3, 90] = -0.00150 < 0`), predicting an unphysical loss of concrete strength after $\approx 75$ days and declining strength out to $365$ days ( $86.4\text{ MPa}$ down from its peak).
# 2. **Domain transformation beats raw-time linear tails:** Reducing raw-age knots to `knots=[14, 56]` ( $4$ age df across $5$ levels) restores strict monotonicity (`Min step > 0`), yet because a natural spline in raw `age` extrapolates *linearly in days* past $90\text{ d}$, $\exp(\hat{y})$ explodes exponentially to $223.0\text{ MPa}$ at $365\text{ d}$. By contrast, placing a single interior knot at $\ln(28)$ inside $\ln(\text{age})$ (`7` total params) improves `LOOCV RMSE` from $0.09138$ to $0.08269$, remains strictly monotone across $[1, 365]\text{ d}$, and extrapolates linearly in $\ln(\text{age})$ to a physically realistic $76.1\text{ MPa}$ at one year.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** For $n = 200$ sorted uniform points on $[0, 1]$ and interior knots `[0.25, 0.50, 0.75]`, construct `[1, tr.truncated_power(x, knots, 3)]` and `tr.bspline(x, knots, 3, boundary=(0, 1))`. Prove computationally that both $200 \times 7$ matrices span the identical 7-dimensional function space by regressing every column of each basis onto the other, and compare their singular-value condition numbers.

# %%
x_u = np.sort(R(0).uniform(0.0, 1.0, 200))
knots_q = [0.25, 0.50, 0.75]
B_tp = lm.add_constant(tr.truncated_power(x_u, knots_q, degree=3))
B_bs = tr.bspline(x_u, knots_q, degree=3, boundary=(0.0, 1.0))

max_rss_tp_on_bs = max(lm.fit(B_bs, B_tp[:, j])["rss"] for j in range(B_tp.shape[1]))
max_rss_bs_on_tp = max(lm.fit(B_tp, B_bs[:, j])["rss"] for j in range(B_bs.shape[1]))
cond_tp = float(np.linalg.cond(B_tp))
cond_bs = float(np.linalg.cond(B_bs))

rows_ex2 = [
    ("Intercept + cubic truncated powers", B_tp.shape[1], max_rss_tp_on_bs, cond_tp),
    ("Cubic B-spline basis (Cox-de Boor)", B_bs.shape[1], max_rss_bs_on_tp, cond_bs),
]
table(rows_ex2, ["Spline basis on [0, 1]", "Columns", "Max projection RSS onto peer", "2-norm cond(B)"], fmt="%.3e")

assert B_tp.shape == (200, 7) and B_bs.shape == (200, 7), "Both bases must have shape (200, 7)"
assert max_rss_tp_on_bs < 1e-24 and max_rss_bs_on_tp < 1e-24, "Both bases must span the exact same 7-D cubic spline space"
assert cond_bs < 10.0 and cond_tp > 500.0 * cond_bs, "B-spline conditioning must improve upon truncated powers by > 500x"

# %% [markdown]
# **Interpretation:** Every column of `B_tp` lies in $\operatorname{col}(\mathbf{B}_{\mathrm{bs}})$ with residual sum of squares $< 2 \times 10^{-29}$, and every column of `B_bs` lies in $\operatorname{col}(\mathbf{B}_{\mathrm{tp}})$ with residual sum of squares $< 2 \times 10^{-26}$, confirming identical $7$ dimensional cubic spline spans. Yet their numerical conditioning differs by almost three orders of magnitude ( $\operatorname{cond}_2(\mathbf{B}_{\mathrm{tp}}) = 3.70 \times 10^3$ vs. $\operatorname{cond}_2(\mathbf{B}_{\mathrm{bs}}) = 5.21$ ): truncated powers $(x - \xi_k)_+^3$ remain unboundedly active and nearly parallel as $x \to 1$, whereas each cubic B-spline $B_{j, 3}(x)$ is non-negative and supported on at most four adjacent knot spans.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a self-contained pure-NumPy function `cox_de_boor_cubic(x, knots, lo=0.0, hi=1.0)` implementing the degree $0$ to degree $3$ Cox–de Boor triangular recurrence (including right-endpoint closure at `x == hi` and partition of unity $\sum_j B_{j,3}(x) = 1$ ). Verify machine-precision agreement ( $< 10^{-14}$ ) against `tr.bspline(x, knots, degree=3, boundary=(lo, hi))` for four interior knots `[0.2, 0.4, 0.6, 0.8]` on a 101-point grid over $[0, 1]$.

# %%
def cox_de_boor_cubic(x_pts: np.ndarray, knots_int, lo: float = 0.0, hi: float = 1.0, degree: int = 3) -> np.ndarray:
    """Pure-NumPy Cox-de Boor B-spline basis with clamped boundary knots."""
    x_arr = np.asarray(x_pts, float)
    t_aug = np.r_[[lo] * (degree + 1), np.sort(np.asarray(knots_int, float)), [hi] * (degree + 1)]
    n_basis = len(t_aug) - degree - 1

    B_cur = np.zeros((len(x_arr), len(t_aug) - 1))
    for idx in range(len(t_aug) - 1):
        if t_aug[idx] < t_aug[idx + 1]:
            B_cur[:, idx] = ((x_arr >= t_aug[idx]) & (x_arr < t_aug[idx + 1])).astype(float)
    first_active = int(np.flatnonzero(t_aug[1:] > lo)[0])
    last_active = int(np.flatnonzero(t_aug[:-1] < hi)[-1])
    B_cur[x_arr < lo, first_active] = 1.0
    B_cur[x_arr >= hi, last_active] = 1.0

    for deg_cur in range(1, degree + 1):
        B_next = np.zeros((len(x_arr), len(t_aug) - deg_cur - 1))
        for idx in range(len(t_aug) - deg_cur - 1):
            denom_l = t_aug[idx + deg_cur] - t_aug[idx]
            denom_r = t_aug[idx + deg_cur + 1] - t_aug[idx + 1]
            term_l = ((x_arr - t_aug[idx]) / denom_l) * B_cur[:, idx] if denom_l > 0.0 else 0.0
            term_r = ((t_aug[idx + deg_cur + 1] - x_arr) / denom_r) * B_cur[:, idx + 1] if denom_r > 0.0 else 0.0
            B_next[:, idx] = term_l + term_r
        B_cur = B_next
    return B_cur[:, :n_basis]


x_101 = np.linspace(0.0, 1.0, 101)
knots_4 = [0.2, 0.4, 0.6, 0.8]
B_mine = cox_de_boor_cubic(x_101, knots_4)
B_lib = tr.bspline(x_101, knots_4, degree=3, boundary=(0.0, 1.0))

max_diff_bs = float(np.max(np.abs(B_mine - B_lib)))
max_unity_err = float(np.max(np.abs(B_mine.sum(axis=1) - 1.0)))

print(f"B-spline shape: {B_mine.shape}; max |manual - tr.bspline| = {max_diff_bs:.3e}")
print(f"Partition-of-unity check max |sum_j B_j(x) - 1| = {max_unity_err:.3e}")

assert max_diff_bs < 1e-14, f"Cox-de Boor mismatch: {max_diff_bs}"
assert max_unity_err < 1e-14, f"Partition of unity violated: {max_unity_err}"

# %%
# Publication figure: (a) Concrete curing curve specifications on 1..180 days; (b) Cox-de Boor cubic B-spline basis
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

mask_180 = age_ext <= 180.0
age_180 = age_ext[mask_180]
# Adjust observed strengths to the reference mix (w/c=0.5, SP=0, cement=360, 10mm) using the 1-knot ln(age) fit
B_ref_age = tr.natural_spline(np.log(age), [math.log(28.0)], boundary=(math.log(3.0), math.log(90.0)))
r_ref_age = lm.fit(lm.design(B_ref_age, other_covs), y_log)
y_obs_ref_mpa = np.exp(y_log - other_covs @ r_ref_age["coef"][3:])

ax1.axvspan(3.0, 90.0, color=COLORS["ice"], alpha=0.85, label="Observed span [3, 90] d")
ax1.scatter(age, y_obs_ref_mpa, s=11, color="#777777", alpha=0.35, edgecolors="none")
ax1.plot(age_180, curves_ext["Linear ln(age)"][mask_180], "--", color=COLORS["cerulean"], lw=1.5, label="Linear ln(age)")
ax1.plot(age_180, curves_ext["3-knot spline in age [7, 28, 56]"][mask_180], "-.", color=COLORS["coral"], lw=1.5, label="3-knot age (dips)")
ax1.plot(age_180, curves_ext["2-knot spline in age [14, 56]"][mask_180], ":", color=COLORS["indigo"], lw=1.6, label="2-knot age (linear tail)")
ax1.plot(age_180, curves_ext["1-knot spline in ln(age) [ln 28]"][mask_180], "-", color=COLORS["crimson"], lw=1.8, label="1-knot ln(age)")
ax1.set_xlabel("Curing age (d)")
ax1.set_ylabel("Reference-mix strength (MPa)")
ax1.set_xlim(0.0, 182.0)
ax1.set_ylim(14.0, 118.0)
ax1.legend(loc="upper left", fontsize=7.0)
panel_label(ax1, "(a)", x=0.88, y=0.95)

cols_8 = palette(B_mine.shape[1])
for j_col in range(B_mine.shape[1]):
    ax2.plot(x_101, B_mine[:, j_col], lw=1.5, color=cols_8[j_col], label=f"$B_{{{j_col + 1},3}}$")
for kn_val in knots_4:
    ax2.axvline(kn_val, ls=":", color="#666666", lw=0.9)
ax2.set_xlabel("Domain coordinate $x$ (-)")
ax2.set_ylabel("Basis value $B_{j,3}(x)$ (-)")
ax2.set_xlim(-0.02, 1.02)
ax2.set_ylim(-0.03, 1.08)
ax2.legend(loc="upper center", ncol=4, fontsize=7.0)
panel_label(ax2, "(b)", x=0.04, y=0.80)

show_figure(fig, "sol08_curing_splines_and_bspline_basis")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:**
#
# - Figure 1(a) makes the discrete-age spline lesson visually transparent: on the $5$ tested ages (`3, 7, 28, 56, 90 d`), the over-parameterized 3-knot raw-age spline (dash-dot coral) bends downward near $75\text{ d}$ and continues losing strength beyond $90\text{ d}$; the 2-knot raw-age spline (dotted indigo) stays monotone but shoots upward along a constant $\mathrm{MPa/day}$ tangent past $90\text{ d}$; and the 1-knot spline in $\ln(\text{age})$ (solid crimson) captures early-age curvature while preserving monotone logarithmic deceleration out to $180$ and $365\text{ d}$.
# - Figure 1(b) displays the eight compactly supported cubic B-spline bell functions $B_{1,3}(x), \dots, B_{8,3}(x)$ generated by `cox_de_boor_cubic` on `[0.2, 0.4, 0.6, 0.8]`, illustrating why $\mathbf{B}^{\top}\mathbf{B}$ is well-conditioned ( $\operatorname{cond}_2 \approx 5$ ) while summing to $1$ everywhere on $[0, 1]$.
