# %% [markdown]
# # Solutions · 02 — Multiple Linear Regression: Partial Effects, Categories, and Interactions
#
# Worked quantitative solutions to the exercises in [Chapter 02](../notebooks/02_multiple_regression.ipynb). Attempt each problem independently before consulting the derivations, verification code, and figures below.

# %%
from engregress import datasets
from engregress import linear as lm

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** On the 411-row cleaned `concrete.csv` dataset, fit strength on $(w/c - 0.50)$ plus treatment-coded age dummies ( $p = 6$ parameters) and compare it against strength on $(w/c - 0.50)$ plus $\log(\text{age})$ ( $p = 3$ parameters). Verify algebraically that the $\log(\text{age})$ column lies strictly inside the column space of $[\mathbf{1}, \mathbf{D}_{\mathrm{age}}]$ (so the continuous log model is genuinely nested inside the factor model), run `lm.nested_f`, compare $R^2_{\mathrm{adj}}$ and $\mathrm{AIC}$, and state which model you would report.

# %%
cc_raw = pd.read_csv(datasets.path("concrete.csv"), comment="#")
clean = cc_raw[(cc_raw["strength_MPa"] < 1000.0) & (cc_raw["water_cement"] > 0.0)].drop_duplicates().reset_index(drop=True)
y_cc = clean["strength_MPa"].to_numpy()
age_cc = clean["age_days"].to_numpy(dtype=float)
log_age = np.log(age_cc)
wcc = clean["water_cement"].to_numpy(dtype=float) - 0.50

D_age, age_lv = lm.dummies(clean["age_days"])
X_factor = lm.design(wcc, D_age)
X_log = lm.design(wcc, log_age)

# Prove subspace nesting: project log(age) onto [1, D_age] and check residual norm == 0
B_age_space = lm.add_constant(D_age)
proj_resid = lm.fit(B_age_space, log_age)["resid"]
subspace_err = float(np.max(np.abs(proj_resid)))

fit_factor = lm.fit(X_factor, y_cc)
fit_log = lm.fit(X_log, y_cc)
f_nest = lm.nested_f(fit_log, fit_factor)

ex1_rows = [
    ("Reduced: w/c + log(age)", fit_log["n_params"], fit_log["rss"], fit_log["adj_r2"], fit_log["aic"]),
    ("Full: w/c + age factor dummies", fit_factor["n_params"], fit_factor["rss"], fit_factor["adj_r2"], fit_factor["aic"]),
]
table(ex1_rows, ["Model specification", "p", "RSS (MPa^2)", "Adjusted R2", "AIC"], fmt="%.4f")
print(f"\nSubspace nesting check max |(I - H_D) log(age)| = {subspace_err:.2e}")
print(f"Nested F test (3 df): F = {f_nest['F']:.4f}, p = {f_nest['p']:.4f}")

assert subspace_err < 1e-13, "log(age) must lie exactly inside span([1, D_age])"
assert f_nest["df1"] == 3 and f_nest["p"] > 0.15, f"Log-linearity in age should not be rejected, got p={f_nest['p']}"
assert fit_log["aic"] < fit_factor["aic"], "Parsimonious log(age) model should achieve lower AIC"

# %% [markdown]
# **Interpretation:** Because every specimen takes one of five discrete ages $\{3, 7, 28, 56, 90\}\text{ days}$, any deterministic function $g(t)$ of age—including $\log t = \log 3 + \sum_{\ell=2}^5 (\log c_{\ell} - \log 3) D_{i,\ell}$ — is an exact linear combination of $[\mathbf{1}, \mathbf{D}_{\mathrm{age}}]$ (`subspace_err < 1e-13`). Thus `X_log` is a $3$ dimensional subspace of `X_factor`'s $6$ dimensional column space, validating the extra-sum-of-squares $F$ test on $6 - 3 = 3$ numerator degrees of freedom. The small test statistic ( $F = 0.89$, $p = 0.45$ ) shows that three extra step-function parameters do not improve significantly upon the single $\log t$ slope; `X_log` attains higher $R^2_{\mathrm{adj}}$, lower $\mathrm{AIC}$ by more than $3$ points, and permits physical interpolation at intermediate curing ages such as $14\text{ days}$.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Starting from Chapter 02's 7-parameter centered concrete model `X_int`, append the interaction column $\mathrm{SP} \times (w/c - 0.50)$ and test whether superplasticizer alters the $w/c$ slope via `lm.nested_f`. Plot fitted strength at mean $\log(\text{age})$ across $w/c \in [0.35, 0.65]$ for `SP = 0` and `SP = 1` with 95% confidence bands.

# %%
lac = log_age - float(np.mean(log_age))
sp = clean["superplasticizer"].to_numpy(dtype=float)
cem_c = clean["cement_kg_m3"].to_numpy(dtype=float) - 360.0
agg20 = (clean["aggregate_mm"].to_numpy() == 20).astype(float)

X_base7 = lm.design(lac, wcc, sp, cem_c, agg20, lac * wcc)
X_sp_int8 = np.column_stack([X_base7, sp * wcc])

fit_base7 = lm.fit(X_base7, y_cc)
fit_sp_int8 = lm.fit(
    X_sp_int8,
    y_cc,
    names=["const", "log_age_c", "w/c - 0.5", "SP", "cem - 360", "agg20", "log_age x w/c", "SP x w/c"],
)
f_sp_wc = lm.nested_f(fit_base7, fit_sp_int8)

print(
    f"SP x (w/c - 0.5) estimate = {fit_sp_int8['coef'][-1]:+.3f} +- {fit_sp_int8['se'][-1]:.3f} MPa "
    f"(t = {fit_sp_int8['t'][-1]:+.3f}, p = {fit_sp_int8['p'][-1]:.4f})"
)
print(f"Nested F(1, {f_sp_wc['df2']}) = {f_sp_wc['F']:.4f}, p = {f_sp_wc['p']:.4f} (t^2 = {fit_sp_int8['t'][-1]**2:.4f})")

assert abs(f_sp_wc["F"] - fit_sp_int8["t"][-1] ** 2) < 1e-10, "1-df nested F must equal t^2"
assert f_sp_wc["p"] > 0.10, "SP x w/c interaction should be statistically non-significant"

# %% [markdown]
# **Interpretation:** Adding $\mathrm{SP} \times (w/c - 0.50)$ yields a noisy, non-significant interaction slope ( $p > 0.10$, with $F = t^2$ matching to $10^{-10}$ ). Physically, at fixed $w/c$ ratio, adding superplasticizer improves workability and dispersion uniformly across the tested $w/c \in [0.35, 0.65]$ window, shifting mean strength upward by a nearly parallel $+4.7\text{ MPa}$ offset rather than rotating the $w/c$ slope.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a pure-NumPy function `dummies_from_scratch(categories, drop_first=True)` returning `(D, used_levels)` with sorted unique categories and first-level reference coding. Verify exact array equality with `lm.dummies(clean["age_days"])`, verify that row sums of `D` equal $\mathbb{I}(\text{age} > 3)$, and confirm that passing `drop_first=False` into `lm.fit(lm.design(D_full), y_cc)` raises `np.linalg.LinAlgError`.

# %%
def dummies_from_scratch(categories, drop_first: bool = True) -> tuple[np.ndarray, list]:
    """Treatment-coded binary indicator matrix in pure NumPy."""
    arr = np.asarray(categories)
    uniq = sorted(set(arr.tolist()))
    active = uniq[1:] if drop_first else uniq
    mat = np.column_stack([(arr == lv).astype(float) for lv in active])
    return mat, active


D_hand, lv_hand = dummies_from_scratch(clean["age_days"], drop_first=True)
D_lib, lv_lib = lm.dummies(clean["age_days"], drop_first=True)
D_trap, _ = dummies_from_scratch(clean["age_days"], drop_first=False)

trap_caught = False
try:
    lm.fit(lm.design(D_trap), y_cc)
except np.linalg.LinAlgError:
    trap_caught = True

print(f"Levels match lm.dummies: {lv_hand == lv_lib} ({lv_hand})")
print(f"Indicator matrix exact match: {bool(np.array_equal(D_hand, D_lib))}")
print(f"Row sums equal I(age > 3)   : {bool(np.array_equal(D_hand.sum(axis=1), (age_cc > 3.0).astype(float)))}")
print(f"Dummy-variable trap caught by QR rank check: {trap_caught}")

assert lv_hand == lv_lib and np.array_equal(D_hand, D_lib), "Manual dummies must match lm.dummies identically"
assert np.array_equal(D_hand.sum(axis=1), (age_cc > 3.0).astype(float)), "Treatment row sums must equal non-reference indicator"
assert trap_caught, "Full indicator set + intercept must raise LinAlgError in QR rank check"

# %%
# Publication figure: (a) Exercise 1 factor offsets vs log(age) line; (b) Exercise 2 parallel SP response lines
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

lv_arr = np.array([float(v) for v in age_lv])
factor_shifts = fit_factor["coef"][2:]
factor_ses = fit_factor["se"][2:]
tt_line = np.linspace(3.0, 92.0, 200)
log_shifts = fit_log["coef"][2] * (np.log(tt_line) - math.log(3.0))

ax1.plot(tt_line, log_shifts, color=COLORS["cobalt"], lw=1.7, label=r"Reduced $\hat{\beta}_2 \log(t / 3)$")
ax1.errorbar(
    lv_arr,
    factor_shifts,
    yerr=1.96 * factor_ses,
    fmt="o",
    color=COLORS["crimson"],
    capsize=3.0,
    ms=5.0,
    lw=1.2,
    label=r"Free factor shifts ($\pm 1.96$ SE)",
)
ax1.axhline(0.0, ls=":", color="#666666", lw=0.9)
ax1.set_xlabel("Curing age $t$ (days)")
ax1.set_ylabel("Strength gain over 3 days (MPa)")
ax1.set_xlim(0.0, 96.0)
ax1.legend(loc="lower right", fontsize=7.4)
panel_label(ax1, "(a)", x=0.05, y=0.94)

ww_grid = np.linspace(0.35, 0.65, 100)
for sp_val, col_s, lbl_s in [(0.0, COLORS["cobalt"], r"No SP ($\mathrm{SP}=0$)"), (1.0, COLORS["crimson"], r"With SP ($\mathrm{SP}=1$)")]:
    z0 = np.zeros_like(ww_grid)
    wc_sh = ww_grid - 0.50
    sp_vec = np.full_like(ww_grid, sp_val)
    Xq_sp = lm.design(z0, wc_sh, sp_vec, z0, z0, z0, sp_vec * wc_sh)
    pq_sp = lm.predict(fit_sp_int8, Xq_sp)
    ax2.plot(ww_grid, pq_sp["mean"], color=col_s, lw=1.7, label=lbl_s)
    ax2.fill_between(ww_grid, pq_sp["ci"][:, 0], pq_sp["ci"][:, 1], color=col_s, alpha=0.16)

ax2.set_xlabel("Water-to-cement ratio $w/c$ (-)")
ax2.set_ylabel(r"Strength at mean $\log t$ (MPa)")
ax2.set_xlim(0.34, 0.66)
ax2.legend(loc="upper right", fontsize=7.5)
panel_label(ax2, "(b)", x=0.05, y=0.16)

show_figure(fig, "sol02_factor_log_and_sp_interaction")

# %% [markdown]
# **Interpretation:** Figure 1(a) visually confirms Exercise 1's nested $F$ test ( $p = 0.45$ ): all four unconstrained factor gains relative to $3\text{ days}$ fall within one standard error of the one-parameter logarithmic curve $\hat{\beta}_2 \log(t / 3)$. Figure 1(b) confirms Exercise 2: across $w/c \in [0.35, 0.65]$, the `SP = 0` and `SP = 1` lines remain virtually parallel within their 95% confidence ribbons, justifying omission of the redundant $\mathrm{SP} \times (w/c - 0.50)$ term.
