# %% [markdown]
# # Solutions · 09 — Model Selection, Cross-Validation, and Post-Selection Inference
#
# Worked quantitative solutions to the exercises in [Chapter 09](../notebooks/09_model_selection_and_cross_validation.ipynb). Attempt each problem independently before consulting the derivations and verification code below.

# %%
from engregress import datasets
from engregress import linear as lm
from engregress import selection as sel

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Compare the models chosen by `sel.best_subset` and `sel.stepwise` under `adj_r2`, `cp`, `aic`, and `bic` on the $10$ candidate `concrete.csv` matrix. Compute the exact single-term $t$ statistic of `noise1` when added to the $6$ term physical model, derive the theoretical $\lvert t \rvert$ entry threshold for each criterion at $n = 411$, and explain quantitatively why three criteria keep `noise1` while `bic` rejects it.

# %%
cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
clean = cc[(cc.strength_MPa < 1000.0) & (cc.water_cement > 0.0)].reset_index(drop=True)
y = clean.strength_MPa.to_numpy(float)
la = np.log(clean.age_days.to_numpy(float))
lac = la - la.mean()
wcc = clean.water_cement.to_numpy(float) - 0.50

cand = {
    "log age": lac,
    "w/c": wcc,
    "SP": clean.superplasticizer.to_numpy(float),
    "cement": clean.cement_kg_m3.to_numpy(float) - 360.0,
    "20 mm": (clean.aggregate_mm == 20).to_numpy(float),
    "log age x w/c": lac * wcc,
    "w/c^2": wcc**2,
    "log age^2": lac**2,
    "noise1": R(1).normal(size=len(y)),
    "noise2": R(2).normal(size=len(y)),
}
X = lm.design(*cand.values())
names = ["const", *cand.keys()]
n_obs = len(y)

# Compare 6-term true physical model vs 7-term model adding noise1 (column 9)
cols_6 = [0, 1, 2, 3, 4, 5, 6]
cols_7_noise1 = [*cols_6, 9]
r6 = lm.fit(X[:, cols_6], y, [names[j] for j in cols_6])
r7 = lm.fit(X[:, cols_7_noise1], y, [names[j] for j in cols_7_noise1])
t_noise1 = abs(float(r7["t"][-1]))

# Exact |t| thresholds to improve each criterion when going from p = 7 (df = 404) to p + 1 = 8 (df = 403)
df_7 = n_obs - len(cols_7_noise1)
s2_full = lm.fit(X, y)["sigma2"]
t_thresh_adj_r2 = 1.0
t_thresh_cp = math.sqrt(2.0 * s2_full / r7["sigma2"])
t_thresh_aic = math.sqrt(df_7 * (math.exp(2.0 / n_obs) - 1.0))
t_thresh_bic = math.sqrt(df_7 * (math.exp(math.log(n_obs) / n_obs) - 1.0))

thresholds = {"adj_r2": t_thresh_adj_r2, "cp": t_thresh_cp, "aic": t_thresh_aic, "bic": t_thresh_bic}
penalties = {"adj_r2": 1.0, "cp": 2.0, "aic": 2.0, "bic": math.log(n_obs)}

bs_main = sel.best_subset(X, y, "bic")
all_sub = bs_main["all"]
key_map = {"adj_r2": lambda d: -d["adj_r2"], "cp": lambda d: d["cp"], "aic": lambda d: d["aic"], "bic": lambda d: d["bic"]}

ex1_rows = []
for crit in ("adj_r2", "cp", "aic", "bic"):
    b_exh = min(all_sub, key=key_map[crit])
    b_step = sel.stepwise(X, y, crit, "both")
    kept_noise = [names[j] for j in b_exh["columns"] if "noise" in names[j]]
    ex1_rows.append(
        (
            crit.upper(),
            penalties[crit],
            thresholds[crit],
            len(b_exh["columns"]) - 1,
            "none" if not kept_noise else ",".join(kept_noise),
            b_exh["columns"] == b_step["columns"],
        )
    )

print(f"Exact |t| of noise1 added to the 6-term physical model: |t| = {t_noise1:.4f} (two-sided p = {r7['p'][-1]:.4f})\n")
table(
    ex1_rows,
    ["Criterion", "2*ll penalty", "Exact |t| entry cutoff", "Chosen k", "Noise retained", "Stepwise agrees"],
    fmt="%.4f",
)

assert t_thresh_adj_r2 < t_thresh_aic < t_noise1 < t_thresh_bic, (
    f"Expected |t_noise1| = {t_noise1:.3f} to sit strictly between AIC ({t_thresh_aic:.3f}) and BIC ({t_thresh_bic:.3f}) cutoffs"
)
assert bs_main["best"]["columns"] == cols_6, "BIC must drop noise1 and recover exact 6 terms"

# %% [markdown]
# **Interpretation:** With $10$ candidate columns ( $4$ of them inactive), the probability that at least one inactive column exceeds $\lvert t \rvert > \sqrt{2} = 1.414$ purely by chance is roughly $1 - (1 - 0.158)^4 \approx 50\%$. On this draw, `noise1` attains $\lvert t \rvert = 1.4804$ ( $p = 0.1395$ ):
#
# - **Adjusted $R^2$** rises whenever adding one predictor shrinks $s^2 = \mathrm{RSS}/(n - p)$, which occurs algebraically whenever $F = t^2 > 1$ ( $\lvert t \rvert > 1.0000$ ).
# - **Mallows' $C_p$** decreases whenever $\Delta\mathrm{RSS} = t^2 s_7^2 > 2\hat{\sigma}_{\mathrm{full}}^2$, giving $\lvert t \rvert > \sqrt{2 \hat{\sigma}_{\mathrm{full}}^2 / s_7^2} = 1.4184$, while **AIC** decreases whenever $n\ln(\mathrm{RSS}_6 / \mathrm{RSS}_7) = n\ln(1 + t^2 / \mathrm{df}_7) > 2$, giving $\lvert t \rvert > 1.4021$ ( $\to \sqrt{2}$ as $n \to \infty$ ). Because $1.4804 > 1.4184$, all three prediction-oriented criteria retain `noise1`.
# - **BIC** requires $n\ln(1 + t^2 / \mathrm{df}_7) > \ln(411) = 6.0186$, lifting the entry hurdle to $\lvert t \rvert > 2.4382$ ( $\approx \sqrt{\ln n} = 2.4533$ ). Because $1.4804 < 2.4382$, BIC cleanly rejects `noise1` and recovers the exact six generating predictors.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Repeat 10-fold cross-validation across $10$ independent random fold assignments (`R(100 + s)` for $s = 0 \dots 9$ ) across all best-subset sizes $k = 0 \dots 10$ on `concrete.csv`. Compare the across-seed standard deviation of `cv["mse"]` and `cv["rmse"]` at $k = 6$ against the single-run within-CV standard errors `cv["se"]` and `cv["se_rmse"]`, and record which model sizes `sel.one_se_rule(sizes, mses, ses)` selects across the $10$ partitions.

# %%
by_size = bs_main["best_by_size"]
sizes = [d["size"] for d in by_size]

seed_rows = []
k6_mses, k6_rmses = [], []
k6_within_se_mse, k6_within_se_rmse = [], []
chosen_1se_seeds = []

for s_idx in range(10):
    folds_s = sel.kfold_indices(n_obs, 10, R(100 + s_idx))
    cvs_s = [sel.cross_validate(X[:, d["columns"]], y, folds=folds_s) for d in by_size]
    mses_s = [c["mse"] for c in cvs_s]
    ses_s = [c["se"] for c in cvs_s]
    k_min_s = sizes[int(np.argmin(mses_s))]
    k_1se_s = sel.one_se_rule(sizes, mses_s, ses_s)
    chosen_1se_seeds.append(k_1se_s)

    c6 = cvs_s[6]
    k6_mses.append(c6["mse"])
    k6_rmses.append(c6["rmse"])
    k6_within_se_mse.append(c6["se"])
    k6_within_se_rmse.append(c6["se_rmse"])
    seed_rows.append((100 + s_idx, c6["mse"], c6["se"], c6["rmse"], c6["se_rmse"], k_min_s, k_1se_s))

table(
    seed_rows,
    ["Fold seed", "k=6 CV MSE", "Within SE(MSE)", "k=6 CV RMSE", "Within SE(RMSE)", "Min-CV k", "1-SE rule k"],
    fmt="%.4f",
)

across_sd_mse = float(np.std(k6_mses, ddof=1))
across_sd_rmse = float(np.std(k6_rmses, ddof=1))
mean_within_se_mse = float(np.mean(k6_within_se_mse))
mean_within_se_rmse = float(np.mean(k6_within_se_rmse))

print(f"\nAcross-partition SD at k = 6 : MSE SD = {across_sd_mse:.4f} MPa^2 | RMSE SD = {across_sd_rmse:.4f} MPa")
print(f"Mean within-run 1-SE margin  : SE(MSE) = {mean_within_se_mse:.4f} MPa^2 | SE(RMSE) = {mean_within_se_rmse:.4f} MPa")
print(f"1-SE rule selections across 10 seeds: {chosen_1se_seeds}")

assert across_sd_mse < 0.25 * mean_within_se_mse, "Fold-partition jitter must be far smaller than the within-run 1-SE margin"
assert across_sd_rmse < 0.25 * mean_within_se_rmse, "RMSE fold jitter must be far smaller than within-run SE(RMSE)"
assert all(k_sel == 5 for k_sel in chosen_1se_seeds), f"Expected 1-SE rule to stabilize at k = 5 across all 10 seeds, got {chosen_1se_seeds}"

# %% [markdown]
# **Interpretation:** Across ten independent random 10-fold splits on $n = 411$ specimens:
#
# - Raw `Min-CV k` wobbles between $k = 6$ and $k = 7$ depending on how the ten folds happen to align with `noise1`, because $k = 6$ and $k = 7$ differ in CV MSE by less than $0.02\text{ MPa}^2$.
# - Partition-to-partition jitter at $k = 6$ is tiny ( $\operatorname{SD}_{\text{across}}(\mathrm{MSE}) = 0.0557\text{ MPa}^2$, $\operatorname{SD}_{\text{across}}(\mathrm{RMSE}) = 0.0088\text{ MPa}$ ) — less than one-tenth of the single-run within-CV standard error ( $\overline{\mathrm{SE}}(\mathrm{MSE}) = 0.7499\text{ MPa}^2$, $\overline{\mathrm{SE}}(\mathrm{RMSE}) = 0.1173\text{ MPa}$ ), which measures irreducible sample-to-sample test-set variability across the $411$ specimens rather than mere partition noise.
# - Consequently, while `Min-CV k` flips between $6$ and $7$, `sel.one_se_rule(sizes, mses, ses)` selects **$k = 5$ on every single one of the $10$ random splits**.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write self-contained pure-NumPy functions `kfold_ols_qr(X, y, folds)` (computing out-of-fold `errors`, `fold_mse`, `mse`, `se`, `rmse`, and `se_rmse` via `np.linalg.qr`) and `one_se_select(sizes, mses, ses)`. Verify machine-precision agreement ( $< 10^{-13}$ ) against `sel.cross_validate` and `sel.one_se_rule` across all $11$ best-subset sizes on `concrete.csv`.

# %%
def kfold_ols_qr(X_mat: np.ndarray, y_vec: np.ndarray, folds_list: list[np.ndarray]) -> dict:
    """Pure-NumPy QR k-fold OLS cross-validation with both MSE-scale and RMSE-scale standard errors."""
    n_len = len(y_vec)
    full_idx = np.arange(n_len)
    oof_errors = np.empty(n_len)
    fold_mses = np.empty(len(folds_list))

    for f_i, test_idx in enumerate(folds_list):
        train_idx = np.setdiff1d(full_idx, test_idx)
        Q_tr, R_tr = np.linalg.qr(X_mat[train_idx])
        b_tr = np.linalg.solve(R_tr, Q_tr.T @ y_vec[train_idx])
        oof_errors[test_idx] = y_vec[test_idx] - X_mat[test_idx] @ b_tr
        fold_mses[f_i] = float(np.mean(oof_errors[test_idx] ** 2))

    mse_tot = float(np.mean(oof_errors**2))
    fold_rmses = np.sqrt(fold_mses)
    k_f = len(folds_list)
    return {
        "mse": mse_tot,
        "se": float(np.std(fold_mses, ddof=1) / math.sqrt(k_f)),
        "rmse": math.sqrt(mse_tot),
        "se_rmse": float(np.std(fold_rmses, ddof=1) / math.sqrt(k_f)),
        "fold_mse": fold_mses,
        "errors": oof_errors,
    }


def one_se_select(sizes_seq, cv_mses, cv_ses) -> int:
    """Smallest model size whose CV MSE lies within 1 SE(MSE) of the minimum CV MSE."""
    sz = np.asarray(sizes_seq, int)
    ms = np.asarray(cv_mses, float)
    se = np.asarray(cv_ses, float)
    best_i = int(np.argmin(ms))
    return int(sz[ms <= ms[best_i] + se[best_i]].min())


folds_ver = sel.kfold_indices(n_obs, 10, R(7))
mine_cvs = [kfold_ols_qr(X[:, d["columns"]], y, folds_ver) for d in by_size]
lib_cvs = [sel.cross_validate(X[:, d["columns"]], y, folds=folds_ver) for d in by_size]

max_discrepancy = max(
    max(
        abs(m["mse"] - lb["mse"]),
        abs(m["se"] - lb["se"]),
        abs(m["rmse"] - lb["rmse"]),
        abs(m["se_rmse"] - lb["se_rmse"]),
        float(np.max(np.abs(m["errors"] - lb["errors"]))),
    )
    for m, lb in zip(mine_cvs, lib_cvs)
)

k_1se_mine = one_se_select(sizes, [m["mse"] for m in mine_cvs], [m["se"] for m in mine_cvs])
k_1se_lib = sel.one_se_rule(sizes, [lb["mse"] for lb in lib_cvs], [lb["se"] for lb in lib_cvs])

print(f"Max discrepancy across all 11 subset sizes (mse, se, rmse, se_rmse, oof errors) = {max_discrepancy:.3e}")
print(f"1-SE chosen size: manual = {k_1se_mine}, sel.one_se_rule = {k_1se_lib}")

assert max_discrepancy < 1e-13, f"k-fold implementation discrepancy exceeded 1e-13: {max_discrepancy}"
assert k_1se_mine == k_1se_lib == 5, f"1-SE selection mismatch: {k_1se_mine} vs {k_1se_lib}"

# %%
# Publication figure: (a) Criterion |t| entry thresholds vs noise1 |t|; (b) 10-seed CV RMSE jitter vs within-run SE(RMSE)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.9)

crit_labels = ["Adj. $R^2$", "AIC", "Mallows $C_p$", "BIC"]
t_cuts = [t_thresh_adj_r2, t_thresh_aic, t_thresh_cp, t_thresh_bic]
bar_cols = [COLORS["cerulean"], COLORS["coral"], COLORS["salmon"], COLORS["cobalt"]]
cx = np.arange(len(crit_labels))

ax1.bar(cx, t_cuts, width=0.52, color=bar_cols, edgecolor="#222222", linewidth=0.6, label="Entry $|t|$ threshold")
ax1.axhline(t_noise1, ls="--", color=COLORS["crimson"], lw=1.5, label=f"noise1 $|t| = {t_noise1:.2f}$")
ax1.set_xticks(cx)
ax1.set_xticklabels(crit_labels, fontsize=8.3)
ax1.set_ylabel("Required $|t|$ to enter at $p=8$ (-)")
ax1.set_ylim(0.0, 2.85)
ax1.legend(loc="upper left", fontsize=7.6)
panel_label(ax1, "(a)", x=0.88, y=0.95)

seeds_x = np.arange(1, 11)
mean_rmse6 = float(np.mean(k6_rmses))
ax2.axhspan(
    mean_rmse6 - mean_within_se_rmse,
    mean_rmse6 + mean_within_se_rmse,
    color=COLORS["ice"],
    alpha=0.95,
    label=r"Mean $\pm$ within-run $\mathrm{SE}_{\mathrm{RMSE}}$",
)
ax2.axhline(mean_rmse6, ls=":", color="#555555", lw=1.0)
ax2.plot(seeds_x, k6_rmses, "o-", color=COLORS["crimson"], lw=1.5, ms=4.8, label="10-fold CV RMSE (10 seeds)")
ax2.set_xticks(seeds_x)
ax2.set_xlabel("Random 10-fold partition index (-)")
ax2.set_ylabel("6-term CV RMSE (MPa)")
ax2.set_ylim(2.98, 3.36)
ax2.legend(loc="upper right", fontsize=7.5)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "sol09_penalty_thresholds_and_cv_stability")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:**
#
# - `kfold_ols_qr` and `one_se_select` reproduce `sel.cross_validate` and `sel.one_se_rule` to machine zero ( $< 10^{-14}$ ) across all $11$ model sizes.
# - Figure 1(a) shows immediately why `noise1` ( $\lvert t \rvert = 1.48$, dashed crimson line) clears the `Adj. R2` ( $1.00$ ), `AIC` ( $1.40$ ), and `Mallows Cp` ( $1.42$ ) bars while falling well short of the `BIC` bar ( $2.44$ ). Figure 1(b) demonstrates that random 10-fold partition jitter across ten seeds (crimson curve, $\mathrm{SD} = 0.009\text{ MPa}$ ) occupies less than a tenth of the pale-ice within-run $\pm 1\ \mathrm{SE}_{\mathrm{RMSE}}$ band ( $\pm 0.117\text{ MPa}$ ), explaining why the 1-SE rule is invariant across all ten partitions.
