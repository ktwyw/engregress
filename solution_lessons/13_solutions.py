# %% [markdown]
# # Solutions · 13 — Logistic Regression: Binary Outcomes, Odds Ratios, and Decision Thresholds
#
# Worked quantitative solutions to the exercises in [Chapter 13](../notebooks/13_logistic_regression.ipynb). Attempt each derivation and implementation independently before consulting the verification code below.

# %%
from engregress import datasets, glm
from engregress import linear as lm

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Fit the `defects.csv` binary failure model using both canonical logit (`link="logit"`) and probit (`link="probit"`) links via `glm.fit`. Compare their log-likelihoods, slope ratios $\hat{\beta}_{j,\mathrm{logit}} / \hat{\beta}_{j,\mathrm{probit}}$ against theoretical logistic-to-normal scale ratios, and report where their predicted probabilities $\lvert \hat{\mu}_{\mathrm{logit}} - \hat{\mu}_{\mathrm{probit}} \rvert$ differ most.

# %%
dfc = pd.read_csv(datasets.path("defects.csv"), comment="#")
D_op, ops = lm.dummies(dfc["operator"])
X_def = lm.design(dfc["temp_C"].to_numpy(float) - 200.0, dfc["speed"].to_numpy(float) - 60.0, D_op, dfc["night"].to_numpy(float))
names_def = ["const", "temp - 200", "speed - 60"] + [f"operator {o}" for o in ops] + ["night"]
y_fail = dfc["fail"].to_numpy(float)

fit_logit = glm.fit(X_def, y_fail, "binomial", link="logit", names=names_def)
fit_probit = glm.fit(X_def, y_fail, "binomial", link="probit", names=names_def)

ratios_lp = fit_logit["coef"] / fit_probit["coef"]
p_diff = np.abs(fit_logit["fitted"] - fit_probit["fitted"])
top3 = np.argsort(-p_diff)[:3]

rows_ex1 = [
    (nm, b_l, b_p, r_lp)
    for nm, b_l, b_p, r_lp in zip(names_def, fit_logit["coef"], fit_probit["coef"], ratios_lp)
]
table(rows_ex1, ["Term", "Logit coef", "Probit coef", "Ratio logit / probit"], fmt="%.4f")
print(f"\nLog-likelihood: logit = {fit_logit['loglik']:.4f}, probit = {fit_probit['loglik']:.4f}")
print(
    f"Max |mu_logit - mu_probit| = {float(p_diff.max()):.4f} at fitted logit probabilities "
    f"{fit_logit['fitted'][top3].round(3).tolist()}"
)

assert float(p_diff.max()) < 0.03, f"Logit and probit fitted probabilities should agree within 0.03, got {p_diff.max():.4f}"
assert all(1.60 < float(ratios_lp[i]) < 1.85 for i in (0, 1, 2, 5)), f"Significant terms must have logit/probit ratio in (1.60, 1.85), got {ratios_lp}"
assert all(1.40 < float(r) < 2.05 for r in ratios_lp), f"All logit/probit ratios should lie in (1.40, 2.05), got {ratios_lp}"

# %% [markdown]
# **Interpretation:** Standard logistic noise has variance $\pi^2 / 3$ ( $\text{SD} = \pi / \sqrt{3} \approx 1.814$ ) and origin density $1/4$ versus $1/\sqrt{2\pi} \approx 0.3989$ for the standard normal (midpoint slope ratio $4 / \sqrt{2\pi} \approx 1.596$ ). Across all four well-determined parameters (`const`, `temp - 200`, `speed - 60`, and `night`), $\hat{\beta}_{\mathrm{logit}} / \hat{\beta}_{\mathrm{probit}}$ lands tightly at $1.70\text{–}1.75$ (while the two near-zero operator dummy contrasts fluctuate slightly more at $1.49$ and $1.96$ because their denominators sit near zero), and the two log-likelihoods differ by $0.21$ units ( $-145.03$ vs. $-144.82$ ). Fitted probabilities agree within $0.016$ everywhere, separating most noticeably in the upper and lower shoulders ( $\hat{\mu} \approx 0.04$ and $\hat{\mu} \approx 0.56\text{–}0.58$ ) where the logistic distribution's heavier $\exp(-\lvert \eta \rvert)$ tails decay more gradually than the Gaussian $\exp(-\eta^2 / 2)$ tail.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Suppose an undetected failed production shift (`FN`) costs $c_{\mathrm{FN}} = 10$ cost units, whereas an unnecessary full batch inspection (`FP`) costs $c_{\mathrm{FP}} = 1$ unit. Evaluate total empirical cost $10 \mathrm{FN}(t) + 1 \mathrm{FP}(t)$ across a fine threshold grid $t \in [0.03, 0.65]$ using the fitted logistic probabilities on `defects.csv`, report sensitivity and specificity at the empirical optimum, and compare $t_{\mathrm{emp}}^{\ast}$ against the Bayes boundary $t_{\mathrm{Bayes}}^{\ast} = c_{\mathrm{FP}} / (c_{\mathrm{FP}} + c_{\mathrm{FN}}) = 1/11 \approx 0.0909$.

# %%
p_hat = fit_logit["fitted"]
t_Bayes = 1.0 / (1.0 + 10.0)
thr_grid = np.linspace(0.03, 0.65, 125)

cost_curve = []
for thr in thr_grid:
    cm = glm.confusion(y_fail, p_hat, threshold=float(thr))
    total_cost = 10.0 * cm["fn"] + 1.0 * cm["fp"]
    cost_curve.append((float(thr), cm["sensitivity"], cm["specificity"], cm["fn"], cm["fp"], total_cost))

best_row = min(cost_curve, key=lambda r: r[5])
cm_bayes = glm.confusion(y_fail, p_hat, threshold=t_Bayes)
cost_bayes = 10.0 * cm_bayes["fn"] + 1.0 * cm_bayes["fp"]
cm_half = glm.confusion(y_fail, p_hat, threshold=0.50)
cost_half = 10.0 * cm_half["fn"] + 1.0 * cm_half["fp"]

summary_cost = [
    ("Empirical min-cost threshold", best_row[0], best_row[1], best_row[2], best_row[3], best_row[4], best_row[5]),
    ("Theoretical Bayes t* = 1/11", t_Bayes, cm_bayes["sensitivity"], cm_bayes["specificity"], cm_bayes["fn"], cm_bayes["fp"], cost_bayes),
    ("Naive symmetric t = 0.50", 0.50, cm_half["sensitivity"], cm_half["specificity"], cm_half["fn"], cm_half["fp"], cost_half),
]
table(summary_cost, ["Decision rule", "Threshold t", "Sensitivity", "Specificity", "FN", "FP", "Total cost"], fmt="%.3f")

assert abs(best_row[0] - t_Bayes) < 0.05, f"Empirical optimum {best_row[0]:.3f} should lie near theoretical Bayes 1/11 = {t_Bayes:.3f}"
assert best_row[5] < 0.55 * cost_half, "Cost-optimal threshold must cut total expected loss dramatically vs t = 0.50"

# %% [markdown]
# **Interpretation:** At a given shift with calibrated failure probability $\mu_i$, inspecting incurs expected false-alarm cost $c_{\mathrm{FP}}(1 - \mu_i)$, whereas skipping inspection incurs expected missed-defect cost $c_{\mathrm{FN}}\mu_i$; inspecting reduces expected cost whenever $c_{\mathrm{FN}}\mu_i \ge c_{\mathrm{FP}}(1 - \mu_i)$, i.e. $\mu_i \ge c_{\mathrm{FP}} / (c_{\mathrm{FP}} + c_{\mathrm{FN}}) = 1/11 \approx 0.091$. On `defects.csv`, the empirical cost curve attains its minimum right beside $t_{\mathrm{Bayes}}^{\ast} = 0.091$ (achieving sensitivity $\ge 0.94$ and cutting total loss by more than half compared with the naive $t = 0.50$ threshold, which misses most defective shifts).

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write pure-NumPy functions computing (a) pairwise concordance $\frac{1}{n_1 n_0}\sum_{y_i=1}\sum_{y_j=0}(\mathbb{I}\{s_i > s_j\} + \frac{1}{2}\mathbb{I}\{s_i = s_j\})$ and (b) trapezoidal integration over tie-grouped `(FPR, TPR)` vertices, verifying exact float64 agreement with `glm.roc` on both continuous `defects.csv` scores and a discrete tied-score vector.

# %%
def auc_concordance_np(y: np.ndarray, score: np.ndarray) -> float:
    """Pairwise Mann-Whitney concordance AUC with 0.5 credit for ties."""
    pos = score[y == 1.0]
    neg = score[y == 0.0]
    diff = pos[:, None] - neg[None, :]
    concordant = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return concordant / (len(pos) * len(neg))


def roc_trapezoid_np(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Tie-exact ROC vertices and trapezoidal area in pure NumPy."""
    n1, n0 = float(np.sum(y == 1.0)), float(np.sum(y == 0.0))
    order = np.argsort(-score, kind="mergesort")
    s_ord, y_ord = score[order], y[order]
    cuts = np.r_[np.flatnonzero(np.diff(s_ord)), len(score) - 1]
    tpr = np.r_[0.0, np.cumsum(y_ord)[cuts] / n1]
    fpr = np.r_[0.0, np.cumsum(1.0 - y_ord)[cuts] / n0]
    area = float(np.sum(0.5 * (tpr[1:] + tpr[:-1]) * np.diff(fpr)))
    return fpr, tpr, area


# Test 1: Continuous defects.csv fitted probabilities
auc_pair_cont = auc_concordance_np(y_fail, p_hat)
fpr_c, tpr_c, auc_trap_cont = roc_trapezoid_np(y_fail, p_hat)
ref_roc_cont = glm.roc(y_fail, p_hat)

# Test 2: Heavily tied discrete risk score (night + high_temp + high_speed in {0, 1, 2, 3})
score_tied = (
    dfc["night"].to_numpy(float)
    + (dfc["temp_C"].to_numpy(float) > 200.0).astype(float)
    + (dfc["speed"].to_numpy(float) > 60.0).astype(float)
)
auc_pair_tied = auc_concordance_np(y_fail, score_tied)
_, _, auc_trap_tied = roc_trapezoid_np(y_fail, score_tied)
ref_roc_tied = glm.roc(y_fail, score_tied)

print(f"Continuous scores AUC: concordance = {auc_pair_cont:.12f}, trapezoid = {auc_trap_cont:.12f}, glm.roc = {ref_roc_cont['auc']:.12f}")
print(f"Discrete 4-level tied AUC: concordance = {auc_pair_tied:.12f}, trapezoid = {auc_trap_tied:.12f}, glm.roc = {ref_roc_tied['auc']:.12f}")

assert abs(auc_pair_cont - ref_roc_cont["auc"]) < 1e-14 and abs(auc_trap_cont - ref_roc_cont["auc"]) < 1e-14
assert abs(auc_pair_tied - ref_roc_tied["auc"]) < 1e-14 and abs(auc_trap_tied - ref_roc_tied["auc"]) < 1e-14

# %%
# Publication figure: Logit vs Probit tail difference (Ex 1) and Expected misclassification cost vs threshold (Ex 2)
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

eta_norm = np.linspace(-3.2, 3.2, 300)
p_l_curve = 1.0 / (1.0 + np.exp(-(math.pi / math.sqrt(3.0)) * eta_norm))
p_p_curve = glm.Family("binomial", "probit").linkinv(eta_norm)

ax1.axhline(0.0, ls=":", color="#666666", lw=0.8)
ax1.plot(p_p_curve, p_l_curve - p_p_curve, "-", color=COLORS["cobalt"], lw=1.6, label=r"Scale-matched theory ($\sigma$-scaled)")
ax1.scatter(fit_probit["fitted"], fit_logit["fitted"] - fit_probit["fitted"], s=16, color=COLORS["crimson"], alpha=0.75, label="300 fitted shifts")
ax1.set_xlabel(r"Probit fitted probability $\hat{\mu}_{\mathrm{probit}}$ (-)")
ax1.set_ylabel(r"Difference $\hat{\mu}_{\mathrm{logit}} - \hat{\mu}_{\mathrm{probit}}$ (-)")
ax1.set_xlim(-0.02, 1.02)
ax1.set_ylim(-0.036, 0.025)
ax1.legend(loc="lower right", fontsize=7.3)
panel_label(ax1, "(a)", x=0.04, y=0.95)

t_arr = np.array([r[0] for r in cost_curve])
c_arr = np.array([r[5] for r in cost_curve])
ax2.plot(t_arr, c_arr, "-", color=COLORS["cobalt"], lw=1.7, label=r"Total cost $10\mathrm{FN} + 1\mathrm{FP}$")
ax2.axvline(t_Bayes, ls="--", color=COLORS["crimson"], lw=1.3, label=rf"Bayes $t^{{\ast}} = 1/11 = {t_Bayes:.3f}$")
ax2.axvline(0.50, ls=":", color="#444444", lw=1.2, label=f"Default $t = 0.50$ (cost {cost_half:.0f})")
ax2.scatter([best_row[0]], [best_row[5]], s=36, color=COLORS["crimson"], zorder=4)
ax2.set_xlabel(r"Inspection probability threshold $t$ (-)")
ax2.set_ylabel("Total misclassification cost (-)")
ax2.set_xlim(0.01, 0.68)
ax2.set_ylim(170.0, 725.0)
ax2.legend(loc="lower right", fontsize=6.9)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "sol13_logit_vs_probit_and_cost_threshold")

# %% [markdown]
# **Interpretation:** Figure 1(a) reveals the classic S-wave residual between heavier-tailed logit and lighter-tailed probit probabilities across $[0, 1]$, peaking near $0.016$ in the shoulders while vanishing near $0$, $0.5$, and $1$. Figure 1(b) demonstrates why calibration matters operationally: when missed failures cost $10\times$ an inspection, the empirical loss curve bottoms out at $t = 0.125$ (`cost = 196`, right beside the theoretical Bayes threshold $t^{\ast} = 1/11 \approx 0.091$ with `cost = 218`) rather than the symmetric $t = 0.50$ cutoff (`cost = 637`).
