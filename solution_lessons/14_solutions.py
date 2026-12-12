# %% [markdown]
# # Solutions · 14 — Count Regression: Poisson, Overdispersion, and the Negative Binomial
#
# Worked quantitative solutions to the exercises in [Chapter 14](../notebooks/14_count_regression_poisson_and_negative_binomial.ipynb). Attempt each derivation and implementation independently before consulting the verification code below.

# %%
from engregress import datasets, glm
from engregress import linear as lm
from engregress import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Fit the NB2 defect model on `defects.csv` *without* an offset, entering $\ln(\text{units})$ as a free regression column alongside `temp - 200`, `speed - 60`, `operator`, and `night`. Test the null hypothesis $H_0 : \beta_{\ln(\text{units})} = 1$ using both the Wald statistic $z = (\hat{\beta}_{\ln(\text{units})} - 1) / \operatorname{SE}$ and the likelihood-ratio statistic $2(\ell_{\mathrm{free}} - \ell_{\mathrm{offset}})$ on $1$ df, and explain what $\beta_{\ln(\text{units})} \neq 1$ would signify physically.

# %%
dfc = pd.read_csv(datasets.path("defects.csv"), comment="#")
D_op, ops = lm.dummies(dfc["operator"])
X_base = lm.design(dfc["temp_C"].to_numpy(float) - 200.0, dfc["speed"].to_numpy(float) - 60.0, D_op, dfc["night"].to_numpy(float))
y_cnt = dfc["defects"].to_numpy(float)
lu = np.log(dfc["units"].to_numpy(float))

X_free = np.column_stack([X_base, lu])
names_free = ["const", "temp - 200", "speed - 60"] + [f"operator {o}" for o in ops] + ["night", "log(units)"]

fit_nb_free = glm.fit(X_free, y_cnt, "negbin", names=names_free)
fit_nb_off = glm.fit(X_base, y_cnt, "negbin", offset=lu)

b_lu = float(fit_nb_free["coef"][-1])
se_lu = float(fit_nb_free["se"][-1])
z_unit_elast = (b_lu - 1.0) / se_lu
p_wald_elast = 2.0 * float(sf.norm_cdf(-abs(z_unit_elast)))

lr_offset = max(0.0, 2.0 * (fit_nb_free["loglik"] - fit_nb_off["loglik"]))
p_lr_offset = float(sf.chi2_sf(lr_offset, 1))

rows_ex1 = [
    ("Free log(units) predictor", b_lu, se_lu, fit_nb_free["theta"], fit_nb_free["loglik"], fit_nb_free["aic"]),
    ("Fixed offset (beta = 1.0)", 1.0, 0.0, fit_nb_off["theta"], fit_nb_off["loglik"], fit_nb_off["aic"]),
]
table(rows_ex1, ["NB2 specification", "beta_log(units)", "SE", "hat_theta", "Log-likelihood", "AIC"], fmt="%.4f")
print("\nHypothesis test H0: beta_log(units) = 1.0:")
print(f"  Wald z = {z_unit_elast:.3f} (p = {p_wald_elast:.4f})")
print(f"  LR G^2 = {lr_offset:.4f} on 1 df (p = {p_lr_offset:.4f})")

assert abs(b_lu - 1.0) < 1.5 * se_lu, f"Free log(units) slope {b_lu:.3f} should lie well within 1.5 SE of 1.0"
assert p_wald_elast > 0.15 and p_lr_offset > 0.15, "Unit exposure proportionality must not be rejected on defects.csv"
assert fit_nb_off["aic"] < fit_nb_free["aic"], "Parsimonious offset model should have lower AIC than free-slope model"

# %% [markdown]
# **Interpretation:** Estimating the exposure elasticity freely yields $\hat{\beta}_{\ln(\mathrm{units})} = 0.902 \pm 0.292$ (Wald $z = -0.336$, $p = 0.737$; likelihood-ratio $G^2 = 0.114$ on $1$ df, $p = 0.735$ ). Thus the data are completely consistent with unit proportionality $\mu_i \propto u_i^{1.0}$, and fixing the offset saves one degree of freedom (improving AIC by $1.89$ points) while preserving a clean per-unit defect-rate interpretation. Physically, $\beta_{\ln(\mathrm{units})} > 1$ would indicate fatigue or die-fouling acceleration on long runs (defect rate per unit rising with batch size), whereas $\beta_{\ln(\mathrm{units})} < 1$ would indicate start-up scrap concentrated at the beginning of each shift regardless of run length.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Simulate $n = 400$ counts from $\mu_i = \exp(0.7 + 0.3 x_i)$ with $x_i \sim \mathcal{N}(0, 1)$ (`R(0)`) under (a) true equidispersed $\operatorname{Poisson}(\mu_i)$ and (b) overdispersed $\operatorname{NB2}(\mu_i, \theta = 1.0)$. Fit both `poisson` and `negbin` to each sample, compare $\hat{\phi}$, $\hat{\theta}$, and boundary-halved likelihood-ratio $p$ values across 20 Monte Carlo replications, and plot the log-likelihood profile over $\theta$.

# %%
g0 = R(0)
n_sim = 400
x_sim = g0.normal(size=n_sim)
X_sim = lm.design(x_sim)
mu_sim = np.exp(0.7 + 0.3 * x_sim)

y_true_pois = g0.poisson(mu_sim).astype(float)
y_true_nb1 = g0.negative_binomial(1.0, 1.0 / (1.0 + mu_sim)).astype(float)

single_rows = []
for d_label, yy in (("True Poisson(mu)", y_true_pois), ("True NB2(mu, theta=1)", y_true_nb1)):
    fp = glm.fit(X_sim, yy, "poisson")
    fn = glm.fit(X_sim, yy, "negbin")
    lr_val = max(0.0, 2.0 * (fn["loglik"] - fp["loglik"]))
    p_bnd = 0.5 * float(sf.chi2_sf(lr_val, 1)) if lr_val > 1e-12 else 1.0
    single_rows.append((d_label, fp["dispersion"], fn["theta"], lr_val, p_bnd))

table(single_rows, ["Single-sample draw (n = 400)", "Pois phi", "NB2 hat_theta", "LR G^2", "Boundary p-value"], fmt="%.4f")

# 20-replication Monte Carlo summary of rejection rate at alpha = 0.05
rej_pois, rej_nb1 = 0, 0
nb1_thetas = []
for rep in range(20):
    gr = R(100 + rep)
    xr = gr.normal(size=n_sim)
    Xr = lm.design(xr)
    mur = np.exp(0.7 + 0.3 * xr)

    yp_r = gr.poisson(mur).astype(float)
    lr_p = max(0.0, 2.0 * (glm.fit(Xr, yp_r, "negbin")["loglik"] - glm.fit(Xr, yp_r, "poisson")["loglik"]))
    p_p = 0.5 * float(sf.chi2_sf(lr_p, 1)) if lr_p > 1e-12 else 1.0
    rej_pois += int(p_p < 0.05)

    yn_r = gr.negative_binomial(1.0, 1.0 / (1.0 + mur)).astype(float)
    fn_r = glm.fit(Xr, yn_r, "negbin")
    nb1_thetas.append(float(fn_r["theta"]))
    lr_n = max(0.0, 2.0 * (fn_r["loglik"] - glm.fit(Xr, yn_r, "poisson")["loglik"]))
    rej_nb1 += int(0.5 * float(sf.chi2_sf(lr_n, 1)) < 0.05)

print(f"\n20-trial boundary LR rejection rate (alpha = 0.05): True Poisson = {rej_pois}/20 ({rej_pois / 20:.2f}), True NB2(1.0) = {rej_nb1}/20 ({rej_nb1 / 20:.2f})")
print(f"20-trial NB2 hat_theta on true theta = 1.0: mean = {float(np.mean(nb1_thetas)):.3f}, SD = {float(np.std(nb1_thetas, ddof=1)):.3f}")

assert single_rows[0][3] < 3.0, "On true Poisson data, NB2 vs Poisson LR statistic must stay near zero"
assert single_rows[1][3] > 60.0 and 0.65 < single_rows[1][2] < 1.55, "On NB2(theta=1) data, LR must be huge and theta ~ 1"
assert rej_nb1 == 20 and rej_pois <= 4, "Boundary LR test must have 100% power on NB2(1) and controlled Type I rate on Poisson"

# %% [markdown]
# **Interpretation:** When the generating process is truly equidispersed Poisson ( $\phi \approx 1.0$ ), the NB2 log-likelihood rises monotonically toward its horizontal asymptote as $\theta \to \infty$, pushing $\hat{\theta}$ to a large value (where $\mu_i^2 / \hat{\theta} \approx 0$ ) with $G^2 \approx 0$. Conversely, under $\operatorname{NB2}(\mu_i, \theta = 1.0)$, $\hat{\phi}$ jumps above $3$, $\hat{\theta}$ concentrates tightly around $1.00$ ( $20$ trial mean $\approx 1.02$ ), and $G^2 > 100$ rejects equidispersion in $20/20$ trials.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a pure-NumPy function taking a fitted Poisson dictionary `rp` and computing $\chi_{\mathrm{P}}^2$, residual degrees of freedom $n - p$, $\hat{\phi} = \chi_{\mathrm{P}}^2 / (n - p)$, upper-tail $\chi_{n-p}^2$ $p$ value (`sf.chi2_sf`), and quasi-Poisson standard errors $\sqrt{\hat{\phi}}\operatorname{SE}_{\mathrm{Pois}}$. Verify machine-precision agreement with `glm.dispersion_test` on `defects.csv`.

# %%
def dispersion_test_np(rp: dict) -> dict:
    """Manual Pearson dispersion test and quasi-Poisson standard-error scaling."""
    y = rp["y"]
    mu = np.maximum(rp["fitted"], 1e-30)
    df_resid = rp["n"] - rp["n_params"]
    pearson_chi2 = float(np.sum((y - mu) ** 2 / mu))
    phi = pearson_chi2 / df_resid
    p_val = float(sf.chi2_sf(pearson_chi2, df_resid))
    quasi_se = rp["se"] * math.sqrt(max(phi, 0.0))
    return {"pearson_chi2": pearson_chi2, "df_resid": df_resid, "dispersion": phi, "p": p_val, "quasi_se": quasi_se}


rp_def = glm.fit(X_base, y_cnt, "poisson", offset=lu)
man_dt = dispersion_test_np(rp_def)
ref_dt = glm.dispersion_test(rp_def)

err_phi = abs(man_dt["dispersion"] - ref_dt["dispersion"])
err_p = abs(man_dt["p"] - ref_dt["p"])
err_q = float(np.max(np.abs(man_dt["quasi_se"] - ref_dt["quasi_se"])))

print(f"Manual dispersion phi = {man_dt['dispersion']:.6f} vs. library = {ref_dt['dispersion']:.6f} (|diff| = {err_phi:.2e})")
print(f"Upper-tail chi2 p-value = {man_dt['p']:.6e} (|diff| = {err_p:.2e}); max |d_quasi_SE| = {err_q:.2e}")
print(f"Inflation factor sqrt(phi) = {math.sqrt(man_dt['dispersion']):.4f}")

assert err_phi < 1e-14 and err_p < 1e-15 and err_q < 1e-15, "Manual dispersion test diverged from glm.dispersion_test"

# %%
# Publication figure: Profile log-likelihood vs theta on True Poisson vs True NB2(1) data (Ex 2) and Offset proportionality (Ex 1)
theta_grid = np.logspace(-0.6, 2.5, 60)
prof_pois = np.array([glm.fit(X_sim, y_true_pois, "negbin", theta=float(th))["loglik"] for th in theta_grid])
prof_nb1 = np.array([glm.fit(X_sim, y_true_nb1, "negbin", theta=float(th))["loglik"] for th in theta_grid])
ll_p0 = glm.fit(X_sim, y_true_pois, "poisson")["loglik"]
ll_n0 = glm.fit(X_sim, y_true_nb1, "poisson")["loglik"]

fig, (ax1, ax2) = figure(1, 2, width=6.9, height=3.0)

ax1.plot(theta_grid, prof_pois - ll_p0, "--", color=COLORS["cobalt"], lw=1.6, label=r"True Poisson ($\theta^{\ast}=\infty$)")
ax1.plot(theta_grid, prof_nb1 - ll_n0, "-", color=COLORS["crimson"], lw=1.8, label=r"True NB2 ($\theta^{\ast}=1.0$)")
ax1.axvline(single_rows[1][2], ls=":", color=COLORS["crimson"], lw=1.2, label=rf"MLE $\hat{{\theta}} = {single_rows[1][2]:.2f}$")
ax1.axhline(0.0, color="#666666", lw=0.7)
ax1.set_xscale("log")
ax1.set_xlabel(r"Dispersion parameter $\theta$ (-)")
ax1.set_ylabel(r"Log-likelihood gain $\ell_{\mathrm{NB}}(\theta) - \ell_{\mathrm{Pois}}$ (-)")
ax1.legend(loc="lower right", fontsize=7.3)
panel_label(ax1, "(a)", x=0.04, y=0.95)

# Bin defects.csv shifts into 6 exposure quantiles of units produced to show proportional defect scaling
q_edges = np.quantile(dfc["units"].to_numpy(float), np.linspace(0.0, 1.0, 7))
bin_id = np.clip(np.digitize(dfc["units"].to_numpy(float), q_edges[1:-1], right=True), 0, 5)
u_means = np.array([dfc["units"].to_numpy(float)[bin_id == g].mean() for g in range(6)])
y_means = np.array([y_cnt[bin_id == g].mean() for g in range(6)])
y_ses = np.array([y_cnt[bin_id == g].std(ddof=1) / math.sqrt(np.sum(bin_id == g)) for g in range(6)])

u_line = np.linspace(780.0, 1620.0, 100)
mean_rate_off = float(y_cnt.sum() / dfc["units"].to_numpy(float).sum())
ax2.errorbar(u_means, y_means, yerr=y_ses, fmt="o", color="#222222", ms=4.8, lw=1.1, capsize=3.0, label="Binned shifts ($\\pm 1$ SE)")
ax2.plot(u_line, mean_rate_off * u_line, "-", color=COLORS["cobalt"], lw=1.7, label=r"Offset slope $\beta = 1.0$")
ax2.plot(u_line, mean_rate_off * (1200.0) * ((u_line / 1200.0) ** b_lu), "--", color=COLORS["crimson"], lw=1.5, label=rf"Free slope $\hat{{\beta}} = {b_lu:.2f}$")
ax2.set_xlabel("Units produced per shift $u_i$ (units)")
ax2.set_ylabel("Mean defects per shift (count)")
ax2.set_xlim(760.0, 1640.0)
ax2.legend(loc="upper left", fontsize=7.3)
panel_label(ax2, "(b)", x=0.86, y=0.16)

show_figure(fig, "sol14_theta_profile_and_offset_test")

# %% [markdown]
# **Interpretation:** Figure 1(a) visualises why $H_0 : \theta = \infty$ is a boundary test: on true NB2( $\theta^{\ast} = 1$ ) data (solid crimson), $\ell_{\mathrm{NB}}(\theta) - \ell_{\mathrm{Pois}}$ peaks sharply at $+114.1$ log-likelihood units ( $G^2 = 228.27$ ) near $\hat{\theta} = 1.08$, whereas on equidispersed Poisson data (dashed cobalt) the curve climbs asymptotically toward $0$ as $\theta \to \infty$ without an interior peak. Figure 1(b) confirms Exercise 1 visually: across the twofold range of shift throughput ( $800\text{–}1600$ units), empirical mean defects grow linearly through the origin along the fixed-offset $\beta = 1$ proportionality line.
