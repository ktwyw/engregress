# %% [markdown]
# # 17 · Nonparametric Regression: Local Polynomials, LOESS, Reinsch Smoothing Splines, and Additive Backfitting
#
# When physical theory specifies which variables drive an engineering process but not the exact algebraic curve connecting them, nonparametric smoothers let the data trace the functional shape while controlling roughness through a single continuous tuning parameter. Kernel smoothers, local linear regressions, Cleveland's robust LOESS, and Reinsch cubic smoothing splines are all linear operators $\hat{\mathbf{f}} = \mathbf{S}\mathbf{y}$ whose trace $\operatorname{tr}(\mathbf{S})$ defines effective degrees of freedom and whose bandwidth or penalty is selected by generalized cross-validation (GCV). Extending 1-D smoothers via cyclic backfitting produces interpretable additive and semiparametric models across multiple predictors.
#
# **Course:** *Regression Analysis from Scratch in Python* — Part IV: Nonlinear, Hierarchical, Nonparametric, and Multivariate Regression
#
# **Prerequisites:** Chapters 08 (Basis Splines), 09 (Cross-Validation and Bias–Variance Trade-Off), and 11 (Robust M-Estimation).
#
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Analyze** linear smoothers $\hat{\mathbf{f}} = \mathbf{S}\mathbf{y}$ through their effective degrees of freedom $\operatorname{df} = \operatorname{tr}(\mathbf{S})$, GCV score, and local Taylor boundary bias ( $d = 0$ Nadaraya–Watson vs. $d = 1$ local linear).
# 2. **Implement** local linear kernel regression and Reinsch's natural cubic smoothing spline solver ( $\mathbf{Q}, \mathbf{R}$ penalty matrices) from scratch in pure NumPy, verifying exact agreement with `engregress.nonparametric`.
# 3. **Contrast** non-robust smoothers against bisquare-reweighted LOESS (`nonparametric.loess`) when localized sensor spikes contaminate smooth trajectories.
# 4. **Decompose** multivariable building electricity demand (`energy.csv`, cleaned via covariate-adjusted Tukey biweight M-estimation) using semiparametric additive backfitting — estimating weekday and holiday shifts directly from data while uncovering nonlinear degree-day and retrofit dynamics.
#
# ### Engineering Context
#
# Daily campus building electricity consumption (`energy.csv`, $730$ calendar days) combines discrete occupancy shifts (weekdays vs. weekends and holidays), a deadband weather response (heating below $\sim 15\ ^\circ\mathrm{C}$, deadband comfort zone, air-conditioning above $\sim 22\ ^\circ\mathrm{C}$ ), an undocumented day-500 heating-system retrofit, nine meter-outage `NaN` days, and a seven-day cumulative-meter doubling fault (days `610` to `616`). Rather than guessing degree-day kink temperatures or hardcoding assumed occupancy offsets, we clean the gross meter fault with the same covariate-adjusted Tukey biweight screen used in Chapters 06 and 08 and then let semiparametric backfitting separate parametric calendar effects from smooth temperature and time components.

# %% [markdown]
# ## 2. Physical Principles and Statistical Formulation
#
# For paired observations $\{(x_i, y_i)\}_{i=1}^n$ modeled as $y_i = f(x_i) + \varepsilon_i$ with $\operatorname{Var}(\varepsilon_i) = \sigma^2$, any linear smoother evaluates $\hat{\mathbf{f}} = \mathbf{S}\mathbf{y}$ via an $(n \times n)$ smoother (hat) matrix $\mathbf{S}$ depending on $x_1, \dots, x_n$ and a smoothing parameter. Its **effective degrees of freedom** and **generalized cross-validation** criterion (Craven and Wahba, 1979) are
#
# $$
# \operatorname{df}(\mathbf{S}) = \operatorname{tr}(\mathbf{S}), \qquad \operatorname{GCV}(\mathbf{S}) = \frac{n^{-1}\lVert \mathbf{y} - \mathbf{S}\mathbf{y} \rVert_2^2}{\left(1 - n^{-1}\operatorname{tr}(\mathbf{S})\right)^2},
# $$
#
# where $\operatorname{GCV}$ approximates leave-one-out PRESS error $\frac{1}{n}\sum_{i=1}^n \left((y_i - \hat{f}_i) / (1 - S_{ii})\right)^2$ by replacing individual leverages $S_{ii}$ with their average $\operatorname{tr}(\mathbf{S}) / n$.
#
# ### Local Polynomial Kernel Regression and Robust LOESS
#
# At target point $x_0$ with bandwidth $h > 0$ and symmetric kernel $K(u) \ge 0$, degree $d$ local polynomial regression minimizes
#
# $$
# \min_{a_0, \dots, a_d} \sum_{i=1}^n K\left(\frac{x_i - x_0}{h}\right)\left(y_i - \sum_{k=0}^d a_k (x_i - x_0)^k\right)^2, \qquad \hat{f}(x_0) = \hat{a}_0 = \mathbf{e}_1^{\top}\left(\mathbf{A}_0^{\top}\mathbf{W}_0\mathbf{A}_0\right)^{-1}\mathbf{A}_0^{\top}\mathbf{W}_0\mathbf{y}.
# $$
#
# - **Nadaraya–Watson ( $d = 0$ ):** Averages $\hat{f}_{\mathrm{NW}}(x_0) = \sum_i w_i(x_0) y_i / \sum_i w_i(x_0)$. At domain boundaries where neighbors lie strictly on one side of $x_0$ and $f'(x_0) \ne 0$, lopsided averaging induces $\mathcal{O}(h)$ boundary bias.
# - **Local linear ( $d = 1$ ):** Fits a local tangent line through the asymmetric boundary window, canceling first-derivative bias automatically so bias remains $\mathcal{O}(h^2)$ everywhere (Fan and Gijbels, 1996).
# - **LOESS (Cleveland, 1979):** Replaces fixed $h$ with the distance $h_k(x_0)$ to the $k = \lceil \alpha n \rceil$ nearest neighbor under the compact tricube kernel $K_{\mathrm{tri}}(u) = (1 - \lvert u \rvert^3)^3 \mathbb{I}(\lvert u \rvert < 1)$, and optionally multiplies kernel weights by Tukey bisquare residual weights $r_i^{\mathrm{rob}} = \left(1 - (e_i / (6 \hat{s}))^2\right)^2 \mathbb{I}(\lvert e_i \rvert < 6 \hat{s})$ with $\hat{s} = \operatorname{median}(\lvert \mathbf{e} \rvert)$.
#
# ### Reinsch Cubic Smoothing Spline
#
# Over all twice-differentiable functions $f \in W_2^2[a, b]$, minimizing the penalized roughness functional
#
# $$
# \mathcal{J}_{\lambda}(f) = \sum_{i=1}^n w_i \left(y_i - f(x_i)\right)^2 + \lambda \int_a^b \left(f''(t)\right)^2 \mathrm{d}t, \qquad \lambda > 0,
# $$
#
# yields a unique **natural cubic spline** ( $f''(x_1) = f''(x_m) = 0$ ) with knots at the sorted unique abscissae $x_1 < \dots < x_m$ (Reinsch, 1967; Green and Silverman, 1994). Writing $h_j = x_{j+1} - x_j$ for $j = 1, \dots, m - 1$, let $\mathbf{Q} \in \mathbb{R}^{m \times (m-2)}$ denote the second-difference operator and $\mathbf{R} \in \mathbb{R}^{(m-2) \times (m-2)}$ the symmetric positive-definite tridiagonal matrix with $R_{j,j} = (h_j + h_{j+1})/3$ and $R_{j, j+1} = h_{j+1}/6$. Then $\int (f'')^2 \mathrm{d}t = \mathbf{f}^{\top}\mathbf{K}\mathbf{f}$ with $\mathbf{K} = \mathbf{Q}\mathbf{R}^{-1}\mathbf{Q}^{\top}$, and the interior second derivatives $\boldsymbol{\gamma} = [f''(x_2), \dots, f''(x_{m-1})]^{\top}$ and fitted knot values $\hat{\mathbf{f}}$ solve
#
# $$
# \left(\mathbf{R} + \lambda \mathbf{Q}^{\top}\mathbf{W}^{-1}\mathbf{Q}\right)\boldsymbol{\gamma} = \mathbf{Q}^{\top}\bar{\mathbf{y}}, \qquad \hat{\mathbf{f}} = \mathbf{S}_{\lambda}\bar{\mathbf{y}} = \left(\mathbf{I}_m - \lambda \mathbf{W}^{-1}\mathbf{Q}\left(\mathbf{R} + \lambda \mathbf{Q}^{\top}\mathbf{W}^{-1}\mathbf{Q}\right)^{-1}\mathbf{Q}^{\top}\right)\bar{\mathbf{y}}.
# $$
#
# As $\lambda \to 0^{+}$, $\operatorname{df}(\mathbf{S}_{\lambda}) \to m$ (natural cubic interpolation of knot means); as $\lambda \to \infty$, $\boldsymbol{\gamma} \to \mathbf{0}$ and $\operatorname{df}(\mathbf{S}_{\lambda}) \to 2$ (ordinary linear regression).
#
# ### Additive and Semiparametric Backfitting
#
# For parametric covariates $\mathbf{z}_i \in \mathbb{R}^q$ (including the intercept) and continuous predictors $x_{i1}, \dots, x_{ip}$, the semiparametric additive model $y_i = \mathbf{z}_i^{\top}\boldsymbol{\beta} + \sum_{j=1}^p f_j(x_{ij}) + \varepsilon_i$ with identifiability centering $\sum_{i=1}^n f_j(x_{ij}) = 0$ is estimated by Gauss–Seidel backfitting (Hastie and Tibshirani, 1990): alternate OLS updates $\hat{\boldsymbol{\beta}} \leftarrow (\mathbf{Z}^{\top}\mathbf{Z})^{-1}\mathbf{Z}^{\top}(\mathbf{y} - \sum_j \hat{\mathbf{f}}_j)$ with 1-D spline smooths of each partial residual $\mathbf{r}^{(-j)} = \mathbf{y} - \mathbf{Z}\hat{\boldsymbol{\beta}} - \sum_{k \ne j} \hat{\mathbf{f}}_k$, re-centering $\hat{\mathbf{f}}_j \leftarrow \hat{\mathbf{f}}_j - \operatorname{mean}(\hat{\mathbf{f}}_j)$ at every sweep.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $h, \alpha$ | Kernel bandwidth and LOESS nearest-neighbor span fraction | Predictor units, dimensionless in $(0, 1]$ |
# | $\lambda$ | Cubic smoothing spline curvature penalty weight | Predictor$^3$ (per unit weight) |
# | $\mathbf{S}, \operatorname{df}(\mathbf{S})$ | Linear smoother matrix $(\hat{\mathbf{f}} = \mathbf{S}\mathbf{y})$ and trace $\operatorname{tr}(\mathbf{S})$ | Dimensionless, effective parameter count |
# | $\operatorname{GCV}(\mathbf{S})$ | Generalized cross-validation mean-squared predictive criterion | Squared response units |
# | $\mathbf{Q}, \mathbf{R}, \boldsymbol{\gamma}$ | Reinsch second-difference matrix, tridiagonal mass matrix, and knot $f''$ vector | Predictor$^{-1}$, predictor, response $\cdot$ predictor$^{-2}$ |
# | $T_i, y_i$ | Daily mean outdoor temperature and building electricity use (`energy.csv`) | $^\circ\mathrm{C}$, $\mathrm{kWh}$ |

# %%
from engregress import datasets, models
from engregress import linear as lm
from engregress import nonparametric as npr
from engregress import robust as rb

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before invoking `engregress.nonparametric`, we build both local linear kernel regression ( $d = 1$ ) and Reinsch's tridiagonal cubic smoothing spline solver ( $\mathbf{Q}$, $\mathbf{R}$, $\mathbf{S}_{\lambda}$, $\operatorname{df}$, and $\operatorname{GCV}$ ) from scratch in pure NumPy on $n = 150$ observations drawn from `models.nonlinear_truth` ( $f(x) = \sin(2\pi x) + 0.5 x$, $\sigma = 0.25$ ), cross-checking against `npr.kernel_smoother` and `npr.smoothing_spline`.

# %%
sim_d = models.nonlinear_truth(150, R(0), sd=0.25)
ord_x = np.argsort(sim_d["x"])
x_sim = sim_d["x"][ord_x]
y_sim = sim_d["y"][ord_x]
x_grid = np.linspace(0.0, 1.0, 250)


def local_linear_np(x: np.ndarray, y: np.ndarray, bw: float) -> tuple[np.ndarray, float, float]:
    """Pure-NumPy Gaussian local linear smoother returning (fitted, df, gcv) on training x."""
    n = len(x)
    L_mat = np.empty((n, n))
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for i, x0 in enumerate(x):
        dx = x - x0
        w = inv_sqrt2pi * np.exp(-0.5 * (dx / bw) ** 2)
        A = np.column_stack([np.ones(n), dx])
        WA = A * w[:, None]
        L_mat[i] = np.linalg.solve(A.T @ WA, WA.T)[0]
    fit_y = L_mat @ y
    df_val = float(np.trace(L_mat))
    gcv_val = float(np.mean((y - fit_y) ** 2) / (1.0 - df_val / n) ** 2)
    return fit_y, df_val, gcv_val


def reinsch_spline_np(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Pure-NumPy Reinsch natural cubic smoothing spline on strictly increasing x."""
    n = len(x)
    h = np.diff(x)
    Q = np.zeros((n, n - 2))
    R_mat = np.zeros((n - 2, n - 2))
    for j in range(1, n - 1):
        Q[j - 1, j - 1] = 1.0 / h[j - 1]
        Q[j, j - 1] = -1.0 / h[j - 1] - 1.0 / h[j]
        Q[j + 1, j - 1] = 1.0 / h[j]
        R_mat[j - 1, j - 1] = (h[j - 1] + h[j]) / 3.0
        if j < n - 2:
            R_mat[j - 1, j] = R_mat[j, j - 1] = h[j] / 6.0
    S_mat = np.eye(n) - lam * Q @ np.linalg.solve(R_mat + lam * (Q.T @ Q), Q.T)
    f_hat = S_mat @ y
    gamma_int = np.linalg.solve(R_mat, Q.T @ f_hat)
    df_val = float(np.trace(S_mat))
    gcv_val = float(np.mean((y - f_hat) ** 2) / (1.0 - df_val / n) ** 2)
    return f_hat, np.r_[0.0, gamma_int, 0.0], df_val, gcv_val


fit_ll_np, df_ll_np, gcv_ll_np = local_linear_np(x_sim, y_sim, bw=0.06)
ref_ll = npr.kernel_smoother(x_sim, y_sim, bandwidth=0.06, degree=1)

lam_test = 1.5e-3
fit_sp_np, d2_sp_np, df_sp_np, gcv_sp_np = reinsch_spline_np(x_sim, y_sim, lam=lam_test)
ref_sp = npr.smoothing_spline(x_sim, y_sim, lam=lam_test)

ll_err = max(float(np.max(np.abs(fit_ll_np - ref_ll["fitted"]))), abs(df_ll_np - ref_ll["df"]), abs(gcv_ll_np - ref_ll["gcv"]))
sp_err = max(
    float(np.max(np.abs(fit_sp_np - ref_sp["fitted"]))),
    float(np.max(np.abs(d2_sp_np - ref_sp["second_derivs"]))),
    abs(df_sp_np - ref_sp["df"]),
    abs(gcv_sp_np - ref_sp["gcv"]),
)

table(
    [
        ("Local linear (h = 0.06)", df_ll_np, gcv_ll_np, f"{ll_err:.2e}"),
        ("Reinsch spline (lam = 1.5e-3)", df_sp_np, gcv_sp_np, f"{sp_err:.2e}"),
    ],
    ["Smoother (n = 150)", "Effective df = tr(S)", "GCV score", "Max discrepancy vs library"],
    fmt="%.5f",
)

assert ll_err < 1e-13, f"Local linear scratch mismatch: {ll_err}"
assert sp_err < 1e-12, f"Reinsch smoothing spline scratch mismatch: {sp_err}"

# %% [markdown]
# Both pure-NumPy implementations agree with `engregress.nonparametric` to machine precision ( $\le 3 \times 10^{-14}$ ), confirming the exact mapping between the Reinsch banded operators $(\mathbf{Q}, \mathbf{R})$ and the smoother matrix $\mathbf{S}_{\lambda}$.
#
# ### Numerical Watch-Outs
#
# 1. **Boundary bias of Nadaraya–Watson ( $d = 0$ ) vs. local linear ( $d = 1$ ):** Whenever $f'(0) \ne 0$ or $f'(1) \ne 0$ (here $f'(0) = 2\pi + 0.5 \approx +6.78$ ), a local-constant kernel average pulls $\hat{f}(0)$ upward toward interior neighbors and $\hat{f}(1)$ downward; switching `degree=1` eliminates first-order boundary bias with negligible variance penalty.
# 2. **Tied predictors and pure-error sum of squares in GCV:** Rounded sensor logs (such as `temp_C` rounded to $0.1\ ^\circ\mathrm{C}$ in `energy.csv`) contain repeated $x$ values ( $h_j = 0$, which would divide by zero in $\mathbf{Q}$ ). `npr.smoothing_spline` pools tied $x_i$ with total weight $W_k = \sum_{i \in k} w_i$ while retaining within-tie pure-error sum of squares $\sum w_i(y_i - \bar{y}_k)^2$ over $N_{\mathrm{total}}$ in $\operatorname{GCV}$, preventing replicate designs from collapsing $\lambda \to 0$.
# 3. **Cache smoother parameters across backfitting sweeps:** Because $\mathbf{S}_{\lambda}$ depends only on predictor locations $\mathbf{x}$ and penalty $\lambda$ — never on the partial residual vector — backfitting should determine $\lambda_j$ on the initial pass and reuse $\lambda_j$ (or $\mathbf{S}_{\lambda_j}$ ) on subsequent cycles (`npr.gam_backfit` implements this directly).

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now demonstrate three complementary nonparametric workflows:
#
# 1. **Boundary-bias and outlier-robustness benchmark (`Tier 2` synthetic recovery):** On `models.nonlinear_truth`, we compare Nadaraya–Watson ( $d = 0$ ), local linear ( $d = 1$ ), and the GCV-optimal cubic smoothing spline (`npr.smoothing_spline`), and then plant $10$ gross $+3.5$ spikes to contrast standard LOESS (`robust_iter=0`) against bisquare-reweighted LOESS (`robust_iter=3`).
# 2. **Two-predictor additive backfitting (`Tier 2` synthetic recovery):** Verify `npr.gam_backfit` on $y = \sin(2\pi x_1) + 4(x_2 - 0.5)^2 + \varepsilon$ ( $n = 250, \sigma = 0.15$ ).
# 3. **Semiparametric additive decomposition of `energy.csv` (`Tier 3` building energy record):** We clean `energy.csv` identically to Chapters 06 and 08 (`en_obs = raw.dropna().reset_index(drop=True)`, covariate-adjusted Tukey biweight `rb.m_estimate(X0, y0, "tukey")`, dropping `rb0["weights"] == 0.0` which removes exact doubled days `610..616`, leaving $n = 714$ valid days). Without hardcoding any oracle occupancy coefficient, we fit the partial-linear additive model
#
# $$
# y_i = \beta_0 + \beta_w \mathrm{weekday}_i + \beta_h \mathrm{holiday}_i + f_1(T_i) + f_2(\mathrm{day}_i) + \varepsilon_i,
# $$
#
# estimating $(\hat{\beta}_0, \hat{\beta}_w, \hat{\beta}_h)$ and centered smooth curves $\hat{f}_1(T), \hat{f}_2(\mathrm{day})$ jointly from the data.

# %%
# 1. Boundary MSE (NW vs local linear vs GCV spline) and outlier robustness (LOESS vs robust LOESS)
f_true_grid = sim_d["f"](x_grid)
nw_grid = npr.kernel_smoother(x_sim, y_sim, x_grid, bandwidth=0.06, degree=0)["fitted"]
ll_grid = npr.kernel_smoother(x_sim, y_sim, x_grid, bandwidth=0.06, degree=1)["fitted"]
sp_gcv = npr.smoothing_spline(x_sim, y_sim)
sp_grid = npr.spline_predict(sp_gcv, x_grid)

edge_grid = (x_grid < 0.08) | (x_grid > 0.92)
mse_nw_edge = float(np.mean((nw_grid[edge_grid] - f_true_grid[edge_grid]) ** 2))
mse_ll_edge = float(np.mean((ll_grid[edge_grid] - f_true_grid[edge_grid]) ** 2))
mse_sp_edge = float(np.mean((sp_grid[edge_grid] - f_true_grid[edge_grid]) ** 2))

y_outliers = y_sim.copy()
y_outliers[::15] += 3.5
loess_plain = npr.loess(x_sim, y_outliers, x_grid, span=0.30, robust_iter=0)["fitted"]
loess_rob = npr.loess(x_sim, y_outliers, x_grid, span=0.30, robust_iter=3)["fitted"]
rmse_loess_plain = float(np.sqrt(np.mean((loess_plain - f_true_grid) ** 2)))
rmse_loess_rob = float(np.sqrt(np.mean((loess_rob - f_true_grid) ** 2)))

# 2. Verify 2-D npr.gam_backfit on synthetic additive truth
g_gam = R(1)
X_gam2 = g_gam.uniform(0.0, 1.0, (250, 2))
f1_true = np.sin(2.0 * math.pi * X_gam2[:, 0])
f2_true = 4.0 * (X_gam2[:, 1] - 0.5) ** 2
y_gam2 = f1_true + f2_true + 0.15 * g_gam.standard_normal(250)
gam_res = npr.gam_backfit(X_gam2, y_gam2, df=5.0)

# 3. Clean energy.csv with exact covariate-adjusted Tukey biweight M-estimation (matching Ch 06 & Ch 08)
raw_en = pd.read_csv(datasets.path("energy.csv"), comment="#")
en_obs = raw_en.dropna().reset_index(drop=True)
X0_en = lm.design(
    np.maximum(15.0 - en_obs.temp_C, 0.0),
    np.maximum(en_obs.temp_C - 22.0, 0.0),
    en_obs.weekday,
    en_obs.holiday,
)
y0_en = en_obs.energy_kWh.to_numpy()
rb0_en = rb.m_estimate(X0_en, y0_en, "tukey")
dropped_days = en_obs.loc[rb0_en["weights"] == 0.0, "day"].astype(int).tolist()
en = en_obs[rb0_en["weights"] > 0.0].reset_index(drop=True)

# Semiparametric partial-linear backfitting: estimate weekday & holiday shifts + smooth f_1(temp_C) + f_2(day)
Z_cal = lm.design(en.weekday.to_numpy(float), en.holiday.to_numpy(float))
y_en = en.energy_kWh.to_numpy()
temp_en = en.temp_C.to_numpy()
day_en = en.day.to_numpy(float)

beta_cal = lm.fit(Z_cal, y_en)["coef"]
st_init = npr.smoothing_spline(temp_en, y_en - Z_cal @ beta_cal, df=7.0)
f_temp = st_init["fitted"] - st_init["fitted"].mean()
sd_init = npr.smoothing_spline(day_en, y_en - Z_cal @ beta_cal - f_temp, lam=5.0e5)
S_day = sd_init["hat"]
f_day = sd_init["fitted"] - sd_init["fitted"].mean()

for _ in range(25):
    beta_prev = beta_cal.copy()
    beta_cal = lm.fit(Z_cal, y_en - f_temp - f_day)["coef"]
    st_cur = npr.smoothing_spline(temp_en, y_en - Z_cal @ beta_cal - f_day, lam=st_init["lam"])
    f_temp = st_cur["fitted"] - st_cur["fitted"].mean()
    raw_f_day = S_day @ (y_en - Z_cal @ beta_cal - f_temp)
    f_day = raw_f_day - float(raw_f_day.mean())
    if float(np.max(np.abs(beta_cal - beta_prev))) < 1e-8:
        break

pre_500_mean = float(np.mean(f_day[day_en < 500]))
post_500_mean = float(np.mean(f_day[day_en >= 500]))

table(
    [
        ("Nadaraya-Watson (d=0, h=0.06)", mse_nw_edge, math.nan),
        ("Local linear (d=1, h=0.06)", mse_ll_edge, math.nan),
        (f"GCV cubic spline (df={sp_gcv['df']:.2f})", mse_sp_edge, math.nan),
        ("Standard LOESS (10 outliers, iter=0)", math.nan, rmse_loess_plain),
        ("Robust bisquare LOESS (10 outliers, iter=3)", math.nan, rmse_loess_rob),
    ],
    ["Synthetic Benchmark Smoother", "Boundary MSE (x<0.08 or x>0.92)", "Full-Domain RMSE vs Truth"],
    fmt="%.4f",
)
print(
    f"\n2-D GAM backfit converged in {gam_res['iterations']} cycles; residual SD = {gam_res['resid'].std(ddof=1):.4f} (true sigma = 0.15)\n"
    f"Tukey energy.csv screen: dropped {len(dropped_days)} doubled days {dropped_days} -> kept n = {len(en)} days\n"
    f"Data-estimated parametric shifts: intercept = {beta_cal[0]:.2f} kWh, weekday = {beta_cal[1]:+.2f} kWh, holiday = {beta_cal[2]:+.2f} kWh\n"
    f"Smooth time component f_2(day) mean shift across day 500 retrofit: {pre_500_mean:+.2f} -> {post_500_mean:+.2f} kWh "
    f"(delta = {post_500_mean - pre_500_mean:+.2f} kWh)"
)

assert mse_ll_edge < 0.35 * mse_nw_edge, "Local linear must sharply reduce Nadaraya-Watson boundary bias"
assert rmse_loess_rob < 0.55 * rmse_loess_plain, "Bisquare LOESS must suppress the 10 planted spikes"
assert dropped_days == [610, 611, 612, 613, 614, 615, 616] and len(en) == 714, "Tukey screen must drop exact days 610..616"
assert 45.0 < beta_cal[1] < 75.0 and -105.0 < beta_cal[2] < -60.0, "Estimated calendar shifts must be physically realistic"
assert post_500_mean - pre_500_mean < -12.0, "Time component f_2(day) must detect post-day-500 retrofit reduction"

# %%
# Figure 1: Boundary bias elimination and robust bisquare LOESS under gross outliers
fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

ax1.scatter(x_sim, y_sim, color="#999999", s=9, alpha=0.55, label="Noisy data ($n=150$)")
ax1.plot(x_grid, f_true_grid, "--", color="#222222", lw=1.2, label=r"True $f(x)$")
ax1.plot(x_grid, nw_grid, "-.", color=COLORS["coral"], lw=1.5, label="NW ($d=0, h=0.06$)")
ax1.plot(x_grid, ll_grid, "-", color=COLORS["cerulean"], lw=1.5, label="Local linear ($d=1$)")
ax1.plot(x_grid, sp_grid, "-", color=COLORS["cobalt"], lw=1.7, label=rf"GCV spline ($\mathrm{{df}}={sp_gcv['df']:.1f}$)")
ax1.set_xlabel("Predictor $x$ (-)")
ax1.set_ylabel("Response $y$ (-)")
ax1.set_xlim(-0.02, 1.02)
ax1.set_ylim(-1.25, 2.05)
ax1.legend(loc="upper right", fontsize=6.9)
panel_label(ax1, "(a)", x=0.04, y=0.95)

out_idx = np.arange(0, len(y_sim), 15)
in_mask = np.ones(len(y_sim), dtype=bool)
in_mask[out_idx] = False
ax2.scatter(x_sim[in_mask], y_outliers[in_mask], color="#999999", s=9, alpha=0.55)
ax2.scatter(x_sim[out_idx], y_outliers[out_idx], color=COLORS["crimson"], marker="^", s=24, zorder=4, label="10 outliers (+3.5)")
ax2.plot(x_grid, f_true_grid, "--", color="#222222", lw=1.2, label=r"True $f(x)$")
ax2.plot(x_grid, loess_plain, "-.", color=COLORS["coral"], lw=1.5, label="LOESS (iter = 0)")
ax2.plot(x_grid, loess_rob, "-", color=COLORS["cobalt"], lw=1.8, label="Robust LOESS (iter = 3)")
ax2.set_xlabel("Predictor $x$ (-)")
ax2.set_ylabel("Contaminated response $y$ (-)")
ax2.set_xlim(-0.02, 1.02)
ax2.set_ylim(-1.25, 5.35)
ax2.legend(loc="upper right", fontsize=7.0)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "ch17_smoothers_and_robust_loess")

# %%
# Figure 2: Semiparametric additive decomposition of cleaned energy.csv (estimated calendar + smooth temp & day)
temp_grid = np.linspace(float(temp_en.min()), float(temp_en.max()), 250)
f_temp_grid = npr.spline_predict(st_cur, temp_grid) - float(st_cur["fitted"].mean())
partial_temp_obs = y_en - (Z_cal[:, 1] * beta_cal[1] + Z_cal[:, 2] * beta_cal[2]) - f_day
partial_day_obs = y_en - Z_cal @ beta_cal - f_temp

fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)

ax1.scatter(temp_en, partial_temp_obs, color=COLORS["sky"], s=8, alpha=0.65, label="Calendar/time-adjusted days")
ax1.plot(temp_grid, beta_cal[0] + f_temp_grid, color=COLORS["cobalt"], lw=1.9, label=r"Spline $\hat{\beta}_0 + \hat{f}_1(T)$")
ax1.axvline(15.0, ls=":", color="#555555", lw=1.0)
ax1.axvline(22.0, ls=":", color="#555555", lw=1.0, label=r"$15, 22\ ^\circ\mathrm{C}$ comfort zone")
ax1.set_xlabel(r"Mean outdoor temperature $T$ ($^\circ$C)")
ax1.set_ylabel("Weekend-baseline load (kWh)")
ax1.set_xlim(-12.5, 31.5)
ax1.set_ylim(210.0, 860.0)
ax1.legend(loc="upper right", fontsize=7.1)
panel_label(ax1, "(a)", x=0.04, y=0.95)

ax2.scatter(day_en, partial_day_obs, color="#bbbbbb", s=7, alpha=0.50, label="Weather/calendar residuals")
ax2.plot(day_en, f_day, color=COLORS["crimson"], lw=1.8, label=rf"Smooth $\hat{{f}}_2(\mathrm{{day}})$ ($\mathrm{{df}}={sd_init['df']:.1f}$)")
ax2.axhline(0.0, color="#777777", lw=0.8)
ax2.axvline(500.0, ls="--", color=COLORS["indigo"], lw=1.2, label="Day 500 retrofit")
ax2.set_xlabel("Calendar day index $t$ (days)")
ax2.set_ylabel("Centered time shift $\\hat{f}_2(t)$ (kWh)")
ax2.set_xlim(-10, 740)
ax2.set_ylim(-115.0, 115.0)
ax2.legend(loc="lower left", fontsize=7.1)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "ch17_energy_partial_gam")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Boundary bias vs. local linear tangent correction:** Near $x = 0$ (where $f(0) = 0$ and the slope is steep) and $x = 1$ ( $f(1) = 0.5$ ), the dash-dotted coral Nadaraya–Watson curve bends noticeably away from the dashed true curve (boundary $\operatorname{MSE}_{\mathrm{bnd}} = 0.0253$ ), whereas both local linear regression ( $\operatorname{MSE}_{\mathrm{bnd}} = 0.0061$ ) and the GCV cubic smoothing spline ( $\operatorname{df} = 7.1$, $\operatorname{MSE}_{\mathrm{bnd}} = 0.0038$ ) track the boundary slopes cleanly.
# - **Figure 1(b) — Bisquare robustness iterations in LOESS:** Ten $+3.5$ upward spikes pull non-robust LOESS (`iter=0`, dash-dotted coral) systematically above $f(x)$ ( $\operatorname{RMSE} = 0.2129$ ). Three Tukey bisquare reweighting cycles (`iter=3`, solid cobalt) assign zero weight beyond $6\ \mathrm{MAD}$ and restore $\operatorname{RMSE} = 0.0999$.
# - **Figure 2(a) — Data-estimated weather response on `energy.csv`:** After Tukey cleaning removes the seven doubled readings (`days 610..616`) and partial-linear backfitting subtracts the estimated weekday ( $+58.51\ \mathrm{kWh}$ ) and holiday ( $-83.36\ \mathrm{kWh}$ ) shifts plus $\hat{f}_2(\mathrm{day})$, the smooth spline $\hat{\beta}_0 + \hat{f}_1(T)$ discovers the physical V-shaped deadband response automatically — linear heating rise below $15\ ^\circ\mathrm{C}$, flat base load near $320\ \mathrm{kWh}$ between $15\ ^\circ\mathrm{C}$ and $22\ ^\circ\mathrm{C}$, and steep cooling rise above $22\ ^\circ\mathrm{C}$.
# - **Figure 2(b) — Nonparametric discovery of the day-500 heating retrofit:** Without telling the model that an equipment upgrade occurred on day $500$, the centered time component $\hat{f}_2(\mathrm{day})$ shifts downward across the day-500 vertical dashed line (winter level dropping by $-21.38\ \mathrm{kWh}$ on average and exceeding $-40\ \mathrm{kWh}$ during cold winter days 500 to 600), flagging a structural regime change for parametric follow-up.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Unified linear-smoother geometry:** Kernel regression, local polynomials, non-robust LOESS, and smoothing splines all take the form $\hat{\mathbf{f}} = \mathbf{S}\mathbf{y}$, enabling a single model-complexity currency $\operatorname{df} = \operatorname{tr}(\mathbf{S})$ and fast $\operatorname{GCV}$ tuning.
# - **Local linear and natural splines cure boundary bias:** Fitting local slopes ( $d = 1$ ) or enforcing zero second derivatives at boundary knots ( $f''(x_1) = f''(x_m) = 0$ ) avoids the $\mathcal{O}(h)$ edge flattening of Nadaraya–Watson averaging.
# - **Semiparametric backfitting avoids curse-of-dimensionality and oracle assumptions:** Combining parametric indicators $\mathbf{Z}\boldsymbol{\beta}$ with 1-D additive smooths $\sum_j f_j(x_j)$ retains $\mathcal{O}(n^{-4/5})$ univariate convergence rates and direct physical interpretability per variable.
#
# ### Self-Check Questions
#
# 1. **Question:** Unlike an OLS projection matrix $\mathbf{H} = \mathbf{X}(\mathbf{X}^{\top}\mathbf{X})^{-1}\mathbf{X}^{\top}$, is a smoothing-spline matrix $\mathbf{S}_{\lambda}$ idempotent ( $\mathbf{S}_{\lambda}^2 = \mathbf{S}_{\lambda}$ )?
#    **Answer:** No: for $0 < \lambda < \infty$, the eigenvalues of $\mathbf{S}_{\lambda}$ are $1, 1$ (for the unpenalized linear space $f'' = 0$ ) and $1 / (1 + \lambda \mu_k) \in (0, 1)$ for the $m - 2$ bending modes, so $\mathbf{S}_{\lambda}$ is a symmetric *shrinkage* operator ( $\mathbf{0} \prec \mathbf{S}_{\lambda}^2 \preceq \mathbf{S}_{\lambda}$ ) rather than an orthogonal projection.
#
# 2. **Question:** Why does GCV tend to under-smooth (choose too large an effective $\operatorname{df}$ ) when residuals exhibit strong positive temporal autocorrelation $\rho > 0$, as in daily building energy series?
#    **Answer:** Standard GCV assumes independent errors; positive serial correlation makes multi-day noise excursions look like genuine smooth signal to leave-one-out cross-validation because adjacent days $t - 1$ and $t + 1$ share the same correlated shock $e_t$.
#
# 3. **Question:** Why must each additive component $\hat{\mathbf{f}}_j$ be mean-centered ( $\sum_{i=1}^n \hat{f}_j(x_{ij}) = 0$ ) inside every backfitting cycle?
#    **Answer:** Without mean-centering, adding $+c$ to $f_1(x_1)$ and $-c$ to $\beta_0$ (or $f_2(x_2)$ ) leaves $y_i$ unchanged, making the intercept and additive levels non-identifiable; subtracting $\operatorname{mean}(\hat{\mathbf{f}}_j)$ assigns each component $\operatorname{df}_j - 1$ non-constant degrees of freedom above $\hat{\beta}_0$.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Smoothing autocorrelated residuals to diagnose the `energy.csv` retrofit:** Clean `energy.csv` using the exact covariate-adjusted Tukey biweight pipeline (`rb.m_estimate(X0, y0, "tukey")`, keeping `weights > 0`), fit the single-regime parametric degree-day OLS model ( $\mathrm{HDD}_{15}, \mathrm{CDD}_{22}, \mathrm{weekday}, \mathrm{holiday}$ ), and smooth its residuals against calendar `day` using (a) a moderate-df cubic smoothing spline ( $\lambda = 5 \times 10^5$ ), (b) a lightly penalized spline ( $\lambda = 10^3$ ) illustrating autocorrelation chasing, and (c) `npr.loess` (`span=0.18`). Quantify the pre- vs. post-day-500 residual shift and explain why autocorrelation causes naive GCV to under-smooth.
# 2. **100-replicate Monte Carlo boundary vs. interior MSE study:** Across $100$ simulated datasets ( $n = 100$, $x_i \sim \mathrm{Uniform}(0, 1)$, $y_i = \sin(2\pi x_i) + 0.3 \varepsilon_i$ ), compare Nadaraya–Watson ( $d = 0$, GCV bandwidth), local linear ( $d = 1$, GCV bandwidth), and GCV `npr.smoothing_spline`, reporting mean squared error against $\sin(2\pi x)$ separately on boundary points ( $x < 0.10$ or $x > 0.90$ ) and interior points ( $0.10 \le x \le 0.90$ ).
# 3. **Implement weighted Reinsch smoothing spline with tied-x pooling from scratch:** Write a self-contained pure-NumPy function `weighted_reinsch_scratch(x, y, lam, weights=None)` that sorts and pools tied $x$ values, solves $(\mathbf{R} + \lambda \mathbf{Q}^{\top}\mathbf{W}^{-1}\mathbf{Q})\boldsymbol{\gamma} = \mathbf{Q}^{\top}\bar{\mathbf{y}}$, and retains exact within-tie pure-error sum of squares in `gcv`. Verify $< 10^{-12}$ agreement of `fitted`, `df`, and `gcv` against `npr.smoothing_spline` on `temp_C` and `energy_kWh` from cleaned `energy.csv` (which contains hundreds of tied rounded temperatures).
#
# [Worked Solutions](../solutions/17_solutions.ipynb)
