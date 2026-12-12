"""Validation of engregress against statsmodels, scikit-learn, SciPy, NIST StRD certified values and the
theory itself. Run:  python docs/validate.py   (writes docs/VALIDATION.md).
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import interpolate, optimize, stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.stats import diagnostic as smd
from statsmodels.stats import stattools as smt
from statsmodels.stats.outliers_influence import variance_inflation_factor

from engregress import (
    datasets,
    diagnostics,
    glm,
    mixed,
    models,
    multivariate,
    nonlinear,
    nonparametric,
    regularized,
    resampling,
    robust,
    selection,
    transforms,
)
from engregress import errors as er
from engregress import linear as lm
from engregress import special as sf

RESULTS: list[tuple] = []
_T0 = [time.perf_counter(), None]

TIER_NAMES = {
    1: "Tier 1 — Exact Analytical Identities & NIST StRD Certified Benchmarks",
    2: "Tier 2 — External Reference Solvers (statsmodels, scikit-learn, SciPy)",
    3: "Tier 3 — Monte Carlo Coverage, Power & Fault-Injected Engineering Datasets",
}


def _infer_tier(section: str, reference: str) -> int:
    ref_l = reference.lower()
    if section == "NIST StRD certified datasets":
        return 1
    if any(
        k in ref_l
        for k in (
            "scipy",
            "statsmodels",
            "sklearn",
            "curve_fit",
            "mixedlm",
            "quantreg",
            "lowess",
            "plsregression",
        )
    ):
        return 2
    if section == "Course data" or any(
        k in ref_l
        for k in (
            "nominal",
            "simulation",
            "generating",
            "freedman",
            "contamination",
            "size and power",
            "goodness of fit",
            "agreement",
            "hc3 se",
            "normal errors",
            "search",
            "gcv",
            "efficiency",
            "approximation",
            "nonlinearity",
            "backfitting",
            "bayes factor",
            "boundary mixture",
            "leverage",
            "breakdown",
            "true 0.6",
            "sanity",
        )
    ):
        return 3
    return 1


def check(section, name, reference, value, expected, rtol=0.0, atol=0.0, tier: int | None = None):
    if section != _T0[1]:
        now = time.perf_counter()
        if _T0[1] is not None and "--timing" in sys.argv:
            print(f"  {_T0[1]}: {now - _T0[0]:.1f} s", flush=True)
        _T0[:] = [now, section]
    ok = bool(np.isclose(float(value), float(expected), rtol=rtol, atol=atol))
    tr = int(tier) if tier is not None else _infer_tier(section, reference)
    RESULTS.append((section, name, reference, float(value), float(expected), ok, tr))
    if not ok:
        print(f"FAIL: {section} | {name}: computed {value!r}, expected {expected!r}")


def maxerr(a, b):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def relerr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def R(seed):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ 1. special functions
S = "Special functions"
check(
    S,
    "F distribution function (4, 20) at 3.2",
    "scipy.stats.f.cdf",
    float(sf.f_cdf(3.2, 4, 20)),
    float(stats.f.cdf(3.2, 4, 20)),
    atol=1e-13,
)
check(
    S,
    "F upper tail (1, 5) at 50, relative",
    "scipy.stats.f.sf",
    float(sf.f_sf(50, 1, 5) / stats.f.sf(50, 1, 5)),
    1.0,
    rtol=1e-11,
)
check(
    S,
    "F quantiles (0.95; (1,10), (4,20), (10,100))",
    "scipy.stats.f.ppf",
    max(abs(sf.f_ppf(0.95, a, b) - stats.f.ppf(0.95, a, b)) for a, b in ((1, 10), (4, 20), (10, 100))),
    0,
    atol=1e-9,
)
check(
    S,
    "t quantile 0.975 with 12 df",
    "scipy.stats.t.ppf",
    sf.t_ppf(0.975, 12),
    float(stats.t.ppf(0.975, 12)),
    atol=1e-10,
)
check(
    S,
    "chi-square upper tail (3 df) at 7.81",
    "scipy.stats.chi2.sf",
    float(sf.chi2_sf(7.81, 3)),
    float(stats.chi2.sf(7.81, 3)),
    atol=1e-13,
)
check(
    S,
    "normal quantile 0.995",
    "scipy.stats.norm.ppf",
    float(sf.norm_ppf(0.995)),
    float(stats.norm.ppf(0.995)),
    atol=1e-13,
)

# ------------------------------------------------------------------ 2. NIST certified
S = "NIST StRD certified datasets"
nr = models.norris()
rN = lm.fit(lm.design(nr["x"]), nr["y"])
check(
    S,
    "Norris: intercept",
    "NIST certified -0.262323073774029",
    float(rN["coef"][0]),
    nr["certified"]["coef"][0],
    atol=1e-9,
)
check(
    S, "Norris: slope", "NIST certified 1.00211681802045", float(rN["coef"][1]), nr["certified"]["coef"][1], rtol=1e-12
)
check(
    S,
    "Norris: standard deviations of both coefficients",
    "NIST certified",
    relerr(rN["se"], nr["certified"]["se"]),
    0,
    atol=1e-10,
)
check(
    S,
    "Norris: residual standard deviation",
    "NIST certified 0.884796396144373",
    rN["sigma"],
    nr["certified"]["sigma"],
    rtol=1e-12,
)
check(S, "Norris: R-squared", "NIST certified 0.999993745883712", rN["r2"], nr["certified"]["r2"], atol=1e-12)
lg = models.longley()
rL = lm.fit(lm.add_constant(lg["X"]), lg["y"])
check(
    S,
    "Longley (higher difficulty): all seven coefficients, relative",
    "NIST certified",
    relerr(rL["coef"], lg["certified"]["coef"]),
    0,
    atol=1e-9,
)
check(
    S, "Longley: standard deviations, relative", "NIST certified", relerr(rL["se"], lg["certified"]["se"]), 0, atol=1e-9
)
check(S, "Longley: residual SD", "NIST certified 304.854073561965", rL["sigma"], lg["certified"]["sigma"], rtol=1e-11)
check(S, "Longley: R-squared", "NIST certified 0.995479004577296", rL["r2"], lg["certified"]["r2"], atol=1e-12)
check(
    S,
    "Longley: the normal-equations solve loses digits (max relative error > 1e-9)",
    "conditioning",
    float(
        relerr(
            np.linalg.solve(
                lm.add_constant(lg["X"]).T @ lm.add_constant(lg["X"]), lm.add_constant(lg["X"]).T @ lg["y"]
            ),
            lg["certified"]["coef"],
        )
        > 1e-9
    ),
    1,
)
check(
    S,
    "Longley: scaled condition number > 1000",
    "Belsley",
    float(diagnostics.condition_number(lm.add_constant(lg["X"]))["kappa"] > 1000),
    1,
)
hd = models.hald()
rH = lm.fit(lm.add_constant(hd["X"]), hd["y"])
check(S, "Hald cement: R-squared of the four-variable model", "Draper & Smith 0.9824", rH["r2"], 0.9824, atol=5e-4)
check(
    S,
    "Hald cement: VIF of x2 and x4 exceed 100 (x1+x2+x3+x4 ~ 98)",
    "known collinearity",
    float(np.all(diagnostics.vif(lm.add_constant(hd["X"]))[[2, 4]] > 100)),
    1,
)
an = models.anscombe()
fits = [lm.fit(lm.design(an[f"x{k}"]), an[f"y{k}"]) for k in (1, 2, 3, 4)]
check(
    S,
    "Anscombe: four datasets, same slope 0.500 to 3 decimals",
    "Anscombe (1973)",
    float(np.ptp([f["coef"][1] for f in fits])),
    0,
    atol=1.5e-3,
)
check(
    S,
    "Anscombe: same R-squared 0.67 to 2 decimals",
    "Anscombe (1973)",
    float(np.ptp([f["r2"] for f in fits])),
    0,
    atol=0.01,
)
check(
    S, "Anscombe IV: one point carries all the leverage (h = 1)", "design", float(fits[3]["hat"].max()), 1.0, atol=1e-12
)

# ------------------------------------------------------------------ 3. linear model inference
S = "Linear model inference"
g = R(1)
n = 80
x1, x2 = g.normal(size=n), g.normal(size=n)
cat = g.choice(["a", "b", "c"], n)
D, lev = lm.dummies(cat)
y = 1 + 2 * x1 - 0.5 * x2 + 0.8 * D[:, 0] + g.normal(size=n) * 0.7
X = lm.design(x1, x2, D)
r = lm.fit(X, y)
m = sm.OLS(y, X).fit()
check(S, "coefficients", "statsmodels OLS", maxerr(r["coef"], m.params), 0, atol=1e-12)
check(S, "standard errors", "statsmodels OLS", maxerr(r["se"], m.bse), 0, atol=1e-12)
check(S, "t statistics and p-values", "statsmodels OLS", maxerr(r["p"], m.pvalues), 0, atol=1e-12)
check(S, "95 % confidence intervals", "statsmodels OLS", maxerr(r["ci"], m.conf_int()), 0, atol=1e-10)
check(
    S,
    "R-squared, adjusted R-squared",
    "statsmodels OLS",
    abs(r["r2"] - m.rsquared) + abs(r["adj_r2"] - m.rsquared_adj),
    0,
    atol=1e-12,
)
check(
    S,
    "F statistic and its p-value",
    "statsmodels OLS",
    abs(r["f"] - m.fvalue) + abs(r["f_p"] - m.f_pvalue),
    0,
    atol=1e-9,
)
check(
    S,
    "log-likelihood, AIC, BIC",
    "statsmodels OLS",
    abs(r["loglik"] - m.llf) + abs(r["aic"] - m.aic) + abs(r["bic"] - m.bic),
    0,
    atol=1e-9,
)
check(
    S,
    "hat-matrix diagonal",
    "statsmodels OLSInfluence",
    maxerr(r["hat"], m.get_influence().hat_matrix_diag),
    0,
    atol=1e-12,
)
pr = lm.predict(r, X[:5])
sp_ = m.get_prediction(X[:5]).summary_frame()
check(
    S,
    "confidence band for the mean",
    "statsmodels get_prediction",
    maxerr(pr["ci"], sp_[["mean_ci_lower", "mean_ci_upper"]].to_numpy()),
    0,
    atol=1e-10,
)
check(
    S,
    "prediction band for a new observation",
    "statsmodels get_prediction",
    maxerr(pr["pi"], sp_[["obs_ci_lower", "obs_ci_upper"]].to_numpy()),
    0,
    atol=1e-10,
)
red = lm.fit(X[:, :3], y)
nf = lm.nested_f(red, r)
cmp_ = m.compare_f_test(sm.OLS(y, X[:, :3]).fit())
check(
    S,
    "nested-model F test",
    "statsmodels compare_f_test",
    abs(nf["F"] - cmp_[0]) + abs(nf["p"] - cmp_[1]),
    0,
    atol=1e-10,
)
Rm = np.zeros((2, X.shape[1]))
Rm[0, 1], Rm[1, 3] = 1, 1
lh = lm.linear_hypothesis(r, Rm)
check(
    S,
    "general linear hypothesis R b = 0",
    "statsmodels f_test",
    abs(lh["F"] - float(m.f_test(Rm).fvalue)),
    0,
    atol=1e-10,
)
ct = lm.contrast(r, [0, 1, 1, 0, 0])
tt = m.t_test([0, 1, 1, 0, 0])
check(
    S,
    "contrast c'b: estimate, se, t",
    "statsmodels t_test",
    abs(ct["estimate"] - float(np.ravel(tt.effect)[0]))
    + abs(ct["se"] - float(np.ravel(tt.sd)[0]))
    + abs(ct["t"] - float(np.ravel(tt.tvalue)[0])),
    0,
    atol=1e-10,
)
import statsmodels.formula.api as smf  # noqa: E402

df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "cat": cat})
a1 = sm.stats.anova_lm(smf.ols("y ~ C(cat) + x1 + x2", df).fit(), typ=1)
a2 = lm.anova(X, y, ["cat", "x1", "x2"], groups=[[3, 4], [1], [2]])
check(
    S,
    "sequential ANOVA sums of squares (factor, x1, x2, residual)",
    "statsmodels anova_lm typ=1",
    maxerr([row["ss"] for row in a2["table"]], a1["sum_sq"].to_numpy()),
    0,
    atol=1e-8,
)
check(
    S,
    "sequential ANOVA F and p for the factor",
    "statsmodels anova_lm",
    abs(a2["table"][0]["F"] - a1["F"].iloc[0]) + abs(a2["table"][0]["p"] - a1["PR(>F)"].iloc[0]),
    0,
    atol=1e-8,
)
w = g.uniform(0.5, 2, n)
rw = lm.wls(X, y, w)
mw = sm.WLS(y, X, weights=w).fit()
check(
    S,
    "weighted least squares coefficients and se",
    "statsmodels WLS",
    maxerr(rw["coef"], mw.params) + maxerr(rw["se"], mw.bse),
    0,
    atol=1e-12,
)
check(
    S,
    "weighted least squares centered R-squared, log-likelihood, AIC, BIC",
    "statsmodels WLS",
    abs(rw["r2"] - mw.rsquared)
    + abs(rw["loglik"] - mw.llf)
    + abs(rw["aic"] - mw.aic)
    + abs(rw["bic"] - mw.bic),
    0,
    atol=1e-9,
)
check(
    S,
    "orthogonal polynomial columns are orthonormal",
    "QR",
    maxerr(lm.polynomial(x1, 3, orthogonal=True).T @ lm.polynomial(x1, 3, orthogonal=True), np.eye(3)),
    0,
    atol=1e-12,
)


def _slope_covered(k):
    xx = R(k).normal(size=15)
    rr = lm.fit(lm.design(xx), 1 + 2 * xx + R(20_000 + k).normal(size=15))
    return rr["ci"][1, 0] <= 2 <= rr["ci"][1, 1]


check(
    S,
    "coverage of 95 % intervals for a slope over 2000 simulated datasets (n = 15)",
    "nominal",
    float(np.mean([_slope_covered(k) for k in range(2000)])),
    0.95,
    atol=0.012,
)


def _pi_covered(k):
    xx = R(k).normal(size=20)
    rr = lm.fit(lm.design(xx), 1 + 2 * xx + R(30_000 + k).normal(size=20))
    pi = lm.predict(rr, [[1.0, 0.5]])["pi"][0]
    return pi[0] <= 2.0 + R(40_000 + k).normal() <= pi[1]


check(
    S,
    "prediction-interval coverage for a new point (2000 simulations)",
    "nominal",
    float(np.mean([_pi_covered(k) for k in range(2000)])),
    0.95,
    atol=0.012,
)

# ------------------------------------------------------------------ 4. diagnostics
S = "Diagnostics"
g = R(2)
n = 70
x1 = g.normal(size=n)
x2 = 0.8 * x1 + 0.3 * g.normal(size=n)
y = 1 + 2 * x1 - 0.5 * x2 + g.normal(size=n) * (0.5 + 0.5 * np.abs(x1))
X = lm.design(x1, x2)
r = lm.fit(X, y)
m = sm.OLS(y, X).fit()
inf = m.get_influence()
res = diagnostics.residuals(r)
infl = diagnostics.influence(r)
check(
    S,
    "internally studentised residuals",
    "statsmodels resid_studentized_internal",
    maxerr(res["standardized"], inf.resid_studentized_internal),
    0,
    atol=1e-12,
)
check(
    S,
    "externally studentised residuals",
    "statsmodels resid_studentized_external",
    maxerr(res["studentized_external"], inf.resid_studentized_external),
    0,
    atol=1e-12,
)
check(S, "Cook's distance", "statsmodels cooks_distance", maxerr(infl["cooks_d"], inf.cooks_distance[0]), 0, atol=1e-12)
check(S, "DFFITS", "statsmodels dffits", maxerr(infl["dffits"], inf.dffits[0]), 0, atol=1e-12)
check(S, "DFBETAS", "statsmodels dfbetas", maxerr(infl["dfbetas"], inf.dfbetas), 0, atol=1e-12)
check(
    S,
    "PRESS residuals equal leave-one-out prediction errors (refit check)",
    "definition",
    maxerr(res["press"][:10], [y[i] - X[i] @ lm.fit(np.delete(X, i, 0), np.delete(y, i))["coef"] for i in range(10)]),
    0,
    atol=1e-10,
)
check(
    S,
    "variance inflation factors",
    "statsmodels variance_inflation_factor",
    maxerr(diagnostics.vif(X)[1:], [variance_inflation_factor(X, j) for j in (1, 2)]),
    0,
    atol=1e-10,
)
check(
    S,
    "unscaled condition number",
    "statsmodels condition_number",
    diagnostics.condition_number(X, scale=False)["kappa"],
    float(m.condition_number),
    rtol=1e-10,
)
av = diagnostics.added_variable(X, y, 1)
check(
    S,
    "added-variable slope equals the coefficient",
    "Frisch-Waugh-Lovell",
    av["slope"],
    float(r["coef"][1]),
    atol=1e-12,
)
bp = diagnostics.breusch_pagan(r)
check(
    S,
    "Breusch-Pagan LM and p",
    "statsmodels het_breuschpagan",
    abs(bp["LM"] - smd.het_breuschpagan(m.resid, X)[0]) + abs(bp["p"] - smd.het_breuschpagan(m.resid, X)[1]),
    0,
    atol=1e-10,
)
check(
    S,
    "White's test LM",
    "statsmodels het_white",
    diagnostics.white(r)["LM"],
    float(smd.het_white(m.resid, X)[0]),
    atol=1e-9,
)
check(
    S,
    "Durbin-Watson",
    "statsmodels durbin_watson",
    diagnostics.durbin_watson(r["resid"]),
    float(smt.durbin_watson(m.resid)),
    atol=1e-12,
)
check(
    S,
    "Breusch-Godfrey LM (2 lags)",
    "statsmodels acorr_breusch_godfrey",
    diagnostics.breusch_godfrey(r, 2)["LM"],
    float(smd.acorr_breusch_godfrey(m, nlags=2, result_object=False)[0]),
    atol=1e-9,
)
check(
    S,
    "Jarque-Bera",
    "statsmodels jarque_bera",
    diagnostics.jarque_bera(r["resid"])["JB"],
    float(smt.jarque_bera(m.resid)[0]),
    atol=1e-9,
)
check(
    S,
    "RESET (powers 2, 3) F statistic",
    "statsmodels linear_reset",
    diagnostics.reset(r)["F"],
    float(smd.linear_reset(m, power=3, use_f=True).fvalue),
    atol=1e-9,
)
check(
    S,
    "Shapiro-Francia W' equals the squared Q-Q correlation",
    "definition",
    diagnostics.shapiro_francia(r["resid"])["W"],
    float(np.corrcoef(diagnostics.qq(r["resid"])["theoretical"], np.sort(r["resid"]))[0, 1] ** 2),
    atol=1e-12,
)
pr_ = diagnostics.press(r)
check(S, "predicted R-squared = 1 - PRESS/TSS", "definition", pr_["pred_r2"], 1 - pr_["press"] / r["tss"], atol=1e-12)
check(
    S,
    "Breusch-Pagan on |x1| rejects for sd = 0.5 + 0.5|x1| (p < 0.01) and not on homoscedastic data (p > 0.01)",
    "size and power",
    float(
        diagnostics.breusch_pagan(r, lm.design(np.abs(x1)))["p"] < 0.01
        and diagnostics.breusch_pagan(lm.fit(X, 1 + 2 * x1 + R(3).normal(size=n)), lm.design(np.abs(x1)))["p"] > 0.01
    ),
    1,
)

# ------------------------------------------------------------------ 5. non-spherical errors
S = "Heteroscedasticity and autocorrelation"
for k in ("HC0", "HC1", "HC2", "HC3"):
    check(
        S,
        f"{k} standard errors",
        f"statsmodels get_robustcov_results('{k}')",
        maxerr(er.hc(r, k)["se"], m.get_robustcov_results(k).bse),
        0,
        atol=1e-12,
    )
ac = models.autocorrelated(150, R(4), rho=0.6)
Xa = lm.design(ac["x"])
ra = lm.fit(Xa, ac["y"])
ma = sm.OLS(ac["y"], Xa).fit()
check(
    S,
    "Newey-West HAC (4 lags) standard errors",
    "statsmodels HAC maxlags=4",
    maxerr(er.hac(ra, 4)["se"], ma.get_robustcov_results("HAC", maxlags=4, use_correction=False).bse),
    0,
    atol=1e-12,
)
Sig = er.ar1_covariance(150, 0.6)
rg_ = er.gls(Xa, ac["y"], Sig)
mg = sm.GLS(ac["y"], Xa, sigma=Sig).fit()
check(
    S,
    "GLS with the true AR(1) covariance: coefficients and se",
    "statsmodels GLS",
    maxerr(rg_["coef"], mg.params) + maxerr(rg_["se"], mg.bse),
    0,
    atol=1e-10,
)
check(
    S,
    "GLS centered R-squared and Gaussian log-likelihood",
    "statsmodels GLS",
    abs(rg_["r2"] - mg.rsquared) + abs(rg_["loglik"] - mg.llf),
    0,
    atol=1e-8,
)
co = er.cochrane_orcutt(Xa, ac["y"])
check(S, "Cochrane-Orcutt estimate of rho", "true 0.6 (n = 150)", co["rho"], 0.6, atol=0.15)
check(
    S,
    "... OLS se of the slope is too small under positive autocorrelation (GLS se / OLS se > 1.5)",
    "theory",
    float(rg_["se"][1] / ra["se"][1] > 1.5),
    1,
)
dw_ = diagnostics.durbin_watson(ra["resid"])
check(S, "Durbin-Watson ~ 2(1 - rho)", "approximation", dw_, 2 * (1 - co["rho"]), atol=0.15)
het = models.heteroscedastic(300, R(5))
Xh = lm.design(het["x"])
rh = lm.fit(Xh, het["y"])
cover_ols = np.mean(
    [
        (lambda rr: rr["ci"][1, 0] <= 2 <= rr["ci"][1, 1])(lm.fit(lm.design(d["x"]), d["y"]))
        for d in (models.heteroscedastic(60, R(100 + k)) for k in range(1000))
    ]
)
cover_hc3 = np.mean(
    [
        (lambda rr: er.hc(rr, "HC3")["ci"][1, 0] <= 2 <= er.hc(rr, "HC3")["ci"][1, 1])(
            lm.fit(lm.design(d["x"]), d["y"])
        )
        for d in (models.heteroscedastic(60, R(100 + k)) for k in range(1000))
    ]
)
check(
    S,
    "under heteroscedasticity the OLS interval undercovers (< 0.92) ...",
    "simulation, 1000 datasets of n = 60",
    float(cover_ols < 0.92),
    1,
)
check(S, "... while the HC3 interval is close to nominal", "simulation", cover_hc3, 0.95, atol=0.025)
fw = er.feasible_wls(Xh, het["y"])
check(
    S,
    "feasible WLS slope se below the honest (HC3) OLS se",
    "efficiency",
    float(fw["se"][1] < er.hc(rh, "HC3")["se"][1]),
    1,
)

# ------------------------------------------------------------------ 6. transformations
S = "Transformations and bases"
g = R(6)
xb = np.sort(g.uniform(0, 10, 150))
yb = np.exp(0.3 * xb + 0.2 * g.normal(size=150))
bc = transforms.box_cox_search(lm.design(xb), yb)
check(
    S,
    "Box-Cox profile likelihood chooses lambda near 0 for log-normal errors",
    "generating model",
    bc["lambda"],
    0.0,
    atol=0.1,
)
check(S, "... and the 95 % interval contains 0", "profile likelihood", float(bc["ci"][0] <= 0 <= bc["ci"][1]), 1)
check(
    S,
    "Box-Cox transform at lambda = 0.5",
    "scipy.stats.boxcox",
    maxerr(transforms.box_cox(yb, 0.5), stats.boxcox(yb, 0.5)),
    0,
    atol=1e-10,
)
check(
    S,
    "Box-Cox log-likelihood at lambda",
    "scipy.stats.boxcox_llf (intercept-only model)",
    transforms.box_cox_loglik(np.ones((150, 1)), yb, 0.3),
    float(stats.boxcox_llf(0.3, yb)),
    atol=1e-8,
)
kn = [2, 4, 6, 8]
B = transforms.bspline(xb, kn, 3, boundary=(0, 10))
t_ = np.r_[[0] * 4, kn, [10] * 4]
check(
    S,
    "cubic B-spline basis",
    "scipy.interpolate.BSpline.design_matrix",
    maxerr(B, interpolate.BSpline.design_matrix(xb, t_, 3).toarray()),
    0,
    atol=1e-12,
)
check(S, "B-spline columns sum to one", "partition of unity", maxerr(B.sum(axis=1), 1), 0, atol=1e-12)
N = transforms.natural_spline(xb, [2.5, 5, 7.5], boundary=(0, 10))
Nout = transforms.natural_spline(np.array([10.5, 11.0, 11.5, 12.0]), [2.5, 5, 7.5], boundary=(0, 10))
check(
    S,
    "natural spline has K + 1 columns and is linear beyond the boundary knot",
    "construction",
    float(N.shape[1] == 4 and maxerr(np.diff(Nout, 2, axis=0), 0) < 1e-8),
    1,
)
rsN = lm.fit(lm.add_constant(N), np.sin(xb))
rsB = lm.fit(np.column_stack([np.ones(150), B[:, 1:]]), np.sin(xb))
check(S, "spline bases fit sin(x) with small residual (B-spline, 4 knots)", "approximation", rsB["sigma"], 0, atol=0.05)
check(
    S,
    "natural spline with 3 knots fits sin(x) less well than the richer B-spline",
    "fewer degrees of freedom",
    float(rsN["sigma"] > rsB["sigma"]),
    1,
)
check(
    S,
    "logit and expit are inverses",
    "definition",
    maxerr(transforms.expit(transforms.logit([0.1, 0.5, 0.9])), [0.1, 0.5, 0.9]),
    0,
    atol=1e-12,
)

# ------------------------------------------------------------------ 7. selection
S = "Model selection"
g = R(7)
Xs = g.normal(size=(120, 6))
ys = 1 + Xs[:, 0] + 0.6 * Xs[:, 2] + g.normal(size=120)
Xd = lm.add_constant(Xs)
bs = selection.best_subset(Xd, ys, "bic")
check(
    S,
    "best subset by BIC keeps the two true predictors and at most one spurious one",
    "generating model",
    float({1, 3} <= set(bs["best"]["columns"]) and len(bs["best"]["columns"]) <= 4),
    1,
)
check(
    S,
    "Mallows' Cp of the full model equals p",
    "identity",
    float([d for d in bs["all"] if d["size"] == 6][0]["cp"]),
    7.0,
    atol=1e-10,
)
check(
    S,
    "stepwise (both directions, AIC) agrees with best subset by AIC",
    "two searches",
    float(selection.stepwise(Xd, ys, "aic")["columns"] == selection.best_subset(Xd, ys, "aic")["best"]["columns"]),
    1,
)
lo = selection.loocv(Xd, ys)
refit = np.array([ys[i] - Xd[i] @ lm.fit(np.delete(Xd, i, 0), np.delete(ys, i))["coef"] for i in range(120)])
check(
    S, "LOOCV from PRESS equals explicit leave-one-out refits", "identity", maxerr(lo["errors"], refit), 0, atol=1e-10
)
cv = selection.cross_validate(Xd, ys, 10, R(8))
check(S, "10-fold CV MSE is near sigma^2 (1 + p/n)", "theory", cv["mse"], 1.0 * (1 + 7 / 120), rtol=0.25)
true_f = lambda t: np.sin(2 * np.pi * t)  # noqa: E731
grid = np.linspace(0, 1, 50)


def poly_fit(deg):
    return lambda xx, yy, xg: (
        lm.add_constant(lm.polynomial(xg, deg)) @ lm.fit(lm.add_constant(lm.polynomial(xx, deg)), yy)["coef"]
    )


bv1 = selection.bias_variance(true_f, grid, poly_fit(1), 40, 0.3, 200, R(9))
bv9 = selection.bias_variance(true_f, grid, poly_fit(9), 40, 0.3, 200, R(9))
check(
    S,
    "bias-variance: a line has large bias, a degree-9 polynomial large variance",
    "simulation",
    float(bv1["mean_bias2"] > bv9["mean_bias2"] and bv9["mean_variance"] > bv1["mean_variance"]),
    1,
)
check(
    S,
    "one-SE rule picks a model no larger than the minimum-CV model",
    "definition",
    float(selection.one_se_rule([1, 2, 3, 4], [2.0, 1.0, 0.9, 0.95], [0.1, 0.1, 0.1, 0.1]) <= 3),
    1,
)


def _noise_selection_rejects(k):
    Xn_ = lm.add_constant(R(500 + k).normal(size=(40, 8)))
    yn_ = R(600 + k).normal(size=40)
    cols = selection.best_subset(Xn_, yn_, "aic")["best"]["columns"]
    return len(cols) > 1 and lm.fit(Xn_[:, cols], yn_)["f_p"] < 0.05


sel_bias = np.mean([_noise_selection_rejects(k) for k in range(150)])
check(
    S,
    "selection bias: after choosing the best subset of pure-noise predictors, the F test rejects far more than 5 %",
    "Freedman's paradox",
    float(sel_bias > 0.2),
    1,
)

# ------------------------------------------------------------------ 8. regularisation
S = "Regularised regression"
g = R(10)
Xr = g.normal(size=(200, 8))
Xr[:, 1] = 0.9 * Xr[:, 0] + 0.3 * g.normal(size=200)
yr = 3 * Xr[:, 0] - 2 * Xr[:, 2] + g.normal(size=200)
Xz = (Xr - Xr.mean(0)) / Xr.std(0)
check(
    S,
    "ridge coefficients (standardised scale, lambda = 5)",
    "sklearn Ridge(alpha=5)",
    maxerr(regularized.ridge(Xr, yr, 5.0)["coef_std"], Ridge(alpha=5.0).fit(Xz, yr).coef_),
    0,
    atol=1e-12,
)
check(
    S,
    "ridge at lambda = 0 equals OLS",
    "limit",
    maxerr(regularized.ridge(Xr, yr, 0.0)["coef"], lm.fit(lm.add_constant(Xr), yr)["coef"]),
    0,
    atol=1e-10,
)
check(
    S,
    "ridge effective degrees of freedom (1 intercept + shrunk slopes) decrease with lambda",
    "tr(H_full)",
    float(1.0 < regularized.ridge(Xr, yr, 50.0)["df"] < regularized.ridge(Xr, yr, 5.0)["df"] < 9.0),
    1,
)
check(
    S,
    "lasso coefficients (lambda = 0.1)",
    "sklearn Lasso(alpha=0.1)",
    maxerr(
        regularized.lasso(Xr, yr, 0.1, tol=1e-14)["coef_std"],
        Lasso(alpha=0.1, tol=1e-12, max_iter=100_000).fit(Xz, yr).coef_,
    ),
    0,
    atol=1e-8,
)
check(
    S,
    "elastic net coefficients (lambda = 0.1, alpha = 0.5)",
    "sklearn ElasticNet",
    maxerr(
        regularized.elastic_net(Xr, yr, 0.1, 0.5, tol=1e-14)["coef_std"],
        ElasticNet(alpha=0.1, l1_ratio=0.5, tol=1e-12, max_iter=100_000).fit(Xz, yr).coef_,
    ),
    0,
    atol=1e-5,
)
check(
    S,
    "1.001 lambda_max zeroes every coefficient and 0.99 lambda_max does not",
    "KKT conditions",
    float(
        regularized.lasso(Xr, yr, 1.001 * regularized.lambda_max(Xr, yr))["n_nonzero"] == 0
        and regularized.lasso(Xr, yr, 0.99 * regularized.lambda_max(Xr, yr))["n_nonzero"] >= 1
    ),
    1,
)
pth = regularized.path(Xr, yr, n_lams=30)
check(
    S,
    "the lasso path is monotone in the number of nonzero coefficients at the start (0 then 1)",
    "path",
    float(np.sum(pth["coefs"][0, 1:] != 0) == 0 and np.sum(pth["coefs"][1, 1:] != 0) >= 1),
    1,
)
cvp = regularized.cv_penalty(Xr, yr, pth["lams"], k=5, rng=R(11))
check(
    S,
    "CV picks a lambda whose lasso keeps the two true predictors",
    "generating model",
    float(np.all(regularized.lasso(Xr, yr, cvp["lam_1se"])["coef"][[1, 3]] != 0)),
    1,
)
check(
    S, "ridge GCV minimum lies inside the grid", "search", float(1e-4 < regularized.ridge_gcv(Xr, yr)["lam"] < 1e4), 1
)

# ------------------------------------------------------------------ 9. robust and quantile
S = "Robust and quantile regression"
cont = models.contaminated(100, R(12), n_outliers=5, shift=20)
Xc = lm.design(cont["x"])
hub = robust.m_estimate(Xc, cont["y"], "huber")
smh = sm.RLM(cont["y"], Xc, M=sm.robust.norms.HuberT()).fit()
check(S, "Huber M-estimates", "statsmodels RLM HuberT", maxerr(hub["coef"], smh.params), 0, atol=5e-3)
check(
    S,
    "Huber standard errors (H1 degrees-of-freedom denominator n - p)",
    "statsmodels RLM",
    relerr(hub["se"], smh.bse),
    0,
    atol=5e-3,
)
tuk = robust.m_estimate(Xc, cont["y"], "tukey")
smt_ = sm.RLM(cont["y"], Xc, M=sm.robust.norms.TukeyBiweight()).fit()
check(S, "Tukey biweight M-estimates", "statsmodels RLM TukeyBiweight", maxerr(tuk["coef"], smt_.params), 0, atol=5e-3)
check(
    S,
    "robust slope within 0.05 of the truth while OLS is off by > 0.1",
    "contamination (5 of 100 shifted by 20)",
    float(abs(tuk["coef"][1] - 2) < 0.05 and abs(lm.fit(Xc, cont["y"])["coef"][1] - 2) > 0.1),
    1,
)
check(
    S,
    "Tukey weights of the five outliers are zero",
    "redescending psi",
    float(np.max(tuk["weights"][cont["outliers"]])),
    0,
    atol=1e-12,
)
for tau in (0.25, 0.5, 0.9):
    check(
        S,
        f"quantile regression tau = {tau} (Hunter-Lange continuation MM)",
        "statsmodels QuantReg",
        maxerr(robust.quantile(Xc, cont["y"], tau)["coef"], QuantReg(cont["y"], Xc).fit(q=tau).params),
        0,
        atol=5e-4,
    )
ts_ = robust.theil_sen(cont["x"], cont["y"])
check(
    S,
    "Theil-Sen slope",
    "scipy.stats.theilslopes",
    ts_["slope"],
    float(stats.theilslopes(cont["y"], cont["x"])[0]),
    atol=1e-12,
)
lev = models.contaminated(100, R(13), n_outliers=3, shift=30, leverage=True)
Xl = lm.design(lev["x"])
check(
    S,
    "three high-leverage outliers pull the OLS slope by more than 0.3",
    "leverage",
    float(abs(lm.fit(Xl, lev["y"])["coef"][1] - 2) > 0.3),
    1,
)
check(
    S,
    "Theil-Sen resists three leverage points (slope within 0.1)",
    "breakdown 29 %",
    robust.theil_sen(lev["x"], lev["y"])["slope"],
    2.0,
    atol=0.1,
)

# ------------------------------------------------------------------ 10. resampling
S = "Resampling inference"
g = R(14)
xr_ = g.normal(size=60)
yr_ = 1 + 2 * xr_ + g.normal(size=60)
Xq = lm.design(xr_)
bp_ = resampling.bootstrap(Xq, yr_, 2000, g, "pairs")
check(
    S,
    "pairs-bootstrap se of the slope vs OLS se (homoscedastic data)",
    "agreement",
    bp_["se"][1],
    float(lm.fit(Xq, yr_)["se"][1]),
    rtol=0.15,
)
br_ = resampling.bootstrap(Xq, yr_, 2000, g, "residual")
check(S, "residual-bootstrap se of the slope", "OLS se", br_["se"][1], float(lm.fit(Xq, yr_)["se"][1]), rtol=0.15)
hx = models.heteroscedastic(80, R(15))
Xhx = lm.design(hx["x"])
bw = resampling.bootstrap(Xhx, hx["y"], 2000, R(16), "wild")
check(
    S,
    "wild-bootstrap se under heteroscedasticity agrees with HC3",
    "HC3 se",
    bw["se"][1],
    float(er.hc(lm.fit(Xhx, hx["y"]), "HC3")["se"][1]),
    rtol=0.2,
)
pci = resampling.percentile_ci(bp_["coef"])
check(
    S,
    "percentile interval contains the OLS estimate",
    "sanity",
    float(pci[1, 0] < lm.fit(Xq, yr_)["coef"][1] < pci[1, 1]),
    1,
)
bca = resampling.bca_ci(bp_["coef"], bp_["estimate"], resampling.jackknife(Xq, yr_))
check(
    S,
    "BCa interval width close to the percentile interval's for a near-symmetric statistic",
    "theory",
    float((bca[1, 1] - bca[1, 0]) / (pci[1, 1] - pci[1, 0])),
    1.0,
    atol=0.15,
)


def _boot_covered(k):
    xx = R(k).normal(size=40)
    yy = 1 + 2 * xx + R(50_000 + k).normal(size=40)
    c = resampling.percentile_ci(resampling.bootstrap(lm.design(xx), yy, 300, R(60_000 + k))["coef"])
    return c[1, 0] <= 2 <= c[1, 1]


cover = np.mean([_boot_covered(k) for k in range(300)])
check(
    S,
    "bootstrap percentile intervals: coverage over 300 datasets",
    "nominal (slightly low at n = 40)",
    cover,
    0.95,
    atol=0.04,
)
pt = resampling.permutation_test(Xq, yr_, 1, 400, R(17))
check(S, "permutation p-value for a strong effect is at the minimum", "theory", pt["p"], 1 / 401, atol=1e-12)
pt0 = resampling.permutation_test(lm.design(R(18).normal(size=50)), R(19).normal(size=50), 1, 400, R(20))
check(S, "permutation p-value for a null effect is large", "theory", float(pt0["p"] > 0.05), 1)
bpred = resampling.bootstrap_prediction(Xq, yr_, [[1.0, 0.5]], 1000, R(21))
check(
    S,
    "bootstrap prediction interval agrees with the t interval",
    "normal errors",
    maxerr(bpred["pi"][0], lm.predict(lm.fit(Xq, yr_), [[1.0, 0.5]])["pi"][0]),
    0,
    atol=0.3,
)

# ------------------------------------------------------------------ 11. GLM
S = "Generalised linear models"
g = R(22)
n = 400
x1, x2 = g.normal(size=n), g.normal(size=n)
Xg = lm.design(x1, x2)
pb = 1 / (1 + np.exp(-(0.3 + 1.2 * x1 - 0.8 * x2)))
yb = (g.random(n) < pb).astype(float)
rb_ = glm.fit(Xg, yb, "binomial")
mb = sm.GLM(yb, Xg, family=sm.families.Binomial()).fit()
check(S, "logistic regression coefficients", "statsmodels GLM Binomial", maxerr(rb_["coef"], mb.params), 0, atol=1e-10)
check(S, "logistic standard errors", "statsmodels", maxerr(rb_["se"], mb.bse), 0, atol=1e-6)
check(
    S,
    "logistic deviance, null deviance, log-likelihood, AIC",
    "statsmodels",
    abs(rb_["deviance"] - mb.deviance)
    + abs(rb_["null_deviance"] - mb.null_deviance)
    + abs(rb_["loglik"] - mb.llf)
    + abs(rb_["aic"] - mb.aic),
    0,
    atol=1e-8,
)
check(
    S,
    "logistic deviance residuals",
    "statsmodels resid_deviance",
    maxerr(rb_["resid_deviance"], mb.resid_deviance),
    0,
    atol=1e-8,
)
check(
    S,
    "probit coefficients",
    "statsmodels Binomial(Probit)",
    maxerr(
        glm.fit(Xg, yb, "binomial", "probit")["coef"],
        sm.GLM(yb, Xg, family=sm.families.Binomial(sm.families.links.Probit())).fit().params,
    ),
    0,
    atol=1e-6,
)
mu_p = np.exp(1 + 0.5 * x1)
yp = g.poisson(mu_p).astype(float)
rp = glm.fit(Xg, yp, "poisson")
mp = sm.GLM(yp, Xg, family=sm.families.Poisson()).fit()
check(
    S,
    "Poisson regression coefficients and se",
    "statsmodels GLM Poisson",
    maxerr(rp["coef"], mp.params) + maxerr(rp["se"], mp.bse),
    0,
    atol=1e-9,
)
check(
    S,
    "Poisson deviance and Pearson chi-square",
    "statsmodels",
    abs(rp["deviance"] - mp.deviance) + abs(rp["pearson_chi2"] - mp.pearson_chi2),
    0,
    atol=1e-8,
)
check(S, "Poisson dispersion near 1 for Poisson data", "theory", rp["dispersion"], 1.0, atol=0.15)
off = np.log(g.uniform(1, 3, n))
yo = g.poisson(np.exp(off + 1 + 0.5 * x1)).astype(float)
check(
    S,
    "Poisson with offset",
    "statsmodels offset",
    maxerr(
        glm.fit(Xg, yo, "poisson", offset=off)["coef"],
        sm.GLM(yo, Xg, family=sm.families.Poisson(), offset=off).fit().params,
    ),
    0,
    atol=1e-9,
)
ynb = g.negative_binomial(2.0, 2.0 / (2.0 + mu_p)).astype(float)
rnb = glm.fit(Xg, ynb, "negbin")
from statsmodels.discrete.discrete_model import NegativeBinomial  # noqa: E402

mnb = NegativeBinomial(ynb, Xg).fit(disp=0)
check(
    S,
    "negative binomial coefficients (theta estimated)",
    "statsmodels NegativeBinomial",
    maxerr(rnb["coef"], mnb.params[:3]),
    0,
    atol=1e-4,
)
check(S, "negative binomial theta = 1/alpha", "statsmodels", rnb["theta"], 1 / float(mnb.params[3]), rtol=1e-3)
check(S, "negative binomial log-likelihood", "statsmodels", rnb["loglik"], float(mnb.llf), atol=1e-4)
check(
    S,
    "Poisson fit to NB data shows overdispersion (dispersion > 1.3)",
    "theory",
    float(glm.fit(Xg, ynb, "poisson")["dispersion"] > 1.3),
    1,
)
yga = g.gamma(5, np.exp(1 + 0.5 * x1) / 5)
rga = glm.fit(Xg, yga, "gamma")
mga = sm.GLM(yga, Xg, family=sm.families.Gamma(sm.families.links.Log())).fit()
check(
    S,
    "gamma regression (log link) coefficients, se and deviance",
    "statsmodels GLM Gamma",
    maxerr(rga["coef"], mga.params) + maxerr(rga["se"], mga.bse) + abs(rga["deviance"] - mga.deviance),
    0,
    atol=1e-8,
)
from sklearn.metrics import roc_auc_score  # noqa: E402

check(
    S,
    "AUC by the rank formula",
    "sklearn roc_auc_score",
    glm.roc(yb, rb_["fitted"])["auc"],
    float(roc_auc_score(yb, rb_["fitted"])),
    atol=1e-12,
)
lr = glm.lr_test(glm.fit(Xg[:, :1], yb), rb_)
check(
    S,
    "likelihood-ratio test equals null deviance - deviance",
    "identity",
    lr["LR"],
    rb_["null_deviance"] - rb_["deviance"],
    atol=1e-8,
)
hl = glm.hosmer_lemeshow(yb, rb_["fitted"])
check(
    S,
    "Hosmer-Lemeshow does not reject a correctly specified logistic model (p > 0.05)",
    "goodness of fit",
    float(hl["p"] > 0.05),
    1,
)
pg = glm.predict(rb_, Xg[:3])
check(
    S,
    "predicted probabilities equal fitted values",
    "consistency",
    maxerr(pg["mean"], rb_["fitted"][:3]),
    0,
    atol=1e-12,
)
check(
    S,
    "odds ratio of x1 = exp(b1)",
    "definition",
    float(glm.ratios(rb_)["ratio"][1]),
    math.exp(rb_["coef"][1]),
    rtol=1e-12,
)
sep = glm.confusion(yb, rb_["fitted"])
check(S, "confusion counts sum to n", "definition", sep["tp"] + sep["tn"] + sep["fp"] + sep["fn"], n)

# ------------------------------------------------------------------ 12. nonlinear
S = "Nonlinear regression"
g = R(23)
s_ = np.tile([0.1, 0.2, 0.5, 1, 2, 5, 10, 20.0], 3)
v_ = 2.0 * s_ / (1.5 + s_) * (1 + 0.05 * g.normal(size=len(s_)))
rmm = nonlinear.fit(nonlinear.michaelis_menten, s_, v_, nonlinear.start_michaelis_menten(s_, v_))
popt, pcov = optimize.curve_fit(lambda s, a, b: a * s / (b + s), s_, v_, p0=nonlinear.start_michaelis_menten(s_, v_))
check(S, "Michaelis-Menten parameters", "scipy.optimize.curve_fit", maxerr(rmm["coef"], popt), 0, atol=1e-7)
check(
    S,
    "asymptotic standard errors",
    "scipy curve_fit covariance",
    maxerr(rmm["se"], np.sqrt(np.diag(pcov))),
    0,
    atol=1e-7,
)
pc = nonlinear.profile_ci(rmm, 1)
check(
    S,
    "profile-likelihood interval for Km is wider on the right (asymmetric)",
    "nonlinearity",
    float((pc["ci"][1] - rmm["coef"][1]) > (rmm["coef"][1] - pc["ci"][0])),
    1,
)
check(
    S,
    "profile interval contains the Wald interval's centre",
    "sanity",
    float(pc["ci"][0] < rmm["coef"][1] < pc["ci"][1]),
    1,
)
xe = np.linspace(0, 5, 40)
ye = 3 * np.exp(-0.7 * xe) + 0.05 * R(24).normal(size=40)
re_ = nonlinear.fit(lambda b, t: b[0] * np.exp(-b[1] * t), xe, ye, nonlinear.start_exponential(xe, ye))
popt2, _ = optimize.curve_fit(lambda t, a, k: a * np.exp(-k * t), xe, ye, p0=[1, 0.1])
check(S, "exponential decay parameters", "scipy curve_fit", maxerr(re_["coef"], popt2), 0, atol=1e-7)
T_ = np.array([300, 320, 340, 360, 380.0])
k_ = 1e8 * np.exp(-50000 / (8.314462618 * T_)) * (1 + 0.02 * R(25).normal(size=5))
ra_ = nonlinear.fit(nonlinear.arrhenius, T_, k_, [np.log(1e7), 40000])
check(S, "Arrhenius: activation energy", "generating value 50 kJ/mol", ra_["coef"][1], 50_000, rtol=0.05)
check(
    S,
    "Arrhenius: ln A and Ea almost perfectly correlated (> 0.99) - the classical ill-conditioning",
    "theory",
    float(abs(ra_["corr"][0, 1]) > 0.99),
    1,
)
pr_nl = nonlinear.predict(rmm, np.array([1.0]))
check(
    S,
    "delta-method band at s = 1 contains the fitted value",
    "sanity",
    float(pr_nl["ci"][0, 0] < pr_nl["mean"][0] < pr_nl["ci"][0, 1]),
    1,
)
nm = nonlinear.nelder_mead(lambda b: (b[0] - 1) ** 2 + 100 * (b[1] - b[0] ** 2) ** 2, [-1.2, 1.0])
check(
    S,
    "Nelder-Mead minimises Rosenbrock",
    "scipy.optimize.minimize",
    maxerr(
        nm["x"],
        optimize.minimize(
            lambda b: (b[0] - 1) ** 2 + 100 * (b[1] - b[0] ** 2) ** 2,
            [-1.2, 1.0],
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12},
        ).x,
    ),
    0,
    atol=1e-5,
)
check(
    S,
    "weighted nonlinear fit equals the unweighted one for constant weights",
    "invariance",
    maxerr(
        nonlinear.fit(nonlinear.michaelis_menten, s_, v_, [1, 1], weights=np.full(len(s_), 3.0))["coef"], rmm["coef"]
    ),
    0,
    atol=1e-6,
)

# ------------------------------------------------------------------ 13. mixed models
S = "Mixed models"
g = R(26)
G_, m_ = 15, 8
grp = np.repeat(np.arange(G_), m_)
xm = g.uniform(0, 10, G_ * m_)
u0, u1 = g.normal(0, 1.5, G_), g.normal(0, 0.3, G_)
ym = 2 + 0.8 * xm + u0[grp] + u1[grp] * xm + g.normal(0, 1, G_ * m_)
dfm = pd.DataFrame({"y": ym, "x": xm, "g": grp})
Xm = lm.design(xm)
ri = mixed.fit(Xm, ym, grp)
smr = smf.mixedlm("y ~ x", dfm, groups=dfm.g).fit(reml=True)
check(
    S,
    "random intercept (REML): fixed effects",
    "statsmodels MixedLM",
    maxerr(ri["coef"], smr.fe_params.to_numpy()),
    0,
    atol=1e-5,
)
check(S, "... standard errors", "statsmodels", maxerr(ri["se"], smr.bse_fe.to_numpy()), 0, atol=1e-4)
check(
    S,
    "... group SD, residual SD",
    "statsmodels",
    abs(ri["sd_group"] - math.sqrt(smr.cov_re.iloc[0, 0])) + abs(ri["sigma"] - math.sqrt(smr.scale)),
    0,
    atol=1e-4,
)
check(S, "... REML log-likelihood", "statsmodels", ri["loglik"], float(smr.llf), atol=1e-6)
check(
    S,
    "... BLUPs",
    "statsmodels random_effects",
    maxerr(ri["blups"][:, 0], [v.iloc[0] for v in smr.random_effects.values()]),
    0,
    atol=1e-4,
)
rs_ = mixed.fit(Xm, ym, grp, Z=Xm)
sms = smf.mixedlm("y ~ x", dfm, groups=dfm.g, re_formula="~x").fit(reml=True)
check(
    S,
    "random slopes (REML): fixed effects",
    "statsmodels MixedLM re_formula",
    maxerr(rs_["coef"], sms.fe_params.to_numpy()),
    0,
    atol=1e-4,
)
check(
    S,
    "... intercept and slope SDs",
    "statsmodels",
    abs(rs_["sd_group"] - math.sqrt(sms.cov_re.iloc[0, 0])) + abs(rs_["sd_slope"] - math.sqrt(sms.cov_re.iloc[1, 1])),
    0,
    atol=1e-3,
)
check(
    S,
    "... their correlation",
    "statsmodels",
    rs_["corr"],
    float(sms.cov_re.iloc[0, 1] / math.sqrt(sms.cov_re.iloc[0, 0] * sms.cov_re.iloc[1, 1])),
    atol=5e-3,
)
check(S, "... REML log-likelihood", "statsmodels", rs_["loglik"], float(sms.llf), atol=1e-5)
rml = mixed.fit(Xm, ym, grp, reml=False)
smml = smf.mixedlm("y ~ x", dfm, groups=dfm.g).fit(reml=False)
check(
    S,
    "ML fit: log-likelihood and group SD",
    "statsmodels reml=False",
    abs(rml["loglik"] - smml.llf) + abs(rml["sd_group"] - math.sqrt(smml.cov_re.iloc[0, 0])),
    0,
    atol=1e-4,
)
check(
    S,
    "LR test for the random effect rejects strongly (p < 1e-10)",
    "boundary mixture",
    float(mixed.lr_test_random_effect(Xm, ym, grp)["p"] < 1e-10),
    1,
)
y_ri = 2 + 0.8 * xm + u0[grp] + R(260).normal(0, 1, G_ * m_)
ri0 = mixed.fit(Xm, y_ri, grp)
dev_ols = np.array([np.mean((y_ri - Xm @ ri0["coef"])[grp == k]) for k in range(G_)])
check(
    S,
    "BLUPs are the per-group mean residuals shrunk by n_i sd_g^2 / (n_i sd_g^2 + sigma^2)",
    "shrinkage formula",
    maxerr(ri0["blups"][:, 0], dev_ols * m_ * ri0["sd_group"] ** 2 / (m_ * ri0["sd_group"] ** 2 + ri0["sigma2"])),
    0,
    atol=1e-6,
)
check(S, "ICC in (0, 1)", "definition", float(0 < ri["icc"] < 1), 1)

# ------------------------------------------------------------------ 14. nonparametric
S = "Nonparametric regression"
g = R(27)
xn = np.sort(g.uniform(0, 1, 80))
yn = np.sin(2 * np.pi * xn) + 0.2 * g.normal(size=80)
ss = nonparametric.smoothing_spline(xn, yn, lam=1e-4)
scs = interpolate.make_smoothing_spline(xn, yn, lam=1e-4)
check(
    S,
    "smoothing spline fitted values (lambda = 1e-4)",
    "scipy.interpolate.make_smoothing_spline",
    maxerr(ss["fitted"], scs(xn)),
    0,
    atol=1e-9,
)
check(
    S,
    "smoothing spline evaluated between knots",
    "scipy",
    maxerr(nonparametric.spline_predict(ss, np.linspace(0.05, 0.95, 19)), scs(np.linspace(0.05, 0.95, 19))),
    0,
    atol=1e-9,
)
check(
    S,
    "smoothing spline at lambda -> 0 interpolates",
    "limit",
    maxerr(nonparametric.smoothing_spline(xn, yn, lam=1e-14)["fitted"], yn),
    0,
    atol=1e-3,
)
check(
    S,
    "smoothing spline at lambda -> inf is the least-squares line",
    "limit",
    maxerr(nonparametric.smoothing_spline(xn, yn, lam=1e12)["fitted"], lm.fit(lm.design(xn), yn)["fitted"]),
    0,
    atol=1e-5,
)
sdf = nonparametric.smoothing_spline(xn, yn, df=6.0)
check(S, "df-targeted spline has tr(S) = 6", "search", sdf["df"], 6.0, atol=1e-6)
sg = nonparametric.smoothing_spline(xn, yn)
check(S, "GCV chooses a moderate df (4 to 15) for a sine with noise", "GCV", float(4 < sg["df"] < 15), 1)
lo_ = nonparametric.loess(xn, yn, span=0.4)
check(
    S,
    "LOESS (span 0.4, no robustness)",
    "statsmodels lowess it=0",
    maxerr(lo_["fitted"], lowess(yn, xn, frac=0.4, it=0, return_sorted=False)),
    0,
    atol=1e-12,
)
check(
    S,
    "LOESS with 3 robustness iterations",
    "statsmodels lowess it=3",
    maxerr(
        nonparametric.loess(xn, yn, span=0.4, robust_iter=3)["fitted"],
        lowess(yn, xn, frac=0.4, it=3, return_sorted=False),
    ),
    0,
    atol=1e-12,
)
nw = nonparametric.kernel_smoother(xn, yn, bandwidth=0.05, degree=0)
check(S, "Nadaraya-Watson hat matrix rows sum to one", "definition", maxerr(nw["hat"].sum(axis=1), 1), 0, atol=1e-12)
ll = nonparametric.kernel_smoother(xn, yn, bandwidth=0.1, degree=1)
check(
    S,
    "local linear reproduces a straight line exactly",
    "polynomial reproduction",
    maxerr(nonparametric.kernel_smoother(xn, 1 + 2 * xn, bandwidth=0.1, degree=1)["fitted"], 1 + 2 * xn),
    0,
    atol=1e-10,
)
check(
    S,
    "local linear has less boundary bias than Nadaraya-Watson on sin",
    "theory",
    float(
        abs(ll["fitted"][0] - np.sin(2 * np.pi * xn[0]))
        < abs(nonparametric.kernel_smoother(xn, yn, bandwidth=0.1, degree=0)["fitted"][0] - np.sin(2 * np.pi * xn[0]))
    ),
    1,
)
check(
    S,
    "kNN with k = n is the mean",
    "definition",
    maxerr(nonparametric.knn(xn, yn, [0.3, 0.7], 80), yn.mean()),
    0,
    atol=1e-12,
)
Xa2 = g.uniform(0, 1, (300, 2))
ya2 = np.sin(2 * np.pi * Xa2[:, 0]) + (Xa2[:, 1] - 0.5) ** 2 * 4 + 0.1 * g.normal(size=300)
gam = nonparametric.gam_backfit(Xa2, ya2, df=5)
check(
    S,
    "additive model recovers the two components (residual SD < 0.15)",
    "backfitting",
    float(gam["resid"].std() < 0.15),
    1,
)
check(S, "... components are centred", "identifiability", maxerr(gam["components"].mean(axis=0), 0), 0, atol=1e-10)

# ------------------------------------------------------------------ 15. multivariate
S = "PCA, PCR, PLS and Bayesian regression"
g = R(28)
Sx = g.normal(size=(60, 3))
Lx = g.normal(size=(3, 30))
Xp = Sx @ Lx + 0.1 * g.normal(size=(60, 30))
yp_ = Sx[:, 0] - 0.5 * Sx[:, 1] + 0.05 * g.normal(size=60)
for a in (1, 2, 3):
    check(
        S,
        f"PLS with {a} components: coefficients and fitted values",
        "sklearn PLSRegression(scale=False)",
        maxerr(multivariate.pls(Xp, yp_, a)["coef"], PLSRegression(a, scale=False).fit(Xp, yp_).coef_.ravel()),
        0,
        atol=1e-10,
    )
check(
    S,
    "PCA explained-variance ratios",
    "sklearn PCA",
    maxerr(multivariate.pca(Xp)["explained_ratio"][:5], PCA().fit(Xp).explained_variance_ratio_[:5]),
    0,
    atol=1e-12,
)
check(
    S,
    "PCA scores reproduce the centred data",
    "SVD identity",
    maxerr(multivariate.pca(Xp)["scores"] @ multivariate.pca(Xp)["loadings"].T, Xp - Xp.mean(0)),
    0,
    atol=1e-10,
)
check(
    S,
    "PCR with all components equals OLS",
    "identity",
    maxerr(multivariate.pcr(Xp, yp_, 30)["coef"], lm.fit(lm.add_constant(Xp), yp_)["coef"][1:]),
    0,
    atol=1e-6,
)
cvc = multivariate.cv_components(Xp, yp_, 8, rng=R(29))
check(S, "CV picks 2 or 3 PLS components for a 2-factor response", "generating model", float(cvc["best"] in (2, 3)), 1)
check(
    S,
    "PLS x-explained variance fractions sum to <= 1 and y-explained increases",
    "definition",
    float(
        multivariate.pls(Xp, yp_, 3)["x_explained"].sum() <= 1 + 1e-12
        and np.all(np.diff(np.cumsum(multivariate.pls(Xp, yp_, 3)["y_explained"])) >= -1e-12)
    ),
    1,
)
Xb_ = lm.design(g.normal(size=50))
yb_ = 1 + 2 * Xb_[:, 1] + g.normal(size=50)
bay = multivariate.bayesian_linear(Xb_, yb_)
ols_ = lm.fit(Xb_, yb_)
check(S, "flat-prior posterior mean equals OLS", "conjugacy", maxerr(bay["mean"], ols_["coef"]), 0, atol=1e-6)
check(
    S,
    "flat-prior credible interval equals the t confidence interval (to 1 %)",
    "conjugacy",
    relerr(bay["credible"][1], ols_["ci"][1]),
    0,
    atol=0.01,
)
bay2 = multivariate.bayesian_linear(Xb_, yb_, prior_precision=100.0)
check(
    S,
    "a strong prior shrinks the slope towards zero",
    "shrinkage",
    float(abs(bay2["mean"][1]) < abs(bay["mean"][1])),
    1,
)
bp2 = multivariate.bayesian_predict(bay, [[1.0, 0.5]])
check(
    S,
    "posterior predictive interval ~ frequentist prediction interval",
    "conjugacy",
    maxerr(bp2["interval"][0], lm.predict(ols_, [[1.0, 0.5]])["pi"][0]),
    0,
    atol=0.05,
)
check(
    S,
    "marginal likelihood prefers the true model over one with a spurious predictor",
    "Bayes factor",
    float(
        multivariate.bayesian_linear(Xb_, yb_, prior_precision=1.0)["log_marginal"]
        > multivariate.bayesian_linear(np.column_stack([Xb_, g.normal(size=50)]), yb_, prior_precision=1.0)[
            "log_marginal"
        ]
    ),
    1,
)

# ------------------------------------------------------------------ 16. course data
S = "Course data"
cc = pd.read_csv(datasets.path("concrete.csv"), comment="#")
check(S, "concrete: 420 rows with 3 exact duplicates", "generator", int(cc.duplicated().sum()), 3)
check(S, "concrete: four strengths in psi (> 1000)", "documented fault", int((cc.strength_MPa > 1000).sum()), 4)
check(S, "concrete: two water/cement ratios recorded as 0", "documented fault", int((cc.water_cement == 0).sum()), 2)
clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)].drop_duplicates()
Xcc = lm.design(
    np.log(clean.age_days),
    clean.water_cement,
    clean.superplasticizer,
    clean.cement_kg_m3,
    (clean.aggregate_mm == 20).astype(float),
)
rcc = lm.fit(Xcc, clean.strength_MPa.to_numpy())
check(S, "concrete: log-age slope ~ 11.5 MPa per log-day", "generator", rcc["coef"][1], 11.5, atol=1.0)
check(
    S,
    "concrete: White's test detects the multiplicative scatter (p < 0.01)",
    "documented heteroscedasticity",
    float(diagnostics.white(rcc)["p"] < 0.01),
    1,
)
en = pd.read_csv(datasets.path("energy.csv"), comment="#")
check(S, "energy: nine missing readings (days 300..308 outage)", "documented fault", int(en.energy_kWh.isna().sum()), 9)
en_obs = en.dropna().reset_index(drop=True)
X0_en = lm.design(
    np.maximum(15 - en_obs.temp_C, 0),
    np.maximum(en_obs.temp_C - 22, 0),
    en_obs.weekday,
    en_obs.holiday,
)
rb_en = robust.m_estimate(X0_en, en_obs.energy_kWh.to_numpy(), "tukey")
doubled_mask = rb_en["weights"] == 0.0
check(
    S,
    "energy: covariate-adjusted Tukey screen isolates exact doubled week (days 610..616)",
    "documented fault",
    int(doubled_mask.sum() == 7 and en_obs.loc[doubled_mask, "day"].tolist() == list(range(610, 617))),
    1,
)
en2 = en_obs.loc[~doubled_mask].reset_index(drop=True)
Xen = lm.design(np.maximum(15 - en2.temp_C, 0), np.maximum(en2.temp_C - 22, 0), en2.weekday, en2.holiday)
ren = lm.fit(Xen, en2.energy_kWh.to_numpy())
check(
    S,
    "energy: Durbin-Watson well below 2 (AR(1) errors)",
    "generator rho 0.6",
    float(diagnostics.durbin_watson(ren["resid"]) < 1.2),
    1,
)
check(
    S,
    "energy: gap-aware Cochrane-Orcutt estimates rho near 0.6 (unmodelled retrofit inflates it)",
    "generator",
    er.cochrane_orcutt(Xen, en2.energy_kWh.to_numpy(), times=en2["day"].to_numpy())["rho"],
    0.6,
    atol=0.25,
)
sp = pd.read_csv(datasets.path("spectra.csv"), comment="#")
A = sp.filter(like="a1").to_numpy()
check(
    S,
    "spectra: two saturated samples (max absorbance 0.9)",
    "documented fault",
    int((A.max(axis=1) >= 0.9 - 1e-9).sum()),
    2,
)
ok = A.max(axis=1) < 0.9 - 1e-9
cvs = multivariate.cv_components(A[ok], sp.conc_A.to_numpy()[ok], 8, rng=R(30))
check(
    S,
    "spectra: PLS RMSECV for analyte A below 0.1 g/L with 2-4 components",
    "generator",
    float(cvs["rmsecv"][1:4].min() < 0.1),
    1,
)
ez = pd.read_csv(datasets.path("enzyme.csv"), comment="#")
e25 = ez[ez.temp_C == 25]
r25 = nonlinear.fit(nonlinear.michaelis_menten, e25.substrate_mM.to_numpy(), e25.rate.to_numpy(), [1.5, 0.4])
check(
    S,
    "enzyme: the mistyped replicate has a standardised residual above 3.5 and is the largest",
    "documented fault",
    float(np.max(np.abs(r25["resid"]) / r25["sigma"]) > 3.5),
    1,
)
e25c = e25[np.abs(r25["resid"]) / r25["sigma"] < 3.5]
r25c = nonlinear.fit(nonlinear.michaelis_menten, e25c.substrate_mM.to_numpy(), e25c.rate.to_numpy(), [1.5, 0.4])
check(S, "enzyme: after removing it, Vmax at 25 C ~ 1.80", "generator", r25c["coef"][0], 1.80, atol=0.1)
dfc = pd.read_csv(datasets.path("defects.csv"), comment="#")
Dop, _ = lm.dummies(dfc.operator)
Xdf = lm.design(dfc.temp_C - 200, dfc.speed - 60, Dop, dfc.night)
rpo = glm.fit(Xdf, dfc.defects.to_numpy(float), "poisson", offset=np.log(dfc.units.to_numpy(float)))
check(
    S,
    "defects: Poisson fit is overdispersed (dispersion > 1.5)",
    "generator NB(theta 2)",
    float(rpo["dispersion"] > 1.5),
    1,
)
rnbd = glm.fit(Xdf, dfc.defects.to_numpy(float), "negbin", offset=np.log(dfc.units.to_numpy(float)))
check(S, "defects: negative binomial theta ~ 2", "generator", rnbd["theta"], 2.0, atol=1.0)
check(S, "defects: temperature coefficient ~ 0.03 per C", "generator", rnbd["coef"][1], 0.03, atol=0.01)
bt = pd.read_csv(datasets.path("batches.csv"), comment="#")
Xbt = lm.design(bt.loading, bt.loading**2)
rbt = mixed.fit(Xbt, bt["yield"].to_numpy(), bt.batch.to_numpy(), Z=lm.design(bt.loading))
check(S, "batches: random-intercept SD ~ 3", "generator", rbt["sd_group"], 3.0, atol=1.0)
check(S, "batches: random-slope SD ~ 0.8", "generator", rbt["sd_slope"], 0.8, atol=0.4)
check(
    S,
    "batches: 150 rows, two batches with three observations",
    "generator",
    int((bt.groupby("batch").size() == 3).sum()),
    2,
)

# ------------------------------------------------------------------ report
passed = sum(r_[5] for r_ in RESULTS)
total = len(RESULTS)
tier_counts = {
    t: (sum(1 for r_ in RESULTS if r_[6] == t and r_[5]), sum(1 for r_ in RESULTS if r_[6] == t))
    for t in (1, 2, 3)
}
lines = [
    "# Validation Report",
    "",
    "Generated by `python docs/validate.py --write --strict` and verified in CI on every push.",
    "Checks stratify `engregress` across three independent verification tiers: exact analytical identities and",
    "NIST StRD certified benchmarks, external reference solvers (`statsmodels`, `scikit-learn`, `SciPy`),",
    "and fixed-seed Monte Carlo coverage, power, and fault-injected engineering dataset audits.",
    "",
    f"**{passed} / {total} checks pass.**",
    "",
    "## Stratified Verification Summary",
    "",
    "| Verification Tier | Scope | Passed / Total |",
    "|---|---|:-:|",
]
for t in (1, 2, 3):
    p_t, n_t = tier_counts[t]
    lines.append(f"| {TIER_NAMES[t]} | Independent verification gate | {p_t} / {n_t} |")

for section in dict.fromkeys(r_[0] for r_ in RESULTS):
    lines += [
        "",
        f"## {section}",
        "",
        "| Tier | Check | Reference | engregress | Expected | Result |",
        "|:---:|---|---|---|---|:-:|",
    ]
    for s_, name, ref_, v, expected, ok, tr in RESULTS:
        if s_ == section:
            lines.append(f"| T{tr} | {name} | {ref_} | {v:.10g} | {expected:.10g} | {'pass' if ok else 'FAIL'} |")

if "--no-write" not in sys.argv and ("--write" in sys.argv or "--strict" not in sys.argv):
    Path(__file__).with_name("VALIDATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

print(f"{passed}/{total} checks pass (T1: {tier_counts[1][0]}/{tier_counts[1][1]}, "
      f"T2: {tier_counts[2][0]}/{tier_counts[2][1]}, T3: {tier_counts[3][0]}/{tier_counts[3][1]})")
if "--strict" in sys.argv and passed != total:
    sys.exit(1)
