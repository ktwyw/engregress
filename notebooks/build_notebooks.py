"""Generate the course notebooks (single source of truth) and execute them.

python notebooks/build_notebooks.py            # write and execute all notebooks
python notebooks/build_notebooks.py 03 15      # only notebooks whose names start with 03 or 15
python notebooks/build_notebooks.py --no-run   # write without executing
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
NOTEBOOKS: dict[str, list] = {}
EXTRAS: dict[str, dict] = {}

COLAB = """try:                      # on Google Colab (or anywhere engregress is missing): install it from GitHub
    import engregress
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engregress"], check=True)"""

STYLE = '''plt.rcParams.update({"figure.figsize": (7, 4), "figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

import inspect
from IPython.display import Code

def show_source(obj):
    """Display the source code of a library function or class."""
    return Code(inspect.getsource(obj), language="python")

R = np.random.default_rng      # R(seed): a fresh, reproducible generator

def table(rows, columns, fmt="%.4g"):
    """Print a list of rows as a compact table."""
    print(pd.DataFrame(rows, columns=columns).to_string(index=False, float_format=lambda v: fmt % v))'''


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text):
    return new_code_cell(text.strip("\n"))


def setup_cell(extra_imports=()):
    lines = ["import math", "import matplotlib.pyplot as plt", "import numpy as np", "import pandas as pd"]
    for imp in extra_imports:
        if imp not in lines:
            lines.append(imp)
    return code(COLAB + "\n" + "\n".join(lines) + "\n" + STYLE)


# =====================================================================================================

NOTEBOOKS["00_least_squares_from_first_principles"] = [
    md(r"""
# 00 · Least squares from first principles

Regression begins with a question - how does y change with x? - and a decision about what "best line"
means. This notebook builds least squares from its geometry (the fitted values are the projection of y onto
the column space of X), derives the normal equations and solves them three ways (by hand, by inverting X'X,
and by QR factorisation), and shows with a NIST reference problem why the way you solve them matters. The
library's `fit` is a QR solve; everything later rests on it.
"""),
    setup_cell(["from engregress import linear as lm, models, diagnostics as dg"]),
    md("## The geometry: projection onto the column space"),
    code(r"""g = R(0)
x = np.sort(g.uniform(0, 10, 12)); y = 2 + 1.5 * x + g.normal(size=12) * 2
X = lm.design(x)
b_normal = np.linalg.solve(X.T @ X, X.T @ y)                   # the normal equations X'X b = X'y
yhat = X @ b_normal; e = y - yhat
print("coefficients by the normal equations:", b_normal.round(5))
print("residuals are orthogonal to every column of X:", (X.T @ e).round(10))
print("so the residual vector has zero mean and zero correlation with x; fitted values and residuals are orthogonal:", round(float(yhat @ e), 10))
fig, ax = plt.subplots(figsize=(6, 4)); ax.scatter(x, y); ax.plot(x, yhat, "k")
for xi, yi, yh in zip(x, y, yhat): ax.plot([xi, xi], [yi, yh], "r", lw=0.8)
ax.set_title("least squares: minimise the sum of squared vertical distances"); plt.show()"""),
    md(r"""
Least squares picks the b that makes the residual vector e = y − Xb as short as possible. The shortest
residual is perpendicular to the space spanned by the columns of X, so X′e = 0 - which rearranges to the
normal equations X′Xb = X′y. Everything about the fit (uncorrelated residuals, the ANOVA identity, the
meaning of R²) follows from this one right angle.

## Three ways to solve the normal equations
"""),
    code(r"""xc = x - x.mean(); b1 = float(xc @ (y - y.mean()) / (xc @ xc)); b0 = y.mean() - b1 * x.mean()
print(f"by hand (simple regression): slope = Sxy/Sxx = {b1:.6f}, intercept = ybar - b1 xbar = {b0:.6f}")
print("by inverting X'X:", (np.linalg.inv(X.T @ X) @ X.T @ y).round(6))
Q, Rm = np.linalg.qr(X)
print("by QR (X = QR, R b = Q'y):", np.linalg.solve(Rm, Q.T @ y).round(6))
print("library lm.fit (QR):", lm.fit(X, y)["coef"].round(6))"""),
    md(r"""
On an easy problem all three agree to every printed digit. The QR route never forms X′X: the matrix R is
triangular, the system is solved by back-substitution, and the condition number of the problem is that of X
rather than its square. That difference is invisible here and decisive below.

## When the arithmetic matters: the Longley data
"""),
    code(r"""lg = models.longley()
Xl = lm.add_constant(lg["X"])
cert = lg["certified"]["coef"]
b_qr = lm.fit(Xl, lg["y"])["coef"]
b_ne = np.linalg.solve(Xl.T @ Xl, Xl.T @ lg["y"])
rows = [(nm, c, (q - c) / abs(c), (n_ - c) / abs(c)) for nm, c, q, n_ in zip(lg["names"], cert, b_qr, b_ne)]
table(rows, ["coefficient", "NIST certified", "QR relative error", "normal-equations relative error"], "%.3g")
print(f"\nscaled condition number of X: {dg.condition_number(Xl)['kappa']:.3g}; of X'X it is the square, {dg.condition_number(Xl)['kappa']**2:.3g}")"""),
    md(r"""
NIST's Longley data (16 years of US employment against six collinear economic series) is the classical
test of a least-squares solver. The QR solution matches the certified values to about 11 digits; the
normal-equations solution loses roughly half the available precision because squaring the condition number
squares the loss. Software that forms X′X - including a spreadsheet's matrix functions - can be wrong in the
third digit on data like these without any warning.

## What the fit does not know
"""),
    code(r"""an = models.anscombe()
fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
for k, ax in enumerate(axes, 1):
    r = lm.fit(lm.design(an[f"x{k}"]), an[f"y{k}"])
    ax.scatter(an[f"x{k}"], an[f"y{k}"]); xx = np.linspace(3, 20, 2); ax.plot(xx, r["coef"][0] + r["coef"][1] * xx, "k")
    ax.set_title(f"dataset {k}: b = ({r['coef'][0]:.2f}, {r['coef'][1]:.3f}), R2 = {r['r2']:.2f}", fontsize=9)
plt.show()
print("the four fits: identical to two decimals in slope, intercept, R2 and residual SD. The data are not.")"""),
    md(r"""
Anscombe's quartet: four datasets with the same line, the same R², the same residual variance. One is a
clean linear relation, one is a curve, one has a single outlier that tilts the line, and one has a single
point that creates the line. The numbers from `fit` cannot tell them apart; the plots can, and so can the
diagnostics of notebook 04. The lesson of this whole course is to compute the fit and then look at it.
"""),
]

NOTEBOOKS["01_simple_regression_and_inference"] = [
    md(r"""
# 01 · Simple regression and inference

A fitted line is an estimate; the data could have come out differently. This notebook attaches uncertainty
to everything: standard errors and t tests for the coefficients, confidence bands for the mean response,
prediction bands for new observations, what R² does and does not measure - and checks, by simulation, that
the 95 % intervals really cover 95 % of the time, and when they stop doing so.
"""),
    setup_cell(["from engregress import linear as lm, models, diagnostics as dg, special as sf"]),
    md("## A calibration line with its standard errors"),
    code(r"""nr = models.norris()
r = lm.fit(lm.design(nr["x"]), nr["y"], ["intercept", "slope"])
print(lm.summary(r))
print("\nNIST certified: intercept -0.262323, slope 1.0021168, residual SD 0.8847964")
print("the slope is within 0.5 standard errors of 1 and the intercept within 1.2 of 0: the two instruments agree")"""),
    md(r"""
The standard error of b_j is s √[(X′X)⁻¹]_jj, with s the residual standard deviation; t = b/se is referred to
a Student t with n − p degrees of freedom. The Norris data (NIST's ozone-monitor calibration) give a slope
of 1.0021 ± 0.0004: statistically distinguishable from 1 at this precision, practically identical.

## Confidence and prediction bands
"""),
    code(r"""g = R(1); x = np.sort(g.uniform(0, 10, 25)); y = 3 + 0.8 * x + g.normal(size=25) * 1.5
r = lm.fit(lm.design(x), y)
xx = np.linspace(-1, 11, 200); p = lm.predict(r, lm.design(xx))
fig, ax = plt.subplots(figsize=(7, 4)); ax.scatter(x, y, s=18); ax.plot(xx, p["mean"], "k")
ax.fill_between(xx, p["ci"][:, 0], p["ci"][:, 1], alpha=0.3, label="95 % confidence band for the mean")
ax.fill_between(xx, p["pi"][:, 0], p["pi"][:, 1], alpha=0.15, label="95 % prediction band for a new y"); ax.legend(); plt.show()
w = lm.predict(r, lm.design([x.mean(), 10.0, 20.0]))
table([(xv, c[1] - c[0], q[1] - q[0]) for xv, c, q in zip([x.mean(), 10.0, 20.0], w["ci"], w["pi"])], ["x", "confidence width", "prediction width"], "%.2f")"""),
    md(r"""
The confidence band says where the *line* is; it is narrowest at the mean of x and widens like a bow tie,
because the uncertainty of the slope swings the line about its centre. The prediction band says where a
*new observation* will fall; it adds the residual variance σ² and so never narrows below about ±2s. Confusing
the two is the commonest misreading of a regression plot. Both widen fast outside the data: at x = 20 the
intervals are extrapolations and the model has no evidence that the line continues.

## What R² measures
"""),
    code(r"""rows = []
for sd in (0.5, 1.5, 4.0):
    for span in (3, 10):
        xs = np.linspace(0, span, 30); ys = 3 + 0.8 * xs + R(2).normal(size=30) * sd
        rr = lm.fit(lm.design(xs), ys)
        rows.append((sd, span, rr["r2"], rr["coef"][1], rr["se"][1], rr["sigma"]))
table(rows, ["noise sd", "x range", "R2", "slope", "slope se", "residual sd"], "%.3f")"""),
    md(r"""
R² is the fraction of the variance of y explained by the line. It depends on the noise *and* on how widely x
was varied: the same model with the same residual SD scores 0.3 or 0.9 depending on the design. A low R²
can go with a precisely estimated slope (when there is much irreducible scatter), and a high R² with a
useless one (when x spans a huge range). Report the residual SD and the slope's standard error; R² alone
answers no engineering question.

## Do the intervals cover?
"""),
    code(r"""def coverage(n_rep, n, noise):
    hit_b, hit_pi = 0, 0
    for k in range(n_rep):
        gk = R(10_000 + k); xs = gk.uniform(0, 10, n); ys = 3 + 0.8 * xs + noise(gk, n)
        rr = lm.fit(lm.design(xs), ys)
        hit_b += rr["ci"][1, 0] <= 0.8 <= rr["ci"][1, 1]
        pi = lm.predict(rr, [[1.0, 5.0]])["pi"][0]
        hit_pi += pi[0] <= 3 + 0.8 * 5 + noise(gk, 1)[0] <= pi[1]
    return hit_b / n_rep, hit_pi / n_rep
rows = []
for name, noise in (("normal", lambda g_, m: g_.normal(size=m)), ("t with 3 df (heavy tails)", lambda g_, m: g_.standard_t(3, m) / np.sqrt(3)),
                    ("skewed (exponential - 1)", lambda g_, m: g_.exponential(size=m) - 1), ("heteroscedastic", lambda g_, m: g_.normal(size=m) * (0.3 + 0.15 * g_.uniform(0, 10, m)))):
    for n in (10, 40):
        cb, cp = coverage(1500, n, noise)
        rows.append((name, n, cb, cp))
table(rows, ["errors", "n", "slope CI coverage", "prediction interval coverage"], "%.3f")"""),
    md(r"""
With normal errors both intervals cover at the nominal rate even for n = 10. Heavy tails and skewness barely
disturb the slope's interval (the central limit theorem protects it) but hurt the prediction interval,
which depends on the *shape* of the errors, not just on their variance. Heteroscedasticity leaves the
slope's interval roughly right in this design but makes the prediction interval wrong everywhere, because
a single s cannot describe scatter that changes with x. Notebook 05 provides the repairs.
"""),
]

NOTEBOOKS["02_multiple_regression"] = [
    md(r"""
# 02 · Multiple regression: interpretation, categories, interactions

With several predictors each coefficient is a *partial* effect - the change in y per unit of x_j holding
the others fixed - which is not the same as the slope you would get from x_j alone. This notebook builds
design matrices by hand (dummies, interactions, polynomial terms), reads the coefficients correctly,
shows the Frisch-Waugh-Lovell theorem that makes partial effects visible as a plot, and fits the first
model to the concrete-strength data, including its faults.
"""),
    setup_cell(["from engregress import linear as lm, diagnostics as dg, datasets"]),
    md("## Partial effects are not simple slopes"),
    code(r"""g = R(0); n = 200
age = g.choice([3., 7, 28, 90], n); wc = g.uniform(0.35, 0.65, n) + 0.1 * (age < 10)     # younger specimens were mixed wetter
y = 10 + 11 * np.log(age) - 50 * (wc - 0.5) + g.normal(size=n) * 2
simple = lm.fit(lm.design(wc), y); multiple = lm.fit(lm.design(np.log(age), wc), y, ["const", "log age", "w/c"])
print(f"w/c slope alone: {simple['coef'][1]:.1f} +- {simple['se'][1]:.1f};  holding log(age) fixed: {multiple['coef'][2]:.1f} +- {multiple['se'][2]:.1f};  truth -50")
av = dg.added_variable(multiple["X"], y, 2)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); ax[0].scatter(wc, y, s=8); ax[0].set_title(f"y vs w/c: slope {simple['coef'][1]:.1f} (confounded by age)")
ax[1].scatter(av["x_resid"], av["y_resid"], s=8); ax[1].set_title(f"added-variable plot: slope {av['slope']:.1f} = partial coefficient"); plt.show()"""),
    md(r"""
Because young specimens were mixed wetter, w/c and age are correlated, and the simple regression of
strength on w/c attributes some of age's effect to water. The multiple regression separates them. The
added-variable plot makes the partial effect visible: regress y and x_j on the *other* predictors and plot
residual against residual; the slope of that cloud is exactly b_j (the Frisch-Waugh-Lovell theorem), and
the cloud shows which points determine it.

## Categorical predictors and what the coefficients mean
"""),
    code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#")
print(cc.describe().loc[["min", "max"]].round(2).to_string())
clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)].drop_duplicates()
print(f"\nkept {len(clean)} of {len(cc)} rows: removed {int((cc.strength_MPa > 1000).sum())} strengths in psi, {int((cc.water_cement == 0).sum())} zero w/c, {int(cc.duplicated().sum())} duplicates")
Dage, levels = lm.dummies(clean.age_days)
X = lm.design(clean.water_cement, Dage, clean.superplasticizer, clean.aggregate_mm == 20)
names = ["const", "w/c"] + [f"age {lv} d" for lv in levels] + ["superplasticizer", "20 mm aggregate"]
r = lm.fit(X, clean.strength_MPa.to_numpy(), names)
print("\n" + lm.summary(r))"""),
    md(r"""
The data profile shows the faults at once: a maximum strength of several thousand (psi, not MPa) and a
minimum water/cement ratio of 0. Cleaning on documented grounds comes before any modelling. With age as a
factor, each "age k d" coefficient is the mean strength difference from the reference level (3 days) at the
same w/c and additives; the intercept is the predicted strength of a 3-day specimen with w/c = 0 - a
meaningless extrapolation that is nevertheless what "intercept" means. Centring w/c at 0.5 would make it
interpretable.

## Interactions
"""),
    code(r"""la = np.log(clean.age_days.to_numpy()); lac = la - la.mean(); wcc = clean.water_cement.to_numpy() - 0.5
X_add = lm.design(lac, wcc, clean.superplasticizer, clean.cement_kg_m3 - 360, clean.aggregate_mm == 20)
X_int = np.column_stack([X_add, lac * wcc])
names = ["const", "log age (centred)", "w/c - 0.5", "superplasticizer", "cement - 360", "20 mm", "log age x (w/c - 0.5)"]
r_add, r_int = lm.fit(X_add, clean.strength_MPa.to_numpy()), lm.fit(X_int, clean.strength_MPa.to_numpy(), names)
print(lm.summary(r_int)); print("\nnested F test for the interaction:", {k: round(v, 4) for k, v in lm.nested_f(r_add, r_int).items()})
fig, ax = plt.subplots(figsize=(6.5, 4))
for w_, c_ in ((0.4, "C0"), (0.5, "C1"), (0.6, "C3")):
    xx = np.log([3, 7, 28, 56, 90]) - la.mean(); ax.plot([3, 7, 28, 56, 90], lm.predict(r_int, lm.design(xx, np.full(5, w_ - 0.5), np.zeros(5), np.zeros(5), np.zeros(5), xx * (w_ - 0.5)))["mean"], "o-", color=c_, label=f"w/c = {w_}")
ax.set_xscale("log"); ax.set_xlabel("age (days)"); ax.set_ylabel("strength (MPa)"); ax.legend(); ax.set_title("the effect of w/c grows with age"); plt.show()"""),
    md(r"""
An interaction term x₁x₂ lets the effect of one predictor depend on the level of the other: here, the
penalty for a wet mix grows as the concrete ages. With centred predictors the main effects keep a meaning
(the effect of log age at w/c = 0.5, the effect of w/c at the geometric-mean age); without centring they are
effects at x = 0, which is why uncentred interaction models produce "non-significant main effects" that
mislead. The nested F test is the right test for the interaction, and plots of the fitted surface are the
right way to communicate it.

## Polynomial terms and the danger of extrapolation
"""),
    code(r"""x = clean.age_days.to_numpy().astype(float); y = clean.strength_MPa.to_numpy()
xx = np.linspace(1, 150, 300)
fig, ax = plt.subplots(figsize=(7, 4)); ax.scatter(x, y, s=6, alpha=0.4)
for deg, c_ in ((1, "C1"), (2, "C2"), (3, "C3")):
    rr = lm.fit(lm.add_constant(lm.polynomial(x, deg)), y)
    ax.plot(xx, lm.add_constant(lm.polynomial(xx, deg)) @ rr["coef"], color=c_, label=f"degree {deg}, adj R2 {rr['adj_r2']:.3f}")
rl = lm.fit(lm.design(np.log(x)), y); ax.plot(xx, rl["coef"][0] + rl["coef"][1] * np.log(xx), "k--", label=f"log(age), adj R2 {rl['adj_r2']:.3f}")
ax.set_ylim(0, 90); ax.legend(fontsize=8); ax.set_xlabel("age (days)"); plt.show()"""),
    md(r"""
Polynomials in age fit the observed range about as well as log(age) and behave absurdly outside it - the
cubic turns down past 90 days, the quadratic earlier. A transformation suggested by the subject (strength
grows roughly with the logarithm of curing time) fits with one parameter and extrapolates sensibly. Model
choice is not only about fit (notebook 09); it is also about what the model implies where there are no data.
"""),
]

NOTEBOOKS["03_anova_and_hypothesis_tests"] = [
    md(r"""
# 03 · ANOVA, nested models and general linear hypotheses

A regression can be tested piece by piece: does a block of terms matter, is one coefficient equal to
another, is a factor's effect zero? All these are comparisons of a full model with a restricted one, and the
extra-sum-of-squares F test handles every case. This notebook builds the ANOVA table from sequential sums of
squares, shows why the order of terms matters, tests general linear hypotheses R b = r, estimates contrasts,
and uses the machinery on the concrete data.
"""),
    setup_cell(["from engregress import linear as lm, datasets, special as sf"]),
    md("## The ANOVA identity and the F test"),
    code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#")
clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)].drop_duplicates()
y = clean.strength_MPa.to_numpy(); la = np.log(clean.age_days.to_numpy()); wcc = clean.water_cement.to_numpy() - 0.5
Dage, lv = lm.dummies(clean.age_days)
X = lm.design(la, wcc, clean.superplasticizer, clean.aggregate_mm == 20)
r = lm.fit(X, y, ["const", "log age", "w/c", "SP", "20 mm"])
print(f"TSS = {r['tss']:.1f} = regression SS {r['tss'] - r['rss']:.1f} + residual SS {r['rss']:.1f};  R2 = {r['r2']:.4f};  F = {r['f']:.1f} on ({r['df_model']}, {r['df_resid']}) df, p = {r['f_p']:.2g}")
print("\nsequential (type I) ANOVA, terms added in this order:")
print(lm.anova_table(lm.anova(X, y, ["log age", "w/c", "SP", "20 mm"])))"""),
    md(r"""
The total sum of squares splits exactly into a part explained by the model and a residual part - the
Pythagorean theorem of notebook 00. The overall F test compares the model with the intercept-only model.
The sequential table splits the regression sum of squares term by term, each one measured *after* the
terms above it; the first term's share includes whatever it shares with later terms.

## Order matters when predictors are correlated
"""),
    code(r"""X2 = lm.design(wcc, la, clean.superplasticizer, clean.aggregate_mm == 20)
print("w/c first, then log age:"); print(lm.anova_table(lm.anova(X2, y, ["w/c", "log age", "SP", "20 mm"])))
print("\nt tests from the full fit (each term adjusted for all the others):")
print(lm.summary(r))
print(f"\nt^2 for SP = {r['t'][3]**2:.3f}; F for SP as the last term = {lm.nested_f(lm.fit(np.delete(X, 3, 1), y), r)['F']:.3f}")"""),
    md(r"""
When the terms are nearly uncorrelated (as here, by design of the experiment) the sequential sums of
squares barely change with the order. In observational data they can change drastically, which is why
"type I" tables are hard to read and most software reports "type III" tests - each term adjusted for every
other - which are exactly the t tests of the full fit (t² = F for a single-column term).

## General linear hypotheses
"""),
    code(r"""Xf = lm.design(wcc, Dage, clean.superplasticizer, clean.aggregate_mm == 20)
names = ["const", "w/c"] + [f"age{a}" for a in lv] + ["SP", "20mm"]
rf = lm.fit(Xf, y, names)
k = len(names)
rows = []
Rm = np.zeros((4, k)); Rm[np.arange(4), 2 + np.arange(4)] = 1
h = lm.linear_hypothesis(rf, Rm); rows.append(("all four age effects are zero", h["F"], h["df1"], h["p"]))
Rm = np.zeros((1, k)); Rm[0, [4, 5]] = [1, -1]
h = lm.linear_hypothesis(rf, Rm); rows.append(("age 56 d = age 90 d", h["F"], h["df1"], h["p"]))
Rm = np.zeros((1, k)); Rm[0, 1] = 1
h = lm.linear_hypothesis(rf, Rm, [-40.0]); rows.append(("w/c slope = -40 MPa per unit", h["F"], h["df1"], h["p"]))
table(rows, ["hypothesis R b = r", "F", "df", "p"], "%.4g")
c = lm.contrast(rf, [0, 0, 0, 0, -1, 1, 0, 0])
print(f"\ncontrast age 90 - age 56: {c['estimate']:.2f} MPa, se {c['se']:.2f}, 95 % CI ({c['ci'][0]:.2f}, {c['ci'][1]:.2f})")"""),
    md(r"""
Any linear statement about the coefficients - a block is zero, two effects are equal, a slope has a given
value - is a hypothesis R b = r, tested by F = (Rb − r)′[R(X′X)⁻¹R′]⁻¹(Rb − r)/(q s²). The same algebra gives
contrasts with intervals: the strength gain from 56 to 90 days has an interval that would include
zero only for much smaller samples: the gain from 56 to 90 days is 6.4 MPa against about 26 from 3 to 28,
so curing continues past 56 days at a slowing rate - and the test says the data can tell.

## Interpreting p-values with many tests
"""),
    code(r"""pv = []
for k_ in range(2000):
    gk = R(k_); Xn = lm.add_constant(gk.normal(size=(40, 8))); yn = gk.normal(size=40)
    pv.append(lm.fit(Xn, yn)["p"][1:].min())
print(f"with 8 pure-noise predictors, the smallest of the eight p-values is below 0.05 in {np.mean(np.array(pv) < 0.05):.1%} of datasets")
print(f"Bonferroni (0.05/8): {np.mean(np.array(pv) < 0.05 / 8):.1%}")"""),
    md(r"""
Eight predictors mean eight tests; the chance that at least one shows p < 0.05 by luck alone is about a
third. The joint F test, or a multiplicity correction, is the honest summary when many coefficients are
screened - and the selection bias this creates when the "significant" ones are then kept is the subject of
notebook 09.
"""),
]

NOTEBOOKS["04_diagnostics_residuals_leverage_influence"] = [
    md(r"""
# 04 · Diagnostics: residuals, leverage and influence

The fit of notebook 02 is a claim about every observation; the diagnostics ask each observation whether it
agrees. Residual plots reveal curvature and unequal scatter, Q-Q plots check the error distribution, the hat
matrix measures how far a point sits from the others in x, and Cook's distance and DFFITS measure how much
the fit would change without it. This notebook builds them, applies them to the concrete data before and
after cleaning, and shows what Anscombe's third and fourth datasets look like through them.
"""),
    setup_cell(["from engregress import linear as lm, diagnostics as dg, datasets, models"]),
    md("## Residual plots"),
    code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
cc = cc[cc.water_cement > 0]
def design_concrete(d):
    lac = np.log(d.age_days.to_numpy()) - np.log(d.age_days.to_numpy()).mean(); wcc = d.water_cement.to_numpy() - 0.5
    return lm.design(lac, wcc, d.superplasticizer, d.cement_kg_m3 - 360, d.aggregate_mm == 20, lac * wcc)
X = design_concrete(cc)
r = lm.fit(X, cc.strength_MPa.to_numpy())
res = dg.residuals(r); inf = dg.influence(r)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
ax[0].scatter(r["fitted"], res["studentized_external"], s=8); ax[0].axhline(0, color="k", lw=0.5); ax[0].set_title("studentised residuals vs fitted (psi rows still in)")
q = dg.qq(res["studentized_external"]); ax[1].scatter(q["theoretical"], q["sample"], s=8); ax[1].plot([-3, 3], [-3, 3], "k", lw=0.5); ax[1].set_title("normal Q-Q")
ax[2].scatter(inf["hat"], res["studentized_external"], s=8); ax[2].axvline(2 * r["n_params"] / r["n"], color="r", lw=0.5); ax[2].set_title("residual vs leverage"); plt.show()
flag = np.flatnonzero(np.abs(res["studentized_external"]) > 4)
print("rows with |studentised residual| > 4:", flag.tolist(), "strengths:", cc.strength_MPa.to_numpy()[flag].round(0).tolist())"""),
    md(r"""
With the psi rows still in, the residual plot has four points with studentised residuals in the hundreds,
and the Q-Q plot is a flat line with four points off the chart: the errors cannot possibly be normal. The
diagnostics have found the documented fault without being told about it. Externally studentised residuals
(each computed with that point *left out* of the variance estimate) are the right scale: a gross outlier
inflates s and hides itself in the ordinary residuals.

## Leverage: the hat matrix
"""),
    code(r"""clean = cc[cc.strength_MPa < 1000]
X = design_concrete(clean)
r = lm.fit(X, clean.strength_MPa.to_numpy()); res = dg.residuals(r); inf = dg.influence(r)
print(f"hat values: mean = p/n = {inf['hat'].mean():.4f}, max {inf['hat'].max():.4f}; {int(inf['high_leverage'].sum())} points above 2p/n")
an = models.anscombe()
for k in (3, 4):
    rk = lm.fit(lm.design(an[f"x{k}"]), an[f"y{k}"]); ik = dg.influence(rk); rk_res = dg.residuals(rk)
    j = int(np.argmax(ik["cooks_d"]))
    print(f"Anscombe {k}: point {j} has leverage {ik['hat'][j]:.3f}, studentised residual {rk_res['studentized_external'][j]:.1f}, Cook's D {ik['cooks_d'][j]:.2f}")
print("(dataset 3 without its outlier is an exact line, so the leave-one-out residual SD is ~0 and the studentised residual is enormous; dataset 4's point has h = 1 and no defined residual)")"""),
    md(r"""
The hat value h_ii says how much observation i pulls its own fitted value: h = 1 means the line passes
through the point whatever its y (Anscombe's fourth dataset, where one point at x = 19 determines the
slope alone and its residual is identically zero). Leverage is a property of x alone; it flags points that
*could* be influential. Whether they are depends on y.

## Influence: Cook's distance and DFFITS
"""),
    code(r"""fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].stem(inf["cooks_d"], markerfmt=" ", basefmt=" "); ax[0].axhline(4 / r["n"], color="r", lw=0.6); ax[0].set_title("Cook's distance (red: 4/n)")
ax[1].scatter(inf["hat"], res["studentized_external"], s=10 + 400 * inf["cooks_d"]); ax[1].set_title("residual vs leverage, size = Cook's D"); plt.show()
top = np.argsort(-inf["cooks_d"])[:5]
table([(int(i), clean.age_days.to_numpy()[i], clean.water_cement.to_numpy()[i], clean.strength_MPa.to_numpy()[i], inf["hat"][i], res["studentized_external"][i], inf["cooks_d"][i], inf["dffits"][i]) for i in top],
      ["row", "age", "w/c", "strength", "leverage", "stud. resid", "Cook's D", "DFFITS"], "%.3f")
r_drop = lm.fit(np.delete(X, top[0], 0), np.delete(clean.strength_MPa.to_numpy(), top[0]))
print("\ncoefficient change from dropping the most influential point (in se units):", ((r["coef"] - r_drop["coef"]) / r["se"]).round(2))"""),
    md(r"""
Cook's distance combines residual and leverage into the change the fit undergoes when a point is deleted,
in units of the coefficients' covariance. On the cleaned concrete data the largest value is well below 1
and the most influential point moves no coefficient by more than a small fraction of its standard error:
no single specimen drives the conclusions. That sentence, with the numbers behind it, belongs in a report.

## Patterns that residual plots reveal
"""),
    code(r"""fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
rr = lm.fit(lm.design(clean.age_days), clean.strength_MPa.to_numpy())
ax[0].scatter(rr["fitted"], rr["resid"], s=6); ax[0].axhline(0, color="k", lw=0.5); ax[0].set_title("age entered linearly: curvature")
ax[1].scatter(r["fitted"], r["resid"], s=6); ax[1].axhline(0, color="k", lw=0.5); ax[1].set_title("log(age): no curvature, but a fan")
ax[2].scatter(clean.water_cement, dg.partial_residual(r, 2), s=6); ax[2].set_title("partial residual for w/c"); plt.show()
print(f"correlation of |residual| with fitted value: {np.corrcoef(np.abs(r['resid']), r['fitted'])[0, 1]:.3f} - the scatter grows with strength (notebook 05)")"""),
    md(r"""
Residuals against fitted values is the single most useful plot in regression. A bow shape means a missing
transformation or term (age entered linearly); a fan means the variance changes with the mean
(heteroscedasticity, the next notebook's subject). Partial-residual plots show the shape of each
predictor's effect after the others are removed - a straight line for w/c says the linear term is adequate.
"""),
]

NOTEBOOKS["05_heteroscedasticity_wls_and_robust_errors"] = [
    md(r"""
# 05 · Heteroscedasticity: tests, weighted least squares and robust standard errors

When the error variance changes across the data, least squares still gives unbiased coefficients but
wrong standard errors - often too small where it matters - and wastes information. This notebook tests
for the problem (Breusch-Pagan, White), fixes the inference with heteroscedasticity-consistent (sandwich)
covariances, fixes the estimation with weighted least squares when the variance pattern is known or can be
modelled, and shows by simulation which fix does what.
"""),
    setup_cell(["from engregress import linear as lm, diagnostics as dg, errors as er, datasets, models"]),
    md("## Seeing it and testing for it"),
    code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = clean.strength_MPa.to_numpy()
lac = np.log(clean.age_days.to_numpy()) - np.log(clean.age_days.to_numpy()).mean(); wcc = clean.water_cement.to_numpy() - 0.5
X = lm.design(lac, wcc, clean.superplasticizer, clean.cement_kg_m3 - 360, clean.aggregate_mm == 20, lac * wcc)
r = lm.fit(X, y, ["const", "log age", "w/c", "SP", "cement", "20 mm", "age x w/c"])
bp = dg.breusch_pagan(r, lm.design(r["fitted"])); wh = dg.white(r)
print(f"Breusch-Pagan on the fitted value: LM = {bp['LM']:.2f}, p = {bp['p']:.3g};  White: LM = {wh['LM']:.2f}, p = {wh['p']:.3g}")
bins = pd.qcut(r["fitted"], 6); sd_by_bin = pd.Series(r["resid"]).groupby(bins, observed=True).std()
print("residual SD by sextile of fitted strength:", sd_by_bin.round(2).tolist())"""),
    md(r"""
The residual SD roughly triples from the weakest to the strongest specimens: the scatter is proportional to
the mean (a 6 % coefficient of variation, as a testing lab would expect). Breusch-Pagan regresses the squared
residuals on chosen variables and tests the regression; White's version uses all squares and cross products
of the predictors and needs no guess about the pattern. Both reject here.

## Robust (sandwich) standard errors
"""),
    code(r"""rows = [("OLS (assumes constant variance)", r["se"])]
for kind in ("HC0", "HC1", "HC2", "HC3"):
    rows.append((kind, er.hc(r, kind)["se"]))
table([(nm, *se.round(4)) for nm, se in rows], ["covariance"] + r["names"], "%.4f")"""),
    md(r"""
White's estimator replaces σ²(X′X)⁻¹ with (X′X)⁻¹ X′ diag(e²) X (X′X)⁻¹, letting each observation carry its own
squared residual as a variance estimate. HC1-HC3 correct its small-sample bias; HC3 (dividing by (1 − h)²) is
the usual recommendation. Here the robust standard errors differ from the OLS ones by up to 10 %, in both
directions: the OLS se of the w/c effect was too small, that of the age effect slightly too large.

## Weighted least squares
"""),
    code(r"""w = 1 / r["fitted"] ** 2                                        # variance proportional to mean^2 -> weights 1/mean^2
rw = lm.wls(X, y, w, r["names"])
fw = er.feasible_wls(X, y, lm.design(np.log(r["fitted"])), r["names"])
table([(nm, b, s1, bw, s2, bf, s3) for nm, b, s1, bw, s2, bf, s3 in zip(r["names"], r["coef"], er.hc(r, "HC3")["se"], rw["coef"], rw["se"], fw["coef"], fw["se"])],
      ["term", "OLS coef", "HC3 se", "WLS coef", "WLS se", "FWLS coef", "FWLS se"], "%.4f")
print(f"\nvariance model from FWLS: log(e^2) = {fw['variance_model'][0]:.2f} + {fw['variance_model'][1]:.2f} log(fitted)  ->  sd proportional to mean^{fw['variance_model'][1] / 2:.2f}")"""),
    md(r"""
If the variance pattern is known - here proportional to the square of the mean - weighting each observation
by the inverse variance is the efficient estimator and its standard errors are correct. Feasible WLS
estimates the pattern from the squared residuals (log e² on log fitted gives twice the power of the mean) and
gets almost the same answer: the exponent comes out near 2 for the variance, so the SD is proportional to
the mean - the constant-CV model a testing laboratory would assume. WLS changes the
coefficients slightly and tightens the standard errors; HC3 changes only the standard errors.

## What each fix does, by simulation
"""),
    code(r"""rows = []
for n in (30, 100):
    cov_ols = cov_hc3 = cov_wls = 0; se_ols = se_hc3 = se_wls = 0.0
    for k in range(600):
        d = models.heteroscedastic(n, R(k), sd_fn=lambda x: 0.3 + 1.0 * np.abs(x))
        Xk = lm.design(d["x"]); rk = lm.fit(Xk, d["y"]); hk = er.hc(rk, "HC3"); wk = lm.wls(Xk, d["y"], 1 / (0.3 + np.abs(d["x"])) ** 2)
        cov_ols += rk["ci"][1, 0] <= 2 <= rk["ci"][1, 1]; cov_hc3 += hk["ci"][1, 0] <= 2 <= hk["ci"][1, 1]; cov_wls += wk["ci"][1, 0] <= 2 <= wk["ci"][1, 1]
        se_ols += rk["se"][1]; se_hc3 += hk["se"][1]; se_wls += wk["se"][1]
    rows.append((n, cov_ols / 600, cov_hc3 / 600, cov_wls / 600, se_ols / 600, se_hc3 / 600, se_wls / 600))
table(rows, ["n", "OLS coverage", "HC3 coverage", "WLS coverage", "OLS se", "HC3 se", "WLS se (true weights)"], "%.3f")"""),
    md(r"""
With the variance growing with |x|, the OLS interval for the slope covers only about 85-90 %; HC3 restores
nominal coverage with a larger, honest standard error; WLS with the right weights covers nominally with a
*smaller* standard error, because it uses the precise observations more. Robust standard errors protect the
inference; weighting improves the estimate. Use HC3 when you do not trust a variance model, WLS when you do.
"""),
]

NOTEBOOKS["06_correlated_errors_and_time_series_regression"] = [
    md(r"""
# 06 · Correlated errors: time-series regression

Daily energy use depends on temperature - and on yesterday's energy use, because what the regression
leaves out (occupancy, weather fronts, equipment states) persists from day to day. Autocorrelated errors
leave the coefficients unbiased but make OLS standard errors far too small. This notebook fits the
building-energy data, detects the autocorrelation (Durbin-Watson, Breusch-Godfrey, the residual ACF),
repairs the inference with Newey-West standard errors and the estimation with Cochrane-Orcutt/GLS, and
finds the retrofit hidden in the record.
"""),
    setup_cell(["from engregress import linear as lm, diagnostics as dg, errors as er, datasets"]),
    md("## The data and its faults"),
    code(r"""en = pd.read_csv(datasets.path("energy.csv"), comment="#")
print(f"{len(en)} days; missing readings: {int(en.energy_kWh.isna().sum())}")
ratio = en.energy_kWh / en.energy_kWh.rolling(31, center=True, min_periods=10).median()
print("days whose reading exceeds 1.5x the local median:", en.day[ratio > 1.5].tolist())
fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True); ax[0].plot(en.day, en.energy_kWh, lw=0.7); ax[0].set_ylabel("kWh"); ax[1].plot(en.day, en.temp_C, lw=0.7, color="C1"); ax[1].set_ylabel("temp C"); plt.show()
ok = en.energy_kWh.notna() & (ratio < 1.5)
d = en[ok].copy()
d["hdd"] = np.maximum(15 - d.temp_C, 0); d["cdd"] = np.maximum(d.temp_C - 22, 0)"""),
    md(r"""
A gap of nine days (meter outage) and a week of doubled readings (a cumulative meter read instead of a daily
one) are visible in the series and are removed on documented grounds. The model is the standard degree-day
one: a base load, a heating term proportional to (15 − T)⁺, a cooling term proportional to (T − 22)⁺, and
weekday and holiday effects.

## OLS, and why its standard errors are wrong here
"""),
    code(r"""X = lm.design(d.hdd, d.cdd, d.weekday, d.holiday); y = d.energy_kWh.to_numpy()
r = lm.fit(X, y, ["base", "heating per HDD", "cooling per CDD", "weekday", "holiday"])
print(lm.summary(r))
print(f"\nDurbin-Watson = {dg.durbin_watson(r['resid']):.3f} (2 means no autocorrelation);  Breusch-Godfrey (3 lags): p = {dg.breusch_godfrey(r, 3)['p']:.2g}")
acf = er.acf(r["resid"], 20)
fig, ax = plt.subplots(figsize=(7, 3)); ax.stem(range(21), acf); ax.axhspan(-2 / np.sqrt(len(y)), 2 / np.sqrt(len(y)), alpha=0.2); ax.set_title("residual autocorrelation"); plt.show()"""),
    md(r"""
Residuals are correlated at lag 1 with coefficient about 0.6 and decay geometrically: the signature of AR(1)
errors. Positive autocorrelation means the sample contains fewer independent observations than its row
count, so the OLS standard errors - computed as if the 700 days were independent - overstate the precision,
typically by a factor of √((1 + ρ)/(1 − ρ)) ≈ 2.

## Repairing the inference: Newey-West; repairing the estimate: Cochrane-Orcutt and GLS
"""),
    code(r"""hac = er.hac(r); co = er.cochrane_orcutt(X, y, r["names"]); pw = er.cochrane_orcutt(X, y, r["names"], prais_winsten=True)
gls_ = er.gls(X, y, er.ar1_covariance(len(y), co["rho"]), r["names"])
table([(nm, b, s, h, c_, cs, gb, gs) for nm, b, s, h, c_, cs, gb, gs in zip(r["names"], r["coef"], r["se"], hac["se"], co["coef"], co["se"], gls_["coef"], gls_["se"])],
      ["term", "OLS", "OLS se", f"HAC se ({hac['lags']} lags)", "Cochrane-Orcutt", "CO se", "GLS (rho from CO)", "GLS se"], "%.3f")
print(f"\nestimated rho: Cochrane-Orcutt {co['rho']:.3f} ({co['iterations']} iterations), Prais-Winsten {pw['rho']:.3f}")"""),
    md(r"""
Newey-West keeps the OLS coefficients and corrects their covariance for autocorrelation up to a chosen lag
(the standard errors roughly double, as predicted). Cochrane-Orcutt estimates ρ from the residuals,
quasi-differences the data (y_t − ρy_{t−1}), refits and iterates; it is GLS for an AR(1) error, and its
standard errors are both honest and smaller than the HAC ones because it uses the error structure rather
than merely tolerating it. The coefficients barely move - as they should, since OLS was unbiased.

## The change in the record
"""),
    code(r"""rows = []
for cut in range(200, 600, 25):
    seg = (d.day >= cut).astype(float).to_numpy()
    Xc = np.column_stack([X, seg * d.hdd.to_numpy()])
    rc = lm.fit(Xc, y); rows.append((cut, rc["rss"], rc["coef"][-1]))
best = min(rows, key=lambda t: t[1])
print(f"the heating slope changes most convincingly at day {best[0]}: slope change {best[2]:.2f} kWh per degree-day (RSS minimised)")
seg = (d.day >= best[0]).astype(float).to_numpy(); Xc = np.column_stack([X, seg * d.hdd.to_numpy()])
rc = er.cochrane_orcutt(Xc, y, r["names"] + ["heating change after retrofit"])
print(lm.summary(rc))
fig, ax = plt.subplots(figsize=(7, 3)); ax.plot([t[0] for t in rows], [t[1] for t in rows]); ax.set_xlabel("candidate change day"); ax.set_ylabel("RSS"); plt.show()"""),
    md(r"""
A change in the heating slope is a term (after-retrofit indicator) × (degree-days); searching the change day
over a grid and keeping the one with the smallest RSS locates the retrofit within a few weeks of day 500 and
estimates a 25 % reduction in heating sensitivity, with Cochrane-Orcutt inference. A search over the change
point uses the data to choose a model, so the final p-value is optimistic (notebook 09); the size of the
effect and its interval are what to report, with the method stated.
"""),
]

NOTEBOOKS["07_multicollinearity"] = [
    md(r"""
# 07 · Multicollinearity

When predictors are nearly linear combinations of each other, the data cannot tell their effects apart:
coefficients swing wildly from sample to sample, standard errors balloon, and signs flip - while the fitted
values and predictions stay perfectly good. This notebook measures the problem (correlations, variance
inflation factors, the condition number and the eigenvectors that name the offending combination), shows
what it does and does not harm, and introduces the remedies: centring, dropping or combining variables,
principal components, and the shrinkage of notebook 10.
"""),
    setup_cell(["from engregress import linear as lm, diagnostics as dg, models, multivariate as mv, datasets"]),
    md("## The Hald cement data"),
    code(r"""hd = models.hald(); Xh = lm.add_constant(hd["X"]); r = lm.fit(Xh, hd["y"], hd["names"])
print(lm.summary(r))
print("\nrow sums of x1..x4:", hd["X"].sum(axis=1).round(0).tolist(), " (the ingredients add to ~98 %: one is almost determined by the others)")
print("VIF:", dg.vif(Xh)[1:].round(1).tolist(), "  scaled condition number:", round(dg.condition_number(Xh)["kappa"], 1))"""),
    md(r"""
Four cement ingredients explain 98 % of the heat of hydration, yet not one coefficient is significant at 5 %.
The ingredients sum to nearly 100 %, so any one is nearly a linear function of the other three: the VIFs of
x2 and x4 exceed 250 (standard errors 16 times what they would be with uncorrelated predictors) and the
scaled condition number is in the thousands. The fit is excellent; the individual effects are unidentifiable.

## What collinearity harms and what it does not
"""),
    code(r"""rows = []
for corr in (0.0, 0.9, 0.99, 0.999):
    coefs, preds = [], []
    for k in range(300):
        d = models.collinear(60, R(k), corr=corr); Xk = lm.add_constant(d["X"]); rk = lm.fit(Xk, d["y"])
        coefs.append(rk["coef"][1]); preds.append(float(np.array([1, 1.0, 1.0]) @ rk["coef"]))
    rows.append((corr, float(np.std(coefs)), float(np.mean(np.abs(np.array(coefs) - 2) > 1)), float(np.std(preds)), dg.vif(lm.add_constant(models.collinear(60, R(0), corr=corr)["X"]))[1]))
table(rows, ["corr(x1, x2)", "sd of b1 over 300 samples", "P(|b1 - 2| > 1)", "sd of prediction at (1, 1)", "VIF"], "%.3f")"""),
    md(r"""
As the correlation between x₁ and x₂ rises, the sampling SD of b₁ explodes (VIF measures exactly this ratio
of variances) and the estimate is often off by more than its true value - but the prediction at a point
inside the data cloud stays as precise as ever. Collinearity is a problem for *interpretation*, not for
*prediction* within the range of the data. Along the direction where x₁ ≈ x₂ the data carry information;
along x₁ − x₂ they carry almost none, and the coefficients are what live there.

## Naming the near-dependency
"""),
    code(r"""Z = (hd["X"] - hd["X"].mean(0)) / hd["X"].std(0, ddof=1)
vals, vecs = np.linalg.eigh(Z.T @ Z / (len(Z) - 1))
print("eigenvalues of the correlation matrix:", vals.round(4).tolist())
print("eigenvector of the smallest:", vecs[:, 0].round(3).tolist(), " -> the combination ~ 0.5 x1 + 0.5 x2 + 0.5 x3 + 0.5 x4 is nearly constant")
rows = []
for drop, nm in ((None, "all four"), (3, "drop x4"), (1, "drop x2")):
    cols = [j for j in range(5) if j != (drop + 1 if drop is not None else -1)]
    rk = lm.fit(Xh[:, cols], hd["y"]); rows.append((nm, rk["adj_r2"], rk["sigma"], max(dg.vif(Xh[:, cols])[1:]), ", ".join(f"{c:.2f}" for c in rk["coef"][1:])))
table(rows, ["model", "adj R2", "residual sd", "max VIF", "coefficients"], "%.3f")"""),
    md(r"""
The eigenvector of the smallest eigenvalue of the correlation matrix names the near-constant combination
(all four with equal weight - the mixture constraint). Dropping either x4 or x2 removes the collinearity
with essentially no loss of fit, and the remaining coefficients are estimated precisely and agree with
chemistry. Which to drop is a subject-matter decision; the data cannot make it.

## Principal components as predictors
"""),
    code(r"""sp = pd.read_csv(datasets.path("spectra.csv"), comment="#")
A = sp.filter(like="a1").to_numpy(); ok = A.max(axis=1) < 0.9 - 1e-9; A, cA = A[ok], sp.conc_A.to_numpy()[ok]
p = mv.pca(A)
print(f"100 wavelengths, {len(A)} samples: OLS is impossible (p > n). PCA: first 3 components explain {100 * p['explained_ratio'][:3].sum():.1f} % of the spectral variance")
rows = []
for k in (1, 2, 3, 5, 10):
    rk = mv.pcr(A, cA, k); rows.append((k, float(np.sqrt(np.mean(rk["resid"] ** 2)))))
table(rows, ["components", "RMSE of concentration A (g/L), in-sample"], "%.4f")"""),
    md(r"""
A spectrum has a hundred predictors for eighty samples and they are almost perfectly collinear - neighbouring
wavelengths move together. Principal component regression replaces the wavelengths by a few orthogonal
scores that carry nearly all of their variance; three components predict the concentration to a few
hundredths of a g/L. Notebook 18 takes this further with partial least squares, which chooses the
components for their covariance with y rather than their variance alone.
"""),
]

NOTEBOOKS["08_transformations_polynomials_and_splines"] = [
    md(r"""
# 08 · Transformations, polynomials and splines

A straight line in the wrong variables is a wrong model; a curve in the right variables is still a linear
model, because "linear" refers to the coefficients. This notebook chooses a response transformation by the
Box-Cox profile likelihood, compares polynomials with regression splines (truncated powers, B-splines and
natural cubic splines) as ways of letting the data choose the curve, and shows where each goes wrong: at
the boundaries, and in extrapolation.
"""),
    setup_cell(["from engregress import linear as lm, transforms as tr, diagnostics as dg, datasets, models, selection as sel"]),
    md("## Box-Cox: let the data choose the power"),
    code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = clean.strength_MPa.to_numpy(); la = np.log(clean.age_days.to_numpy()); lac = la - la.mean(); wcc = clean.water_cement.to_numpy() - 0.5
X = lm.design(lac, wcc, clean.superplasticizer, clean.cement_kg_m3 - 360, clean.aggregate_mm == 20, lac * wcc)
bc = tr.box_cox_search(X, y)
print(f"Box-Cox: lambda_hat = {bc['lambda']:.2f}, 95 % interval ({bc['ci'][0]:.2f}, {bc['ci'][1]:.2f})")
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.plot(bc["lambdas"], bc["loglik"]); ax.axvspan(*bc["ci"], alpha=0.2); ax.set_xlabel("lambda"); ax.set_ylabel("profile log-likelihood"); plt.show()
rows = []
for lam, nm in ((1.0, "raw strength"), (0.5, "sqrt strength"), (0.0, "log strength")):
    rt = lm.fit(X, tr.box_cox(y, lam)); rows.append((nm, dg.breusch_pagan(rt, lm.design(rt["fitted"]))["p"], dg.reset(rt)["p"], dg.jarque_bera(rt["resid"])["p"]))
table(rows, ["response scale", "Breusch-Pagan p (variance)", "RESET p (mean function)", "Jarque-Bera p (normality)"], "%.3g")"""),
    md(r"""
The profile likelihood peaks between λ = 0.5 and 0.8, with an interval that excludes both the raw scale
(λ = 1) and the log scale (λ = 0). The table says why: on the raw scale the mean function is right but the
variance grows with the mean; on the log scale the variance is nearly stable but the mean function bends
(RESET rejects). Box-Cox compromises. A transformation can fix the mean, the variance and the error
distribution at once - or, as here, trade one problem for another, in which case the better route is to
keep the scale on which the mean is linear and model the variance (notebook 05's weighted least squares).
The project (notebook 19) takes that route.

## Polynomials versus splines on a known curve
"""),
    code(r"""d = models.nonlinear_truth(120, R(1), sd=0.25); x, yt = d["x"], d["y"]; xx = np.linspace(0, 1, 300)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for deg, c_ in ((3, "C1"), (6, "C2"), (12, "C3")):
    rr = lm.fit(lm.add_constant(lm.polynomial(x, deg)), yt); ax[0].plot(xx, lm.add_constant(lm.polynomial(xx, deg)) @ rr["coef"], color=c_, label=f"polynomial degree {deg}")
ax[0].scatter(x, yt, s=6, color="0.5"); ax[0].plot(xx, d["f"](xx), "k--", label="truth"); ax[0].set_ylim(-2, 2.5); ax[0].legend(fontsize=8)
knots = tr.quantile_knots(x, 4)
for name, basis, c_ in (("cubic B-spline, 4 knots", lambda t: tr.bspline(t, knots, 3, boundary=(0, 1))[:, 1:], "C1"), ("natural cubic spline, 4 knots", lambda t: tr.natural_spline(t, knots, boundary=(0, 1)), "C2")):
    rr = lm.fit(lm.add_constant(basis(x)), yt); ax[1].plot(xx, lm.add_constant(basis(xx)) @ rr["coef"], color=c_, label=f"{name} ({rr['n_params']} params)")
ax[1].scatter(x, yt, s=6, color="0.5"); ax[1].plot(xx, d["f"](xx), "k--", label="truth"); ax[1].set_ylim(-2, 2.5); ax[1].legend(fontsize=8); plt.show()"""),
    md(r"""
A degree-12 polynomial wiggles between the points and swings at the ends (Runge's phenomenon); the cubic
cannot bend enough. Splines are piecewise cubics joined smoothly at knots: they bend locally without global
consequences, and a natural spline is forced to be linear beyond the boundary knots, which tames the ends.
With the same number of parameters a spline is almost always the better basis for an unknown smooth curve.

## Choosing the number of knots by cross-validation
"""),
    code(r"""rows = []
for K in range(1, 13):
    kn = tr.quantile_knots(x, K); B = lm.add_constant(tr.natural_spline(x, kn, boundary=(0, 1)))
    cv = sel.loocv(B, yt); rows.append((K, K + 2, cv["rmse"], lm.fit(B, yt)["sigma"]))
table(rows, ["interior knots", "parameters", "LOOCV RMSE", "in-sample residual sd"], "%.4f")
print("noise sd of the truth: 0.25")"""),
    md(r"""
The in-sample residual SD falls for ever as knots are added; the leave-one-out error falls, flattens and
then rises as the spline starts to follow noise. The minimum lies near the number of knots that resolves the
true curve's features, and a few knots either way change little - which is why quantile-placed knots and a
CV-chosen count are a sound default. The smoothing splines of notebook 17 make the knot count unnecessary.

## The hinge: a broken-stick model for the energy data
"""),
    code(r"""en = pd.read_csv(datasets.path("energy.csv"), comment="#").dropna()
ratio = en.energy_kWh / en.energy_kWh.rolling(31, center=True, min_periods=10).median(); en = en[ratio < 1.5]
rows = []
for k1, k2 in ((12, 20), (15, 22), (17, 24), (15, 25)):
    B = lm.design(np.maximum(k1 - en.temp_C, 0), np.maximum(en.temp_C - k2, 0), en.weekday, en.holiday); rr = lm.fit(B, en.energy_kWh.to_numpy())
    rows.append((k1, k2, rr["rss"], rr["coef"][1], rr["coef"][2]))
table(rows, ["heating base (C)", "cooling base (C)", "RSS", "heating slope", "cooling slope"], "%.4g")
B = lm.add_constant(tr.natural_spline(en.temp_C.to_numpy(), [5, 10, 15, 20, 25], boundary=(-10, 32))); B = np.column_stack([B, en.weekday, en.holiday]); rs = lm.fit(B, en.energy_kWh.to_numpy())
tt = np.linspace(-8, 30, 200); fig, ax = plt.subplots(figsize=(7, 3.6)); ax.scatter(en.temp_C, en.energy_kWh - rs["coef"][-2] * en.weekday, s=4, alpha=0.4)
ax.plot(tt, lm.add_constant(tr.natural_spline(tt, [5, 10, 15, 20, 25], boundary=(-10, 32))) @ rs["coef"][:7], "k", label="natural spline in temperature"); ax.legend(); ax.set_xlabel("temp C"); plt.show()"""),
    md(r"""
The degree-day model is a spline with two knots whose positions (the balance temperatures) are usually
assumed; scanning them shows the data prefer bases near 15 °C and 22 °C, the values the generator used. A
natural spline with several knots finds the same hockey-stick shape without being told where it bends - a
useful check that the physical model's form is right before its parameters are interpreted.
"""),
]

NOTEBOOKS["09_model_selection_and_cross_validation"] = [
    md(r"""
# 09 · Model selection and cross-validation

Adding a predictor never increases the residual sum of squares, so fit alone cannot choose a model. This
notebook builds the tools that can: adjusted R², Mallows' Cp, AIC and BIC (fit penalised by size); best-subset
and stepwise searches; and cross-validation, the direct estimate of prediction error. It then shows the
bias-variance trade-off that all of them negotiate, and the selection bias that makes the chosen model's
own p-values untrustworthy.
"""),
    setup_cell(["from engregress import linear as lm, selection as sel, datasets, diagnostics as dg"]),
    md("## Criteria that penalise size"),
    code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = clean.strength_MPa.to_numpy(); la = np.log(clean.age_days.to_numpy()) - np.log(clean.age_days.to_numpy()).mean(); wcc = clean.water_cement.to_numpy() - 0.5
cand = {"log age": la, "w/c": wcc, "SP": clean.superplasticizer.to_numpy(float), "cement": clean.cement_kg_m3.to_numpy() - 360, "20 mm": (clean.aggregate_mm == 20).to_numpy(float),
        "log age x w/c": la * wcc, "w/c^2": wcc**2, "log age^2": la**2, "noise1": R(1).normal(size=len(y)), "noise2": R(2).normal(size=len(y))}
X = lm.design(*cand.values()); names = ["const"] + list(cand)
bs = sel.best_subset(X, y, "bic")
for crit in ("aic", "bic", "cp", "adj_r2"):
    b = sel.best_subset(X, y, crit)["best"]; print(f"{crit:>6}: {[names[j] for j in b['columns'][1:]]}")"""),
    md(r"""
Ten candidate terms, two of them pure noise. AIC and Cp (which are nearly equivalent) keep a larger model
than BIC, whose penalty log(n) per parameter is stricter and tends to the true model as n grows when the
true model is among the candidates. Noise variables are sometimes kept by AIC - it aims at prediction and
will pay a little bias for a little variance - and almost never by BIC.

## Searching: best subset and stepwise
"""),
    code(r"""by_size = bs["best_by_size"]
fig, ax = plt.subplots(figsize=(6.5, 3.5))
ax.plot([d["size"] for d in by_size], [d["bic"] for d in by_size], "o-", label="BIC"); ax.plot([d["size"] for d in by_size], [d["aic"] for d in by_size], "s-", label="AIC"); ax.set_xlabel("number of terms"); ax.legend(); plt.show()
fw = sel.stepwise(X, y, "bic", "forward"); bw = sel.stepwise(X, y, "bic", "backward"); both = sel.stepwise(X, y, "bic", "both")
print("forward: ", [names[j] for j in fw["columns"][1:]]); print("backward:", [names[j] for j in bw["columns"][1:]]); print("both:    ", [names[j] for j in both["columns"][1:]])
print("forward path:", [(len(c) - 1, round(v, 1)) for c, v in fw["path"]])"""),
    md(r"""
Exhaustive search over 2¹⁰ subsets takes a second here and is feasible to about 15-20 candidates; stepwise
searches scale to hundreds but can miss the best subset when predictors interact. Forward, backward and
bidirectional steps agree on this well-behaved problem. The flat bottom of the BIC curve is the honest
message: several models of 5-7 terms are nearly equivalent, and the choice among them is partly judgement.

## Cross-validation
"""),
    code(r"""rows = []
for k, d in enumerate(by_size):
    cv = sel.cross_validate(X[:, d["columns"]], y, 10, R(3)); lo = sel.loocv(X[:, d["columns"]], y)
    rows.append((d["size"], lm.fit(X[:, d["columns"]], y)["sigma"], cv["rmse"], cv["se"], lo["rmse"]))
table(rows, ["terms", "in-sample sd (MPa)", "10-fold CV RMSE", "CV se", "LOOCV RMSE"], "%.4f")
sizes = [r_[0] for r_ in rows]; mse = [r_[2] ** 2 for r_ in rows]; ses = [2 * r_[2] * r_[3] for r_ in rows]
print("one-SE rule chooses", sel.one_se_rule(sizes, mse, ses), "terms")"""),
    md(r"""
Cross-validation estimates prediction error directly by predicting data the model did not see. Ten-fold CV
and leave-one-out (computed from the PRESS residuals without refitting) agree closely. The minimum is
shallow; the one-standard-error rule picks the smallest model whose CV error is within one se of the best,
which guards against choosing complexity the data cannot support.

## The bias-variance trade-off
"""),
    code(r"""truth = lambda t: np.sin(2 * np.pi * t) + 0.5 * t
grid = np.linspace(0.02, 0.98, 60)
def poly_fit(deg):
    return lambda xx, yy, xg: lm.add_constant(lm.polynomial(xg, deg)) @ lm.fit(lm.add_constant(lm.polynomial(xx, deg)), yy)["coef"]
rows = []
for deg in (1, 2, 3, 5, 8, 12):
    bv = sel.bias_variance(truth, grid, poly_fit(deg), 40, 0.3, 300, R(4)); rows.append((deg, bv["mean_bias2"], bv["mean_variance"], bv["mean_bias2"] + bv["mean_variance"] + 0.09))
table(rows, ["polynomial degree", "bias^2", "variance", "expected squared error"], "%.4f")"""),
    md(r"""
Simulating 300 datasets from a known curve makes the decomposition visible: low-degree fits are biased
(they cannot follow the curve), high-degree fits are variable (they follow the noise), and the expected
squared error is smallest in between. Every selection criterion is an estimate of this curve from a single
dataset; cross-validation estimates it most directly.

## Selection bias: the chosen model's p-values lie
"""),
    code(r"""rej_naive, rej_split = 0, 0
for k in range(300):
    gk = R(100 + k); Xn = lm.add_constant(gk.normal(size=(60, 10))); yn = gk.normal(size=60)
    cols = sel.best_subset(Xn, yn, "aic", max_size=4)["best"]["columns"]
    if len(cols) > 1:
        rej_naive += lm.fit(Xn[:, cols], yn)["f_p"] < 0.05
        tr_, te_ = sel.train_test_split(60, 0.5, gk); cols2 = sel.best_subset(Xn[tr_], yn[tr_], "aic", max_size=4)["best"]["columns"]
        rej_split += len(cols2) > 1 and lm.fit(Xn[te_][:, cols2], yn[te_])["f_p"] < 0.05
print(f"pure noise, 10 candidates: after AIC selection the F test rejects in {rej_naive / 300:.0%} of datasets (nominal 5 %)")
print(f"selecting on one half and testing on the other: {rej_split / 300:.0%}")"""),
    md(r"""
After selecting the predictors that look best, their p-values are computed as if they had been chosen in
advance - and they were chosen *because* they looked good. On pure noise the selected model's F test
"finds" an effect in a large fraction of datasets. Splitting the data, selecting on one half and testing on
the other, restores the nominal rate at the cost of half the data; stating the selection procedure and
reporting effect sizes with that caveat is the minimum honesty a report owes its reader.
"""),
]

NOTEBOOKS["10_ridge_lasso_and_elastic_net"] = [
    md(r"""
# 10 · Ridge, lasso and elastic net

Least squares is unbiased and, among unbiased linear estimators, the most precise; but a little bias can
buy a lot of variance, and when predictors are many or collinear the trade pays. Ridge regression shrinks
coefficients towards zero; the lasso shrinks some exactly to zero and so selects; the elastic net does both.
This notebook builds them (ridge in closed form, lasso by coordinate descent), reads their paths, chooses
the penalty by cross-validation, and applies them to the spectra, where ordinary least squares does not
exist.
"""),
    setup_cell(["from engregress import linear as lm, regularized as rg, selection as sel, models, datasets"]),
    md("## Ridge: shrinkage and effective degrees of freedom"),
    code(r"""d = models.collinear(60, R(0), corr=0.97); X, y = d["X"], d["y"]
rows = []
for lam in (0, 0.1, 1, 10, 100):
    rr = rg.ridge(X, y, lam); rows.append((lam, *rr["coef"][1:].round(3), rr["df"], rr["gcv"]))
table(rows, ["lambda", "b1", "b2", "effective df", "GCV"], "%.3f")
print("truth: b1 = 2, b2 = -1; OLS se of b1:", round(float(lm.fit(lm.add_constant(X), y)["se"][1]), 3))
sim = {lam: np.array([rg.ridge(models.collinear(60, R(k), corr=0.97)["X"], models.collinear(60, R(k), corr=0.97)["y"], lam)["coef"][1:] for k in range(300)]) for lam in (0, 1, 10)}
table([(lam, sim[lam].mean(0)[0], sim[lam].std(0)[0], float(np.mean((sim[lam] - [2, -1]) ** 2))) for lam in sim], ["lambda", "mean b1", "sd b1", "MSE of (b1, b2)"], "%.4f")"""),
    md(r"""
Ridge minimises RSS + λ‖b‖²: the solution (X′X + λI)⁻¹X′y pulls the coefficients towards zero, most strongly
in the directions where X′X is small - exactly the ill-determined directions of notebook 07. Over repeated
samples the ridge estimates are biased (the mean of b₁ is below 2) but far less variable, and their mean
squared error is lower than least squares' for a moderate λ. The effective degrees of freedom tr(H)
measure how much the fit has been constrained; GCV estimates prediction error and chooses λ.

## The lasso: coordinate descent and the soft threshold
"""),
    code(r"""g = R(1); n, p = 100, 12; Xl = g.normal(size=(n, p)); beta = np.r_[3, -2, 1.5, np.zeros(p - 3)]; yl = Xl @ beta + g.normal(size=n)
pth = rg.path(Xl, yl, n_lams=60)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for j in range(p): ax[0].plot(pth["lams"], pth["coefs"][:, j + 1], color="C0" if j < 3 else "0.6", lw=1.5 if j < 3 else 0.8)
ax[0].set_xscale("log"); ax[0].invert_xaxis(); ax[0].set_xlabel("lambda"); ax[0].set_title("lasso path: true predictors in blue")
rp = [rg.ridge(Xl, yl, lam)["coef"][1:] for lam in np.logspace(3, -2, 60)]
for j in range(p): ax[1].plot(np.logspace(3, -2, 60), [c[j] for c in rp], color="C0" if j < 3 else "0.6", lw=1.5 if j < 3 else 0.8)
ax[1].set_xscale("log"); ax[1].invert_xaxis(); ax[1].set_xlabel("lambda"); ax[1].set_title("ridge path: nothing reaches exactly zero"); plt.show()
cv = rg.cv_penalty(Xl, yl, pth["lams"], k=10, rng=R(2))
for lam, nm in ((cv["lam_min"], "lambda_min"), (cv["lam_1se"], "lambda_1se")):
    rr = rg.lasso(Xl, yl, lam); print(f"{nm} = {lam:.3f}: {rr['n_nonzero']} nonzero, coefficients {rr['coef'][1:4].round(2)} (truth 3, -2, 1.5), spurious kept: {int(np.sum(rr['coef'][4:] != 0))}")"""),
    md(r"""
The lasso penalty λ‖b‖₁ has a corner at zero, so coefficients hit exactly zero and stay there: the path
shows predictors entering one by one as λ falls, the true ones first. Coordinate descent solves it by
cycling through the coefficients, each update a soft-threshold of a univariate least-squares solution -
simple, exact and fast. Cross-validation over the path picks λ; the one-SE choice keeps the three true
predictors and few or no spurious ones, with coefficients shrunk somewhat below their true values (the price
of selection by shrinkage).

## Elastic net and correlated predictors
"""),
    code(r"""g = R(3); Z = g.normal(size=(100, 3)); Xg = np.column_stack([Z[:, [0]] + 0.05 * g.normal(size=(100, 4)), Z[:, 1:]])   # four near-copies of one signal
yg = 2 * Z[:, 0] + Z[:, 1] + g.normal(size=100)
for alpha, nm in ((1.0, "lasso"), (0.5, "elastic net"), (0.0, "ridge")):
    rr = rg.elastic_net(Xg, yg, 0.3, alpha); print(f"{nm:<12} coefficients on the four copies: {rr['coef'][1:5].round(2)}  (sum {rr['coef'][1:5].sum():.2f})")"""),
    md(r"""
Given four near-identical predictors, the lasso picks one more or less at random and zeroes the rest - a
different one on a different sample - while ridge spreads the effect evenly. The elastic net's mix of the two
penalties keeps groups of correlated predictors together while still selecting; it is the usual choice when
predictors come in correlated blocks, such as neighbouring wavelengths or related sensors.

## Spectra: more predictors than samples
"""),
    code(r"""sp = pd.read_csv(datasets.path("spectra.csv"), comment="#"); A = sp.filter(like="a1").to_numpy(); ok = A.max(axis=1) < 0.9 - 1e-9
A, cA, cB = A[ok], sp.conc_A.to_numpy()[ok], sp.conc_B.to_numpy()[ok]
tr_, te_ = sel.train_test_split(len(cA), 0.3, R(4))
rows = []
for nm, fitter in (("ridge (GCV)", lambda X_, y_: rg.ridge_gcv(X_, y_)["fit"]), ("lasso (CV, 1-SE)", lambda X_, y_: rg.lasso(X_, y_, rg.cv_penalty(X_, y_, rg.path(X_, y_, n_lams=40)["lams"], k=5, rng=R(5))["lam_1se"])),
                    ("elastic net 0.5 (CV)", lambda X_, y_: rg.elastic_net(X_, y_, rg.cv_penalty(X_, y_, rg.path(X_, y_, 0.5, n_lams=40)["lams"], alpha=0.5, k=5, rng=R(5))["lam_min"], 0.5))):
    rr = fitter(A[tr_], cA[tr_]); pred = lm.add_constant(A[te_]) @ rr["coef"]
    rows.append((nm, float(np.sqrt(np.mean((cA[te_] - pred) ** 2))), int(np.sum(rr["coef"][1:] != 0))))
table(rows, ["method", "test RMSE for conc. A (g/L)", "wavelengths used"], "%.4f")
wl = np.array([int(c[1:]) for c in sp.filter(like="a1").columns]); rr = rg.lasso(A[tr_], cA[tr_], rg.cv_penalty(A[tr_], cA[tr_], rg.path(A[tr_], cA[tr_], n_lams=40)["lams"], k=5, rng=R(5))["lam_1se"])
fig, ax = plt.subplots(figsize=(7, 3)); ax.stem(wl, rr["coef"][1:], markerfmt=" ", basefmt=" "); ax.set_xlabel("wavelength (nm)"); ax.set_title("lasso picks the wavelengths of analyte A's peaks (1250, 1550 nm)"); plt.show()"""),
    md(r"""
With 100 wavelengths and 54 training spectra, least squares has no solution; all three penalised fits
predict the held-out concentrations to about 0.02 g/L. The lasso uses twenty wavelengths, clustered on the
analyte's absorption peaks - an interpretable model and a cheaper instrument. Ridge uses all hundred; the
elastic net keeps groups of neighbouring wavelengths together and is slightly the most accurate here. Which
to prefer depends on whether the goal is prediction or understanding; the test set, not the training fit,
is where the comparison is made.
"""),
]

NOTEBOOKS["11_robust_and_quantile_regression"] = [
    md(r"""
# 11 · Robust and quantile regression

Least squares gives every observation a vote proportional to its squared residual, so a few wild points
can own the fit. Robust M-estimators down-weight large residuals (Huber) or discard them (Tukey's
biweight) through a reweighted least-squares loop; quantile regression models the median or any other
quantile of y given x, which is both robust and informative when the spread changes. This notebook builds
both, measures breakdown, and finds the mistyped value in the enzyme data.
"""),
    setup_cell(["from engregress import linear as lm, robust as rb, diagnostics as dg, models, datasets, nonlinear as nl"]),
    md("## Outliers in y: M-estimation by IRLS"),
    code(r"""d = models.contaminated(80, R(0), n_outliers=6, shift=25); X = lm.design(d["x"])
ols = lm.fit(X, d["y"]); hub = rb.m_estimate(X, d["y"], "huber"); tuk = rb.m_estimate(X, d["y"], "tukey"); lad = rb.lad(X, d["y"])
table([(nm, *r_["coef"].round(3), se) for nm, r_, se in (("OLS", ols, ols["se"][1]), ("Huber", hub, hub["se"][1]), ("Tukey biweight", tuk, tuk["se"][1]), ("LAD (median)", lad, np.nan))], ["estimator", "intercept", "slope", "slope se"], "%.3f")
print("truth: 1, 2")
xx = np.linspace(0, 10, 2); fig, ax = plt.subplots(1, 2, figsize=(12, 3.6)); ax[0].scatter(d["x"], d["y"], s=12)
for r_, nm, c_ in ((ols, "OLS", "C3"), (hub, "Huber", "C1"), (tuk, "Tukey", "C2")): ax[0].plot(xx, r_["coef"][0] + r_["coef"][1] * xx, color=c_, label=nm)
ax[0].legend(); ax[1].scatter(tuk["resid"] / tuk["scale"], tuk["weights"], s=12); ax[1].set_xlabel("residual / robust scale"); ax[1].set_ylabel("Tukey weight"); plt.show()"""),
    md(r"""
Six points shifted by 25 pull the OLS slope away from 2 and inflate its standard error. The Huber
estimator bounds the influence of each residual (weights c/|u| beyond the cutoff); the biweight gives zero
weight beyond 4.685 robust SDs, so the six outliers simply drop out, and the fit is what OLS would have
given on the clean data. IRLS implements both: fit, compute standardised residuals with a robust scale (the
MAD), compute weights, refit, repeat.

## Breakdown: how much contamination each estimator survives
"""),
    code(r"""g = R(1); x = g.uniform(0, 10, 100); y0 = 1 + 2 * x + g.normal(size=100); X0 = lm.design(x)
fracs = np.linspace(0, 0.45, 10)
rows = []
for nm, est in (("OLS", lambda A, b: lm.fit(A, b)["coef"][1]), ("Huber", lambda A, b: rb.m_estimate(A, b, "huber")["coef"][1]), ("Tukey", lambda A, b: rb.m_estimate(A, b, "tukey")["coef"][1]), ("Theil-Sen", lambda A, b: rb.theil_sen(A[:, 1], b)["slope"])):
    slopes = rb.breakdown_demo(X0, y0, est, lambda ys, r_: ys + 30, fracs, R(2)); rows.append((nm, *slopes.round(2)))
table(rows, ["estimator"] + [f"{f:.0%}" for f in fracs], "%.2f")"""),
    md(r"""
Replacing a growing fraction of the responses by outliers shifted upwards: OLS is wrong already at 5 % and
wanders by ±0.5 as the fraction grows; Huber holds to about 25 % and then drifts; the biweight and Theil-Sen
stay within 0.1 of the truth even at 45 %, because a *constant* shift forms a second cluster that a
redescending estimator simply ignores. Contamination that follows a different slope breaks them at their
theoretical points (50 % for a well-started biweight, 29 % for Theil-Sen). No M-estimator survives
*leverage* points - outliers in x - which must be found by the hat matrix (notebook 04).

## Quantile regression
"""),
    code(r"""het = models.heteroscedastic(300, R(3), sd_fn=lambda t: 0.3 + 1.2 * np.abs(t)); Xh = lm.design(het["x"])
fig, ax = plt.subplots(figsize=(7, 4)); ax.scatter(het["x"], het["y"], s=6, alpha=0.5); xx = np.linspace(-2, 2, 2)
for tau, c_ in ((0.1, "C3"), (0.5, "k"), (0.9, "C2")):
    q = rb.quantile(Xh, het["y"], tau); ax.plot(xx, q["coef"][0] + q["coef"][1] * xx, color=c_, label=f"tau = {tau}: slope {q['coef'][1]:.2f}")
ax.legend(); ax.set_title("conditional quantiles: the spread grows with |x|"); plt.show()
print("mean (OLS) slope:", round(float(lm.fit(Xh, het['y'])['coef'][1]), 3), " median slope:", round(float(rb.quantile(Xh, het['y'], 0.5)['coef'][1]), 3))"""),
    md(r"""
Quantile regression minimises the check loss Σρ_τ(e) with ρ_τ(e) = e(τ − 1{e<0}); τ = 0.5 gives the median
line, robust to outliers in y, and other τ give the conditional quantiles. When the spread of y changes
with x the quantile lines fan out, which the mean regression cannot show. In engineering, the 0.9 or 0.95
quantile line is often the quantity of interest: a design value, a worst-case load, a capacity.

## The enzyme data's mistyped replicate
"""),
    code(r"""ez = pd.read_csv(datasets.path("enzyme.csv"), comment="#"); e25 = ez[ez.temp_C == 25]
s, v = e25.substrate_mM.to_numpy(), e25.rate.to_numpy()
r = nl.fit(nl.michaelis_menten, s, v, nl.start_michaelis_menten(s, v))
z = r["resid"] / r["sigma"]; j = int(np.argmax(np.abs(z)))
print(f"nonlinear fit on all 24 points: Vmax = {r['coef'][0]:.3f}, Km = {r['coef'][1]:.3f}; largest standardised residual {z[j]:.1f} at S = {s[j]} mM, rate {v[j]} (its replicates: {v[(s == s[j]) & (np.arange(24) != j)].round(3).tolist()})")
keep = np.arange(24) != j; rc = nl.fit(nl.michaelis_menten, s[keep], v[keep], r["coef"])
print(f"without it: Vmax = {rc['coef'][0]:.3f}, Km = {rc['coef'][1]:.3f}, residual sd {rc['sigma']:.4f} (was {r['sigma']:.4f}); generator used 1.80 and 0.45")"""),
    md(r"""
One replicate is ten times its two neighbours - a decimal point. The diagnostics of notebook 04 flag it (a
standardised residual far outside the others), and the robust routine - verify, correct or remove, document -
is the same for nonlinear models. Robust fitting is not a substitute for finding the error; here the typo is
unambiguous and the right action is to remove the value and say so.
"""),
]

NOTEBOOKS["12_bootstrap_and_resampling_inference"] = [
    md(r"""
# 12 · Bootstrap and resampling inference

The standard errors of notebook 01 rest on a formula; the bootstrap rests on the data. Resampling the
observations (pairs), the residuals, or the signs of the residuals (wild) and refitting hundreds of times
gives the sampling distribution of any statistic - a coefficient, a ratio of coefficients, a quantile, a
predicted value - without a formula for its variance. This notebook builds the three bootstraps, compares
their intervals with the classical ones where those exist, shows which bootstrap to use when, and tests a
coefficient by permutation.
"""),
    setup_cell(["from engregress import linear as lm, resampling as rs, errors as er, models, datasets, nonlinear as nl"]),
    md("## Three bootstraps for one regression"),
    code(r"""g = R(0); x = g.uniform(0, 10, 50); y = 1 + 2 * x + g.normal(size=50) * 1.5; X = lm.design(x); ols = lm.fit(X, y)
rows = [("classical t", ols["se"][1], *ols["ci"][1])]
for method in ("pairs", "residual", "wild"):
    b = rs.bootstrap(X, y, 2000, R(1), method); ci = rs.percentile_ci(b["coef"])[1]; rows.append((method + " bootstrap", b["se"][1], *ci))
table(rows, ["method", "slope se", "95 % lower", "95 % upper"], "%.4f")
b = rs.bootstrap(X, y, 2000, R(1), "pairs")
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.hist(b["coef"][:, 1], bins=40, density=True); ax.axvline(ols["coef"][1], color="k"); ax.set_title("bootstrap distribution of the slope (pairs)"); plt.show()"""),
    md(r"""
With well-behaved data the three bootstraps and the t formula agree. The *residual* bootstrap keeps X fixed
and resamples the leverage-corrected residuals: it assumes exchangeable errors and is the most efficient when
that holds. The *pairs* bootstrap resamples rows and makes no assumption about the error structure. The
*wild* bootstrap multiplies each residual by a random sign: it keeps each observation's own variance and is
the right choice under heteroscedasticity.

## Which bootstrap under heteroscedasticity
"""),
    code(r"""rows = []
for method in ("residual", "pairs", "wild"):
    cov = 0
    for k in range(200):
        d = models.heteroscedastic(50, R(100 + k), sd_fn=lambda t: 0.3 + 1.2 * np.abs(t)); Xk = lm.design(d["x"])
        ci = rs.percentile_ci(rs.bootstrap(Xk, d["y"], 300, R(500 + k), method)["coef"])[1]; cov += ci[0] <= 2 <= ci[1]
    rows.append((method, cov / 200))
cov_t = np.mean([(lambda rr: rr["ci"][1, 0] <= 2 <= rr["ci"][1, 1])(lm.fit(lm.design(d["x"]), d["y"])) for d in (models.heteroscedastic(50, R(100 + k), sd_fn=lambda t: 0.3 + 1.2 * np.abs(t)) for k in range(200))])
cov_hc = np.mean([(lambda rr: er.hc(rr, "HC3")["ci"][1, 0] <= 2 <= er.hc(rr, "HC3")["ci"][1, 1])(lm.fit(lm.design(d["x"]), d["y"])) for d in (models.heteroscedastic(50, R(100 + k), sd_fn=lambda t: 0.3 + 1.2 * np.abs(t)) for k in range(200))])
table(rows + [("classical t", cov_t), ("HC3", cov_hc)], ["interval", "coverage of the slope (nominal 0.95)"], "%.3f")"""),
    md(r"""
Under heteroscedasticity the residual bootstrap inherits the classical interval's failure - it shuffles
residuals across observations whose variances differ - while pairs and wild bootstraps, like HC3, keep
coverage near nominal. The bootstrap is not automatically robust; it reproduces whatever assumptions the
resampling scheme encodes.

## Statistics without a formula
"""),
    code(r"""ez = pd.read_csv(datasets.path("enzyme.csv"), comment="#"); e37 = ez[ez.temp_C == 37]; s, v = e37.substrate_mM.to_numpy(), e37.rate.to_numpy()
r = nl.fit(nl.michaelis_menten, s, v, nl.start_michaelis_menten(s, v))
stat = lambda S_, V_: (lambda rr: np.r_[rr["coef"], rr["coef"][0] / rr["coef"][1]])(nl.fit(nl.michaelis_menten, S_[:, 0], V_, r["coef"]))
b = rs.bootstrap(s[:, None], v, 1000, R(2), "pairs", statistic=stat)
jk = rs.jackknife(s[:, None], v, statistic=stat)
pc = rs.percentile_ci(b["coef"]); bca = rs.bca_ci(b["coef"], b["estimate"], jk)
delta_se = r["coef"][0] / r["coef"][1] * np.sqrt((r["se"][0] / r["coef"][0]) ** 2 + (r["se"][1] / r["coef"][1]) ** 2 - 2 * r["vcov"][0, 1] / (r["coef"][0] * r["coef"][1]))
table([("Vmax", r["coef"][0], r["se"][0], b["se"][0], *pc[0], *bca[0]), ("Km", r["coef"][1], r["se"][1], b["se"][1], *pc[1], *bca[1]), ("Vmax/Km (efficiency)", r["coef"][0] / r["coef"][1], delta_se, b["se"][2], *pc[2], *bca[2])],
      ["parameter", "estimate", "asymptotic / delta se", "bootstrap se", "percentile lo", "hi", "BCa lo", "hi"], "%.3f")"""),
    md(r"""
The catalytic efficiency Vmax/Km has no exact standard error; the delta method gives an approximation and
the bootstrap gives the whole distribution. For the skewed ratio the percentile interval is asymmetric and
the BCa interval corrects it further for bias and skewness, using the jackknife to estimate the
acceleration. One function - refit on resampled data - replaces a page of algebra.

## Permutation tests
"""),
    code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates(); clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
X = lm.design(np.log(clean.age_days), clean.water_cement - 0.5, clean.superplasticizer, clean.aggregate_mm == 20); y = np.log(clean.strength_MPa.to_numpy())
r = lm.fit(X, y, ["const", "log age", "w/c", "SP", "20 mm"])
for j, nm in ((3, "superplasticizer"), (4, "20 mm aggregate")):
    pt = rs.permutation_test(X, y, j, 999, R(3)); print(f"{nm}: t = {r['t'][j]:.2f}, t-test p = {r['p'][j]:.4f}, permutation p = {pt['p']:.4f}")"""),
    md(r"""
A permutation test asks: if this predictor had no effect, how often would random reassignments of its
values produce a t statistic this large? It needs no distributional assumption and agrees with the t test
when that test's assumptions hold, as here. For a small effect in a large sample the two p-values are
nearly identical; the permutation test earns its keep with small samples and odd error distributions.
"""),
]

NOTEBOOKS["13_logistic_regression"] = [
    md(r"""
# 13 · Logistic regression

When the response is yes/no - a shift fails inspection, a weld cracks, a part is returned - a linear model
of the probability leaks outside [0, 1] and has the wrong variance. Logistic regression models the log-odds
as linear in the predictors and is fitted by iteratively reweighted least squares, which turns out to be the
same loop as notebook 11's. This notebook builds it, reads odds ratios, tests with deviance, assesses
calibration (Hosmer-Lemeshow) and discrimination (ROC, AUC), and fits the defect data.
"""),
    setup_cell(["from engregress import glm, linear as lm, datasets, transforms as tr"]),
    md("## The model and its fit by IRLS"),
    code(r"""dfc = pd.read_csv(datasets.path("defects.csv"), comment="#")
Dop, ops = lm.dummies(dfc.operator)
X = lm.design(dfc.temp_C - 200, dfc.speed - 60, Dop, dfc.night); names = ["const", "temp - 200", "speed - 60"] + [f"operator {o}" for o in ops] + ["night"]
y = dfc.fail.to_numpy(float)
r = glm.fit(X, y, "binomial", names=names)
table([(nm, b, se, z, p, *np.exp(ci)) for nm, b, se, z, p, ci in zip(names, r["coef"], r["se"], r["z"], r["p"], r["ci"])], ["term", "coef (log-odds)", "se", "z", "p", "odds ratio CI lo", "hi"], "%.3f")
print(f"\nconverged in {r['iterations']} IRLS iterations; deviance {r['deviance']:.1f} on {r['df_resid']} df (null {r['null_deviance']:.1f}); AIC {r['aic']:.1f}")
ols = lm.fit(X, y); print(f"a linear probability model would predict probabilities from {ols['fitted'].min():.2f} to {ols['fitted'].max():.2f}")"""),
    md(r"""
The log-odds logit(p) = log(p/(1 − p)) is linear in the predictors; each coefficient is a change in log-odds,
and exp(b) an odds ratio. Here 10 °C more raises the odds of a failed shift by about 75 % (e^{0.56}), and a night shift more than
doubles them (e^{0.8}); the operator effects are small and uncertain. The fit maximises the Bernoulli likelihood by
IRLS: a working response and weights from the current probabilities, a weighted least-squares step, repeat.
Four or five steps suffice.

## Deviance, likelihood-ratio tests and the Wald test
"""),
    code(r"""r0 = glm.fit(X[:, [0, 1, 2]], y, "binomial")
print("LR test for operator and night together:", {k: round(float(v), 4) for k, v in glm.lr_test(r0, r).items()})
print("Wald test for the same:", {k: round(float(v), 4) for k, v in glm.wald_test(r, [3, 4, 5]).items()})
print(f"pseudo R2 (deviance): {r['pseudo_r2']:.3f}")
sep = np.r_[np.zeros(20), np.ones(20)]; Xsep = lm.design(np.r_[np.arange(20), 25 + np.arange(20)])
rsep = glm.fit(Xsep, sep, "binomial", max_iter=30); print(f"\nperfectly separated data: coefficient {rsep['coef'][1]:.1f} with se {rsep['se'][1]:.0f} after 30 iterations - no finite MLE exists")"""),
    md(r"""
The deviance plays the role of the residual sum of squares; differences of deviance between nested models
are likelihood-ratio statistics, chi-square under the null. Wald tests use the estimated covariance and are
convenient but less reliable in small samples. Complete separation - a predictor that perfectly splits the
outcomes - has no finite estimate: the coefficients grow without bound and the standard errors with them, a
situation to recognise rather than to report.

## Calibration and discrimination
"""),
    code(r"""hl = glm.hosmer_lemeshow(y, r["fitted"]); roc = glm.roc(y, r["fitted"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].bar(range(10), hl["observed"], alpha=0.5, label="observed failures"); ax[0].plot(range(10), hl["expected"], "ko-", label="expected"); ax[0].set_xlabel("decile of fitted probability"); ax[0].legend(); ax[0].set_title(f"Hosmer-Lemeshow p = {hl['p']:.2f}")
ax[1].plot(roc["fpr"], roc["tpr"]); ax[1].plot([0, 1], [0, 1], "k:"); ax[1].set_xlabel("false positive rate"); ax[1].set_ylabel("true positive rate"); ax[1].set_title(f"ROC, AUC = {roc['auc']:.3f}"); plt.show()
for thr in (0.3, 0.5, 0.7):
    c = glm.confusion(y, r["fitted"], thr); print(f"threshold {thr}: sensitivity {c['sensitivity']:.2f}, specificity {c['specificity']:.2f}, accuracy {c['accuracy']:.2f}")"""),
    md(r"""
Calibration asks whether shifts predicted to fail with probability 0.3 fail about 30 % of the time; the
Hosmer-Lemeshow test compares observed and expected counts across deciles and does not reject.
Discrimination asks whether the model ranks failing shifts above passing ones; the AUC is the probability
that it does for a random pair. A threshold turns probabilities into decisions, and the cost of the two
errors - a missed failing shift against an unnecessary inspection - not the arbitrary 0.5, should set it.

## Nonlinear effects on the logit scale
"""),
    code(r"""Xs = np.column_stack([X, (dfc.speed - 60) ** 2]); rs_ = glm.fit(Xs, y, "binomial")
print("adding speed^2:", {k: round(float(v), 4) for k, v in glm.lr_test(r, rs_).items()})
sp_grid = np.linspace(40, 80, 50); Xg = lm.design(np.zeros(50), sp_grid - 60, np.zeros(50), np.zeros(50), np.zeros(50))
pg = glm.predict(r, Xg)
fig, ax = plt.subplots(figsize=(6, 3.5)); ax.plot(sp_grid, pg["mean"]); ax.fill_between(sp_grid, pg["ci"][:, 0], pg["ci"][:, 1], alpha=0.3); ax.set_xlabel("line speed"); ax.set_ylabel("P(fail) at 200 C, operator A, day"); plt.show()"""),
    md(r"""
Everything from the linear model carries over on the logit scale: polynomial terms, splines, interactions,
nested tests. The predicted probability curve is an S whose steepness is the coefficient and whose
confidence band comes from the linear predictor's standard error mapped through the inverse link - the
reason the band is asymmetric near 0 and 1.
"""),
]

NOTEBOOKS["14_count_regression_poisson_and_negative_binomial"] = [
    md(r"""
# 14 · Count regression: Poisson, overdispersion and the negative binomial

Defect counts, failures per month, particles per field of view: counts are non-negative integers whose
variance grows with their mean, and least squares fits them badly at both ends. The Poisson regression
models the log of the expected count as linear in the predictors, with an offset for exposure; its one
weakness, that the variance must equal the mean, is diagnosed by the dispersion statistic and repaired by
quasi-likelihood or the negative binomial. This notebook does all of this on the defect data and places
the models in the generalised-linear-model framework.
"""),
    setup_cell(["from engregress import glm, linear as lm, datasets"]),
    md("## Poisson regression with an offset"),
    code(r"""dfc = pd.read_csv(datasets.path("defects.csv"), comment="#")
Dop, ops = lm.dummies(dfc.operator)
X = lm.design(dfc.temp_C - 200, dfc.speed - 60, Dop, dfc.night); names = ["const", "temp - 200", "speed - 60"] + [f"operator {o}" for o in ops] + ["night"]
y = dfc.defects.to_numpy(float); off = np.log(dfc.units.to_numpy(float))
rp = glm.fit(X, y, "poisson", offset=off, names=names)
table([(nm, b, se, p, np.exp(b)) for nm, b, se, p in zip(names, rp["coef"], rp["se"], rp["p"])], ["term", "coef (log rate)", "se", "p", "rate ratio"], "%.4f")
print(f"\ndeviance {rp['deviance']:.1f} and Pearson chi-square {rp['pearson_chi2']:.1f} on {rp['df_resid']} df: dispersion {rp['dispersion']:.2f}")"""),
    md(r"""
With log(units produced) as an offset - a term with coefficient fixed at 1 - the model is for the *rate* of
defects per unit, and exp(b) is a rate ratio: night shifts produce about 35 % more defects per unit, and
each degree of temperature about 3 % more. The Pearson chi-square divided by its degrees of freedom should be
near 1 for Poisson data; here it is well above 1, so the counts vary more than a Poisson process allows.

## Overdispersion: why, and two repairs
"""),
    code(r"""dt = glm.dispersion_test(rp)
rnb = glm.fit(X, y, "negbin", offset=off, names=names)
table([(nm, b, se, qse, bn, sen) for nm, b, se, qse, bn, sen in zip(names, rp["coef"], rp["se"], dt["quasi_se"], rnb["coef"], rnb["se"])], ["term", "Poisson coef", "Poisson se", "quasi-Poisson se", "NB coef", "NB se"], "%.4f")
print(f"\nnegative binomial theta = {rnb['theta']:.2f} (variance mu + mu^2/theta); AIC Poisson {rp['aic']:.1f} vs NB {rnb['aic']:.1f}")
print(f"LR test of Poisson (theta = inf) against NB: {2 * (rnb['loglik'] - rp['loglik']):.1f} on 1 df (boundary: halve the p-value)")"""),
    md(r"""
Unmodelled variation between shifts - operators' moods, material batches - makes the counts
overdispersed: the Poisson standard errors are then too small by the square root of the dispersion, and
the p-values too optimistic. Quasi-Poisson keeps the Poisson estimates and scales the standard errors;
the negative binomial adds a gamma-distributed shift effect so that Var = μ + μ²/θ, re-estimates everything
by maximum likelihood, and lets the data choose θ. Both widen the intervals by about the same factor.

## Residuals and goodness of fit for counts
"""),
    code(r"""fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].scatter(np.log(rp["fitted"]), rp["resid_pearson"], s=8); ax[0].axhline(0, color="k", lw=0.5); ax[0].set_title("Poisson: Pearson residuals vs log fitted (too spread)")
ax[1].scatter(np.log(rnb["fitted"]), rnb["resid_pearson"], s=8); ax[1].axhline(0, color="k", lw=0.5); ax[1].set_title("negative binomial: Pearson residuals"); plt.show()
print(f"SD of Pearson residuals: Poisson {rp['resid_pearson'].std():.2f}, negative binomial {rnb['resid_pearson'].std():.2f} (should be about 1)")
obs = np.bincount(y.astype(int), minlength=20)[:16]
exp_p = np.array([np.sum(np.exp(-rp["fitted"] + k * np.log(rp["fitted"]) - math.lgamma(k + 1))) for k in range(16)])
print("observed counts 0..7:", obs[:8].tolist()); print("Poisson expected:    ", exp_p[:8].round(1).tolist())"""),
    md(r"""
Pearson residuals (y − μ)/√V(μ) should have unit variance; the Poisson fit's are too spread by exactly the
square root of the dispersion, and the negative binomial's are right. The observed count distribution has
more zeros and more large counts than the Poisson predicts - the fingerprint of overdispersion that a
histogram shows before any test.

## The GLM family
"""),
    code(r"""rows = []
for fam, link, resp in (("gaussian", "identity", y), ("poisson", "log", y), ("negbin", "log", y), ("binomial", "logit", dfc.fail.to_numpy(float)), ("gamma", "log", y + 0.5)):
    rf = glm.fit(X, resp, fam, link, offset=off if fam in ("poisson", "negbin") else None); rows.append((fam, link, rf["iterations"], rf["deviance"], rf["aic"]))
table(rows, ["family", "link", "IRLS iterations", "deviance", "AIC"], "%.1f")"""),
    md(r"""
Normal, Poisson, negative binomial, binomial and gamma responses are all generalised linear models: a
linear predictor, a link function, and a variance function from the family. One IRLS loop fits them all,
and deviance, residuals and tests have the same form. The choice of family comes from the nature of the
response; the choice of link is usually canonical and sometimes a matter of fit or interpretation.
"""),
]

NOTEBOOKS["15_nonlinear_regression"] = [
    md(r"""
# 15 · Nonlinear regression

Michaelis-Menten kinetics, Arrhenius rate laws, growth curves: many physical models are nonlinear in their
parameters, and no transformation makes them linear without distorting the errors. Nonlinear least squares
minimises the residual sum of squares by iteration - Gauss-Newton, stabilised as Levenberg-Marquardt - and
its inference is only approximately normal. This notebook builds the solver, obtains starting values by
linearisation, compares Wald and profile-likelihood intervals, draws confidence bands by the delta method,
and shows the ill-conditioning of the Arrhenius fit and its cure.
"""),
    setup_cell(["from engregress import nonlinear as nl, linear as lm, datasets, resampling as rs"]),
    md("## Gauss-Newton and Levenberg-Marquardt"),
    code(r"""ez = pd.read_csv(datasets.path("enzyme.csv"), comment="#"); e37 = ez[ez.temp_C == 37]; s, v = e37.substrate_mM.to_numpy(), e37.rate.to_numpy()
b0 = nl.start_michaelis_menten(s, v); print("Lineweaver-Burk starting values:", b0.round(3))
r = nl.fit(nl.michaelis_menten, s, v, b0, names=["Vmax", "Km"])
print(f"converged in {r['iterations']} iterations: Vmax = {r['coef'][0]:.4f} +- {r['se'][0]:.4f}, Km = {r['coef'][1]:.4f} +- {r['se'][1]:.4f}, residual sd {r['sigma']:.4f}, corr(Vmax, Km) = {r['corr'][0, 1]:.3f}")
print("RSS by iteration:", r["history"].round(5).tolist())
lb = lm.fit(lm.design(1 / s), 1 / v); print(f"\nthe linearised (Lineweaver-Burk) estimates: Vmax = {1 / lb['coef'][0]:.4f}, Km = {lb['coef'][1] / lb['coef'][0]:.4f} - biased by the transformed errors")"""),
    md(r"""
Each step linearises the model around the current parameters (the Jacobian J), solves a least-squares
problem for the correction, and - the Levenberg-Marquardt part - damps the step when it would increase the
RSS. The double-reciprocal plot gives starting values in one line but should not be the final estimate: it
weights the low-concentration points, where 1/v is largest and noisiest, far too heavily.

## Wald versus profile-likelihood intervals
"""),
    code(r"""rows = []
for j, nm in enumerate(r["names"]):
    pc = nl.profile_ci(r, j); rows.append((nm, r["coef"][j], *r["ci"][j], *pc["ci"]))
table(rows, ["parameter", "estimate", "Wald lo", "Wald hi", "profile lo", "profile hi"], "%.4f")
pc = nl.profile_ci(r, 1, n_grid=80)
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.plot(pc["grid"], pc["rss"]); ax.axhline(pc["critical"], color="r", lw=0.8); ax.axvspan(*pc["ci"], alpha=0.15); ax.set_xlabel("Km"); ax.set_ylabel("profile RSS"); plt.show()"""),
    md(r"""
The Wald interval b ± t·se assumes the RSS surface is a parabola near its minimum. The profile interval
fixes one parameter at a grid of values, re-optimises the rest, and keeps the values whose RSS is within an
F-based margin of the minimum: it follows the surface's true shape and is asymmetric when the model is
nonlinear - here longer towards large Km, where the curve is less sensitive. For small samples and strongly
curved models the two can differ substantially; the profile one is the better.

## Confidence bands and prediction bands
"""),
    code(r"""ss = np.linspace(0.02, 8, 200); p = nl.predict(r, ss)
fig, ax = plt.subplots(figsize=(7, 4)); ax.scatter(s, v, s=14); ax.plot(ss, p["mean"], "k")
ax.fill_between(ss, p["ci"][:, 0], p["ci"][:, 1], alpha=0.3, label="95 % confidence band (delta method)"); ax.fill_between(ss, p["pi"][:, 0], p["pi"][:, 1], alpha=0.12, label="95 % prediction band"); ax.set_xlabel("substrate (mM)"); ax.set_ylabel("rate"); ax.legend(); plt.show()
bp = rs.bootstrap(s[:, None], v, 500, R(0), "pairs", statistic=lambda S_, V_: nl.fit(nl.michaelis_menten, S_[:, 0], V_, r["coef"])["coef"])
print(f"bootstrap se of Vmax, Km: {bp['se'].round(4)} vs asymptotic {r['se'].round(4)}")"""),
    md(r"""
The band for the mean curve comes from the delta method: the variance of f(b, s) is g′Vg with g the
gradient of f with respect to the parameters at s. Near the data it is tight; beyond the measured range it
widens, and at saturation it widens again because Vmax is less certain than the curve's middle. The pairs
bootstrap gives the same standard errors here - reassurance that the asymptotic formulas hold at n = 24.

## The Arrhenius fit: conditioning and centring
"""),
    code(r"""T = np.array([290, 300, 310, 320, 330, 340, 350.0]); k_true = 2e9 * np.exp(-55_000 / (8.314462618 * T)); k = k_true * (1 + 0.04 * R(1).normal(size=7))
raw = nl.fit(lambda b, t: b[0] * np.exp(-b[1] / (8.314462618 * t)), T, k, [1e9, 50_000], names=["A", "Ea"], max_iter=500)
rln = nl.fit(nl.arrhenius, T, k, [np.log(1e9), 50_000], names=["ln A", "Ea"])
Tref = 320.0; rc = nl.fit(lambda b, t: b[0] * np.exp(-b[1] / 8.314462618 * (1 / t - 1 / Tref)), T, k, [k.mean(), 50_000], names=["k at 320 K", "Ea"])
table([("A, Ea (raw)", raw["iterations"], raw["coef"][1], raw["se"][1], raw["corr"][0, 1]), ("ln A, Ea", rln["iterations"], rln["coef"][1], rln["se"][1], rln["corr"][0, 1]), ("k(Tref), Ea (centred)", rc["iterations"], rc["coef"][1], rc["se"][1], rc["corr"][0, 1])],
      ["parametrisation", "iterations", "Ea (J/mol)", "se", "parameter correlation"], "%.4g")
print("truth: Ea = 55000")"""),
    md(r"""
The Arrhenius pre-exponential A and the activation energy are almost perfectly correlated (the line
log k vs 1/T is extrapolated to 1/T = 0, far from any data), so the raw fit needs more iterations and its
parameter estimates move together - a standard error for A that is a large fraction of A itself. Writing the model as k(T_ref)·exp(−Ea/R (1/T − 1/T_ref)) with a reference
temperature inside the data decorrelates the parameters, converges in a few steps, and gives a rate
constant with a meaningful uncertainty. Reparametrisation is the first remedy for a hard nonlinear fit.
"""),
]

NOTEBOOKS["16_mixed_models"] = [
    md(r"""
# 16 · Mixed models: batches, random intercepts and random slopes

Twenty catalyst batches, each tested at several loadings: observations within a batch share whatever makes
that batch special, so they are not independent, and a regression that ignores this reports standard
errors that are too small for between-batch questions and too large for within-batch ones. Mixed models add
random effects - a random intercept per batch, perhaps a random slope - estimated by maximum likelihood or
REML. This notebook fits them, interprets variance components and the intraclass correlation, shows the
shrinkage of batch predictions (BLUPs), and compares the answers with the wrong analyses.
"""),
    setup_cell(["from engregress import mixed as mm, linear as lm, datasets"]),
    md("## The data and the wrong analyses"),
    code(r"""bt = pd.read_csv(datasets.path("batches.csv"), comment="#")
print(f"{len(bt)} observations in {bt.batch.nunique()} batches; sizes:", bt.groupby("batch").size().value_counts().to_dict())
fig, ax = plt.subplots(figsize=(7, 4))
for b, g_ in bt.groupby("batch"): ax.plot(g_.loading, g_["yield"], "o-", ms=3, lw=0.7, alpha=0.7)
ax.set_xlabel("catalyst loading (wt%)"); ax.set_ylabel("yield (%)"); ax.set_title("20 batches: parallel-ish curves at different heights"); plt.show()
X = lm.design(bt.loading, bt.loading**2); y = bt["yield"].to_numpy(); grp = bt.batch.to_numpy()
pooled = lm.fit(X, y, ["const", "loading", "loading^2"])
Db, _ = lm.dummies(bt.batch); fixed = lm.fit(np.column_stack([X, Db]), y)
print(f"pooled OLS (ignores batches): slope {pooled['coef'][1]:.3f} +- {pooled['se'][1]:.3f}")
print(f"batch as a fixed factor (19 dummies): slope {fixed['coef'][1]:.3f} +- {fixed['se'][1]:.3f}")"""),
    md(r"""
Pooling the batches treats 150 observations as independent and gets a within-batch slope with a standard
error that is wrong in both directions at once (it ignores the batch-to-batch scatter but also the extra
precision of within-batch comparisons). Entering batch as a fixed factor estimates the slope correctly but
spends 19 parameters on batches nobody cares about individually and says nothing about *future* batches.

## Random intercepts
"""),
    code(r"""ri = mm.fit(X, y, grp, names=["const", "loading", "loading^2"])
print(f"fixed effects: " + ", ".join(f"{nm} {b:.3f} +- {se:.3f}" for nm, b, se in zip(ri["names"], ri["coef"], ri["se"])))
print(f"variance components: between-batch sd {ri['sd_group']:.3f}, residual sd {ri['sigma']:.3f}; ICC = {ri['icc']:.3f}")
print(f"REML log-likelihood {ri['loglik']:.2f}")
lr = mm.lr_test_random_effect(X, y, grp); print(f"LR test of the batch effect (ML, boundary-corrected): LR = {lr['LR']:.1f}, p = {lr['p']:.2g}")"""),
    md(r"""
The random-intercept model says each batch has its own baseline yield drawn from a normal distribution
with the estimated SD, and the residual SD describes measurement scatter within a batch. The intraclass
correlation - the fraction of total variance that is between batches - is the correlation between two
measurements from the same batch. REML estimates the variance components without the downward bias of ML
(it accounts for the fixed effects estimated from the same data), and is the default for reporting them.

## Random slopes
"""),
    code(r"""rs_ = mm.fit(X, y, grp, Z=lm.design(bt.loading), names=["const", "loading", "loading^2"])
print(f"random intercept + slope: between-batch sd of the intercept {rs_['sd_group']:.3f}, of the slope {rs_['sd_slope']:.3f}, their correlation {rs_['corr']:.2f}; residual sd {rs_['sigma']:.3f}")
print(f"fixed slope {rs_['coef'][1]:.3f} +- {rs_['se'][1]:.3f} (random-intercept model gave +- {ri['se'][1]:.3f})")
print(f"REML log-likelihood {rs_['loglik']:.2f} vs {ri['loglik']:.2f}: LR = {2 * (rs_['loglik'] - ri['loglik']):.1f} on 2 df (boundary mixture)")"""),
    md(r"""
If batches differ not only in level but in how they respond to loading, the slope needs a random effect
too. The standard error of the average slope changes - here it falls a little, because the random-slope model
explains scatter that the random-intercept model had to call residual noise; with fewer batches it
typically rises - and the likelihood improves by far more than two parameters' worth, so the term stays. The generator used SD 3 for intercepts and 0.8 for slopes.

## Shrinkage: the batch predictions
"""),
    code(r"""go = mm.group_ols(X, y, grp)
dev_ols = go["coef"][:, 0] - ri["coef"][0]
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.scatter(dev_ols, ri["blups"][:, 0], c=go["sizes"], cmap="viridis"); ax.plot([-8, 8], [-8, 8], "k:"); ax.set_xlabel("per-batch OLS intercept - overall"); ax.set_ylabel("BLUP (random-intercept model)"); ax.set_title("colour = batch size: small batches are shrunk more"); plt.show()
small = np.flatnonzero(go["sizes"] == 3)
print("batches with 3 observations:", go["levels"][small].tolist(), " shrinkage factor n sd_g^2 / (n sd_g^2 + sigma^2):", [round(float(n_ * ri['sd_group']**2 / (n_ * ri['sd_group']**2 + ri['sigma2'])), 2) for n_ in (3, 8)])"""),
    md(r"""
The best linear unbiased predictor of a batch's effect is its mean residual shrunk towards zero by the
factor nσ_g²/(nσ_g² + σ²): a batch with few, noisy measurements borrows strength from the others and is
predicted closer to the average. This is the practical payoff of random effects - predictions for each batch
that are better than that batch's own data alone, and a model that applies to the next batch too.
"""),
]

NOTEBOOKS["17_nonparametric_regression"] = [
    md(r"""
# 17 · Nonparametric regression: kernels, LOESS and smoothing splines

When the shape of the relationship is unknown, let the data draw it. Kernel smoothers average nearby
responses; local polynomial regression fits a line or parabola in a sliding window (LOESS adds a robustness
loop); smoothing splines minimise a penalised least-squares criterion whose solution is a natural cubic
spline with a knot at every point. All are linear smoothers with a hat matrix, so effective degrees of
freedom and cross-validation apply, and the bias-variance trade-off is a single tuning constant. This
notebook builds them, chooses the smoothing by GCV, and extends them to several predictors with an
additive model.
"""),
    setup_cell(["from engregress import nonparametric as npr, linear as lm, datasets, models"]),
    md("## Kernel and local-polynomial smoothers"),
    code(r"""d = models.nonlinear_truth(150, R(0), sd=0.25); x, y = np.sort(d["x"]), d["y"][np.argsort(d["x"])]; xx = np.linspace(0, 1, 300)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for h, c_ in ((0.02, "C1"), (0.06, "C2"), (0.2, "C3")):
    ax[0].plot(xx, npr.kernel_smoother(x, y, xx, h, 0)["fitted"], color=c_, label=f"Nadaraya-Watson, h = {h}")
ax[0].scatter(x, y, s=5, color="0.6"); ax[0].plot(xx, d["f"](xx), "k--"); ax[0].legend(fontsize=8)
ax[1].plot(xx, npr.kernel_smoother(x, y, xx, 0.06, 0)["fitted"], label="local constant (NW), h = 0.06"); ax[1].plot(xx, npr.kernel_smoother(x, y, xx, 0.06, 1)["fitted"], label="local linear, h = 0.06")
ax[1].scatter(x, y, s=5, color="0.6"); ax[1].plot(xx, d["f"](xx), "k--"); ax[1].legend(fontsize=8); ax[1].set_title("boundary bias"); plt.show()
rows = [(h, npr.kernel_smoother(x, y, bandwidth=h, degree=1)["df"], npr.kernel_smoother(x, y, bandwidth=h, degree=1)["gcv"]) for h in (0.02, 0.04, 0.06, 0.1, 0.2)]
table(rows, ["bandwidth", "effective df", "GCV"], "%.4f")"""),
    md(r"""
The bandwidth is the whole story: too small follows the noise, too large flattens the curve. The
Nadaraya-Watson (local constant) smoother is biased at the boundaries and on slopes, because the window
is lopsided there; a local *linear* fit removes that bias at no cost. Both are linear in y, with a hat matrix
whose trace is the effective number of parameters; GCV, computed from it, chooses the bandwidth.

## LOESS and robustness
"""),
    code(r"""yo = y.copy(); yo[::15] += 1.5                       # ten outliers
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.scatter(x, yo, s=5, color="0.6"); ax.plot(xx, d["f"](xx), "k--", label="truth")
ax.plot(xx, npr.loess(x, yo, xx, span=0.3)["fitted"], label="LOESS span 0.3"); ax.plot(xx, npr.loess(x, yo, xx, span=0.3, robust_iter=3)["fitted"], label="robust LOESS (3 iterations)"); ax.legend(); plt.show()
rows = [(sp, npr.loess(x, y, span=sp)["df"], npr.loess(x, y, span=sp)["gcv"]) for sp in (0.1, 0.2, 0.3, 0.5, 0.8)]
table(rows, ["span", "effective df", "GCV"], "%.4f")"""),
    md(r"""
LOESS uses a nearest-neighbour window (a fraction of the data, the span) with tricube weights, so the
bandwidth adapts to the local density of x. Its robustness iterations reweight by the bisquare of the
residuals, so the ten outliers planted here barely move the curve. Span plays the role of bandwidth and GCV
chooses it the same way.

## Smoothing splines
"""),
    code(r"""rows = []
for lam in (1e-8, 1e-6, 1e-4, 1e-2, 1.0):
    s_ = npr.smoothing_spline(x, y, lam=lam); rows.append((lam, s_["df"], s_["gcv"]))
table(rows, ["lambda", "effective df", "GCV"], "%.5g")
sg = npr.smoothing_spline(x, y); print(f"GCV optimum: lambda = {sg['lam']:.2e}, df = {sg['df']:.1f}")
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.scatter(x, y, s=5, color="0.6"); ax.plot(xx, d["f"](xx), "k--", label="truth")
for lam, nm in ((1e-8, "df ~ 60"), (sg["lam"], f"GCV, df {sg['df']:.0f}"), (1.0, "df ~ 2")):
    s_ = npr.smoothing_spline(x, y, lam=lam); ax.plot(xx, npr.spline_predict(s_, xx), label=nm)
ax.legend(fontsize=8); plt.show()"""),
    md(r"""
A smoothing spline minimises Σ(y − f(x))² + λ∫f″², a trade between fidelity and roughness; the minimiser is a
natural cubic spline with knots at the data, computed in O(n) by Reinsch's banded system. λ → 0 interpolates,
λ → ∞ gives the least-squares line, and the effective df runs continuously between n and 2. No knots to
place: GCV chooses λ and the spline chooses its own shape.

## Several predictors: the additive model
"""),
    code(r"""g = R(1); n = 300; X2 = g.uniform(0, 1, (n, 2)); y2 = np.sin(2 * np.pi * X2[:, 0]) + 4 * (X2[:, 1] - 0.5) ** 2 + 0.15 * g.normal(size=n)
gam = npr.gam_backfit(X2, y2, df=5)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for j, truth, nm in ((0, lambda t: np.sin(2 * np.pi * t) - np.mean(np.sin(2 * np.pi * X2[:, 0])), "f1(x1) = sin(2 pi x1)"), (1, lambda t: 4 * (t - 0.5) ** 2 - np.mean(4 * (X2[:, 1] - 0.5) ** 2), "f2(x2) = 4 (x2 - 0.5)^2")):
    o = np.argsort(X2[:, j]); ax[j].plot(X2[o, j], gam["components"][o, j], label="backfitted component"); ax[j].plot(xx, truth(xx), "k--", label="truth (centred)"); ax[j].set_title(nm); ax[j].legend(fontsize=8)
plt.show()
print(f"converged in {gam['iterations']} backfitting cycles; residual sd {gam['resid'].std():.3f} (noise 0.15)")
en = pd.read_csv(datasets.path("energy.csv"), comment="#").dropna(); rt = en.energy_kWh / en.energy_kWh.rolling(31, center=True, min_periods=10).median(); en = en[rt < 1.5]
ge = npr.gam_backfit(np.column_stack([en.temp_C, en.day]), en.energy_kWh.to_numpy() - 60 * en.weekday.to_numpy(), df=6)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4)); o = np.argsort(en.temp_C.to_numpy()); ax[0].plot(en.temp_C.to_numpy()[o], ge["components"][o, 0]); ax[0].set_title("energy: smooth in temperature"); o = np.argsort(en.day.to_numpy()); ax[1].plot(en.day.to_numpy()[o], ge["components"][o, 1]); ax[1].set_title("smooth in time: the retrofit step"); plt.show()"""),
    md(r"""
An additive model y = α + f₁(x₁) + f₂(x₂) + e keeps the interpretability of regression - one curve per
predictor - while letting each curve be arbitrary. Backfitting fits each f_j by smoothing the partial
residuals, cycling until the components stop changing; with smoothing splines as the smoother this is the
generalised additive model. Applied to the energy data it recovers the degree-day hockey stick in
temperature and, in the time component, a step at the retrofit that notebook 06 had to search for.
"""),
]

NOTEBOOKS["18_chemometrics_pcr_and_pls"] = [
    md(r"""
# 18 · Chemometrics: principal component and partial least squares regression

A spectrum is hundreds of correlated measurements; a laboratory wants one concentration from it. With far
more predictors than samples, least squares is impossible and ridge is one option; the chemometric answer
is to compress the spectra to a few latent variables first. Principal component regression chooses them for
the variance they carry in X; partial least squares chooses them for their covariance with y, and usually
needs fewer. This notebook builds PCA, PCR and PLS (NIPALS), chooses the number of components by
cross-validation, reads loadings as spectra, and finishes with a conjugate Bayesian regression as a
different route to shrinkage.
"""),
    setup_cell(["from engregress import multivariate as mv, linear as lm, selection as sel, datasets, regularized as rg"]),
    md("## The spectra"),
    code(r"""sp = pd.read_csv(datasets.path("spectra.csv"), comment="#"); A = sp.filter(like="a1").to_numpy(); wl = np.array([int(c[1:]) for c in sp.filter(like="a1").columns])
sat = A.max(axis=1) >= 0.9 - 1e-9; print("saturated samples (absorbance clipped at 0.9):", np.flatnonzero(sat).tolist())
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6)); ax[0].plot(wl, A[~sat].T, lw=0.5, alpha=0.6); ax[0].plot(wl, A[sat].T, "r", lw=1.2); ax[0].set_xlabel("wavelength (nm)"); ax[0].set_title("80 spectra; saturated in red")
A, cA, cB = A[~sat], sp.conc_A.to_numpy()[~sat], sp.conc_B.to_numpy()[~sat]
p = mv.pca(A)
ax[1].bar(range(1, 11), 100 * p["explained_ratio"][:10]); ax[1].set_xlabel("component"); ax[1].set_ylabel("% of spectral variance"); ax[1].set_title("scree plot"); plt.show()
print("cumulative % variance:", (100 * np.cumsum(p["explained_ratio"][:5])).round(2).tolist())"""),
    md(r"""
Two saturated spectra are removed on documented grounds. Three or four principal components carry nearly
all of the spectral variance - two analytes, a baseline offset and a slope - and the rest is noise. The
scores of those components are orthogonal predictors that OLS can handle.

## PCR and PLS: cross-validation over the number of components
"""),
    code(r"""cvp = mv.cv_components(A, cA, 10, k=10, rng=R(0), method="pcr"); cvl = mv.cv_components(A, cA, 10, k=10, rng=R(0), method="pls")
fig, ax = plt.subplots(figsize=(6.5, 3.5)); ax.plot(cvp["components"], cvp["rmsecv"], "o-", label="PCR"); ax.plot(cvl["components"], cvl["rmsecv"], "s-", label="PLS"); ax.set_xlabel("components"); ax.set_ylabel("RMSECV for conc. A (g/L)"); ax.legend(); plt.show()
print(f"PCR best: {cvp['best']} components, RMSECV {cvp['rmsecv'].min():.4f};  PLS best: {cvl['best']} components, RMSECV {cvl['rmsecv'].min():.4f}")
pl = mv.pls(A, cA, 4); print("PLS, 4 components: % of X variance explained", (100 * pl["x_explained"]).round(1).tolist(), "; % of y variance", (100 * pl["y_explained"]).round(1).tolist())
pc_ = mv.pca(A); sc = np.column_stack([np.ones(len(cA)), pc_["scores"][:, :4]]); print("PCA scores: % of y variance explained by each component alone:", [round(100 * lm.fit(sc[:, [0, k]], cA)["r2"], 1) for k in range(1, 5)])"""),
    md(r"""
Both methods need four components here: the spectra have four sources of variance - two analytes, a
baseline offset and a baseline slope - and the analyte signal is entangled with the baseline, so even PLS
must model all four to predict well. The difference is in how the signal is distributed: PLS's first
component alone explains 85 % of the concentration, while the first PCA score, dominated by the baseline,
explains far less. In both cases the CV curve flattens where the signal is used up; adding components past
that point adds noise.

## Reading the model
"""),
    code(r"""fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].plot(wl, pl["loadings"][:, 0], label="PLS loading 1"); ax[0].plot(wl, pl["loadings"][:, 1], label="PLS loading 2"); ax[0].set_xlabel("wavelength (nm)"); ax[0].legend()
ax[1].plot(wl, pl["coef"]); ax[1].set_xlabel("wavelength (nm)"); ax[1].set_title("regression coefficients: peaks at 1250 and 1550 nm (analyte A), negative at B's peaks"); plt.show()
tr_, te_ = sel.train_test_split(len(cA), 0.3, R(1))
rows = []
for nm, fitter in (("PLS, 4 comp.", lambda X_, y_: mv.pls(X_, y_, 4)), ("PCR, 4 comp.", lambda X_, y_: mv.pcr(X_, y_, 4)), ("ridge (GCV)", lambda X_, y_: (lambda rr: {"coef": rr["coef"][1:], "intercept": rr["coef"][0]})(rg.ridge_gcv(X_, y_)["fit"]))):
    m_ = fitter(A[tr_], cA[tr_]); pred = A[te_] @ m_["coef"] + m_["intercept"]; rows.append((nm, float(np.sqrt(np.mean((cA[te_] - pred) ** 2))), float(np.corrcoef(pred, cA[te_])[0, 1] ** 2)))
table(rows, ["model", "test RMSEP (g/L)", "test R2"], "%.4f")"""),
    md(r"""
The coefficient vector of a PLS model is a spectrum: positive at the analyte's absorption bands, negative
where the other analyte interferes. This is what makes PLS popular in laboratories - the model can be
checked against chemistry. On held-out samples PLS and PCR with four components and ridge all predict the
concentration to about the noise level of the reference method; the choice between them is about
interpretation and about which generalises when new interferents appear.

## A Bayesian view of shrinkage
"""),
    code(r"""g = R(2); n_ = 15; x_ = g.normal(size=n_); X_ = lm.design(x_); y_ = 1 + 0.5 * x_ + g.normal(size=n_)
rows = []
for prec, nm in ((1e-6, "flat prior"), (1.0, "N(0, sigma^2) prior"), (25.0, "N(0, sigma^2/25) prior")):
    b = mv.bayesian_linear(X_, y_, prior_precision=prec); rows.append((nm, b["mean"][1], b["se"][1], *b["credible"][1], b["log_marginal"]))
ols = lm.fit(X_, y_); print(f"OLS slope {ols['coef'][1]:.3f} +- {ols['se'][1]:.3f}, CI ({ols['ci'][1, 0]:.3f}, {ols['ci'][1, 1]:.3f})")
table(rows, ["prior", "posterior mean", "posterior sd", "95 % credible lo", "hi", "log marginal likelihood"], "%.3f")
rr = rg.ridge(x_[:, None], y_, 25.0 * np.var(x_) * (n_ - 1) / n_ * 0 + 25.0, standardize=False); print(f"ridge with lambda = 25 on the uncentred-scale problem gives slope {rr['coef'][1]:.3f} - the posterior mean under the N(0, sigma^2/25) prior")"""),
    md(r"""
With a conjugate normal prior on the coefficients and an inverse-gamma prior on σ², the posterior is in
closed form. A flat prior reproduces least squares exactly (posterior mean = OLS estimate, credible
interval = confidence interval); a prior centred at zero shrinks the slope towards zero in proportion to its
precision, and ridge regression with λ equal to that precision gives the same point estimate. Ridge, the
lasso and PLS are all ways of saying "I expect small coefficients"; the Bayesian form says it explicitly and
prices it with the marginal likelihood.
"""),
]

NOTEBOOKS["19_project_concrete_strength"] = [
    md(r"""
# 19 · Project: predicting concrete strength from the mix

The task: from 420 laboratory specimens (`concrete.csv`), build a model of compressive strength as a function
of the mix and the curing age that a design office could use to predict 28-day strength from a proposed mix,
with honest uncertainty - and document what was done to the data to get there. The project uses the whole
course: cleaning on diagnostics (04), the question of scale (08), model selection with cross-validation (09),
heteroscedasticity and weighted least squares (05), robust checks (11), bootstrap and prediction intervals
(12), and a report that says what the model can and cannot do.
"""),
    setup_cell(["from engregress import linear as lm, diagnostics as dg, errors as er, transforms as tr, selection as sel, robust as rb, resampling as rs, datasets, special as sf"]),
    md("## 1. The data and its faults"),
    code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#")
print(cc.describe().loc[["count", "min", "max"]].round(2).to_string())
dup = cc.duplicated(); psi = cc.strength_MPa > 1000; zero = cc.water_cement == 0
print(f"\nduplicates: {int(dup.sum())}; strengths > 1000 (psi): {int(psi.sum())} -> {cc.strength_MPa[psi].round(0).tolist()}; w/c = 0: {int(zero.sum())}")
clean = cc[~dup & ~psi & ~zero].copy()
print(f"kept {len(clean)} rows. Decision: the psi values could be converted (divide by 145.04) but their provenance is unclear; they are dropped. Rows with w/c = 0 lack the key predictor and are dropped.")"""),
    md(r"""
Three documented faults, three decisions, each recorded. Converting the psi values would recover four data
points; the conservative choice drops them because a wrong unit in one column casts doubt on the row. Both
choices are defensible; silently keeping them is not.

## 2. A first model, its diagnostics and the question of scale
"""),
    code(r"""y = clean.strength_MPa.to_numpy(); la = np.log(clean.age_days.to_numpy()); lac = la - la.mean(); wcc = clean.water_cement.to_numpy() - 0.5
sp_ = clean.superplasticizer.to_numpy(float); cem = clean.cement_kg_m3.to_numpy() - 360; agg = (clean.aggregate_mm == 20).to_numpy(float)
X1 = lm.design(lac, wcc, sp_, cem, agg); names1 = ["const", "log age (centred)", "w/c - 0.5", "SP", "cement - 360", "20 mm"]
r1 = lm.fit(X1, y, names1); print(lm.summary(r1))
inf = dg.influence(r1); res = dg.residuals(r1)
print(f"\nmax |studentised residual| {np.max(np.abs(res['studentized_external'])):.2f}, max Cook's D {inf['cooks_d'].max():.3f}; RESET p = {dg.reset(r1)['p']:.2g} (functional form); White p = {dg.white(r1)['p']:.2g} (variance)")
bc = tr.box_cox_search(X1, y); print(f"Box-Cox lambda {bc['lambda']:.2f} ({bc['ci'][0]:.2f}, {bc['ci'][1]:.2f}): neither the raw scale (1) nor the log scale (0)")"""),
    md(r"""
The additive model fits well and no single specimen is influential, but RESET rejects the functional form
(a term is missing) and White's test rejects constant variance. Box-Cox offers a compromise power that would
fix the variance at the cost of the mean function (notebook 08). The alternative, taken here, is to keep the
scale on which strength is additive in its causes, find the missing term, and model the variance.

## 3. Terms chosen by BIC and cross-validation
"""),
    code(r"""cand = {"log age": lac, "w/c": wcc, "SP": sp_, "cement": cem, "20 mm": agg, "log age x w/c": lac * wcc, "w/c^2": wcc**2, "log age^2": lac**2, "SP x w/c": sp_ * wcc}
Xc = lm.design(*cand.values()); namesc = ["const"] + list(cand)
bs = sel.best_subset(Xc, y, "bic")
rows = []
for d in bs["best_by_size"]:
    cv = sel.cross_validate(Xc[:, d["columns"]], y, 10, R(0)); rows.append((d["size"], ", ".join(namesc[j] for j in d["columns"][1:]), d["bic"], cv["rmse"], cv["se"]))
table(rows, ["terms", "model", "BIC", "10-fold CV RMSE (MPa)", "se"], "%.3f")
chosen = bs["best"]["columns"]; names2 = [namesc[j] for j in chosen]; r2 = lm.fit(Xc[:, chosen], y, names2)
print("\nBIC choice:", names2[1:]); print(f"RESET p = {dg.reset(r2)['p']:.2f} - the missing term was the age x w/c interaction")"""),
    md(r"""
The interaction between age and w/c is the one addition the data clearly want: wet mixes gain less strength
with curing. Quadratic terms and the SP interaction do not earn their place, and RESET no longer rejects.
Ten-fold cross-validation and BIC agree; the chosen model predicts strength with an RMSE of about 3 MPa.

## 4. Modelling the variance: weighted least squares
"""),
    code(r"""r2 = lm.fit(Xc[:, chosen], y, names2)
print(f"OLS: White p = {dg.white(r2)['p']:.2g}; residual SD by sextile of fitted strength:", pd.Series(r2["resid"]).groupby(pd.qcut(r2["fitted"], 6), observed=True).std().round(2).tolist())
fw = er.feasible_wls(Xc[:, chosen], y, lm.design(np.log(r2["fitted"])), names2)
print(f"variance model: Var(e) proportional to fitted^{fw['variance_model'][1]:.2f}  ->  the SD is proportional to the mean (constant coefficient of variation)")
rw = lm.wls(Xc[:, chosen], y, 1 / r2["fitted"] ** 2, names2)                  # weights 1/mean^2
rw = lm.wls(Xc[:, chosen], y, 1 / rw["fitted"] ** 2, names2)                  # one more pass with the WLS means
print(f"\nWLS with weights 1/fitted^2: coefficient of variation {rw['sigma']:.4f}")
print(lm.summary(rw))
wres = rw["resid"] / rw["fitted"]
print(f"\nweighted residuals: regression of their squares on the fitted value p = {lm.fit(lm.design(rw['fitted']), wres**2)['f_p']:.2f} (OLS residuals: {dg.breusch_pagan(r2, lm.design(r2['fitted']))['p']:.2g}); Jarque-Bera p = {dg.jarque_bera(wres)['p']:.2f}")
table([(nm, b, s1, s2, s3) for nm, b, s1, s2, s3 in zip(names2, rw["coef"], r2["se"], er.hc(r2, "HC3")["se"], rw["se"])], ["term", "WLS coef", "OLS se", "OLS HC3 se", "WLS se"], "%.4f")"""),
    md(r"""
The residual SD triples from the weakest to the strongest specimens, and the feasible-WLS variance model
says Var ∝ mean², so the SD is proportional to the mean: a constant coefficient of variation, as a testing
laboratory would expect. Weighting by 1/mean² removes the pattern (the weighted residuals pass the
Breusch-Pagan-type regression and look normal), tightens the standard errors relative to the honest HC3
ones, and gives a single number - a CV of about 6 % - that describes the scatter at every strength level.

## 5. Checking the chosen model
"""),
    code(r"""fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
ax[0].scatter(rw["fitted"], wres, s=6); ax[0].axhline(0, color="k", lw=0.5); ax[0].set_title("weighted residuals vs fitted")
q = dg.qq(wres); ax[1].scatter(q["theoretical"], q["sample"] / wres.std(), s=6); ax[1].plot([-3, 3], [-3, 3], "k", lw=0.5); ax[1].set_title("Q-Q of weighted residuals")
ax[2].scatter(clean.water_cement, dg.partial_residual(r2, 2), s=6); ax[2].set_title("partial residual: w/c"); plt.show()
hub = rb.m_estimate(Xc[:, chosen] / rw["fitted"][:, None], y / rw["fitted"], "huber")
print("Huber (on the weighted problem) vs WLS coefficients, max |difference| in se units:", round(float(np.max(np.abs(hub["coef"] - rw["coef"]) / rw["se"])), 2))
inf2 = dg.influence(rw); print(f"max Cook's D in the weighted fit {inf2['cooks_d'].max():.3f}; points above 4/n: {int(inf2['influential'].sum())} (none large)")
print(f"predicted R2 (PRESS, weighted problem): {dg.press(rw)['pred_r2']:.4f}")"""),
    md(r"""
On the weighted scale the residuals are homoscedastic and close to normal, the functional form passes RESET,
the robust fit agrees with least squares to a fraction of a standard error, and no specimen is influential.
The model is adequate by every diagnostic the course provides - which is a statement about these 411
specimens, not about mixes outside their range.

## 6. Predictions a design office can use
"""),
    code(r"""def design_rows(age, wc, sp, cement, agg20):
    a_, w_ = np.log(np.asarray(age, float)) - la.mean(), np.asarray(wc, float) - 0.5
    full = np.column_stack([np.ones(len(a_)), a_, w_, np.asarray(sp, float), np.asarray(cement, float) - 360, np.asarray(agg20, float), a_ * w_, w_**2, a_**2, np.asarray(sp, float) * w_])
    return full[:, chosen]
def predict_wls(Xn, level=0.95):
    mean = Xn @ rw["coef"]; var_mean = np.sum((Xn @ rw["vcov"]) * Xn, axis=1); q_ = sf.t_ppf(0.5 + level / 2, rw["df_resid"])
    se_pred = np.sqrt(var_mean + rw["sigma"] ** 2 * mean**2)          # the variance of a new specimen is (CV x mean)^2
    return mean, np.column_stack([mean - q_ * np.sqrt(var_mean), mean + q_ * np.sqrt(var_mean)]), np.column_stack([mean - q_ * se_pred, mean + q_ * se_pred])
mixes = pd.DataFrame({"age": [28, 28, 28, 90, 7], "wc": [0.40, 0.50, 0.60, 0.50, 0.50], "sp": [1, 0, 0, 0, 0], "cement": [400, 360, 320, 360, 360], "agg20": [0, 1, 1, 1, 1]})
Xn = design_rows(mixes.age, mixes.wc, mixes.sp, mixes.cement, mixes.agg20); mean, ci, pi = predict_wls(Xn)
mixes["predicted MPa"] = mean.round(1); mixes["95 % CI (mean)"] = [f"{a:.1f}-{b:.1f}" for a, b in ci]; mixes["95 % PI (one specimen)"] = [f"{a:.1f}-{b:.1f}" for a, b in pi]
print(mixes.to_string(index=False))
boot = []
for k in range(500):
    idx = R(1000 + k).integers(0, len(y), len(y)); rb_ = lm.wls(Xc[idx][:, chosen], y[idx], 1 / rw["fitted"][idx] ** 2)
    m_ = Xn[:1] @ rb_["coef"]; boot.append(m_[0] * (1 + rb_["sigma"] * R(2000 + k).standard_normal()))
print(f"\nbootstrap prediction interval for the first mix: {np.quantile(boot, [0.025, 0.975]).round(1).tolist()} (t interval {pi[0].round(1).tolist()})")
out = design_rows([28], [0.30], [0], [500], [0]); mo, _, po = predict_wls(out)
print(f"\na mix outside the data (w/c 0.30, 500 kg cement): predicted {mo[0]:.0f} MPa, PI {po[0].round(0).tolist()} - an extrapolation")
print(f"its leverage {float((out @ rw['XtX_inv'] @ out.T)[0, 0]) / mo[0]**2:.3f} is below the data's maximum {rw['hat'].max():.3f}: the hat matrix does not flag it")
print(f"the raw ranges do: w/c 0.30 vs tested {clean.water_cement.min():.2f}-{clean.water_cement.max():.2f}; cement 500 vs {clean.cement_kg_m3.min()}-{clean.cement_kg_m3.max()} kg/m3")"""),
    md(r"""
The prediction interval for a single specimen adds the variance of a new observation, which under the
constant-CV model is (CV × mean)²: wide for strong concrete, narrow for weak - the pattern the data showed.
The pairs bootstrap confirms the t-based interval. A mix outside the measured range gets a prediction with a
plausible-looking interval - and here even its leverage looks ordinary, because the point is only just
outside the design in each variable and the weights discount strong concrete. Leverage warns of
extrapolation only in the directions the design matrix spans; the ranges of the raw variables must be
checked separately, and the report must state them.

## 7. The report
"""),
    code(r"""b = dict(zip(names2, rw["coef"]))
report = (
    "# Compressive strength of concrete from mix and age: a regression model\n\n"
    "Data: 420 laboratory specimens; 3 duplicates, 4 strengths recorded in psi and 2 rows without a water/cement ratio were removed (411 kept).\n"
    f"Model: strength (MPa) = {b['const']:.2f} + {b['log age']:.2f} (log age - {la.mean():.2f}) {b['w/c']:+.1f} (w/c - 0.5) {b['SP']:+.2f} SP {b['cement']:+.4f} (cement - 360) {b['20 mm']:+.2f} [20 mm] {b['log age x w/c']:+.1f} (log age - {la.mean():.2f})(w/c - 0.5)\n"
    "       chosen by BIC and 10-fold cross-validation from 9 candidate terms; fitted by weighted least squares with variance proportional to the squared mean;\n"
    f"       coefficient of variation {100 * rw['sigma']:.1f} % (the scatter of one specimen about the mix's mean strength).\n"
    f"Checks: weighted residuals homoscedastic and normal; functional form passes RESET; no influential specimens (max Cook's D {inf2['cooks_d'].max():.2f});\n"
    f"       Huber and least-squares estimates agree; predictive R2 {dg.press(rw)['pred_r2']:.3f}.\n"
    f"Effects at w/c 0.5: doubling the curing age adds {b['log age'] * np.log(2):.1f} MPa; raising w/c by 0.1 lowers 28-day strength by {-0.1 * (b['w/c'] + b['log age x w/c'] * (np.log(28) - la.mean())):.1f} MPa (more at later ages);\n"
    f"       superplasticizer adds {b['SP']:.1f} MPa; 20 mm aggregate {b['20 mm']:+.1f} MPa; 10 kg/m3 more cement {10 * b['cement']:+.2f} MPa.\n"
    f"Use: for mixes within the tested range (w/c 0.35-0.65, cement 280-440 kg/m3, ages 3-90 d) the model predicts a mix's mean 28-day strength to about +-1 MPa and one specimen to about +-{100 * 1.97 * rw['sigma']:.0f} %.\n"
    "       Outside that range it is an extrapolation and should not be used without new tests.\n"
    "Record: all data decisions, model comparisons and checks are in this notebook; the data file documents its own faults.\n"
)
print(report)"""),
    md(r"""
A regression report states the data and what was removed and why, the model and how it was chosen, the
checks it passed, the effects in units the reader uses, and the range in which the predictions are valid.
The last point is the one most often omitted and the one that matters most to whoever uses the model next.
"""),
]

# =====================================================================================================
# Teaching layer
def _x(objectives, prereq, time, inside, exercises=(), implement=""):
    return dict(objectives=objectives, prereq=prereq, time=time, inside=inside, exercises=list(exercises), implement=implement)


EXTRAS["00_least_squares_from_first_principles"] = _x(
    ["derive the normal equations from the geometry of projection", "solve least squares by QR and explain why it beats the normal equations", "recognise what a fitted line cannot tell you"],
    "linear algebra (matrices, inverses), basic statistics", "60 min",
    [md("## Inside the algorithm: least squares by QR in four lines"), code(r"""Q, Rm = np.linalg.qr(X)                     # X = Q R with Q orthonormal, R upper triangular
b = np.linalg.solve(Rm, Q.T @ y)             # R b = Q'y by back-substitution
h = np.sum(Q**2, axis=1)                     # hat diagonal: row norms of Q
print(b.round(6), lm.fit(X, y)["coef"].round(6), np.allclose(h, lm.fit(X, y)["hat"]))""")],
    ["Show numerically that the fitted values are the orthogonal projection of y: compute the hat matrix H = X(X'X)^-1 X' for the first example, verify H^2 = H and H' = H, and that trace(H) = 2.",
     "Fit the Norris data (models.norris) by the normal equations and by QR, and compare both with the certified values. Then add 1e6 to x and refit both ways: which method degrades, and why does the slope not change?"],
    "**Implement it yourself:** write simple linear regression by hand (slope = Sxy/Sxx) and reproduce the intercept, slope and residual SD of the Norris data to all printed digits of the certified values.")

EXTRAS["01_simple_regression_and_inference"] = _x(
    ["compute and interpret standard errors, t tests and confidence intervals for coefficients", "distinguish confidence bands for the mean from prediction bands", "judge what R2 does and does not say", "verify interval coverage by simulation"],
    "notebook 00", "75 min",
    [md("## Inside the algorithm: the standard error of the slope"), code(r"""r = lm.fit(lm.design(x), y)
s = np.sqrt(r["rss"] / (len(y) - 2)); se_slope = s / np.sqrt(np.sum((x - x.mean()) ** 2))
print(f"by hand: {se_slope:.6f}; library: {r['se'][1]:.6f};  t = {r['coef'][1] / se_slope:.3f}; p = {2 * sf.t_sf(abs(r['coef'][1] / se_slope), len(y) - 2):.4f}")""")],
    ["For the Norris data, test H0: slope = 1 and H0: intercept = 0 separately, then jointly with lm.linear_hypothesis. Explain why the joint test's p-value is not the product of the two.",
     "Repeat the coverage simulation with x values spread over [0, 1] instead of [0, 10]. How do the slope's standard error and the two intervals change, and why does coverage not?"],
    "**Implement it yourself:** write the prediction interval for a new observation from scratch (t quantile, s, the leverage of the new x) and reproduce lm.predict's `pi` for three new x values.")

EXTRAS["02_multiple_regression"] = _x(
    ["build design matrices with dummies, interactions and polynomial terms", "interpret partial coefficients and read added-variable plots", "centre predictors so that main effects mean what you think", "clean data on documented grounds before modelling"],
    "notebooks 00-01", "90 min",
    [md("## Inside the algorithm: Frisch-Waugh-Lovell"), code(r"""Xo = X_int[:, [0, 1, 3, 4, 5, 6]]                           # everything except w/c (column 2)
ey = lm.fit(Xo, clean.strength_MPa.to_numpy())["resid"]; ex = lm.fit(Xo, X_int[:, 2])["resid"]
print(f"slope of residual on residual: {ex @ ey / (ex @ ex):.5f}; partial coefficient of w/c in the full fit: {r_int['coef'][2]:.5f}")""")],
    ["Fit strength on w/c with age as a factor (dummies) and with log(age) as a continuous term. Compare the fits by nested F test (the factor model contains the log model? check whether it does) and by adjusted R2, and say which you would report.",
     "Add the interaction between superplasticizer and w/c to the concrete model. Is it needed? Plot the fitted strength against w/c for the two superplasticizer levels."],
    "**Implement it yourself:** write a dummies() function that returns treatment-coded indicator columns for a categorical array (first level as reference) and check it against lm.dummies on the age variable.")

EXTRAS["03_anova_and_hypothesis_tests"] = _x(
    ["build and read a sequential ANOVA table", "test nested models and general linear hypotheses", "estimate contrasts with intervals", "account for multiple testing"],
    "notebooks 01-02", "60 min",
    [md("## Inside the algorithm: the extra-sum-of-squares F"), code(r"""r_red = lm.fit(np.delete(X, [3, 4], 1), y)
F = ((r_red["rss"] - r["rss"]) / 2) / (r["rss"] / r["df_resid"])
print(f"F = {F:.4f}, p = {sf.f_sf(F, 2, r['df_resid']):.4g}; library: {lm.nested_f(r_red, r)}")""")],
    ["Using the factor model for age, test whether strength increases *linearly* in log(age) against the unrestricted factor model (a nested F test with the log model as the reduced one).",
     "Simulate 2000 datasets with 8 noise predictors and n = 40. Compare the rejection rate of the overall F test with the rate at which the smallest of the 8 t-test p-values is below 0.05, and with Bonferroni."],
    "**Implement it yourself:** write the general linear hypothesis F test from the formula F = (Rb - r)'[R (X'X)^-1 R']^-1 (Rb - r)/(q s^2) and reproduce lm.linear_hypothesis for the 'age 56 = age 90' test.")

EXTRAS["04_diagnostics_residuals_leverage_influence"] = _x(
    ["read residual, Q-Q and residual-vs-leverage plots", "compute leverage, Cook's distance and DFFITS and know their rules of thumb", "use externally studentised residuals to find gross outliers", "use partial-residual plots to check functional form"],
    "notebooks 02-03", "75 min",
    [md("## Inside the algorithm: Cook's distance from the hat matrix"), code(r"""e, h, p_, s2 = r["resid"], r["hat"], r["n_params"], r["sigma2"]
D = e**2 / (p_ * s2) * h / (1 - h) ** 2
print(np.allclose(D, dg.influence(r)["cooks_d"]), " max:", D.max().round(4))""")],
    ["Compute Cook's distance for Anscombe's third dataset. Remove the flagged point, refit, and compare the slope with the robust fit of notebook 11 on the full data.",
     "In the cleaned concrete data, find the five specimens with the largest DFBETAS for the w/c coefficient. Do they share anything (age, mix)? What happens to the w/c coefficient without them?"],
    "**Implement it yourself:** write externally studentised residuals from scratch by refitting without each observation (a loop), and check against dg.residuals for the first 20 rows.")

EXTRAS["05_heteroscedasticity_wls_and_robust_errors"] = _x(
    ["test for heteroscedasticity with Breusch-Pagan and White", "compute HC0-HC3 sandwich standard errors and know when to use them", "fit weighted least squares with known or estimated weights", "show by simulation what each remedy buys"],
    "notebook 04", "75 min",
    [md("## Inside the algorithm: the HC0 sandwich"), code(r"""Xm, e = r["X"], r["resid"]; B = np.linalg.inv(Xm.T @ Xm)
V = B @ (Xm.T @ (Xm * (e**2)[:, None])) @ B
print(np.sqrt(np.diag(V)).round(4), er.hc(r, "HC0")["se"].round(4))""")],
    ["For the concrete data, fit WLS with weights 1/fitted^k for k = 0, 1, 2, 3 and compare the coefficient standard errors and the Breusch-Pagan p-value of the weighted residuals. Which k makes them homoscedastic?",
     "Simulate n = 20 with strong heteroscedasticity and compare the coverage of HC0, HC1, HC2 and HC3 intervals over 1000 datasets. Which is closest to nominal at this small n?"],
    "**Implement it yourself:** write weighted least squares by scaling rows with sqrt(w) and check coefficients, standard errors and fitted values against lm.wls.")

EXTRAS["06_correlated_errors_and_time_series_regression"] = _x(
    ["detect autocorrelated residuals with Durbin-Watson, Breusch-Godfrey and the ACF", "compute Newey-West standard errors", "fit AR(1) error models by Cochrane-Orcutt and GLS", "locate a change point and know what a searched p-value is worth"],
    "notebook 05", "75 min",
    [md("## Inside the algorithm: one Cochrane-Orcutt step"), code(r"""e = r["resid"]; rho = e[1:] @ e[:-1] / (e[:-1] @ e[:-1])
Xq, yq = X[1:] - rho * X[:-1], y[1:] - rho * y[:-1]
print(f"rho from the residuals: {rho:.4f}; quasi-differenced OLS heating slope: {lm.fit(Xq, yq)['coef'][1]:.3f}; library after iteration: {co['coef'][1]:.3f} with rho {co['rho']:.4f}")""")],
    ["Fit the energy model with lagged energy use (yesterday's kWh) as an extra predictor. How do the temperature coefficients and the Durbin-Watson statistic change? Is this a good idea?",
     "Simulate AR(1) errors with rho = 0.8 and compare, over 500 datasets, the coverage of the slope's OLS, HAC and Cochrane-Orcutt intervals for n = 50 and 500."],
    "**Implement it yourself:** write the Newey-West covariance with Bartlett weights from scratch for L lags and reproduce er.hac's standard errors on the energy fit.")

EXTRAS["07_multicollinearity"] = _x(
    ["measure collinearity with correlations, VIFs and condition numbers", "distinguish what collinearity harms (coefficients) from what it does not (predictions)", "identify the near-dependency from the eigenvectors", "use principal components as predictors"],
    "notebooks 02 and 04", "60 min",
    [md("## Inside the algorithm: VIF as 1/(1 - R2)"), code(r"""for j, nm in enumerate(hd["names"][1:], 1):
    others = [k for k in range(5) if k != j]
    print(f"{nm}: R2 on the others = {lm.fit(Xh[:, others], Xh[:, j])['r2']:.4f} -> VIF {1 / (1 - lm.fit(Xh[:, others], Xh[:, j])['r2']):.1f}")""")],
    ["Centre the predictors in a model with x, x^2 and x^3 (any x > 0) and compare the VIFs before and after centring. Why does centring help polynomial terms but not the Hald data?",
     "For the Hald data, compare the predictions and their standard errors at the 13 observed points from the four-variable model and from the x1 + x2 model. Then at a point outside the data (x1 = 20, x2 = 70, x3 = 20, x4 = 0)."],
    "**Implement it yourself:** compute the scaled condition number by SVD of the column-normalised design and reproduce dg.condition_number for the Hald and Longley data.")

EXTRAS["08_transformations_polynomials_and_splines"] = _x(
    ["choose a response transformation with the Box-Cox profile likelihood", "build truncated-power, B-spline and natural spline bases", "choose knots by cross-validation", "see why polynomials fail at boundaries and splines do not"],
    "notebooks 04 and 05", "75 min",
    [md("## Inside the algorithm: the Box-Cox profile log-likelihood"), code(r"""lam = 0.3; z = (y**lam - 1) / lam
rss = lm.fit(X, z)["rss"]; n_ = len(y)
print(f"-n/2 log(RSS/n) + (lam - 1) sum log y = {-0.5 * n_ * np.log(rss / n_) + (lam - 1) * np.sum(np.log(y)):.4f}; library {tr.box_cox_loglik(X, y, lam):.4f}")""")],
    ["Fit log(strength) with age as a natural spline (3 knots) instead of log(age). Compare by LOOCV with the log(age) model. Plot both curves on 1-150 days: which extrapolates sensibly?",
     "Build the truncated-power basis and the B-spline basis with the same knots and show that they span the same space (regress each column of one on the other and check the residuals)."],
    "**Implement it yourself:** write a cubic B-spline basis by the Cox-de Boor recursion and reproduce tr.bspline for 4 interior knots on [0, 1].")

EXTRAS["09_model_selection_and_cross_validation"] = _x(
    ["compute AIC, BIC, Cp and adjusted R2 and know what each optimises", "run best-subset and stepwise searches", "estimate prediction error by k-fold and leave-one-out cross-validation", "recognise selection bias and avoid it"],
    "notebooks 02-05", "90 min",
    [md("## Inside the algorithm: LOOCV from the PRESS residuals"), code(r"""r_ = lm.fit(X[:, by_size[4]["columns"]], y)
press = r_["resid"] / (1 - r_["hat"])
print(f"LOOCV RMSE without refitting: {np.sqrt(np.mean(press**2)):.5f}; by 411 refits: {sel.loocv(X[:, by_size[4]['columns']], y)['rmse']:.5f}")""")],
    ["Repeat the best-subset search on the concrete data using Cp and adjusted R2. Which criterion keeps the noise variables? Explain from the size of each criterion's penalty.",
     "Run 10-fold CV with five different random fold assignments for the 6-term model. How much does the CV RMSE vary? Compare with the one-SE rule's margin."],
    "**Implement it yourself:** write k-fold cross-validation for OLS from scratch (fold indices, refit, out-of-fold errors) and check it against sel.cross_validate with the same folds.")

EXTRAS["10_ridge_lasso_and_elastic_net"] = _x(
    ["fit ridge regression and read its effective degrees of freedom", "fit the lasso by coordinate descent and read its path", "choose the penalty by cross-validation with the one-SE rule", "apply penalised regression where p > n"],
    "notebooks 07 and 09", "90 min",
    [md("## Inside the algorithm: one coordinate-descent sweep"), code(r"""Xs = (Xl - Xl.mean(0)) / Xl.std(0); yc = yl - yl.mean(); n_ = len(yc); lam_ = 0.2
bb = np.zeros(p); rr = yc.copy()
for _ in range(50):
    for j in range(p):
        rho_ = Xs[:, j] @ rr / n_ + bb[j]
        new = np.sign(rho_) * max(abs(rho_) - lam_, 0.0)
        rr += Xs[:, j] * (bb[j] - new); bb[j] = new
print(bb.round(3)); print(rg.lasso(Xl, yl, lam_)["coef_std"].round(3))""")],
    ["Standardisation matters: fit the lasso to the concrete candidate terms with and without standardising the predictors (pass standardize=False). Which terms enter first in each case, and why is the unstandardised path misleading?",
     "For the spectra, compare ridge, lasso and PLS (notebook 18) on ten random train/test splits. Report mean and SD of the test RMSE. Is any method reliably better?"],
    "**Implement it yourself:** write ridge regression by SVD (b = V diag(d/(d^2 + lambda)) U'y) and reproduce rg.ridge's standardised coefficients and effective degrees of freedom.")

EXTRAS["11_robust_and_quantile_regression"] = _x(
    ["fit Huber and Tukey M-estimators by IRLS and read their weights", "measure breakdown and know the limits of M-estimation", "fit quantile regression and interpret quantile lines", "find and handle a gross error in nonlinear data"],
    "notebook 04", "75 min",
    [md("## Inside the algorithm: the IRLS loop for Huber"), code(r"""b = lm.fit(X, d["y"])["coef"]
for it in range(20):
    e = d["y"] - X @ b; s_ = np.median(np.abs(e - np.median(e))) / 0.6745; u = e / s_
    w = np.where(np.abs(u) <= 1.345, 1.0, 1.345 / np.abs(u)); b = lm.wls(X, d["y"], w)["coef"]
print(b.round(4), hub["coef"].round(4))""")],
    ["Add three high-leverage points (x = 30, y far below the line) to a clean dataset and fit OLS, Huber, Tukey and Theil-Sen. Which survive? Then flag the points with the hat matrix and refit without them.",
     "Fit quantile regressions at tau = 0.1, 0.25, 0.5, 0.75, 0.9 to the concrete data (strength on log age and w/c). Does the w/c effect differ between the lower and upper quantiles? What would a specification writer use?"],
    "**Implement it yourself:** write Theil-Sen (median of pairwise slopes) from scratch and check against rb.theil_sen; then estimate its standard error by the pairs bootstrap.")

EXTRAS["12_bootstrap_and_resampling_inference"] = _x(
    ["run pairs, residual and wild bootstraps and know which assumptions each makes", "build percentile, basic and BCa intervals", "bootstrap statistics that have no formula", "run permutation tests"],
    "notebooks 05 and 11", "75 min",
    [md("## Inside the algorithm: the pairs bootstrap in five lines"), code(r"""g_ = R(9); slopes = []
for _ in range(1000):
    idx = g_.integers(0, len(y), len(y)); slopes.append(lm.fit(X[idx], y[idx])["coef"][1])
print(f"bootstrap se {np.std(slopes, ddof=1):.4f}, percentile interval {np.quantile(slopes, [0.025, 0.975]).round(4)}")""")],
    ["Bootstrap the R2 of the concrete model and give a 95 % interval. Then bootstrap the *difference* in R2 between the models with and without the interaction term. Does the interval exclude zero?",
     "Compare percentile and BCa intervals for the residual SD (a skewed statistic) over 200 simulated datasets of n = 15: which has coverage closer to 95 %?"],
    "**Implement it yourself:** write the wild bootstrap with Rademacher weights and show by simulation that its slope se agrees with HC3 under heteroscedasticity.")

EXTRAS["13_logistic_regression"] = _x(
    ["fit logistic regression by IRLS and interpret coefficients as odds ratios", "test with deviance (LR) and Wald statistics", "assess calibration and discrimination", "choose a decision threshold from costs, and recognise separation"],
    "notebooks 02-03", "75 min",
    [md("## Inside the algorithm: one IRLS step"), code(r"""eta = np.zeros(len(y))
for it in range(6):
    mu = 1 / (1 + np.exp(-eta)); w = mu * (1 - mu); z = eta + (y - mu) / w
    b = lm.wls(X, z, w)["coef"]; eta = X @ b
print(b.round(4)); print(r["coef"].round(4))""")],
    ["Fit the defect pass/fail outcome with a probit link and compare predicted probabilities with the logit fit. Where do they differ most?",
     "Choose the threshold that minimises expected cost when a missed failing shift costs 10 and an unnecessary inspection costs 1, using the fitted probabilities. Report sensitivity and specificity at that threshold."],
    "**Implement it yourself:** write the AUC by counting concordant pairs (a double loop) and check against glm.roc on the defect model.")

EXTRAS["14_count_regression_poisson_and_negative_binomial"] = _x(
    ["fit Poisson regression with an offset and read rate ratios", "diagnose overdispersion and repair it with quasi-Poisson or the negative binomial", "use Pearson and deviance residuals for counts", "place models in the GLM framework"],
    "notebook 13", "60 min",
    [md("## Inside the algorithm: the Poisson deviance"), code(r"""mu = rp["fitted"]
dev = 2 * np.sum(np.where(y > 0, y * np.log(y / mu), 0) - (y - mu))
print(f"{dev:.4f} vs library {rp['deviance']:.4f}; Pearson {np.sum((y - mu)**2 / mu):.4f} vs {rp['pearson_chi2']:.4f}")""")],
    ["Fit the defect counts without the offset, with log(units) as an ordinary predictor instead. Is its coefficient close to 1? Test that hypothesis.",
     "Simulate Poisson counts with mean 2 and fit both Poisson and negative binomial. What theta does the NB estimate, and what does the LR test say? Repeat with NB(theta = 1) data."],
    "**Implement it yourself:** write the Pearson dispersion statistic and the quasi-Poisson standard errors from the Poisson fit's components, and check against glm.dispersion_test.")

EXTRAS["15_nonlinear_regression"] = _x(
    ["fit nonlinear models by Levenberg-Marquardt from linearised starting values", "compare Wald and profile-likelihood intervals", "draw delta-method confidence and prediction bands", "reparametrise ill-conditioned models"],
    "notebooks 01 and 11", "75 min",
    [md("## Inside the algorithm: one Gauss-Newton step"), code(r"""b = b0.copy()
for it in range(8):
    J = nl.jacobian(nl.michaelis_menten, b, s); res_ = v - nl.michaelis_menten(b, s)
    b = b + np.linalg.lstsq(J, res_, rcond=None)[0]
    print(it, b.round(5), round(float(np.sum((v - nl.michaelis_menten(b, s))**2)), 6))""")],
    ["Fit the enzyme data at both temperatures jointly with a shared Km and separate Vmax values (a 3-parameter model), and test against separate Km values by an F test on the residual sums of squares.",
     "Fit a logistic growth curve to simulated data with and without the plateau being reached. Compare the Wald and profile intervals for the asymptote in the two cases."],
    "**Implement it yourself:** write a finite-difference Jacobian and the Levenberg-Marquardt loop from scratch and reproduce nl.fit's Michaelis-Menten estimates.")

EXTRAS["16_mixed_models"] = _x(
    ["recognise grouped data and the failures of pooled and fixed-effect analyses", "fit random-intercept and random-slope models by REML", "interpret variance components, ICC and BLUPs", "test random effects with boundary-aware likelihood ratios"],
    "notebooks 03 and 15", "75 min",
    [md("## Inside the algorithm: the marginal likelihood of one batch"), code(r"""Xb, yb_ = X[grp == 1], y[grp == 1]; n_b = len(yb_)
V = ri["sigma2"] * np.eye(n_b) + ri["sd_group"]**2 * np.ones((n_b, n_b))
res_ = yb_ - Xb @ ri["coef"]
ll_b = -0.5 * (n_b * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + res_ @ np.linalg.solve(V, res_))
print(f"batch 1 contributes {ll_b:.3f} to the ML log-likelihood (the REML criterion adds the fixed-effects correction)")""")],
    ["Compute the per-batch OLS slopes and compare them with the fixed slope plus each batch's slope BLUP from the random-slope model. Plot one against the other: how strong is the shrinkage?",
     "Simulate 10 batches of 5 with a true between-batch SD of 0 and fit the random-intercept model 300 times. How often is the estimated SD exactly 0, and what does that imply for the LR test?"],
    "**Implement it yourself:** write the REML profile log-likelihood for a random-intercept model (loop over groups, Cholesky of each V_i) and maximise it over log(sd_group) with nl.nelder_mead; reproduce mm.fit's variance components.")

EXTRAS["17_nonparametric_regression"] = _x(
    ["fit kernel, local linear and LOESS smoothers and choose the bandwidth by GCV", "fit smoothing splines and read lambda as effective degrees of freedom", "fit additive models by backfitting", "see boundary bias and the bias-variance trade-off in smoothers"],
    "notebooks 08 and 09", "75 min",
    [md("## Inside the algorithm: Nadaraya-Watson in three lines"), code(r"""h = 0.06; K = np.exp(-0.5 * ((xx[:, None] - x[None, :]) / h) ** 2)
fhat = (K @ y) / K.sum(axis=1)
print(np.allclose(fhat, npr.kernel_smoother(x, y, xx, h, 0)["fitted"]))""")],
    ["Smooth the energy data's residuals (from the degree-day model) against day with a smoothing spline and with LOESS. Does the retrofit show as a step? How does GCV's choice of smoothing affect it?",
     "Compare local linear smoothing with bandwidth chosen by GCV against the GCV smoothing spline on 100 simulated datasets from the sine truth: mean squared error at the boundaries and in the interior."],
    "**Implement it yourself:** write the Reinsch smoothing-spline solve (build Q and R from the knot spacings, solve for the second derivatives, recover the fitted values) and check against npr.smoothing_spline for one lambda.")

EXTRAS["18_chemometrics_pcr_and_pls"] = _x(
    ["compute PCA by SVD and read a scree plot", "fit PCR and PLS and choose components by cross-validation", "read loadings and coefficient vectors as spectra", "connect shrinkage to Bayesian priors"],
    "notebooks 07 and 10", "75 min",
    [md("## Inside the algorithm: one NIPALS component"), code(r"""Xc_ = A - A.mean(0); yc_ = cA - cA.mean()
w = Xc_.T @ yc_; w /= np.linalg.norm(w); t = Xc_ @ w; pl_ = Xc_.T @ t / (t @ t); q = yc_ @ t / (t @ t)
print(f"first weight vector agrees with the library: {np.allclose(w, pl['weights'][:, 0])}; y loading q = {q:.4f} vs {pl['y_loadings'][0]:.4f}")""")],
    ["Build a PLS model for analyte B. How many components does CV choose, and do the coefficients peak at B's bands (1420 and 1600 nm)? Compare with the model for A.",
     "Add the two saturated spectra back and refit PLS. How much does the test RMSEP for the clean spectra change? Where do the saturated samples fall in a plot of the first two scores?"],
    "**Implement it yourself:** write PCR from scratch (SVD, regression of y on the first k scores, back-transformation to wavelength coefficients) and reproduce mv.pcr for k = 3.")

EXTRAS["19_project_concrete_strength"] = _x(
    ["clean a dataset on documented grounds and record the decisions", "choose a transformation and a model by diagnostics and cross-validation", "check a chosen model with every tool of the course", "report predictions with the right interval and the range of validity"],
    "the whole course", "4 h",
    [md("## Inside the analysis: why the interaction matters for 28-day predictions"), code(r"""for w_ in (0.4, 0.5, 0.6):
    with_int = predict_wls(design_rows([28], [w_], [0], [360], [1]))[0][0]
    r_add = lm.fit(X1, y); without = r_add["coef"] @ np.r_[1, np.log(28) - la.mean(), w_ - 0.5, 0, 0, 1]
    print(f"w/c {w_}: 28-day strength {with_int:.1f} MPa with the interaction, {without:.1f} without")""")],
    ["Convert the four psi values to MPa instead of dropping them, refit the chosen model, and compare coefficients and prediction intervals. Does the decision matter for a design office?",
     "The data cover ages 3-90 days. Using the chosen model, predict 365-day strength for a w/c = 0.5 mix with its prediction interval, and explain in two sentences why the interval is not to be trusted."],
    "**Implement it yourself:** write weighted k-fold cross-validation (fit WLS on the training folds with weights 1/fitted^2, score the test folds by weighted squared error) and use it to compare the final model with a natural-spline model in age and w/c with their interaction (notebook 08). Report both CV errors with standard errors and decide.")
def apply_extras(name, cells):
    ex = EXTRAS[name]
    header = md(
        "**What you will learn**\n"
        + "\n".join(f"- {o}" for o in ex["objectives"])
        + f"\n\n**Before you start:** {ex['prereq']}  ·  **Time:** about {ex['time']}"
    )
    cells = [cells[0], header] + list(cells[1:])
    items = ex["exercises"] + [ex["implement"]]
    exercises = md("## Exercises\n" + "\n".join(f"{k}. {t}" for k, t in enumerate(items, 1)))
    return cells + list(ex["inside"]) + [exercises]


def write_all(run: bool = True, only=()):
    import nbclient

    for name in sorted(NOTEBOOKS):
        if only and not name.startswith(tuple(only)):
            continue
        cells = apply_extras(name, NOTEBOOKS[name])
        nb = new_notebook(
            cells=cells,
            metadata={
                "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                "language_info": {"name": "python"},
            },
        )
        if run:
            nbclient.NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        nbformat.write(nb, HERE / f"{name}.ipynb")
        print("wrote", name, flush=True)


if __name__ == "__main__":
    write_all(run="--no-run" not in sys.argv, only=[a for a in sys.argv[1:] if not a.startswith("--")])
