"""Build the worked solutions to every exercise of the course, as executed notebooks.

The exercise texts are taken from ../notebooks/build_notebooks.py, so questions and solutions cannot
drift apart; the build fails if a notebook's number of solutions differs from its number of exercises.

    python solutions/build_solutions.py            # build and execute all solution notebooks
    python solutions/build_solutions.py 05 12      # only those whose names start with 05 or 12
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_notebook

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("course", HERE.parent / "notebooks" / "build_notebooks.py")
course = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(course)
md, code = course.md, course.code
SOLUTIONS: dict[str, dict] = {}


def solutions(name, setup="", imports=()):
    """Register the solutions of one course notebook: a function returning one list of cells per exercise."""

    def deco(fn):
        SOLUTIONS[name] = {"setup": setup, "imports": list(imports), "answers": fn()}
        return fn

    return deco


def exercises(name) -> list[str]:
    cells = course.apply_extras(name, list(course.NOTEBOOKS[name]))
    text = [c.source for c in cells if c.cell_type == "markdown" and "## Exercises" in c.source][0]
    items = re.split(r"\n(?=\d+\. )", text.split("## Exercises")[1].strip())
    return [re.sub(r"^\d+\.\s*", "", it).strip() for it in items]


def notebook_cells(name) -> list:
    title = re.sub(r"^#\s*", "", course.NOTEBOOKS[name][0].source.strip().splitlines()[0])
    entry = SOLUTIONS[name]
    ex = exercises(name)
    if len(ex) != len(entry["answers"]):
        raise ValueError(f"{name}: {len(ex)} exercises but {len(entry['answers'])} solutions")
    cells = [
        md(f"""
# Solutions · {title}

Worked solutions to the exercises of [notebook {name[:2]}](../notebooks/{name}.ipynb). Try each exercise
yourself before reading its solution - the learning happens in the attempt. Solutions are one way to
answer each question; other correct approaches exist.
"""),
        course.setup_cell(entry["imports"]),
    ] + ([code(entry["setup"])] if entry["setup"] else [])
    for i, (text, answer) in enumerate(zip(ex, entry["answers"]), 1):
        cells.append(md(f"## Exercise {i}\n\n{text}"))
        cells.extend(answer)
    return cells


def write_all(only=()):
    import nbclient

    for name in SOLUTIONS:
        if only and not name.startswith(tuple(only)):
            continue
        nb = new_notebook(
            cells=notebook_cells(name),
            metadata={
                "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                "language_info": {"name": "python"},
            },
        )
        nbclient.NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        path = HERE / f"{name[:2]}_solutions.ipynb"
        nbformat.write(nb, path)
        print("wrote", path.name, flush=True)


@solutions("00_least_squares_from_first_principles", imports=["from engregress import linear as lm, models"])
def _():
    return [
        [code(r"""g = R(0); x = np.sort(g.uniform(0, 10, 12)); y = 2 + 1.5 * x + g.normal(size=12) * 2; X = lm.design(x)
H = X @ np.linalg.inv(X.T @ X) @ X.T
print("H^2 = H:", np.allclose(H @ H, H), " H' = H:", np.allclose(H, H.T), " trace(H) =", round(float(np.trace(H)), 10))
print("H y equals the fitted values:", np.allclose(H @ y, lm.fit(X, y)["fitted"]), " (I - H) y equals the residuals:", np.allclose((np.eye(12) - H) @ y, lm.fit(X, y)["resid"]))"""),
         md(r"""
H is idempotent and symmetric - the two properties of an orthogonal projection - and its trace equals its
rank, the number of columns of X. Fitted values are Hy, residuals (I − H)y, and the two are orthogonal because
H(I − H) = 0.
""")],
        [code(r"""nr = models.norris(); y = nr["y"]
for shift in (0.0, 1e4, 1e6):
    X = lm.design(nr["x"] + shift)
    b_qr = lm.fit(X, y)["coef"]; b_ne = np.linalg.solve(X.T @ X, X.T @ y)
    slope = nr["certified"]["coef"][1]
    print(f"x + {shift:.0e}: slope relative error, QR {abs(b_qr[1] / slope - 1):.1e}; normal equations {abs(b_ne[1] / slope - 1):.1e}")"""),
         md(r"""
Adding 10⁶ to x makes the two columns of X (ones and x) nearly parallel: the slope is unchanged but the
problem is badly conditioned, and squaring the condition number in X′X costs the normal-equations solution
about six digits while QR loses almost none. A real-world version is a year as a predictor (1990, 1991, ...)
or a temperature in kelvin: centre such variables before fitting.
""")],
        [code(r"""nr = models.norris(); x, y = nr["x"], nr["y"]
xc, yc = x - x.mean(), y - y.mean()
b1 = float(xc @ yc / (xc @ xc)); b0 = float(y.mean() - b1 * x.mean())
resid = y - b0 - b1 * x; s = float(np.sqrt(resid @ resid / (len(y) - 2)))
print(f"intercept {b0:.15f} (certified -0.262323073774029)")
print(f"slope     {b1:.15f} (certified 1.00211681802045)")
print(f"residual SD {s:.15f} (certified 0.884796396144373)")"""),
         md(r"""
For one predictor the normal equations reduce to Sxy/Sxx, and with the data centred first the computation
is as accurate as any: every certified digit is reproduced.
""")],
    ]


@solutions("01_simple_regression_and_inference", imports=["from engregress import linear as lm, models, special as sf"])
def _():
    return [
        [code(r"""nr = models.norris(); r = lm.fit(lm.design(nr["x"]), nr["y"])
t_slope = (r["coef"][1] - 1) / r["se"][1]; t_int = r["coef"][0] / r["se"][0]
print(f"slope = 1: t = {t_slope:.3f}, p = {2 * sf.t_sf(abs(t_slope), r['df_resid']):.4f};  intercept = 0: t = {t_int:.3f}, p = {2 * sf.t_sf(abs(t_int), r['df_resid']):.4f}")
joint = lm.linear_hypothesis(r, np.eye(2), [0.0, 1.0]); print(f"jointly: F = {joint['F']:.3f}, p = {joint['p']:.4f}")
print("correlation of the two estimates:", round(float(r["vcov"][0, 1] / np.sqrt(r["vcov"][0, 0] * r["vcov"][1, 1])), 3))"""),
         md(r"""
The joint test accounts for the covariance between the intercept and slope estimates (they are negatively
correlated when x is positive), so its p-value is neither the product nor the minimum of the two marginal
ones. Separately, the slope differs from 1 at the 5 % level while the intercept does not differ from 0;
jointly, the pair (0, 1) is rejected too - a very small but real calibration offset.
""")],
        [code(r"""def coverage(span, n_rep=1500, n=20):
    hit_b = hit_pi = 0; ses = []
    for k in range(n_rep):
        gk = R(k); xs = gk.uniform(0, span, n); ys = 3 + 0.8 * xs + gk.normal(size=n); rr = lm.fit(lm.design(xs), ys)
        hit_b += rr["ci"][1, 0] <= 0.8 <= rr["ci"][1, 1]; ses.append(rr["se"][1])
        pi = lm.predict(rr, [[1.0, span / 2]])["pi"][0]; hit_pi += pi[0] <= 3 + 0.8 * span / 2 + gk.normal() <= pi[1]
    return hit_b / n_rep, hit_pi / n_rep, np.mean(ses)
for span in (1, 10):
    cb, cp, se = coverage(span); print(f"x in [0, {span}]: slope se {se:.3f}, slope CI coverage {cb:.3f}, PI coverage {cp:.3f}")"""),
         md(r"""
Compressing the x range by 10 multiplies the slope's standard error by 10 (Sxx shrinks by 100): the
estimate is far less precise. Coverage is unchanged, because the interval widens to match - the formula is
right in both designs. Precision comes from spreading x; validity comes from the model.
""")],
        [code(r"""g = R(1); x = np.sort(g.uniform(0, 10, 25)); y = 3 + 0.8 * x + g.normal(size=25) * 1.5
r = lm.fit(lm.design(x), y); s = r["sigma"]; n = len(y); q = sf.t_ppf(0.975, n - 2); Sxx = np.sum((x - x.mean()) ** 2)
for x0 in (2.0, 5.0, 12.0):
    h0 = 1 / n + (x0 - x.mean()) ** 2 / Sxx
    mean = r["coef"][0] + r["coef"][1] * x0; half = q * s * np.sqrt(1 + h0)
    lib = lm.predict(r, [[1.0, x0]])["pi"][0]
    print(f"x0 = {x0:4}: by hand ({mean - half:.3f}, {mean + half:.3f}); library ({lib[0]:.3f}, {lib[1]:.3f})")"""),
         md(r"""
The prediction interval is ŷ ± t·s·√(1 + 1/n + (x₀ − x̄)²/Sxx): the 1 is the new observation's own scatter,
the rest is the uncertainty of the line, which grows with distance from x̄.
""")],
    ]


@solutions("02_multiple_regression", imports=["from engregress import linear as lm, datasets"])
def _():
    return [
        [code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates(); clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = clean.strength_MPa.to_numpy(); wcc = clean.water_cement.to_numpy() - 0.5
D, lv = lm.dummies(clean.age_days); X_factor = lm.design(wcc, D); X_log = lm.design(wcc, np.log(clean.age_days))
rf, rl = lm.fit(X_factor, y), lm.fit(X_log, y)
print(f"factor model: {rf['n_params']} params, adj R2 {rf['adj_r2']:.4f}, sigma {rf['sigma']:.3f};  log(age) model: {rl['n_params']} params, adj R2 {rl['adj_r2']:.4f}, sigma {rl['sigma']:.3f}")
print("nested F (log model within the factor model):", {k: round(float(v), 4) for k, v in lm.nested_f(rl, rf).items()})
print("fitted age effects (factor) vs log(age) prediction:", [(a, round(float(e), 2)) for a, e in zip(lv, rf["coef"][2:])], "|", [(a, round(float(rl["coef"][2] * (np.log(a) - np.log(3))), 2)) for a in lv])"""),
         md(r"""
The log model is nested in the factor model (a linear function of log age is one of the curves the five
age levels can describe), so the F test is valid: it does not reject, meaning log(age) captures the age
effect with one parameter instead of four. Adjusted R² agrees. Report the log model - more parsimonious,
interpretable, and able to interpolate between the tested ages.
""")],
        [code(r"""lac = np.log(clean.age_days.to_numpy()); lac = lac - lac.mean(); sp = clean.superplasticizer.to_numpy(float)
X0 = lm.design(lac, wcc, sp, clean.cement_kg_m3 - 360, clean.aggregate_mm == 20, lac * wcc); X1 = np.column_stack([X0, sp * wcc])
r0, r1 = lm.fit(X0, y), lm.fit(X1, y)
print("SP x w/c interaction:", {k: round(float(v), 4) for k, v in lm.nested_f(r0, r1).items()}, " coefficient", round(float(r1["coef"][-1]), 2), "+-", round(float(r1["se"][-1]), 2))
ww = np.linspace(0.35, 0.65, 50)
fig, ax = plt.subplots(figsize=(6, 3.5))
for s_, nm in ((0, "no SP"), (1, "SP")):
    ax.plot(ww, lm.predict(r1, lm.design(np.zeros(50), ww - 0.5, np.full(50, s_), np.zeros(50), np.zeros(50), np.zeros(50), s_ * (ww - 0.5)))["mean"], label=nm)
ax.set_xlabel("w/c"); ax.set_ylabel("strength at the mean log age (MPa)"); ax.legend(); plt.show()"""),
         md(r"""
The data do not support an SP × w/c interaction: the two lines are parallel within noise, and the nested F
test does not reject. The superplasticizer adds a constant 4-5 MPa whatever the water content - consistent
with the generator, which had no such interaction.
""")],
        [code(r"""def dummies_mine(cats):
    levels = sorted(set(cats)); return np.column_stack([(np.asarray(cats) == lv).astype(float) for lv in levels[1:]]), levels[1:]
Dm, lm_ = dummies_mine(clean.age_days.tolist()); Dl, ll = lm.dummies(clean.age_days)
print("same levels:", lm_ == ll, " same columns:", np.array_equal(Dm, Dl), " columns sum to 1 - [reference]:", np.allclose(Dm.sum(axis=1), (clean.age_days != 3).astype(float)))"""),
         md(r"""
Treatment coding drops the first level, whose effect becomes the intercept; the other columns are
indicators. Keeping all levels with an intercept would make X rank deficient (the dummy trap).
""")],
    ]


@solutions("03_anova_and_hypothesis_tests", imports=["from engregress import linear as lm, datasets, special as sf"])
def _():
    return [
        [code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates(); clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = clean.strength_MPa.to_numpy(); wcc = clean.water_cement.to_numpy() - 0.5; sp = clean.superplasticizer.to_numpy(float); agg = (clean.aggregate_mm == 20).to_numpy(float)
D, lv = lm.dummies(clean.age_days)
rf = lm.fit(lm.design(wcc, sp, agg, D), y); rl = lm.fit(lm.design(wcc, sp, agg, np.log(clean.age_days)), y)
print("linear-in-log(age) against the free factor:", {k: round(float(v), 4) for k, v in lm.nested_f(rl, rf).items()})
print("factor effects relative to 3 d:", rf["coef"][4:].round(2).tolist(), " log-model predictions:", (rl["coef"][4] * (np.log(np.array(lv)) - np.log(3))).round(2).tolist())"""),
         md(r"""
The reduced model (one slope in log age) is nested in the full one (four free age effects), so the extra
sum of squares with 3 numerator degrees of freedom tests linearity in log age. The small F says the four
age means lie on a log line to within noise: the data support the one-parameter description.
""")],
        [code(r"""rej_f = rej_min = rej_bonf = 0
for k in range(2000):
    gk = R(k); Xn = lm.add_constant(gk.normal(size=(40, 8))); yn = gk.normal(size=40); r = lm.fit(Xn, yn)
    rej_f += r["f_p"] < 0.05; rej_min += r["p"][1:].min() < 0.05; rej_bonf += r["p"][1:].min() < 0.05 / 8
print(f"overall F rejects {rej_f / 2000:.3f}; smallest t p-value < 0.05: {rej_min / 2000:.3f}; Bonferroni: {rej_bonf / 2000:.3f}")"""),
         md(r"""
The F test keeps its 5 % size because it is one test; picking the smallest of eight p-values inflates the
false-positive rate to about a third; Bonferroni restores it (slightly conservatively). Screening
coefficients one by one is eight tests, and must be treated as such.
""")],
        [code(r"""rf = lm.fit(lm.design(wcc, D, sp, agg), y)      # columns: const, w/c, age7, age28, age56, age90, SP, agg
Rm = np.zeros((1, 8)); Rm[0, 4], Rm[0, 5] = 1, -1
d = Rm @ rf["coef"]; M = Rm @ rf["XtX_inv"] @ Rm.T; q = 1
F = float(d @ np.linalg.solve(M, d) / (q * rf["sigma2"])); p = float(sf.f_sf(F, q, rf["df_resid"]))
print(f"by hand: F = {F:.4f}, p = {p:.3g};  library: {lm.linear_hypothesis(rf, Rm)}")"""),
         md(r"""
For a single restriction the F statistic is the square of the t statistic of the contrast; the matrix
form handles any number of simultaneous restrictions the same way.
""")],
    ]


@solutions("04_diagnostics_residuals_leverage_influence", imports=["from engregress import linear as lm, diagnostics as dg, robust as rb, models, datasets"])
def _():
    return [
        [code(r"""an = models.anscombe(); x, y = np.array(an["x3"]), np.array(an["y3"]); X = lm.design(x)
r = lm.fit(X, y); inf = dg.influence(r); j = int(np.argmax(inf["cooks_d"]))
print(f"flagged point {j}: Cook's D {inf['cooks_d'][j]:.2f} (4/n = {4 / 11:.2f})")
r_drop = lm.fit(np.delete(X, j, 0), np.delete(y, j)); tuk = rb.m_estimate(X, y, "tukey")
print(f"slope: all data {r['coef'][1]:.4f}; without the point {r_drop['coef'][1]:.4f}; Tukey biweight on all data {tuk['coef'][1]:.4f}; Tukey weight of the point {tuk['weights'][j]:.3f}")"""),
         md(r"""
Removing the one outlier gives the slope of the exact line the other ten points lie on, and the biweight
estimator reaches the same answer automatically by giving the point zero weight. Both tell the same story;
the diagnostic tells you *which* point, which the robust fit alone does not.
""")],
        [code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates(); clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = clean.strength_MPa.to_numpy(); la = np.log(clean.age_days.to_numpy()); lac = la - la.mean(); wcc = clean.water_cement.to_numpy() - 0.5
X = lm.design(lac, wcc, clean.superplasticizer, clean.cement_kg_m3 - 360, clean.aggregate_mm == 20, lac * wcc); r = lm.fit(X, y)
inf = dg.influence(r); top = np.argsort(-np.abs(inf["dfbetas"][:, 2]))[:5]
print(clean.iloc[top][["age_days", "water_cement", "strength_MPa"]].assign(dfbetas_wc=inf["dfbetas"][top, 2].round(3)).to_string())
r5 = lm.fit(np.delete(X, top, 0), np.delete(y, top)); print(f"\nw/c coefficient: all {r['coef'][2]:.2f} +- {r['se'][2]:.2f}; without the five {r5['coef'][2]:.2f}")"""),
         md(r"""
The specimens with the largest DFBETAS for w/c sit at the extremes of the w/c range (where leverage for
that coefficient is highest) and at the extreme ages. Removing all five moves the coefficient by well under
one standard error: the estimate is robust to any handful of specimens.
""")],
        [code(r"""ext = np.empty(20)
for i in range(20):
    ri = lm.fit(np.delete(X, i, 0), np.delete(y, i)); pred = X[i] @ ri["coef"]
    h = X[i] @ ri["XtX_inv"] @ X[i]; ext[i] = (y[i] - pred) / (ri["sigma"] * np.sqrt(1 + h))
print(np.max(np.abs(ext - dg.residuals(r)["studentized_external"][:20])))"""),
         md(r"""
The externally studentised residual is the prediction error of observation i from a fit without it, scaled
by that fit's residual SD and the prediction variance 1 + x_i′(X_(i)′X_(i))⁻¹x_i. The closed form avoids the
n refits, but the loop shows what the number means.
""")],
    ]


@solutions("05_heteroscedasticity_wls_and_robust_errors", imports=["from engregress import linear as lm, diagnostics as dg, errors as er, datasets, models"])
def _():
    return [
        [code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates(); clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = clean.strength_MPa.to_numpy(); la = np.log(clean.age_days.to_numpy()); lac = la - la.mean(); wcc = clean.water_cement.to_numpy() - 0.5
X = lm.design(lac, wcc, clean.superplasticizer, clean.cement_kg_m3 - 360, clean.aggregate_mm == 20, lac * wcc); r = lm.fit(X, y)
rows = []
for k in (0, 1, 2, 3):
    rw = lm.wls(X, y, 1 / r["fitted"] ** k); wres = rw["resid"] * r["fitted"] ** (-k / 2)
    rows.append((k, rw["se"][2], lm.fit(lm.design(rw["fitted"]), wres**2)["f_p"]))
print(pd.DataFrame(rows, columns=["k in weights 1/fitted^k", "se of w/c", "BP-type p of weighted residuals"]).to_string(index=False))"""),
         md(r"""
k = 2 (weights inversely proportional to the squared mean) is the one that makes the weighted residuals
homoscedastic: the SD is proportional to the mean. The reported standard errors are not a guide to the
right k - a wrong weighting reports a standard error computed under its own wrong assumption - which is why
the choice must come from the residual test, not from the smallest se.
""")],
        [code(r"""rows = []
for kind in ("HC0", "HC1", "HC2", "HC3"):
    cov = 0
    for k in range(1000):
        d = models.heteroscedastic(20, R(k), sd_fn=lambda t: 0.2 + 1.5 * np.abs(t)); rr = lm.fit(lm.design(d["x"]), d["y"]); h = er.hc(rr, kind)
        cov += h["ci"][1, 0] <= 2 <= h["ci"][1, 1]
    rows.append((kind, cov / 1000))
print(pd.DataFrame(rows, columns=["covariance", "slope coverage, n = 20"]).to_string(index=False))"""),
         md(r"""
At n = 20 HC0 undercovers noticeably; each correction improves matters, and HC3 - which inflates each squared
residual by (1 − h)⁻² - is closest to nominal. This is why HC3 is the default recommendation for small
samples (MacKinnon and White 1985; Long and Ervin 2000).
""")],
        [code(r"""w = 1 / r["fitted"] ** 2; sw = np.sqrt(w)
rs = lm.fit(sw[:, None] * X, sw * y); fitted = X @ rs["coef"]
lib = lm.wls(X, y, w)
print(np.max(np.abs(rs["coef"] - lib["coef"])), np.max(np.abs(rs["se"] - lib["se"])), np.max(np.abs(fitted - lib["fitted"])))"""),
         md(r"""
Multiplying each row of X and y by √w turns weighted least squares into ordinary least squares on the
transformed problem; the coefficients and their standard errors come out directly, and the fitted values
are X b on the original scale.
""")],
    ]


@solutions("06_correlated_errors_and_time_series_regression", imports=["from engregress import linear as lm, diagnostics as dg, errors as er, datasets, models"])
def _():
    return [
        [code(r"""en = pd.read_csv(datasets.path("energy.csv"), comment="#").dropna(); rt = en.energy_kWh / en.energy_kWh.rolling(31, center=True, min_periods=10).median(); en = en[rt < 1.5].reset_index(drop=True)
lag = en.energy_kWh.shift(1); ok = lag.notna() & (en.day.diff() == 1)
d = en[ok]; lagv = lag[ok].to_numpy()
X0 = lm.design(np.maximum(15 - d.temp_C, 0), np.maximum(d.temp_C - 22, 0), d.weekday, d.holiday); X1 = np.column_stack([X0, lagv]); y = d.energy_kWh.to_numpy()
r0, r1 = lm.fit(X0, y), lm.fit(X1, y)
print(f"heating slope: without lag {r0['coef'][1]:.2f}, with lag {r1['coef'][1]:.2f} (lag coefficient {r1['coef'][-1]:.3f}); DW {dg.durbin_watson(r0['resid']):.2f} -> {dg.durbin_watson(r1['resid']):.2f}")
print(f"long-run heating effect implied by the lagged model: {r1['coef'][1] / (1 - r1['coef'][-1]):.2f} kWh per degree-day")"""),
         md(r"""
Adding yesterday's use absorbs the autocorrelation (DW returns to 2) but changes what the coefficients mean:
the temperature coefficient is now a *short-run* effect, and the long-run effect is that coefficient divided
by (1 − lag coefficient), which recovers the Cochrane-Orcutt value. The lagged model is legitimate for
forecasting tomorrow; for the question "how much energy does a degree-day cost?" the error model is cleaner.
""")],
        [code(r"""rows = []
for n in (50, 500):
    c_ols = c_hac = c_co = 0
    for k in range(500):
        d = models.autocorrelated(n, R(k), rho=0.8); X = lm.design(d["x"]); r = lm.fit(X, d["y"]); h = er.hac(r); co = er.cochrane_orcutt(X, d["y"])
        c_ols += r["ci"][1, 0] <= 0.5 <= r["ci"][1, 1]; c_hac += h["ci"][1, 0] <= 0.5 <= h["ci"][1, 1]; c_co += co["ci"][1, 0] <= 0.5 <= co["ci"][1, 1]
    rows.append((n, c_ols / 500, c_hac / 500, c_co / 500))
print(pd.DataFrame(rows, columns=["n", "OLS", "HAC", "Cochrane-Orcutt"]).to_string(index=False))"""),
         md(r"""
With ρ = 0.8 the OLS interval covers about half the time at both sample sizes. HAC improves with n (its
bandwidth grows slowly, and at n = 50 it still undercovers badly); Cochrane-Orcutt, which uses the correct
error model, is best at both n, though still below nominal at n = 50 because ρ estimated from residuals is
biased downwards. Knowing the error structure beats merely being robust to it; neither fix is free at small n.
""")],
        [code(r"""en2 = pd.read_csv(datasets.path("energy.csv"), comment="#").dropna(); rt = en2.energy_kWh / en2.energy_kWh.rolling(31, center=True, min_periods=10).median(); en2 = en2[rt < 1.5]
X = lm.design(np.maximum(15 - en2.temp_C, 0), np.maximum(en2.temp_C - 22, 0), en2.weekday, en2.holiday); y = en2.energy_kWh.to_numpy(); r = lm.fit(X, y)
L = 6; U = X * r["resid"][:, None]; S = U.T @ U
for lag in range(1, L + 1):
    G = U[lag:].T @ U[:-lag]; S += (1 - lag / (L + 1)) * (G + G.T)
B = np.linalg.inv(X.T @ X); V = B @ S @ B
print(np.sqrt(np.diag(V)).round(4), er.hac(r, L)["se"].round(4))"""),
         md(r"""
The HAC meat is the sum of the outer products of the score vectors x_t e_t at all lags up to L, each
autocovariance weighted by the Bartlett kernel 1 − l/(L + 1) so that the result stays positive definite.
""")],
    ]


@solutions("07_multicollinearity", imports=["from engregress import linear as lm, diagnostics as dg, models"])
def _():
    return [
        [code(r"""x = np.linspace(1, 5, 60)
raw = lm.design(x, x**2, x**3); xc = x - x.mean(); cen = lm.design(xc, xc**2, xc**3)
print("VIF raw:", dg.vif(raw)[1:].round(0).tolist(), " centred:", dg.vif(cen)[1:].round(1).tolist())
hd = models.hald(); Xh = lm.add_constant(hd["X"]); Xhc = lm.add_constant(hd["X"] - hd["X"].mean(0))
print("Hald VIF raw:", dg.vif(Xh)[1:].round(0).tolist(), " centred:", dg.vif(Xhc)[1:].round(0).tolist())"""),
         md(r"""
Powers of a positive x are nearly proportional (x² ≈ a + b x over a short range); centring removes the
proportionality and the VIFs fall from the hundreds to single digits. The Hald collinearity is a genuine
near-linear relation among the ingredients (they sum to a constant), which centring cannot remove: VIF is
invariant to centring when the dependency itself is not an artefact of the origin.
""")],
        [code(r"""hd = models.hald(); Xh = lm.add_constant(hd["X"]); y = hd["y"]
r4 = lm.fit(Xh, y); r2 = lm.fit(Xh[:, :3], y)
p4, p2 = lm.predict(r4, Xh), lm.predict(r2, Xh[:, :3])
print(f"at the data: mean se of prediction, 4-variable {p4['se_mean'].mean():.3f}, 2-variable {p2['se_mean'].mean():.3f}; max |difference in predictions| {np.max(np.abs(p4['mean'] - p2['mean'])):.2f}")
new = np.array([[1, 20, 70, 20, 0.0]]); q4, q2 = lm.predict(r4, new), lm.predict(r2, new[:, :3])
print(f"outside (x1=20, x2=70, x3=20, x4=0, sum 110): 4-variable {q4['mean'][0]:.1f} +- {q4['se_mean'][0]:.1f}; 2-variable {q2['mean'][0]:.1f} +- {q2['se_mean'][0]:.1f}")"""),
         md(r"""
Inside the data the two models predict almost identically and about equally precisely. At a point that
breaks the mixture constraint (ingredients summing to 110 %), the four-variable model's prediction has an
enormous standard error because it must use the ill-determined direction; the two-variable model gives a
confident number that is simply an extrapolation. Neither should be trusted there.
""")],
        [code(r"""def kappa(X):
    Xs = X / np.linalg.norm(X, axis=0); s = np.linalg.svd(Xs, compute_uv=False); return s[0] / s[-1]
hd = models.hald(); lg = models.longley()
for nm, X in (("Hald", lm.add_constant(hd["X"])), ("Longley", lm.add_constant(lg["X"]))):
    print(f"{nm}: by hand {kappa(X):.4f}, library {dg.condition_number(X)['kappa']:.4f}")"""),
         md(r"""
Normalising the columns to unit length before the SVD removes the effect of units; the ratio of the largest
to the smallest singular value is then Belsley's condition index, with 30 as the conventional alarm level.
""")],
    ]


@solutions("08_transformations_polynomials_and_splines", imports=["from engregress import linear as lm, transforms as tr, selection as sel, datasets"])
def _():
    return [
        [code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates(); clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = np.log(clean.strength_MPa.to_numpy()); age = clean.age_days.to_numpy().astype(float); wcc = clean.water_cement.to_numpy() - 0.5
other = np.column_stack([wcc, clean.superplasticizer, clean.cement_kg_m3 - 360, clean.aggregate_mm == 20])
X_log = lm.design(np.log(age), other); X_ns = lm.design(tr.natural_spline(age, [7, 28, 56], boundary=(3, 90)), other)
print(f"LOOCV RMSE: log(age) {sel.loocv(X_log, y)['rmse']:.4f} ({X_log.shape[1]} params); natural spline {sel.loocv(X_ns, y)['rmse']:.4f} ({X_ns.shape[1]} params)")
aa = np.linspace(1, 150, 300); rl, rn = lm.fit(X_log, y), lm.fit(X_ns, y)
fig, ax = plt.subplots(figsize=(6.5, 3.5)); ax.plot(aa, rl["coef"][0] + rl["coef"][1] * np.log(aa), label="log(age)")
ax.plot(aa, rn["coef"][0] + tr.natural_spline(aa, [7, 28, 56], boundary=(3, 90)) @ rn["coef"][1:5], label="natural spline"); ax.axvspan(3, 90, alpha=0.1); ax.set_xlabel("age (days)"); ax.set_ylabel("log strength at the mean mix"); ax.legend(); plt.show()"""),
         md(r"""
Within the data the spline fits a little better by LOOCV (the generator's age effect is not exactly linear
in log age on the log-strength scale). Outside the data, the spline extrapolates linearly in age - a
straight line past 90 days that keeps rising - while log(age) flattens, which is what curing does. A spline
chosen for fit must be checked for sense beyond the knots.
""")],
        [code(r"""x = np.sort(R(0).uniform(0, 1, 200)); knots = [0.25, 0.5, 0.75]
TP = tr.truncated_power(x, knots, 3); B = tr.bspline(x, knots, 3, boundary=(0, 1))
resid_tp_on_b = max(lm.fit(B, TP[:, j])["rss"] for j in range(TP.shape[1]))
resid_b_on_tp = max(lm.fit(lm.add_constant(TP), B[:, j])["rss"] for j in range(B.shape[1]))
print(f"truncated powers regressed on the B-splines: max RSS {resid_tp_on_b:.2e};  B-splines on [1, truncated powers]: {resid_b_on_tp:.2e}")
print(f"dimensions: truncated power {TP.shape[1]} (+1 for the constant), B-spline {B.shape[1]}; condition numbers {np.linalg.cond(lm.add_constant(TP)):.1e} vs {np.linalg.cond(B):.1e}")"""),
         md(r"""
Each basis can be written exactly as a linear combination of the other: they span the same space of cubic
splines with these knots. They differ numerically: the truncated-power columns are nearly collinear
(condition number in the thousands or worse), the B-spline columns are local and well conditioned, which is
why software uses B-splines even though truncated powers are easier to write down.
""")],
        [code(r"""def bspline_mine(x, knots, degree=3, lo=0.0, hi=1.0):
    t = np.r_[[lo] * (degree + 1), knots, [hi] * (degree + 1)]; m = len(t) - degree - 1
    B = np.array([[(t[i] <= xi < t[i + 1]) or (xi == hi and t[i] < hi <= t[i + 1] and i == np.flatnonzero(t[:-1] < hi)[-1]) for i in range(len(t) - 1)] for xi in x], float)
    for d in range(1, degree + 1):
        Bn = np.zeros((len(x), len(t) - d - 1))
        for i in range(len(t) - d - 1):
            a = (x - t[i]) / (t[i + d] - t[i]) * B[:, i] if t[i + d] > t[i] else 0
            b = (t[i + d + 1] - x) / (t[i + d + 1] - t[i + 1]) * B[:, i + 1] if t[i + d + 1] > t[i + 1] else 0
            Bn[:, i] = a + b
        B = Bn
    return B[:, :m]
x = np.linspace(0, 1, 101); print(np.max(np.abs(bspline_mine(x, [0.2, 0.4, 0.6, 0.8]) - tr.bspline(x, [0.2, 0.4, 0.6, 0.8], 3, boundary=(0, 1)))))"""),
         md(r"""
The Cox-de Boor recursion builds degree-d splines from degree-(d − 1) ones by convex combinations; the
only care needed is at the right boundary, where the half-open intervals would otherwise leave x = 1 in no
basis function.
""")],
    ]


@solutions("09_model_selection_and_cross_validation", imports=["from engregress import linear as lm, selection as sel, datasets"])
def _():
    return [
        [code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates(); clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = clean.strength_MPa.to_numpy(); la = np.log(clean.age_days.to_numpy()); la = la - la.mean(); wcc = clean.water_cement.to_numpy() - 0.5
cand = {"log age": la, "w/c": wcc, "SP": clean.superplasticizer.to_numpy(float), "cement": clean.cement_kg_m3.to_numpy() - 360, "20 mm": (clean.aggregate_mm == 20).to_numpy(float), "log age x w/c": la * wcc, "w/c^2": wcc**2, "log age^2": la**2, "noise1": R(1).normal(size=len(y)), "noise2": R(2).normal(size=len(y))}
X = lm.design(*cand.values()); names = ["const"] + list(cand)
for crit in ("cp", "adj_r2", "aic", "bic"):
    b = sel.best_subset(X, y, crit)["best"]; print(f"{crit:>6}: {[names[j] for j in b['columns'][1:]]}")
print("\npenalty per extra parameter: AIC 2, Cp 2 (in sigma^2 units), BIC", round(float(np.log(len(y))), 2), "; adjusted R2 keeps a term whenever its |t| > 1")"""),
         md(r"""
Adjusted R² has the weakest penalty (any term with |t| > 1 raises it) and keeps the most noise; Cp and AIC
share a penalty of 2 and often keep one noise term; BIC's log(n) ≈ 6 keeps none here. The ranking of
strictness - adjusted R², AIC/Cp, BIC - follows directly from the penalties.
""")],
        [code(r"""cols = sel.best_subset(X, y, "bic")["best"]["columns"]
cvs = [sel.cross_validate(X[:, cols], y, 10, R(100 + k)) for k in range(5)]
print("10-fold CV RMSE for five fold assignments:", [round(c["rmse"], 4) for c in cvs], " their SD:", round(float(np.std([c["rmse"] for c in cvs], ddof=1)), 4))
print("one-SE margin from a single run: se of the fold MSE", round(float(cvs[0]["se"]), 4), " i.e. about", round(float(cvs[0]["se"] / (2 * cvs[0]["rmse"])), 4), "in RMSE units")"""),
         md(r"""
The CV estimate varies from one random fold assignment to another by a few hundredths of an MPa - less
than the one-SE margin computed within a single run, which is why the one-SE rule is a reasonable
safeguard. Repeating CV over several fold assignments and averaging is cheap insurance when the choice is
close.
""")],
        [code(r"""def kfold_mine(X, y, k, rng):
    n = len(y); perm = rng.permutation(n); folds = [perm[i::k] for i in range(k)]; err = np.empty(n)
    for test in folds:
        train = np.setdiff1d(np.arange(n), test); b = lm.fit(X[train], y[train])["coef"]; err[test] = y[test] - X[test] @ b
    return np.sqrt(np.mean(err**2)), folds
rmse, folds = kfold_mine(X[:, cols], y, 10, R(7))
print(rmse, sel.cross_validate(X[:, cols], y, folds=folds)["rmse"])"""),
         md(r"""
With the same folds the two implementations agree exactly; the only randomness in k-fold CV is the fold
assignment.
""")],
    ]


@solutions("10_ridge_lasso_and_elastic_net", imports=["from engregress import linear as lm, regularized as rg, selection as sel, multivariate as mv, datasets"])
def _():
    return [
        [code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates(); clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = clean.strength_MPa.to_numpy(); la = np.log(clean.age_days.to_numpy()); la = la - la.mean(); wcc = clean.water_cement.to_numpy() - 0.5
cand = {"log age": la, "w/c": wcc, "SP": clean.superplasticizer.to_numpy(float), "cement": clean.cement_kg_m3.to_numpy() - 360, "20 mm": (clean.aggregate_mm == 20).to_numpy(float), "age x w/c": la * wcc, "w/c^2": wcc**2, "age^2": la**2}
X = np.column_stack(list(cand.values())); names = list(cand)
for std in (True, False):
    pth = rg.path(X, y, n_lams=60, standardize=std); order = []
    for c in pth["coefs"][:, 1:]:
        for j in np.flatnonzero(c != 0):
            if names[j] not in order: order.append(names[j])
    print(f"standardize={std}: entry order {order}")"""),
         md(r"""
Without standardisation the penalty λ|b_j| is applied to coefficients in different units: "cement" (kg/m³,
coefficient ~0.02) is penalised almost nothing and enters first, while w/c (coefficient ~ −40 per unit)
is penalised hardest and enters late, whatever its importance. Standardising puts every predictor on the
same footing, and the entry order then reflects explanatory power.
""")],
        [code(r"""sp = pd.read_csv(datasets.path("spectra.csv"), comment="#"); A = sp.filter(like="a1").to_numpy(); ok = A.max(axis=1) < 0.9 - 1e-9; A, cA = A[ok], sp.conc_A.to_numpy()[ok]
rows = {"ridge": [], "lasso": [], "PLS (3)": []}
for k in range(10):
    tr_, te_ = sel.train_test_split(len(cA), 0.3, R(k))
    rr = rg.ridge_gcv(A[tr_], cA[tr_])["fit"]; rows["ridge"].append(np.sqrt(np.mean((cA[te_] - lm.add_constant(A[te_]) @ rr["coef"]) ** 2)))
    lams = rg.path(A[tr_], cA[tr_], n_lams=30)["lams"]; ll = rg.lasso(A[tr_], cA[tr_], rg.cv_penalty(A[tr_], cA[tr_], lams, k=5, rng=R(k))["lam_min"]); rows["lasso"].append(np.sqrt(np.mean((cA[te_] - lm.add_constant(A[te_]) @ ll["coef"]) ** 2)))
    pl = mv.pls(A[tr_], cA[tr_], 3); rows["PLS (3)"].append(np.sqrt(np.mean((cA[te_] - mv.pls_predict(pl, A[te_])) ** 2)))
print(pd.DataFrame({k: [np.mean(v), np.std(v, ddof=1)] for k, v in rows.items()}, index=["mean test RMSE", "SD over splits"]).round(4).to_string())"""),
         md(r"""
Over ten splits the three methods are within one standard deviation of each other: all predict to a few
hundredths of a g/L, the noise level of the spectra. Differences between methods are smaller than the
split-to-split variation, so a single train/test split could rank them in any order - a reason to repeat
splits (or use CV) before claiming one method is better.
""")],
        [code(r"""Xs = (X - X.mean(0)) / X.std(0); yc = y - y.mean()
U, s, Vt = np.linalg.svd(Xs, full_matrices=False); lam = 5.0
b = Vt.T @ (s / (s**2 + lam) * (U.T @ yc)); df = np.sum(s**2 / (s**2 + lam))
lib = rg.ridge(X, y, lam)
print(np.max(np.abs(b - lib["coef_std"])), abs(df - lib["df"]))"""),
         md(r"""
In the SVD basis ridge shrinks each component by d²/(d² + λ): directions with small singular values - the
ill-determined ones - are shrunk most, and the effective degrees of freedom are the sum of those factors.
""")],
    ]


@solutions("11_robust_and_quantile_regression", imports=["from engregress import linear as lm, robust as rb, diagnostics as dg, resampling as rs, datasets"])
def _():
    return [
        [code(r"""g = R(0); x = g.uniform(0, 10, 60); y = 1 + 2 * x + g.normal(size=60)
x2 = np.r_[x, 30, 30.5, 31]; y2 = np.r_[y, 1 + 2 * 30 - 35, 1 + 2 * 30.5 - 35, 1 + 2 * 31 - 35]; X2 = lm.design(x2)
rows = [("OLS", lm.fit(X2, y2)["coef"][1]), ("Huber", rb.m_estimate(X2, y2, "huber")["coef"][1]), ("Tukey", rb.m_estimate(X2, y2, "tukey")["coef"][1]), ("Theil-Sen", rb.theil_sen(x2, y2)["slope"])]
print(pd.DataFrame(rows, columns=["estimator", "slope (truth 2)"]).to_string(index=False))
h = lm.fit(X2, y2)["hat"]; flag = h > 2 * 2 / len(y2); print("flagged by leverage:", np.flatnonzero(flag).tolist(), " slope without them:", round(float(lm.fit(X2[~flag], y2[~flag])["coef"][1]), 3))"""),
         md(r"""
Three points far out in x drag OLS and Huber: M-estimators weight by the *residual*, and leverage points
make their own residuals small by bending the line towards themselves. The biweight recovers here only
because it starts from the Huber fit, under which the three points already have enormous residuals; move
them closer to the line's extension and it follows them too. The hat matrix finds them regardless; after
removal the slope is back at 2. Robust regression protects against bad y, not against bad x.
""")],
        [code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates(); clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = clean.strength_MPa.to_numpy(); X = lm.design(np.log(clean.age_days), clean.water_cement - 0.5)
rows = [(tau, *rb.quantile(X, y, tau)["coef"]) for tau in (0.1, 0.25, 0.5, 0.75, 0.9)]
print(pd.DataFrame(rows, columns=["tau", "intercept", "log age", "w/c"]).round(2).to_string(index=False))
print("OLS:", lm.fit(X, y)["coef"].round(2).tolist())"""),
         md(r"""
The w/c effect is largest in magnitude at the upper quantiles (−42 at τ = 0.9 against −36 at τ = 0.1):
the spread of strength at a given mix grows with the mean (the constant-CV scatter), so a change in w/c
moves the strong tail more than the weak tail, though the estimates at the extreme quantiles are noisy. A specification writer cares about the lower quantile - the strength that 90 % of
specimens exceed - and the τ = 0.1 line is a direct model of it.
""")],
        [code(r"""def theil_sen_mine(x, y):
    i, j = np.triu_indices(len(x), 1); dx = x[j] - x[i]; ok = dx != 0            # resampled data repeat x values
    b1 = np.median((y[j] - y[i])[ok] / dx[ok]); return b1, np.median(y - b1 * x)
xs, ys = np.array(x2), np.array(y2); print("mine:", theil_sen_mine(xs, ys), " library:", rb.theil_sen(xs, ys))
b = rs.bootstrap(xs[:, None], ys, 500, R(3), "pairs", statistic=lambda A_, b_: np.array([theil_sen_mine(A_[:, 0], b_)[0]])); print("bootstrap se of the Theil-Sen slope:", b["se"].round(4))"""),
         md(r"""
All n(n − 1)/2 pairwise slopes are computed at once with the triangular index arrays; the median of them is
the estimator, and the pairs bootstrap gives its standard error without a formula.
""")],
    ]


@solutions("12_bootstrap_and_resampling_inference", imports=["from engregress import linear as lm, resampling as rs, errors as er, models, datasets"])
def _():
    return [
        [code(r"""cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates(); clean = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
y = clean.strength_MPa.to_numpy(); la = np.log(clean.age_days.to_numpy()); la = la - la.mean(); wcc = clean.water_cement.to_numpy() - 0.5
X0 = lm.design(la, wcc, clean.superplasticizer, clean.cement_kg_m3 - 360, clean.aggregate_mm == 20); X1 = np.column_stack([X0, la * wcc])
b = rs.bootstrap(X1, y, 1000, R(0), "pairs", statistic=lambda A_, b_: np.array([lm.fit(A_, b_)["r2"], lm.fit(A_, b_)["r2"] - lm.fit(A_[:, :6], b_)["r2"]]))
ci = rs.percentile_ci(b["coef"]); print(f"R2 of the interaction model: {b['estimate'][0]:.4f}, 95 % ({ci[0, 0]:.4f}, {ci[0, 1]:.4f});  gain from the interaction: {b['estimate'][1]:.4f}, 95 % ({ci[1, 0]:.4f}, {ci[1, 1]:.4f})")"""),
         md(r"""
R² has no simple standard error, but bootstrapping the whole fit gives its interval directly, and the
*difference* in R² between nested models - a quantity with no classical interval at all - is bootstrapped
the same way. Its interval excludes zero by a wide margin, agreeing with the nested F test.
""")],
        [code(r"""cov_p = cov_b = 0
for k in range(200):
    g = R(k); x = g.normal(size=15); y_ = 1 + x + g.normal(size=15) * 2; X = lm.design(x)
    stat = lambda A_, b_: np.array([lm.fit(A_, b_)["sigma"]])
    bt = rs.bootstrap(X, y_, 400, R(1000 + k), "pairs", statistic=stat); jk = rs.jackknife(X, y_, statistic=stat)
    pc = rs.percentile_ci(bt["coef"])[0]; bc = rs.bca_ci(bt["coef"], bt["estimate"], jk)[0]
    cov_p += pc[0] <= 2 <= pc[1]; cov_b += bc[0] <= 2 <= bc[1]
print(f"coverage of 95 % intervals for sigma (n = 15): percentile {cov_p / 200:.3f}, BCa {cov_b / 200:.3f}")"""),
         md(r"""
The residual SD is biased downwards in small samples and its bootstrap distribution is skewed; both
intervals undercover badly at n = 15 (about 0.80 against 0.95), BCa only slightly less. The bootstrap of a
scale statistic needs more data than this, and where an exact interval exists - the chi-square interval for
a normal variance - it should be used instead.
""")],
        [code(r"""rows = []
for k in range(100):
    d = models.heteroscedastic(60, R(k)); X = lm.design(d["x"]); r = lm.fit(X, d["y"]); e = r["resid"] / np.sqrt(1 - r["hat"]); slopes = []
    for b_ in range(200):
        v = R(5000 + k * 200 + b_).choice([-1.0, 1.0], 60); slopes.append(lm.fit(X, r["fitted"] + e * v)["coef"][1])
    rows.append((np.std(slopes, ddof=1), er.hc(r, "HC3")["se"][1]))
rows = np.array(rows); print(f"mean wild-bootstrap se {rows[:, 0].mean():.4f}, mean HC3 se {rows[:, 1].mean():.4f}, correlation across datasets {np.corrcoef(rows.T)[0, 1]:.3f}")"""),
         md(r"""
The wild bootstrap keeps each observation's own residual (times a random sign), so it reproduces the
heteroscedasticity exactly where it is; its slope standard error tracks HC3 dataset by dataset.
""")],
    ]


@solutions("13_logistic_regression", imports=["from engregress import glm, linear as lm, datasets"])
def _():
    return [
        [code(r"""dfc = pd.read_csv(datasets.path("defects.csv"), comment="#"); Dop, ops = lm.dummies(dfc.operator)
X = lm.design(dfc.temp_C - 200, dfc.speed - 60, Dop, dfc.night); y = dfc.fail.to_numpy(float)
rl, rp = glm.fit(X, y, "binomial"), glm.fit(X, y, "binomial", "probit")
d = rl["fitted"] - rp["fitted"]; j = np.argsort(-np.abs(d))[:3]
print(f"max |difference in fitted probabilities| {np.abs(d).max():.4f} at fitted p = {rl['fitted'][j].round(3).tolist()}; coefficient ratio logit/probit: {(rl['coef'][1:] / rp['coef'][1:]).round(2).tolist()}")"""),
         md(r"""
The logit and probit curves have different tails but nearly the same shape in the middle; fitted
probabilities differ by at most a few hundredths, most in the tails near 0.1 and 0.9. Logit coefficients
are about 1.6-1.8 times the probit ones (the ratio of the two distributions' scales), so neither is "the"
effect size - odds ratios belong to the logit.
""")],
        [code(r"""p = rl["fitted"]; rows = []
for thr in np.linspace(0.05, 0.6, 12):
    c = glm.confusion(y, p, thr); cost = 10 * c["fn"] + 1 * c["fp"]; rows.append((thr, c["sensitivity"], c["specificity"], cost))
best = min(rows, key=lambda t: t[3]); print(pd.DataFrame(rows, columns=["threshold", "sensitivity", "specificity", "expected cost"]).round(3).to_string(index=False))
print(f"\nminimum cost at threshold {best[0]:.2f}: sensitivity {best[1]:.2f}, specificity {best[2]:.2f}  (theory: threshold = cost_fp / (cost_fp + cost_fn) = {1 / 11:.3f})")"""),
         md(r"""
When a missed failure costs ten times an unnecessary inspection, the cost-minimising threshold is about
1/11 ≈ 0.09: inspect any shift with more than a 9 % predicted chance of failing. Sensitivity rises to nearly
one at the price of many inspections. The 0.5 threshold is only right when the two errors cost the same.
""")],
        [code(r"""pos, neg = p[y == 1], p[y == 0]; conc = 0.0
for a in pos:
    conc += np.sum(a > neg) + 0.5 * np.sum(a == neg)
print(f"AUC by concordant pairs {conc / (len(pos) * len(neg)):.6f}; library {glm.roc(y, p)['auc']:.6f}")"""),
         md(r"""
The AUC is the fraction of (failing, passing) pairs in which the failing shift has the higher predicted
probability; the rank formula in the library computes the same number in O(n log n).
""")],
    ]


@solutions("14_count_regression_poisson_and_negative_binomial", imports=["from engregress import glm, linear as lm, datasets"])
def _():
    return [
        [code(r"""dfc = pd.read_csv(datasets.path("defects.csv"), comment="#"); Dop, ops = lm.dummies(dfc.operator)
X = lm.design(dfc.temp_C - 200, dfc.speed - 60, Dop, dfc.night); y = dfc.defects.to_numpy(float); lu = np.log(dfc.units.to_numpy(float))
r_free = glm.fit(np.column_stack([X, lu]), y, "negbin")
j = -1; print(f"coefficient of log(units) when free: {r_free['coef'][j]:.3f} +- {r_free['se'][j]:.3f}; Wald z for = 1: {(r_free['coef'][j] - 1) / r_free['se'][j]:.2f}")
r_off = glm.fit(X, y, "negbin", offset=lu); print(f"LR test of the offset (coefficient fixed at 1) against free: {2 * (r_free['loglik'] - r_off['loglik']):.2f} on 1 df")"""),
         md(r"""
The free coefficient of log(units) is close to 1 and the restriction is not rejected: defects are
proportional to production, which is what the offset assumes. Using the offset saves a parameter and keeps
the rate interpretation; had the coefficient differed from 1, that would itself be a finding (defects per
unit changing with batch size).
""")],
        [code(r"""g = R(0); n = 400; x = g.normal(size=n); X2 = lm.design(x); mu = np.exp(0.7 + 0.3 * x)
for nm, yy in (("Poisson(mu)", g.poisson(mu).astype(float)), ("NB(theta = 1)", g.negative_binomial(1.0, 1.0 / (1.0 + mu)).astype(float))):
    rp, rnb = glm.fit(X2, yy, "poisson"), glm.fit(X2, yy, "negbin")
    print(f"{nm:<14}: Poisson dispersion {rp['dispersion']:.2f}; NB theta {rnb['theta']:.1f}; LR {2 * (rnb['loglik'] - rp['loglik']):.2f}")"""),
         md(r"""
On Poisson data the NB estimate of θ runs to a large value (the Poisson limit) and the LR statistic is
near zero; on NB(1) data θ is estimated near 1 and the LR is enormous. The test's null is on the boundary
(θ = ∞ ⇔ 1/θ = 0), so its p-value is half the chi-square(1) tail.
""")],
        [code(r"""rp = glm.fit(X, y, "poisson", offset=lu); mu = rp["fitted"]
phi = np.sum((y - mu) ** 2 / mu) / rp["df_resid"]; se_q = rp["se"] * np.sqrt(phi)
print(f"dispersion by hand {phi:.4f} vs library {glm.dispersion_test(rp)['dispersion']:.4f}; quasi se match: {np.allclose(se_q, glm.dispersion_test(rp)['quasi_se'])}")"""),
         md(r"""
Quasi-likelihood keeps the Poisson estimating equations (so the coefficients are unchanged) and multiplies
the covariance by the Pearson dispersion: standard errors grow by √φ.
""")],
    ]


@solutions("15_nonlinear_regression", imports=["from engregress import nonlinear as nl, linear as lm, datasets, special as sf"])
def _():
    return [
        [code(r"""ez = pd.read_csv(datasets.path("enzyme.csv"), comment="#"); e25 = ez[ez.temp_C == 25]; z = e25.rate.to_numpy()
r25 = nl.fit(nl.michaelis_menten, e25.substrate_mM.to_numpy(), z, [1.5, 0.4]); keep = np.abs(r25["resid"]) / r25["sigma"] < 3.5
ez = pd.concat([e25[keep], ez[ez.temp_C == 37]]); s, v, T = ez.substrate_mM.to_numpy(), ez.rate.to_numpy(), ez.temp_C.to_numpy()
x = np.column_stack([s, T == 37])
shared = lambda b, x_: np.where(x_[:, 1] > 0, b[1], b[0]) * x_[:, 0] / (b[2] + x_[:, 0])
separate = lambda b, x_: np.where(x_[:, 1] > 0, b[1], b[0]) * x_[:, 0] / (np.where(x_[:, 1] > 0, b[3], b[2]) + x_[:, 0])
r3 = nl.fit(shared, x, v, [1.8, 3.0, 0.5], names=["Vmax25", "Vmax37", "Km"]); r4 = nl.fit(separate, x, v, [1.8, 3.0, 0.5, 0.6], names=["Vmax25", "Vmax37", "Km25", "Km37"])
F = ((r3["rss"] - r4["rss"]) / 1) / (r4["rss"] / r4["df_resid"])
print(f"shared Km = {r3['coef'][2]:.3f}; separate Km = {r4['coef'][2]:.3f}, {r4['coef'][3]:.3f}; F = {F:.2f}, p = {sf.f_sf(F, 1, r4['df_resid']):.3f}")"""),
         md(r"""
The extra-sum-of-squares F test applies to nested nonlinear models approximately. Here the two Km values
(generator: 0.45 and 0.60) differ enough for the test to lean towards separate values, though with 47
observations and multiplicative noise the evidence is not overwhelming; a shared Km would be a defensible
simplification only if the chemistry demanded it.
""")],
        [code(r"""g = R(1); t_full = np.linspace(0, 20, 30); t_early = np.linspace(0, 8, 30)
for nm, t in (("plateau reached", t_full), ("plateau not reached", t_early)):
    y_ = nl.logistic_growth([10.0, 0.6, 7.0], t) * (1 + 0.03 * g.normal(size=30))
    r = nl.fit(nl.logistic_growth, t, y_, [8, 0.5, 6], names=["K", "r", "t0"]); pc = nl.profile_ci(r, 0, span=6)
    print(f"{nm}: K = {r['coef'][0]:.2f}, Wald ({r['ci'][0, 0]:.2f}, {r['ci'][0, 1]:.2f}), profile ({pc['ci'][0]:.2f}, {pc['ci'][1]:.2f})")"""),
         md(r"""
With data past the plateau the asymptote K is well determined and the two intervals agree. With data only
to just past the inflection, K is partly extrapolated: the estimate is biased low, the Wald interval is
symmetric about it, and the profile interval shifts upwards - the data constrain the asymptote better from
below than from above. Stop the data earlier still and the profile interval runs off the grid while the Wald
interval stays deceptively finite.
""")],
        [code(r"""def jac(f, b, x, eps=1e-7):
    J = np.empty((len(x), len(b)))
    for j in range(len(b)):
        h = eps * max(1, abs(b[j])); bp, bm = b.copy(), b.copy(); bp[j] += h; bm[j] -= h; J[:, j] = (f(bp, x) - f(bm, x)) / (2 * h)
    return J
def lm_fit(f, x, y, b0, max_iter=100):
    b = np.array(b0, float); r = y - f(b, x); rss = r @ r; mu = 1e-3
    for _ in range(max_iter):
        J = jac(f, b, x); A = J.T @ J; g_ = J.T @ r
        while True:
            d = np.linalg.solve(A + mu * np.diag(np.diag(A)), g_); r_new = y - f(b + d, x); rss_new = r_new @ r_new
            if rss_new < rss: b, r, rss, mu = b + d, r_new, rss_new, mu / 3; break
            mu *= 4
        if np.max(np.abs(d)) < 1e-10 * (1 + np.max(np.abs(b))): break
    return b
s25, v25 = e25[keep].substrate_mM.to_numpy(), e25[keep].rate.to_numpy()
print(lm_fit(nl.michaelis_menten, s25, v25, [1, 1]), nl.fit(nl.michaelis_menten, s25, v25, [1, 1])["coef"])"""),
         md(r"""
Levenberg-Marquardt is Gauss-Newton with a damping term that grows when a step fails and shrinks when it
succeeds, interpolating between gradient descent (far from the solution) and Gauss-Newton (near it).
""")],
    ]


@solutions("16_mixed_models", imports=["from engregress import mixed as mm, linear as lm, nonlinear as nl, datasets"])
def _():
    return [
        [code(r"""bt = pd.read_csv(datasets.path("batches.csv"), comment="#"); X = lm.design(bt.loading, bt.loading**2); y = bt["yield"].to_numpy(); grp = bt.batch.to_numpy()
rs_ = mm.fit(X, y, grp, Z=lm.design(bt.loading)); go = mm.group_ols(lm.design(bt.loading), y, grp)
pred_slope = rs_["coef"][1] + rs_["blups"][:, 1]
fig, ax = plt.subplots(figsize=(5, 4)); ax.scatter(go["coef"][:, 1], pred_slope, c=go["sizes"]); lim = [go["coef"][:, 1].min(), go["coef"][:, 1].max()]; ax.plot(lim, lim, "k:"); ax.set_xlabel("per-batch OLS slope (linear)"); ax.set_ylabel("fixed slope + slope BLUP"); plt.show()
print(f"SD of per-batch OLS slopes {np.nanstd(go['coef'][:, 1]):.3f}; SD of mixed-model batch slopes {pred_slope.std():.3f}; estimated random-slope SD {rs_['sd_slope']:.3f}")"""),
         md(r"""
The per-batch OLS slopes (fitted to 3-8 points each) scatter more than the BLUP-based slopes, which are
pulled towards the common slope in proportion to how little each batch's data constrain it. The two
smallest batches move most. (The OLS slopes here are linear fits; the mixed model has a shared quadratic
term, so the comparison is approximate.)
""")],
        [code(r"""zeros = 0; sds = []
for k in range(300):
    g = R(k); grp0 = np.repeat(np.arange(10), 5); x0 = g.uniform(0, 1, 50); y0 = 1 + x0 + g.normal(size=50)
    r = mm.fit(lm.design(x0), y0, grp0, reml=False); sds.append(r["sd_group"]); zeros += r["sd_group"] < 1e-3
print(f"true between-batch SD = 0: estimated SD is (numerically) zero in {zeros / 300:.0%} of datasets; median estimate {np.median(sds):.3f}")"""),
         md(r"""
When the true variance component is zero, about half of the ML estimates land on the boundary at zero
(the likelihood is maximised at the edge of the parameter space). That is why the likelihood-ratio
statistic is a 50:50 mixture of a point mass at 0 and a chi-square(1), and why the p-value is halved.
""")],
        [code(r"""def reml_profile(log_sd, X, y, groups):
    levels = np.unique(groups); n, p = X.shape; s2rel = np.exp(2 * log_sd); XtVX = np.zeros((p, p)); XtVy = np.zeros(p); ytVy = 0.0; logdet = 0.0
    for lv in levels:
        b = groups == lv; m = b.sum(); V = np.eye(m) + s2rel * np.ones((m, m)); L = np.linalg.cholesky(V)
        Xs, ys = np.linalg.solve(L, X[b]), np.linalg.solve(L, y[b]); XtVX += Xs.T @ Xs; XtVy += Xs.T @ ys; ytVy += ys @ ys; logdet += 2 * np.sum(np.log(np.diag(L)))
    beta = np.linalg.solve(XtVX, XtVy); rss = ytVy - XtVy @ beta; s2 = rss / (n - p)
    return logdet + (n - p) * np.log(s2) + (n - p) + np.linalg.slogdet(XtVX)[1], s2
opt = nl.nelder_mead(lambda th: reml_profile(th[0], X, y, grp)[0], [0.0], step=0.5)
val, s2 = reml_profile(opt["x"][0], X, y, grp); ri = mm.fit(X, y, grp)
print(f"by hand: sd_group {np.sqrt(np.exp(2 * opt['x'][0]) * s2):.4f}, sigma {np.sqrt(s2):.4f};  library: {ri['sd_group']:.4f}, {ri['sigma']:.4f}")"""),
         md(r"""
Profiling out the fixed effects and σ² leaves a one-parameter criterion in the ratio of the two variances;
each group contributes its own small Cholesky solve, so the cost is linear in the number of groups.
""")],
    ]


@solutions("17_nonparametric_regression", imports=["from engregress import nonparametric as npr, linear as lm, datasets, models"])
def _():
    return [
        [code(r"""en = pd.read_csv(datasets.path("energy.csv"), comment="#").dropna(); rt = en.energy_kWh / en.energy_kWh.rolling(31, center=True, min_periods=10).median(); en = en[rt < 1.5]
X = lm.design(np.maximum(15 - en.temp_C, 0), np.maximum(en.temp_C - 22, 0), en.weekday, en.holiday); r = lm.fit(X, en.energy_kWh.to_numpy()); day = en.day.to_numpy().astype(float)
fig, ax = plt.subplots(figsize=(9, 3.5)); ax.scatter(day, r["resid"], s=3, alpha=0.3)
sg = npr.smoothing_spline(day, r["resid"]); ax.plot(day, sg["fitted"], label=f"smoothing spline, GCV df {sg['df']:.0f}")
s2 = npr.smoothing_spline(day, r["resid"], df=12); ax.plot(day, s2["fitted"], label="smoothing spline, df 12")
ax.plot(day, npr.loess(day, r["resid"], span=0.15)["fitted"], label="LOESS span 0.15"); ax.axvline(500, color="k", ls=":"); ax.legend(); plt.show()"""),
         md(r"""
The residuals of the degree-day model drift: positive before day 500 and negative after, because the model
has one heating slope for both regimes. The smoothers show a step near day 500 - sharper with less
smoothing, blurred into a ramp with more. GCV, which treats the autocorrelated residuals as independent,
tends to under-smooth here; a smoother's df should be read with the error structure in mind.
""")],
        [code(r"""truth = lambda t: np.sin(2 * np.pi * t); rows = {"local linear (GCV h)": [[], []], "smoothing spline (GCV)": [[], []]}
hs = np.array([0.03, 0.05, 0.07, 0.1, 0.15])
for k in range(100):
    g = R(k); x = np.sort(g.uniform(0, 1, 100)); y = truth(x) + 0.3 * g.normal(size=100); edge = (x < 0.1) | (x > 0.9)
    h = hs[int(np.argmin([npr.kernel_smoother(x, y, bandwidth=h_, degree=1)["gcv"] for h_ in hs]))]; f1 = npr.kernel_smoother(x, y, bandwidth=h, degree=1)["fitted"]; f2 = npr.smoothing_spline(x, y)["fitted"]
    for nm, f in (("local linear (GCV h)", f1), ("smoothing spline (GCV)", f2)):
        rows[nm][0].append(np.mean((f[edge] - truth(x[edge])) ** 2)); rows[nm][1].append(np.mean((f[~edge] - truth(x[~edge])) ** 2))
print(pd.DataFrame({k: [np.mean(v[0]), np.mean(v[1])] for k, v in rows.items()}, index=["MSE at the boundaries", "MSE in the interior"]).round(4).to_string())"""),
         md(r"""
Both smoothers do similarly in the interior; at the boundaries the smoothing spline, whose natural boundary
condition forces linearity, tends to do slightly better than local linear regression with a global
bandwidth, which must use a lopsided window there. Neither suffers the gross boundary bias of the local
constant smoother.
""")],
        [code(r"""d = models.nonlinear_truth(60, R(2), sd=0.25); x, y = np.sort(d["x"]), d["y"][np.argsort(d["x"])]; n = len(x); h = np.diff(x); lam = 1e-4
Q = np.zeros((n, n - 2)); Rm = np.zeros((n - 2, n - 2))
for j in range(1, n - 1):
    Q[j - 1, j - 1], Q[j, j - 1], Q[j + 1, j - 1] = 1 / h[j - 1], -1 / h[j - 1] - 1 / h[j], 1 / h[j]
    Rm[j - 1, j - 1] = (h[j - 1] + h[j]) / 3
    if j < n - 2: Rm[j - 1, j] = Rm[j, j - 1] = h[j] / 6
gamma = np.linalg.solve(Rm + lam * Q.T @ Q, Q.T @ y); f = y - lam * Q @ gamma
print(np.max(np.abs(f - npr.smoothing_spline(x, y, lam=lam)["fitted"])))"""),
         md(r"""
Reinsch's form solves a banded (n − 2) × (n − 2) system for the second derivatives γ at the interior knots
and recovers the fitted values as y − λQγ; the library's dense version does the same algebra.
""")],
    ]


@solutions("18_chemometrics_pcr_and_pls", imports=["from engregress import multivariate as mv, linear as lm, selection as sel, datasets"])
def _():
    return [
        [code(r"""sp = pd.read_csv(datasets.path("spectra.csv"), comment="#"); A = sp.filter(like="a1").to_numpy(); wl = np.array([int(c[1:]) for c in sp.filter(like="a1").columns]); sat = A.max(axis=1) >= 0.9 - 1e-9
A_, cB = A[~sat], sp.conc_B.to_numpy()[~sat]; cvb = mv.cv_components(A_, cB, 8, rng=R(0)); print("RMSECV for B by components:", cvb["rmsecv"].round(4).tolist(), "best", cvb["best"])
plb = mv.pls(A_, cB, cvb["best"]); fig, ax = plt.subplots(figsize=(7, 3)); ax.plot(wl, plb["coef"]); ax.axvline(1420, ls=":", color="k"); ax.axvline(1600, ls=":", color="k"); ax.set_title("PLS coefficients for analyte B"); plt.show()"""),
         md(r"""
Analyte B also needs four components (two analytes and two baseline terms), and its coefficient vector
peaks at 1420 and 1600 nm - B's bands - with negative lobes at A's. The same latent variables describe both
analytes, as they must: the spectra have the same sources of variation whichever concentration is the target.
""")],
        [code(r"""cA = sp.conc_A.to_numpy(); tr_, te_ = sel.train_test_split(int((~sat).sum()), 0.3, R(1)); idx = np.flatnonzero(~sat)
clean_fit = mv.pls(A[idx[tr_]], cA[idx[tr_]], 4); full_fit = mv.pls(np.vstack([A[idx[tr_]], A[sat]]), np.r_[cA[idx[tr_]], cA[sat]], 4)
rm = lambda m: np.sqrt(np.mean((cA[idx[te_]] - mv.pls_predict(m, A[idx[te_]])) ** 2))
print(f"test RMSEP on clean spectra: trained without the saturated samples {rm(clean_fit):.4f}, with them {rm(full_fit):.4f}")
p = mv.pca(A); fig, ax = plt.subplots(figsize=(5, 4)); ax.scatter(p["scores"][:, 0], p["scores"][:, 1], s=10); ax.scatter(p["scores"][sat, 0], p["scores"][sat, 1], color="r", s=30); ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("saturated samples in red"); plt.show()"""),
         md(r"""
Two saturated spectra among the training samples degrade the model badly: their clipped peaks break
the linear relation between absorbance and concentration that PLS relies on. In the score plot they sit far
from the cloud, which is how such samples are caught in practice - by the leverage of their scores before
any concentration is predicted.
""")],
        [code(r"""Xc = A_ - A_.mean(0); yA = cA[~sat]; U, s, Vt = np.linalg.svd(Xc, full_matrices=False); k = 3
T = U[:, :k] * s[:k]; c = np.linalg.lstsq(np.column_stack([np.ones(len(yA)), T]), yA, rcond=None)[0]
coef = Vt[:k].T @ c[1:]; intercept = c[0] - A_.mean(0) @ coef
lib = mv.pcr(A_, yA, 3); print(np.max(np.abs(coef - lib["coef"])), abs(intercept - lib["intercept"]))"""),
         md(r"""
PCR regresses y on the first k principal-component scores and maps the k coefficients back through the
loadings to a coefficient per wavelength; the intercept absorbs the centring.
""")],
    ]


PROJECT_SETUP = r'''from engregress import linear as lm, diagnostics as dg, errors as er, transforms as tr, selection as sel, datasets, special as sf
cc = pd.read_csv(datasets.path("concrete.csv"), comment="#")
dup = cc.duplicated(); psi = cc.strength_MPa > 1000; zero = cc.water_cement == 0
def prepare(df):
    y = df.strength_MPa.to_numpy(); la = np.log(df.age_days.to_numpy()); lac = la - la.mean(); wcc = df.water_cement.to_numpy() - 0.5
    Xc = lm.design(lac, wcc, df.superplasticizer.to_numpy(float), df.cement_kg_m3.to_numpy() - 360, (df.aggregate_mm == 20).to_numpy(float), lac * wcc)
    return y, Xc, la.mean()
def fit_wls(Xc, y):
    r = lm.fit(Xc, y); rw = lm.wls(Xc, y, 1 / r["fitted"] ** 2); return lm.wls(Xc, y, 1 / rw["fitted"] ** 2)
def predict_wls(rw, Xn, level=0.95):
    mean = Xn @ rw["coef"]; var_mean = np.sum((Xn @ rw["vcov"]) * Xn, axis=1); q = sf.t_ppf(0.5 + level / 2, rw["df_resid"])
    se_pred = np.sqrt(var_mean + rw["sigma"] ** 2 * mean**2); return mean, np.column_stack([mean - q * se_pred, mean + q * se_pred])
'''


@solutions("19_project_concrete_strength", setup=PROJECT_SETUP)
def _():
    return [
        [code(r"""conv = cc[~dup & ~zero].copy(); conv.loc[psi, "strength_MPa"] = conv.strength_MPa / 145.038
y_c, X_c, lam_c = prepare(conv); y_d, X_d, lam_d = prepare(cc[~dup & ~psi & ~zero])
r_c, r_d = fit_wls(X_c, y_c), fit_wls(X_d, y_d)
print(pd.DataFrame({"dropped": r_d["coef"], "converted": r_c["coef"], "difference / se": (r_c["coef"] - r_d["coef"]) / r_d["se"]}, index=["const", "log age", "w/c", "SP", "cement", "20 mm", "age x w/c"]).round(3).to_string())
new = np.array([[1, np.log(28) - lam_d, 0.0, 0, 0, 1, 0]]); print("\n28-day prediction for a w/c 0.5 mix: dropped", predict_wls(r_d, new)[0].round(2), "converted", predict_wls(r_c, new)[0].round(2))"""),
         md(r"""
Converting the four psi values instead of dropping them changes every coefficient by a small fraction of a
standard error and the 28-day prediction by well under 1 MPa. For a design office the decision does not
matter here - but it must still be stated, because on another dataset the four rows might be the only ones
at an extreme age or mix.
""")],
        [code(r"""y, Xc, lam = prepare(cc[~dup & ~psi & ~zero]); rw = fit_wls(Xc, y)
new = np.array([[1, np.log(365) - lam, 0.0, 0, 0, 1, 0]]); m, pi = predict_wls(rw, new)
r_ols = lm.fit(Xc, y); lev = float((new @ r_ols["XtX_inv"] @ new.T)[0, 0])
print(f"365-day strength at w/c 0.5: {m[0]:.1f} MPa, 95 % PI ({pi[0, 0]:.1f}, {pi[0, 1]:.1f}); log age {np.log(365):.2f} vs the data's maximum {np.log(90):.2f}; leverage of this point in the unweighted design {lev:.3f} vs the data's maximum {r_ols['hat'].max():.3f}")"""),
         md(r"""
The interval looks respectable because the model is confident about its *own* straight line in log age. But
no specimen was tested beyond 90 days: whether strength keeps growing with log(age) to a year is a question
about hydration chemistry that the data cannot answer. Note that the hat matrix does not raise the alarm -
the point's leverage is below the data's maximum, because in the log-age direction a year is only about
twice as far from the centre as the furthest specimen. Leverage measures distance within the model's
geometry; extrapolation is a question about the ranges of the raw variables, and the interval measures
the uncertainty of the extrapolation, not its validity.
""")],
        [code(r"""y, Xc, lam = prepare(cc[~dup & ~psi & ~zero]); d = cc[~dup & ~psi & ~zero]
age = d.age_days.to_numpy().astype(float); wcc = d.water_cement.to_numpy() - 0.5
NS = tr.natural_spline(age, [7, 28, 56], boundary=(3, 90)); Xs = lm.design(NS, wcc, d.superplasticizer, d.cement_kg_m3 - 360, d.aggregate_mm == 20, NS * wcc[:, None])
def wcv(X, y, k=5, rng=None):
    folds = sel.kfold_indices(len(y), k, rng); errs = []
    for test in folds:
        train = np.setdiff1d(np.arange(len(y)), test); rw = fit_wls(X[train], y[train]); pred = X[test] @ rw["coef"]
        errs.append(np.mean(((y[test] - pred) / pred) ** 2))
    return np.sqrt(np.mean(errs)), np.std(np.sqrt(errs), ddof=1) / np.sqrt(k)
for nm, X in (("chosen model", Xc), ("natural splines in age x w/c", Xs)):
    e, se = wcv(X, y, 5, R(0)); print(f"{nm}: weighted CV relative RMSE {e:.4f} +- {se:.4f} ({X.shape[1]} params)")"""),
         md(r"""
Scored on the relative error (the quantity the constant-CV model treats as homoscedastic), the spline model
with its extra parameters does no better than the log-age model within one standard error. The simpler
model, which also extrapolates more sensibly in age, is the one to keep.
""")],
    ]


if __name__ == "__main__":
    write_all(only=[a for a in sys.argv[1:] if not a.startswith("--")])
