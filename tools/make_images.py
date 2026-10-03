"""README images: the hero animation and the gallery, computed with engregress. Run: python tools/make_images.py"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engregress import datasets, diagnostics, models, multivariate, regularized, robust, transforms  # noqa: E402
from engregress import linear as lm  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def hero():
    """A regression line settling as observations arrive, with confidence and prediction bands."""
    g = np.random.default_rng(3)
    x = g.uniform(0, 10, 60)
    y = 2 + 0.8 * x + g.normal(size=60) * 1.5
    xx = np.linspace(0, 10, 100)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=80)
    ax.set_xlim(0, 10)
    ax.set_ylim(-2, 14)
    ax.set_xlabel("x")
    ax.set_title("least squares as data arrive: line, confidence band, prediction band")
    pts = ax.scatter([], [], s=18, color="C0")
    (line,) = ax.plot([], [], "k")
    ax.plot(xx, 2 + 0.8 * xx, "k:", lw=0.8)
    polys = []

    def update(f):
        n = 4 + int(f / 50 * 56)
        X = lm.design(x[:n])
        r = lm.fit(X, y[:n])
        p = lm.predict(r, lm.design(xx))
        pts.set_offsets(np.column_stack([x[:n], y[:n]]))
        line.set_data(xx, p["mean"])
        for c in polys:
            c.remove()
        polys.clear()
        polys.append(ax.fill_between(xx, p["ci"][:, 0], p["ci"][:, 1], color="C1", alpha=0.35))
        polys.append(ax.fill_between(xx, p["pi"][:, 0], p["pi"][:, 1], color="C1", alpha=0.12))
        ax.set_title(f"n = {n}: line, 95 % confidence band for the mean, 95 % prediction band")
        return [pts, line]

    anim = FuncAnimation(fig, update, frames=50)
    anim.save(OUT / "hero.gif", writer=PillowWriter(fps=8))
    plt.close(fig)


def anscombe():
    an = models.anscombe()
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    for k, ax in enumerate(axes, 1):
        r = lm.fit(lm.design(an[f"x{k}"]), an[f"y{k}"])
        ax.scatter(an[f"x{k}"], an[f"y{k}"], s=16)
        xx = np.array([3, 20])
        ax.plot(xx, r["coef"][0] + r["coef"][1] * xx, "k", lw=1)
        ax.set_title(f"slope {r['coef'][1]:.2f}, R2 {r['r2']:.2f}", fontsize=9)
    fig.suptitle("Anscombe's quartet through the same regression", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "anscombe.png")
    plt.close(fig)


def diag():
    cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
    cc = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
    la = np.log(cc.age_days.to_numpy())
    lac = la - la.mean()
    wcc = cc.water_cement.to_numpy() - 0.5
    X = lm.design(lac, wcc, cc.superplasticizer, cc.cement_kg_m3 - 360, cc.aggregate_mm == 20, lac * wcc)
    r = lm.fit(X, cc.strength_MPa.to_numpy())
    res = diagnostics.residuals(r)
    inf = diagnostics.influence(r)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    ax[0].scatter(r["fitted"], res["studentized_external"], s=6)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_title("studentised residuals vs fitted", fontsize=9)
    q = diagnostics.qq(res["studentized_external"])
    ax[1].scatter(q["theoretical"], q["sample"], s=6)
    ax[1].plot([-3, 3], [-3, 3], "k", lw=0.5)
    ax[1].set_title("normal Q-Q", fontsize=9)
    ax[2].scatter(inf["hat"], res["studentized_external"], s=10 + 400 * inf["cooks_d"])
    ax[2].set_title("residual vs leverage (size: Cook's D)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "diagnostics.png")
    plt.close(fig)


def lasso_path():
    g = np.random.default_rng(1)
    X = g.normal(size=(100, 12))
    y = X @ np.r_[3, -2, 1.5, np.zeros(9)] + g.normal(size=100)
    p = regularized.path(X, y, n_lams=60)
    fig, ax = plt.subplots(figsize=(5, 3.3))
    for j in range(12):
        ax.plot(p["lams"], p["coefs"][:, j + 1], color="C0" if j < 3 else "0.6", lw=1.6 if j < 3 else 0.8)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("lambda")
    ax.set_title("lasso path: the three true predictors enter first")
    fig.tight_layout()
    fig.savefig(OUT / "lasso_path.png")
    plt.close(fig)


def splines():
    d = models.nonlinear_truth(120, np.random.default_rng(1), sd=0.25)
    x, y, xx = d["x"], d["y"], np.linspace(0, 1, 300)
    fig, ax = plt.subplots(figsize=(5, 3.3))
    ax.scatter(x, y, s=6, color="0.6")
    ax.plot(xx, d["f"](xx), "k--", label="truth")
    r = lm.fit(lm.add_constant(lm.polynomial(x, 12)), y)
    ax.plot(xx, lm.add_constant(lm.polynomial(xx, 12)) @ r["coef"], label="polynomial, degree 12")
    kn = transforms.quantile_knots(x, 4)
    r2 = lm.fit(lm.add_constant(transforms.natural_spline(x, kn, boundary=(0, 1))), y)
    ax.plot(
        xx,
        lm.add_constant(transforms.natural_spline(xx, kn, boundary=(0, 1))) @ r2["coef"],
        label="natural spline, 4 knots",
    )
    ax.set_ylim(-2, 2.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "splines.png")
    plt.close(fig)


def quantile():
    het = models.heteroscedastic(300, np.random.default_rng(3), sd_fn=lambda t: 0.3 + 1.2 * np.abs(t))
    X = lm.design(het["x"])
    fig, ax = plt.subplots(figsize=(5, 3.3))
    ax.scatter(het["x"], het["y"], s=5, alpha=0.5)
    xx = np.linspace(-2, 2, 2)
    for tau, c in ((0.1, "C3"), (0.5, "k"), (0.9, "C2")):
        q = robust.quantile(X, het["y"], tau)
        ax.plot(xx, q["coef"][0] + q["coef"][1] * xx, color=c, label=f"tau = {tau}")
    ax.legend(fontsize=8)
    ax.set_title("quantile regression where the spread grows with |x|")
    fig.tight_layout()
    fig.savefig(OUT / "quantile.png")
    plt.close(fig)


def pls():
    sp = pd.read_csv(datasets.path("spectra.csv"), comment="#")
    A = sp.filter(like="a1").to_numpy()
    wl = np.array([int(c[1:]) for c in sp.filter(like="a1").columns])
    ok = A.max(axis=1) < 0.9 - 1e-9
    r = multivariate.pls(A[ok], sp.conc_A.to_numpy()[ok], 4)
    fig, ax = plt.subplots(figsize=(5, 3.3))
    ax.plot(wl, r["coef"])
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("wavelength (nm)")
    ax.set_title("PLS coefficients for analyte A: its bands at 1250 and 1550 nm")
    fig.tight_layout()
    fig.savefig(OUT / "pls.png")
    plt.close(fig)


if __name__ == "__main__":
    hero()
    anscombe()
    diag()
    lasso_path()
    splines()
    quantile()
    pls()
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:<18} {f.stat().st_size / 1024:7.1f} kB")
