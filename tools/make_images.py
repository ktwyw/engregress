"""Generate all README and docs/intro.md publication figures and hero animation using engregress.plotting.

Run:
    python tools/make_images.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engregress import (  # noqa: E402
    datasets,
    diagnostics,
    models,
    multivariate,
    regularized,
    robust,
    transforms,
)
from engregress import errors as er  # noqa: E402
from engregress import linear as lm  # noqa: E402
from engregress.plotting import COLORS, figure, panel_label, use_style  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
use_style()


def hero() -> None:
    """Sequential arrival of all 60 observations showing QR fit, 95% mean CI, and 95% new-observation PI."""
    g = np.random.default_rng(3)
    x = g.uniform(0.0, 10.0, 60)
    y = 2.0 + 0.8 * x + g.normal(size=60) * 1.5
    xx = np.linspace(0.0, 10.0, 120)

    fig, ax = plt.subplots(figsize=(6.8, 3.9), dpi=110)
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-2.5, 14.5)
    ax.set_xlabel(r"Predictor $x$ (-)")
    ax.set_ylabel(r"Response $y$ (-)")

    ax.plot(xx, 2.0 + 0.8 * xx, "--", color="#555555", lw=1.1, label=r"True mean $2 + 0.8x$")
    (line,) = ax.plot([], [], color=COLORS["cobalt"], lw=1.9, label="QR least-squares fit", zorder=4)
    pts = ax.scatter([], [], s=24, color="#1a1a1a", alpha=0.85, label="Observed data", zorder=5)
    ax.fill_between([], [], [], color=COLORS["cerulean"], alpha=0.35, label="95% mean CI")
    ax.fill_between([], [], [], color=COLORS["ice"], alpha=0.70, label="95% prediction PI")
    ax.legend(loc="upper left", ncol=2, fontsize=8.0)

    polys: list = []
    # 48 frames ending with 6 sticky frames at n = 60 so every viewer sees all 60/60 observations
    n_seq = list(np.unique(np.round(np.linspace(4, 60, 42)).astype(int))) + [60] * 6

    def update(frame_idx: int):
        n = int(n_seq[frame_idx])
        X = lm.design(x[:n])
        r = lm.fit(X, y[:n])
        p = lm.predict(r, lm.design(xx))
        pts.set_offsets(np.column_stack([x[:n], y[:n]]))
        line.set_data(xx, p["mean"])
        for c in polys:
            c.remove()
        polys.clear()
        polys.append(ax.fill_between(xx, p["pi"][:, 0], p["pi"][:, 1], color=COLORS["ice"], alpha=0.75, zorder=1))
        polys.append(ax.fill_between(xx, p["ci"][:, 0], p["ci"][:, 1], color=COLORS["cerulean"], alpha=0.38, zorder=2))
        ax.set_title(
            rf"$n = {n}/60$: $\hat{{\beta}}_1 = {r['coef'][1]:.2f} \pm {r['se'][1]:.2f}$, "
            rf"$s = {r['sigma']:.2f}$",
            fontsize=9.8,
        )
        return [pts, line]

    anim = FuncAnimation(fig, update, frames=len(n_seq))
    anim.save(OUT / "hero.gif", writer=PillowWriter(fps=8))
    plt.close(fig)


def checks_overview() -> None:
    """Two-panel verification overview: (a) machine-precision residuals; (b) empirical interval calibration."""
    nr = models.norris()
    r_nr = lm.fit(lm.design(nr["x"]), nr["y"])
    err_norris = float(np.max(np.abs(r_nr["coef"] - nr["certified"]["coef"]) / np.abs(nr["certified"]["coef"])))

    lg = models.longley()
    r_lg = lm.fit(lm.add_constant(lg["X"]), lg["y"])
    err_longley = float(np.max(np.abs(r_lg["coef"] - lg["certified"]["coef"]) / np.abs(lg["certified"]["coef"])))

    g = np.random.default_rng(42)
    X_syn = lm.design(g.normal(size=60), g.normal(size=60))
    y_syn = 1.0 + 2.0 * X_syn[:, 1] - 0.8 * X_syn[:, 2] + 0.5 * g.normal(size=60)
    r_syn = lm.fit(X_syn, y_syn)
    # Exact FWL partial slope vs full QR coefficient
    err_fwl = abs(float(diagnostics.added_variable(X_syn, y_syn, 1)["slope"] - r_syn["coef"][1]))
    # Exact PRESS LOO vs explicit n - 1 refits
    press_loo = diagnostics.residuals(r_syn)["press"][:12]
    refit_loo = np.array([y_syn[i] - X_syn[i] @ lm.fit(np.delete(X_syn, i, 0), np.delete(y_syn, i))["coef"] for i in range(12)])
    err_press = float(np.max(np.abs(press_loo - refit_loo)))
    # B-spline partition of unity
    B_sp = transforms.bspline(np.linspace(0.0, 1.0, 50), [0.25, 0.5, 0.75], degree=3, boundary=(0.0, 1.0))
    err_bspline = float(np.max(np.abs(B_sp.sum(axis=1) - 1.0)))
    # Jeffreys conjugate Bayes vs OLS
    jeff = multivariate.bayesian_linear(X_syn, y_syn, prior_precision=0.0, a0=-X_syn.shape[1] / 2.0, b0=0.0)
    err_bayes = float(np.max(np.abs(jeff["mean"] - r_syn["coef"])))
    # Ridge at lam=0 vs OLS
    err_ridge0 = float(np.max(np.abs(regularized.ridge(X_syn[:, 1:], y_syn, 0.0)["coef"] - r_syn["coef"])))

    labels = [
        "NIST Norris QR",
        "NIST Longley QR",
        "FWL partial slope",
        "Analytic LOO PRESS",
        "B-spline sum = 1",
        "Jeffreys Bayes = OLS",
        "Ridge(0) = OLS",
    ]
    errs = np.maximum([err_norris, err_longley, err_fwl, err_press, err_bspline, err_bayes, err_ridge0], 1e-16)

    # Panel (b): Empirical interval coverage across nominal levels under high-leverage heteroscedasticity
    from engregress.special import t_ppf

    levels = np.array([0.50, 0.68, 0.80, 0.90, 0.95, 0.99])
    n_mc = 400
    cov_ols_het = np.zeros_like(levels)
    cov_hc3_het = np.zeros_like(levels)
    cov_wls_pi = np.zeros_like(levels)
    t_quants = np.array([float(t_ppf(0.5 + 0.5 * lv, 58)) for lv in levels])
    for k in range(n_mc):
        rng_k = np.random.default_rng(5000 + k)
        d_het = models.heteroscedastic(60, rng_k)
        xk, yk = d_het["x"], d_het["y"]
        sdk = 0.5 + 1.5 * np.abs(xk)
        Xk = lm.design(xk)
        fit_o = lm.fit(Xk, yk)
        hc3_o = er.hc(fit_o, "HC3")
        fit_w = lm.wls(Xk, yk, 1.0 / (sdk**2))
        x0 = 1.8
        sd0 = 0.5 + 1.5 * abs(x0)
        y_new = 1.0 + 2.0 * x0 + sd0 * rng_k.normal()
        x0_vec = np.array([1.0, x0])
        se_pi_w = fit_w["sigma"] * np.sqrt(sd0**2 + float(x0_vec @ fit_w["XtX_inv"] @ x0_vec))
        mean_w = float(x0_vec @ fit_w["coef"])
        cov_ols_het += (np.abs(fit_o["coef"][1] - 2.0) <= t_quants * fit_o["se"][1]).astype(float)
        cov_hc3_het += (np.abs(fit_o["coef"][1] - 2.0) <= t_quants * hc3_o["se"][1]).astype(float)
        cov_wls_pi += (np.abs(y_new - mean_w) <= t_quants * se_pi_w).astype(float)
    cov_ols_het /= n_mc
    cov_hc3_het /= n_mc
    cov_wls_pi /= n_mc

    fig, (ax1, ax2) = figure(1, 2, width=7.0, height=2.95)
    y_pos = np.arange(len(labels))
    ax1.barh(y_pos, errs, color=COLORS["cobalt"], height=0.58, alpha=0.9)
    ax1.axvline(1e-9, ls="--", color=COLORS["crimson"], lw=1.0, label=r"$10^{-9}$ gate")
    ax1.set_xscale("log")
    ax1.set_xlim(5e-17, 1e-7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("Max absolute / relative residual (-)")
    ax1.legend(loc="lower right", fontsize=7.6)
    panel_label(ax1, "(a)", x=0.86, y=0.94)

    ax2.plot([0.45, 1.0], [0.45, 1.0], "--", color="#555555", lw=1.0, label="Ideal 1:1")
    ax2.plot(levels, cov_ols_het, "s-.", color=COLORS["coral"], lw=1.4, ms=4.5, label="Naive OLS slope CI")
    ax2.plot(levels, cov_hc3_het, "o-", color=COLORS["cobalt"], lw=1.6, ms=4.5, label="HC3 slope CI")
    ax2.plot(levels, cov_wls_pi, "D-", color=COLORS["crimson"], lw=1.5, ms=4.2, label="WLS new-obs PI")
    ax2.set_xlim(0.46, 1.02)
    ax2.set_ylim(0.38, 1.02)
    ax2.set_xlabel("Nominal confidence level (-)")
    ax2.set_ylabel("Empirical coverage (400 trials)")
    ax2.legend(loc="lower right", fontsize=7.5)
    panel_label(ax2, "(b)", x=0.06, y=0.94)

    fig.savefig(OUT / "checks_overview.png", dpi=200)
    plt.close(fig)


def anscombe() -> None:
    an = models.anscombe()
    fig, axes = figure(2, 2, width=6.8, height=4.9)
    tags = ["(a) Set I: linear scatter", "(b) Set II: quadratic curve", "(c) Set III: vertical outlier", "(d) Set IV: leverage h = 1"]
    xx = np.array([3.0, 20.0])
    for k, (ax, tag) in enumerate(zip(axes.ravel(), tags), 1):
        xk, yk = an[f"x{k}"], an[f"y{k}"]
        r = lm.fit(lm.design(xk), yk)
        ax.plot(xx, r["coef"][0] + r["coef"][1] * xx, color=COLORS["cobalt"], lw=1.6)
        ax.scatter(xk, yk, s=28, color=COLORS["crimson"], edgecolors="#222222", linewidths=0.5, zorder=3)
        ax.set_xlim(2.5, 20.5)
        ax.set_ylim(2.0, 14.2)
        ax.set_xlabel(r"Predictor $x$ (-)")
        ax.set_ylabel(r"Response $y$ (-)")
        ax.text(
            0.05,
            0.88,
            rf"{tag}" + "\n" + rf"$\hat{{\beta}}_1 = {r['coef'][1]:.2f},\; R^2 = {r['r2']:.2f}$",
            transform=ax.transAxes,
            fontsize=8.1,
            va="top",
        )
    fig.savefig(OUT / "anscombe.png", dpi=200)
    plt.close(fig)


def diag() -> None:
    cc = pd.read_csv(datasets.path("concrete.csv"), comment="#").drop_duplicates()
    cc = cc[(cc.strength_MPa < 1000) & (cc.water_cement > 0)]
    la = np.log(cc.age_days.to_numpy())
    lac = la - la.mean()
    wcc = cc.water_cement.to_numpy() - 0.5
    X = lm.design(lac, wcc, cc.superplasticizer, cc.cement_kg_m3 - 360, (cc.aggregate_mm == 20).astype(float), lac * wcc)
    y = cc.strength_MPa.to_numpy()
    r = lm.fit(X, y)
    res = diagnostics.residuals(r)
    inf = diagnostics.influence(r)

    fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.95)
    ax1.axhline(0.0, ls="--", color="#555555", lw=0.9)
    ax1.scatter(r["fitted"], res["studentized_external"], s=14, color=COLORS["cobalt"], alpha=0.72)
    ax1.set_xlabel("OLS fitted strength (MPa)")
    ax1.set_ylabel(r"Externally studentized residual $t_i$ (-)")
    panel_label(ax1, "(a)", x=0.05, y=0.94)

    sizes = 16.0 + 900.0 * inf["cooks_d"]
    sc = ax2.scatter(
        inf["hat"],
        res["studentized_external"],
        s=sizes,
        c=inf["cooks_d"],
        cmap="YlOrRd",
        edgecolors="#333333",
        linewidths=0.4,
        alpha=0.85,
    )
    ax2.axhline(0.0, ls="--", color="#555555", lw=0.9)
    ax2.axvline(2.0 * X.shape[1] / len(y), ls=":", color=COLORS["crimson"], lw=1.0, label=r"$2p/n$ leverage")
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02)
    cbar.set_label("Cook's distance $D_i$", fontsize=8.2)
    ax2.set_xlabel(r"Hat-matrix leverage $h_{ii}$ (-)")
    ax2.set_ylabel(r"Externally studentized residual $t_i$ (-)")
    ax2.legend(loc="lower right", fontsize=7.6)
    panel_label(ax2, "(b)", x=0.05, y=0.94)

    fig.savefig(OUT / "diagnostics.png", dpi=200)
    plt.close(fig)


def lasso_path() -> None:
    g = np.random.default_rng(1)
    X = g.normal(size=(100, 12))
    y = X @ np.r_[3.0, -2.0, 1.5, np.zeros(9)] + g.normal(size=100)
    p = regularized.path(X, y, n_lams=60)
    cv = regularized.cv_penalty(X, y, p["lams"], k=5, rng=np.random.default_rng(2))

    fig, ax = figure(width=5.3, height=3.2)
    true_cols = [COLORS["cobalt"], COLORS["crimson"], COLORS["coral"]]
    true_names = [r"$\beta_1^{\ast} = +3.0$", r"$\beta_2^{\ast} = -2.0$", r"$\beta_3^{\ast} = +1.5$"]
    for j in range(3, 12):
        lbl = "9 noise predictors" if j == 3 else None
        ax.plot(p["lams"], p["coefs"][:, j + 1], color="#999999", lw=0.9, alpha=0.75, label=lbl)
    for j in range(3):
        ax.plot(p["lams"], p["coefs"][:, j + 1], color=true_cols[j], lw=1.8, label=true_names[j])
    ax.axvline(cv["lam_1se"], ls="--", color="#222222", lw=1.1, label=r"5-fold $\lambda_{\mathrm{1se}}$")
    ax.axhline(0.0, color="#666666", lw=0.6)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_ylim(-2.2, 3.85)
    ax.set_xlabel(r"Penalty weight $\lambda$ (decreasing $\rightarrow$)")
    ax.set_ylabel(r"Coefficient estimate $\hat{\beta}_j(\lambda)$ (-)")
    ax.legend(loc="upper left", fontsize=7.6, ncol=2)
    fig.savefig(OUT / "lasso_path.png", dpi=200)
    plt.close(fig)


def splines() -> None:
    d = models.nonlinear_truth(120, np.random.default_rng(1), sd=0.25)
    x, y = d["x"], d["y"]
    xx = np.linspace(0.0, 1.0, 300)

    fig, ax = figure(width=5.3, height=3.2)
    ax.scatter(x, y, s=14, color="#888888", alpha=0.65, label="Observations ($n = 120$)")
    ax.plot(xx, d["f"](xx), "--", color="#111111", lw=1.3, label="True signal $f(x)$")

    P_tr, basis = lm.polynomial(x, 12, orthogonal=True, return_basis=True)
    r_poly = lm.fit(lm.add_constant(P_tr), y)
    ax.plot(
        xx,
        lm.add_constant(lm.polynomial(xx, basis=basis)) @ r_poly["coef"],
        color=COLORS["coral"],
        lw=1.3,
        label="Degree-12 polynomial",
    )

    kn = transforms.quantile_knots(x, 4)
    r_ns = lm.fit(lm.add_constant(transforms.natural_spline(x, kn, boundary=(0.0, 1.0))), y)
    ax.plot(
        xx,
        lm.add_constant(transforms.natural_spline(xx, kn, boundary=(0.0, 1.0))) @ r_ns["coef"],
        color=COLORS["cobalt"],
        lw=1.9,
        label="Natural cubic spline (4 knots)",
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-1.9, 2.5)
    ax.set_xlabel(r"Predictor $x$ (-)")
    ax.set_ylabel(r"Response $y$ (-)")
    ax.legend(loc="upper right", fontsize=7.6)
    fig.savefig(OUT / "splines.png", dpi=200)
    plt.close(fig)


def quantile() -> None:
    het = models.heteroscedastic(260, np.random.default_rng(7), domain=(0.0, 4.0))
    X = lm.design(het["x"])
    xx = np.array([0.0, 4.0])

    fig, ax = figure(width=5.3, height=3.2)
    ax.scatter(het["x"], het["y"], s=13, color="#888888", alpha=0.55, label="Heteroscedastic data")
    specs = [
        (0.10, COLORS["cerulean"], "--"),
        (0.50, COLORS["cobalt"], "-"),
        (0.90, COLORS["crimson"], "-."),
    ]
    for tau, col, ls in specs:
        q = robust.quantile(X, het["y"], tau)
        ax.plot(
            xx,
            q["coef"][0] + q["coef"][1] * xx,
            ls=ls,
            color=col,
            lw=1.8,
            label=rf"$\tau = {tau:.2f}$ (slope ${q['coef'][1]:.2f}$)",
        )
    ax.set_xlim(-0.1, 4.1)
    ax.set_xlabel(r"Predictor $x$ (-)")
    ax.set_ylabel(r"Response $y$ (-)")
    ax.legend(loc="upper left", fontsize=7.8)
    fig.savefig(OUT / "quantile.png", dpi=200)
    plt.close(fig)


def pls() -> None:
    sp = pd.read_csv(datasets.path("spectra.csv"), comment="#")
    cols = sp.filter(like="a1")
    A = cols.to_numpy()
    wl = np.array([int(c[1:]) for c in cols.columns])
    ok = A.max(axis=1) < 0.9 - 1e-9
    r = multivariate.pls(A[ok], sp.conc_A.to_numpy()[ok], 4)

    fig, ax = figure(width=5.3, height=3.2)
    ax.axhline(0.0, color="#666666", lw=0.7)
    ax.axvline(1250, ls=":", color=COLORS["crimson"], lw=1.0, label="Analyte A peaks (1250, 1550 nm)")
    ax.axvline(1550, ls=":", color=COLORS["crimson"], lw=1.0)
    ax.plot(wl, r["coef"], color=COLORS["cobalt"], lw=1.7, label="4-component PLS weights")
    ax.set_ylim(-0.42, 1.18)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("PLS coefficient (g/L per abs.)")
    ax.legend(loc="upper right", fontsize=7.8)
    fig.savefig(OUT / "pls.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    if "--skip-hero" not in sys.argv:
        hero()
    checks_overview()
    anscombe()
    diag()
    lasso_path()
    splines()
    quantile()
    pls()
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:<22} {f.stat().st_size / 1024:7.1f} kB")
