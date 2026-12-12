"""Atomic v1.0.0 regression tests covering all pure-NumPy statistical, numerical, and scale-invariance edge cases."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from engregress import (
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


def R(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_wls_centered_r2_loglik_and_weight_scale_invariance():
    rng = R(101)
    x = np.linspace(0.5, 5.0, 40)
    X = lm.design(x, x**2)
    y = 2.0 + 3.0 * x - 0.4 * x**2 + rng.normal(0.0, 0.3 * x, size=len(x))
    w = 1.0 / (x**2)

    rw1 = lm.wls(X, y, w)
    rw2 = lm.wls(X, y, 37.5 * w)

    # Intercept recognition and exact centered weighted TSS / R^2 / F
    assert rw1["has_const"] is True
    assert rw1["df_model"] == 2
    y_bar_w = float(np.sum(w * y) / np.sum(w))
    expected_tss = float(np.sum(w * (y - y_bar_w) ** 2))
    assert rw1["tss"] == pytest.approx(expected_tss, rel=1e-12)
    assert rw1["r2"] == pytest.approx(1.0 - rw1["rss"] / expected_tss, rel=1e-12)

    # Scale invariance of WLS R^2, loglik, AIC, BIC, and out-of-sample prediction intervals
    assert rw1["r2"] == pytest.approx(rw2["r2"], rel=1e-12)
    assert rw1["loglik"] == pytest.approx(rw2["loglik"], rel=1e-12)
    assert rw1["aic"] == pytest.approx(rw2["aic"], rel=1e-12)
    assert rw1["bic"] == pytest.approx(rw2["bic"], rel=1e-12)

    # At unit weights, WLS reduces identically to OLS
    ro_unit = lm.fit(X, y)
    rw_unit = lm.wls(X, y, np.ones_like(y))
    assert rw_unit["loglik"] == pytest.approx(ro_unit["loglik"], rel=1e-12)
    assert rw_unit["r2"] == pytest.approx(ro_unit["r2"], rel=1e-12)

    X_new = lm.design(np.array([1.5, 3.5]), np.array([1.5, 3.5]) ** 2)
    w_new = 1.0 / (np.array([1.5, 3.5]) ** 2)
    pr1 = lm.predict(rw1, X_new, weights=w_new)
    pr2 = lm.predict(rw2, X_new, weights=37.5 * w_new)
    assert np.allclose(pr1["ci"], pr2["ci"], rtol=1e-12)
    assert np.allclose(pr1["pi"], pr2["pi"], rtol=1e-12)
    # Larger x (smaller weight w_new) must produce a wider prediction interval
    assert (pr1["pi"][1, 1] - pr1["pi"][1, 0]) > (pr1["pi"][0, 1] - pr1["pi"][0, 0])


def test_gls_prais_winsten_and_gap_aware_cochrane_orcutt():
    rng = R(102)
    ac = models.autocorrelated(60, rng, rho=0.65)
    X = lm.design(ac["x"])
    y = ac["y"]
    rho = 0.65
    Sigma = er.ar1_covariance(len(y), rho)

    rg1 = er.gls(X, y, Sigma)
    rg2 = er.gls(X, y, 9.0 * Sigma)

    assert rg1["has_const"] is True
    assert rg1["df_model"] == 1
    assert rg1["r2"] == pytest.approx(rg2["r2"], rel=1e-12)
    assert rg1["loglik"] == pytest.approx(rg2["loglik"], rel=1e-12)

    # Prais-Winsten at 1 iteration from fixed rho matches exact AR(1) GLS
    # Check converged Prais-Winsten agrees with exact GLS evaluated at co["rho"]
    pw = er.cochrane_orcutt(X, y, prais_winsten=True, tol=1e-11, max_iter=60)
    rg_pw = er.gls(X, y, er.ar1_covariance(len(y), pw["rho"]))
    assert np.allclose(pw["coef"], rg_pw["coef"], rtol=1e-10)
    assert np.allclose(pw["se"], rg_pw["se"], rtol=1e-10)
    assert pw["r2"] == pytest.approx(rg_pw["r2"], rel=1e-10)
    assert pw["loglik"] == pytest.approx(rg_pw["loglik"], rel=1e-10)

    # Gap-aware times handling across an outage gap (29 -> 40 is lag 11)
    times = np.r_[np.arange(0, 30), np.arange(40, 70)]
    Sig_gap = er.ar1_covariance_times(times, 0.6)
    assert Sig_gap[29, 30] == pytest.approx(0.6**11, rel=1e-12)
    co_gap = er.cochrane_orcutt(X, y, times=times)
    assert co_gap["n"] == 58  # 60 points with 1 gap -> 29 + 29 = 58 adjacent lag-1 pairs


def test_wls_hc_and_zero_residual_and_anscombe_leverage_one():
    # Zero-residual noiseless fit (already upper-triangular columns -> exact rss == 0.0 with tss > 0)
    X_tri = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    y_exact = np.array([4.0, -2.0, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r0 = lm.fit(X_tri, y_exact)
        assert r0["rss"] == 0.0
        assert r0["r2"] == 1.0
        assert math.isinf(r0["f"])
        assert r0["f_p"] == 0.0
        assert math.isinf(r0["loglik"])

    # Anscombe IV has max leverage h_ii = 1.0: diagnostics, HC3, and wild/residual bootstrap emit zero warnings
    an = models.anscombe()
    r4 = lm.fit(lm.design(an["x4"]), an["y4"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res4 = diagnostics.residuals(r4)
        inf4 = diagnostics.influence(r4)
        pr4 = diagnostics.press(r4)
        hc1_4 = er.hc(r4, "HC1")
        hc3_4 = er.hc(r4, "HC3")
        boot_r = resampling.bootstrap(r4["X"], r4["y"], 25, R(103), "residual")
        boot_w = resampling.bootstrap(r4["X"], r4["y"], 25, R(104), "wild")
    idx_h1 = int(np.argmax(r4["hat"]))
    assert math.isnan(res4["press"][idx_h1])
    assert math.isnan(inf4["cooks_d"][idx_h1])
    assert math.isinf(pr4["press"])
    assert np.all(np.isfinite(hc1_4["se"]))
    # At leverage h_ii = 1, leave-one-out variance (1 - h_ii)^-2 is unidentifiable -> clean NaN without warnings
    assert np.all(np.isnan(hc3_4["se"]))
    assert boot_r["coef"].shape == (25, 2)
    assert boot_w["coef"].shape == (25, 2)

    # HC0 on WLS uses whitened design and weighted residuals (invariant to constant weight rescaling)
    rng = R(105)
    xw = np.linspace(1.0, 5.0, 30)
    Xw = lm.design(xw)
    yw = 1.0 + 2.0 * xw + rng.normal(0.0, 0.5 * xw, size=30)
    w = 1.0 / (xw**2)
    hc_w1 = er.hc(lm.wls(Xw, yw, w), "HC1")
    hc_w2 = er.hc(lm.wls(Xw, yw, 10.0 * w), "HC1")
    assert np.allclose(hc_w1["se"], hc_w2["se"], rtol=1e-12)
    assert not np.allclose(hc_w1["se"], er.hc(lm.fit(Xw, yw), "HC1")["se"])


def test_orthogonal_polynomial_out_of_sample_and_rank_check():
    x_train = np.linspace(-2.0, 3.0, 25)
    P_tr, basis = lm.polynomial(x_train, degree=3, orthogonal=True, return_basis=True)
    assert np.allclose(P_tr.T @ P_tr, np.eye(3), atol=1e-12)

    # Evaluating the stored Stieltjes recurrence on a single new point matches row 7 of training basis
    p_row7 = lm.polynomial(np.array([x_train[7]]), basis=basis)
    assert np.allclose(p_row7[0], P_tr[7], atol=1e-12)

    # Rank-deficient linear hypothesis raises ValueError cleanly
    r = lm.fit(lm.add_constant(P_tr), 1.0 + 2.0 * x_train)
    R_dup = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="full row rank"):
        lm.linear_hypothesis(r, R_dup)


def test_ridge_df_and_scale_invariance_of_lasso_and_quantile():
    rng = R(106)
    X = rng.normal(size=(50, 4))
    y = 2.0 + 1.5 * X[:, 0] - 0.8 * X[:, 2] + 0.3 * rng.normal(size=50)

    # Ridge df includes +1 intercept
    rr0 = regularized.ridge(X, y, 0.0)
    assert rr0["df"] == pytest.approx(5.0, rel=1e-12)

    # High-dimensional p >= n at lam = 0 gives df >= n and gcv = inf (not finite positive)
    Xh = rng.normal(size=(12, 15))
    yh = rng.normal(size=12)
    assert math.isinf(regularized.ridge(Xh, yh, 0.0)["gcv"])

    # lambda_max for small positive alpha > 0 does not collapse to 1e-3 denominator
    lmax_small_a = regularized.lambda_max(X, y, alpha=1e-4)
    assert regularized.elastic_net(X, y, 1.001 * lmax_small_a, alpha=1e-4)["n_nonzero"] == 0
    assert regularized.elastic_net(X, y, 0.99 * lmax_small_a, alpha=1e-4)["n_nonzero"] >= 1

    # Strict scale equivariance across 18 orders of magnitude for Lasso and Quantile regression
    for scale in (1e-9, 1e9):
        lam = 0.08
        l_base = regularized.lasso(X, y, lam)
        l_scaled = regularized.lasso(X, scale * y, scale * lam)
        assert np.allclose(l_scaled["coef"], scale * l_base["coef"], rtol=1e-6, atol=abs(scale) * 1e-8)

        Xd = lm.add_constant(X[:, :2])
        q_base = robust.quantile(Xd, y, tau=0.75)
        q_scaled = robust.quantile(Xd, scale * y, tau=0.75)
        assert np.allclose(q_scaled["coef"], scale * q_base["coef"], rtol=1e-6)


def test_bayesian_cancellation_free_and_jeffreys_and_ridge_equivalence():
    rng = R(107)
    x = rng.normal(size=40)
    X = lm.design(x)
    # Huge offset 1e9 that previously caused catastrophic float64 cancellation y'y - mn'Vn^-1 mn < 0
    y_huge = 1e9 + 2.5 * x + 0.5 * rng.normal(size=40)
    bay_huge = multivariate.bayesian_linear(X, y_huge, prior_precision=1e-6)
    assert bay_huge["b"] > 0.0
    assert np.all(np.isfinite(bay_huge["credible"]))
    assert bay_huge["mean"][0] == pytest.approx(1e9, rel=1e-7)

    # Improper Jeffreys reference prior reproduces OLS coefficients, SEs, and 95% t-intervals identically
    y = 3.0 - 1.4 * x + 0.6 * rng.normal(size=40)
    ols = lm.fit(X, y)
    jeff = multivariate.bayesian_linear(X, y, prior_precision=0.0, a0=-X.shape[1] / 2.0, b0=0.0)
    assert np.allclose(jeff["mean"], ols["coef"], rtol=1e-12)
    assert np.allclose(jeff["se"], ols["se"], rtol=1e-12)
    assert np.allclose(jeff["credible"], ols["ci"], rtol=1e-11)

    # Unpenalized-intercept Bayesian prior [0, lam] reproduces standardized ridge(standardize=False) exactly
    lam = 4.0
    bay_ridge = multivariate.bayesian_linear(X, y, prior_precision=[0.0, lam])
    freq_ridge = regularized.ridge(x[:, None], y, lam=lam, standardize=False)
    assert np.allclose(bay_ridge["mean"], freq_ridge["coef"], rtol=1e-12)


def test_glm_large_offset_gamma_lr_gaussian_loglik_and_tied_roc():
    rng = R(108)
    x = rng.normal(size=80)
    X = lm.design(x)

    # Large positive offset (50.0) with compensating negative intercept must not saturate at clip(eta)=30
    off_big = np.full(80, 50.0)
    y_pois = rng.poisson(np.exp(off_big - 49.0 + 0.4 * x)).astype(float)
    rp = glm.fit(X, y_pois, "poisson", offset=off_big)
    assert rp["coef"][0] == pytest.approx(-49.0, abs=0.35)
    assert rp["coef"][1] == pytest.approx(0.4, abs=0.25)

    # Gaussian GLM loglik matches linear.fit loglik identically
    yg = 1.5 + 0.8 * x + 0.4 * rng.normal(size=80)
    rg_glm = glm.fit(X, yg, "gaussian")
    rg_ols = lm.fit(X, yg)
    assert rg_glm["loglik"] == pytest.approx(rg_ols["loglik"], rel=1e-12)

    # Nested Gamma GLM likelihood-ratio statistic is strictly non-negative under exact Gamma MLE loglik
    y_gam = rng.gamma(shape=4.0, scale=np.exp(1.0 + 0.02 * x) / 4.0)
    g_null = glm.fit(X[:, :1], y_gam, "gamma")
    g_full = glm.fit(X, y_gam, "gamma")
    lr_gam = glm.lr_test(g_null, g_full)
    assert lr_gam["LR"] >= -1e-12
    assert 0.0 <= lr_gam["p"] <= 1.0

    # Tied ROC scores: trapezoidal area under (fpr, tpr) equals rank AUC regardless of row permutation
    y_bin = np.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=float)
    scores = np.array([0.2, 0.5, 0.5, 0.5, 0.8, 0.2, 0.8, 0.5])
    roc1 = glm.roc(y_bin, scores)
    perm = np.array([5, 0, 2, 1, 7, 3, 6, 4])
    roc2 = glm.roc(y_bin[perm], scores[perm])
    trap_area = float(np.sum(0.5 * (roc1["tpr"][1:] + roc1["tpr"][:-1]) * np.diff(roc1["fpr"])))
    assert roc1["auc"] == pytest.approx(trap_area, abs=1e-12)
    assert roc2["auc"] == pytest.approx(roc1["auc"], abs=1e-12)
    assert np.allclose(roc1["fpr"], roc2["fpr"])
    assert np.allclose(roc1["tpr"], roc2["tpr"])


def test_stepwise_criteria_loess_out_of_sample_bspline_and_special_tails():
    rng = R(109)
    X_raw = rng.normal(size=(60, 4))
    X = lm.add_constant(X_raw)
    y = 1.0 + 2.5 * X_raw[:, 0] - 1.5 * X_raw[:, 1] + 0.4 * rng.normal(size=60)

    # Stepwise with adj_r2 maximizes adjusted R^2 (keeps signal columns instead of stripping to intercept)
    sw_adj = selection.stepwise(X, y, criterion="adj_r2")
    assert 1 in sw_adj["columns"]
    assert 2 in sw_adj["columns"]
    sw_cp = selection.stepwise(X, y, criterion="cp")
    assert 1 in sw_cp["columns"]
    with pytest.raises(ValueError, match="Unknown criterion"):
        selection.stepwise(X, y, criterion="typo")

    # Robust LOESS at x_eval != x applies bisquare downweighting of training outliers
    xl = np.linspace(0.0, 1.0, 41)
    yl = np.sin(np.pi * xl)
    yl_out = yl.copy()
    yl_out[20] = 50.0  # gross spike at x = 0.5
    xe = np.array([0.49, 0.5, 0.51])
    fit_nonrob = nonparametric.loess(xl, yl_out, span=0.35, x_eval=xe, robust_iter=0)["fitted"]
    fit_rob = nonparametric.loess(xl, yl_out, span=0.35, x_eval=xe, robust_iter=4)["fitted"]
    assert np.max(np.abs(fit_rob - np.sin(np.pi * xe))) < 0.05
    assert np.max(np.abs(fit_nonrob - np.sin(np.pi * xe))) > 1.0

    # B-spline smooth extrapolation outside [lo, hi] preserves partition of unity
    x_ext = np.array([-0.5, 0.0, 2.5, 10.0, 10.8])
    B_ext = transforms.bspline(x_ext, knots=[3.0, 7.0], degree=3, boundary=(0.0, 10.0))
    assert np.allclose(B_ext.sum(axis=1), 1.0, atol=1e-12)

    # Extreme upper-tail special quantiles remain finite and accurate
    assert sf.t_sf(15.0, 10.0) > 0.0
    assert sf.chi2_ppf(1.0 - 1e-12, 4.0) > 50.0
    assert np.isfinite(sf.f_ppf(1.0 - 1e-12, 3.0, 20.0))


def test_nonlinear_profile_ci_zero_jacobian_and_mixed_small_groups():
    rng = R(110)
    s = np.tile([0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0], 3)
    v = 2.0 * s / (1.2 + s) + 0.03 * rng.normal(size=len(s))
    fit_mm = nonlinear.fit(nonlinear.michaelis_menten, s, v, [1.8, 1.0])
    prof = nonlinear.profile_ci(fit_mm, j=1, n_grid=21)
    assert math.isfinite(prof["ci"][0])
    assert math.isfinite(prof["ci"][1])

    # Weighted nonlinear prediction intervals are scale-invariant under constant weight rescaling
    w = 1.0 / np.maximum(s, 0.1) ** 2
    fw1 = nonlinear.fit(nonlinear.michaelis_menten, s, v, [1.8, 1.0], weights=w)
    fw2 = nonlinear.fit(nonlinear.michaelis_menten, s, v, [1.8, 1.0], weights=25.0 * w)
    assert fw1["loglik"] == pytest.approx(fw2["loglik"], rel=1e-11)
    s_new = np.array([0.5, 4.0])
    w_new = 1.0 / s_new**2
    pn1 = nonlinear.predict(fw1, s_new, weights=w_new)
    pn2 = nonlinear.predict(fw2, s_new, weights=25.0 * w_new)
    assert np.allclose(pn1["pi"], pn2["pi"], rtol=1e-11)

    # Zero-Jacobian nuisance parameter does not fail with Singular matrix during LM damping
    fit_zero_col = nonlinear.fit(lambda b, t: b[0] * t, s, 1.5 * s, [1.0, 0.0])
    assert fit_zero_col["coef"][0] == pytest.approx(1.5, abs=1e-6)

    # Mixed models: group_ols succeeds on small groups with n_i == p (e.g. 3 points for quadratic p = 3)
    grp = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    x_m = np.array([0.0, 1.0, 2.0, 0.0, 0.5, 1.0, 1.5, 2.0])
    X_m = lm.design(x_m, x_m**2)
    y_m = 1.0 + 2.0 * x_m - 0.5 * x_m**2
    g_ols = mixed.group_ols(X_m, y_m, grp)
    assert np.all(np.isfinite(g_ols["coef"]))
    assert np.allclose(g_ols["coef"][0], [1.0, 2.0, -0.5], atol=1e-10)

    # Unsupported q >= 3 raises a clear ValueError
    with pytest.raises(ValueError, match="q = 1 or q = 2"):
        mixed.fit(X_m, y_m + 0.1 * rng.normal(size=len(y_m)), grp, Z=X_m)

    # Lazy package __getattr__ resolves engregress.plotting and exported symbols without recursion
    import engregress as er_pkg

    assert hasattr(er_pkg, "plotting")
    assert hasattr(er_pkg, "COLORS")


