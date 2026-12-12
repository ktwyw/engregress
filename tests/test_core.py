import math

import numpy as np
import pytest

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


def R(seed):
    return np.random.default_rng(seed)


def test_special():
    assert sf.f_cdf(-1.0, 2, 3) == 0.0
    assert sf.f_sf(0.0, 2, 3) == 1.0
    assert sf.f_ppf(0.5, 4, 4) == pytest.approx(1.0, abs=1e-9)
    assert math.isinf(sf.f_ppf(1.0, 2, 2))
    assert sf.t_sf(0.0, 5) == pytest.approx(0.5)


def test_design_helpers():
    assert lm.add_constant([1.0, 2.0, 3.0]).shape == (3, 2)
    D, lv = lm.dummies(["b", "a", "c", "a"], drop_first=False)
    assert D.shape == (4, 3)
    assert lv == ["a", "b", "c"]
    D2, _ = lm.dummies(["b", "a"], levels=["b", "a"])
    assert D2[:, 0].tolist() == [0.0, 1.0]
    assert lm.interaction([1, 2], [3, 4]).ravel().tolist() == [3.0, 8.0]
    s = lm.standardize(np.array([[1.0, 5.0], [3.0, 5.0]]))
    assert s["X"][:, 1].tolist() == [0.0, 0.0]
    assert lm.polynomial(np.array([1.0, 2.0]), 2).tolist() == [[1.0, 1.0], [2.0, 4.0]]


def test_fit_edges():
    with pytest.raises(np.linalg.LinAlgError):
        lm.fit(np.ones((5, 2)), np.arange(5.0))
    r = lm.fit(np.arange(1, 6.0)[:, None], 2 * np.arange(1, 6.0))
    assert r["df_model"] == 1
    assert r["coef"][0] == pytest.approx(2.0)
    r2 = lm.fit(lm.design(np.arange(4.0)), np.array([1.0, 2.0, 3.0, 4.5]))
    assert "coef" in lm.summary(r2)
    assert lm.anova_table(lm.anova(r2["X"], r2["y"])).count("\n") == 2
    assert lm.partial_r2(lm.fit(r2["X"][:, :1], r2["y"]), r2) > 0.9


def test_diagnostics_small():
    x = np.arange(10.0)
    r = lm.fit(lm.design(x), 2 * x + np.r_[np.zeros(9), 5.0])
    res = diagnostics.residuals(r)
    assert len(res["press"]) == 10
    inf = diagnostics.influence(r)
    assert int(np.argmax(inf["cooks_d"])) == 9
    assert np.isnan(diagnostics.vif(lm.design(x))[0])
    q = diagnostics.qq([3.0, 1.0, 2.0])
    assert q["sample"].tolist() == [1.0, 2.0, 3.0]
    assert diagnostics.press(r)["press"] > 0
    assert diagnostics.jarque_bera(R(0).normal(size=200))["p"] > 0.001


def test_errors_module():
    d = models.autocorrelated(40, R(1))
    r = lm.fit(lm.design(d["x"]), d["y"])
    assert er.hac(r)["lags"] == 3
    assert len(er.acf(r["resid"], 5)) == 6
    co = er.cochrane_orcutt(lm.design(d["x"]), d["y"], prais_winsten=True)
    assert -1 < co["rho"] < 1
    assert er.ar1_covariance(3, 0.5)[0, 2] == 0.25


def test_transforms():
    y = np.array([1.0, 2.0, 4.0])
    assert np.allclose(transforms.box_cox_inverse(transforms.box_cox(y, 0.3), 0.3), y)
    assert np.allclose(transforms.box_cox(y, 0.0), np.log(y))
    assert transforms.quantile_knots(np.arange(100.0), 3).tolist() == [24.75, 49.5, 74.25]
    assert transforms.piecewise_linear(np.array([0.0, 2.0]), [1.0]).tolist() == [[0.0, 0.0], [2.0, 1.0]]
    assert transforms.truncated_power(np.array([0.0, 2.0]), [1.0], 1).shape == (2, 2)


def test_selection_edges():
    g = R(2)
    X = lm.add_constant(g.normal(size=(30, 3)))
    y = X[:, 1] + g.normal(size=30)
    assert selection.stepwise(X, y, "bic", "backward")["columns"][0] == 0
    assert selection.best_subset(X, y, "adj_r2", max_size=1)["best"]["size"] <= 1
    tr, te = selection.train_test_split(10, 0.3, g)
    assert len(te) == 3
    assert len(set(tr) | set(te)) == 10
    assert selection.one_se_rule([1, 2], [1.0, 0.5], [0.0, 0.6]) == 1
    assert "cp" not in selection.criteria(lm.fit(X, y))


def test_regularized_edges():
    g = R(3)
    X = g.normal(size=(40, 3))
    y = X[:, 0] + g.normal(size=40)
    r = regularized.elastic_net(X, y, 10.0)
    assert r["n_nonzero"] == 0
    # Effective df includes 1 unpenalised intercept + 3 unshrunk slopes at lam = 0
    assert regularized.ridge(X, y, 0.0, standardize=False)["df"] == pytest.approx(4.0)
    p = regularized.path(X, y, n_lams=5)
    assert p["coefs"].shape == (5, 4)


def test_robust_edges():
    assert robust.huber_weights([0.0, 2.0])[0] == 1.0
    assert robust.tukey_weights([10.0])[0] == 0.0
    assert robust.mad_scale([1.0, 1.0, 1.0]) == 0.0
    x = np.arange(6.0)
    r = robust.lad(lm.design(x), 2 * x)
    assert r["coef"][1] == pytest.approx(2.0, abs=1e-6)
    out = robust.breakdown_demo(
        lm.design(x), 2 * x, lambda A, b: lm.fit(A, b)["coef"][1], lambda ys, rg: ys + 100, [0.0, 0.5], R(4)
    )
    assert out[0] == pytest.approx(2.0)


def test_resampling_edges():
    g = R(5)
    X = lm.design(g.normal(size=20))
    y = X[:, 1] + g.normal(size=20)
    with pytest.raises(ValueError):
        resampling.bootstrap(X, y, 5, g, "nope")
    b = resampling.bootstrap(X, y, 50, g, "wild")
    assert resampling.basic_ci(b["coef"], b["estimate"]).shape == (2, 2)
    assert resampling.percentile_ci(b["coef"][:, 1]).shape == (2,)


def test_glm_edges():
    g = R(6)
    x = g.normal(size=100)
    X = lm.design(x)
    yb = (g.random(100) < 1 / (1 + np.exp(-x))).astype(float)
    r = glm.fit(X, yb, "binomial")
    assert 0 < r["pseudo_r2"] < 1
    assert glm.predict(r, X[:2], response=False)["mean"].shape == (2,)
    fam = glm.Family("gaussian")
    assert fam.linkinv(np.array([1.0]))[0] == 1.0
    assert fam.dmu_deta(np.array([1.0]))[0] == 1.0
    assert glm.Family("binomial", "probit").linkfun(np.array([0.5]))[0] == pytest.approx(0.0)
    assert glm._average_rank(np.array([3.0, 1.0, 3.0])).tolist() == [2.5, 1.0, 2.5]
    with pytest.raises(KeyError):
        glm.Family("weibull")


def test_nonlinear_edges():
    x = np.linspace(0, 1, 10)
    r = nonlinear.fit(
        lambda b, t: b[0] + b[1] * t, x, 1 + 2 * x, [0.0, 0.0], jac=lambda b: np.column_stack([np.ones(10), x])
    )
    assert np.allclose(r["coef"], [1, 2])
    assert nonlinear.start_exponential(x, np.exp(x))[1] == pytest.approx(1.0)
    pc = nonlinear.profile_ci(
        nonlinear.fit(lambda b, t: b[0] * t, x, 3 * x + 0.01 * R(7).normal(size=10), [1.0]), 0, n_grid=11
    )
    assert pc["ci"][0] < 3 < pc["ci"][1]
    assert nonlinear.logistic_growth([1.0, 1.0, 0.0], np.array([0.0]))[0] == 0.5


def test_mixed_predict():
    g = R(8)
    grp = np.repeat(np.arange(5), 4)
    X = np.ones((20, 1))
    y = 1 + g.normal(0, 1, 5)[grp] + g.normal(size=20)
    r = mixed.fit(X, y, grp)
    assert mixed.predict(r, X[:2], groups_new=[0, 99])[1] == pytest.approx(r["coef"][0])
    assert mixed.group_ols(lm.design(np.arange(20.0)), y, grp)["coef"].shape == (5, 2)


def test_nonparametric_edges():
    x = np.linspace(0, 1, 30)
    y = x**2
    assert nonparametric.epanechnikov_kernel(np.array([2.0]))[0] == 0.0
    assert nonparametric.tricube(np.array([0.0]))[0] == 1.0
    k = nonparametric.kernel_smoother(x, y, bandwidth=1e-9, degree=0)
    assert k["fitted"].shape == (30,)
    s = nonparametric.smoothing_spline(np.r_[x, x[10]], np.r_[y, 0.3], lam=1e-3)
    assert len(s["x"]) == 30
    assert len(s["fitted"]) == 31
    assert nonparametric.knn(x, y, [0.0], 1)[0] == 0.0


def test_multivariate_edges():
    g = R(9)
    X = g.normal(size=(20, 4))
    y = X[:, 0] + g.normal(size=20)
    assert multivariate.pca(X, scale=True)["scale"].shape == (4,)
    cv = multivariate.cv_components(X, y, 2, k=4, method="pcr")
    assert cv["best"] in (1, 2)
    b = multivariate.bayesian_linear(lm.add_constant(X), y, prior_mean=np.zeros(5))
    assert multivariate.bayesian_predict(b, lm.add_constant(X[:1]))["interval"].shape == (1, 2)


def test_models_and_datasets():
    assert len(models.anscombe()["y4"]) == 11
    assert models.hald()["X"].shape == (13, 4)
    assert models.contaminated(10, R(10), leverage=True)["x"][0] == 25.0
    assert callable(models.nonlinear_truth(5, R(11))["f"])
    assert datasets.available() == sorted(datasets.INFO)
    assert "concrete" in datasets.describe("concrete.csv")
    with pytest.raises(KeyError):
        datasets.path("nope.csv")
    assert datasets.path("enzyme.csv").is_file()
