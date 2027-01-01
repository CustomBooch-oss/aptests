from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import linalg, optimize, stats

import aptests as apt
from aptests import _bootstrap, _chi2, sdf


def test_hj_distance_bootstrap_of_a_long_sample_equals_the_distance_of_each_resample() -> None:
    rng = np.random.default_rng(5)  # 6,000 periods of 10 assets are summed in two parts
    f = 0.04 * rng.standard_normal((6_000, 1))
    r = 1.005 + f @ rng.uniform(0.5, 1.5, (1, 10)) + 0.03 * rng.standard_normal((6_000, 10))

    def moments(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return x.T @ np.hstack([np.ones((len(y), 1)), y - f.mean(axis=0)]) / len(y), x.T @ x / len(y)

    def fit(d: np.ndarray, g: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
        lam = np.linalg.solve(d.T @ np.linalg.solve(g, d), d.T @ np.linalg.solve(g, target))
        e = d @ lam - target
        return lam, 6_000 * float(e @ np.linalg.solve(g, e))

    d, g = moments(r, f)
    lam, stat = fit(d, g, np.ones(10))
    rows = _bootstrap.Resamples(6_000, 99, 0, np.random.default_rng(1), 11)
    draws = [fit(*moments(r[ix], f[ix]), d @ lam)[1] for ix in rows]
    test = apt.hj_distance(r, f, bootstrap=99, rng=1).test
    assert test.statistic == pytest.approx(stat)
    assert test.pvalue == (1 + np.sum(np.array(draws) >= stat)) / 100 and 0.02 < test.pvalue < 0.98


@pytest.mark.parametrize(("n", "x"), [(1, 3.0), (5, 7.3), (30, 40.0), (3, 0.01), (2, 60.0)])
def test_weighted_chi2_with_unit_weights_is_chi2(n: int, x: float) -> None:
    assert apt.weighted_chi2_sf(x, [1.0] * n) == pytest.approx(stats.chi2.sf(x, n), abs=1e-10)


def test_weighted_chi2_matches_simulation() -> None:
    rng = np.random.default_rng(2)
    w = np.array([2.5, 1.0, 0.4, 0.05])
    q = (rng.standard_normal((1_000_000, 4)) ** 2) @ w
    for x in (0.5, 3.0, 8.0, 15.0):
        p = (q > x).mean()
        assert apt.weighted_chi2_sf(x, w) == pytest.approx(p, abs=4 * np.sqrt(p * (1 - p) / len(q)))


def test_weighted_chi2_edge_cases() -> None:
    assert apt.weighted_chi2_sf(-1.0, [1.0, 2.0]) == 1.0
    assert apt.weighted_chi2_sf(0.5, [0.0, 0.0]) == 0.0
    assert apt.weighted_chi2_sf(2.0, [0.0, 1.0]) == pytest.approx(stats.chi2.sf(2.0, 1), abs=1e-10)


def _economy(t: int, rng: np.random.Generator, n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Gross returns that a linear SDF m = 1 - 3 f prices exactly in population."""
    mu, sd, lam0, lam1 = 0.01, 0.05, 1.0, -3.0
    e_m = lam0 + lam1 * mu
    e_mf = lam0 * mu + (sd**2 + mu**2) * lam1
    b = rng.uniform(0.5, 1.5, n)
    a = (1 - e_mf * b) / e_m
    f = mu + sd * rng.standard_normal((t, 1))
    return f, a + f @ b[None, :] + 0.03 * rng.standard_normal((t, n))


def test_distance_and_lambdas_solve_the_minimisation() -> None:
    rng = np.random.default_rng(11)
    f = 0.01 + 0.05 * rng.standard_normal((400, 1))
    r = 1.005 + f @ rng.uniform(0.5, 1.5, (1, 8)) + 0.03 * rng.standard_normal((400, 8))
    res = apt.hj_distance(r, f)
    y = np.hstack([np.ones((400, 1)), f])
    g = r.T @ r / 400

    m = r.T @ y / 400

    def objective(lam: np.ndarray) -> float:
        err = m @ lam - 1.0
        return float(err @ np.linalg.solve(g, err))

    def gradient(lam: np.ndarray) -> np.ndarray:
        return 2 * m.T @ np.linalg.solve(g, m @ lam - 1.0)

    # exact gradient: without it old scipy's BFGS stops about 1e-5 short
    best = optimize.minimize(objective, np.zeros(2), jac=gradient, method="BFGS", options={"gtol": 1e-12})
    assert res.distance == pytest.approx(np.sqrt(best.fun), rel=1e-7)
    np.testing.assert_allclose(res.params, best.x, rtol=1e-5)
    assert res.weights.shape == (8 - 1 - 1,)
    assert res.test.statistic == pytest.approx(400 * res.distance**2)


def test_jagannathan_wang_test_has_roughly_correct_size() -> None:
    rng = np.random.default_rng(12)
    p = np.array([apt.hj_distance(*_economy(1500, rng)[::-1], bootstrap=0).test.pvalue for _ in range(300)])
    assert 0.05 <= (p < 0.10).mean() <= 0.16


def test_jagannathan_wang_test_rejects_a_wrong_sdf() -> None:
    rng = np.random.default_rng(13)
    f, r = _economy(1500, rng)
    r = r + np.linspace(-0.01, 0.01, r.shape[1])  # mispricing the SDF cannot absorb
    assert apt.hj_distance(r, f, bootstrap=0).test.pvalue < 1e-4


def test_prices_and_validation() -> None:
    rng = np.random.default_rng(14)
    f, r = _economy(300, rng)
    same = apt.hj_distance(r, f, prices=np.ones(8))
    assert same.distance == pytest.approx(apt.hj_distance(r, f).distance)
    with pytest.raises(ValueError, match="one entry per asset"):
        apt.hj_distance(r, f, prices=np.ones(3))
    with pytest.raises(ValueError, match="N > K \\+ 1"):
        apt.hj_distance(r[:, :2], f)


def test_bootstrap_hj_test_has_roughly_correct_size_and_rejects_a_wrong_sdf() -> None:
    rng = np.random.default_rng(14)
    null = [apt.hj_distance(*_economy(300, rng)[::-1], bootstrap=99, rng=s).test.pvalue for s in range(80)]
    assert np.mean(np.array(null) < 0.10) <= 0.2
    f, r = _economy(300, rng)
    wrong = apt.hj_distance(r + np.linspace(-0.006, 0.006, 8), f, bootstrap=99, rng=0).test
    assert wrong.pvalue == 1 / 100
    assert wrong.distribution == "block bootstrap, 99 draws"
    lagged = apt.hj_distance(r, f, lags=2, bootstrap=99, rng=0).test
    assert lagged.statistic == apt.hj_distance(r, f, lags=2).test.statistic


def test_misspecification_robust_errors_of_the_sdf_coefficients_match_the_jackknife() -> None:
    rng = np.random.default_rng(12)
    t = 800
    f = 0.01 + 0.05 * rng.standard_normal((t, 2))
    r = (
        1.005
        + 0.01 * rng.standard_normal(8)
        + f @ rng.uniform(0.5, 1.5, (2, 8))
        + 0.03 * rng.standard_normal((t, 8))
    )
    res = apt.hj_distance(r, f)
    keep = np.ones(t, dtype=bool)
    loo = []
    for i in range(t):
        keep[i] = False
        d_, g_ = (
            r[keep].T @ np.hstack([np.ones((t - 1, 1)), f[keep]]) / (t - 1),
            r[keep].T @ r[keep] / (t - 1),
        )
        loo.append(np.linalg.solve(d_.T @ np.linalg.solve(g_, d_), d_.T @ np.linalg.solve(g_, np.ones(8))))
        keep[i] = True
    d = np.asarray(loo) - np.mean(loo, axis=0)
    jackknife = np.sqrt(np.diag((t - 1) / t * d.T @ d))
    np.testing.assert_allclose(res.std_errors(), jackknife, rtol=0.03)
    assert np.all(res.std_errors("robust") < res.std_errors())  # misspecified: robust alone is too small
    assert res.conf_int().shape == (3, 2)
    with pytest.raises(ValueError, match="misspecification_robust"):
        res.std_errors("shanken")


def _priced(t: int, rng: np.random.Generator, n: int = 8, b: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Excess returns that m = 1 - b (f - Ef) prices exactly in population: E[R] = cov(R, f) b."""
    mu, sd = 0.006, 0.045
    beta = rng.uniform(0.5, 1.5, n)
    f = mu + sd * rng.standard_normal((t, 1))
    return beta * sd**2 * b + (f - mu) @ beta[None, :] + 0.03 * rng.standard_normal((t, n)), f


def _misspecified(seed: int, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = 0.006 + 0.045 * rng.standard_normal((300, k))
    noise = 0.03 * rng.standard_normal((300, 8))
    return 0.003 * rng.standard_normal(8) + f @ rng.uniform(0.3, 1.5, (k, 8)) + noise, f


def _weighted_sdf(r: np.ndarray, f: np.ndarray, p: np.ndarray, weighting: str, intercept: bool) -> np.ndarray:
    """The sdf_gmm estimate with every sample moment weighted by the observation weights p."""
    rc, fc = r - p @ r, f - p @ f
    d = (rc * p[:, None]).T @ fc
    x = np.hstack([np.ones((r.shape[1], 1)), d]) if intercept else d
    w = np.linalg.inv((rc * p[:, None]).T @ rc) if weighting == "gls" else np.eye(r.shape[1])
    return np.linalg.solve(x.T @ w @ x, x.T @ w @ (p @ r))


@pytest.mark.parametrize("weighting", ["ols", "gls"])
@pytest.mark.parametrize("intercept", [True, False])
def test_misspecification_robust_sdf_errors_are_the_variance_of_the_numerical_influence_functions(
    weighting: str, intercept: bool
) -> None:
    r, f = _misspecified(21)
    t, eps = r.shape[0], 1e-6
    res = apt.sdf_gmm(r, f, weighting=weighting, intercept=intercept)
    base = np.full(t, 1 / t)
    # influence of observation i: derivative of the estimate along (1 - eps) p + eps delta_i
    psi = np.array(
        [
            (_weighted_sdf(r, f, (1 - eps) * base + eps * one, weighting, intercept) - res.params) / eps
            for one in np.eye(t)
        ]
    )
    np.testing.assert_allclose(res.std_errors(), np.sqrt(np.diag(psi.T @ psi)) / t, rtol=1e-4)
    assert not np.allclose(res.std_errors("robust"), res.std_errors(), rtol=1e-3)


@pytest.mark.parametrize("intercept", [True, False])
def test_robust_sdf_errors_and_j_match_the_textbook_gmm_formulas(intercept: bool) -> None:
    # Cochrane (2005, ch. 11 and 13): moments [R_t m_t - alpha; f_t - mu], a = [d'(W = I), 0; 0, I].
    r, f = _misspecified(22)
    t, n = r.shape
    k = f.shape[1]
    res = apt.sdf_gmm(r, f, intercept=intercept)
    p = k + int(intercept)
    b, mu = res.params[int(intercept) :], f.mean(axis=0)
    u = np.hstack([r * (1 - (f - mu) @ b)[:, None] - (res.params[0] if intercept else 0.0), f - mu])
    u = u - u.mean(axis=0)
    s = u.T @ u / t
    d = (r - r.mean(axis=0)).T @ (f - mu) / t
    x = np.hstack([np.ones((n, 1)), d]) if intercept else d
    jac = np.block([[-x, np.outer(r.mean(axis=0), b)], [np.zeros((k, p)), -np.eye(k)]])
    a = np.block([[x.T, np.zeros((p, k))], [np.zeros((k, n)), np.eye(k)]])
    inv = np.linalg.inv(a @ jac)
    np.testing.assert_allclose(res.cov["robust"], (inv @ a @ s @ a.T @ inv.T / t)[:p, :p], rtol=1e-10)
    proj = (np.eye(n + k) - jac @ inv @ a)[:n]
    j = t * res.pricing_errors @ np.linalg.pinv(proj @ s @ proj.T, rcond=1e-10) @ res.pricing_errors
    assert res.test.statistic == pytest.approx(j, rel=1e-8)
    assert res.test.df == (n - p, 1 / t)


def test_gmm_sdf_tests_have_roughly_correct_size() -> None:
    rng = np.random.default_rng(23)
    j, t_b = [], []
    for _ in range(400):
        r, f = _priced(600, rng)
        res = apt.sdf_gmm(r, f, intercept=False)
        j.append(res.test.pvalue)
        t_b.append((res.params[0] - 3.0) / res.std_errors("robust")[0])
    assert 0.02 <= np.mean(np.array(j) < 0.05) <= 0.09
    assert 0.02 <= np.mean(np.abs(t_b) > 1.96) <= 0.09


def test_gmm_sdf_rejects_mispricing_and_reports_premia() -> None:
    rng = np.random.default_rng(24)
    r, f = _priced(600, rng)
    res = apt.sdf_gmm(r, f)
    assert res.risk_premia == pytest.approx(f.var() * res.params[1:])
    assert res.names == ["alpha", "factor_0"]
    assert "GMM J test" in res.summary()
    assert apt.sdf_gmm(r + np.linspace(-0.01, 0.01, 8), f).test.pvalue < 1e-4
    assert apt.sdf_gmm(r, f, lags=3).test.statistic != res.test.statistic


@pytest.mark.parametrize("weights", [[1.0, 2.0], [0.1, 5.0], [1.0, 1.0, 3.0], [0.01, 0.02, 10.0]])
def test_weighted_chi2_is_accurate_and_quiet_for_small_statistics(weights: list[float]) -> None:
    w = np.array(weights)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for x in (1e-8, 1e-6, 1e-4, 1e-2, 0.3, 1.0):
            p = apt.weighted_chi2_sf(x * w.max(), w)
            # sum w Z^2 lies between w_min and w_max times a chi2(n)
            n = len(w)
            assert stats.chi2.sf(x * w.max() / w.min(), n) <= p <= stats.chi2.sf(x, n)
    # Ruben's series (lower tail) and Imhof's inversion (upper tail) agree where they meet
    xs = np.linspace(0.5, 3.0, 26) * w.sum()
    p = np.array([apt.weighted_chi2_sf(x, w) for x in xs])
    assert np.all(np.diff(p) < 0) and np.max(np.abs(np.diff(p, 2))) < 0.02


def test_sdf_gmm_refuses_samples_too_short_for_its_j_test() -> None:
    rng = np.random.default_rng(6)
    f = 0.04 * rng.standard_normal((8, 1))
    r = f @ rng.uniform(0.5, 1.5, (1, 10)) + 0.02 * rng.standard_normal((8, 10))
    with pytest.raises(ValueError, match="T > N for its J test"):
        apt.sdf_gmm(r, f)
    assert apt.sdf_gmm(r[:, :7], f).test.df == (5, 1 / 8)


def _gross_panel(seed: int, t: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """Gross returns on 12 assets priced by a strong factor, with mispricing, and a useless factor."""
    rng = np.random.default_rng(seed)
    f = 0.008 + 0.04 * rng.standard_normal((t, 1))
    r = 1.004 + 1.2 * f @ rng.uniform(0.6, 1.4, (1, 12)) + 0.02 * rng.standard_normal((t, 12))
    return r + rng.uniform(-0.002, 0.002, 12), np.c_[f, rng.standard_normal(t)]


def test_factor_selection_drops_the_least_significant_factor_until_the_rest_pass_bonferroni() -> None:
    r, f = _gross_panel(3)
    res = apt.hj_factor_selection(r, f, confidence_level=0.9)
    keep, steps = [0, 1], []
    while keep:  # the procedure by hand, from hj_distance
        t = apt.hj_distance(r, f[:, keep]).tstats("misspecification_robust")[1:]
        steps.append(dict(zip([f"factor_{j}" for j in keep], t, strict=True)))
        weak = [i for i, v in enumerate(t) if 2 * stats.norm.sf(abs(v)) > 0.1 / 2]
        if not weak:
            break
        keep.pop(min(weak, key=lambda i: abs(t[i])))
    assert res.kept == [f"factor_{j}" for j in keep] == ["factor_0"]
    assert res.dropped == ["factor_1"] and res.threshold == pytest.approx(0.05)
    assert [list(s) for s in res.steps] == [list(s) for s in steps]
    np.testing.assert_allclose(
        [v for s in res.steps for v in s.values()], [v for s in steps for v in s.values()]
    )
    assert res.hj_distance is not None and res.hj_distance.names == ["const", "factor_0"]
    frame = res.to_frame()
    assert list(frame["kept"]) == [True, False] and frame.loc["factor_1", "dropped_at_step"] == 1


def test_factor_selection_can_drop_every_factor_and_checks_the_level() -> None:
    rng = np.random.default_rng(5)
    r = 1.005 + 0.03 * rng.standard_normal((300, 8))
    res = apt.hj_factor_selection(r, rng.standard_normal((300, 2)))
    assert res.kept == [] and res.hj_distance is None and len(res.dropped) == 2
    assert "Kept: none" in res.summary()
    with pytest.raises(ValueError, match="confidence_level must be between 0 and 1"):
        apt.hj_factor_selection(r, rng.standard_normal((300, 2)), confidence_level=1.5)


def test_factor_selection_refuses_factors_with_the_same_name() -> None:
    rng = np.random.default_rng(0)
    f = pd.DataFrame(rng.standard_normal((200, 2)), columns=["a", "a"])
    with pytest.raises(ValueError, match="distinct names"):
        apt.hj_factor_selection(1 + 0.02 * rng.standard_normal((200, 5)), f)


def test_weighted_chi2_tail_does_not_depend_on_the_units_of_the_weights() -> None:
    w = np.array([2.767, 1.815, 1.535, 1.026, 0.492, 0.1236])
    draws = np.random.default_rng(0).standard_normal((200_000, 6)) ** 2 @ w
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for x in (5.0, 30.0, 126.6):
            for scale in 10.0 ** np.arange(-12, 13, 2):
                p = apt.weighted_chi2_sf(x * scale, w * scale)
                assert p == pytest.approx(apt.weighted_chi2_sf(x, w), rel=1e-6, abs=1e-12)
                assert p == pytest.approx(np.mean(draws > x), abs=0.005)


@pytest.mark.parametrize("shift", [1.0, 1e3, 1e7])
def test_a_constant_added_to_a_factor_changes_only_the_constant_of_the_sdf(shift: float) -> None:
    r, f = _gross_panel(0)
    g = f.copy()
    g[:, -1] += shift
    a, b = apt.hj_distance(r, f), apt.hj_distance(r, g)
    assert b.test.statistic == pytest.approx(a.test.statistic, rel=1e-6)
    np.testing.assert_allclose(b.params[1:], a.params[1:], rtol=1e-6)
    np.testing.assert_allclose(b.std_errors()[1:], a.std_errors()[1:], rtol=1e-6)
    assert b.params[0] == pytest.approx(a.params[0] - shift * a.params[-1], rel=1e-6)


def _anomalies(t: int = 600, h: int = 12, seed: int = 1) -> np.ndarray:
    """Correlated long-short portfolio returns with small means, like characteristic portfolios."""
    rng = np.random.default_rng(seed)
    return (
        0.002 * rng.standard_normal(h) + 0.02 * rng.standard_normal((t, h)) @ rng.uniform(0.1, 1, (h, h)) / 3
    )


def test_kns_coefficients_minimise_the_penalised_hj_distance_and_pricing_errors() -> None:
    x = _anomalies()
    res = apt.kozak_nagel_santosh(x, kappa=0.3)
    mu, s = x.mean(axis=0), np.cov(x, rowvar=False)
    g = np.trace(s) / (0.3**2 * len(x))
    assert res.gamma == pytest.approx(g, rel=1e-12)
    b = res.params
    for gradient in (  # of eqs. 26 and 27, which have the same minimum
        -2 * s @ (mu - s @ b) + 2 * g * s @ b,
        -2 * (mu - s @ b) + 2 * g * b,
    ):
        assert np.abs(gradient).max() < 1e-10 * np.abs(mu).max()
    np.testing.assert_allclose(
        res.cov["posterior"], np.linalg.inv(s + g * np.eye(len(mu))) / len(x), rtol=1e-10
    )
    np.testing.assert_allclose(res.sdf, 1 - (x - mu) @ res.params, rtol=1e-12)
    assert res.rsquared == pytest.approx(1 - np.sum((mu - s @ b) ** 2) / (mu @ mu), rel=1e-12)
    assert res.kappa_grid is None and res.cross_validated_rsquared is None
    assert res.std_errors() == pytest.approx(np.sqrt(np.diag(res.cov["posterior"])))


def test_kns_l2_sdf_does_not_depend_on_the_rotation_into_principal_components() -> None:
    x = _anomalies()
    raw, pcs = apt.kozak_nagel_santosh(x), apt.kozak_nagel_santosh(x, pcs=True)
    assert raw.kappa == pcs.kappa and pcs.names[:2] == ["PC1", "PC2"]
    np.testing.assert_allclose(pcs.sdf, raw.sdf, rtol=1e-9)


@pytest.mark.parametrize("pcs", [False, True])
def test_kns_sparse_sdf_is_the_elastic_net_of_scikit_learn_with_that_many_factors(pcs: bool) -> None:
    from sklearn.linear_model import ElasticNet

    x = _anomalies()
    res = apt.kozak_nagel_santosh(x, n_factors=4, pcs=pcs)
    b, active = res.params, res.params != 0
    assert active.sum() == 4
    if pcs:
        q = np.linalg.eigh(np.cov(x, rowvar=False))[1][:, ::-1]
        x = x @ (q * np.sign(q.sum(axis=0)))
    mu, s = x.mean(axis=0), np.cov(x, rowvar=False)
    d, q = np.linalg.eigh(s)
    root, y = (q * np.sqrt(d)) @ q.T, q @ (q.T @ mu / np.sqrt(d))
    grad = -2 * root @ (y - root @ b) + 2 * res.gamma * b  # the L1 penalty from the active coefficients
    g1 = float(np.mean(-grad[active] / np.sign(b[active])))
    assert np.all(np.abs(grad[~active]) <= g1 * (1 + 1e-9))
    h = len(mu)  # scikit-learn: (1/2h)|y - Xb|^2 + alpha rho |b|_1 + alpha (1 - rho)/2 |b|^2
    en = ElasticNet(
        alpha=(g1 / 2 + res.gamma) / h, l1_ratio=g1 / 2 / (g1 / 2 + res.gamma), fit_intercept=False
    )
    en.set_params(tol=1e-14, max_iter=100_000)
    np.testing.assert_allclose(en.fit(root, y).coef_, b, atol=1e-8 * np.abs(b).max())
    with pytest.raises(ValueError, match="no standard errors"):
        res.std_errors()
    assert "4 nonzero coefficients" in res.summary()
    h = linalg.hadamard(64)  # three tied portfolios: no step of the path has one coefficient
    tied = 0.005 + 0.015 * h[:, 1:4] + 0.001 * h[:, [8, 16, 32]]
    assert " 0 nonzero coefficients" in apt.kozak_nagel_santosh(tied, kappa=0.4, n_factors=1).summary()


def test_kns_chooses_kappa_by_the_out_of_sample_r2_of_consecutive_blocks() -> None:
    x = _anomalies()
    grid = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
    res = apt.kozak_nagel_santosh(x, kappa=grid, folds=4)
    expected = np.zeros(len(grid))
    for block in np.array_split(np.arange(len(x)), 4):
        train, test = np.delete(x, block, axis=0), x[block]
        m1, s1, m2, s2 = train.mean(0), np.cov(train, rowvar=False), test.mean(0), np.cov(test, rowvar=False)
        for i, k in enumerate(grid):
            b = np.linalg.solve(s1 + np.trace(s1) / (k * k * len(train)) * np.eye(len(m1)), m1)
            expected[i] += (1 - np.sum((m2 - s2 @ b) ** 2) / (m2 @ m2)) / 4
    np.testing.assert_allclose(res.cross_validated_rsquared, expected, rtol=1e-10)
    assert res.kappa == grid[np.argmax(expected)]
    np.testing.assert_array_equal(res.kappa_grid, grid)
    default = apt.kozak_nagel_santosh(x)
    assert (
        len(default.cross_validated_rsquared) == 100
        and default.rsquared > default.cross_validated_rsquared.max()
    )


def test_kns_drops_incomplete_periods_with_dropna_and_names_the_portfolios() -> None:
    x = pd.DataFrame(_anomalies(), columns=[f"anomaly {i}" for i in range(12)])
    holed = x.copy()
    holed.iloc[[5, 40], 3] = np.nan
    res = apt.kozak_nagel_santosh(holed, kappa=0.3, dropna=True)
    assert (res.nobs, res.n_dropped) == (598, 2) and res.names[0] == "anomaly 0"
    np.testing.assert_allclose(res.params, apt.kozak_nagel_santosh(x.drop(index=[5, 40]), kappa=0.3).params)
    with pytest.raises(ValueError, match="dropna=True"):
        apt.kozak_nagel_santosh(holed)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"folds": 1}, "folds must be an integer of at least 2"),
        ({"folds": True}, "folds must be an integer"),
        ({"n_factors": 0}, "n_factors must be an integer from 1"),
        ({"n_factors": 13}, "n_factors must be an integer from 1"),
        ({"kappa": -1.0}, "kappa must be positive"),
        ({"kappa": [0.1, np.nan]}, "kappa must be positive"),
        ({"folds": 2}, "more periods in each estimation sample than portfolios"),
        ({"pcs": "no"}, "pcs must be True or False"),
    ],
)
def test_kns_refuses_options_it_cannot_use(options: dict, message: str) -> None:
    with pytest.raises((ValueError, TypeError), match=message):
        apt.kozak_nagel_santosh(_anomalies(t=24), **options)


def test_factor_selection_refuses_prices_in_another_order_and_shrinkage_runs_on_one_portfolio() -> None:
    rng = np.random.default_rng(0)
    f = pd.DataFrame(0.005 + 0.04 * rng.standard_normal((200, 2)), columns=["m", "s"])
    g = 1 + f.to_numpy() @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((200, 6))
    gross = pd.DataFrame(g, columns=list("ABCDEF"))
    prices = pd.Series(np.linspace(0.9, 1.1, 6), index=list("ABCDEF"))
    apt.hj_factor_selection(gross, f, prices=prices)
    with pytest.raises(ValueError, match="prices is not in the order of the test_assets"):
        apt.hj_factor_selection(gross, f, prices=prices[::-1])
    one = apt.kozak_nagel_santosh(f[["m"]], kappa=0.3, pcs=True)
    assert abs(one.params[0]) == pytest.approx(abs(apt.kozak_nagel_santosh(f[["m"]], kappa=0.3).params[0]))


def test_weighted_chi2_sf_is_zero_far_beyond_the_range_of_floats() -> None:
    assert apt.weighted_chi2_sf(1e18, [1.0, 0.5, 1e-3]) == 0.0


def test_dependent_moments_do_not_reach_the_andrews_covariance_through_rounding() -> None:
    from aptests._hac import long_run

    rng = np.random.default_rng(0)
    h = rng.standard_normal((120, 4)) @ rng.standard_normal((4, 7))
    h -= h.mean(axis=0)
    noisy = h + 1e-11 * rng.standard_normal(h.shape)  # the rounding error of another machine
    np.testing.assert_allclose(long_run(noisy, "andrews"), long_run(h, "andrews"), rtol=1e-8, atol=1e-10)


def test_principal_components_have_loadings_with_a_positive_sum() -> None:
    rng = np.random.default_rng(0)
    r = 0.01 + 0.05 * rng.standard_normal((120, 1)) + 0.03 * rng.standard_normal((120, 5))
    res = apt.kozak_nagel_santosh(r, pcs=True, kappa=1.0)
    assert np.corrcoef(res.sdf, r.mean(axis=1))[0, 1] < 0 < res.params[0]  # the first one is their average
    _, q = np.linalg.eigh(np.cov(r, rowvar=False))
    q = q[:, ::-1] * np.sign(q[:, ::-1].sum(axis=0))
    np.testing.assert_allclose(res.params, apt.kozak_nagel_santosh(r @ q, kappa=1.0).params, rtol=1e-8)


def test_kns_takes_one_factor_two_kappas_and_blocks_of_two_periods() -> None:
    r = 0.005 + 0.04 * np.random.default_rng(0).standard_normal((60, 4))
    one = apt.kozak_nagel_santosh(r, n_factors=1, kappa=0.5)
    assert (one.params != 0).sum() == 1
    zeros = [n for n, b in zip(one.names, one.params, strict=True) if b == 0]
    assert len(zeros) == 3 and not any(name in one.summary() for name in zeros)
    two = apt.kozak_nagel_santosh(r, kappa=[0.1, 1.0])
    assert len(two.cross_validated_rsquared) == 2
    apt.kozak_nagel_santosh(r, kappa=[0.1, 1.0], folds=30)
    with pytest.raises(ValueError, match="at least 2 periods in each block"):
        apt.kozak_nagel_santosh(r, kappa=[0.1, 1.0], folds=31)


def test_weighted_chi2_sf_is_one_far_below_the_mean_however_unequal_the_weights() -> None:
    rng = np.random.default_rng(0)
    for _ in range(40):
        w = np.sort(np.exp(rng.uniform(-17, 0, int(rng.integers(5, 40)))))[::-1]
        p = np.array([apt.weighted_chi2_sf(x, w) for x in w[0] * np.logspace(-6, 2, 40)])
        assert (np.diff(p) <= 0).all()
        for x in w[0] * np.logspace(-6, -2, 9):  # each weighted square alone must be below x
            assert 1 - apt.weighted_chi2_sf(x, w) <= np.prod(stats.chi2.cdf(x / w, 1)) + 1e-12


@pytest.mark.parametrize("x, weights", [(1.0, [1e-200, 1e200]), (1e-300, [1e-300, 1e300])])
def test_weighted_chi2_sf_is_one_when_the_largest_weight_dominates(x: float, weights: list[float]) -> None:
    assert apt.weighted_chi2_sf(x, weights) == 1.0


@pytest.mark.parametrize("size", [(300, 250), (900, 600), (2500, 1500)])
def test_weighted_chi2_with_hundreds_of_weights_is_the_convolution_of_two_chi_squares(
    size: tuple[int, int],
) -> None:
    """With 1,000 weights it returned 0.5 whatever x was, and hj_distance that p-value for as many stocks."""
    from scipy import integrate, stats

    n1, n2 = size
    weights = np.r_[np.ones(n1), np.full(n2, 0.4)]
    mean, sd = weights.sum(), np.sqrt(2 * (weights**2).sum())
    for k in (-2.0, -0.5, 0.0, 0.7, 1.6, 4.0):
        x = mean + k * sd
        low, high = stats.chi2.ppf([1e-15, 1 - 1e-15], n2)
        exact = integrate.quad(
            lambda y, x=x: stats.chi2.sf(x - 0.4 * y, n1) * stats.chi2.pdf(y, n2),
            *(low, high),
            epsabs=1e-13,
            limit=400,
        )[0]
        assert apt.weighted_chi2_sf(x, weights) == pytest.approx(exact, abs=1e-11)


def test_sdf_gmm_refuses_a_copy_of_an_asset() -> None:
    """The copy counted in the degrees of freedom of the J test."""
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((240, 8))
    with pytest.raises(ValueError, match="test_assets are collinear"):
        apt.sdf_gmm(np.column_stack([r, r[:, 0]]), f)


def test_kns_sparse_sdf_takes_the_weakest_penalty_when_a_portfolio_leaves_the_path_and_returns() -> None:
    from sklearn.linear_model import lars_path

    g = np.random.default_rng(421)
    h = int(g.integers(5, 16))
    x = 0.005 + 0.03 * g.standard_normal((60, 3)) @ g.standard_normal((3, h))
    x = x + 0.02 * g.standard_normal((60, h))
    res = apt.kozak_nagel_santosh(x, n_factors=3, kappa=0.5)
    mu, s = x.mean(axis=0), np.cov(x, rowvar=False)
    d, q = np.linalg.eigh(s)
    stacked = np.vstack([(q * np.sqrt(d)) @ q.T, np.sqrt(res.gamma) * np.eye(h)])
    y = np.concatenate([q @ ((q.T @ mu) / np.sqrt(d)), np.zeros(h)])
    path = lars_path(stacked, y, method="lasso")[2].T
    first, last = np.flatnonzero((path != 0).sum(axis=1) == 3)[[0, -1]]
    assert np.abs(path[first] - path[last]).max() > 0.05 * np.abs(path[last]).max()
    np.testing.assert_allclose(res.params, path[last], atol=1e-8 * np.abs(path[last]).max())


@pytest.mark.parametrize("n", [100, 5000])
@pytest.mark.parametrize("quantile", [0.1, 0.5, 0.9])
def test_imhof_quadrature_equals_chi2_with_many_weights(n: int, quantile: float) -> None:
    x = float(stats.chi2.ppf(quantile, n))
    assert _chi2._imhof(x, np.ones(n)) == pytest.approx(1 - quantile, abs=1e-12)


def test_net_returns_that_are_all_positive_are_not_taken_for_gross_ones() -> None:
    rng = np.random.default_rng(0)
    f, bills = 0.04 * rng.standard_normal((120, 1)), 0.003 + 0.001 * rng.random((120, 4))
    with pytest.raises(ValueError, match="does not look like gross returns"):
        apt.hj_distance(bills, f)


def test_kns_takes_the_last_step_with_fewer_factors_when_none_has_that_many(monkeypatch) -> None:
    path = np.array([[0.0, 0, 0, 0], [1, 0, 0, 0], [1, 2, 0, 0], [1, 3, 0, 0], [1, 3, 1, 1]])
    monkeypatch.setattr(sdf, "lars_path", lambda x, y: (None, path))
    got = sdf._kns_fit(np.ones(4), np.eye(4), 0.1, 3)
    np.testing.assert_array_equal(got, path[3])


def test_kns_names_a_block_without_mean_returns_unless_kappa_is_given() -> None:
    rng = np.random.default_rng(0)
    x = 0.01 + 0.04 * rng.standard_normal((240, 1)) + 0.02 * rng.standard_normal((240, 6))
    zeros, demeaned = x.copy(), x.copy()
    zeros[:80] = 0
    demeaned[80:160] -= demeaned[80:160].mean(axis=0)
    with pytest.raises(ValueError, match=r"zero in periods 0 to 79 .* leave those periods out or give kappa"):
        apt.kozak_nagel_santosh(zeros)
    with pytest.raises(ValueError, match="zero in periods 80 to 159"):
        apt.kozak_nagel_santosh(demeaned)
    assert np.isfinite(apt.kozak_nagel_santosh(zeros, kappa=0.1).rsquared)


@pytest.mark.parametrize("x", [[5.0], np.array([5.0]), "5", None, 5j, np.inf])
def test_weighted_chi2_sf_refuses_an_x_that_is_not_one_number(x: object) -> None:
    with pytest.raises(ValueError, match="x must be a finite number"):
        apt.weighted_chi2_sf(x, [1.0, 0.5])


@pytest.mark.parametrize("weights", ["12", ["1", "2"]])
def test_weighted_chi2_sf_refuses_weights_as_text(weights: object) -> None:
    with pytest.raises(TypeError, match="weights must be numbers, not text"):
        apt.weighted_chi2_sf(1.0, weights)


@pytest.mark.parametrize("x", [5, np.int64(5), np.float32(5), np.array(5.0)])
def test_weighted_chi2_sf_takes_any_kind_of_single_number(x: object) -> None:
    assert apt.weighted_chi2_sf(x, [1, 0.5]) == apt.weighted_chi2_sf(5.0, [1.0, 0.5])
