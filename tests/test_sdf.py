from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize, stats

import aptests as apt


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
    p = np.array([apt.hj_distance(*_economy(1500, rng)[::-1]).test.pvalue for _ in range(300)])
    assert 0.05 <= (p < 0.10).mean() <= 0.16


def test_jagannathan_wang_test_rejects_a_wrong_sdf() -> None:
    rng = np.random.default_rng(13)
    f, r = _economy(1500, rng)
    r = r + np.linspace(-0.01, 0.01, r.shape[1])  # mispricing the SDF cannot absorb
    assert apt.hj_distance(r, f).test.pvalue < 1e-4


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
    lagged = apt.hj_distance(r, f, lags=2, bootstrap=49, rng=0).test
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
