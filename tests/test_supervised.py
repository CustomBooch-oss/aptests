from __future__ import annotations

import warnings

import numpy as np
import pytest

import aptests as apt

LAM = np.array([0.005, 0.003])


def _weak(rng: np.random.Generator, n: int = 200, t: int = 240) -> tuple[np.ndarray, np.ndarray]:
    """Assets on a strong factor and on a weak one that only a tenth of them load on, and the two factors
    (traded: their means are the premia)."""
    beta = np.column_stack([rng.normal(1.0, 0.5, n), np.where(np.arange(n) < n // 10, 1.0, 0.0)])
    f = LAM + np.array([0.04, 0.03]) * rng.standard_normal((t, 2))
    return f @ beta.T + 0.04 * rng.standard_normal((t, n)), f


def _by_hand(r: np.ndarray, g: np.ndarray, p: int, q: int) -> tuple[np.ndarray, np.ndarray]:
    """Algorithm 3 in the paper's own notation, with a full SVD, and the covariance of Theorem 2."""
    t = len(r)
    mean, x, gd = r.mean(0), (r - r.mean(0)).T, (g - g.mean(0)).T
    premia, fitted, vg = np.zeros(g.shape[1]), np.zeros_like(gd), np.zeros(t)
    for _ in range(p):
        corr = np.array([[abs(np.corrcoef(xi, gi)[0, 1]) for gi in gd] for xi in x]).max(axis=1)
        pick = np.argsort(-corr)[:q]
        u, s, vt = np.linalg.svd(x[pick], full_matrices=False)
        v = np.sqrt(t) * vt[0]
        gamma, eta, beta = np.sqrt(t) / s[0] * (u[:, 0] @ mean[pick]), gd @ v / t, x @ v / t
        premia, fitted, vg = premia + eta * gamma, fitted + np.outer(eta, v), vg + gamma * v
        mean, x, gd = mean - beta * gamma, x - np.outer(beta, v), gd - np.outer(eta, v)
    h = gd * vg + fitted
    return premia, h @ h.T / t**2


def test_supervised_pca_is_algorithm_3_with_the_covariance_of_theorem_2() -> None:
    r, f = _weak(np.random.default_rng(1), n=60, t=100)
    for q in (12, 60):
        res = apt.supervised_pca(r, f, n_components=3, n_selected=q)
        premia, cov = _by_hand(r, f, 3, q)
        np.testing.assert_allclose(res.risk_premia, premia, rtol=1e-9)
        np.testing.assert_allclose(res.cov["robust"], cov, rtol=1e-9)


def test_selecting_every_asset_gives_the_principal_components_of_all_the_assets() -> None:
    r, f = _weak(np.random.default_rng(2), n=40)
    res = apt.supervised_pca(r, f, n_components=3, n_selected=40)
    _, _, vt = np.linalg.svd((r - r.mean(0)).T, full_matrices=False)
    np.testing.assert_allclose(np.abs(res.latent_factors.T @ vt[:3].T) / np.sqrt(240), np.eye(3), atol=1e-8)


def test_supervised_pca_recovers_a_weak_factors_premium_that_principal_components_miss() -> None:
    err, pca, z = [], [], []
    for seed in range(60):
        r, f = _weak(np.random.default_rng(seed))
        g = f + 0.01 * np.random.default_rng(1000 + seed).standard_normal(f.shape)
        res = apt.supervised_pca(r, g, n_components=2, n_selected=20)
        err.append(res.risk_premia[1] - LAM[1])
        pca.append(apt.giglio_xiu(r, g, n_components=1).risk_premia[2] - LAM[1])
        z.append(err[-1] / res.std_errors()[1])
    assert abs(np.mean(err)) < 0.0007 < 0.002 < abs(np.mean(pca))
    assert np.mean(np.abs(z) < 1.96) > 0.85


def test_cross_validation_chooses_few_components_and_the_same_ones_every_time() -> None:
    r, f = _weak(np.random.default_rng(3))
    a, b = apt.supervised_pca(r, f), apt.supervised_pca(r, f)
    assert 2 <= a.n_components <= 5 and (a.n_components, a.n_selected) == (b.n_components, b.n_selected)
    np.testing.assert_array_equal(a.risk_premia, b.risk_premia)
    fixed = apt.supervised_pca(r, f, n_components=a.n_components, n_selected=a.n_selected)
    np.testing.assert_array_equal(a.risk_premia, fixed.risk_premia)


def test_sdf_weights_are_the_mean_variance_weights_of_the_latent_factors() -> None:
    r, f = _weak(np.random.default_rng(4))
    res = apt.supervised_pca(r, f, n_components=2)
    port = r @ res.sdf_weights
    # the portfolio b'r is a combination of the latent factors, with variance b'E[r]
    coef = np.linalg.lstsq(res.latent_factors, port - port.mean(), rcond=None)[0]
    np.testing.assert_allclose(res.latent_factors @ coef, port - port.mean(), atol=1e-9)
    assert port.var() == pytest.approx(port.mean(), rel=1e-9)


def test_omitted_factor_check_compares_portfolios_formed_in_the_first_half() -> None:
    r, f = _weak(np.random.default_rng(5), t=241)
    res = apt.omitted_factor_check(r, f, n_components=2, n_selected=20)
    weights = apt.supervised_pca(r[:120], f[:120], n_components=2, n_selected=20).sdf_weights
    latent = r[120:] @ weights
    model = f[120:] @ np.linalg.solve(np.cov(f[:120].T), f[:120].mean(0))
    assert (res.nobs_train, res.nobs) == (120, 241)
    assert res.latent_sharpe == pytest.approx(latent.mean() / latent.std(), rel=1e-9)
    assert res.model_sharpe == pytest.approx(model.mean() / model.std(), rel=1e-9)
    assert res.test.statistic == pytest.approx(apt.sharpe_test(latent, model).statistic, rel=1e-6)


def test_omitted_factor_check_finds_a_missing_priced_factor() -> None:
    rng = np.random.default_rng(6)
    f = np.array([0.005, 0.012]) + 0.04 * rng.standard_normal((1200, 2))
    r = f @ rng.normal([1.0, 0.0], 0.5, (100, 2)).T + 0.04 * rng.standard_normal((1200, 100))
    missing = apt.omitted_factor_check(r, f[:, :1])
    assert missing.latent_sharpe > missing.model_sharpe and missing.test.pvalue < 0.01
    assert apt.omitted_factor_check(r, f).test.pvalue > 0.05


@pytest.mark.parametrize("call", [apt.supervised_pca, apt.omitted_factor_check])
def test_supervised_methods_refuse_bad_settings_and_degenerate_data_without_warnings(call) -> None:
    r, f = _weak(np.random.default_rng(7), n=30, t=120)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for bad, message in [
            ({"n_components": 0}, "n_components must be between"),
            ({"n_selected": 31}, "n_selected must be between"),
        ]:
            with pytest.raises(ValueError, match=message):
                call(r, f, **bad)
        with pytest.raises(TypeError, match="n_selected must be an integer"):
            call(r, f, n_selected=10.0)
        with pytest.raises(ValueError, match="at least 20 test assets"):
            call(r[:, :10], f)
        with pytest.raises(ValueError, match="constant"):
            call(np.column_stack([r, np.full(120, 0.01)]), f)
        with pytest.raises(ValueError, match="only 2 components"):
            call(f @ np.random.default_rng(8).normal(size=(2, 30)), f, n_components=4, n_selected=20)
        twice = call(np.column_stack([r, r[:, 0], f[:, 0]]), f)  # duplicates and a factor are fine
        assert all(np.isfinite(v).all() for v in vars(twice).values() if isinstance(v, float | np.ndarray))
        a, b = call(r, f), call(100 * r, 100 * f)
        assert (a.n_components, a.n_selected) == (b.n_components, b.n_selected)


def test_omitted_factor_check_refuses_portfolios_it_cannot_form_in_one_half() -> None:
    r, f = _weak(np.random.default_rng(9), n=30, t=120)
    late, same, stopped = f.copy(), f.copy(), r.copy()
    late[:60, 1], same[:60, 1], stopped[60:] = 0.0, f[:60, 0], 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="first half of the sample, factors column 1 is constant"):
            apt.omitted_factor_check(r, late)
        with pytest.raises(ValueError, match="first half of the sample, factors are collinear"):
            apt.omitted_factor_check(r, same)
        with pytest.raises(ValueError, match="constant"):
            apt.omitted_factor_check(stopped, f)


def test_latent_factors_have_the_same_signs_in_every_order_of_the_assets() -> None:
    rng = np.random.default_rng(0)
    v = 0.01 + 0.04 * rng.standard_normal((240, 3))
    r = v @ rng.standard_normal((3, 60)) + 0.02 * rng.standard_normal((240, 60))
    first = apt.supervised_pca(r, v[:, :1], n_components=3, n_selected=20)
    for _ in range(5):
        again = apt.supervised_pca(r[:, rng.permutation(60)], v[:, :1], n_components=3, n_selected=20)
        np.testing.assert_allclose(again.latent_factors, first.latent_factors, rtol=1e-6, atol=1e-9)
