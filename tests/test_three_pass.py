from __future__ import annotations

import numpy as np
import pytest

import aptests as apt


def _omitted(rng: np.random.Generator, n: int = 100, t: int = 600) -> tuple[np.ndarray, np.ndarray, float]:
    """Assets on 3 latent factors with premia; one observed factor, a noisy proxy of the first two.
    Returns the assets, the factor and its true premium (its projection on the latent premia)."""
    lam = np.array([0.006, 0.003, 0.004])
    beta = rng.uniform(0.2, 1.5, (3, n))
    v = 0.04 * rng.standard_normal((t, 3))
    r = 0.001 + lam @ beta + v @ beta + 0.03 * rng.standard_normal((t, n))
    eta = np.array([1.0, -0.5, 0.0])
    g = v @ eta + 0.01 * rng.standard_normal(t)
    return r, g, float(eta @ lam)


def test_giglio_xiu_recovers_the_premium_of_a_noisy_factor_when_factors_are_omitted() -> None:
    rng = np.random.default_rng(51)
    covered, est = [], []
    for _ in range(150):
        r, g, truth = _omitted(rng)
        res = apt.giglio_xiu(r, g)
        lo, hi = res.conf_int()[1]
        covered.append(lo <= truth <= hi)
        est.append(res.risk_premia[1] - truth)
        assert res.n_components == 3
    assert 0.88 <= np.mean(covered) <= 0.99
    assert abs(np.mean(est)) < 0.2 * np.std(est)
    # Fama-MacBeth on the observed factor alone is biased here (it omits the third factor).
    fm = [apt.fama_macbeth(*_omitted(np.random.default_rng(s))[:2]).risk_premia[1] for s in range(20)]
    gx = [apt.giglio_xiu(*_omitted(np.random.default_rng(s))[:2]).risk_premia[1] for s in range(20)]
    truth = _omitted(np.random.default_rng(0))[2]
    assert abs(np.mean(gx) - truth) < abs(np.mean(fm) - truth)


def test_giglio_xiu_options_summary_and_validation() -> None:
    r, g, _ = _omitted(np.random.default_rng(52), n=30, t=200)
    res = apt.giglio_xiu(r, g, n_components=2)
    assert res.n_components == 2 and res.names == ["const", "factor_0"]
    assert "Giglio-Xiu" in res.summary() and res.cov["robust"][0, 1] == 0.0
    assert apt.giglio_xiu(r, g, lags=3).std_errors().shape == (2,)
    with pytest.raises(ValueError, match="at least 20 test assets"):
        apt.giglio_xiu(r[:, :10], g)
    with pytest.raises(ValueError, match="n_components must be between"):
        apt.giglio_xiu(r, g, n_components=0)
    with pytest.raises(TypeError, match="n_components must be an integer"):
        apt.giglio_xiu(r, g, n_components=2.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="constant"):
        apt.giglio_xiu(np.column_stack([r, np.full(200, 0.01)]), g)


def test_principal_component_methods_accept_more_assets_than_periods() -> None:
    r, g, truth = _omitted(np.random.default_rng(53), n=300, t=240)
    res = apt.giglio_xiu(r, g)
    assert res.n_components == 3 and abs(res.tstats()[1] - truth / res.std_errors()[1]) < 3
    check = apt.residual_factor_check(r, g)
    assert check.eigenvalues.shape == (300,) and 0 < check.share < check.raw_share < 1


def test_rsquared_is_nan_when_the_mean_returns_do_not_differ() -> None:
    rng = np.random.default_rng(0)
    f = 0.04 * rng.standard_normal((200, 1))
    r = f @ rng.uniform(0.5, 1.5, (1, 30)) + 0.02 * rng.standard_normal((200, 30))
    assert np.isnan(apt.giglio_xiu(r - r.mean(axis=0), f, n_components=1).rsquared)


def test_n_minus_one_components_would_fit_the_mean_returns_exactly_and_are_refused() -> None:
    r, g, _ = _omitted(np.random.default_rng(0), n=20, t=120)
    with pytest.raises(ValueError, match="between 1 and 18: at most T - 1 and N - 2"):
        apt.giglio_xiu(r, g, n_components=19)
    assert apt.giglio_xiu(r, g, n_components=18).risk_premia.shape == (2,)


def test_giglio_xiu_uses_no_more_components_than_the_test_assets_allow() -> None:
    rng = np.random.default_rng(0)
    v = 0.005 + 0.04 * rng.standard_normal((200, 3))
    r = v @ rng.standard_normal((3, 30))  # combinations of three assets: one component is left
    assert apt.giglio_xiu(r, v[:, :1]).n_components == 1
    with pytest.raises(ValueError, match="between 1 and 1"):
        apt.giglio_xiu(r, v[:, :1], n_components=2)


def test_giglio_xiu_counts_copied_test_assets_once() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((200, 1))
    r = f @ rng.uniform(0.5, 1.5, (1, 5)) + 0.02 * rng.standard_normal((200, 5))
    res = apt.giglio_xiu(np.tile(r, 5), f)
    assert res.n_components <= 3 and np.all(res.std_errors() > 1e-6)
    with pytest.raises(ValueError, match="between 1 and 3"):
        apt.giglio_xiu(np.tile(r, 5), f, n_components=4)
    funds = apt.giglio_xiu(r @ rng.dirichlet(np.ones(5), 25).T, f)  # 25 portfolios of the 5
    assert funds.n_components <= 3 and np.all(funds.std_errors() > 1e-6)
    twenty = 0.03 * rng.standard_normal((21, 20))
    with pytest.raises(ValueError, match="between 1 and 18"):
        apt.giglio_xiu(np.tile(twenty, 2), rng.standard_normal((21, 1)), n_components=20)
    with pytest.raises(ValueError, match="at least 3 test assets that are not combinations"):
        apt.giglio_xiu(np.tile(r[:, :2], 10), f)


def test_one_strong_component_is_counted_as_one() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 1))
    r = f @ rng.uniform(0.5, 1.5, (1, 60)) + 0.02 * rng.standard_normal((240, 60))
    assert apt.giglio_xiu(r, f).n_components == 1


def test_giglio_xiu_lags_add_the_newey_west_autocovariances_of_the_influence_function() -> None:
    r, g, _ = _omitted(np.random.default_rng(52), n=30, t=200)
    t, n = r.shape
    rc, gc = r - r.mean(0), (g - g.mean())[:, None]
    v = np.sqrt(t) * np.linalg.svd(rc.T / np.sqrt(n * t))[2][:3]
    x = np.column_stack([np.ones(n), rc.T @ v.T / t])
    gamma = np.linalg.lstsq(x, r.mean(0), rcond=None)[0]
    eta = np.linalg.solve(v @ v.T, v @ gc).T
    h = ((gc.T - eta @ v) * (v.T @ np.linalg.solve(v @ v.T / t, gamma[1:]))).T + v.T @ eta.T
    extra = sum((1 - j / 4) * 2 * (h[j:, 0] @ h[:-j, 0]) / t for j in (1, 2, 3)) / t
    cov = [apt.giglio_xiu(r, g, n_components=3, lags=lags).cov["robust"][1, 1] for lags in (0, 3)]
    assert cov[1] - cov[0] == pytest.approx(extra, rel=1e-9)


def test_giglio_xiu_takes_the_best_number_of_factors_from_one_on() -> None:
    rng = np.random.default_rng(0)
    q = np.linalg.qr(rng.standard_normal((60, 21)) - 0.0)[0]
    q = np.linalg.qr(np.c_[np.ones(60), q])[0][:, 1:22]
    a = np.linalg.qr(rng.standard_normal((30, 21)))[0]
    size = np.r_[1.0, 0.95, np.full(19, 0.42)]
    r = 0.01 * rng.uniform(0.5, 1.5, 30) + 0.04 * (q * np.sqrt(size)) @ a.T
    eig = np.sort(size)[::-1]
    phi = 0.5 * np.median(eig[:20]) * (np.log(30) + np.log(60)) * (30**-0.5 + 60**-0.5)
    want = min(range(1, 20), key=lambda j: eig[j] + j * phi)
    assert want == 2 and eig[0] < eig[want] + want * phi  # the criterion itself is lowest at none
    assert apt.giglio_xiu(r, q[:, :1]).n_components == want
