from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import aptests as apt
from aptests.bayes import _inverse_wishart, _log_ml


def _zoo(t: int, seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Two factors with Sharpe ratio 0.3 that price 25 assets, then two useless ones."""
    rng = np.random.default_rng(seed)
    sd = np.array([0.04, 0.03])
    strong = 0.3 * sd + sd * rng.standard_normal((t, 2))
    r = strong @ rng.uniform(0.2, 1.6, (2, 25)) + 0.02 * rng.standard_normal((t, 25))
    return r, np.hstack([strong, 0.03 * rng.standard_normal((t, 2))])


def test_factors_that_price_the_assets_are_selected_and_useless_ones_keep_their_prior() -> None:
    r, f = _zoo(1200)
    res = apt.bryzgalova_huang_julliard(r, f, psi=20, draws=5000, rng=0)
    assert np.all(res.probabilities[:2] > 0.95)
    assert np.all(np.abs(res.probabilities[2:] - 0.5) < 0.15)  # the data say nothing about them
    assert np.all(res.risk_prices[:2] > 0.1) and np.all(np.abs(res.risk_prices[2:]) < 0.01)
    lo, hi = res.conf_int().T
    assert np.all(lo[:2] > 0) and np.all((lo[2:] < 0) & (hi[2:] > 0))
    assert res.sdf.mean() == pytest.approx(1.0) and res.sdf.shape == (1200,)


def test_a_smaller_psi_expects_less_of_the_factors_and_shrinks_their_prices() -> None:
    r, f = _zoo(600)
    small, large = (apt.bryzgalova_huang_julliard(r, f, psi=p, draws=2000, rng=0) for p in (1, 50))
    assert small.prior_sharpe < large.prior_sharpe
    assert np.all(np.abs(small.risk_prices[:2]) < np.abs(large.risk_prices[:2]))


def test_a_sparse_prior_lowers_every_inclusion_probability() -> None:
    r, f = _zoo(600)
    even = apt.bryzgalova_huang_julliard(r, f, draws=3000, rng=0)
    sparse = apt.bryzgalova_huang_julliard(r, f, prior_inclusion=(1, 9), draws=3000, rng=0)
    assert np.all(sparse.probabilities < even.probabilities)


def test_the_chain_is_reproducible_and_reports_its_draws() -> None:
    r, f = _zoo(300)
    a = apt.bryzgalova_huang_julliard(r, f, weighting="gls", intercept=False, draws=500, rng=4)
    assert a == apt.bryzgalova_huang_julliard(r, f, weighting="gls", intercept=False, draws=500, rng=4)
    assert a.inclusion_draws.shape == a.risk_price_draws.shape == (500, 4) and a.nobs == 300
    np.testing.assert_array_equal(a.probabilities, a.inclusion_draws.mean(axis=0))
    assert "Bryzgalova-Huang-Julliard" in a.summary() and "factor_3" in a.summary()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"psi": 0}, "psi must be a positive number"),
        ({"spike": 1.0}, "spike must be between 0 and 1"),
        ({"prior_inclusion": (1, 0)}, "prior_inclusion must be two positive numbers"),
        ({"prior_inclusion": (1, np.inf)}, "prior_inclusion must be two positive numbers"),
        ({"prior_inclusion": 2}, "prior_inclusion must be two positive numbers"),
        ({"weighting": "wls"}, "weighting must be"),
        ({"draws": 50}, "draws must be between 100"),
    ],
)
def test_bad_options_of_the_factor_selection_are_refused(options: dict, message: str) -> None:
    r, f = _zoo(120)
    with pytest.raises(ValueError, match=message):
        apt.bryzgalova_huang_julliard(r, f, **options)


def test_a_prior_inclusion_that_draws_weights_of_zero_or_one_gives_no_warnings() -> None:
    r, f = _zoo(120)  # Beta(0.01, 0.01) puts its draws at 0 or 1 in floating point
    a = apt.bryzgalova_huang_julliard(r, f, prior_inclusion=(0.01, 0.01), draws=500, rng=0)
    assert np.all((a.probabilities >= 0) & (a.probabilities <= 1))


def test_the_factor_selection_needs_more_periods_than_series_and_identified_factors() -> None:
    r, f = _zoo(120)
    with pytest.raises(ValueError, match="needs more periods"):
        apt.bryzgalova_huang_julliard(r[:30], f[:30])
    with pytest.raises(TypeError, match="draws must be an integer"):
        apt.bryzgalova_huang_julliard(r, f, draws=1000.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="two test assets"):
        apt.bryzgalova_huang_julliard(r[:, :1], f)


def test_reproduces_the_capm_versus_ff3_example_of_barillas_and_shanken() -> None:
    # Their Section 2: W = 9.14, T = 1044, one factor (Mkt), two excluded factors, a = 0.00097, k = 0.0037.
    log_bf = _log_ml(9.14, 1044, 1, 2, 0.00097, 0.0) - _log_ml(9.14, 1044, 1, 2, 0.00097, 0.0037)
    bf = np.exp(log_bf)
    assert bf == pytest.approx(0.13, abs=0.005)
    assert bf / (1 + bf) == pytest.approx(0.116, abs=0.001)


def _brute_force_bf(f: np.ndarray, r: np.ndarray, k: float, k0: float, n: int = 160) -> float:
    """ML(k0) / ML(k) by Gauss-Legendre quadrature over (alpha, beta, log sigma^2): one asset, one factor.

    Integrates the Gaussian likelihood against the priors directly (flat in beta and log sigma^2, which is
    |Sigma|^-1 for N = 1; alpha ~ N(0, k sigma^2)), independently of the closed form.
    """
    t = len(r)
    x = np.column_stack([np.ones(t), f])
    c = np.linalg.lstsq(x, r, rcond=None)[0]
    s0 = np.log(np.mean((r - x @ c) ** 2))
    nodes, weights = np.polynomial.legendre.leggauss(n)

    def grid(lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        return 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo), 0.5 * (hi - lo) * weights

    sr, sf, srr, sff, srf = r.sum(), f.sum(), r @ r, f @ f, r @ f

    def ssr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return srr - 2 * a * sr - 2 * b * srf + t * a * a + 2 * a * b * sf + b * b * sff

    b, wb = grid(c[1] - 2.5, c[1] + 2.5)
    s, ws = grid(s0 - 3.0, s0 + 3.0)
    top = -0.5 * t * s0 - 0.5 * t

    def ml(prior_k: float) -> float:
        if prior_k == 0.0:
            bb, ss = np.meshgrid(b, s, indexing="ij")
            dens = np.exp(-0.5 * t * ss - 0.5 * ssr(0.0, bb) / np.exp(ss) - top)
            return float(np.einsum("i,j,ij->", wb, ws, dens))
        a, wa = grid(c[0] - 3.0, c[0] + 3.0)
        aa, bb, ss = np.meshgrid(a, b, s, indexing="ij")
        v = np.exp(ss)
        dens = np.exp(-0.5 * t * ss - 0.5 * ssr(aa, bb) / v - top - 0.5 * aa * aa / (prior_k * v))
        dens /= np.sqrt(2 * np.pi * prior_k * v)
        return float(np.einsum("i,j,k,ijk->", wa, wb, ws, dens))

    return ml(k0) / ml(k)


@pytest.mark.parametrize(("alpha", "k0"), [(0.6, 0.0), (0.3, 0.05)])
def test_closed_form_matches_numerical_integration_of_the_priors(alpha: float, k0: float) -> None:
    rng = np.random.default_rng(4)
    f = 0.3 + 0.8 * rng.standard_normal(25)
    r = alpha + 0.9 * f + rng.standard_normal(25)
    res = apt.bayes_alpha_test(r, f, k=0.4, k0=k0)
    assert res.bayes_factor == pytest.approx(_brute_force_bf(f, r, 0.4, k0), rel=1e-6)


def test_wald_statistic_and_k_follow_the_definitions() -> None:
    rng = np.random.default_rng(1)
    f = 0.005 + 0.04 * rng.standard_normal((300, 2))
    r = 0.002 + f @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((300, 6))
    res = apt.bayes_alpha_test(r, f, sharpe_multiple=1.5)
    grs = apt.grs(r, f)
    assert res.wald == pytest.approx(grs.statistic * 6 * 300 / (300 - 6 - 2))
    assert res.max_sharpe == pytest.approx(1.5 * res.factor_sharpe)
    assert res.k == pytest.approx((res.max_sharpe**2 - res.factor_sharpe**2) / 6)


def test_bayes_factor_falls_as_the_wald_statistic_rises() -> None:
    log_bf = [
        _log_ml(w, 400, 1, 4, 0.003, 0.0) - _log_ml(w, 400, 1, 4, 0.003, 0.002) for w in (0, 2, 5, 10, 40)
    ]
    assert np.all(np.diff(log_bf) < 0)


def test_clear_mispricing_is_detected_and_prior_odds_only_move_the_posterior() -> None:
    rng = np.random.default_rng(2)
    f = 0.005 + 0.04 * rng.standard_normal((400, 1))
    base = f @ np.ones((1, 4)) + 0.02 * rng.standard_normal((400, 4))
    assert apt.bayes_alpha_test(base + 0.01, f).posterior_null < 1e-10
    even, skeptic = apt.bayes_alpha_test(base, f), apt.bayes_alpha_test(base, f, prior_null=0.2)
    assert skeptic.bayes_factor == pytest.approx(even.bayes_factor)
    assert skeptic.posterior_null < even.posterior_null


def test_validation() -> None:
    rng = np.random.default_rng(3)
    f, r = rng.standard_normal((50, 1)), rng.standard_normal((50, 3))
    with pytest.raises(ValueError, match="sharpe_multiple"):
        apt.bayes_alpha_test(r, f, sharpe_multiple=1.0)
    with pytest.raises(ValueError, match="k must be positive"):
        apt.bayes_alpha_test(r, f, k=0.0)
    with pytest.raises(ValueError, match="k0 must be smaller"):
        apt.bayes_alpha_test(r, f, k=0.1, k0=0.2)
    with pytest.raises(ValueError, match="prior_null"):
        apt.bayes_alpha_test(r, f, prior_null=1.0)


@pytest.mark.parametrize("option", ["sharpe_multiple", "k", "k0"])
def test_a_prior_of_nan_is_refused(option: str) -> None:
    rng = np.random.default_rng(0)
    f, r = 0.005 + 0.04 * rng.standard_normal((200, 1)), 0.04 * rng.standard_normal((200, 3))
    with pytest.raises(ValueError, match=option):
        apt.bayes_alpha_test(r, f, **{option: np.nan})


def test_numpy_numbers_are_accepted_and_true_or_false_refused_as_psi() -> None:
    f, r = _zoo(120)
    one = apt.bryzgalova_huang_julliard(r, f, psi=np.int64(2), draws=100, rng=0)
    assert one == apt.bryzgalova_huang_julliard(r, f, psi=2, draws=100, rng=0)
    with pytest.raises(TypeError, match="psi must be a number"):
        apt.bryzgalova_huang_julliard(r, f, psi=True, draws=100)


def test_the_inverse_wishart_draws_have_the_mean_and_variance_of_the_distribution() -> None:
    root = np.linalg.cholesky(np.array([[2.0, 0.5, 0.1], [0.5, 1.0, 0.3], [0.1, 0.3, 0.7]]))
    gen = np.random.default_rng(0)
    draws = np.array([_inverse_wishart(20, root, gen) for _ in range(20_000)])
    exact = stats.invwishart(df=20, scale=root @ root.T)
    np.testing.assert_allclose(draws.mean(axis=0), exact.mean(), atol=0.002)
    np.testing.assert_allclose(draws.var(axis=0), exact.var(), rtol=0.08)


def test_the_prior_variance_and_the_sharpe_multiple_are_two_ways_to_say_the_same() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((120, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((120, 8))
    a = apt.bayes_alpha_test(r, f, sharpe_multiple=1.7, prior_null=0.3)
    b = apt.bayes_alpha_test(r, f, k=a.k, prior_null=0.3)
    assert b.max_sharpe == pytest.approx(a.max_sharpe) == pytest.approx(1.7 * a.factor_sharpe)
    odds = a.bayes_factor * 0.3 / 0.7
    assert a.posterior_null == pytest.approx(odds / (1 + odds)) == pytest.approx(b.posterior_null)


def test_credible_intervals_are_quantiles_of_the_draws() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((120, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((120, 8))
    res = apt.bryzgalova_huang_julliard(r, f, draws=400, rng=0)
    np.testing.assert_allclose(
        res.conf_int(confidence_level=0.8),
        np.quantile(res.risk_price_draws, [0.1, 0.9], axis=0).T,
        rtol=1e-12,
    )


def test_the_prior_sharpe_ratio_uses_the_prior_share_of_factors_included() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((120, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((120, 8))
    res = apt.bryzgalova_huang_julliard(r, f, draws=100, rng=0, psi=2.0, prior_inclusion=(1.0, 9.0))
    rho = np.corrcoef(np.hstack([f, r]), rowvar=False)[2:, :2]
    rho = rho - rho.mean(axis=0)
    ratio = 2.0 * 0.1 * (rho**2).sum() / 8  # prior squared Sharpe ratio of the factors over the errors'
    top = r.mean(axis=0) @ np.linalg.solve(np.cov(r, rowvar=False), r.mean(axis=0))
    assert res.prior_sharpe == pytest.approx(np.sqrt(top * ratio / (1 + ratio)), rel=1e-10)
