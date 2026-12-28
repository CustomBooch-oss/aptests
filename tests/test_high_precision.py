"""Results where rounding error matters most, against 30-digit arithmetic (mpmath)."""

from __future__ import annotations

from typing import Any

import mpmath as mp
import numpy as np
import pytest

import aptests as apt
from aptests import _fixed_b
from aptests.identification import _clr_pvalue

mp.mp.dps = 30


def _saddle(weights: list[Any], x: Any) -> Any:
    """The minimum of log E exp(s Q) - s x - log s over 0 < s < 1 / (2 max w), by bisection."""
    low, high = mp.mpf(0), 1 / (2 * max(weights))
    for _ in range(110):
        s = (low + high) / 2
        falling = s == 0 or sum(w / (1 - 2 * w * s) for w in weights) - 1 / s < x
        low, high = (s, high) if falling else (low, s)
    return low


def upper_tail(weights: Any, x: float) -> Any:
    """P(Q > x) for Q the sum of w_i chi2(1): the inversion integral of E exp(s Q) exp(-s x) / s along a
    parabola through the saddle point, which passes the branch points 1 / (2 w_i) at a distance."""
    w, x = [mp.mpf(float(v)) for v in weights], mp.mpf(float(x))
    c = _saddle(w, x)

    def integrand(t: Any) -> Any:
        s = c * (1 + t * t + 1j * t)
        value = mp.exp(-s * x) / s * mp.fprod(mp.sqrt(1 / (1 - 2 * v * s)) for v in w)
        return (value * c * (2 * t + 1j)).imag

    end = mp.sqrt(100 / (c * x))
    near = 1 / (2 * max(w) * c) - 1  # for large x the saddle point is close to a branch point
    edges = {*mp.linspace(0, end, 9 + int(c * x * end / 3)), *(near * k for k in (1, 3, 9) if near * k < end)}
    return mp.quad(integrand, sorted(edges)) / mp.pi


def relative(got: float, exact: Any) -> float:
    return float(abs(mp.mpf(float(got)) / exact - 1))


def test_the_reference_equals_the_chi_square_distribution() -> None:
    for n, x in ((3, 5), (10, 120)):
        assert (
            relative(float(upper_tail([1.0] * n, x)), mp.gammainc(n / 2, x / 2, mp.inf, regularized=True))
            < 1e-12
        )


@pytest.mark.parametrize(
    "weights",
    [
        [1, 0.5, 0.25],
        [1, 0.9, 0.1, 0.01],
        np.linspace(1, 0.1, 10),
        [5, 0.1, 0.1, 0.1],
        [1, 1e-6],
        [1, *[0.01] * 12],
    ],
    ids=str,
)
def test_weighted_chi_square_probabilities_down_to_1e_100(weights: Any) -> None:
    for multiple in (0.5, 8, 20, 35, 100, 450):  # of the largest weight
        x = multiple * max(weights)
        assert relative(apt.weighted_chi2_sf(x, weights), upper_tail(weights, x)) < 1e-8, x


def test_the_weighted_chi_square_has_no_jump_where_the_method_changes() -> None:
    weights = np.linspace(1, 0.2, 6)
    p = np.array([apt.weighted_chi2_sf(x, weights) for x in np.linspace(8, 16, 400)])
    assert p[0] > 0.01 > p[-1] and np.ptp(np.diff(np.log(p))) < 1e-3


@pytest.mark.parametrize(
    ("statistic", "rank", "n"), [(3.0, 5.0, 10), (12.0, 0.5, 4), (25.0, 40.0, 24), (8.0, 1e4, 9)]
)
def test_the_conditional_likelihood_ratio_p_value(statistic: float, rank: float, n: int) -> None:
    # CLR > c exactly when Z1 / c + Z2 / (c + rank) > 1, with Z1 chi2(1) and Z2 chi2(n - 1)
    exact = upper_tail([1 / statistic, *[1 / (statistic + rank)] * (n - 1)], 1.0)
    assert relative(_clr_pvalue(statistic, rank, n), exact) < 1e-7


@pytest.mark.parametrize(("t", "lags"), [(40, 4), (40, 20)])
def test_fixed_b_t_tests_against_the_exact_distribution(t: int, lags: int) -> None:
    """t^2 > c is Z^2 - c * sum of lambda_j X_j^2 > 0, a quadratic form in normal variables."""
    eigenvalues = [mp.mpf(float(v)) for v in _fixed_b._eigenvalues(t, float(lags + 1)) if v > 1e-14]
    for statistic in (1.0, 4.0, 9.0):

        def integrand(u: Any, w: float = statistic) -> Any:
            s = mp.mpf(1) / 4 + 1j * u
            logs = mp.log(1 - 2 * s) + sum(mp.log(1 + 2 * w * v * s) for v in eigenvalues)
            return (mp.exp(-logs / 2) / s).real

        exact = mp.quad(integrand, [0, 1, 4, 16, 64, 256, 4096]) / mp.pi
        got = _fixed_b.sf(statistic, 1, lags, t)
        assert abs(got - float(exact)) < 0.004  # drawn 10,000 times


def _exact(x: np.ndarray) -> Any:
    return mp.matrix([[mp.mpf(float(v)) for v in row] for row in np.atleast_2d(x)])


def _grs(r: np.ndarray, f: np.ndarray) -> Any:
    """The statistic of Gibbons, Ross and Shanken in 30-digit arithmetic."""
    (t, n), k = r.shape, f.shape[1]
    x, y = _exact(np.column_stack([np.ones(t), f])), _exact(r)
    inverse = (x.T * x) ** -1
    coef = inverse * (x.T * y)
    e = y - x * coef
    alpha = coef[0, :].T
    w = (alpha.T * mp.lu_solve(e.T * e, alpha))[0] / inverse[0, 0]
    return w * (t - n - k) / n


@pytest.mark.parametrize("spread", [1.0, 1e-2, 1e-4])
def test_grs_with_nearly_collinear_assets_and_factors(spread: float) -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((60, 2))
    f[:, 1] = f[:, 0] + spread * f[:, 1]
    r = f[:, :1] + 0.02 * rng.standard_normal((60, 4))
    r[:, 3] = r[:, 2] + spread * r[:, 3]
    assert relative(apt.grs(r, f).statistic, _grs(r, f)) < 1e-6


def test_tiny_p_values_of_the_f_and_chi_square_tests() -> None:
    rng = np.random.default_rng(1)
    f = 0.005 + 0.04 * rng.standard_normal((300, 1))
    r = 0.03 + f + 0.01 * rng.standard_normal((300, 5))
    test = apt.grs(r, f)
    n, d = (mp.mpf(v) for v in test.df)
    exact = mp.betainc(d / 2, n / 2, 0, d / (d + n * mp.mpf(test.statistic)), regularized=True)
    assert test.pvalue < 1e-100 and relative(test.pvalue, exact) < 1e-9
    robust = apt.grs(r - 0.026, f, robust=True, fixed_b=False)
    exact = mp.gammainc(mp.mpf(5) / 2, mp.mpf(robust.statistic) / 2, mp.inf, regularized=True)
    assert 1e-300 < robust.pvalue < 1e-20 and relative(robust.pvalue, exact) < 1e-9


def test_premia_with_nearly_collinear_betas() -> None:
    rng = np.random.default_rng(2)
    f = 0.005 + 0.04 * rng.standard_normal((80, 2))
    b = rng.uniform(0.5, 1.5, (2, 6))
    b[1] = b[0] + 1e-3 * b[1]
    r = f @ b + 1e-6 * rng.standard_normal((80, 6))
    x, y = _exact(np.column_stack([np.ones(80), f])), _exact(r)
    betas = ((x.T * x) ** -1 * (x.T * y))[1:, :].T
    z = mp.matrix(6, 3)
    for i in range(6):
        z[i, 0], z[i, 1], z[i, 2] = 1, betas[i, 0], betas[i, 1]
    mean = mp.matrix([mp.fsum(y[:, i]) / 80 for i in range(6)])
    exact = mp.lu_solve(z.T * z, z.T * mean)
    got = apt.fama_macbeth(r, f).risk_premia
    np.testing.assert_allclose(got, [float(v) for v in exact], rtol=1e-7, atol=1e-10)
