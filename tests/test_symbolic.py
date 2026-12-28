"""Misspecification-robust standard errors derived by computer algebra, in exact arithmetic.

An estimate is a function of the sample means of the returns, the factors and their products. SymPy
differentiates the published formula of the estimate with respect to each of those means, with the data as
fractions, so nothing is rounded and no derivative is worked out by hand. By the delta method, the variance
follows from the derivatives. aptests has the same derivatives as formulas in matrices, some of them long.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
import sympy as sp
from sympy.polys.matrices import DomainMatrix

import aptests as apt

T, N, K = 30, 4, 2


def _data() -> tuple[np.ndarray, np.ndarray]:
    """Returns the model does not price, in whole thousandths."""
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((T, K))
    r = 0.01 * np.arange(N) + f @ rng.uniform(0.5, 1.5, (K, N)) + 0.02 * rng.standard_normal((T, N))
    return np.round(r, 3), np.round(f, 3)


Matrix = DomainMatrix  # of fractions of polynomials in x, which keeps every step short
Estimate = Callable[[Matrix, Matrix], list[Matrix]]
X = sp.Symbol("x")
FRACTIONS = sp.QQ.frac_field(X)


def _matrix(rows: list[list[sp.Expr]]) -> Matrix:
    return DomainMatrix.from_Matrix(sp.Matrix(rows)).convert_to(FRACTIONS)


ONE, EYE = _matrix([[1]] * N), DomainMatrix.eye(N, FRACTIONS)


def _delta_method(estimate: Estimate, r: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The estimates and their standard errors. ``estimate`` takes the means of z = (R, f) and of zz'."""
    z = [[sp.Rational(Fraction(str(v))) for v in row] for row in np.round(np.hstack([r, f]), 3)]
    p = len(z[0])
    m1 = [sum(row[i] for row in z) / T for i in range(p)]
    m2 = [[sum(row[i] * row[j] for row in z) / T for j in range(p)] for i in range(p)]

    def at(a: list[sp.Expr], b: list[list[sp.Expr]]) -> list[sp.Expr]:
        parts = estimate(_matrix([[v] for v in a]), _matrix(b))
        return [v for part in parts for v in part.to_Matrix()]

    influence: Any = 0.0
    for i, j in itertools.chain(
        ((i, None) for i in range(p)), itertools.combinations_with_replacement(range(p), 2)
    ):
        a, b = list(m1), [list(row) for row in m2]  # one of the means moves by x
        if j is None:
            a[i] += X
            off = [row[i] - m1[i] for row in z]
        else:
            b[i][j] = b[j][i] = m2[i][j] + X
            off = [row[i] * row[j] - m2[i][j] for row in z]
        slopes = [float(sp.diff(v, X).subs(X, 0)) for v in at(a, b)]
        influence = influence + np.outer([float(v) for v in off], slopes)
    return np.array([float(v) for v in at(m1, m2)]), np.sqrt((influence**2).mean(axis=0) / T)


def _regression(y: Matrix, x: Matrix, w: Matrix) -> Matrix:
    return (x.transpose() * w * x).inv() * x.transpose() * w * y


def _covariances(m1: Matrix, m2: Matrix) -> tuple[Matrix, Matrix, Matrix, Matrix]:
    """The mean returns, V_R, cov(R, f) and V_f."""
    v = m2 - m1 * m1.transpose()
    return m1[:N, :], v[:N, :N], v[:N, N:], v[N:, N:]


@pytest.mark.parametrize("weighting", ["ols", "gls"])
def test_fama_macbeth_premia_and_rsquared(weighting: str) -> None:
    r, f = _data()

    def estimate(m1: Matrix, m2: Matrix) -> list[Matrix]:
        mean, v_r, v_rf, v_f = _covariances(m1, m2)
        x, w = ONE.hstack(v_rf * v_f.inv()), v_r.inv() if weighting == "gls" else EYE
        gamma = _regression(mean, x, w)
        e, e0 = mean - x * gamma, mean - ONE * _regression(mean, ONE, w)
        unexplained = (e.transpose() * w * e) * (e0.transpose() * w * e0).inv()
        return [gamma, _matrix([[1]]) - unexplained]

    values, errors = _delta_method(estimate, r, f)
    res = apt.fama_macbeth(r, f, weighting=weighting)
    np.testing.assert_allclose(res.risk_premia, values[:-1], rtol=1e-10)
    np.testing.assert_allclose(res.std_errors("misspecification_robust"), errors[:-1], rtol=1e-10)
    np.testing.assert_allclose([res.rsquared, res.rsquared_std_error], [values[-1], errors[-1]], rtol=1e-10)


@pytest.mark.parametrize("weighting", ["ols", "gls"])
def test_sdf_gmm(weighting: str) -> None:
    r, f = _data()

    def estimate(m1: Matrix, m2: Matrix) -> list[Matrix]:
        mean, v_r, v_rf, _ = _covariances(m1, m2)
        w = v_r.inv() if weighting == "gls" else EYE
        return [_regression(mean, ONE.hstack(v_rf), w)]

    values, errors = _delta_method(estimate, r, f)
    res = apt.sdf_gmm(r, f, weighting=weighting)
    np.testing.assert_allclose(res.params, values, rtol=1e-10)
    np.testing.assert_allclose(res.std_errors("misspecification_robust"), errors, rtol=1e-10)


def test_hj_distance() -> None:
    r, f = _data()

    def estimate(m1: Matrix, m2: Matrix) -> list[Matrix]:
        d = m1[:N, :].hstack(m2[:N, N:])
        return [_regression(ONE, d, m2[:N, :N].inv())]

    values, errors = _delta_method(estimate, 1 + r, f)
    res = apt.hj_distance(1 + r, f, bootstrap=0)
    np.testing.assert_allclose(res.params, values, rtol=1e-7)
    np.testing.assert_allclose(res.std_errors("misspecification_robust"), errors, rtol=1e-7)
