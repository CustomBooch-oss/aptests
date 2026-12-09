"""Comparing two factor models on the same test assets."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ._common import Array, TestResult, check_lags, check_same_index, paired
from .two_pass import _long_run, fama_macbeth

__all__ = ["rsquared_test"]


def _rsquared_influence(f: Array, r: Array, weighting: str, intercept: bool) -> tuple[float, Array]:
    """Cross-sectional R^2 of a two-pass regression and its influence function, one row per period."""
    t, n = r.shape
    mu_r = r.mean(axis=0)
    rc, fc = r - mu_r, f - f.mean(axis=0)
    v_f_inv = np.linalg.inv(fc.T @ fc / t)
    betas = (rc.T @ fc / t) @ v_f_inv
    eps = rc - fc @ betas.T
    gls = weighting == "gls"
    w = np.linalg.inv(rc.T @ rc / t) if gls else np.eye(n)
    x = np.hstack([np.ones((n, 1)), betas]) if intercept else betas
    gamma = np.linalg.solve(x.T @ w @ x, x.T @ w @ mu_r)
    e = mu_r - x @ gamma
    ones = np.ones(n)
    e0 = mu_r - ones * float(ones @ w @ mu_r) / float(ones @ w @ ones) if intercept else mu_r

    # Envelope theorem: Q = e'We moves with the mean returns, the betas and (GLS) the estimated W.
    def influence(err: Array, slopes: Array | None) -> tuple[float, Array]:
        q = float(err @ w @ err)
        u = rc @ (w @ err)
        h = 2.0 * u
        if slopes is not None:
            h = h - 2.0 * (eps @ (w @ err)) * (fc @ (v_f_inv @ slopes))
        if gls:
            h = h - (u**2 - q)
        return q, h

    q, h_q = influence(e, gamma[1:] if intercept else gamma)
    q0, h_q0 = influence(e0, None)
    return 1.0 - q / q0, -h_q / q0 + q * h_q0 / q0**2


def rsquared_test(
    test_assets: ArrayLike,
    factors1: ArrayLike,
    factors2: ArrayLike,
    *,
    weighting: Literal["ols", "gls"] = "ols",
    intercept: bool = True,
    lags: int = 0,
    dropna: bool = False,
) -> TestResult:
    r"""Test whether two factor models have the same cross-sectional \(R^2\) (Kan, Robotti and Shanken 2013).

    Both models are fitted by :func:`fama_macbeth` with the same ``weighting`` and ``intercept``.

    **Nested models** (every column of one factor set is a column of the other): the two
    population \(R^2\) are equal exactly when the risk premia of the extra factors are zero, so the
    test is the Wald test of those premia with the misspecification-robust covariance, which is
    \(\chi^2\) with one degree of freedom per extra factor.

    **Non-nested models**: \(z = (\hat\rho^2_A - \hat\rho^2_B) / \mathrm{se}\), where the standard
    error comes from the influence functions of the two sample \(R^2\) (estimated betas, mean returns
    and, for GLS, the weight matrix), with ``lags`` Newey-West lags. \(z\) is standard normal when
    the \(R^2\) are equal and at least one model is misspecified. If both models price the assets
    exactly, or the factors they do not share have zero premia in both, the statistic's
    distribution is not normal; Kan, Robotti and Shanken test those cases first.

    A positive statistic in the non-nested case means the first model has the higher \(R^2\).
    """
    check_same_index(factors1, factors2, "factors1", "factors2")
    fa, r = paired(factors1, test_assets, "factors1", "test_assets", dropna)
    fb, r_b = paired(factors2, test_assets, "factors2", "test_assets", dropna)
    if r.shape != r_b.shape or not np.array_equal(r, r_b):
        raise ValueError("with dropna=True, factors1 and factors2 must be missing in the same periods")
    check_lags(lags)
    a_in_b = [any(np.array_equal(fa[:, i], fb[:, j]) for j in range(fb.shape[1])) for i in range(fa.shape[1])]
    b_in_a = [any(np.array_equal(fb[:, j], fa[:, i]) for i in range(fa.shape[1])) for j in range(fb.shape[1])]
    both = np.hstack([fa, fb])
    both = (both - both.mean(axis=0)) / np.where(both.std(axis=0) > 0, both.std(axis=0), 1.0)
    rank = np.linalg.matrix_rank
    if rank(both) == rank(both[:, : fa.shape[1]]) == rank(both[:, fa.shape[1] :]):
        raise ValueError(
            "factors1 and factors2 are collinear: they span the same factors and have the same R-squared"
        )

    if all(a_in_b) or all(b_in_a):
        larger, extra = (factors2, b_in_a) if all(a_in_b) else (factors1, a_in_b)
        res = fama_macbeth(
            test_assets, larger, weighting=weighting, intercept=intercept, lags=lags, dropna=dropna
        )
        idx = np.flatnonzero(~np.asarray(extra)) + int(intercept)
        g = res.risk_premia[idx]
        stat = float(g @ np.linalg.solve(res.cov["misspecification_robust"][np.ix_(idx, idx)], g))
        return TestResult(
            "Nested R-squared test",
            stat,
            float(stats.chi2.sf(stat, len(idx))),
            "chi2",
            (float(len(idx)),),
            "the extra factors have zero premia: the models have the same cross-sectional R-squared",
        )

    for factors in (factors1, factors2):  # fama_macbeth's input checks (identification, GLS needs T > N)
        fama_macbeth(test_assets, factors, weighting=weighting, intercept=intercept, dropna=dropna)
    r2_a, h_a = _rsquared_influence(fa, r, weighting, intercept)
    r2_b, h_b = _rsquared_influence(fb, r, weighting, intercept)
    d = h_a - h_b
    se = float(np.sqrt(_long_run(d[:, None], lags)[0, 0] / r.shape[0]))
    if se <= 1e-12 * max(1.0, abs(r2_a), abs(r2_b)):
        raise ValueError(
            "the R-squared difference has no sampling variation: both models price the assets exactly"
        )
    z = (r2_a - r2_b) / se
    return TestResult(
        "Non-nested R-squared test",
        z,
        float(2.0 * stats.norm.sf(abs(z))),
        "normal",
        (),
        "the two models have the same cross-sectional R-squared",
    )
