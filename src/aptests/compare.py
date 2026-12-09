"""Comparing two factor models on the same test assets."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from ._common import Array, TestResult, as_matrix, check_lags, check_regressors, check_same_index, paired
from .sdf import hj_distance
from .two_pass import _long_run, fama_macbeth

__all__ = ["hj_distance_test", "rsquared_test", "sharpe_model_test"]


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


def _sharpe_influence(f: Array) -> tuple[float, Array]:
    """Maximum squared Sharpe ratio of traded factors and its influence function (BKRS 2020)."""
    t = f.shape[0]
    mu = f.mean(axis=0)
    fc = f - mu
    theta2 = float(mu @ np.linalg.solve(fc.T @ fc / t, mu))
    u = fc @ np.linalg.solve(fc.T @ fc / t, mu)
    return theta2, 2.0 * u - u**2 + theta2


def _hj_influence(r: Array, f: Array, q: Array, lam: Array) -> tuple[float, Array]:
    """Squared HJ distance and its influence function (Kan and Robotti 2009); lambda's error drops out."""
    t = r.shape[0]
    y = np.hstack([np.ones((t, 1)), f])
    m = y @ lam
    e_t = r * m[:, None] - q
    e = e_t.mean(axis=0)
    xi = np.linalg.solve(r.T @ r / t, e)
    delta2 = float(e @ xi)
    return delta2, 2.0 * (e_t - e) @ xi - ((r @ xi) ** 2 - delta2)


def _pair_models(
    test_assets: ArrayLike, factors1: ArrayLike, factors2: ArrayLike, lags: int, dropna: bool
) -> tuple[Array, Array, Array]:
    check_same_index(factors1, factors2, "factors1", "factors2")
    f1, r = paired(factors1, test_assets, "factors1", "test_assets", dropna)
    f2, r2 = paired(factors2, test_assets, "factors2", "test_assets", dropna)
    if r.shape != r2.shape or not np.array_equal(r, r2):
        raise ValueError("with dropna=True, factors1 and factors2 must be missing in the same periods")
    check_lags(lags)
    return f1, f2, r


def _nesting(f1: Array, f2: Array, same: str) -> tuple[int, NDArray[np.bool_]]:
    """Which model is larger (1 or 2; 0 if not nested) and the mask of its extra columns.

    Raises when the two factor sets span the same space (``same`` names what would then be equal).
    """
    both = np.hstack([f1, f2])
    both = (both - both.mean(axis=0)) / np.where(both.std(axis=0) > 0, both.std(axis=0), 1.0)
    rank = np.linalg.matrix_rank
    if rank(both) == rank(both[:, : f1.shape[1]]) == rank(both[:, f1.shape[1] :]):
        raise ValueError(
            f"factors1 and factors2 are collinear: they span the same factors and have the same {same}"
        )
    in2 = [any(np.array_equal(a, b) for b in f2.T) for a in f1.T]
    in1 = [any(np.array_equal(b, a) for a in f1.T) for b in f2.T]
    if all(in2):
        return 2, ~np.asarray(in1)
    if all(in1):
        return 1, ~np.asarray(in2)
    return 0, np.zeros(0, dtype=bool)


def _wald(est: Array, cov: Array, name: str, null: str) -> TestResult:
    stat = float(est @ np.linalg.solve(cov, est))
    return TestResult(name, stat, float(stats.chi2.sf(stat, len(est))), "chi2", (float(len(est)),), null)


def _z(v1: float, v2: float, h1: Array, h2: Array, lags: int, name: str, null: str, flat: str) -> TestResult:
    se = float(np.sqrt(_long_run((h1 - h2)[:, None], lags)[0, 0] / len(h1)))
    if se <= 1e-12 * max(1.0, abs(v1), abs(v2)):
        raise ValueError(f"the difference has no sampling variation: {flat}")
    z = (v1 - v2) / se
    return TestResult(name, z, float(2.0 * stats.norm.sf(abs(z))), "normal", (), null)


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

    **Non-nested models**: \(z = (\hat\rho^2_1 - \hat\rho^2_2) / \mathrm{se}\), where the standard
    error comes from the influence functions of the two sample \(R^2\) (estimated betas, mean returns
    and, for GLS, the weight matrix), with ``lags`` Newey-West lags. \(z\) is standard normal when
    the \(R^2\) are equal and at least one model is misspecified. If both models price the assets
    exactly, or the factors they do not share have zero premia in both, the statistic's
    distribution is not normal; Kan, Robotti and Shanken test those cases first.

    A positive statistic in the non-nested case means the first model has the higher \(R^2\).
    """
    f1, f2, r = _pair_models(test_assets, factors1, factors2, lags, dropna)
    larger, extra = _nesting(f1, f2, "R-squared")
    if larger:
        res = fama_macbeth(
            test_assets,
            (factors1, factors2)[larger - 1],
            weighting=weighting,
            intercept=intercept,
            lags=lags,
            dropna=dropna,
        )
        idx = np.flatnonzero(extra) + int(intercept)
        return _wald(
            res.risk_premia[idx],
            res.cov["misspecification_robust"][np.ix_(idx, idx)],
            "Nested R-squared test",
            "the extra factors have zero premia: the models have the same cross-sectional R-squared",
        )
    for factors in (factors1, factors2):  # fama_macbeth's input checks (identification, GLS needs T > N)
        fama_macbeth(test_assets, factors, weighting=weighting, intercept=intercept, dropna=dropna)
    (v1, h1), (v2, h2) = (_rsquared_influence(f, r, weighting, intercept) for f in (f1, f2))
    return _z(
        v1,
        v2,
        h1,
        h2,
        lags,
        "Non-nested R-squared test",
        "the two models have the same cross-sectional R-squared",
        "both models price the assets exactly",
    )


def sharpe_model_test(
    factors1: ArrayLike, factors2: ArrayLike, *, lags: int = 0, dropna: bool = False
) -> TestResult:
    r"""Test whether two models of traded factors have the same maximum squared Sharpe ratio (BKRS 2020).

    Barillas, Kan, Robotti and Shanken (2020) compare models by the highest squared Sharpe ratio
    their factors attain, \(\theta^2 = \mu'V^{-1}\mu\) (sample mean and covariance of the factors,
    which must be excess returns). No test assets are needed.

    **Nested models**: \(\theta^2\) are equal exactly when the extra factors have zero alpha on the
    smaller model's factors. The test is the Wald test of those alphas with a heteroskedasticity-
    (and, with ``lags``, autocorrelation-) robust covariance, \(\chi^2\) with one degree of freedom per
    extra factor. Under normal i.i.d. returns ``grs(extra, smaller)`` is its exact version.

    **Non-nested models**: \(z = (\hat\theta^2_1 - \hat\theta^2_2) / \mathrm{se}\) with the influence
    function \(\phi_t = 2u_t - u_t^2 + \theta^2\), \(u_t = \mu'V^{-1}(f_t - \mu)\), and ``lags``
    Newey-West lags. \(z\) is standard normal under the null unless the models overlap and the
    factors they do not share add nothing to the shared ones in either model (BKRS test that case
    first; this function does not). With small Sharpe ratios and a few hundred periods the test is
    conservative. A positive statistic means the first model has the higher Sharpe ratio.
    """
    check_same_index(factors1, factors2, "factors1", "factors2")
    f1, f2 = paired(factors1, factors2, "factors1", "factors2", dropna)
    check_lags(lags)
    check_regressors(f1, "factors1")
    check_regressors(f2, "factors2")
    larger, extra = _nesting(f1, f2, "Sharpe ratio")
    if larger:
        big, small = (f2, f1) if larger == 2 else (f1, f2)
        t = small.shape[0]
        x = np.hstack([np.ones((t, 1)), small])
        coef = np.linalg.lstsq(x, big[:, extra], rcond=None)[0]
        eps = big[:, extra] - x @ coef
        fc = small - small.mean(axis=0)
        w = 1.0 - fc @ np.linalg.solve(fc.T @ fc / t, small.mean(axis=0))  # row 1 of (X'X/T)^-1 x_t
        h = eps * w[:, None]
        return _wald(
            coef[0],
            _long_run(h, lags) / t,
            "Nested Sharpe ratio test",
            "the extra factors have zero alpha: the models have the same maximum squared Sharpe ratio",
        )
    (v1, h1), (v2, h2) = _sharpe_influence(f1), _sharpe_influence(f2)
    return _z(
        v1,
        v2,
        h1,
        h2,
        lags,
        "Non-nested Sharpe ratio test",
        "the two models have the same maximum squared Sharpe ratio",
        "the factors' Sharpe ratios are both zero",
    )


def hj_distance_test(
    test_assets: ArrayLike,
    factors1: ArrayLike,
    factors2: ArrayLike,
    *,
    prices: ArrayLike | None = None,
    lags: int = 0,
    dropna: bool = False,
) -> TestResult:
    r"""Test whether two linear SDF models have the same Hansen-Jagannathan distance (Kan and Robotti 2009).

    Both SDFs \(m_t = \lambda'[1, f_t']'\) are fitted by :func:`hj_distance` on the same test assets
    (gross returns, or payoffs with ``prices``).

    **Nested models**: the distances are equal exactly when the SDF coefficients of the extra factors
    are zero. The test is the Wald test of those coefficients with their misspecification-robust
    covariance (``HJResult.cov``), \(\chi^2\) with one degree of freedom per extra factor.

    **Non-nested models**: \(z = (\hat\delta^2_1 - \hat\delta^2_2) / \mathrm{se}\) with the influence
    function \(\phi_t = 2\xi'(e_t - e) - ((\xi'R_t)^2 - \delta^2)\), where \(e_t = R_t m_t - q\), \(e\)
    its mean and \(\xi = G^{-1}e\), and ``lags`` Newey-West lags. \(z\) is standard normal when at least
    one model is misspecified and the models do not overlap with equal distances (Kan and Robotti test
    those cases first; this function does not). A positive statistic means the first model has the
    larger distance, that is, prices the assets worse.
    """
    f1, f2, r = _pair_models(test_assets, factors1, factors2, lags, dropna)
    larger, extra = _nesting(f1, f2, "HJ distance")
    fits = [
        hj_distance(test_assets, f, prices=prices, lags=lags, dropna=dropna) for f in (factors1, factors2)
    ]
    if larger:
        res = fits[larger - 1]
        idx = np.flatnonzero(extra) + 1
        return _wald(
            res.params[idx],
            res.cov["misspecification_robust"][np.ix_(idx, idx)],
            "Nested HJ distance test",
            "the extra factors have zero SDF coefficients: the models have the same HJ distance",
        )
    q = np.ones(r.shape[1]) if prices is None else as_matrix(prices, "prices").ravel()
    (v1, h1), (v2, h2) = (_hj_influence(r, f, q, fit.params) for f, fit in zip((f1, f2), fits, strict=True))
    return _z(
        v1,
        v2,
        h1,
        h2,
        lags,
        "Non-nested HJ distance test",
        "the two models have the same HJ distance",
        "both SDFs price the assets exactly",
    )
