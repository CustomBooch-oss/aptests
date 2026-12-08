"""Alpha (mean) and variance spanning tests on the regression ``R2 = alpha + R1 beta + e``.

``R1`` holds ``K`` benchmark (factor) returns and ``R2`` holds ``N`` test-asset returns, both ``T``
periods in rows. Following Kan and Zhou (2012), every test here compares the determinants of MLE
residual covariance matrices of three regressions of ``R2``:

- unrestricted: on a constant and ``R1`` (``Sigma``);
- ``alpha = 0``: on ``R1`` only (``Sigma_1``);
- ``alpha = 0`` and ``delta = 1_N - beta' 1_K = 0``: the restricted regression of ``R2 - r_K`` on
  ``r_j - r_K`` (``Sigma_R``), where ``r_K`` is the last benchmark.

Each restriction is one linear constraint per equation, so Wilks' lambda gives exact F tests under
i.i.d. normal residuals.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ._common import Array, TestResult, logdet, paired, residual_cov

__all__ = [
    "grs",
    "huberman_kandel",
    "kan_zhou_f1",
    "kan_zhou_f2",
    "kempf_memmel",
    "pesaran_yamagata",
    "step_down",
]


def _sigmas(r1: Array, r2: Array) -> tuple[float, float, float, float]:
    """Log-determinants of ``Sigma``, ``Sigma_1``, ``Sigma_R`` and ``Sigma_delta`` (``delta = 0`` only)."""
    t = r1.shape[0]
    ones = np.ones((t, 1))
    full = logdet(residual_cov(r2, np.hstack([ones, r1])))
    no_alpha = logdet(residual_cov(r2, r1))
    # delta = 0 substitutes beta_K = 1 - sum_{j<K} beta_j: regress R2 - r_K on r_j - r_K.
    last = r1[:, -1:]
    diffs = r1[:, :-1] - last if r1.shape[1] > 1 else None
    restricted = logdet(residual_cov(r2 - last, diffs))
    no_delta = logdet(residual_cov(r2 - last, ones if diffs is None else np.hstack([ones, diffs])))
    return full, no_alpha, restricted, no_delta


def _check_dims(t: int, k: int, n: int, need: int, test: str) -> None:
    if t - k - n < need:
        raise ValueError(f"{test} needs T - K - N >= {need}; got T={t}, K={k}, N={n}")


def kan_zhou_f1(benchmarks: ArrayLike, test_assets: ArrayLike) -> TestResult:
    """F test of ``alpha = 0``: the benchmarks span the means of the test assets.

    ``F1 = (T - K - N) / N * (|Sigma_1| / |Sigma| - 1)`` with an ``F(N, T - K - N)`` reference. It
    equals the Gibbons-Ross-Shanken statistic (see :func:`grs`).
    """
    r1, r2 = paired(benchmarks, test_assets, "benchmarks", "test_assets")
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    _check_dims(t, k, n, 1, "kan_zhou_f1")
    full, no_alpha, _, _ = _sigmas(r1, r2)
    d2 = t - k - n
    stat = d2 / n * np.expm1(no_alpha - full)
    return TestResult("Kan-Zhou F1", float(stat), float(stats.f.sf(stat, n, d2)), "F", (n, d2), "alpha = 0")


def grs(factors: ArrayLike, test_assets: ArrayLike) -> TestResult:
    """Gibbons, Ross and Shanken (1989) test that all test-asset alphas are zero.

    ``GRS = (T - N - K) / N * alpha' Sigma^-1 alpha / (1 + mu' Omega^-1 mu)``, with MLE ``Sigma``
    (residuals) and ``Omega`` (factors), ``mu`` the factor means; ``F(N, T - N - K)`` under i.i.d.
    normal residuals. The factors must be traded excess returns for ``alpha = 0`` to mean the model
    prices the assets.
    """
    f, r = paired(factors, test_assets, "factors", "test_assets")
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    _check_dims(t, k, n, 1, "grs")
    x = np.hstack([np.ones((t, 1)), f])
    coef, *_ = np.linalg.lstsq(x, r, rcond=None)
    alpha = coef[0]
    e = r - x @ coef
    sigma = e.T @ e / t
    mu = f.mean(axis=0)
    fc = f - mu
    omega = fc.T @ fc / t
    quad = float(alpha @ np.linalg.solve(sigma, alpha))
    sharpe2 = float(mu @ np.linalg.solve(omega, mu))
    d2 = t - n - k
    stat = d2 / n * quad / (1.0 + sharpe2)
    return TestResult("GRS", stat, float(stats.f.sf(stat, n, d2)), "F", (n, d2), "alpha = 0")


def kan_zhou_f2(benchmarks: ArrayLike, test_assets: ArrayLike) -> TestResult:
    """F test of ``delta = 0`` given ``alpha = 0``: the benchmarks' global minimum-variance portfolio
    cannot be improved by the test assets.

    ``F2 = (T - K - N + 1) / N * (|Sigma_R| / |Sigma_1| - 1)`` with an ``F(N, T - K - N + 1)``
    reference. Together with :func:`kan_zhou_f1` it forms the step-down test of :func:`step_down`.
    """
    r1, r2 = paired(benchmarks, test_assets, "benchmarks", "test_assets")
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    _check_dims(t, k, n, 0, "kan_zhou_f2")
    _, no_alpha, restricted, _ = _sigmas(r1, r2)
    d2 = t - k - n + 1
    stat = d2 / n * np.expm1(restricted - no_alpha)
    return TestResult(
        "Kan-Zhou F2", float(stat), float(stats.f.sf(stat, n, d2)), "F", (n, d2), "delta = 0 | alpha = 0"
    )


def huberman_kandel(benchmarks: ArrayLike, test_assets: ArrayLike) -> TestResult:
    """Huberman and Kandel (1987) joint test of ``alpha = 0`` and ``delta = 0`` (mean-variance spanning).

    With ``U = |Sigma| / |Sigma_R|``: for ``N >= 2``, ``(1 / sqrt(U) - 1) (T - K - N) / N`` against
    ``F(2N, 2(T - K - N))``; for ``N = 1``, ``(1 / U - 1) (T - K - 1) / 2`` against
    ``F(2, T - K - 1)``.
    """
    r1, r2 = paired(benchmarks, test_assets, "benchmarks", "test_assets")
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    _check_dims(t, k, n, 1, "huberman_kandel")
    full, _, restricted, _ = _sigmas(r1, r2)
    log_inv_u = restricted - full
    if n == 1:
        df: tuple[float, float] = (2, t - k - 1)
        stat = np.expm1(log_inv_u) * (t - k - 1) / 2.0
    else:
        df = (2 * n, 2 * (t - k - n))
        stat = np.expm1(0.5 * log_inv_u) * (t - k - n) / n
    return TestResult(
        "Huberman-Kandel", float(stat), float(stats.f.sf(stat, *df)), "F", df, "alpha = 0 and delta = 0"
    )


def kempf_memmel(benchmarks: ArrayLike, test_assets: ArrayLike) -> TestResult:
    """Kempf and Memmel (2006) test of ``delta = 0`` with ``alpha`` left free: adding the test assets
    does not change the global minimum-variance portfolio.

    ``(T - K - N) / N * (|Sigma_delta| / |Sigma| - 1)`` against ``F(N, T - K - N)``, where
    ``Sigma_delta`` is the residual covariance under ``delta = 0`` alone. Unlike :func:`kan_zhou_f2`
    it does not condition on ``alpha = 0``.
    """
    r1, r2 = paired(benchmarks, test_assets, "benchmarks", "test_assets")
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    _check_dims(t, k, n, 1, "kempf_memmel")
    full, _, _, no_delta = _sigmas(r1, r2)
    d2 = t - k - n
    stat = d2 / n * np.expm1(no_delta - full)
    return TestResult("Kempf-Memmel", float(stat), float(stats.f.sf(stat, n, d2)), "F", (n, d2), "delta = 0")


def step_down(benchmarks: ArrayLike, test_assets: ArrayLike) -> tuple[TestResult, TestResult]:
    """Kan and Zhou (2012) step-down spanning test: ``(F1, F2)``.

    The two statistics are independent under the joint null, so rejecting spanning at level ``a``
    when ``F1`` rejects at ``a1`` or ``F2`` at ``a2`` has size ``1 - (1 - a1)(1 - a2)``. Unlike the
    joint Huberman-Kandel test, a rejection says whether the means (``F1``) or the minimum-variance
    portfolio (``F2``) are what the benchmarks fail to span.
    """
    return kan_zhou_f1(benchmarks, test_assets), kan_zhou_f2(benchmarks, test_assets)


def pesaran_yamagata(
    factors: ArrayLike, test_assets: ArrayLike, threshold_p: float | None = 0.05
) -> TestResult:
    """Pesaran and Yamagata (2024) test of ``alpha = 0`` for many test assets (``N`` may exceed ``T``).

    Built from the OLS t-statistics ``t_i`` of the alphas, with ``v = T - K - 1``:

    ``J = N^-1/2 sum_i (t_i^2 - v/(v-2)) / ((v/(v-2)) sqrt(2 (v-1)/(v-4) (1 + (N-1) rho2)))``

    where ``rho2`` is the mean squared pairwise residual correlation, keeping only pairs with
    ``v rho_ij^2 >= z^2`` for ``z = Phi^-1(1 - threshold_p / (2 (N - 1)))`` (``None``: keep all
    pairs). ``J`` is standard normal under the null as ``N, T`` grow; the test is one-sided.
    """
    f, r = paired(factors, test_assets, "factors", "test_assets")
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    v = t - k - 1
    if v <= 4:
        raise ValueError(f"pesaran_yamagata needs T - K - 1 > 4; got {v}")
    x = np.hstack([np.ones((t, 1)), f])
    coef, *_ = np.linalg.lstsq(x, r, rcond=None)
    e = r - x @ coef
    s2 = (e * e).sum(axis=0) / v
    xtx_inv00 = np.linalg.inv(x.T @ x)[0, 0]
    tstat = coef[0] / np.sqrt(s2 * xtx_inv00)
    rho2 = 0.0
    if n > 1:
        corr = np.atleast_2d(np.corrcoef(e, rowvar=False))
        iu = np.triu_indices(n, 1)
        r2 = corr[iu] ** 2
        if threshold_p is not None:
            z = stats.norm.ppf(1.0 - threshold_p / (2.0 * (n - 1)))
            r2 = np.where(v * r2 >= z * z, r2, 0.0)
        rho2 = float(r2.mean())
    m = v / (v - 2.0)
    stat = (np.sum(tstat**2 - m) / np.sqrt(n)) / (
        m * np.sqrt(2.0 * (v - 1.0) / (v - 4.0) * (1.0 + (n - 1) * rho2))
    )
    return TestResult("Pesaran-Yamagata", float(stat), float(stats.norm.sf(stat)), "N(0,1)", (), "alpha = 0")
