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

from ._common import (
    Array,
    Lags,
    TestResult,
    check_assets,
    check_lags,
    check_regressors,
    logdet,
    paired,
    residual_cov,
)
from .two_pass import _long_run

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


def _spanning_inputs(benchmarks: ArrayLike, test_assets: ArrayLike, dropna: bool) -> tuple[Array, Array]:
    r1, r2 = paired(benchmarks, test_assets, "benchmarks", "test_assets", dropna)
    check_regressors(r1, "benchmarks")
    if r2.shape[0] > r1.shape[1] + r2.shape[1]:
        check_assets(r1, r2, "test_assets", "benchmarks")
    return r1, r2


def _check_dims(t: int, k: int, n: int, need: int, test: str) -> None:
    if t - k - n < need:
        raise ValueError(f"{test} needs T - K - N >= {need}; got T={t}, K={k}, N={n}")


def kan_zhou_f1(test_assets: ArrayLike, benchmarks: ArrayLike, *, dropna: bool = False) -> TestResult:
    r"""F test of \(\alpha = 0\): the benchmarks span the means of the test assets.

    \[ F_1 = \frac{T - K - N}{N}\left(\frac{|\hat\Sigma_1|}{|\hat\Sigma|} - 1\right) \sim F(N,\ T - K - N), \]

    where \(\hat\Sigma\) and \(\hat\Sigma_1\) are the MLE residual covariances of the regressions of
    the test assets on the benchmarks with and without a constant. It equals the
    Gibbons-Ross-Shanken statistic (see ``grs``).
    """
    r1, r2 = _spanning_inputs(benchmarks, test_assets, dropna)
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    _check_dims(t, k, n, 1, "kan_zhou_f1")
    full, no_alpha, _, _ = _sigmas(r1, r2)
    d2 = t - k - n
    stat = d2 / n * np.expm1(no_alpha - full)
    return TestResult("Kan-Zhou F1", float(stat), float(stats.f.sf(stat, n, d2)), "F", (n, d2), "alpha = 0")


def grs(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    robust: bool = False,
    lags: Lags = 0,
    dropna: bool = False,
) -> TestResult:
    r"""Gibbons, Ross and Shanken (1989) test that all test-asset alphas are zero.

    \[ \text{GRS} = \frac{T - N - K}{N}\,
    \frac{\hat\alpha' \hat\Sigma^{-1} \hat\alpha}{1 + \hat\mu' \hat\Omega^{-1} \hat\mu}
    \sim F(N,\ T - N - K) \]

    under i.i.d. normal residuals, with MLE \(\hat\Sigma\) (residuals) and \(\hat\Omega\) (factors),
    and \(\hat\mu\) the factor means. The factors must be traded excess returns for \(\alpha = 0\) to
    mean the model prices the assets.

    With ``robust=True`` it is instead the Wald test \(T\hat\alpha'\hat V_\alpha^{-1}\hat\alpha \sim
    \chi^2(N)\), where \(\hat V_\alpha\) is the heteroskedasticity- and (with ``lags``)
    autocorrelation-robust GMM covariance of the OLS intercepts, from the moments
    \(\varepsilon_t \otimes [1, f_t']'\).
    """
    check_lags(lags)
    if lags and not robust:
        raise ValueError("lags apply only with robust=True")
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    _check_dims(t, k, n, 1, "grs")
    check_regressors(f, "factors")
    check_assets(f, r, "test_assets", "factors")
    x = np.hstack([np.ones((t, 1)), f])
    coef, *_ = np.linalg.lstsq(x, r, rcond=None)
    alpha = coef[0]
    e = r - x @ coef
    sigma = e.T @ e / t
    mu = f.mean(axis=0)
    fc = f - mu
    omega = fc.T @ fc / t
    if robust:
        w = 1.0 - fc @ np.linalg.solve(omega, mu)  # first row of (X'X/T)^-1 x_t
        wald = float(t * alpha @ np.linalg.solve(_long_run(e * w[:, None], lags), alpha))
        return TestResult("Robust GRS", wald, float(stats.chi2.sf(wald, n)), "chi2", (float(n),), "alpha = 0")
    quad = float(alpha @ np.linalg.solve(sigma, alpha))
    sharpe2 = float(mu @ np.linalg.solve(omega, mu))
    d2 = t - n - k
    stat = d2 / n * quad / (1.0 + sharpe2)
    return TestResult("GRS", stat, float(stats.f.sf(stat, n, d2)), "F", (n, d2), "alpha = 0")


def kan_zhou_f2(test_assets: ArrayLike, benchmarks: ArrayLike, *, dropna: bool = False) -> TestResult:
    r"""F test of \(\delta = 0\) given \(\alpha = 0\).

    The null is that the test assets cannot improve the benchmarks' global minimum-variance
    portfolio.

    \[ F_2 = \frac{T - K - N + 1}{N}\left(\frac{|\hat\Sigma_R|}{|\hat\Sigma_1|} - 1\right)
    \sim F(N,\ T - K - N + 1), \]

    where \(\hat\Sigma_R\) is the MLE residual covariance under \(\alpha = 0\) and
    \(\delta = \mathbf 1_N - \beta' \mathbf 1_K = 0\), and \(\hat\Sigma_1\) under \(\alpha = 0\)
    alone. Together with ``kan_zhou_f1`` it forms the step-down test of ``step_down``.
    """
    r1, r2 = _spanning_inputs(benchmarks, test_assets, dropna)
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    _check_dims(t, k, n, 0, "kan_zhou_f2")
    _, no_alpha, restricted, _ = _sigmas(r1, r2)
    d2 = t - k - n + 1
    stat = d2 / n * np.expm1(restricted - no_alpha)
    return TestResult(
        "Kan-Zhou F2", float(stat), float(stats.f.sf(stat, n, d2)), "F", (n, d2), "delta = 0 | alpha = 0"
    )


def huberman_kandel(
    test_assets: ArrayLike,
    benchmarks: ArrayLike,
    *,
    robust: bool = False,
    lags: Lags = 0,
    dropna: bool = False,
) -> TestResult:
    r"""Huberman and Kandel (1987) joint test of \(\alpha = 0\) and \(\delta = 0\) (mean-variance spanning).

    With \(U = |\hat\Sigma| / |\hat\Sigma_R|\), the unrestricted over the restricted residual
    covariance determinant,

    \[ \text{HK} = \left(\frac{1}{\sqrt U} - 1\right)\frac{T - K - N}{N} \sim F\big(2N,\ 2(T - K - N)\big)
    \quad (N \ge 2), \]

    \[ \text{HK} = \left(\frac{1}{U} - 1\right)\frac{T - K - 1}{2} \sim F(2,\ T - K - 1)
    \quad (N = 1). \]

    These F tests assume normal i.i.d. residuals. With ``robust=True`` it is instead the GMM Wald
    test of Kan and Zhou (2012), robust to non-normality and conditional heteroskedasticity (and,
    with ``lags``, autocorrelation):

    \[ W = T\, a(\hat\Theta)' \hat\Omega^{-1} a(\hat\Theta) \sim \chi^2(2N), \]

    where \(a\) stacks \(\hat\alpha_i\) and \(1 - \sum_j \hat B_{ij}\) for each test asset and
    \(\hat\Omega\) is their Newey-West asymptotic covariance from the OLS moments
    \(\varepsilon_t \otimes [1, f_t']'\).
    """
    check_lags(lags)
    if lags and not robust:
        raise ValueError("lags apply only with robust=True")
    r1, r2 = _spanning_inputs(benchmarks, test_assets, dropna)
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    _check_dims(t, k, n, 1, "huberman_kandel")
    if robust:
        x = np.hstack([np.ones((t, 1)), r1])
        sxx_inv = np.linalg.inv(x.T @ x / t)
        theta = sxx_inv @ (x.T @ r2 / t)  # (K+1, N)
        eps = r2 - x @ theta
        a_mat = np.zeros((2, k + 1))
        a_mat[0, 0], a_mat[1, 1:] = 1.0, -1.0
        vals = (a_mat @ theta + np.array([[0.0], [1.0]])).T.ravel()  # alpha_i, 1 - sum_j B_ij per asset
        # influence of each asset's two restrictions: eps_it x_t' Sxx^-1 A'
        h = (eps[:, :, None] * (x @ sxx_inv @ a_mat.T)[:, None, :]).reshape(t, 2 * n)
        w = float(t * vals @ np.linalg.solve(_long_run(h, lags), vals))
        return TestResult(
            "Robust Huberman-Kandel",
            w,
            float(stats.chi2.sf(w, 2 * n)),
            "chi2",
            (2.0 * n,),
            "alpha = 0 and delta = 0",
        )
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


def kempf_memmel(test_assets: ArrayLike, benchmarks: ArrayLike, *, dropna: bool = False) -> TestResult:
    r"""Kempf and Memmel (2006) test of \(\delta = 0\), with \(\alpha\) left free.

    The null is that adding the test assets does not change the global minimum-variance portfolio.

    \[ \text{KM} = \frac{T - K - N}{N}\left(\frac{|\hat\Sigma_\delta|}{|\hat\Sigma|} - 1\right)
    \sim F(N,\ T - K - N), \]

    where \(\hat\Sigma_\delta\) is the MLE residual covariance under \(\delta = 0\) alone. Unlike
    ``kan_zhou_f2`` it does not condition on \(\alpha = 0\).
    """
    r1, r2 = _spanning_inputs(benchmarks, test_assets, dropna)
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    _check_dims(t, k, n, 1, "kempf_memmel")
    full, _, _, no_delta = _sigmas(r1, r2)
    d2 = t - k - n
    stat = d2 / n * np.expm1(no_delta - full)
    return TestResult("Kempf-Memmel", float(stat), float(stats.f.sf(stat, n, d2)), "F", (n, d2), "delta = 0")


def step_down(
    test_assets: ArrayLike, benchmarks: ArrayLike, *, dropna: bool = False
) -> tuple[TestResult, TestResult]:
    r"""Kan and Zhou (2012) step-down spanning test: returns \((F_1, F_2)\).

    The two statistics are independent under the joint null, so rejecting spanning when \(F_1\)
    rejects at level \(a_1\) or \(F_2\) at level \(a_2\) has size \(1 - (1 - a_1)(1 - a_2)\). Unlike
    the joint Huberman-Kandel test, a rejection says whether the means (\(F_1\)) or the
    minimum-variance portfolio (\(F_2\)) are what the benchmarks fail to span.
    """
    return kan_zhou_f1(test_assets, benchmarks, dropna=dropna), kan_zhou_f2(
        test_assets, benchmarks, dropna=dropna
    )


def pesaran_yamagata(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    threshold_p: float | None = 0.05,
    dropna: bool = False,
) -> TestResult:
    r"""Pesaran and Yamagata (2024) test of \(\alpha = 0\) for many test assets (\(N\) may exceed \(T\)).

    Built from the OLS t-statistics \(t_i\) of the alphas, with \(v = T - K - 1\):

    \[ J = \frac{N^{-1/2} \sum_{i=1}^{N} \left(t_i^2 - \frac{v}{v-2}\right)}
    {\frac{v}{v-2} \sqrt{\frac{2(v-1)}{v-4} \left(1 + (N-1)\bar\rho^2\right)}}, \]

    where \(\bar\rho^2\) is the mean of the squared pairwise residual correlations
    \(\hat\rho_{ij}^2\) over all pairs, with pairs where \(v\hat\rho_{ij}^2 < z^2\) set to zero, for
    \(z = \Phi^{-1}\left(1 - \frac{p}{2(N-1)}\right)\) and \(p\) = ``threshold_p`` (``None``: keep
    every pair). \(J\) is standard normal under the null as \(N\) and \(T\) grow; the test is
    one-sided.
    """
    if threshold_p is not None and not 0 < threshold_p < 1:
        raise ValueError("threshold_p must be between 0 and 1, or None")
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    v = t - k - 1
    if v <= 4:
        raise ValueError(f"pesaran_yamagata needs T - K - 1 > 4; got {v}")
    check_regressors(f, "factors")
    check_assets(f, r, "test_assets", "factors", joint=False)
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
    return TestResult("Pesaran-Yamagata", float(stat), float(stats.norm.sf(stat)), "normal", (), "alpha = 0")
