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

from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from . import _bootstrap
from ._base import Array, Lags, check_lags, check_level, pandas_module
from ._hac import long_run, or_one
from ._inputs import (
    as_numbers,
    check_assets,
    check_regressors,
    check_unique,
    column_names,
    in_percent,
    paired,
    refuse_level,
)
from ._regression import logdet, ols, residual_cov
from ._results import Estimates, Result, TestResult, shortened
from ._sample import record_factors, with_sample

__all__ = [
    "AlphaResult",
    "PowerEnhancementResult",
    "alphas",
    "fan_liao_yao",
    "grs",
    "grs_power",
    "huberman_kandel",
    "kan_zhou_f1",
    "kan_zhou_f2",
    "kempf_memmel",
    "pesaran_cd",
    "pesaran_yamagata",
    "step_down",
]


def _sigmas(r1: Array, r2: Array) -> tuple[float, float, float, float]:
    """Log-determinants of ``Sigma``, ``Sigma_1``, ``Sigma_R`` and ``Sigma_delta`` (``delta = 0`` only)."""
    t = r1.shape[0]
    ones = np.ones((t, 1))
    # singular at T = K + N, the smallest sample of kan_zhou_f2, which does not use it
    full = logdet(residual_cov(r2, np.hstack([ones, r1]))) if t > r1.shape[1] + r2.shape[1] else np.nan
    no_alpha = logdet(residual_cov(r2, r1))
    # delta = 0 substitutes beta_K = 1 - sum_{j<K} beta_j: regress R2 - r_K on r_j - r_K.
    last = r1[:, -1:]
    diffs = r1[:, :-1] - last if r1.shape[1] > 1 else None
    restricted = logdet(residual_cov(r2 - last, diffs))
    no_delta = logdet(residual_cov(r2 - last, ones if diffs is None else np.hstack([ones, diffs])))
    return full, no_alpha, restricted, no_delta


def _spanning_inputs(benchmarks: ArrayLike, test_assets: ArrayLike, dropna: bool) -> tuple[Array, Array]:
    r1, r2 = paired(benchmarks, test_assets, "benchmarks", "test_assets", dropna)
    s1, s2 = np.abs(r1).max(), np.abs(r2).max()
    apart = max(s1, s2) / max(min(s1, s2), 1e-300)
    # Percent beside decimals. Treasury bills alone are as small beside stocks, but never negative, and
    # short bonds in percent exceed 0.5 at times, which returns in decimals seldom do.
    big, small = (r1, r2) if s1 > s2 else (r2, r1)
    mixed = (
        apart > 20 and in_percent(big) and big.min() < 0 and -0.5 <= small.min() < 0 and small.max() <= 0.5
    )
    if mixed or apart > 1e6:  # the tests lose the alphas at 1e8 (residuals cancel to zero)
        raise ValueError(
            f"benchmarks (largest value {s1:.3g} in size) and test_assets ({s2:.3g}) look like returns in "
            "different units; give both in decimals (or in percent, unless one is as quiet as cash)"
        )
    check_regressors(r1, "benchmarks", benchmarks)
    if r2.shape[0] > r1.shape[1] + r2.shape[1]:
        check_assets(r1, r2, "test_assets", "benchmarks", test_assets)
    return r1, r2


def _check_dims(t: int, k: int, n: int, need: int, test: str) -> None:
    if t - k - n < need:
        raise ValueError(
            f"{test} needs T - K - N >= {need}; got T={t}, K={k}, N={n}: "
            "use fewer test assets or more periods"
        )


@with_sample
def kan_zhou_f1(test_assets: ArrayLike, benchmarks: ArrayLike, *, dropna: bool = False) -> TestResult:
    r"""F test of \(\alpha = 0\): the benchmarks span the means of the test assets.

    \[ F_1 = \frac{T - K - N}{N}\left(\frac{|\hat\Sigma_1|}{|\hat\Sigma|} - 1\right) \sim F(N,\ T - K - N), \]

    where \(\hat\Sigma\) and \(\hat\Sigma_1\) are the MLE residual covariances of the regressions of
    the test assets on the benchmarks with and without a constant. It equals the
    Gibbons-Ross-Shanken statistic (see ``grs``).

    As a part of the spanning test it takes returns in decimals that include the risk-free rate (0.01, not
    1.01). It asks about the tangency portfolio for a riskless rate of zero, so the result depends on the
    level of the returns: adding the same constant to all of them changes it.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> benchmarks = 0.008 + 0.04 * rng.standard_normal((240, 3))  # risk-free rate included
    >>> weights = rng.dirichlet(np.ones(3), 5).T  # each fund is a mix of the benchmarks, plus noise
    >>> funds = benchmarks @ weights + 0.01 * rng.standard_normal((240, 5))
    >>> print(apt.kan_zhou_f1(funds, benchmarks))
    Kan-Zhou F1: 0.948 ~ F(5, 232), p = 0.451 (null: alpha = 0)
    ```
    """
    r1, r2 = _spanning_inputs(benchmarks, test_assets, dropna)
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    _check_dims(t, k, n, 1, "kan_zhou_f1")
    full, no_alpha, _, _ = _sigmas(r1, r2)
    d2 = t - k - n
    stat = d2 / n * np.expm1(no_alpha - full)
    return TestResult("Kan-Zhou F1", float(stat), float(stats.f.sf(stat, n, d2)), "F", (n, d2), "alpha = 0")


@with_sample
def grs(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    robust: bool = False,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> TestResult:
    r"""Gibbons, Ross and Shanken (1989) test that all test-asset alphas are zero.

    \[ \text{GRS} = \frac{T - N - K}{N}\,
    \frac{\hat\alpha' \hat\Sigma^{-1} \hat\alpha}{1 + \hat\mu' \hat\Omega^{-1} \hat\mu}
    \sim F(N,\ T - N - K) \]

    under i.i.d. normal residuals, with MLE \(\hat\Sigma\) (residuals) and \(\hat\Omega\) (factors),
    and \(\hat\mu\) the factor means. The factors must be traded excess returns for \(\alpha = 0\) to
    mean the model prices the assets.

    With ``robust=True`` it is instead the Wald test
    \(T\hat\alpha'\hat V_\alpha^{-1}\hat\alpha\), where \(\hat V_\alpha\) is the heteroskedasticity- and (with
    ``lags``) autocorrelation-robust GMM covariance of the OLS intercepts, from the moments
    \(\varepsilon_t \otimes [1, f_t']'\). Its p-value is from the fixed-b distribution of Kiefer and
    Vogelsang (2005) for the Newey-West lags used, which allows for the estimation of that covariance;
    without lags it is Hotelling's \(T^2\) with \(T - K - 1\) degrees of freedom, those of the residuals.
    ``fixed_b=False`` gives the limit, \(\chi^2(N)\), which needs
    many more periods than test assets (Ferson and Foerster 1994): with \(T = 240\), one factor, 25 test
    assets and independent normal errors, a 5% test rejected a true null 14.4% of the time with it, and
    48.3% with 4 lags (10,000 samples). ``lags="andrews"`` has no fixed-b distribution and uses the limit.
    With several factors and few periods the robust test rejects too often by default as well: with 25 test
    assets and six factors, 21% of the time with \(T = 60\), 11% with 120 and 7% with 240, where the F test
    keeps its 5%.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.grs(portfolios, factors))
    GRS: 0.8694 ~ F(10, 227), p = 0.563 (null: alpha = 0)
    >>> portfolios[:, 0] += 0.01  # one portfolio is mispriced by 1% a month
    >>> print(apt.grs(portfolios, factors))
    GRS: 5.176 ~ F(10, 227), p = 7.88e-07 (null: alpha = 0)
    ```
    """
    check_lags(lags)
    if (lags or fixed_b) and not robust:
        raise ValueError("lags and fixed_b apply only with robust=True")
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    _check_dims(t, k, n, 1, "grs")
    check_regressors(f, "factors", factors)
    check_assets(f, r, "test_assets", "factors", test_assets)
    alpha, _, e = ols(f, r)
    sigma = e.T @ e / t
    mu = f.mean(axis=0)
    fc = f - mu
    omega = fc.T @ fc / t
    if robust:
        record_factors(k)
        w = 1.0 - fc @ np.linalg.solve(omega, mu)  # first row of (X'X/T)^-1 x_t
        wald = float(t * alpha @ np.linalg.solve(long_run(e * w[:, None], lags), alpha))
        return TestResult("Robust GRS", wald, float(stats.chi2.sf(wald, n)), "chi2", (float(n),), "alpha = 0")
    quad = float(alpha @ np.linalg.solve(sigma, alpha))
    sharpe2 = float(mu @ np.linalg.solve(omega, mu))
    d2 = t - n - k
    stat = d2 / n * quad / (1.0 + sharpe2)
    return TestResult("GRS", stat, float(stats.f.sf(stat, n, d2)), "F", (n, d2), "alpha = 0")


def grs_power(
    nobs: ArrayLike,
    n_assets: ArrayLike,
    n_factors: ArrayLike,
    sharpe_ratio: ArrayLike,
    *,
    factor_sharpe_ratio: ArrayLike = 0.0,
    confidence_level: float = 0.95,
) -> Array:
    r"""Power of the GRS test: how often it rejects a model that leaves this much Sharpe ratio unused.

    Given the factors, the GRS statistic has a noncentral \(F(N, T - N - K)\) distribution with
    noncentrality \(\lambda = T\alpha'\Sigma^{-1}\alpha / (1 + \theta_f^2)\) (Gibbons, Ross and Shanken 1989),
    and \(\alpha'\Sigma^{-1}\alpha = \theta^2 - \theta_f^2\), where \(\theta\) is the highest Sharpe ratio of
    the factors and test assets together (``sharpe_ratio``) and \(\theta_f\) that of the factors
    (``factor_sharpe_ratio``, in the sample). Both are per period: for months, an annual ratio over
    \(\sqrt{12}\).

    Every argument except ``confidence_level`` can be an array, and the result has their common shape. A test
    that seldom rejects says little when it does not: with 120 months and 25 assets, a missing annual Sharpe
    ratio of 0.5 beside a market of 0.4 (0.64 together) is found about one time in ten. The formula assumes
    normal residuals, and power falls with more test assets unless they add to the Sharpe ratio.

    ```pycon
    >>> import aptests as apt
    >>> print(apt.grs_power([120, 240, 600], 25, 3, 0.2).round(2))  # 10, 20 and 50 years of months
    [0.14 0.31 0.81]
    ```
    """
    check_level(confidence_level)
    t, n, k, total, own = (
        as_numbers(v, name)
        for v, name in (
            (nobs, "nobs"),
            (n_assets, "n_assets"),
            (n_factors, "n_factors"),
            (sharpe_ratio, "sharpe_ratio"),
            (factor_sharpe_ratio, "factor_sharpe_ratio"),
        )
    )
    try:
        t, n, k, total, own = np.broadcast_arrays(t, n, k, total, own)
    except ValueError:
        raise ValueError("the arguments of grs_power must have shapes that broadcast together") from None
    if not (np.isfinite(t).all() and (n >= 1).all() and (k >= 1).all() and (t - n - k >= 1).all()):
        raise ValueError(
            "grs_power needs at least one asset, one factor and T - N - K >= 1; it takes nobs, n_assets "
            "and n_factors in that order"
        )
    if not ((own >= 0).all() and (total >= own).all() and np.isfinite(total).all()):
        raise ValueError(
            "sharpe_ratio is of the factors and the test assets together, so it must be at least "
            "factor_sharpe_ratio, which must not be negative"
        )
    d2 = t - n - k
    critical: Any = stats.f.isf(1.0 - confidence_level, n, d2)
    size = np.hypot(1.0, own)  # squares of the ratios themselves could overflow
    with np.errstate(over="ignore", under="ignore"):
        noncentrality = t * ((total - own) / size) * (total / size + own / size)
    # scipy's noncentral F is wrong near zero, and NaN or a crash (scipy 1.9) at huge values, where the power
    # is 1 to the last digit
    none, certain = noncentrality < 1e-20, noncentrality > np.maximum(1e8, 100.0 * n * critical)
    with np.errstate(divide="ignore"):  # scipy 1.9 divides by zero on the way to the right number
        out: Any = stats.ncf.sf(critical, n, d2, np.where(none | certain, 1.0, noncentrality))
    power: Array = np.where(none, 1.0 - confidence_level, np.where(certain, 1.0, out))
    return power


@dataclass(frozen=True, eq=False)
class AlphaResult(Estimates):
    r"""Time-series regressions \(R_{it} = \alpha_i + \beta_i' f_t + \varepsilon_{it}\), one per test asset.

    ``alphas`` and ``betas`` (N x K) are the OLS estimates and ``rsquared`` the regressions'
    R-squared. ``cov`` maps ``"ols"`` (classical, with \(T - K - 1\) degrees of freedom; the
    default) and ``"robust"`` (heteroskedasticity- and, with ``lags``, autocorrelation-robust) to
    the N x N covariance of ``alphas``.

    The summary statistics of Fama and French (2015), with \(\bar r_i\) asset \(i\)'s mean
    return minus the cross-sectional average of the mean returns and \(A\) a cross-sectional
    average:

    - ``mean_absolute_alpha``: \(A|a_i|\);
    - ``relative_mean_absolute_alpha``: \(A|a_i| / A|\bar r_i|\);
    - ``unexplained_share``: \(A(\hat\alpha_i^2) / A(\hat\mu_i^2)\), the share of the
      cross-sectional variance of expected returns the model leaves unexplained, where
      \(\hat\alpha_i^2 = a_i^2 - s^2(a_i)\) and \(\hat\mu_i^2 = \bar r_i^2 - s^2(\bar r_i)\)
      remove sampling error (with the ``"ols"`` standard errors of the alphas, and for \(\bar r_i\),
      the mean return less its average over assets, the variance over time of that difference over T);
    - ``mean_rsquared``: the average R-squared.

    The two relative statistics are ``None`` when they cannot be estimated: with one test asset,
    or for ``unexplained_share`` when sampling error exceeds the dispersion of the mean returns.
    """

    names: list[str]
    alphas: Array
    betas: Array
    rsquared: Array
    cov: dict[str, Array]
    mean_absolute_alpha: float
    relative_mean_absolute_alpha: float | None
    unexplained_share: float | None
    mean_rsquared: float
    nobs: int
    factor_names: list[str]
    n_dropped: int = 0
    lags: int | str | None = None
    _default_kind: ClassVar[str] = "ols"
    _label: ClassVar[str] = "alphas"

    def plot(self, ax: Any = None, kind: str | None = None, confidence_level: float = 0.95) -> Any:
        """Each asset's alpha with its confidence interval (``conf_int``);
        returns the matplotlib Axes (drawn on ``ax`` if given; needs ``pip install aptests[plot]``)."""
        from ._plot import dots

        ci = self.conf_int(kind, confidence_level=confidence_level)
        return dots(self.alphas, self.names, "Alpha", ax, (ci[:, 1] - ci[:, 0]) / 2)

    def _estimates(self) -> Array:
        return self.alphas

    def _fixed_b_kinds(self) -> tuple[str, ...]:
        return ("robust",)

    def _regressors(self) -> int:
        return len(self.factor_names)

    def to_frame(self, kind: str | None = None, *, confidence_level: float | None = None) -> Any:
        """One row per test asset: ``alphas``, ``std_errors_<kind>`` and ``tstats_<kind>`` for
        ``"ols"`` and ``"robust"``, ``rsquared`` and ``beta_<factor>``.

        With ``kind`` or ``confidence_level`` the columns are instead ``alphas``, ``std_errors``,
        ``tstats``, ``pvalues`` and the confidence bounds ``lower`` and ``upper`` for one type of
        standard error (by default ``"ols"``) and one level (by default 0.95)."""
        if kind is not None or confidence_level is not None:
            return self._one_kind(kind, confidence_level)
        pd = pandas_module()
        check_unique(self.factor_names, "factors")
        check_unique(self.names, "test_assets")
        data: dict[str, Array] = {"alphas": self.alphas}
        for kind in ("ols", "robust"):
            data[f"std_errors_{kind}"] = self.std_errors(kind)
            data[f"tstats_{kind}"] = self.tstats(kind)
        data["rsquared"] = self.rsquared
        for j, name in enumerate(self.factor_names):
            data[f"beta_{name}"] = self.betas[:, j]
        return pd.DataFrame(data, index=self.names)

    def summary(self) -> str:
        """A text table of the alphas with their t-statistics, and the Fama-French summary statistics."""
        width = max(len(n) for n in self.names) + 2
        lines = [
            f"Time-series regressions on {len(self.factor_names)} factors, "
            f"T = {self._periods()}, N = {len(self.names)}",
            f"{'':{width}s}{'alpha':>12s}{'t ols':>10s}{'t robust':>10s}{'R^2':>8s}",
        ]
        t_ols, t_rob = self.tstats("ols"), self.tstats("robust")
        rows = [
            f"{name:{width}s}{self.alphas[i]:12.4g}{t_ols[i]:10.2f}{t_rob[i]:10.2f}{self.rsquared[i]:8.3f}"
            for i, name in enumerate(self.names)
        ]
        lines += shortened(rows, np.abs(t_rob))
        rel, share = self.relative_mean_absolute_alpha, self.unexplained_share
        lines.append(
            f"A|a| = {self.mean_absolute_alpha:.4g}, A|a|/A|r| = {_fmt(rel)}, "
            f"unexplained share = {_fmt(share)}, mean R^2 = {self.mean_rsquared:.3f}"
        )
        return "\n".join(lines)


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


@with_sample
def alphas(
    test_assets: ArrayLike, factors: ArrayLike, *, lags: Lags = 0, dropna: bool = False
) -> AlphaResult:
    r"""Each test asset's alpha from its time-series regression on the factors.

    The result also holds the betas, the R-squared and the summary statistics of Fama and French
    (2015).

    The standard errors are classical OLS ones (``"ols"``, the default) and heteroskedasticity- and
    autocorrelation-robust ones (``"robust"``, Newey-West with ``lags``); ``grs`` tests that the
    alphas are jointly zero. See ``AlphaResult`` for the summary statistics.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> portfolios[:, 0] += 0.01  # one portfolio is mispriced by 1% a month
    >>> result = apt.alphas(portfolios, factors, lags=3)
    >>> print(result)
    Time-series regressions on 3 factors, T = 240, N = 10
                    alpha     t ols  t robust     R^2
    asset_0      0.009558      6.84      6.16   0.930
    asset_1    -0.0003024     -0.23     -0.25   0.873
    asset_2    -0.0002725     -0.21     -0.21   0.933
    asset_3     -0.002271     -1.74     -1.73   0.951
    asset_4     -0.000765     -0.55     -0.51   0.937
    asset_5     -0.001245     -0.88     -0.87   0.808
    asset_6     -0.001904     -1.50     -1.46   0.959
    asset_7      0.001509      1.20      1.36   0.931
    asset_8     0.0006888      0.52      0.49   0.924
    asset_9     -0.000235     -0.19     -0.20   0.958
    A|a| = 0.001875, A|a|/A|r| = 0.692, unexplained share = 0.762, mean R^2 = 0.920
    >>> print(result.pvalues().round(3))
    [0.    0.817 0.831 0.081 0.585 0.38  0.134 0.229 0.603 0.849]
    ```
    """
    check_lags(lags)
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    if t - k - 1 < 1:
        raise ValueError(f"alphas needs T > K + 1 periods; got T={t}, K={k}")
    check_regressors(f, "factors", factors)
    check_assets(f, r, "test_assets", "factors", test_assets, joint=False)
    a, betas, e = ols(f, r)
    mu = f.mean(axis=0)
    fc = f - mu
    omega = fc.T @ fc / t
    sharpe2 = float(mu @ np.linalg.solve(omega, mu))
    w = 1.0 - fc @ np.linalg.solve(omega, mu)  # first row of (X'X/T)^-1 x_t
    cov = {
        "ols": e.T @ e / (t - k - 1) * (1.0 + sharpe2) / t,
        "robust": long_run(e * w[:, None], lags) / t,
    }
    rc = r - r.mean(axis=0)
    rsq = 1.0 - (e * e).sum(axis=0) / (rc * rc).sum(axis=0)
    dev_t = r - r.mean(axis=1, keepdims=True)  # each asset minus the cross-sectional average, per period
    dev = dev_t.mean(axis=0)
    var_dev = dev_t.var(axis=0, ddof=1) / t
    alpha2 = (a**2 - np.diag(cov["ols"])).mean()
    mu2 = (dev**2 - var_dev).mean()
    spread = np.abs(dev).mean()
    tiny = 1e-10 * float(r.std())  # mean returns equal up to rounding: nothing to explain
    return AlphaResult(
        names=column_names(test_assets, n, "asset"),
        alphas=a,
        betas=betas,
        rsquared=rsq,
        cov=cov,
        mean_absolute_alpha=float(np.abs(a).mean()),
        relative_mean_absolute_alpha=float(np.abs(a).mean() / spread) if spread > tiny else None,
        unexplained_share=float(alpha2 / mu2) if spread > tiny and mu2 > 0 else None,
        mean_rsquared=float(rsq.mean()),
        nobs=t,
        factor_names=column_names(factors, k, "factor"),
    )


@with_sample
def kan_zhou_f2(test_assets: ArrayLike, benchmarks: ArrayLike, *, dropna: bool = False) -> TestResult:
    r"""F test of \(\delta = 0\) given \(\alpha = 0\).

    Give returns in decimals that include the risk-free rate (0.01, not 1.01), not excess returns, for both
    panels: with excess returns \(\delta = 0\) has no meaning, and a model that prices the assets is
    rejected. For excess returns use ``grs``. As \(\alpha = 0\) is taken as given, the result depends
    on the level of the returns: adding the same constant to all of them changes it.

    The null is that the test assets cannot improve the benchmarks' global minimum-variance
    portfolio.

    \[ F_2 = \frac{T - K - N + 1}{N}\left(\frac{|\hat\Sigma_R|}{|\hat\Sigma_1|} - 1\right)
    \sim F(N,\ T - K - N + 1), \]

    where \(\hat\Sigma_R\) is the MLE residual covariance under \(\alpha = 0\) and
    \(\delta = \mathbf 1_N - \beta' \mathbf 1_K = 0\), and \(\hat\Sigma_1\) under \(\alpha = 0\)
    alone. Together with ``kan_zhou_f1`` it forms the step-down test of ``step_down``.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> benchmarks = 0.008 + 0.04 * rng.standard_normal((240, 3))  # risk-free rate included
    >>> weights = rng.dirichlet(np.ones(3), 5).T  # each fund is a mix of the benchmarks, plus noise
    >>> funds = benchmarks @ weights + 0.01 * rng.standard_normal((240, 5))
    >>> print(apt.kan_zhou_f2(funds, benchmarks))
    Kan-Zhou F2: 0.7744 ~ F(5, 233), p = 0.569 (null: delta = 0 | alpha = 0)
    ```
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


@with_sample
def huberman_kandel(
    test_assets: ArrayLike,
    benchmarks: ArrayLike,
    *,
    robust: bool = False,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> TestResult:
    r"""Huberman and Kandel (1987) joint test of \(\alpha = 0\) and \(\delta = 0\) (mean-variance spanning).

    Give returns in decimals that include the risk-free rate (0.01, not 1.01), not excess returns, for both
    panels: with excess returns \(\delta = 0\) has no meaning, and a model that prices the assets is
    rejected. For excess returns use ``grs``.

    With \(U = |\hat\Sigma| / |\hat\Sigma_R|\), the unrestricted over the restricted residual
    covariance determinant,

    \[ \text{HK} = \left(\frac{1}{\sqrt U} - 1\right)\frac{T - K - N}{N} \sim F\big(2N,\ 2(T - K - N)\big)
    \quad (N \ge 2), \]

    \[ \text{HK} = \left(\frac{1}{U} - 1\right)\frac{T - K - 1}{2} \sim F(2,\ T - K - 1)
    \quad (N = 1). \]

    These F tests assume normal i.i.d. residuals. With ``robust=True`` it is instead the GMM Wald
    test of Kan and Zhou (2012), robust to non-normality and conditional heteroskedasticity (and,
    with ``lags``, autocorrelation):

    \[ W = T\, a(\hat\Theta)' \hat\Omega^{-1} a(\hat\Theta), \]

    where \(a\) stacks \(\hat\alpha_i\) and \(1 - \sum_j \hat B_{ij}\) for each test asset and
    \(\hat\Omega\) is their Newey-West asymptotic covariance from the OLS moments
    \(\varepsilon_t \otimes [1, f_t']'\). Its p-value is from the fixed-b distribution (see ``grs``), and
    with ``fixed_b=False`` from the limit \(\chi^2(2N)\), as in the paper. It is not reliable
    when the assets are many for the periods, with either p-value: by default it rejects 14% of true nulls at
    the 5% level with 25 assets and 240 periods, and hardly any, true or false, when \(T\) is close to
    \(2N + K\), the least it takes. Use the F test there.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> benchmarks = 0.008 + 0.04 * rng.standard_normal((240, 3))  # risk-free rate included
    >>> weights = rng.dirichlet(np.ones(3), 5).T  # each fund is a mix of the benchmarks, plus noise
    >>> funds = benchmarks @ weights + 0.01 * rng.standard_normal((240, 5))
    >>> print(apt.huberman_kandel(funds, benchmarks))
    Huberman-Kandel: 0.8594 ~ F(10, 464), p = 0.572 (null: alpha = 0 and delta = 0)
    ```
    """
    check_lags(lags)
    if (lags or fixed_b) and not robust:
        raise ValueError("lags and fixed_b apply only with robust=True")
    r1, r2 = _spanning_inputs(benchmarks, test_assets, dropna)
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    _check_dims(t, k, n, 1, "huberman_kandel")
    if robust:
        if t <= 2 * n + k:  # the 2N restrictions need as many degrees of freedom, and T - K - 1 are left
            raise ValueError(f"huberman_kandel with robust=True needs T > 2N + K; got T={t}, N={n}, K={k}")
        refuse_level(r1, "benchmarks", benchmarks)
        record_factors(k)
        x = np.hstack([np.ones((t, 1)), r1])
        sxx_inv = np.linalg.inv(x.T @ x / t)
        theta = sxx_inv @ (x.T @ r2 / t)  # (K+1, N)
        eps = r2 - x @ theta
        a_mat = np.zeros((2, k + 1))
        a_mat[0, 0], a_mat[1, 1:] = 1.0, -1.0
        vals = (a_mat @ theta + np.array([[0.0], [1.0]])).T.ravel()  # alpha_i, 1 - sum_j B_ij per asset
        # influence of each asset's two restrictions: eps_it x_t' Sxx^-1 A'
        h = (eps[:, :, None] * (x @ sxx_inv @ a_mat.T)[:, None, :]).reshape(t, 2 * n)
        w = float(t * vals @ np.linalg.solve(long_run(h, lags), vals))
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


@with_sample
def kempf_memmel(test_assets: ArrayLike, benchmarks: ArrayLike, *, dropna: bool = False) -> TestResult:
    r"""Kempf and Memmel (2006) test of \(\delta = 0\), with \(\alpha\) left free.

    Give returns in decimals that include the risk-free rate (0.01, not 1.01), not excess returns, for both
    panels: with excess returns \(\delta = 0\) has no meaning, and a model that prices the assets is
    rejected. For excess returns use ``grs``.

    The null is that adding the test assets does not change the global minimum-variance portfolio.

    \[ \text{KM} = \frac{T - K - N}{N}\left(\frac{|\hat\Sigma_\delta|}{|\hat\Sigma|} - 1\right)
    \sim F(N,\ T - K - N), \]

    where \(\hat\Sigma_\delta\) is the MLE residual covariance under \(\delta = 0\) alone. Unlike
    ``kan_zhou_f2`` it does not condition on \(\alpha = 0\).

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> benchmarks = 0.008 + 0.04 * rng.standard_normal((240, 3))  # risk-free rate included
    >>> weights = rng.dirichlet(np.ones(3), 5).T  # each fund is a mix of the benchmarks, plus noise
    >>> funds = benchmarks @ weights + 0.01 * rng.standard_normal((240, 5))
    >>> print(apt.kempf_memmel(funds, benchmarks))
    Kempf-Memmel: 0.8334 ~ F(5, 232), p = 0.527 (null: delta = 0)
    ```
    """
    r1, r2 = _spanning_inputs(benchmarks, test_assets, dropna)
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    _check_dims(t, k, n, 1, "kempf_memmel")
    full, _, _, no_delta = _sigmas(r1, r2)
    d2 = t - k - n
    stat = d2 / n * np.expm1(no_delta - full)
    return TestResult("Kempf-Memmel", float(stat), float(stats.f.sf(stat, n, d2)), "F", (n, d2), "delta = 0")


@with_sample
def step_down(
    test_assets: ArrayLike, benchmarks: ArrayLike, *, dropna: bool = False
) -> tuple[TestResult, TestResult]:
    r"""Kan and Zhou (2012) step-down spanning test: returns \((F_1, F_2)\).

    Give returns in decimals that include the risk-free rate (0.01, not 1.01), not excess returns, for both
    panels: with excess returns \(\delta = 0\) has no meaning, and a model that prices the assets is
    rejected. For excess returns use ``grs``. \(F_1\) asks about the tangency
    portfolio for a riskless rate of zero, so both results depend on the level of the returns: adding the
    same constant to all of them changes them.

    The two statistics are independent under the joint null, so rejecting spanning when \(F_1\)
    rejects at level \(a_1\) or \(F_2\) at level \(a_2\) has size \(1 - (1 - a_1)(1 - a_2)\). Unlike
    the joint Huberman-Kandel test, a rejection says whether the means (\(F_1\)) or the
    minimum-variance portfolio (\(F_2\)) are what the benchmarks fail to span.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> benchmarks = 0.008 + 0.04 * rng.standard_normal((240, 3))  # risk-free rate included
    >>> weights = rng.dirichlet(np.ones(3), 5).T  # each fund is a mix of the benchmarks, plus noise
    >>> funds = benchmarks @ weights + 0.01 * rng.standard_normal((240, 5))
    >>> for test in apt.step_down(funds, benchmarks):
    ...     print(test)
    ...
    Kan-Zhou F1: 0.948 ~ F(5, 232), p = 0.451 (null: alpha = 0)
    Kan-Zhou F2: 0.7744 ~ F(5, 233), p = 0.569 (null: delta = 0 | alpha = 0)
    ```
    """
    return kan_zhou_f1(test_assets, benchmarks, dropna=dropna), kan_zhou_f2(
        test_assets, benchmarks, dropna=dropna
    )


@with_sample
def pesaran_yamagata(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    threshold_p: float | None = 0.05,
    small_sample: bool = True,
    dropna: bool = False,
) -> TestResult:
    r"""Pesaran and Yamagata (2024) test of \(\alpha = 0\) for many test assets (\(N\) may exceed \(T\)).

    Built from the OLS t-statistics \(t_i\) of the alphas, with \(v = T - K - 1\):

    \[ J = \frac{N^{-1/2} \sum_{i=1}^{N} \left(t_i^2 - \frac{v}{v-2}\right)}
    {\frac{v}{v-2} \sqrt{\frac{2(v-1)}{v-4} \left(1 + (N-1)\bar\rho^2\right)}}, \]

    where \(\bar\rho^2\) is the mean of the squared pairwise residual correlations
    \(\hat\rho_{ij}^2\) over all pairs, with pairs where \(v\hat\rho_{ij}^2 < z^2\) set to zero, for
    \(z = \Phi^{-1}\left(1 - \frac{p}{2(N-1)}\right)\) and \(p\) = ``threshold_p`` (``None``: keep
    every pair). The test is one-sided. \(J\) is standard normal under the null as \(N\) and \(T\) grow, but
    a sum of squares is skewed: the p-value is from a chi-square less its mean and over its standard
    deviation, whose degrees of freedom \(N (v-4) / ((v-1)(1 + (N-1)\bar\rho^2))\) match the variance above.
    In simulations a true null was rejected 5% of the time at the 5% level with it (T = 60 and 120, N = 10 to
    95), and 6% to 7% with the normal distribution of the paper, which ``small_sample=False`` gives. With
    strong volatility clustering that moves in common it was 6% to 8% against 8% to 10%.

    The test assumes residuals that are not autocorrelated, and has no ``lags``. A small autocorrelation is
    enough to reject a true null far too often, the more so with more assets: at T = 240, 0.1 gave 18% with 25
    assets and 38% with 100, and 0.2 gave 42% and 86%. With autocorrelated residuals use
    ``romano_wolf(..., lags="auto")``.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((120, 3))
    >>> stocks = factors @ rng.uniform(0.5, 1.5, (3, 300)) + 0.1 * rng.standard_normal((120, 300))
    >>> print(apt.pesaran_yamagata(stocks, factors))  # more assets than periods
    Pesaran-Yamagata: -0.3803 ~ standardized chi2(290.895), p = 0.639 (null: alpha = 0)
    ```
    """
    if threshold_p is not None:
        check_level(threshold_p, "threshold_p")
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    v = t - k - 1
    if v <= 4:
        raise ValueError(f"pesaran_yamagata needs T - K - 1 > 4; got {v}")
    check_regressors(f, "factors", factors)
    check_assets(f, r, "test_assets", "factors", test_assets, joint=False)
    alpha, _, e = ols(f, r)
    s2 = (e * e).sum(axis=0) / v
    mu, fc = f.mean(axis=0), f - f.mean(axis=0)
    tstat = alpha / np.sqrt(s2 * (1.0 / t + mu @ np.linalg.solve(fc.T @ fc, mu)))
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
    df = n * (v - 4.0) / ((v - 1.0) * (1.0 + (n - 1) * rho2))
    return _squares_test("Pesaran-Yamagata", float(stat), df if small_sample else None)


def _squares_test(name: str, stat: float, df: float | None) -> TestResult:
    """The one-sided test of a sum of squares less its mean and over its standard deviation: against a
    chi-square of ``df`` degrees of freedom treated the same way, or a normal for ``None``."""
    if df is None:
        return TestResult(name, stat, float(stats.norm.sf(stat)), "normal", (), "alpha = 0")
    p = float(stats.chi2.sf(df + np.sqrt(2.0 * df) * stat, df))
    return TestResult(name, stat, p, "standardized chi2", (df,), "alpha = 0")


@dataclass(frozen=True, eq=False)
class PowerEnhancementResult(Result):
    r"""Fan, Liao and Yao's (2015) power-enhanced test of \(\alpha = 0\).

    ``test`` is the test of \(J = J_0 + J_{wald}\); ``wald`` the test of the standardized Wald
    statistic \(J_{wald}\) alone; ``screening`` the screening component \(J_0\); ``screened`` the
    test assets whose alphas passed the screen (empty: \(J = J_{wald}\), the test is the quadratic
    test). ``alphas`` are the OLS alphas of the test assets labelled by ``names``, ``tstats`` the
    alphas divided by \(\hat v_j^{1/2}\), and an alpha passes the screen when its t-statistic exceeds
    ``screening_threshold`` in size. ``tstats`` is an array, not the ``tstats()`` method of the
    estimate results.
    """

    test: TestResult
    wald: TestResult
    screening: float
    screened: list[str]
    names: list[str]
    alphas: Array
    tstats: Array
    screening_threshold: float
    nobs: int
    n_dropped: int = 0
    lags: int | str | None = None

    def to_frame(self) -> Any:
        """One row per test asset: ``alphas``, ``tstats`` and ``screened`` (whether the alpha passed the
        screen)."""
        return pandas_module().DataFrame(
            {
                "alphas": self.alphas,
                "tstats": self.tstats,
                "screened": np.abs(self.tstats) > self.screening_threshold,
            },
            index=self.names,
        )

    def summary(self) -> str:
        """The test, its two parts and the screened test assets."""
        n = len(self.screened)
        passed = np.flatnonzero(np.abs(self.tstats) > self.screening_threshold)
        which = (
            "no alpha passed the screen, so the test is the Wald test"
            if n == 0
            else f"{n} alpha{'s' * (n > 1)} passed the screen (t-statistic beyond "
            f"{self.screening_threshold:.3g}): "
            + ", ".join(f"{self.names[j]} (t = {self.tstats[j]:.3g})" for j in passed[:10])
            + ", ..." * (n > 10)
        )
        return (
            f"Fan-Liao-Yao power-enhanced alpha test, T = {self._periods()}\n"
            f"{self.test._line()}\n{self.wald._line()}\nJ0 = {self.screening:.4g}; {which}"
        )


def _thresholded(corr: Array, level: float, soft: bool) -> Array:
    """Residual correlations with the off-diagonal entries below ``level`` in size set to zero and,
    ``soft``, the others moved towards zero by ``level``."""
    out = (
        np.sign(corr) * np.maximum(np.abs(corr) - level, 0.0)
        if soft
        else np.where(np.abs(corr) > level, corr, 0.0)
    )
    np.fill_diagonal(out, 1.0)
    return out


@with_sample
def fan_liao_yao(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    thresholding: Literal["soft", "hard"] = "soft",
    threshold_c: float = 1.5,
    small_sample: bool = True,
    dropna: bool = False,
) -> PowerEnhancementResult:
    r"""Fan, Liao and Yao's (2015) power-enhanced test of \(\alpha = 0\) for many test assets.

    \(N\) may exceed \(T\). With the OLS alphas \(\hat\alpha_j\), \(v = T - K - 1\),
    \(a = 1 - \bar f' (T^{-1} \sum_t f_t f_t')^{-1} \bar f\)
    and \(\hat v_j = v^{-1} \sum_t \hat u_{jt}^2 / (T a)\):

    \[ J_{wald} = \frac{T a\, \hat\alpha' \hat\Sigma_u^{-1} \hat\alpha - N m}{s \sqrt{2N}}, \qquad
    J_0 = \sqrt{N} \sum_{j \in \hat S} \hat\alpha_j^2 / \hat v_j, \qquad J = J_0 + J_{wald}, \]

    where \(m = v/(v-2)\) and \(s = m \sqrt{(v-1)/(v-4)}\) give the squared t-statistics their
    finite-sample mean and variance, \(\hat S\) holds the assets whose t-statistic
    \(|\hat\alpha_j| / \hat v_j^{1/2}\) exceeds the larger of \(\log(\log T) \sqrt{\log N}\) and the
    value that some alpha of a true model exceeds with probability of at most 1%, and
    \(\hat\Sigma_u\) is the residual covariance (divided by \(v\)) with its correlations thresholded
    at \(c \sqrt{\log N / T}\) with \(c\) = ``threshold_c``, ``thresholding`` ``"soft"`` (as in
    the paper's simulations) or ``"hard"``, which rejects a true null more often: 11% against 2% of the time
    at N = 100, T = 240 with correlations of 0.4 in blocks of 5 assets. A larger \(c\) is safer and
    has less power.

    \(J_0\) is seldom above zero under the null, so \(J\) has the distribution of
    \(J_{wald}\), one-sided: normal in the limit, and here a chi-square less its mean and over its standard
    deviation, as in ``pesaran_yamagata``, with \(N(v-4)/(v-1)\) degrees of freedom; under sparse
    alternatives, a few large alphas, \(J_0\) adds the power the quadratic test lacks.

    ``small_sample=False`` gives the paper's own formulas (section 4.2): \(T\) in place of \(v\),
    \(m = s = 1\), the normal distribution and the screen without the 1% rule. They need \(T\) of many
    hundreds. With ``threshold_c=1`` as well, the results are those of aptests 2.0.0 and earlier, which in
    simulations with independent errors rejected a true null 48% of the time at \(T = 60\) with 100 test
    assets, 27% at \(T = 120\) with 300 and 11% at \(T = 300\) with 300. The defaults reject 5.8%, 5.6% and
    5.8% of the time (10,000 samples), and are conservative when residuals are correlated in blocks and \(T\)
    is 300 or more (0.8% to 2.4%). For returns that resemble Kenneth French's 25 and 95 size and
    book-to-market portfolios, it was 6% to 12% at \(T = 60\), 5% to 9% at 120 and 3% to 5% at 750.

    The test assumes residuals that are not autocorrelated and a sparse residual covariance: with a factor as
    volatile as the residuals missing from the model, even one without a premium, it refused 36% of the
    samples and rejected a true null in 40% of the others (N = 100, T = 480). A small autocorrelation is
    enough to reject a true null far too often, the more so with more assets: at T = 240, 0.1 gave 19% with
    25 assets and 40% with 100, and 0.2 gave 43% and 87%. With autocorrelated residuals use
    ``romano_wolf(..., lags="auto")``.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> portfolios[:, 0] += 0.01  # one portfolio is mispriced by 1% a month
    >>> print(apt.fan_liao_yao(portfolios, factors))
    Fan-Liao-Yao power-enhanced alpha test, T = 240
    Fan-Liao-Yao: 157.9 ~ standardized chi2(9.87234), p = 1.57e-146 (null: alpha = 0)
    Fan-Liao-Yao Wald: 9.9 ~ standardized chi2(9.87234), p = 4.58e-08 (null: alpha = 0)
    J0 = 148; 1 alpha passed the screen (t-statistic beyond 3.33): asset_0 (t = 6.84)
    ```
    """
    if thresholding not in ("soft", "hard"):
        raise ValueError(f'thresholding must be "soft" or "hard"; got {thresholding!r}')
    if isinstance(threshold_c, bool) or not isinstance(threshold_c, int | float | np.number):
        raise TypeError(f"threshold_c must be a number, got {type(threshold_c).__name__}")
    if not (np.isfinite(threshold_c) and threshold_c >= 0):
        raise ValueError(f"threshold_c must be a number of at least 0; got {threshold_c!r}")
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    if n < 2:
        raise ValueError("fan_liao_yao needs at least 2 test assets")
    if small_sample and t - k - 1 <= 4:
        raise ValueError(f"fan_liao_yao needs T - K - 1 > 4; got T = {t}, K = {k}")
    if t - k - 1 < 1:
        raise ValueError(f"fan_liao_yao needs T > K + 1; got T = {t}, K = {k}")
    check_regressors(f, "factors", factors)
    check_assets(f, r, "test_assets", "factors", test_assets, joint=False)
    alpha, _, e = ols(f, r)
    fbar, fc = f.mean(axis=0), f - f.mean(axis=0)
    a = float(1.0 / (1.0 + fbar @ np.linalg.solve(fc.T @ fc / t, fbar)))  # the a of the docstring
    df = t - k - 1
    s2 = (e * e).sum(axis=0) / (df if small_sample else t)
    sd = np.sqrt((e * e).sum(axis=0))
    corr = (e.T @ e) / np.outer(sd, sd)
    rate, soft = np.sqrt(np.log(n) / t), thresholding == "soft"
    c = float(threshold_c)
    rho = _thresholded(corr, c * rate, soft)
    if np.linalg.eigvalsh(rho)[0] <= 1e-8:  # exactly singular matrices can round to tiny positives
        raise ValueError(
            f"the thresholded residual covariance is not positive definite with threshold_c = {c:g}; "
            "use a larger one (the residuals are strongly correlated, as when a factor is missing or "
            "a test asset repeats another)"
        )
    tstats = alpha / np.sqrt(s2 / (t * a))
    delta = float(np.log(np.log(t)) * np.sqrt(np.log(n)))
    chi2_df = n * (df - 4.0) / (df - 1.0) if small_sample else None
    mean, sd_wald = 1.0, np.sqrt(2.0 * n)  # of a squared t-statistic, and of the sum of N of them
    if small_sample:
        mean = df / (df - 2.0)
        sd_wald *= mean * np.sqrt((df - 1.0) / (df - 4.0))
        delta = max(delta, float(stats.t.isf(0.005 / n, df)))
    jwald = float((tstats @ np.linalg.solve(rho, tstats) - n * mean) / sd_wald)
    keep = np.abs(tstats) > delta
    j0 = float(np.sqrt(n) * np.sum(tstats[keep] ** 2))
    names = column_names(test_assets, n, "asset")
    check_unique(names, "test_assets")
    return PowerEnhancementResult(
        _squares_test("Fan-Liao-Yao", j0 + jwald, chi2_df),
        _squares_test("Fan-Liao-Yao Wald", jwald, chi2_df),
        j0,
        [names[j] for j in np.flatnonzero(keep)],
        names,
        alpha,
        tstats,
        delta,
        t,
    )


@with_sample
def pesaran_cd(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    robust: bool = True,
    dropna: bool = False,
    bootstrap: int | None = None,
    rng: int | np.random.Generator | None = None,
) -> TestResult:
    r"""Pesaran's (2021) test that the residuals of the factor model are not correlated across assets.

    \[ CD = \sqrt{\frac{2T}{N(N-1)}} \sum_{i<j} \hat\rho_{ij}, \]

    with \(\hat\rho_{ij}\) the correlations between the residuals of the time-series regressions of the
    test assets on a constant and the factors. \(CD\) is standard normal under the null as \(N\) and
    \(T\) grow, and the test is two-sided. \(N\) may exceed \(T\).

    A rejection means that the test assets share something the factors leave out, so tests that treat
    the residuals as independent across assets are not valid, and that a factor may be missing. The
    correlations are summed with their signs: positive and negative ones can cancel, so a value near zero
    does not show that the residuals are uncorrelated. ``residual_factor_check`` measures what is left
    in either direction.

    That limit assumes that the residuals' variances are constant. When volatility moves in common, as in
    stock returns, a true null is rejected too often: 15% to 17% of the time at the 5% level with moderate
    and 28% with strong volatility clustering (T = 240). By default the sum is divided instead by the
    root of the sum over the periods of its squared terms, which are uncorrelated under the null, and compared
    with ``bootstrap`` (999) samples in which every residual keeps its size and gets a random sign: 5% to 7%
    in simulations, also with strong clustering, and 5% to 10% against the normal distribution
    (``bootstrap=0``). It has less power on few assets. ``rng`` seeds the signs: without it the p-value
    differs a little from call to call. This version is not in Pesaran's paper; ``robust=False`` gives the
    paper's.
    Betas that drift over time also leave common movements in the residuals, which
    both versions report.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.pesaran_cd(portfolios, factors, rng=0))
    Robust Pesaran CD: 0.04162 ~ wild bootstrap, 999 draws, p = 0.967 (null: residuals not correlated across assets)
    >>> print(apt.pesaran_cd(portfolios, factors[:, :1], rng=0))  # leaves out two of the three factors
    Robust Pesaran CD: 8.544 ~ wild bootstrap, 999 draws, p = 0.001 (null: residuals not correlated across assets)
    ```
    """  # noqa: E501
    bootstrap = _bootstrap.default_draws(bootstrap if robust else bootstrap or 0, 0)
    if bootstrap and not robust:
        raise ValueError("bootstrap applies only with robust=True")
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    if n < 2:
        raise ValueError("pesaran_cd needs at least 2 test assets")
    if t <= k + 2:
        raise ValueError(f"pesaran_cd needs T > K + 2; got T={t}, K={k}")
    check_regressors(f, "factors", factors)
    check_assets(f, r, "test_assets", "factors", test_assets, joint=False)
    e = ols(f, r)[2]
    z = e / np.sqrt((e * e).sum(axis=0))
    each = (z.sum(axis=1) ** 2 - (z * z).sum(axis=1)) / 2  # each period's part of the sum over i < j
    scale = 1 / np.sqrt((each * each).sum()) if robust else np.sqrt(2 * t / (n * (n - 1)))
    stat = float(scale * each.sum())
    name = "Robust Pesaran CD" if robust else "Pesaran CD"
    null = "residuals not correlated across assets"
    if not bootstrap:
        return TestResult(name, stat, float(2 * stats.norm.sf(abs(stat))), "normal", (), null)
    gen, total, own, draws = np.random.default_rng(rng), z.sum(axis=1), (z * z).sum(axis=1), []
    size = max(1, 4_000_000 // z.size)
    for i in range(0, bootstrap, size):
        minus = gen.integers(0, 2, (min(size, bootstrap - i), t, n), dtype=np.int8)  # 1 for a sign of -1
        parts = ((total - 2 * np.einsum("dti,ti->dt", minus, z)) ** 2 - own) / 2
        draws.append(np.abs(parts.sum(axis=1)) / or_one(np.sqrt((parts * parts).sum(axis=1))))
    p = _bootstrap.pvalue(abs(stat), np.concatenate(draws))
    return TestResult(name, stat, p, _bootstrap.label("wild", bootstrap), (), null)
