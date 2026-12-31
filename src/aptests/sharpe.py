"""Inference on Sharpe ratios: confidence intervals and the test of a difference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, stats

from ._base import Array, Lags, check_flag, check_integer, check_lags, check_level, pandas_module
from ._hac import llsw_lags, long_run, nw_bandwidth
from ._inputs import as_matrix, as_panel, check_size, check_values, column_names, paired
from ._results import Estimates, Result, TestResult, shortened
from ._sample import with_sample

__all__ = ["DeflatedSharpeResult", "SharpeResult", "deflated_sharpe", "sharpe_ratio", "sharpe_test"]


@dataclass(frozen=True, eq=False)
class SharpeResult(Estimates):
    """Sharpe ratios of several return series, with delta-method standard errors and intervals.

    ``cov`` maps ``"robust"`` (the only type) to a diagonal matrix of the squared standard errors:
    each series is estimated on its own, so covariances between the ratios are not estimated (use
    ``sharpe_test`` to compare two). ``std_errors()``, ``tstats()`` (against zero) and ``pvalues()``
    use it; ``conf_int()`` uses ``confidence_level`` unless given another.

    ``nobs``, ``n_dropped`` and ``lags`` have one entry per series: the periods used, the missing ones
    left out by ``dropna=True`` and the Newey-West lags (chosen series by series with ``"auto"``);
    ``lags`` is ``"andrews"`` for that option.
    """

    names: list[str]
    sharpe_ratios: Array
    cov: dict[str, Array]
    confidence_level: float
    nobs: Array | None = None
    n_dropped: Array | None = None
    lags: Array | str | None = None
    _default_kind: ClassVar[str] = "robust"
    _label: ClassVar[str] = "sharpe_ratio"

    def _estimates(self) -> Array:
        return self.sharpe_ratios

    def _fixed_b_kinds(self) -> tuple[str, ...]:
        return ("robust",)

    def conf_int(
        self, kind: str | None = None, *, confidence_level: float | None = None, fixed_b: bool = False
    ) -> Array:
        """Confidence intervals for the Sharpe ratios, shape (N, 2): lower and upper bounds (with
        ``fixed_b=True``, from the fixed-b distribution for each series' lags)."""
        level = self.confidence_level if confidence_level is None else confidence_level
        return super().conf_int(kind, confidence_level=level, fixed_b=fixed_b)

    def to_frame(self, kind: str | None = None, *, confidence_level: float | None = None) -> Any:
        """The Sharpe ratios, standard errors and interval bounds as a pandas DataFrame, one row per
        name in ``names``. With ``kind`` (``"robust"``) or ``confidence_level`` the t-statistics and
        p-values against zero are added."""
        if kind is not None or confidence_level is not None:
            level = self.confidence_level if confidence_level is None else confidence_level
            return self._one_kind(kind, level)
        pd = pandas_module()
        ci = self.conf_int()
        data = {
            "sharpe_ratio": self.sharpe_ratios,
            "std_errors": self.std_errors(),
            "lower": ci[:, 0],
            "upper": ci[:, 1],
        }
        return pd.DataFrame(data, index=self.names)

    def summary(self) -> str:
        """A text table of the Sharpe ratios, standard errors and confidence intervals."""
        width = max(len(n) for n in self.names) + 2
        pct = f"{100 * self.confidence_level:g}%"
        ci = self.conf_int()
        se = self.std_errors()
        rows = []
        for i, name in enumerate(self.names):
            ci_str = f"[{ci[i, 0]:.4f}, {ci[i, 1]:.4f}]"
            rows.append(f"{name:{width}s}{self.sharpe_ratios[i]:10.4f}{se[i]:11.4f}{ci_str:>24s}")
        return "\n".join(
            [
                "Sharpe ratios per period (times the square root of 12 per year for months)",
                f"{'':{width}s}{'sharpe':>10s}{'std error':>11s}{pct + ' interval':>24s}",
                *shortened(rows, np.abs(self.tstats())),
            ]
        )


def _moments(x: Array) -> tuple[Array, Array, Array]:
    """Sharpe ratios of the columns of ``x``, the influence rows of (mean, E[x^2]), and the gradient."""
    mu, m2 = x.mean(axis=0), (x**2).mean(axis=0)
    var = x.var(axis=0)
    if np.any(var <= (1e-12 * np.abs(x).max(axis=0)) ** 2):
        raise ValueError("a return series is constant, so its Sharpe ratio is not defined")
    h = np.hstack([x - mu, x**2 - m2])
    grad = np.concatenate([m2 / var**1.5, -mu / (2 * var**1.5)])
    return mu / np.sqrt(var), h, grad


def sharpe_ratio(
    returns: ArrayLike, *, confidence_level: float = 0.95, lags: Lags = 0, dropna: bool = False
) -> SharpeResult:
    r"""Sharpe ratio of each column of ``returns``, with a robust confidence interval.

    ``returns`` should be excess returns. The Sharpe ratio \(\hat\mu / \hat\sigma\), with
    \(\hat\sigma^2\) the mean squared deviation (divisor T, not T - 1), is per period (multiply by
    \(\sqrt{12}\) for monthly data to annualise, if the returns are not autocorrelated). Its standard
    error comes from the delta method applied to the mean and the second moment, with a Newey-West
    covariance with ``lags`` (Lo 2002). It is valid for non-normal and, with ``lags``, autocorrelated
    returns. For i.i.d. normal returns it is close to \(\sqrt{(1 + \widehat{SR}^2/2)/T}\).

    With ``dropna``, each column's missing values are dropped separately.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.sharpe_ratio(factors))
    Sharpe ratios per period (times the square root of 12 per year for months)
                  sharpe  std error            95% interval
    series_0      0.0398     0.0647       [-0.0869, 0.1666]
    series_1      0.1667     0.0661        [0.0371, 0.2963]
    series_2      0.1147     0.0654       [-0.0136, 0.2429]
    ```
    """
    check_level(confidence_level)
    check_lags(lags)
    check_flag(dropna, "dropna")
    x = as_panel(returns, "returns") if dropna else as_matrix(returns, "returns")
    check_size(x, "returns", returns)
    check_values(x, "returns", returns)
    names = column_names(returns, x.shape[1], "series")
    sr, se = np.empty(x.shape[1]), np.empty(x.shape[1])
    nobs, used = np.empty(x.shape[1], dtype=int), []
    for i in range(x.shape[1]):
        xi = x[np.isfinite(x[:, i]), i : i + 1]
        if xi.shape[0] < 3:
            raise ValueError(f"returns column {names[i]} needs at least three observations")
        s, h, grad = _moments(xi)
        nobs[i] = len(xi)
        h = (h @ grad)[:, None]  # the influence of each period on the ratio, which has no unit
        used.append(nw_bandwidth(h) if lags == "auto" else llsw_lags(len(h)) if lags == "llsw" else lags)
        sr[i], se[i] = s[0], np.sqrt(long_run(h, used[i])[0, 0] / xi.shape[0])
    cov = {"robust": np.diag(se**2)}
    chosen = "andrews" if lags == "andrews" else np.array(used, dtype=int)
    return SharpeResult(names, sr, cov, confidence_level, nobs, x.shape[0] - nobs, chosen)


@with_sample
def sharpe_test(
    returns1: ArrayLike,
    returns2: ArrayLike,
    *,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> TestResult:
    r"""Test that two return series have the same Sharpe ratio (Ledoit and Wolf 2008).

    The statistic is \(z = (\widehat{SR}_1 - \widehat{SR}_2)/\text{se}\), standard normal under the
    null, with the standard error from the delta method applied to the two means and second moments
    and a Newey-West covariance with ``lags``. Unlike the Jobson-Korkie and Memmel test, it is valid
    for fat-tailed and, with ``lags``, autocorrelated returns. Ledoit and Wolf use a prewhitened
    kernel with an automatic bandwidth, and a studentised bootstrap for small samples; here the
    bandwidth is ``lags``. ``returns1`` and ``returns2`` are excess returns over the same periods.
    The p-value is from the fixed-b distribution of Kiefer and Vogelsang (2005) for the Newey-West lags used,
    which over-rejects less than the limit; ``fixed_b=False`` gives the limit.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.sharpe_test(portfolios[:, 0], portfolios[:, 1]))
    Ledoit-Wolf Sharpe ratio test: -0.3742 ~ fixed-b(1, 0.00416667), p = 0.709 (null: SR_1 = SR_2)
    ```
    """
    check_lags(lags)
    a, b = paired(returns1, returns2, "returns1", "returns2", dropna)
    if a.shape[1] != 1 or b.shape[1] != 1:
        raise ValueError("sharpe_test compares two single return series")
    sr, h, grad = _moments(np.hstack([a, b]))
    grad = grad * np.array([1.0, -1.0, 1.0, -1.0])  # gradient of SR_1 - SR_2
    se = np.sqrt(max(float(long_run((h @ grad)[:, None], lags)[0, 0]), 0.0) / a.shape[0])
    if se <= 1e-8 / np.sqrt(a.shape[0]):
        raise ValueError(
            "returns1 and returns2 are proportional, so their Sharpe ratios are equal by construction"
        )
    z = float((sr[0] - sr[1]) / se)
    return TestResult(
        "Ledoit-Wolf Sharpe ratio test", z, float(2 * stats.norm.sf(abs(z))), "normal", (), "SR_1 = SR_2"
    )


@dataclass(frozen=True, eq=False)
class DeflatedSharpeResult(Result):
    r"""Sharpe ratios judged against the best that chance alone would give (``deflated_sharpe``).

    One entry per series: ``sharpe_ratios`` (per period), ``expected_maximum``, the Sharpe ratio expected of
    the best of ``n_trials`` strategies without any skill, ``probabilities``, the deflated Sharpe ratio of
    Bailey and López de Prado (2014), that is, the probability that the true ratio exceeds that maximum,
    and ``minimum_periods``, the length of sample for which that probability would be 0.95 at the estimated
    ratio (infinite when no length would do).
    """

    names: list[str]
    sharpe_ratios: Array
    expected_maximum: Array
    probabilities: Array
    minimum_periods: Array
    n_trials: int
    nobs: NDArray[np.int_]
    n_dropped: NDArray[np.int_]

    def to_frame(self) -> Any:
        """One row per series as a pandas DataFrame (needs pandas)."""
        columns = ("sharpe_ratios", "expected_maximum", "probabilities", "minimum_periods", "nobs")
        return pandas_module().DataFrame({c: getattr(self, c) for c in columns}, index=self.names)

    def summary(self) -> str:
        """A text table with one line per series."""
        width = max(len(n) for n in self.names) + 2
        rows = [
            f"{n:{width}s}{s:10.4f}{m:14.4f}{p:12.4f}{need:14.0f}{t:8d}"
            for n, s, m, p, need, t in zip(
                self.names,
                self.sharpe_ratios,
                self.expected_maximum,
                self.probabilities,
                self.minimum_periods,
                self.nobs,
                strict=True,
            )
        ]
        dropped = int(np.sum(self.n_dropped))
        return "\n".join(
            [
                f"Deflated Sharpe ratios (per period) after {self.n_trials} trial{'s' * (self.n_trials != 1)}"
                + f"; {dropped} missing values dropped" * (dropped > 0),
                f"{'':{width}s}{'sharpe':>10s}{'luck':>14s}{'P(above)':>12s}{'periods':>14s}{'T':>8s}",
                *shortened(rows, self.probabilities),
                "luck: the expected best of the trials without skill; periods: needed for P(above) = 0.95",
            ]
        )


def deflated_sharpe(
    returns: ArrayLike, n_trials: int, *, sharpe_variance: float | None = None, dropna: bool = False
) -> DeflatedSharpeResult:
    r"""Deflated Sharpe ratio: the probability that a strategy is better than the best of many by luck.

    Of ``n_trials`` strategies without skill, the best still shows a positive Sharpe ratio. Bailey and
    López de Prado (2014) give its expected value

    \[ SR_0 = \sqrt{V}\left((1 - \gamma)\Phi^{-1}\!\left(1 - \tfrac1M\right)
    + \gamma\,\Phi^{-1}\!\left(1 - \tfrac1{M e}\right)\right), \]

    with \(M\) the number of trials, \(V\) the variance of their Sharpe ratios and \(\gamma\) Euler's
    constant, and the probability that the strategy's true ratio is above it,

    \[ \Phi\!\left(\frac{(\widehat{SR} - SR_0)\sqrt{T - 1}}
    {\sqrt{1 - \hat\gamma_3\widehat{SR} + \tfrac{\hat\gamma_4 - 1}{4}\widehat{SR}^2}}\right), \]

    with the skewness \(\hat\gamma_3\) and kurtosis \(\hat\gamma_4\) (3 for a normal) of ``returns``, each
    column a strategy. A probability above 0.95 is evidence of skill. With ``n_trials=1`` it is their
    probabilistic Sharpe ratio, against zero.

    ``n_trials`` must count every strategy tried, not only those kept. The formula is for independent
    trials; variants of one idea count as fewer. ``sharpe_variance`` is \(V\), per period, best
    estimated from the Sharpe ratios of all the trials; without it \(V = 1/T\), the variance when no trial has
    any skill. Returns are excess returns, taken as independent over time: with autocorrelation the
    standard error is wrong, and ``sharpe_ratio`` with ``lags`` gives a robust one. With the return series of
    all the trials, ``romano_wolf`` uses their actual correlation instead of these approximations.

    With ``dropna``, each column's missing values are dropped separately.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> strategies = 0.04 * rng.standard_normal((240, 50))  # 50 strategies without skill
    >>> best = strategies[:, np.argmax(apt.sharpe_ratio(strategies).sharpe_ratios)]
    >>> print(apt.deflated_sharpe(best, n_trials=50))
    Deflated Sharpe ratios (per period) after 50 trials
                  sharpe          luck    P(above)       periods       T
    series_0      0.1244        0.1469      0.3667          1012     240
    luck: the expected best of the trials without skill; periods: needed for P(above) = 0.95
    ```
    """
    n_trials = check_integer(n_trials, "n_trials", 1)
    if sharpe_variance is not None and not (0 < sharpe_variance < np.inf):
        raise ValueError(f"sharpe_variance must be a positive number; got {sharpe_variance!r}")
    check_flag(dropna, "dropna")
    x = as_panel(returns, "returns") if dropna else as_matrix(returns, "returns")
    check_size(x, "returns", returns)
    check_values(x, "returns", returns)
    n = x.shape[1]
    names = column_names(returns, n, "series")
    out = np.empty((4, n))
    nobs = np.isfinite(x).sum(axis=0)
    for i in range(n):
        xi = x[np.isfinite(x[:, i]), i]
        t = len(xi)
        if t < 4:
            raise ValueError(f"returns column {names[i]} needs at least four observations")
        sr = _moments(xi[:, None])[0][0]
        z = (xi - xi.mean()) / xi.std()
        spread = 1.0 - (z**3).mean() * sr + ((z**4).mean() - 1.0) / 4 * sr**2
        if spread <= 1e-10:
            raise ValueError(f"returns column {names[i]} takes only two values; no spread to judge it by")
        best = _expected_maximum(n_trials) * np.sqrt(1 / t if sharpe_variance is None else sharpe_variance)
        ahead = sr - best
        need = _periods_needed(sr, spread, n_trials, sharpe_variance)
        out[:, i] = sr, best, stats.norm.cdf(ahead * np.sqrt((t - 1) / spread)), need
    return DeflatedSharpeResult(names, out[0], out[1], out[2], out[3], n_trials, nobs, len(x) - nobs)


def _periods_needed(sr: float, spread: float, trials: int, variance: float | None) -> float:
    """The length of sample at which the probability of ``deflated_sharpe`` is 0.95. The expected maximum
    falls with it when it rests on the variance 1/T of trials without skill."""
    best, z = _expected_maximum(trials), float(stats.norm.ppf(0.95)) * np.sqrt(spread)
    if variance is not None:
        ahead = sr - best * np.sqrt(variance)
        return float(1.0 + (z / ahead) ** 2) if ahead > 0 else np.inf
    if sr <= 0:
        return np.inf
    most = 2.0 + 1.001 * ((best + z) / sr) ** 2
    return float(optimize.brentq(lambda t: (sr - best / np.sqrt(t)) * np.sqrt(t - 1.0) - z, 1.0, most))


def _expected_maximum(m: int) -> float:
    """The approximate expected maximum of ``m`` independent standard normals, 0 for one."""
    if m == 1:
        return 0.0
    tail: Any = stats.norm.isf([1 / m, 1 / (m * np.e)])
    return float((1 - np.euler_gamma) * tail[0] + np.euler_gamma * tail[1])
