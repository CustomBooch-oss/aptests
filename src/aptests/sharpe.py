"""Inference on Sharpe ratios: confidence intervals and the test of a difference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ._common import (
    Array,
    Estimates,
    Lags,
    TestResult,
    as_matrix,
    as_panel,
    check_flag,
    check_lags,
    check_level,
    check_size,
    check_values,
    column_names,
    paired,
    pandas_module,
    with_sample,
)
from .two_pass import _long_run, llsw_lags, nw_bandwidth

__all__ = ["SharpeResult", "sharpe_ratio", "sharpe_test"]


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
        self, kind: str | None = None, confidence_level: float | None = None, *, fixed_b: bool = False
    ) -> Array:
        """Confidence intervals for the Sharpe ratios, shape (N, 2): lower and upper bounds (with
        ``fixed_b=True``, from the fixed-b distribution for each series' lags)."""
        level = self.confidence_level if confidence_level is None else confidence_level
        return super().conf_int(kind, level, fixed_b=fixed_b)

    def to_frame(self, kind: str | None = None, *, confidence_level: float | None = None) -> Any:
        """The Sharpe ratios, standard errors and interval bounds as a pandas DataFrame, one row per
        name in ``names``. With ``kind`` (``"robust"``) or ``confidence_level`` the t-statistics and
        p-values against zero are added."""
        if kind is not None or confidence_level is not None:
            return self._one_kind(kind, confidence_level)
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
        lines = [f"{'':{width}s}{'sharpe':>10s}{'std error':>11s}{pct + ' interval':>24s}"]
        for i, name in enumerate(self.names):
            ci_str = f"[{ci[i, 0]:.4f}, {ci[i, 1]:.4f}]"
            lines.append(f"{name:{width}s}{self.sharpe_ratios[i]:10.4f}{se[i]:11.4f}{ci_str:>24s}")
        return "\n".join(lines)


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
        sr[i], se[i] = s[0], np.sqrt(_long_run(h, used[i])[0, 0] / xi.shape[0])
    cov = {"robust": np.diag(se**2)}
    chosen = "andrews" if lags == "andrews" else np.array(used, dtype=int)
    return SharpeResult(names, sr, cov, confidence_level, nobs, x.shape[0] - nobs, chosen)


@with_sample
def sharpe_test(
    returns1: ArrayLike, returns2: ArrayLike, *, lags: Lags = 0, fixed_b: bool = False, dropna: bool = False
) -> TestResult:
    r"""Test that two return series have the same Sharpe ratio (Ledoit and Wolf 2008).

    The statistic is \(z = (\widehat{SR}_1 - \widehat{SR}_2)/\text{se}\), standard normal under the
    null, with the standard error from the delta method applied to the two means and second moments
    and a Newey-West covariance with ``lags``. Unlike the Jobson-Korkie and Memmel test, it is valid
    for fat-tailed and, with ``lags``, autocorrelated returns. Ledoit and Wolf use a prewhitened
    kernel with an automatic bandwidth, and a studentised bootstrap for small samples; here the
    bandwidth is ``lags``. ``returns1`` and ``returns2`` are excess returns over the same periods.
    ``fixed_b=True`` takes the p-value from the fixed-b distribution of Kiefer and Vogelsang (2005) for the
    Newey-West lags used, which over-rejects less when ``lags`` is not small relative to T.
    """
    check_lags(lags)
    a, b = paired(returns1, returns2, "returns1", "returns2", dropna)
    if a.shape[1] != 1 or b.shape[1] != 1:
        raise ValueError("sharpe_test compares two single return series")
    sr, h, grad = _moments(np.hstack([a, b]))
    grad = grad * np.array([1.0, -1.0, 1.0, -1.0])  # gradient of SR_1 - SR_2
    se = np.sqrt(max(float(_long_run((h @ grad)[:, None], lags)[0, 0]), 0.0) / a.shape[0])
    if se <= 1e-8 / np.sqrt(a.shape[0]):
        raise ValueError(
            "returns1 and returns2 are proportional, so their Sharpe ratios are equal by construction"
        )
    z = float((sr[0] - sr[1]) / se)
    return TestResult(
        "Ledoit-Wolf Sharpe ratio test", z, float(2 * stats.norm.sf(abs(z))), "normal", (), "SR_1 = SR_2"
    )
