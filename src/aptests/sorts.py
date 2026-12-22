"""Portfolio sorts and cross-sectional regressions on stock characteristics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _bootstrap
from ._common import (
    Array,
    Estimates,
    Lags,
    TestResult,
    as_numbers,
    check_lags,
    check_lags_below,
    check_regressors,
    check_returns,
    column_kinds,
    paired,
    pandas_module,
    with_sample,
)
from .data import _long_values, _stock_frames, _wide
from .two_pass import _long_run, llsw_lags, nw_bandwidth

__all__ = ["CharacteristicPremiaResult", "characteristic_premia", "monotonicity_test", "sort_portfolios"]


def _stock_panel(x: Any, name: str, shape: tuple[int, ...] | None = None) -> Array:
    """``x`` as numbers, missing values as NaN, of the shape of ``returns``."""
    a = as_numbers(x, name)
    if shape is None and (a.ndim != 2 or a.shape[0] < 2):
        raise ValueError(f"{name} must be periods x stocks with at least two periods, got shape {a.shape}")
    if shape is not None and a.shape != shape:
        raise ValueError(f"{name} must have the shape of returns, {shape}; got {a.shape}")
    if np.isinf(a).any():
        raise ValueError(f"{name} must hold finite numbers or NaN")
    return a


def _check_stock_returns(r: Array) -> None:
    if coded := column_kinds(r)["coded"]:
        raise ValueError(
            f"returns of stock {coded[0]} (counted from 0) hold a code for a missing value, such as -99.99, "
            "-999 or -99: replace it with NaN"
        )


def sort_portfolios(
    returns: Any,
    characteristic: Any,
    *,
    n_portfolios: int = 10,
    market_values: Any = None,
    breakpoint_stocks: Any = None,
    date: str = "date",
    asset: str = "asset",
) -> Any:
    r"""Returns of portfolios of stocks sorted on a characteristic, from the lowest to the highest.

    At the end of each period the stocks are sorted on the characteristic into ``n_portfolios`` groups,
    whose returns over the next period are averaged: with equal weights, or with ``market_values`` as
    weights (value-weighted). The breakpoints are the quantiles \(1/n, 2/n, \dots\) of the characteristic,
    interpolated linearly, over every stock that has one, or over the stocks marked in
    ``breakpoint_stocks`` (those on the NYSE, as Fama and French do, so that many tiny stocks do not fill
    the extreme groups). A stock whose characteristic equals a breakpoint goes to the group below it.

    A stock needs its characteristic (and market value) at the end of the period and its return in the
    next. Stocks that leave without a last return are left out of that period, which overstates returns
    when they leave because they failed: include delisting returns.

    Two forms of input, as in ``characteristic_portfolios``:

    - Arrays of periods x stocks, with NaN for missing values; ``breakpoint_stocks`` holds true and false.
      Row t of ``characteristic``, ``market_values`` and ``breakpoint_stocks`` must be known at the end
      of period t. Returns an array of periods - 1 rows and one column per portfolio.
    - Long pandas or Polars frames, one row per stock and date with the columns ``date`` and ``asset`` and
      one more column with the values. Returns a pandas DataFrame indexed by date, from the second date,
      with columns ``"1"`` (lowest) to ``"n"``.

    The last column minus the first is the return of the long-short portfolio. ``monotonicity_test`` tests
    whether mean returns rise from portfolio to portfolio.
    """
    if isinstance(n_portfolios, bool) or not isinstance(n_portfolios, int | np.integer) or n_portfolios < 2:
        raise ValueError(f"n_portfolios must be a whole number of at least 2; got {n_portfolios!r}")
    extras = {"market_values": market_values, "breakpoint_stocks": breakpoint_stocks}
    if hasattr(returns, "columns") or hasattr(characteristic, "columns"):
        pd = pandas_module("sort_portfolios with frames")
        r, cube, dates, stocks, names = _stock_frames(
            pd, returns, characteristic, date, asset, "characteristic"
        )
        if len(names) != 1:
            raise ValueError(
                f"characteristic must have one column besides {date} and {asset}, not {len(names)}"
            )
        wide: dict[str, Any] = dict.fromkeys(extras)
        for name, x in extras.items():
            if x is None:
                continue
            if not hasattr(x, "columns"):
                raise TypeError(f"give {name} as a long frame too, like returns")
            frame = _wide(pd, x, name, date, asset)
            if len(columns := frame.columns.get_level_values(0).unique()) != 1:
                raise ValueError(
                    f"{name} must have one column besides {date} and {asset}, not {len(columns)}"
                )
            frame = frame[columns[0]].reindex(index=dates, columns=stocks)
            wide[name] = _marks(frame) if name == "breakpoint_stocks" else _long_values(frame, name)
        out = sort_portfolios(r, cube[:, :, 0], n_portfolios=n_portfolios, **wide)
        return pd.DataFrame(out, index=dates[1:], columns=[str(i + 1) for i in range(n_portfolios)])

    r = _stock_panel(returns, "returns")
    c = _stock_panel(characteristic, "characteristic", r.shape)[:-1]
    _check_stock_returns(r)
    known = np.isfinite(c)
    held = known & np.isfinite(r[1:])
    weights = np.ones_like(c)
    if market_values is not None:
        weights = _stock_panel(market_values, "market_values", r.shape)[:-1]
        if (weights < 0).any():
            raise ValueError("market_values must not be negative")
        held &= weights > 0  # NaN is not
    marked = known
    if breakpoint_stocks is not None:
        marks = np.asarray(breakpoint_stocks)
        if marks.shape != r.shape or marks.dtype != bool:
            raise ValueError(f"breakpoint_stocks must hold true and false in the shape of returns, {r.shape}")
        marked = known & marks[:-1]
    out = np.empty((len(c), n_portfolios))
    levels = np.arange(1, n_portfolios) / n_portfolios
    for t in range(len(c)):
        if not marked[t].any():
            raise ValueError(f"no stock to take the breakpoints from in period {t} (counted from 0)")
        group = np.searchsorted(np.quantile(c[t, marked[t]], levels), c[t, held[t]])  # ties go below
        total = np.bincount(group, weights[t, held[t]], n_portfolios)
        if (total == 0).any():
            raise ValueError(
                f"portfolio {int(np.argmin(total)) + 1} of {n_portfolios} has no stock at the end of period "
                f"{t} (counted from 0): use fewer portfolios, or start later; a characteristic with many "
                "equal values, such as zeros, cannot be split between them"
            )
        out[t] = np.bincount(group, weights[t, held[t]] * r[t + 1, held[t]], n_portfolios) / total
    return out


def _marks(frame: Any) -> np.ndarray:
    """A wide frame of true and false as an array, false where a stock has no row."""
    values = frame.to_numpy(dtype=object)
    missing = frame.isna().to_numpy()
    if not all(isinstance(v, bool | np.bool_) for v in values[~missing]):
        raise ValueError("breakpoint_stocks must hold true and false")
    return np.where(missing, False, values).astype(bool)


@with_sample
def monotonicity_test(
    returns: ArrayLike,
    *,
    method: Literal["conservative", "patton_timmermann"] = "conservative",
    increasing: bool = True,
    lags: Lags = 0,
    dropna: bool = False,
    bootstrap: int = 999,
    rng: int | np.random.Generator | None = None,
) -> TestResult:
    r"""Test that mean returns rise at every step across sorted portfolios.

    The columns of ``returns`` are portfolios in the order of the sort, as ``sort_portfolios`` gives them.
    With \(\hat\Delta_i\) the mean of column \(i + 1\) less that of column \(i\) and \(s_i\) its standard
    error, the statistic is \(J = \min_i \hat\Delta_i / s_i\). A small p-value is evidence that the means
    rise at every step. That asks more than the t-test of the last portfolio against the first, which one
    extreme portfolio can decide. ``increasing=False`` tests that the means fall.

    - ``method="conservative"`` (Romano and Wolf 2013): the null is that some step is flat or falls,
      whatever the others do. The p-value is the largest of those of the single steps at the value \(J\).
    - ``method="patton_timmermann"`` (Patton and Timmermann 2010): the p-value is for portfolios with
      equal means. It has more power, but it is valid only if the relation is known to rise everywhere or
      nowhere. With five portfolios, one flat step and three steep ones it rejected 61% of the time at 5%,
      where the default rejected 4%.

    The p-values are from a circular block bootstrap of the periods with blocks of ``lags + 1``
    (``"auto"``: the length by Politis and White 2004). With few periods or small steps the default test
    seldom rejects, so a large p-value does not show that the relation is not monotonic.
    """
    _bootstrap.check_draws(bootstrap)
    if bootstrap == 0:
        raise ValueError("monotonicity_test is a bootstrap test and needs at least 99 draws; 999 is common")
    if method not in ("conservative", "patton_timmermann"):
        raise ValueError(f"method must be 'conservative' or 'patton_timmermann', got {method!r}")
    check_lags(lags)
    x, _ = paired(returns, np.zeros((len(as_numbers(returns, "returns")), 1)), "returns", "", dropna, False)
    if x.shape[1] < 2:
        raise ValueError("monotonicity_test needs at least two portfolios, in the columns of returns")
    check_returns(x, "returns", returns, joint=False)
    d = np.diff(x, axis=1) * (1.0 if increasing else -1.0)
    mean = d.mean(axis=0)
    lags = _bootstrap.auto_lags(lags, bootstrap, d)
    rows = _bootstrap.block_indices(len(d), bootstrap, lags, np.random.default_rng(rng), 2)
    draws = _bootstrap.resample(rows, lambda ix: d[ix].mean(axis=0)) - mean
    se = draws.std(axis=0)
    if (se <= 1e-12 * np.abs(d).max(axis=0)).any():
        raise ValueError("two neighbouring portfolios differ by a constant, or not at all")
    stat, draws = float((mean / se).min()), draws / se
    if method == "conservative":
        p = max(_bootstrap.pvalue(stat, column) for column in draws.T)
    else:
        p = _bootstrap.pvalue(stat, draws.min(axis=1))
    null = "a step is flat or falls" if increasing else "a step is flat or rises"
    return TestResult(
        "Monotonicity test",
        stat,
        p,
        _bootstrap.label("block", bootstrap),
        (),
        null if method == "conservative" else "all means are equal",
    )


@dataclass(frozen=True, eq=False)
class CharacteristicPremiaResult(Estimates):
    r"""Premia of stock characteristics from period-by-period cross-sectional regressions.

    ``premia`` are the averages over the periods of the slopes in ``slopes`` (one row per period of
    returns, from the second), with ``names`` ``"const"`` and the characteristics. ``cov`` maps
    ``"fama_macbeth"``, the only type, to their covariance, from the variation of the slopes over time
    (Newey-West with ``lags``). ``n_stocks`` is the number of stocks in each regression and
    ``mean_rsquared`` the average R-squared. ``nobs`` counts the regressions.
    """

    names: list[str]
    premia: Array
    cov: dict[str, Array]
    slopes: Array
    n_stocks: NDArray[np.int_]
    mean_rsquared: float
    nobs: int
    lags: int | str
    _default_kind: ClassVar[str] = "fama_macbeth"
    _label: ClassVar[str] = "premia"

    def _estimates(self) -> Array:
        return self.premia

    def _fixed_b_kinds(self) -> tuple[str, ...]:
        return ("fama_macbeth",)

    def summary(self) -> str:
        """A text table of the premia with their standard errors, t-statistics and p-values."""
        return (
            f"Cross-sectional regressions on characteristics, {self.nobs} periods, "
            f"{self.n_stocks.min()} to {self.n_stocks.max()} stocks (mean {self.n_stocks.mean():.0f}), "
            f"lags = {self.lags}, mean R^2 = {self.mean_rsquared:.3f}\n" + self._table()
        )


def characteristic_premia(
    returns: Any,
    characteristics: Any,
    *,
    date: str = "date",
    asset: str = "asset",
    lags: Lags = 0,
) -> CharacteristicPremiaResult:
    r"""Premia of stock characteristics by Fama and MacBeth's (1973) cross-sectional regressions.

    In each period the returns of the stocks are regressed on a constant and their characteristics at the
    end of the period before; the premia are the averages of the slopes over time, and their standard
    errors come from the variation of the slopes (Newey-West with ``lags``). A premium says how much the
    expected return rises with one unit of the characteristic, the others held fixed. Unlike the betas of
    ``fama_macbeth``, characteristics are observed, so no correction for estimated regressors is needed.

    Equal weights let the many small stocks decide, and extreme values of a characteristic can too: it is
    common to use ranks or winsorised values, and to leave out the smallest stocks.

    Input takes the two forms of ``characteristic_portfolios``: arrays, ``returns`` periods x stocks and
    ``characteristics`` periods x stocks x characteristics with NaN for missing values, where row t is
    known at the end of period t; or long pandas or Polars frames, one row per stock and date. A stock
    enters a period's regression when it has the return and every characteristic.
    """
    check_lags(lags)
    names = None
    if hasattr(returns, "columns") or hasattr(characteristics, "columns"):
        pd = pandas_module("characteristic_premia with frames")
        returns, characteristics, _, _, names = _stock_frames(
            pd, returns, characteristics, date, asset, "characteristics"
        )
    r = _stock_panel(returns, "returns")
    c = as_numbers(characteristics, "characteristics")
    if c.ndim != 3 or c.shape[:2] != r.shape or c.shape[2] == 0:
        raise ValueError(
            f"characteristics must be periods x stocks x characteristics, with the periods and stocks of "
            f"returns, {r.shape}; got shape {c.shape}"
        )
    if np.isinf(c).any():
        raise ValueError("characteristics must be finite numbers or NaN")
    _check_stock_returns(r)
    k = c.shape[2]
    names = names or [f"characteristic_{i}" for i in range(k)]
    use = np.isfinite(r[1:]) & np.isfinite(c[:-1]).all(axis=2)
    count = use.sum(axis=1)
    if (few := np.flatnonzero(count < k + 2)).size:
        raise ValueError(
            f"period {few[0]} (counted from 0) has {count[few[0]]} stocks with every characteristic and a "
            f"return in the next period, and the regression needs at least {k + 2}"
        )
    slopes, rsq = np.empty((len(use), k + 1)), np.empty(len(use))
    for t, row in enumerate(use):
        x, y = c[t, row], r[t + 1, row]
        try:
            check_regressors(x, "characteristics")
        except ValueError as error:
            raise ValueError(f"period {t} (counted from 0): {error}") from None
        size, xc, yc = x.std(axis=0), x - x.mean(axis=0), y - y.mean()
        b = np.linalg.lstsq(xc / size, yc, rcond=None)[0] / size
        slopes[t] = [y.mean() - x.mean(axis=0) @ b, *b]
        e, total = yc - xc @ b, yc @ yc
        rsq[t] = 1.0 - e @ e / total if total > 0 else 0.0
    premia = slopes.mean(axis=0)
    h = slopes - premia
    check_lags_below(lags, len(h))
    lags = nw_bandwidth(h) if lags == "auto" else llsw_lags(len(h)) if lags == "llsw" else lags
    return CharacteristicPremiaResult(
        ["const", *names],
        premia,
        {"fama_macbeth": _long_run(h, lags) / len(h)},
        slopes,
        count,
        float(rsq.mean()),
        len(h),
        lags if isinstance(lags, str) else int(lags),
    )
