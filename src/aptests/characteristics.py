"""Portfolio sorts, characteristic portfolios and regressions on stock characteristics."""

from __future__ import annotations

import contextlib
import datetime
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _bootstrap
from ._base import Array, Lags, check_integer, check_lags, check_lags_below, pandas_module
from ._dates import DATE_RANGES, day_label, parse_dates, polars_values
from ._hac import llsw_lags, long_run, nw_bandwidth
from ._inputs import (
    _floats,
    as_numbers,
    as_panel,
    check_regressors,
    check_returns,
    check_unique,
    column_kinds,
    listed,
    paired,
    refuse_lazy,
    takes_gross,
    with_intercept,
)
from ._results import Estimates, TestResult
from ._sample import with_sample

__all__ = [
    "CharacteristicPremiaResult",
    "characteristic_portfolios",
    "characteristic_premia",
    "monotonicity_test",
    "sort_portfolios",
]


def _rank_weights(c: Array, held: NDArray[np.bool_]) -> Array:
    """Weights of Kozak, Nagel and Santosh (2020), eqs. 31-32: in each row, the ranks of the values
    present among the held assets (ties averaged), over their count plus one, centred and divided by
    the sum of absolute deviations; missing values and assets not held weigh zero."""
    from scipy.stats import rankdata

    ok = held & np.isfinite(c)
    n = ok.sum(axis=1, keepdims=True)
    rc = rankdata(np.where(ok, c, np.inf), axis=1) / (n + 1)  # the missing rank last, apart
    dev = np.where(ok, rc - np.sum(np.where(ok, rc, 0.0), axis=1, keepdims=True) / np.maximum(n, 1), 0.0)
    scale = np.abs(dev).sum(axis=1, keepdims=True)
    weights: Array = np.divide(dev, scale, out=np.zeros_like(dev), where=scale > 0)
    return weights


def _wide(pd: Any, x: Any, name: str, date: str, asset: str) -> Any:
    """A long pandas or Polars frame as a pandas frame with columns (value column, asset) by date."""
    refuse_lazy(x, name)
    frame = x if hasattr(x, "iloc") else pd.DataFrame({c: polars_values(x[c]) for c in x.columns})
    named = [c for c in (date, asset) if c in getattr(frame.index, "names", ()) and c not in frame.columns]
    if named:  # as after set_index or groupby
        frame = frame.reset_index(level=named)
    missing = [c for c in (date, asset) if c not in frame.columns]
    if len(missing) == 2 and hasattr(x, "iloc"):
        raise ValueError(
            f"{name} has neither a column {date!r} nor {asset!r}: give long frames, one row per stock and "
            "date (name the columns with date and asset), or arrays of periods x stocks (.to_numpy()), whose "
            "results have no dates"
        )
    if missing:
        raise ValueError(
            f"{name} has no column {listed(missing)}; name the columns (or index levels) with date and asset"
        )
    for column in (date, asset):
        if frame[column].isna().any():
            row = int(frame[column].isna().argmax())
            raise ValueError(f"{name}: the {column} is missing in row {row}")
    text = len(frame) > 0 and isinstance(frame[date].iloc[0], str | datetime.date)  # a Timestamp is a date
    if text and frame[date].dtype.kind != "M":  # text sorts 02/2001 before 10/2000
        days = pd.Index(list(frame[date].unique()), dtype=object)
        parsed = dict(zip(days, parse_dates(pd, days, name, f"column {date}"), strict=True))
        frame = frame.assign(**{date: frame[date].astype(object).map(parsed)})
    repeated = frame.duplicated([date, asset])
    if repeated.any():
        first = frame[repeated]  # by column, as a row would turn the asset into a float
        raise ValueError(f"{name}: asset {first[asset].iloc[0]} appears twice on {first[date].iloc[0]}")
    return frame.set_index([date, asset]).unstack(asset)


def _long_values(x: Any, name: str) -> Array:
    """The values of a frame as floats, those of nullable columns included; dates and text are refused."""
    try:
        return as_numbers(x.to_numpy(), name)
    except TypeError:
        if not all(getattr(t, "kind", "O") in "iuf" for t in x.dtypes):
            raise
        return _floats(x)


def _refuse_odd_dates(pd: Any, counts: NDArray[np.int_], dates: Any, date: str) -> None:
    """Refuse a date with the returns of a few stocks only, or none, between dates with many: a delisting in
    the middle of the month, say. It would count as a period of its own, and the periods around it would
    pair returns with the wrong characteristics."""
    near = np.pad(counts, 30)  # the most stocks on the 30 dates before and after each
    before = np.array([near[i : i + 30].max() for i in range(len(counts))])
    after = np.array([near[i + 31 : i + 61].max() for i in range(len(counts))])
    after[-1] = counts[-2] if len(counts) > 1 else 0  # nothing follows the last
    odd = 4 * counts < np.minimum(before, after)
    monthly = False
    days = pd.Index(list(dates))  # numbers held as objects become numbers
    first, last = DATE_RANGES[2]
    if getattr(days.dtype, "kind", "O") in "iuf" and first <= days[0] and days[-1] <= last:  # 20000131
        with contextlib.suppress(ValueError):  # other numbers
            days = parse_dates(pd, days, "", date)
    if hasattr(days, "to_period") and len(days) > 2:  # a DatetimeIndex
        gaps = np.diff(days.to_numpy()) / np.timedelta64(1, "D")
        monthly = bool(np.median(gaps) >= 20)
        if monthly:  # or longer: one date a month
            same = np.diff(12 * np.asarray(days.year) + np.asarray(days.month)) == 0
            pairs = np.flatnonzero(same & (counts[1:] + counts[:-1] > 0))
            odd[[i if counts[i] <= counts[i + 1] else i + 1 for i in pairs]] = True
    odd[0] = odd[0] and counts[0] > 0  # characteristics can start before the returns
    if odd.any():
        i = int(np.argmax(odd))
        if counts[i] == 0:
            end = "month" if monthly else "period"
            raise ValueError(
                f"no stock has a return on {day_label(dates[i])}, a {date} of the characteristics between "
                f"those of the returns: date both alike, for example at the end of the {end}"
            )
        raise ValueError(
            f"returns has {counts[i]} stock{'s' * int(counts[i] != 1)} on {day_label(dates[i])}, against "
            f"{max(before[i], after[i])} on a {date} near it: a {date} of a few stocks counts as a period of "
            "its own. Give every stock of a period the same date, a delisting return that of its month; "
            "where markets keep different holidays, leave out the dates on which most are closed"
        )


def _stock_frames(
    pd: Any, returns: Any, characteristics: Any, date: str, asset: str, label: str
) -> tuple[Array, Array, Any, Any, list[str]]:
    """Long frames of returns and characteristics as arrays, periods x stocks (x characteristics), with
    their dates, stocks and names of the characteristics. ``label`` is the caller's word for the second."""
    if not (hasattr(returns, "columns") and hasattr(characteristics, "columns")):
        raise TypeError(f"give returns and {label} both as long frames or both as arrays")
    r = _wide(pd, returns, "returns", date, asset)
    c = _wide(pd, characteristics, label, date, asset)
    values = r.columns.get_level_values(0).unique()
    if len(values) != 1:
        raise ValueError(f"returns must have one column besides {date} and {asset}, got {len(values)}")
    columns = list(c.columns.get_level_values(0).unique())
    names = [str(n) for n in columns]
    if not names:
        raise ValueError(f"{label} has no column besides {date} and {asset}")
    check_unique(names, label)
    try:
        dates = r.index.union(c.index).sort_values()
    except TypeError:
        raise TypeError(
            f"the {date} columns of returns and {label} are of different types, {r.index.dtype} and "
            f"{c.index.dtype}: write both alike, for example as months, with "
            f'pandas.PeriodIndex(frame[{date!r}].astype(str), freq="M")'
        ) from None
    if len(dates) > 2 and not len(r.index.intersection(c.index)):
        raise ValueError(
            f"returns and {label} share no {date}, such as {day_label(r.index[0])} and "
            f"{day_label(c.index[0])}: date both alike, for example at the end of the month"
        )
    # characteristics after the last return, or before the last date ahead of the first, price nothing
    dates = dates[dates <= r.index.max()]
    early = dates[dates < r.index.min()]
    dates = dates[dates >= early[-1]] if len(early) else dates
    given, known = (x.columns.get_level_values(1).unique() for x in (r, c))
    if not given.isin(known).any():
        raise ValueError(f"returns and {label} share no {asset}, such as {given[0]!r} and {known[0]!r}")
    stocks = given.union(known)
    r = r[values[0]].reindex(index=dates, columns=stocks)
    _refuse_odd_dates(pd, r.notna().to_numpy().sum(axis=1), dates, date)
    cube = np.stack([_long_values(c[n].reindex(index=dates, columns=stocks), n) for n in columns], axis=-1)
    return _long_values(r, "returns"), cube, dates, stocks, names


def characteristic_portfolios(
    returns: Any, characteristics: Any, *, date: str = "date", asset: str = "asset"
) -> Any:
    """Returns of long-short portfolios that weight stocks by characteristic ranks, as in KNS (2020).

    The portfolios of Kozak, Nagel and Santosh (2020), one per characteristic: test assets or
    candidate factors for characteristic-based models.

    In each period the stocks are ranked on each characteristic of the period before; the weights are
    the ranks centred and divided by the sum of their absolute deviations, so each portfolio is long
    half a unit and short half a unit whatever the number of stocks, and the risk-free rate cancels.
    A stock's weight in a period needs its return in that period; a missing characteristic weighs
    zero. A period in which a characteristic is missing or the same for every stock is refused: start
    the data when every characteristic does, and carry forward those that come out less often than returns.

    Two forms of input:

    - Arrays: ``returns`` periods x stocks and ``characteristics`` periods x stocks x
      characteristics, with NaN for missing values. Row t of the characteristics must be known at
      the end of period t. Returns an array of periods - 1 rows (the periods from the second) and
      one column per characteristic.
    - Long pandas or Polars frames, one row per stock and date, with the columns named by ``date``
      and ``asset``: ``returns`` with one more column, the return, and ``characteristics`` with one
      column per characteristic, each known at the end of its date (needs pandas). Rows are matched
      by date and asset. Returns a pandas DataFrame indexed by date, from the second date, with one
      column per characteristic. Periods follow the sorted dates of both frames, so a date missing
      from both is skipped, not a gap: the next return is then paired with older characteristics.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> size = rng.standard_normal((120, 200))
    >>> returns = 0.01 + 0.1 * rng.standard_normal((120, 200))
    >>> returns[1:] -= 0.01 * size[:-1]  # large stocks earn less in the next period
    >>> value = rng.standard_normal((120, 200))
    >>> portfolios = apt.characteristic_portfolios(returns, np.stack([size, value], axis=2))
    >>> print(portfolios.shape)  # one long-short portfolio per characteristic
    (119, 2)
    >>> print(apt.sharpe_ratio(portfolios))
    Sharpe ratios per period (times the square root of 12 per year for months)
                  sharpe  std error            95% interval
    series_0     -1.2671     0.1235      [-1.5092, -1.0251]
    series_1     -0.0648     0.0922       [-0.2455, 0.1158]
    ```
    """
    if hasattr(returns, "columns") or hasattr(characteristics, "columns"):
        pd = pandas_module("characteristic_portfolios with frames")
        r, cube, dates, _, names = _stock_frames(pd, returns, characteristics, date, asset, "characteristics")
        return pd.DataFrame(characteristic_portfolios(r, cube), index=dates[1:], columns=names)
    r, c = as_numbers(returns, "returns"), as_numbers(characteristics, "characteristics")
    if r.ndim != 2 or c.ndim != 3 or c.shape[:2] != r.shape:
        raise ValueError(
            f"returns must be periods x stocks and characteristics periods x stocks x characteristics, "
            f"got shapes {r.shape} and {c.shape}"
        )
    if r.shape[0] < 2:
        raise ValueError("characteristic portfolios need at least two periods")
    if np.isinf(r).any() or np.isinf(c).any():
        raise ValueError("returns and characteristics must be finite numbers or NaN")
    _check_stock_returns(r)
    for k in range(c.shape[2]):
        _check_codes(c[:, :, k], f"characteristic {k}")
    held = np.isfinite(r[1:])
    empty = np.flatnonzero(~held.any(axis=1))
    if empty.size:
        raise ValueError(f"no stock has a return in period {empty[0] + 1} (counted from 0)")
    rets = np.where(held, r[1:], 0.0)
    out: Array = np.empty((len(rets), c.shape[2]))
    for k in range(c.shape[2]):
        weights = _rank_weights(c[:-1, :, k], held)
        flat = np.flatnonzero(~weights.any(axis=1))
        if flat.size:
            raise ValueError(
                f"characteristic {k} is missing or the same at the end of period {flat[0]} (counted from 0) "
                "for every stock with a return in the next, so its portfolio holds nothing "
                f"({flat.size} such periods): "
                "start when every characteristic does, and carry those that come out less often than the "
                "returns forward"
            )
        out[:, k] = np.sum(weights * rets, axis=1)
    return out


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


# Runs of nines that files put for a missing characteristic, whatever its unit.
_CODES = (-99.0, -99.9, -99.99, -999.0, -999.9, -999.99, -9999.0, -9999.99, -99999.0, -999999.0)


def _check_stock_returns(r: Array) -> None:
    if coded := column_kinds(r)["coded"]:
        raise ValueError(
            f"returns of stock {coded[0]} (counted from 0) hold a code for a missing value, such as -99.99, "
            "-999 or -99: replace it with NaN"
        )


def _check_codes(c: Array, name: str) -> None:
    """Refuse a characteristic whose lowest value is a code for a missing one, far below all others: its
    stocks would rank lowest."""
    known = c[np.isfinite(c)]
    low = float(known.min(initial=0.0))
    if low in _CODES and not (known[known != low] <= low / 3).any():
        raise ValueError(
            f"{name} has the value {low:g} {int((known == low).sum())} times and no other near it, a code "
            "for a missing value in many files: replace it with NaN"
        )


def _check_scale(x: Array, name: str) -> None:
    """Refuse values so large or small that their squares overflow or vanish."""
    largest = np.nanmax(np.abs(x), initial=0.0)
    if largest and not 1e-100 < largest < 1e100:
        raise ValueError(
            f"{name}: the largest value is {largest:.1g} in size, too {'large' if largest > 1 else 'small'} "
            "to compute with; give it in other units"
        )


def _breakpoints(x: Array, n: int) -> Array:
    """The quantiles 1/n, 2/n, ... of x, interpolated linearly as in ``np.quantile``. Their positions come
    from integers, as rounding would put a quantile that equals a value of x just below or above it."""
    x = np.sort(x)
    below, rest = np.divmod(np.arange(1, n) * (len(x) - 1), n)
    above = np.minimum(below + 1, len(x) - 1)
    out: Array = np.where(rest == 0, x[below], x[below] + (x[above] - x[below]) * (rest / n))
    return out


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

    **Timing: the characteristic of period t is matched with the return of period t + 1.** If your data
    already hold, beside each return, the characteristic known before it, shift them as
    ``characteristic_premia`` shows; otherwise the sort is one period late.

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
      one more column with the values. A date missing from both ``returns`` and ``characteristic`` is
      skipped, not a gap. Returns a pandas DataFrame indexed by date, from the second date,
      with columns ``"1"`` (lowest) to ``"n"``.

    The last column minus the first is the return of the long-short portfolio. ``monotonicity_test`` tests
    whether mean returns rise from portfolio to portfolio.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> size = rng.standard_normal((120, 200))
    >>> returns = 0.01 + 0.1 * rng.standard_normal((120, 200))
    >>> returns[1:] -= 0.01 * size[:-1]  # large stocks earn less in the next period
    >>> portfolios = apt.sort_portfolios(returns, size, n_portfolios=5)
    >>> print(portfolios.mean(axis=0).round(4))
    [ 0.0207  0.0146  0.0118  0.0059 -0.0052]
    >>> print(apt.monotonicity_test(portfolios, increasing=False, rng=0))
    Monotonicity test: 1.348 ~ block bootstrap, 999 draws, p = 0.094 (null: a step is flat or rises)
    ```
    """
    n_portfolios = check_integer(n_portfolios, "n_portfolios", 2)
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
            if (none := np.flatnonzero(frame[:-1].isna().all(axis=1))).size:
                raise ValueError(
                    f"{name} has no value for any of these stocks on {day_label(dates[none[0]])} "
                    f"({none.size} such dates): give it on every {date} of the characteristic"
                )
            wide[name] = _marks(frame) if name == "breakpoint_stocks" else _long_values(frame, name)
        out = sort_portfolios(r, cube[:, :, 0], n_portfolios=n_portfolios, **wide)
        return pd.DataFrame(out, index=dates[1:], columns=[str(i + 1) for i in range(n_portfolios)])

    r = _stock_panel(returns, "returns")
    c = _stock_panel(characteristic, "characteristic", r.shape)[:-1]
    _check_stock_returns(r)
    _check_codes(c, "characteristic")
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
    for t in range(len(c)):
        if not marked[t].any():
            raise ValueError(f"no stock to take the breakpoints from in period {t} (counted from 0)")
        group = np.searchsorted(_breakpoints(c[t, marked[t]], n_portfolios), c[t, held[t]])  # ties go below
        total = np.bincount(group, weights[t, held[t]], n_portfolios)
        if (total == 0).any():
            raise ValueError(
                f"portfolio {int(np.argmin(total)) + 1} of {n_portfolios} has no stock at the end of period "
                f"{t} (counted from 0): use fewer portfolios, or start later; a characteristic with many "
                "equal values, such as zeros, cannot be split between them"
            )
        out[t] = np.bincount(group, weights[t, held[t]] * r[t + 1, held[t]], n_portfolios) / total
    return out


def _marks(frame: Any) -> NDArray[np.bool_]:
    """A wide frame of true and false as an array, false where a stock has no row."""
    values = frame.to_numpy(dtype=object)
    missing = frame.isna().to_numpy()
    if not all(isinstance(v, bool | np.bool_) for v in values[~missing]):
        raise ValueError("breakpoint_stocks must hold true and false")
    marks: NDArray[np.bool_] = np.where(missing, False, values).astype(bool)
    return marks


@takes_gross  # only the steps between the portfolios count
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
    error from the bootstrap draws (so it changes a little with ``rng``),
    the statistic is \(J = \min_i \hat\Delta_i / s_i\). A small p-value is evidence that the means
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

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> means = np.array([0.0, 0.01, 0.02, 0.03, 0.04])  # rising from portfolio to portfolio
    >>> quintiles = means + 0.04 * rng.standard_normal((240, 5))
    >>> print(apt.monotonicity_test(quintiles, rng=0))
    Monotonicity test: 1.721 ~ block bootstrap, 999 draws, p = 0.047 (null: a step is flat or falls)
    ```
    """
    _bootstrap.check_draws(bootstrap, "monotonicity_test")
    if method not in ("conservative", "patton_timmermann"):
        raise ValueError(f"method must be 'conservative' or 'patton_timmermann', got {method!r}")
    check_lags(lags)
    x, _ = paired(returns, np.zeros((len(as_panel(returns, "returns")), 1)), "returns", "", dropna)
    if x.shape[1] < 2:
        raise ValueError("monotonicity_test needs at least two portfolios, in the columns of returns")
    check_returns(x, "returns", returns, joint=False)
    d = np.diff(x, axis=1) * (1.0 if increasing else -1.0)
    mean = d.mean(axis=0)
    lags = _bootstrap.auto_lags(lags, bootstrap, d)
    rows = _bootstrap.Resamples(len(d), bootstrap, lags, np.random.default_rng(rng), 2)
    draws = rows.means(d - mean)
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

    **Timing: the characteristics of period t are matched with the returns of period t + 1.** If your data
    already hold, beside each return, the characteristics known before it, move them back one period, or
    every regression is one period late and a fast-moving signal seems to predict little. In a long frame
    with monthly period dates: ``characteristics.assign(date=characteristics["date"] - 1)``. Turn other
    dates into periods first, in both frames: ``pd.PeriodIndex(frame["date"].astype(str), freq="M")``. With
    arrays, add an empty period before the returns and after the characteristics: ``np.concatenate([gap, returns])``
    and ``np.concatenate([characteristics, gap[:, :, None]])`` with ``gap = np.full((1, N), np.nan)`` and
    one characteristic.

    In each period the returns of the stocks are regressed on a constant and their characteristics at the
    end of the period before; the premia are the averages of the slopes over time, and their standard
    errors come from the variation of the slopes (Newey-West with ``lags``; the variance divides by T, not
    T - 1). With fewer than about 25 periods pass ``fixed_b=True`` to ``pvalues`` and ``conf_int``. A
    premium says how much the expected return rises with one unit of the characteristic, the others held fixed. Unlike the betas of
    ``fama_macbeth``, characteristics are observed, so no correction for estimated regressors is needed.

    Equal weights let the many small stocks decide, and extreme values of a characteristic can too: it is
    common to use ranks or winsorised values, and to leave out the smallest stocks.

    Input takes the two forms of ``characteristic_portfolios``: arrays, ``returns`` periods x stocks and
    ``characteristics`` periods x stocks x characteristics with NaN for missing values, where row t is
    known at the end of period t; or long pandas or Polars frames, one row per stock and date, where a
    date missing from both frames is skipped, not a gap. A stock
    enters a period's regression when it has the return and every characteristic.

    ```pycon
    >>> import numpy as np
    >>> import pandas as pd
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> size = rng.standard_normal((120, 200))
    >>> returns = 0.01 + 0.1 * rng.standard_normal((120, 200))
    >>> returns[1:] -= 0.01 * size[:-1]  # large stocks earn less in the next period
    >>> months = pd.period_range("2010-01", periods=120, freq="M")
    >>> rows = pd.MultiIndex.from_product([months, range(200)], names=["date", "asset"])
    >>> size = pd.DataFrame({"size": size.ravel()}, index=rows)
    >>> returns = pd.DataFrame({"return": returns.ravel()}, index=rows)
    >>> print(apt.characteristic_premia(returns, size))
    Cross-sectional regressions on characteristics, 119 periods, 200 to 200 stocks (mean 200), lags = 0, mean R^2 = 0.013
               estimate   std_error   tstat    pvalue
    const      0.009623   0.0007327   13.13  2.12e-39
    size      -0.009582   0.0006359  -15.07  2.61e-51
    ```
    """  # noqa: E501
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
            + " (for one characteristic add an axis: x[:, :, None])"
            * (c.ndim == 2)
        )
    if np.isinf(c).any():
        raise ValueError("characteristics must be finite numbers or NaN")
    _check_scale(r, "returns")
    _check_stock_returns(r)
    for j in range(c.shape[2]):
        _check_codes(c[:, :, j], f"characteristic {names[j] if names else j}")
        _check_scale(c[:, :, j], f"characteristic {names[j] if names else j}")
    k = c.shape[2]
    names = names or [f"characteristic_{i}" for i in range(k)]
    use = np.isfinite(r[1:]) & np.isfinite(c[:-1]).all(axis=2)
    if len(use) < 2:
        raise ValueError(
            f"characteristic_premia needs at least 3 periods, got {len(r)}: the standard errors come from "
            "the variation of the slopes over time, and the characteristics of the last period have no return"
        )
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
        with_intercept(names),
        premia,
        {"fama_macbeth": long_run(h, lags) / len(h)},
        slopes,
        count,
        float(rsq.mean()),
        len(h),
        lags if isinstance(lags, str) else int(lags),
    )
