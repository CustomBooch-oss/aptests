"""Shared input handling and result types."""

from __future__ import annotations

import importlib
import warnings
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from functools import wraps
from inspect import signature
from typing import Any, ClassVar, Literal, ParamSpec, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

Array = NDArray[np.float64]
P = ParamSpec("P")
T = TypeVar("T")


@dataclass(frozen=True)
class TestResult:
    """Outcome of a hypothesis test.

    ``df`` holds the degrees of freedom of the reference distribution (``(d1, d2)`` for an F test,
    ``(d,)`` for a chi-square test, ``()`` for a standard normal reference, and ``(p, b)`` for the
    ``"fixed-b"`` reference of ``fixed_b=True``: ``p`` restrictions and the bandwidth ``b = (lags + 1) / T``).

    ``nobs`` is the number of periods the test used and ``n_dropped`` the number that ``dropna=True``
    left out. ``lags`` are the Newey-West lags used: with ``lags="auto"`` or ``"llsw"`` the number chosen,
    ``"andrews"`` for that option, whose kernel has no number of lags, and ``None`` for a test without
    lags.
    """

    __test__ = False  # not a pytest test class

    name: str
    statistic: float
    pvalue: float
    distribution: str
    df: tuple[float, ...]
    null: str
    nobs: int | None = None
    n_dropped: int = 0
    lags: int | str | None = None

    def __post_init__(self) -> None:
        # Plain numbers, so the repr reads statistic=1.23 rather than statistic=np.float64(1.23)
        object.__setattr__(self, "statistic", float(self.statistic))
        object.__setattr__(self, "pvalue", float(self.pvalue))
        if self.nobs is not None:
            object.__setattr__(self, "nobs", int(self.nobs))

    def __str__(self) -> str:
        return self._line(f"; {self.n_dropped} of {(self.nobs or 0) + self.n_dropped} periods dropped")

    def _line(self, note: str = "") -> str:
        """The result on one line. The result it belongs to leaves out the note on dropped periods."""
        dist = self.distribution
        if self.df:
            dist += "(" + ", ".join(f"{d:g}" for d in self.df) + ")"
        return (
            f"{self.name}: {self.statistic:.4g} ~ {dist}, p = {self.pvalue:.3g} "
            f"(null: {self.null}{note * (self.n_dropped > 0)})"
        )


def pandas_module(what: str = "to_frame") -> Any:
    try:
        return importlib.import_module("pandas")
    except ImportError as exc:
        raise ImportError(f"{what} needs pandas: pip install pandas") from exc


def _non_numeric_columns(x: object) -> list[str]:
    """Names of the date, time or text columns of a Polars or pandas frame. Polars turns a date
    column into a number of days, so it would otherwise be read as a return series."""
    schema: Any = getattr(x, "schema", None)
    if schema is not None and hasattr(schema, "items"):  # Polars
        return [str(n) for n, t in schema.items() if not (t.is_numeric() or str(t) == "Boolean")]
    dtypes: Any = getattr(x, "dtypes", None)
    if dtypes is not None and hasattr(dtypes, "items"):  # pandas
        return [str(n) for n, t in dtypes.items() if getattr(t, "kind", "O") not in "biuf"]
    return []


def _floats(x: Any) -> Array:
    """``x`` as a float array, the missing values of masked arrays and nullable pandas columns as NaN. Rows
    are contiguous whatever ``x`` is: sums run in memory order, so results would differ in the last digits
    between an array and a data frame, and random draws amplify that."""
    if isinstance(x, np.ma.MaskedArray):
        filled: Array = np.ma.filled(x.astype(np.float64), np.nan)
        return filled
    try:
        return np.asarray(x, dtype=np.float64, order="C")
    except TypeError:
        if not hasattr(x, "iloc"):
            raise
        out: Array = np.ascontiguousarray(x.to_numpy(dtype=np.float64, na_value=np.nan))
        return out


def refuse_lazy(x: object, name: str) -> None:
    if hasattr(x, "collect") and hasattr(x, "lazy"):
        raise TypeError(f"{name} is a Polars LazyFrame; call .collect() on it first")


def as_numbers(x: ArrayLike, name: str) -> Array:
    """``x`` as a float array of any shape; complex numbers, dates and times are refused."""
    a = np.asarray(x)
    if a.dtype.kind in "cmM":
        raise TypeError(f"{name} must be real numbers, got {a.dtype}")
    try:
        return a.astype(np.float64)
    except (TypeError, ValueError) as err:
        raise TypeError(f"{name} must be numbers") from err


def check_order(x: object, name: str, labels: list[str], columns: str) -> None:
    """Raise if ``x`` is a pandas Series with one value per label, but in another order: values are
    paired by position."""
    given = [str(i) for i in x.index] if hasattr(x, "iloc") and hasattr(x, "index") else labels
    if given != labels and sorted(given) == sorted(labels):
        raise ValueError(f"{name} is not in the order of the {columns}: use {name}[{columns}.columns]")


def fixed_b_test(test: TestResult, lags: Any, nobs: int) -> TestResult:
    """``test``, a chi-square Wald or normal t statistic with a Newey-West covariance of ``lags`` lags
    from ``nobs`` periods, with its p-value from the fixed-b distribution (Kiefer and Vogelsang 2005)."""
    from . import _fixed_b

    _fixed_b.bandwidth(lags, nobs)  # refuses lags without a number
    normal = test.distribution == "normal"
    p = 1 if normal else int(test.df[0])
    stat = test.statistic**2 if normal else test.statistic
    b = (int(lags) + 1) / nobs
    return replace(test, pvalue=_fixed_b.sf(stat, p, lags, nobs), distribution="fixed-b", df=(float(p), b))


def check_flag(value: object, name: str) -> None:
    """Raise unless ``value`` is true or false: a string such as "no" would count as true."""
    if value is not None and not (isinstance(value, int | float | np.number | np.bool_) and value in (0, 1)):
        raise TypeError(f"{name} must be True or False, got {value!r}")


def _check_order(x: object, name: str) -> None:
    """Refuse rows whose dates repeat, which count a period twice, or are not in order: lags, blocks of
    periods and windows would be wrong."""
    index: Any = getattr(x, "index", None)
    if not hasattr(index, "is_monotonic_increasing"):
        return
    ordered = index.is_monotonic_increasing
    if not str(index.dtype).startswith(("datetime", "period")):
        from .data import _dates, _has_dates

        if not _has_dates(x):  # row numbers or other labels
            return
        if getattr(index.dtype, "kind", "O") not in "iuf":  # text sorts 02/2001 before 10/2000
            pd = pandas_module()
            try:
                ordered = _dates(pd, index, name, "index").is_monotonic_increasing
            except ValueError:  # not dates after all, or the day and the month cannot be told apart
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    text = index.astype(str)
                    ways = [pd.to_datetime(text, dayfirst=d, errors="coerce") for d in (False, True)]
                ordered = any(x.isna().any() or x.is_monotonic_increasing for x in ways)
    if index.has_duplicates:
        again = str(index[index.duplicated()][0]).removesuffix(" 00:00:00")
        raise ValueError(
            f"{name}: the date {again} appears more than once; keep one row per period "
            "(for a resample of the periods, use reset_index(drop=True))"
        )
    if not ordered:
        raise ValueError(
            f"{name}: the periods are not in order of time; sort them, as aptests.align does (for a resample "
            "of the periods, use reset_index(drop=True))"
        )


def as_panel(x: ArrayLike, name: str) -> Array:
    """``x`` as a 2-D float array with observations in rows, missing values included."""
    refuse_lazy(x, name)
    _check_order(x, name)
    bad = _non_numeric_columns(x)
    if bad:
        raise TypeError(
            f"{name} has columns that are not numbers: {', '.join(bad)}. Drop them (rows are paired "
            "by position); aptests.align matches panels by a date column or index"
        )
    if np.iscomplexobj(x):
        raise TypeError(f"{name} must be real numbers, got complex values")
    d = getattr(x, "dtypes", None)
    dtypes = (
        list(d)
        if d is not None and not isinstance(d, np.dtype) and hasattr(d, "__iter__")
        else [getattr(x, "dtype", None) or np.asarray(x).dtype]
    )
    if dtypes and all(str(d).lower().startswith("bool") for d in dtypes):
        raise TypeError(f"{name} must be numbers, got true/false values")
    dtype: Any = getattr(x, "dtype", None)
    if getattr(dtype, "kind", "f") in "mM" or (hasattr(dtype, "is_temporal") and dtype.is_temporal()):
        raise TypeError(f"{name} must be numbers, got dates or times")
    a = _floats(x)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got {a.ndim} dimensions")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} is empty")
    return a


def check_size(a: Array, name: str, source: object = None) -> None:
    """Refuse a column whose largest finite value is above 1e8 or below 1e-10 in size (zeros aside)."""
    # Outside these sizes least squares drops the intercept or a column without a word (stress tests
    # lost it at 1e12 and 1e-14) and squares overflow.
    size = np.where(np.isfinite(a), np.abs(a), 0.0).max(axis=0)
    off = np.flatnonzero((size > 1e8) | ((size > 0) & (size < 1e-10)))
    if off.size:
        j = off[0]
        how = "as large as" if size[j] > 1 else "no larger than"
        raise ValueError(
            f"{name} column {_columns(source, a.shape[1], [j])[0]} has values {how} {size[j]:.3g} in size; "
            "aptests needs values such as returns in decimals or percent, so each column's largest value "
            "must be between 1e-10 and 1e8 in size: rescale it"
        )


def _listed(items: list[str]) -> str:
    """``items`` as "a, b and c", the first five when there are more than six."""
    if len(items) > 6:
        return ", ".join(items[:5]) + f" and {len(items) - 5} more"
    return " and ".join([", ".join(items[:-1]), items[-1]]) if len(items) > 1 else items[0]


def _columns(source: object, n: int, which: Iterable[int]) -> list[str]:
    """The columns ``which`` of an ``n``-column panel for an error message: quoted names when
    ``source``, the panel the caller gave, has them, and numbers otherwise."""
    names = column_names(source, n, "")
    return [str(j) if names[j] == f"_{j}" else repr(names[j]) for j in which]


# Kenneth French's files code a missing return as -99.99 or -999; neither is a possible return.
MISSING_CODES = (-99.99, -999.0)
# Codes of other sources, none of them a return in any unit: runs of nines below -100%.
_LOW_CODES = (*MISSING_CODES, -999.9, -999.99, -9999.0, -9999.99, -99999.0, -999999.0)
# The same in a column of decimals, where +/-99 cannot be a return either: CRSP's -44 to -99 among them.
_DECIMAL_CODES = (
    *_LOW_CODES,
    *(c / 100 for c in _LOW_CODES),
    *(-44.0, -55.0, -66.0, -77.0, -88.0, -99.0, -99.9),
    *(99.0, 99.9, 99.99, 999.0, 999.99, 9999.0, 99999.0, 999999.0),
)
DATE_RANGES = ((1800, 2200), (180001, 220012), (18000101, 22001231))
ASSET_NAMES = ("test_assets", "returns", "returns1", "returns2", "benchmarks")
_GROSS_OK: ContextVar[bool] = ContextVar("aptests_gross_ok", default=False)


def column_kinds(x: Array) -> dict[str, list[int]]:
    """The columns of ``x`` that look like something other than returns in decimals: missing-value
    codes, dates, row numbers, prices or index levels, persistent levels (cumulative returns, log
    prices), gross returns, or percent. A column is listed under its first match in that order
    (``coded`` aside, which can also match another). Constant columns are left to the checks that
    refuse them."""
    kinds: dict[str, list[int]] = {
        k: [] for k in ("coded", "dates", "rows", "prices", "levels", "gross", "percent")
    }
    ok = np.isfinite(x)
    use = ok.any(axis=0)
    if not use.any():
        return kinds
    full = bool(ok.all())  # the NaN-aware functions are several times slower
    v = x if full else np.where(ok, x, np.nan)[:, use]
    cols = np.arange(x.shape[1]) if full else np.flatnonzero(use)
    rho = np.zeros(v.shape[1])
    with np.errstate(all="ignore"):
        if full:
            lo, hi = v.min(axis=0), v.max(axis=0)
            med_abs = np.median(np.abs(v), axis=0)
        else:
            lo, hi = np.nanmin(v, axis=0), np.nanmax(v, axis=0)
            med_abs = np.nanmedian(np.abs(v), axis=0)
        if v.shape[0] >= 24:  # first-order autocorrelation, over consecutive periods with both values
            a, b = v[1:], v[:-1]
            pair = np.isfinite(a) & np.isfinite(b)
            cnt = pair.sum(axis=0)
            a, b = np.where(pair, a, 0.0), np.where(pair, b, 0.0)
            ma, mb = a.sum(axis=0) / np.maximum(cnt, 1), b.sum(axis=0) / np.maximum(cnt, 1)
            da, db = np.where(pair, a - ma, 0.0), np.where(pair, b - mb, 0.0)
            denom = np.sqrt((da * da).sum(axis=0) * (db * db).sum(axis=0))
            good = (cnt >= 23) & (denom > 0)
            rho[good] = (da * db).sum(axis=0)[good] / denom[good]
    decimals = med_abs <= 0.2
    low = np.flatnonzero((lo <= -0.99) | ((hi >= 98.0) & decimals))  # no code lies between
    if len(low):
        part = v[:, low]
        hit = np.zeros(part.shape, dtype=bool)
        for c in _DECIMAL_CODES:
            # a count that is mostly zero can reach 99
            can = (
                np.ones(len(low), dtype=bool)
                if c in _LOW_CODES
                else decimals[low] & ((c < 0) | (med_abs[low] > 0))
            )
            hit |= (np.abs(part - c) <= 1e-9 * abs(c)) & can
        kinds["coded"] = [int(cols[j]) for j in low[hit.any(axis=0)]]
    rest = np.flatnonzero((lo < hi) & (~decimals | (rho > 0.95)))  # decimal returns need no more checks
    med = np.full(len(lo), np.nan)
    whole = np.zeros(len(lo), dtype=bool)
    sd = np.zeros(len(lo))
    if len(rest):
        part = v[:, rest]
        sd[rest] = part.std(axis=0) if full else np.nanstd(part, axis=0)
        med[rest] = np.median(part, axis=0) if full else np.nanmedian(part, axis=0)
        whole[rest] = ((part == np.round(part)) | ~np.isfinite(part)).all(axis=0)
    for j in rest:
        col = int(cols[j])
        if not decimals[j] and whole[j] and any(a0 <= lo[j] and hi[j] <= b0 for a0, b0 in DATE_RANGES):
            kinds["dates"].append(col)
        elif whole[j] and len(step := np.diff(v[np.isfinite(v[:, j]), j])) >= 2 and (step == step[0]).all():
            kinds["rows"].append(col)
        elif not decimals[j] and lo[j] > 0 and 0.8 < med[j] < 1.25 and sd[j] < 0.25 * med[j]:
            kinds["gross"].append(col)
        elif not decimals[j] and lo[j] > 0 and med[j] > 2 and rho[j] > 0.9:
            kinds["prices"].append(col)
        elif rho[j] > 0.95:
            kinds["levels"].append(col)
        elif not decimals[j]:
            kinds["percent"].append(col)
    return kinds


_REFUSED = {
    "coded": "has a value such as -99.99, -999 or -99 (or a hundredth of it), a code for a missing "
    "return; make those values NaN and pass dropna=True (aptests.read_returns does for Kenneth "
    "French's -99.99 and -999)",
    "dates": "looks like dates, not returns; leave it out or make it the index",
    "rows": "looks like row numbers (whole numbers in equal steps), not returns; leave it out",
    "prices": "looks like prices or index levels, not returns; use their percentage changes",
    "levels": "moves like a level, a cumulative return or a log price (first-order autocorrelation above "
    "0.95), not a return; use its changes",
    "gross": "looks like gross returns (positive, around 1); subtract 1. Only hj_distance, "
    "hj_distance_test and hj_factor_selection take gross returns",
}


def check_values(a: Array, name: str, source: object = None) -> None:
    """Refuse columns that cannot be returns: for test assets (and other return panels) every kind in
    ``column_kinds`` but percent, gross returns aside inside the HJ functions; for factors, which may be
    non-traded levels, only missing-value codes, dates, row numbers and gross returns; for the
    risk-free rate the first three; for prices nothing."""
    if name in ASSET_NAMES:
        refused = ["coded", "dates", "rows", "prices", "levels"] + ["gross"] * (not _GROSS_OK.get())
    elif name == "prices":
        return
    elif "risk_free" in name:  # a percent rate near 1 (1979-84) would pass for gross
        refused = ["coded", "dates", "rows"]
    else:  # factors under any label
        refused = ["coded", "dates", "rows", "gross"]
    kinds = column_kinds(a)
    for kind in refused:
        if kinds[kind]:
            label = _columns(source, a.shape[1], kinds[kind][:1])[0]
            message = f"{name} column {label} {_REFUSED[kind]}"
            if kind == "gross" and name not in ASSET_NAMES:
                message += (
                    ". A non-traded factor that is near 1 (a level in percent, say) can be passed minus its "
                    "mean, which changes no beta, premium or SDF"
                )
            raise ValueError(message)


def takes_gross(func: Callable[P, T]) -> Callable[P, T]:
    """Let ``func`` accept gross returns as test assets."""

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        token = _GROSS_OK.set(True)
        try:
            return func(*args, **kwargs)
        finally:
            _GROSS_OK.reset(token)

    return wrapper


def _repeated_periods(a: Array, b: Array, n1: str, n2: str) -> None:
    """Refuse two periods with the same values in every column of both panels (zero rows aside): data
    stacked twice, or copied rows."""
    rows = np.hstack([a, b])
    t, width = rows.shape
    # In a long sample of rounded returns two periods can agree in every column by chance.
    columns = np.nan_to_num(rows, nan=np.pi).T
    times = [np.unique(x, return_counts=True)[1] for x in columns]
    agree = np.prod([(c * (c - 1.0)).sum() / max(t * (t - 1), 1) for c in times])
    if width < 4 or t * t * agree > 1e-3:
        _repeated_runs(rows, n1, n2)
        return
    keep = np.flatnonzero(np.nan_to_num(rows, nan=0.0).any(axis=1))
    _, group, counts = np.unique(
        np.nan_to_num(rows[keep], nan=np.pi), axis=0, return_inverse=True, return_counts=True
    )
    group = group.ravel()
    if (counts > 1).any():
        first = int(np.flatnonzero(counts[group] > 1)[0])  # the earliest period that repeats
        same = keep[np.flatnonzero(group == group[first])]
        raise ValueError(
            f"periods {same[0] + 1} and {same[1] + 1} have the same values in every column of {n1}"
            f"{' and ' * bool(n2)}{n2}; "
            "is the data repeated (stacked twice or rows copied)?"
        )


def _repeated_runs(rows: Array, n1: str, n2: str) -> None:
    """``_repeated_periods`` for few columns, where one period can repeat by chance: runs of
    consecutive periods holding at least 12 values, counted only when those values all differ."""
    w = -(-12 // rows.shape[1])
    if len(rows) < 2 * w:
        return
    runs = np.lib.stride_tricks.sliding_window_view(np.nan_to_num(rows, nan=np.pi), w, axis=0)
    runs = runs.reshape(len(runs), -1)
    srt = np.sort(runs, axis=1)
    keep = np.flatnonzero((np.diff(srt, axis=1) != 0).all(axis=1))
    if len(keep) < 2:
        return
    _, group, counts = np.unique(runs[keep], axis=0, return_inverse=True, return_counts=True)
    group = group.ravel()
    if (counts > 1).any():
        first = int(np.flatnonzero(counts[group] > 1)[0])
        i, j = keep[np.flatnonzero(group == group[first])][:2]
        raise ValueError(
            f"periods {i + 1} to {i + w} and {j + 1} to {j + w} have the same values in every column of {n1}"
            f"{' and ' * bool(n2)}{n2}; is the data repeated (stacked twice or rows copied)?"
        )


def _check_finite(a: Array, name: str, source: object = None) -> Array:
    check_size(a, name, source)
    bad = (~np.isfinite(a)).sum(axis=0)
    if bad.any():
        cols = np.flatnonzero(bad)
        labels = _columns(source, a.shape[1], cols)
        where = _listed([f"{c} ({k} of {len(a)})" for c, k in zip(labels, bad[cols], strict=True)])
        raise ValueError(
            f"{name} contains NaN or infinite values in column{'s' * (len(cols) > 1)} {where}; drop or "
            "fill them first, or pass dropna=True"
        )
    return a


def as_matrix(x: ArrayLike, name: str) -> Array:
    """Return ``x`` as a finite 2-D float array with observations in rows (1-D becomes one column)."""
    a = _check_finite(as_panel(x, name), name, x)
    check_values(a, name, x)
    _repeated_periods(a, a[:, :0], name, "")
    return a


def check_same_index(x1: object, x2: object, n1: str, n2: str) -> None:
    """Raise if two pandas objects carry different row indexes: rows are paired by position."""
    i1: Any = getattr(x1, "index", None)
    i2: Any = getattr(x2, "index", None)
    if hasattr(i1, "equals") and hasattr(i2, "equals") and not i1.equals(i2):
        raise ValueError(
            f"{n1} and {n2} have different indexes; rows are paired by position, so match them by "
            "date first with aptests.align"
        )


def same_periods(r1: ArrayLike, r2: ArrayLike, n1: str, n2: str) -> tuple[Array, Array]:
    """Two panels as arrays, missing values included, that must have the same index and length."""
    check_same_index(r1, r2, n1, n2)
    a, b = as_panel(r1, n1), as_panel(r2, n2)
    if a.shape[0] != b.shape[0]:
        hint = ""
        if a.shape[1] == b.shape[0] or b.shape[1] == a.shape[0]:
            hint = "; periods go in rows, one column per series: was one of them transposed?"
        elif a.shape[1] == b.shape[1] > max(a.shape[0], b.shape[0]):
            hint = "; periods go in rows, one column per series: pass both transposed (.T)"
        raise ValueError(f"{n1} and {n2} need the same number of periods: {a.shape[0]} != {b.shape[0]}{hint}")
    return a, b


def paired(
    r1: ArrayLike, r2: ArrayLike, n1: str, n2: str, dropna: bool = False, values: bool = True
) -> tuple[Array, Array]:
    """Coerce two return panels that must share their time dimension.

    Pandas inputs must have equal indexes. With ``dropna``, periods where either panel has a
    missing or infinite value are dropped. ``values=False`` leaves out the checks of what the values
    look like, for a caller that passes something other than returns as ``r2``.
    """
    a, b = same_periods(r1, r2, n1, n2)
    record = _RECORD.get()
    if record is not None:
        record.periods.append(a.shape[0])
    if dropna:
        keep = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        if not keep.any():
            raise ValueError(f"no period has complete data in both {n1} and {n2}")
        a, b = a[keep], b[keep]
    if record is not None:
        record.kept.append(a.shape[0])
    a, b = _check_finite(a, n1, r1), _check_finite(b, n2, r2)
    if values:
        check_values(a, n1, r1)
        check_values(b, n2, r2)
        _repeated_periods(a, b, n1, n2)
    return a, b


def _collinear(z: Array) -> list[int] | None:
    """``None``, or the columns of ``z`` that are collinear or so nearly that results lose accuracy: a
    condition number above 1e5 (stress tests lost three digits at about 1e6). The list is empty when
    there are more columns than periods, so that no column in particular is at fault."""
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    if len(s) < z.shape[1]:
        return []
    if s[-1] > 1e-5 * s[0]:
        return None
    weights = np.abs(vt[-1])  # of the combination that (nearly) vanishes
    return [int(j) for j in np.flatnonzero(weights > 1e-3 * weights.max())]


def _collinear_message(name: str, columns: list[int], n: int, source: object, rest: str) -> str:
    if not columns:
        return f"{name} are collinear: {n} columns are more than the number of periods"
    which = _listed(_columns(source, n, columns))
    return f"{name} are collinear (or nearly): {rest} (columns involved: {which})"


def ols(f: Array, r: Array) -> tuple[Array, Array, Array]:
    """Intercepts (N), slopes (N x K) and residuals (T x N) of regressions of the columns of ``r`` on
    ``[1, f]``, on centred factors: a mean that is large beside the variation would cost digits."""
    mu, rbar = f.mean(axis=0), r.mean(axis=0)
    coef, *_ = np.linalg.lstsq(f - mu, r - rbar, rcond=None)
    b: Array = coef.T
    return rbar - b @ mu, b, r - rbar - (f - mu) @ coef


def refuse_level(f: Array, name: str, source: object = None) -> None:
    """Refuse a column that hardly varies beside its size, for methods that cannot centre it."""
    flat = np.flatnonzero(f.std(axis=0) <= 1e-5 * np.abs(f).max(axis=0))
    for c in _columns(source, f.shape[1], flat):
        raise ValueError(
            f"{name} column {c} varies by less than a hundred thousandth of its size, too little to tell it "
            "from the intercept: subtract its mean, or use its change or growth rate"
        )


def check_regressors(f: Array, name: str, source: object = None) -> None:
    """Raise if a column of ``f`` is constant or the columns are collinear (with the intercept).
    ``source``, here and below, is the panel the caller gave, for its column names."""
    if f.shape[0] < 2:
        raise ValueError(f"{name} has {f.shape[0]} period; at least 2 are needed")
    n, sd = f.shape[1], f.std(axis=0)
    for c in _columns(source, n, np.flatnonzero(sd <= 1e-12 * np.abs(f).max(axis=0))):
        raise ValueError(f"{name} column {c} is constant, so it is collinear with the intercept")
    bad = _collinear((f - f.mean(axis=0)) / sd)
    if bad is not None:
        rest = "a column is a linear combination of the others"
        raise ValueError(_collinear_message(name, bad, n, source, rest))


def check_assets(
    f: Array, r: Array, name: str, regressors: str, source: object = None, joint: bool = True
) -> None:
    """Raise if a test asset is constant or exactly spanned by ``[1, f]`` or, with ``joint``, if the
    residuals of the test assets are collinear (a test asset is a combination of others and ``f``)."""
    e = ols(f, r)[2]
    n, sd_e = r.shape[1], e.std(axis=0)
    spanned = np.flatnonzero(sd_e <= 1e-8 * r.std(axis=0) + 1e-12 * np.abs(r).max(axis=0))
    for c in _columns(source, n, spanned):
        raise ValueError(f"{name} column {c} is constant or an exact combination of the {regressors}")
    bad = _collinear(e / sd_e) if joint and n > 1 else None
    if bad is not None:
        rest = f"a column is a combination of the others and the {regressors}"
        raise ValueError(_collinear_message(name, bad, n, source, rest))


def check_returns(r: Array, name: str, source: object = None, joint: bool = True) -> None:
    """Raise if a column of ``r`` is constant or, with ``joint``, if the columns are collinear (as
    they always are with more columns than periods)."""
    n, sd = r.shape[1], r.std(axis=0)
    for c in _columns(source, n, np.flatnonzero(sd <= 1e-12 * np.abs(r).max(axis=0))):
        raise ValueError(f"{name} column {c} is constant")
    bad = _collinear((r - r.mean(axis=0)) / sd) if joint and n > 1 else None
    if bad is not None:
        rest = "a column is a linear combination of the others"
        raise ValueError(_collinear_message(name, bad, n, source, rest))


Lags = int | Literal["auto", "andrews", "llsw"]


def check_lags(lags: Lags) -> None:
    if isinstance(lags, str) and lags in ("auto", "andrews", "llsw"):
        return
    if isinstance(lags, bool) or not isinstance(lags, int | np.integer):
        raise TypeError(f"lags must be an integer, 'auto', 'andrews' or 'llsw', got {lags!r}")
    if lags < 0:
        raise ValueError("lags must be non-negative")


def check_lags_below(lags: Lags, t: int) -> None:
    """Refuse an integer ``lags`` of ``t`` periods or more, before a function that reports errors as
    text runs the tests one by one."""
    if not isinstance(lags, str) and lags >= t:
        raise ValueError(f"lags must be less than the number of periods; got lags={lags}, T={t}")


def check_level(level: float, name: str = "confidence_level") -> None:
    if isinstance(level, bool) or not isinstance(level, int | float | np.number):
        raise TypeError(f"{name} must be a number between 0 and 1, got {type(level).__name__}")
    if not 0 < level < 1:
        raise ValueError(f"{name} must be between 0 and 1; got {level}")


class Result:
    """A result whose ``print`` output is its ``summary()``. Two results are equal when all their
    fields are, arrays included (NaN equals NaN)."""

    def summary(self) -> str:
        raise NotImplementedError

    def __str__(self) -> str:
        return self.summary()

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return all(_same(getattr(self, f.name), getattr(other, f.name)) for f in fields(self))  # type: ignore[arg-type]

    __hash__ = None  # type: ignore[assignment]  # the fields hold arrays

    def _periods(self) -> str:
        """The number of periods for a summary, with those dropped."""
        nobs: int = getattr(self, "nobs", 0)
        dropped: int = getattr(self, "n_dropped", 0)
        return f"{nobs}" + f" ({dropped} of {nobs + dropped} periods dropped)" * (dropped > 0)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b, equal_nan=True)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple) and type(a) is type(b):
        return len(a) == len(b) and all(map(_same, a, b))
    if hasattr(a, "equals"):  # a pandas or Polars object
        return type(a) is type(b) and bool(a.equals(b))
    return bool(a == b or (a != a and b != b))


@dataclass
class _Record:
    """What the shared helpers saw during one call of a public function."""

    periods: list[int] = field(default_factory=list)  # rows of the panels before and
    kept: list[int] = field(default_factory=list)  # after dropping missing values
    lags: list[int] = field(default_factory=list)  # chosen by lags="auto" or "llsw"


_RECORD: ContextVar[_Record | None] = ContextVar("aptests_record", default=None)


def record_lag(lag: int) -> int:
    """Note a lag that ``lags="auto"`` or ``"llsw"`` chose, for the result's ``lags``."""
    record = _RECORD.get()
    if record is not None:
        record.lags.append(lag)
    return lag


def with_sample(function: Callable[P, T]) -> Callable[P, T]:
    """Fill in ``nobs``, ``n_dropped`` and ``lags`` of the results a public function returns, from
    what ``paired`` and the automatic lag selection saw while it ran. The functions themselves then
    need not pass these on at every ``return``."""
    parameters = signature(function).parameters
    has_lags = "lags" in parameters
    flags = [name for name, p in parameters.items() if isinstance(p.default, bool)]

    @wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        for name in flags:
            check_flag(kwargs.get(name), name)
        if kwargs.get("fixed_b") and kwargs.get("lags") == "andrews":
            raise ValueError(
                "fixed_b=True needs a number of Newey-West lags (an integer or 'auto'); lags='andrews' uses "
                "another kernel and prewhitening"
            )
        outer, record = _RECORD.get(), _Record()
        token = _RECORD.set(record)
        try:
            out = function(*args, **kwargs)
        finally:
            _RECORD.reset(token)
        if outer is not None:  # called by another public function, whose result needs them too
            outer.periods += record.periods
            outer.kept += record.kept
            outer.lags += record.lags
        lags: Any = kwargs.get("lags", 0) if has_lags else None
        if lags in ("auto", "llsw"):
            if kwargs.get("fixed_b") and len(set(record.lags)) > 1:
                chosen = ", ".join(map(str, sorted(set(record.lags))))
                raise ValueError(
                    f"fixed_b=True needs one bandwidth, but lags={lags!r} chose different lags for the "
                    f"covariances in this test ({chosen}); give lags as an integer"
                )
            lags = max(record.lags, default=0)  # the largest, when several covariances chose their own
        if isinstance(lags, np.integer):
            lags = int(lags)
        filled: T = _fill(out, max(record.periods), record.kept[0], lags)
        if kwargs.get("fixed_b"):
            filled = _fixed_b_all(filled, lags, record.kept[0])
        return filled

    return wrapper


def _fixed_b_all(x: Any, lags: Any, nobs: int) -> Any:
    """``fixed_b_test`` on every chi-square or normal ``TestResult`` in ``x``; the public functions with a
    ``fixed_b`` option refuse the statistics it does not apply to before they get here."""
    if isinstance(x, tuple):
        return tuple(_fixed_b_all(v, lags, nobs) for v in x)
    if isinstance(x, TestResult) and x.distribution in ("chi2", "normal"):
        return fixed_b_test(x, lags, nobs)
    return x


def _fill(x: Any, periods: int, nobs: int, lags: int | str | None) -> Any:
    if isinstance(x, tuple):
        return tuple(_fill(v, periods, nobs, lags) for v in x)
    if isinstance(x, dict):
        return {k: _fill(v, periods, nobs, lags) for k, v in x.items()}
    if isinstance(x, TestResult) and x.nobs is not None:  # filled by an inner call, on cleaned data
        return replace(x, n_dropped=periods - nobs) if x.nobs == nobs else x
    if not isinstance(x, TestResult | Result):
        return x
    nobs = getattr(x, "nobs", None) or nobs
    changes: dict[str, Any] = {"nobs": nobs, "n_dropped": periods - nobs}
    if getattr(x, "lags", 0) is None:
        changes["lags"] = lags
    for f in fields(x):  # type: ignore[arg-type]
        value = getattr(x, f.name)
        if isinstance(value, TestResult | Result | tuple | dict):
            changes.setdefault(f.name, _fill(value, periods, nobs, lags))
    return replace(x, **changes)  # type: ignore[type-var]


class Estimates(Result):
    """``std_errors``, ``tstats``, ``pvalues`` and ``conf_int`` from a result's ``cov`` dictionary."""

    names: list[str]
    cov: dict[str, Array]
    _default_kind: ClassVar[str] = "misspecification_robust"
    _label: ClassVar[str] = "params"

    def _estimates(self) -> Array:
        raise NotImplementedError

    def _kind(self, kind: str | None) -> str:
        return kind or (next(iter(self.cov)) if len(self.cov) == 1 else self._default_kind)

    def std_errors(self, kind: str | None = None) -> Array:
        """Standard errors of the estimates for one of the covariance types in ``cov`` (by default
        ``"misspecification_robust"``, ``"ols"`` for ``AlphaResult``, or the only one there is)."""
        kind = self._kind(kind)
        if kind not in self.cov:
            raise ValueError(f"unknown standard-error type {kind!r}; use one of {', '.join(self.cov)}")
        return np.sqrt(np.diag(self.cov[kind]))

    def tstats(self, kind: str | None = None) -> Array:
        """t-statistics: the estimates divided by ``std_errors(kind)``."""
        return self._estimates() / self.std_errors(kind)

    def pvalues(self, kind: str | None = None, *, fixed_b: bool = False) -> Array:
        """Two-sided normal p-values of ``tstats(kind)``, or with ``fixed_b=True`` from the fixed-b
        distribution of Kiefer and Vogelsang (2005) for the Newey-West lags used (see ``fixed_b`` in the
        guide to choosing lags)."""
        check_flag(fixed_b, "fixed_b")
        t = self.tstats(kind)
        if not fixed_b:
            return 2 * stats.norm.sf(np.abs(t))
        from . import _fixed_b

        lags, nobs = self._fixed_b(kind)
        return np.array([_fixed_b.sf(x * x, 1, g, n) for x, g, n in zip(t, lags, nobs, strict=True)])

    def conf_int(
        self, kind: str | None = None, confidence_level: float = 0.95, *, fixed_b: bool = False
    ) -> Array:
        """Confidence intervals, shape (P, 2): normal (the estimates -/+ z ``std_errors(kind)``), or
        bootstrap percentile intervals for ``kind="bootstrap"`` when the result holds ``bootstrap_draws``.
        With ``fixed_b=True`` the critical value is from the fixed-b distribution (Kiefer and Vogelsang
        2005) instead of the normal."""
        check_level(confidence_level)
        check_flag(fixed_b, "fixed_b")
        draws = getattr(self, "bootstrap_draws", None)
        if kind == "bootstrap" and draws is not None and not fixed_b:
            tail = (1.0 - confidence_level) / 2
            out: Array = np.quantile(draws, [tail, 1.0 - tail], axis=0).T
            return out
        est, se = self._estimates(), self.std_errors(kind)
        if fixed_b:
            from . import _fixed_b

            lags, nobs = self._fixed_b(kind)
            z: Any = np.array(
                [_fixed_b.t_critical(confidence_level, g, n) for g, n in zip(lags, nobs, strict=True)]
            )
        else:
            z = stats.norm.ppf(0.5 + confidence_level / 2)
        return np.column_stack((est - z * se, est + z * se))

    def _fixed_b_kinds(self) -> tuple[str, ...]:
        """The types in ``cov`` that are a Newey-West long-run covariance and nothing else, so that the
        fixed-b distribution applies."""
        return ()

    def _fixed_b(self, kind: str | None) -> tuple[list[Any], list[Any]]:
        """The lags and periods behind each estimate, for fixed-b p-values with ``cov[kind]``."""
        kind = self._kind(kind)
        self.std_errors(kind)  # validates kind
        if kind not in self._fixed_b_kinds():
            allowed = self._fixed_b_kinds()
            raise ValueError(
                f"fixed_b=True applies to a Newey-West covariance alone; {type(self).__name__}'s {kind!r} "
                + (f"is not one (use {', '.join(map(repr, allowed))})" if allowed else "is not one")
            )
        p = len(self._estimates())
        lags, nobs = getattr(self, "lags", None), getattr(self, "nobs", None)
        return (
            list(lags) if isinstance(lags, np.ndarray) else [lags] * p,
            list(nobs) if isinstance(nobs, np.ndarray) else [nobs] * p,
        )

    def to_frame(self, kind: str | None = None, *, confidence_level: float | None = None) -> Any:
        """The estimates as a pandas DataFrame, then ``std_errors_<kind>`` and ``tstats_<kind>`` for
        every standard-error type in ``cov``, one row per name in ``names`` (needs pandas).

        With ``kind`` or ``confidence_level`` the columns are instead the estimates, ``std_errors``,
        ``tstats``, ``pvalues`` and the confidence bounds ``lower`` and ``upper`` for one type of
        standard error (by default as in ``std_errors``) and one level (by default 0.95)."""
        if kind is not None or confidence_level is not None:
            return self._one_kind(kind, confidence_level)
        pd = pandas_module()
        data: dict[str, Array] = {self._label: self._estimates()}
        for kind in self.cov:
            data[f"std_errors_{kind}"] = self.std_errors(kind)
            data[f"tstats_{kind}"] = self.tstats(kind)
        return pd.DataFrame(data, index=self.names)

    def _one_kind(self, kind: str | None, confidence_level: float | None) -> Any:
        ci = self.conf_int(kind) if confidence_level is None else self.conf_int(kind, confidence_level)
        data = {
            self._label: self._estimates(),
            "std_errors": self.std_errors(kind),
            "tstats": self.tstats(kind),
            "pvalues": self.pvalues(kind),
            "lower": ci[:, 0],
            "upper": ci[:, 1],
        }
        return pandas_module().DataFrame(data, index=self.names)

    def _table(self) -> str:
        """Estimates, standard errors, t-statistics and p-values of the default kind, one per line."""
        width = max(len(n) for n in self.names) + 2
        lines = [f"{'':{width}s}{'estimate':>12s}{'std_error':>12s}{'tstat':>8s}{'pvalue':>10s}"]
        columns = (self._estimates(), self.std_errors(), self.tstats(), self.pvalues())
        for name, b, se, t, p in zip(self.names, *columns, strict=True):
            lines.append(f"{name:{width}s}{b:12.4g}{se:12.4g}{t:8.2f}{p:10.3g}")
        return "\n".join(lines)


def shortened(rows: list[str], size: Array, most: int = 40) -> list[str]:
    """The lines of a table, or of one with more than ``most`` the 20 with the largest ``size``."""
    if len(rows) <= most:
        return rows
    keep = np.sort(np.argsort(-size, kind="stable")[:20])
    return [*(rows[i] for i in keep), f"... and {len(rows) - 20} smaller t-statistics (to_frame() has all)"]


def column_names(x: object, n: int, prefix: str) -> list[str]:
    """Column names of a pandas or Polars frame (or a named series); ``prefix_i`` otherwise."""
    cols = getattr(x, "columns", None)
    if cols is not None and len(cols) == n:
        return [str(c) for c in cols]
    name = getattr(x, "name", None)
    if n == 1 and isinstance(name, str | int) and name != "":
        return [str(name)]
    return [f"{prefix}_{i}" for i in range(n)]


def check_unique(labels: list[str], what: str) -> None:
    """Raise if a label repeats, where results are looked up by it."""
    for label in labels:
        if labels.count(label) > 1:
            raise ValueError(f"{what} has more than one {label!r}")


def residual_cov(y: Array, x: Array | None) -> Array:
    """MLE (divide by T) covariance of the residuals of an OLS of ``y`` on ``x`` (``None``: no regressors)."""
    if x is None:
        e = y
    elif np.all(x[:, 0] == 1):
        # Centre the other regressors: the same residuals, without the cancellation between the
        # constant and regressors whose mean is large relative to their variation.
        z, e = x[:, 1:] - x[:, 1:].mean(axis=0), y - y.mean(axis=0)
        if z.shape[1]:
            coef, *_ = np.linalg.lstsq(z, e, rcond=None)
            e = e - z @ coef
    else:
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        e = y - x @ coef
    out: Array = (e.T @ e) / y.shape[0]
    return out


def logdet(a: Array) -> float:
    sign, value = np.linalg.slogdet(a)
    if sign <= 0:
        raise np.linalg.LinAlgError("covariance matrix is not positive definite (collinear returns?)")
    return float(value)
