"""Reading and checking the panels a caller gives."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from functools import wraps
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._base import Array, pandas_module
from ._dates import DATE_RANGES, has_dates, parse_dates
from ._regression import ols, thin_svd
from ._sample import _RECORD, P, T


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
        hint = "; use a list of its values or a pandas Series" if isinstance(x, dict) else ""
        raise TypeError(f"{name} must be numbers{', got a dict' * bool(hint)}{hint}") from err


def check_order(x: object, name: str, labels: list[str], columns: str) -> None:
    """Raise if ``x`` is a pandas Series with one value per label, but in another order: values are
    paired by position."""
    given = [str(i) for i in x.index] if hasattr(x, "iloc") and hasattr(x, "index") else labels
    if given != labels and sorted(given) == sorted(labels):
        raise ValueError(f"{name} is not in the order of the {columns}: use {name}[{columns}.columns]")


def _check_order(x: object, name: str) -> None:
    """Refuse rows whose dates repeat, which count a period twice, or are not in order: lags, blocks of
    periods and windows would be wrong."""
    index: Any = getattr(x, "index", None)
    if not hasattr(index, "is_monotonic_increasing"):
        return
    ordered = index.is_monotonic_increasing
    if not str(index.dtype).startswith(("datetime", "period")):
        if not has_dates(x):  # row numbers or other labels
            return
        if getattr(index.dtype, "kind", "O") not in "iuf":  # text sorts 02/2001 before 10/2000
            pd = pandas_module()
            try:
                ordered = parse_dates(pd, index, name, "index").is_monotonic_increasing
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
    if isinstance(x, list | tuple) and len({np.size(row) for row in x}) > 1:
        raise ValueError(f"{name} must have rows of equal length")
    _check_order(x, name)
    bad = _non_numeric_columns(x)
    if bad:
        raise TypeError(
            f"{name} has columns that are not numbers: {listed(bad)}. Drop them (rows are paired by "
            "position), or use .astype(float) if they hold numbers as objects; aptests.align matches panels "
            "by a date column or index"
        )
    if np.iscomplexobj(x):
        raise TypeError(f"{name} must be real numbers, got complex values")
    d = getattr(x, "dtypes", None)
    dtypes = (
        list(d)
        if d is not None and not isinstance(d, np.dtype) and hasattr(d, "__iter__")
        else [getattr(x, "dtype", None) or np.asarray(x).dtype]
    )
    true_false = [str(d).lower().startswith("bool") for d in dtypes]  # a factor can be a dummy variable
    if dtypes and (any(true_false) if name in ASSET_NAMES else all(true_false)):
        raise TypeError(f"{name} must be numbers, got true/false values")
    dtype: Any = getattr(x, "dtype", None)
    if getattr(dtype, "kind", "f") in "mM" or (hasattr(dtype, "is_temporal") and dtype.is_temporal()):
        raise TypeError(f"{name} must be numbers, got dates or times")
    try:
        a = _floats(x)
    except (TypeError, ValueError) as err:
        if isinstance(x, dict):
            raise TypeError(f"{name} must be numbers, got a dict; use pandas.DataFrame({name})") from err
        if np.asarray(x).dtype.kind in "US":
            raise TypeError(
                f"{name} must be numbers, got text ({np.asarray(x).flat[0]!s}): select columns by name "
                "first, as in frame[['Mkt-RF', 'SMB']], and read files with aptests.read_returns"
            ) from err
        raise TypeError(f"{name} must be numbers: {err}") from err
    if a.ndim == 0:
        raise ValueError(f"{name} must be an array or data frame with one row per period, got {x!r}")
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got {a.ndim} dimensions")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} is empty")
    return a


def check_size(a: Array, name: str, source: object = None) -> None:
    """Refuse a column whose largest finite value is above 1e8 or below 1e-10 in size (zeros aside)."""
    _refuse_size(np.where(np.isfinite(a), np.abs(a), 0.0).max(axis=0), a.shape[1], name, source)


def _refuse_size(size: Array, n: int, name: str, source: object) -> None:
    # Outside these sizes least squares drops the intercept or a column without a word (stress tests
    # lost it at 1e12 and 1e-14) and squares overflow.
    off = np.flatnonzero((size > 1e8) | ((size > 0) & (size < 1e-10)))
    if off.size:
        j = int(off[0])
        how = "as large as" if size[j] > 1 else "no larger than"
        raise ValueError(
            f"{name} column {column_labels(source, n, [j])[0]} has values {how} {size[j]:.3g} in "
            "size; "
            "aptests needs values such as returns in decimals or percent, so each column's largest value "
            "must be between 1e-10 and 1e8 in size: rescale it"
        )


def listed(items: list[str]) -> str:
    """``items`` as "a, b and c", the first five when there are more than six."""
    if len(items) > 6:
        return ", ".join(items[:5]) + f" and {len(items) - 5} more"
    return " and ".join([", ".join(items[:-1]), items[-1]]) if len(items) > 1 else items[0]


def column_labels(source: object, n: int, which: Iterable[int]) -> list[str]:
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
ASSET_NAMES = ("test_assets", "returns", "returns1", "returns2", "benchmarks")
_GROSS_OK: ContextVar[bool] = ContextVar("aptests_gross_ok", default=False)


def typical_size(x: Array) -> float:
    """The median size of the returns in ``x`` that are not zero, as those of days without a trade are."""
    moved = np.abs(x[np.isfinite(x) & (x != 0)])
    return float(np.median(moved)) if moved.size else 0.0


def _median_at_most(a: Array, cut: float, full: bool) -> NDArray[np.bool_]:
    """``median(a, axis=0) <= cut`` for non-negative ``a`` (NaN ignored unless ``full``, when none is), from a
    count of the values up to ``cut``: the median of ``m`` values is at most ``cut`` when more than half
    of them are, and is not when fewer than half are. Only an even ``m`` with exactly half of them up to
    ``cut`` needs the median itself (the mean of the two middle values), taken for those columns."""
    m = a.shape[0] if full else np.isfinite(a).sum(axis=0)
    up = (a <= cut).sum(axis=0)
    # odd m: the middle value is up to cut; even m: both middle values are
    out: NDArray[np.bool_] = 2 * up > m
    tie = np.flatnonzero((2 * up == m) & (m % 2 == 0))
    if len(tie):
        out[tie] = (np.median(a[:, tie], axis=0) if full else np.nanmedian(a[:, tie], axis=0)) <= cut
    return out


def _lag_correlation(a: Array, b: Array) -> Array | None:
    """The correlation of each column of ``a`` with that of ``b`` (no NaN) from sums of squares and
    products, which are several times cheaper than centring both arrays, or ``None`` when that is not sure
    to leave every comparison with 0.8, 0.9 and 0.95 unchanged. The centred sums lose the digits that
    ``cond`` (the raw second moments over the centred ones, the larger of the two) takes: each sum of ``t``
    terms is off by at most ``t`` times the rounding unit times its size, so the correlation is off by less
    than ``tol``."""
    t = len(a)
    sa, sb = a.sum(axis=0), b.sum(axis=0)
    saa, sbb = np.einsum("ij,ij->j", a, a), np.einsum("ij,ij->j", b, b)
    caa, cbb = saa - sa * sa / t, sbb - sb * sb / t
    with np.errstate(all="ignore"):
        cond = np.maximum(saa / caa, sbb / cbb)
        rho = (np.einsum("ij,ij->j", a, b) - sa * sb / t) / np.sqrt(caa * cbb)
        tol = 16 * t * np.finfo(float).eps * cond
        near = np.abs(rho[:, None] - np.array([0.8, 0.9, 0.95])) <= tol[:, None]
    return rho if bool(np.all((caa > 0) & (cbb > 0) & ~near.any(axis=1))) else None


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
    full = bool(ok.all())  # the NaN-aware functions are several times slower
    v = x if full else np.where(ok, x, np.nan)[:, use]
    cols = np.arange(x.shape[1]) if full else np.flatnonzero(use)
    rho = np.zeros(v.shape[1])
    with np.errstate(all="ignore"):
        if full:
            lo, hi = v.min(axis=0), v.max(axis=0)
        else:
            lo, hi = np.nanmin(v, axis=0), np.nanmax(v, axis=0)
        decimals = _median_at_most(np.abs(v), 0.2, full)
        if v.shape[0] >= 24:  # first-order autocorrelation, over consecutive periods with both values
            a, b = v[1:], v[:-1]
            if full and (fast := _lag_correlation(a, b)) is not None:
                rho = fast
            elif full:  # every pair counts: the same sums without the masks
                cnt = np.full(v.shape[1], len(a))
                da, db = a - a.sum(axis=0) / cnt, b - b.sum(axis=0) / cnt
            else:
                pair = np.isfinite(a) & np.isfinite(b)
                cnt = pair.sum(axis=0)
                a, b = np.where(pair, a, 0.0), np.where(pair, b, 0.0)
                ma, mb = a.sum(axis=0) / np.maximum(cnt, 1), b.sum(axis=0) / np.maximum(cnt, 1)
                da, db = np.where(pair, a - ma, 0.0), np.where(pair, b - mb, 0.0)
            if not (full and fast is not None):
                denom = np.sqrt((da * da).sum(axis=0) * (db * db).sum(axis=0))
                good = (cnt >= 23) & (denom > 0)
                rho[good] = (da * db).sum(axis=0)[good] / denom[good]
    low = np.flatnonzero((lo <= -0.99) | ((hi >= 98.0) & decimals))  # no code lies between
    if len(low):
        part = v[:, low]
        hit = np.zeros(part.shape, dtype=bool)
        moved = np.sort(np.where(np.isfinite(part) & (part != 0), np.abs(part), np.inf), axis=0)
        count = np.isfinite(moved).sum(axis=0)  # a thinly traded stock in percent is mostly zero
        small = decimals[low] & (moved[np.maximum(count - 1, 0) // 2, np.arange(len(low))] <= 0.2)
        med_low = np.median(np.abs(part), axis=0) if full else np.nanmedian(np.abs(part), axis=0)
        for c in _DECIMAL_CODES:
            # a count that is mostly zero can reach 99
            can = np.ones(len(low), dtype=bool) if c in _LOW_CODES else small & ((c < 0) | (med_low > 0))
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
    # A Treasury bill is as persistent as a level, but small: below 5%, or beside the other columns.
    others: Array = np.array(
        [typical_size(v[:, j]) for j in np.flatnonzero((rho <= 0.5) & (lo <= 10))] if len(rest) else []
    )
    most = max(0.05, 5 * float(np.median(others))) if len(others) else 0.05
    rate = np.maximum(np.abs(lo), np.abs(hi)) <= most
    for j in rest:
        col = int(cols[j])
        steps = np.diff(v[np.isfinite(v[:, j]), j])
        months = v[np.isfinite(v[:, j]), j] // (100 if hi[j] > 1e7 else 1) % 100  # of 200001 or 20000131
        in_time = (steps >= 0).all() or (steps <= 0).all()  # a count of 205,000 is not May of 2050
        in_time |= lo[j] > 1e5 and ((months >= 1) & (months <= 12)).all()
        ranges = any(a0 <= lo[j] and hi[j] <= b0 for a0, b0 in DATE_RANGES)
        if not decimals[j] and whole[j] and in_time and ranges:
            kinds["dates"].append(col)
        elif whole[j] and len(steps) >= 2 and (steps == steps[0]).all():
            kinds["rows"].append(col)
        elif (
            not decimals[j]
            and lo[j] > 0
            and 0.8 < med[j] < 1.25
            and sd[j] < 0.25 * med[j]
            and not (rho[j] > 0.8 and sd[j] > 0.05)  # Treasury bills in percent about 1980
        ):
            kinds["gross"].append(col)
        elif (
            not decimals[j]
            and not rate[j]
            and (
                (lo[j] > 0 and med[j] > 2 and rho[j] > 0.9)
                or (lo[j] > 10 and 80 < med[j] < 125 and sd[j] < 0.25 * med[j])  # gross returns in percent
            )
        ):
            kinds["prices"].append(col)
        elif rho[j] > 0.95 and not rate[j]:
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
    "prices": "looks like prices or index levels, not returns; use their percentage changes (from gross "
    "returns in percent, such as 101.3, subtract 100)",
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
            label = column_labels(source, a.shape[1], kinds[kind][:1])[0]
            message = f"{name} column {label} {_REFUSED[kind]}"
            if kind == "gross" and name not in ASSET_NAMES:
                message += (
                    ". A non-traded factor that is near 1 (a level in percent, say) can be passed minus its "
                    "mean, which changes no beta, premium or SDF"
                )
            raise ValueError(message)
    if name in ASSET_NAMES and 0 < 2 * len(kinds["percent"]) < a.shape[1]:
        sizes = np.array([typical_size(c) for c in a.T])
        usual = float(np.median(np.delete(sizes, kinds["percent"])))
        for j in kinds["percent"]:
            # A unit error is a factor of 100; a stock in percent beside short bonds in percent is 20 to 40.
            if sizes[j] > 50 * usual > 0 and in_percent(a[np.isfinite(a[:, j]), j]):
                label = column_labels(source, a.shape[1], [j])[0]
                raise ValueError(
                    f"{name} column {label} looks like returns in percent beside others in decimals (typical "
                    f"size {sizes[j]:.2g} against {usual:.2g}); give every column in decimals"
                )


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
    if width < 4:
        _repeated_runs(rows, n1, n2)
        return
    times = []
    for x in rows.T:
        srt = np.sort(np.nan_to_num(x, nan=np.pi))
        step = srt[1:] != srt[:-1]
        if step.all():  # no two periods agree in this column, so none agrees in every column
            return
        times.append(np.diff(np.flatnonzero(np.r_[True, step, True])))  # the counts np.unique gives
    agree = np.prod([(c * (c - 1.0)).sum() / max(t * (t - 1), 1) for c in times])
    if t * t * agree > 1e-3:
        _repeated_runs(rows, n1, n2)
        return
    # periods of one value throughout do not count: no trade, or every option worthless
    keep = np.flatnonzero(np.ptp(np.nan_to_num(rows, nan=0.0), axis=1) > 0)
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
            "is the data repeated (stacked twice or rows copied)? If you resample the periods yourself, "
            "add noise too small to matter, such as 1e-10, to the factors"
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
    size = np.abs(a).max(axis=0)
    if np.isfinite(size).all():  # no NaN or infinity anywhere: the size is the one check_size finds
        _refuse_size(size, a.shape[1], name, source)
        return a
    check_size(a, name, source)
    bad = (~np.isfinite(a)).sum(axis=0)
    if bad.any():
        cols = np.flatnonzero(bad)
        labels = column_labels(source, a.shape[1], cols)
        where = listed([f"{c} ({k} of {len(a)})" for c, k in zip(labels, bad[cols], strict=True)])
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


def check_same_indexes(panels: Iterable[tuple[object, str]]) -> None:
    """``check_same_index`` between all the named objects that have an index, so that an array among them
    does not hide a mismatch."""
    dated = [(x, n) for x, n in panels if hasattr(getattr(x, "index", None), "equals")]
    for x, n in dated[1:]:
        check_same_index(dated[0][0], x, dated[0][1], n)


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
            both = f"both {n1} and {n2}" if n2 else n1
            raise ValueError(f"no period has complete data in {both}")
        a, b = a[keep], b[keep]
    if record is not None:
        record.kept.append(a.shape[0])
    a, b = _check_finite(a, n1, r1), _check_finite(b, n2, r2)
    if values:
        check_values(a, n1, r1)
        check_values(b, n2, r2)
        _repeated_periods(a, b, n1, n2)
    return a, b


def _far_from_singular(g: Array, error: float) -> bool:
    """Whether the smallest eigenvalue of the symmetric ``g``, which rounding moves by ``error`` at most, is
    certainly above 1e-8 of the largest: a hundred times the 1e-10 at which data are refused as collinear."""
    w = np.linalg.eigvalsh(g)
    return bool(w[0] - error > 1e-8 * (w[-1] + error))


def _well_conditioned(g: Array, t: int) -> bool:
    """Whether the cross-product ``g`` of a ``t``-row matrix with columns of one size (``g`` is the sum of
    ``t`` products) certainly has a condition number below 1e5 for the matrix, so that its SVD need not be
    taken. The squares of the singular values are the eigenvalues of ``g``, which is off by at most ``t``
    rounding units of the product of the column sizes in each entry; eight times that is allowed for here."""
    if not np.isfinite(g).all():
        return False
    return _far_from_singular(g, 8 * t * np.finfo(float).eps * len(g) * float(np.diag(g).max()))


def _collinear(z: Array) -> list[int] | None:
    """``None``, or the columns of ``z`` that are collinear or so nearly that results lose accuracy: a
    condition number above 1e5 (stress tests lost three digits at about 1e6). The list is empty when
    there are more columns than periods, so that no column in particular is at fault."""
    if z.shape[0] >= z.shape[1] and _well_conditioned(z.T @ z, z.shape[0]):
        return None
    _, s, vt = thin_svd(z)
    if len(s) < z.shape[1]:
        return []
    if s[-1] > 1e-5 * s[0]:
        return None
    weights = np.abs(vt[-1])  # of the combination that (nearly) vanishes
    return [int(j) for j in np.flatnonzero(weights > 1e-3 * weights.max())]


def _collinear_message(name: str, columns: list[int], n: int, source: object, rest: str) -> str:
    if not columns:
        return f"{name} are collinear: {n} columns are more than the number of periods"
    which = listed(column_labels(source, n, columns))
    return f"{name} are collinear (or nearly): {rest} (columns involved: {which})"


def refuse_level(f: Array, name: str, source: object = None) -> None:
    """Refuse a column that hardly varies beside its size, for methods that cannot centre it."""
    flat = np.flatnonzero(f.std(axis=0) <= 1e-5 * np.abs(f).max(axis=0))
    for c in column_labels(source, f.shape[1], flat):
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
    for c in column_labels(source, n, np.flatnonzero(sd <= 1e-12 * np.abs(f).max(axis=0))):
        raise ValueError(f"{name} column {c} is constant, so it is collinear with the intercept")
    bad = _collinear((f - f.mean(axis=0)) / sd)
    if bad is not None:
        rest = "a column is a linear combination of the others"
        raise ValueError(_collinear_message(name, bad, n, source, rest))


def _assets_clear(f: Array, r: Array, joint: bool) -> bool:
    """Whether ``check_assets`` certainly finds nothing to refuse, decided from the centred cross-products
    of ``f`` and ``r`` instead of the residuals (a T x N pass less). The residual cross-products
    ``Srr - Srf Sff^-1 Sfr`` are off by at most ``err`` in the diagonal, ``t + k`` rounding units of the
    size of the column of ``r`` times ``1 + cond(Sff)`` (8 times that here), and by at most a relative
    ``rel`` in the residual correlations. Either every residual is then certainly more than twice the limit
    and their correlation matrix ``_far_from_singular``, or the exact computation decides."""
    t, k = f.shape
    n = r.shape[1]
    z = np.empty((t, k + n))
    z[:, :k], z[:, k:] = f - f.mean(axis=0), r - r.mean(axis=0)
    g = z.T @ z
    if not np.isfinite(g).all():
        return False
    wf = np.linalg.eigvalsh(g[:k, :k])
    if wf[0] <= 0 or wf[-1] > 1e6 * wf[0]:
        return False
    eps = np.finfo(float).eps
    srr = np.diag(g)[k:]
    ee = g[k:, k:] - g[:k, k:].T @ np.linalg.solve(g[:k, :k], g[:k, k:])
    d = np.diag(ee)
    err = 8 * (t + k) * eps * (1 + wf[-1] / wf[0]) * srr
    limit = 1e-8 * np.sqrt(srr / t) + 1e-12 * np.abs(r).max(axis=0)
    if not ((d - err) > 4 * t * limit**2).all():  # the residual is above twice the limit
        return False
    if not joint or n < 2:
        return True
    rel = float((err / d).max())
    c = ee / np.sqrt(np.outer(d, d))
    return _far_from_singular(c, 3 * n * rel + 8 * n * eps)


def check_assets(
    f: Array, r: Array, name: str, regressors: str, source: object = None, joint: bool = True
) -> None:
    """Raise if a test asset is constant or exactly spanned by ``[1, f]`` or, with ``joint``, if the
    residuals of the test assets are collinear (a test asset is a combination of others and ``f``)."""
    if _assets_clear(f, r, joint):
        return
    e = ols(f, r)[2]
    n, sd_e = r.shape[1], e.std(axis=0)
    spanned = np.flatnonzero(sd_e <= 1e-8 * r.std(axis=0) + 1e-12 * np.abs(r).max(axis=0))
    for c in column_labels(source, n, spanned):
        raise ValueError(f"{name} column {c} is constant or an exact combination of the {regressors}")
    bad = _collinear(e / sd_e) if joint and n > 1 else None
    if bad is not None:
        rest = f"a column is a combination of the others and the {regressors}"
        raise ValueError(_collinear_message(name, bad, n, source, rest))


def check_returns(r: Array, name: str, source: object = None, joint: bool = True) -> None:
    """Raise if a column of ``r`` is constant or, with ``joint``, if the columns are collinear (as
    they always are with more columns than periods)."""
    n = r.shape[1]
    lo, hi = r.min(axis=0), r.max(axis=0)
    # The standard deviation of t values is at least (hi - lo) / sqrt(2 t), from the two extremes alone: a
    # range a million times the limit shows that no column is constant, without taking the deviations.
    if (joint and n > 1) or not ((hi - lo) / np.sqrt(2 * len(r)) > 1e-6 * np.maximum(hi, -lo)).all():
        sd = r.std(axis=0)
        for c in column_labels(source, n, np.flatnonzero(sd <= 1e-12 * np.abs(r).max(axis=0))):
            raise ValueError(f"{name} column {c} is constant")
        bad = _collinear((r - r.mean(axis=0)) / sd) if joint and n > 1 else None
        if bad is not None:
            rest = "a column is a linear combination of the others"
            raise ValueError(_collinear_message(name, bad, n, source, rest))


def column_names(x: object, n: int, prefix: str) -> list[str]:
    """Column names of a pandas or Polars frame (or a named series); ``prefix_i`` otherwise."""
    cols = getattr(x, "columns", None)
    if cols is not None and len(cols) == n:
        return [str(c) for c in cols]
    name = getattr(x, "name", None)
    if n == 1 and isinstance(name, str | int) and name != "":
        return [str(name)]
    return [f"{prefix}_{i}" for i in range(n)]


def with_intercept(names: list[str], label: str = "const") -> list[str]:
    """``names`` after the ``label`` of the intercept, which none of them may have."""
    if label in names:
        raise ValueError(f"a column is named {label!r}, as the intercept is in the results; rename it")
    return [label, *names]


def numbered(names: list[str]) -> bool:
    """Whether the columns are named by numbers such as 1 to 25, which could be positions as well: a number
    then means the name. With tickers such as 2330 a small number can only be a position."""
    return all(n.isdigit() for n in names) and min(map(int, names)) <= len(names)


def check_unique(labels: list[str], what: str) -> None:
    """Raise if a label repeats, where results are looked up by it."""
    for label in labels:
        if labels.count(label) > 1:
            raise ValueError(f"{what} has more than one {label!r}")


def in_percent(x: Array) -> bool:
    """Whether finite returns are in percent, not decimals: annual returns of stocks in decimals can be as
    large, but none is below -1 and they are not typically above 1."""
    size = typical_size(x)
    return size > 0.2 and bool(x.min() < -1.5 or size > 1.0)


def risk_free_column(risk_free: ArrayLike, test_assets: ArrayLike, factors: ArrayLike) -> Array:
    """The risk-free rate as a column, one rate per period of the panels."""
    check_same_index(test_assets, risk_free, "test_assets", "risk_free")
    check_same_index(factors, risk_free, "factors", "risk_free")
    rf, assets = as_panel(risk_free, "risk_free"), as_panel(test_assets, "test_assets")
    t = assets.shape[0]
    if rf.size != t or 1 not in rf.shape:
        raise ValueError(f"risk_free must be one rate per period ({t}); got shape {rf.shape}")
    check_values(rf.reshape(-1, 1), "risk_free", None)
    known, returns = rf[np.isfinite(rf)], assets[np.isfinite(assets)]
    # A monthly rate in percent reached 0.3 in most decades, far above typical returns in decimals. A yearly
    # rate in decimals can too with high inflation, but then returns are as large. Typical returns above 0.2
    # are in percent themselves, or yearly.
    high = known.size > 0 and (np.median(np.abs(known)) > 0.2 or known.max() > 0.3)
    if high and returns.size and known.max() > (3 if (size := typical_size(returns)) <= 0.2 else 10) * size:
        raise ValueError(
            f"risk_free looks like a rate in percent (up to {known.max():.2g}), and it is added to 1 plus "
            "returns in decimals: divide by 100"
        )
    return rf.reshape(-1, 1)


def select_rows(x: Any, keep: Any) -> Any:
    """The rows of ``x`` where ``keep``, in its own type, so that column names survive."""
    if hasattr(x, "iloc"):
        return x.iloc[keep]
    return x.filter(keep.tolist()) if hasattr(x, "filter") else np.asanyarray(x)[keep]


def unbalanced_panels(test_assets: ArrayLike, factors: ArrayLike, dropna: bool) -> tuple[Array, Array, Array]:
    """Factors without missing values and test assets that may have them, with the rows kept."""
    _, r = same_periods(factors, test_assets, "factors", "test_assets")
    f, rows = paired(factors, np.arange(len(r)), "factors", "test_assets", dropna, values=False)
    keep = rows[:, 0].astype(int)
    r = r[keep]
    check_values(f, "factors", factors)
    check_size(r, "test_assets", test_assets)
    check_values(r, "test_assets", test_assets)
    _repeated_periods(f, r, "factors", "test_assets")
    return f, r, keep
