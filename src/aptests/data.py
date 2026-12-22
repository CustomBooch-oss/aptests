"""Return panels before a test: reading CSV files, matching dates, and checking the data."""

from __future__ import annotations

import codecs
import csv
import datetime
import io
import itertools
import os
import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ._common import (
    DATE_RANGES,
    MISSING_CODES,
    Array,
    Result,
    _columns,
    _floats,
    _listed,
    as_numbers,
    check_assets,
    check_flag,
    check_regressors,
    column_kinds,
    column_names,
    pandas_module,
    refuse_lazy,
    same_periods,
)
from .bayes import bayes_alpha_test, bryzgalova_huang_julliard
from .identification import beta_test, premia_test, rank_test
from .sdf import hj_distance, hj_factor_selection, sdf_gmm
from .spanning import (
    alphas,
    fan_liao_yao,
    grs,
    huberman_kandel,
    kempf_memmel,
    pesaran_cd,
    pesaran_yamagata,
    step_down,
)
from .supervised import omitted_factor_check, supervised_pca
from .three_pass import giglio_xiu
from .two_pass import (
    csrt,
    fama_macbeth,
    four_split,
    residual_factor_check,
    rsquared_value_test,
    traded_premia_test,
)

__all__ = ["DataCheckResult", "align", "characteristic_portfolios", "check_data", "read_returns"]

# A field that is a date: 200001, 2000-01-31, 1/31/2000 00:00:00, Jan 2000, 31-Jan-2000 or 2000Q1
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_NAMES = (  # the words of dates
    *("january", "february", "march", "april", "may", "june", "july", "august", "september", "october"),
    *("november", "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"),
    *("quarter", "am", "pm", "utc", "gmt", "z"),
)
_DATE_FIELD = re.compile(
    rf"\d[\d/.:TZ+ -]*|(?:\d{{1,2}}[ -]?)?{_MONTH}[ .-]*(?:\d{{1,2}},? )?\d{{2,4}}|\d{{4}}[ -]?Q[1-4]", re.I
)


_NUMBER = re.compile(r"[+-]?[\d.,]*\d(?:e[+-]?\d+)?", re.I)
_MISSING = ("na", "nan", ".", "-")


def _shape(field: str) -> str:
    """How a date is written: a for a word, y for a year, 0 for other digits; only digits by their number."""
    if field.isdigit():
        return f"{len(field)} digits"
    words = re.sub(r"[^\W\d_]+\.?", "a", field)
    return re.sub(r"\d+", "0", re.sub(r"\d{4,}", "y", words))


def _date_words(field: str) -> bool:
    """Whether every word of a field is the name of a month or a day, or its start."""
    words = re.findall(r"[^\W\d_]+", field.lower())
    return all(any(name.startswith(w) for name in _NAMES) for w in words)


def _is_date(field: str) -> bool:
    """Whether a field alone reads as a date, in a known form or as Fri 31 Dec 1999."""
    return bool(_DATE_FIELD.fullmatch(field) or (re.match(r"\w.*\d", field) and _date_words(field)))


def _sentence(line: str, sep: str) -> bool:
    """Whether the first field of a line is text of three words or more."""
    first = _first_field(line, sep)[0]
    return len(re.findall(r"[^\W\d_]+", first)) >= 3 and not _is_date(first)


def _dated(field: str, like: str) -> bool:
    """Whether a first field is a date: by itself, or in the form of the row above it."""
    alike = re.search(r"\d", field) and _shape(field) == _shape(like)
    return _is_date(field) or bool(alike and _date_words(field) >= _date_words(like))


def _cut_short(field: str, like: str) -> bool:
    """Whether a field could be the start of a date written like the one above it."""
    start, full = (_shape(x).replace("y", "0") for x in (field, like))  # a year can be cut too
    return _date_words(field) and full.startswith(start)


def _separator(lines: list[str]) -> str:
    """The separator that cuts the most lines into a date and more, or else the most lines in a row into the
    same number of fields. A comma can also be a decimal mark or stand in a note."""

    def rows(sep: str) -> tuple[int, int]:
        cut = [_first_field(line, sep) for line in lines[:1000] if line.strip()]
        runs = (len(list(same)) for n, same in itertools.groupby(n for _, n in cut) if n > 1)
        return sum(n > 1 and _is_date(first) for first, n in cut), max(runs, default=0)

    return max((";", "\t", ","), key=rows)


def _first_table(lines: list[str], sep: str) -> tuple[list[str], str]:
    """The header and rows of the first table: the first run of two or more non-blank lines with the
    same number (at least two) of fields, and the first date written alike below it. Notes above it and
    further tables below it (such as the annual table in French's files) are left out."""
    block: list[str] = []
    width = 0
    lines = [line for line in lines if line.strip(sep + " \t\r")]  # without blank lines and empty rows
    for i, line in enumerate(lines):
        first, n = _first_field(line, sep)
        if block and n == width:
            # A note can have as many commas as the header below it, but it starts with a sentence.
            note = len(block) == 1 and _sentence(block[0], sep) and not _is_date(first)
            if note:
                block = []
            block.append(line)
            continue
        table = len(block) > 1
        # A row of another length that starts with a date or a number is a broken row: another table starts
        # with its header, and a note with a word.
        last = _first_field(block[-1], sep)[0] if block else ""
        mark = "." if sep == "," else ".,"
        numbers = re.search(rf"(?:^|{sep})\s*\"?-?\d*[{mark}]\d", line)  # a row without its date
        lost = numbers or first.lower() in _MISSING
        lost = lost or (n == 1 and i == len(lines) - 1 and _cut_short(first, last))
        if block and (_dated(first, last) or _NUMBER.fullmatch(first) or (table and lost)):
            raise ValueError(
                f"the row for {first} has {n} fields but the header has {width}; "
                f"write a missing value as an empty field ({sep}{sep}) and quote text that holds a {sep!r}"
            )
        if table:  # another table starts with its header, so a dated row here belongs to this one
            rest = [_first_field(x, sep) for x in lines[i + 1 :]]
            after, m = next((x for x in rest if x[1] == width), ("", 0))
            years = [len(x) == 4 for x in (after, last)]
            if m == width and _dated(after, last) and years[0] == years[1]:  # not an annual table
                raise ValueError(f"the line {line.strip()[:60]!r} interrupts the table; remove it")
            dates = (x for x, _ in rest if _is_date(x) and _shape(x) == _shape(last))
            return block, next(dates, "")
        block, width = ([line], n) if n >= 2 else ([], 0)
    return (block if len(block) > 1 else []), ""


def _first_field(line: str, sep: str) -> tuple[str, int]:
    """The first field of a line and the number of its fields (a quoted one may hold the separator). A
    note that a spreadsheet padded with empty cells has one."""
    fields = [x.strip() for x in next(csv.reader([line], delimiter=sep))] or [""]  # a lone quote
    return fields[0], len(fields) if any(fields[1:]) or _is_date(fields[0]) else 1


def _dates(pd: Any, index: Any, path: str, where: str = "first column") -> Any:
    """Parse dates: YYYYMM, YYYYMMDD and YYYY as French writes them, else any date pandas reads."""
    index = pd.Index(index)
    if index.isna().any():
        raise ValueError(f"{path}: the date is missing in data row {int(index.isna().argmax()) + 1}")
    text = pd.Index(index).astype(str).str.strip()
    if text.str.fullmatch(r"\d{4,8}\.0*").all():  # dates saved from a float column, such as 200001.0
        text = text.str.replace(r"\.0*$", "", regex=True)
    if text.str.fullmatch(r"\d{4}\.\d{1,2}").all():  # 2000.10 read as the number 2000.1
        clear = text.str.endswith(".10").any()  # beside 2000.10, 2000.1 is January
        one = text.str.endswith(".1").any()
        october = text.str.fullmatch(r"\d{4}\.(?:0\d|1[12])").any()  # the other months have two digits
        if one and not clear and (text.str.fullmatch(r"\d{4}\.[2-9]").any() or not october):
            raise ValueError(
                f"{path}: 2000.1 can be January or October in the {where}; write 200001 or 200010"
            )
        text = text if clear else text.str.replace(r"\.1$", ".10", regex=True)
        parts = set(text.str.split(".").str[1])
        if parts == {"5"} or not all(1 <= int(x) <= 12 for x in parts):  # 1995.25 is a quarter of a year on
            raise ValueError(f"{path}: the {where} holds decimal years such as {text[0]!r}; write YYYY-MM-DD")
    text = text.str.replace(r"^(\d{4})-?[mM](\d{1,2})$", r"\1-\2", regex=True)  # 2000m1, 2000M01 or 2000-M01
    if text.str.fullmatch(r"\d{4}[^\dA-Za-z][1-4]").all() and text.str[:4].nunique() > 1:
        raise ValueError(
            f"{path}: the {where} holds {text[0]!r} and so on to 4 in every year, which can be quarters or "
            "months; write 1980Q1 or 1980-01"
        )
    shapes = text.map(_shape)
    if shapes.nunique() > 1:  # pandas would guess, date by date
        other = text[int((shapes != shapes[0]).argmax())]
        raise ValueError(
            f"{path}: the dates in the {where} are written in several ways, such as {text[0]!r} and "
            f"{other!r}; write them all as YYYY-MM-DD"
        )
    formats = {r"\d{6}": "%Y%m", r"\d{8}": "%Y%m%d", r"\d{4}": "%Y"}
    fmt = next((f for pattern, f in formats.items() if text.str.fullmatch(pattern).all()), None)
    # day and month in either order, as 01/02/2000: a number above 12 in either place settles which
    parts = text.str.extract(r"^(\d{1,2})[-/. ](\d{1,2})[-/. ]\d{2,4}\b")
    numeric = fmt is None and bool(parts[0].notna().any())  # other rows count as 0/0
    first, second = (parts[i].fillna("0").astype(int) for i in (0, 1))
    dayfirst = numeric and bool((first > 12).any())
    monthfirst = numeric and bool((second > 12).any())
    ambiguous = numeric and not dayfirst and not monthfirst and bool((first != second).any())
    try:
        if dayfirst and monthfirst:
            raise ValueError  # neither order reads every date
        if not text.str.contains(r"\d{4}").all():  # pandas puts the year 63 in 2063, or reads it as a day
            raise ValueError
        if fmt is None and text.str.fullmatch(r"-?\d+").all():  # row numbers, not dates
            raise ValueError
        if fmt and not text.str.match("1[89]|2[01]").all():  # 6307 is July 1963, and 102010 October 2010
            raise ValueError
        # pandas takes the form of the first date for all, and May can be a short or a full month name
        if (
            fmt is None
            and int(pd.__version__.split(".")[0]) >= 2
            and text.str.contains("may", case=False).any()
        ):
            fmt = "mixed"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pandas warns when it has to guess the format
            dates = pd.DatetimeIndex(pd.to_datetime(text, format=fmt, dayfirst=dayfirst))
        if dates.year.min() < 1800 or dates.year.max() > 2200:
            raise ValueError
        if not text.str.contains(":").any() and (dates != dates.normalize()).any():  # M1 2000 as a second
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError(
            f"{path}: cannot read the dates in the {where} (first value {text[0]!r}); "
            "write them as YYYYMM, YYYY-MM-DD or similar, with four-digit years"
        ) from None
    if ambiguous:
        raise ValueError(
            f"{path}: the dates in the {where} (first value {text[0]!r}) read differently day-first and "
            "month-first; write them as YYYY-MM-DD or YYYYMM"
        )
    return dates


def _later(pd: Any, field: str, end: Any) -> bool:
    """Whether a date as written is after ``end`` (False if it can be read in two ways)."""
    try:
        return bool(_dates(pd, [field], "").tz_localize(None)[0] > end)
    except ValueError:
        return False


def read_table(pd: Any, path: str) -> tuple[Any, int]:
    """The first table of a CSV file as numbers indexed by date, and how many missing codes it held.

    The separator may be a comma, or a semicolon or a tab (the decimal mark is then a comma if any
    number has one, as in European spreadsheet exports).
    """
    if os.path.isdir(path):
        raise ValueError(f"{path} is a folder, not a CSV file")
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):  # Excel's "Unicode text"
        content = raw.decode("utf-16")
    else:
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:  # older Windows exports
            content = raw.decode("cp1252", errors="replace")
    if re.search(r"[\x00-\x08\x0e-\x1f]", content):
        raise ValueError(f"{path} is not a text CSV file (if it is a spreadsheet, save it as CSV)")
    lines = content.splitlines()
    sep = _separator(lines)
    try:
        table, later = _first_table(lines, sep)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None
    if sep == "," and any(re.search("[;\t]", line) for line in table[1:]):
        raise ValueError(f"{path}: some rows hold a semicolon or a tab beside commas; use one separator")
    if not table:
        raise ValueError(f"{path}: no table found (a header line, then one line per date)")
    head = [x.strip() for x in next(csv.reader([table[0]], delimiter=sep))]
    numbers = all(re.fullmatch(r"-?\d*[.,]\d+", x) for x in head[1:])
    if _dated(head[0], _first_field(table[1], sep)[0] if numbers else ""):
        raise ValueError(f"{path}: the first line starts with a date, not column names; add a header line")
    try:
        frame = pd.read_csv(
            io.StringIO("\n".join(table)),
            sep=sep,
            decimal="," if sep != "," and re.search(r"\d,\d", "\n".join(table[1:])) else ".",
            converters={0: str},  # the dates as written
            skipinitialspace=True,
            na_values=["", "NA", "NaN", "nan", ".", "-"],
        )
        rows = len(frame)
    except IndexError:  # pandas 1.5
        rows = 0
    if rows != len(table) - 1:  # a quote that is not closed takes in the rows after it
        raise ValueError(f"{path}: {len(table) - 1} rows were read as {rows}; is a quote not closed?")
    dates = pd.Index(frame.iloc[:, 0], name=str(frame.columns[0])).str.strip()
    frame = frame.iloc[:, 1:].set_axis(dates.where(~dates.str.lower().isin(["", *_MISSING])), axis=0)
    unnamed = [c for c in frame.columns if str(c).startswith("Unnamed: ") and frame[c].isna().all()]
    frame = frame.drop(columns=unnamed)  # from a separator at the end of every line
    frame.columns = [str(c).strip() for c in frame.columns]
    text = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if text:
        raise ValueError(
            f"{path}: column(s) {', '.join(map(repr, text))} are not numbers; the first column "
            "must hold the dates and every other column one return series"
        )
    frame.index = _dates(pd, frame.index, path).tz_localize(None)
    if later and _later(pd, later, frame.index.max()):
        raise ValueError(
            f"{path}: a second table goes on from {later}, after the end of the first; remove the lines "
            "between them"
        )
    codes = frame.isin(MISSING_CODES)
    return frame.mask(codes), int(codes.to_numpy().sum())


def read_returns(path: str | os.PathLike[str], *, percent: bool = False) -> Any:
    """Read a CSV file of returns into a pandas DataFrame indexed by date (needs pandas).

    The first column holds the dates and every other column one return series. The file may be one
    of Kenneth French's as downloaded, or a spreadsheet export: notes above the table and further
    tables below it (such as his annual returns) are skipped, the separator may be a comma, a
    semicolon or a tab, decimal commas are understood, and dates may be written YYYYMM, YYYYMMDD,
    YYYY or in any form pandas reads. His codes for a missing return, -99.99 and -999, become NaN. A
    file with a broken row, or with dates written in several ways, is refused; a row without a date and
    without any value counts as blank. The rows are returned in order of time.

    With ``percent`` the numbers are divided by 100, so that 1.5 becomes 0.015: aptests takes
    returns in decimals, and French's files are in percent.
    """
    check_flag(percent, "percent")
    frame, _ = read_table(pandas_module("read_returns"), os.fspath(path))
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index(kind="stable")
    return frame / 100 if percent else frame


def _has_dates(x: Any) -> bool:
    """Whether ``x`` is a pandas object whose index is not just row numbers (as after dropping rows),
    or a Polars frame with a date column."""
    if hasattr(x, "iloc"):
        kind = type(x.index).__name__
        if kind in ("DatetimeIndex", "PeriodIndex") or x.index.dtype.kind == "M":
            return True
        if kind in ("RangeIndex", "MultiIndex"):
            return False
        if x.index.dtype.kind in "iuf":  # such as 200001 or 1990
            return len(x) > 0 and any(a <= x.index.min() and x.index.max() <= b for a, b in DATE_RANGES)
        return (
            x.index.dtype.kind in "OUST"
            and len(x) > 0
            and bool(x.index.astype(str).str.contains(r"\d{4}").all())
        )
    return len(_date_columns(x)) > 0


def _date_columns(x: Any) -> list[str]:
    schema: Any = getattr(x, "schema", None)
    if not hasattr(schema, "items"):
        return []
    return [str(n) for n, t in schema.items() if str(t).startswith("Date")]  # Date or Datetime


def _polars_values(column: Any) -> Any:
    """A Polars column as a numpy array; times with a zone as local times, not in UTC."""
    if getattr(column.dtype, "time_zone", None):
        column = column.dt.replace_time_zone(None)
    return column.to_numpy()


def _by_date(pd: Any, x: Any, name: str) -> Any:
    """``x`` as a pandas object with a DatetimeIndex."""
    refuse_lazy(x, name)
    if not hasattr(x, "iloc"):
        dates = _date_columns(x)
        if len(dates) != 1:
            found = f"{len(dates)} date columns" if dates else "no dates"
            raise TypeError(
                f"{name} has {found}; give a pandas object with the dates in its index, or a Polars "
                "frame with one date column"
            )
        out = pd.DataFrame({c: x[c].to_numpy() for c in x.columns if c != dates[0]})
        index = pd.DatetimeIndex(_polars_values(x[dates[0]]))
    else:
        out, index = x.copy(), x.index
        if isinstance(index, pd.PeriodIndex):
            index = index.to_timestamp(how="end")
        elif isinstance(index, pd.MultiIndex):
            raise TypeError(f"{name} has a MultiIndex; give one row per date and one column per series")
        elif isinstance(index, pd.RangeIndex):
            raise TypeError(f"{name} has row numbers in its index; put the dates there (set_index)")
        elif not isinstance(index, pd.DatetimeIndex):
            index = _dates(pd, index, name, "index")
    if len(index) == 0:
        raise ValueError(f"{name} is empty")
    if index.hasnans:
        raise ValueError(f"{name}: the date is missing in row {int(index.isna().argmax())}")
    out.index = index.tz_localize(None)
    return out


def _all_by_date(pd: Any, panels: Sequence[Any], names: Sequence[str]) -> list[Any]:
    """``_by_date`` of each panel. Dates in different time zones are refused: the same period can have
    another day in each."""
    out = [_by_date(pd, p, n) for p, n in zip(panels, names, strict=True)]
    zones = {}
    for panel, name in zip(panels, names, strict=True):
        dates = panel.index if hasattr(panel, "iloc") else panel[_date_columns(panel)[0]].dtype
        zone = getattr(dates, "tz", None) or getattr(dates, "time_zone", None)
        if zone is not None:
            zones[str(zone)] = name
    if len(zones) > 1:
        (z1, n1), (z2, n2) = list(zones.items())[:2]
        raise ValueError(
            f"the dates of {n1} are in the time zone {z1} and those of {n2} in {z2}, where the same period "
            "can fall on another day; convert them to one zone (tz_convert) or drop it (tz_localize(None))"
        )
    return out


def match_dates(pd: Any, panels: Sequence[Any], names: Sequence[str]) -> list[Any]:
    """Match the rows of panels with a DatetimeIndex: by year when every panel has at most one row per
    year (so a year dated 1 January matches one dated 31 December), else by quarter or by month when every
    panel has at most one row in each (so month-end and month-start dates match), otherwise by day. Rows
    are sorted."""
    gaps = [p.index.unique().sort_values().to_series().diff().median() / pd.Timedelta(days=1) for p in panels]
    short, long = int(np.argmin(gaps)), int(np.argmax(gaps))
    if min(map(len, panels)) > 2 and gaps[long] > 1.5 * gaps[short]:
        raise ValueError(
            f"the panels have different frequencies: dates in {names[short]} are typically "
            f"{gaps[short]:.0f} days apart, in {names[long]} {gaps[long]:.0f} days; give all at the same "
            "frequency (if dates are day-first, such as 31/01/2000, write them as YYYY-MM-DD)"
        )
    freq = next((f for f in ("Y", "Q", "M") if all(p.index.to_period(f).is_unique for p in panels)), None)
    if freq is None and 28 < min(gaps) <= max(gaps) < 32:  # monthly but for a repeated month, refused below
        freq = "M"
    out = []
    for panel, name in zip(panels, names, strict=True):
        panel = panel.copy()
        days = panel.index
        panel.index = days.to_period(freq) if freq else days.normalize()
        dup = days[panel.index.duplicated()]
        if len(dup):
            same = days.normalize() == dup[0].normalize()
            what = f"date {_day(dup[0])}" if same.sum() > 1 else f"the month of {_day(dup[0])}"
            raise ValueError(f"{name}: {what} appears more than once")
        out.append(panel.sort_index())
    dates = out[0].index
    for panel in out[1:]:
        dates = dates.intersection(panel.index)
    if len(dates) == 0:
        spans = [
            f"{n} runs {_day(p.index[0])} to {_day(p.index[-1])}" for p, n in zip(out, names, strict=True)
        ]
        raise ValueError(f"the panels share no dates: {', '.join(spans)}")
    return [p.loc[dates] for p in out]


def _day(date: Any) -> str:
    return str(date).split()[0]


def align(*panels: Any) -> tuple[Any, ...]:
    """Match the rows of two or more return panels by date, keeping the dates that all of them have.

    Every other function pairs row t of one panel with row t of the next, so panels from different
    sources go through ``align`` first:

    ``portfolios, factors = align(portfolios, factors)``

    Each panel is a pandas DataFrame or Series with the dates in its index, or a Polars frame with
    one date column. Annual data (at most one row per year in every panel) are matched by year and
    quarterly and monthly data (at most one row in each) by quarter or month, so dates at the start and
    at the end of a period match; other data are matched by day.

    Returns the panels in the order given as pandas objects (needs pandas) with the same index,
    sorted by date: a PeriodIndex of the years, quarters or months, or the days. Values are not changed
    and missing ones are kept. Repeated dates, panels without a common date, in different time zones or of
    different frequencies are refused.
    """
    if len(panels) < 2:
        raise ValueError("align needs at least two panels")
    pd = pandas_module("align")
    names = [f"panel {i + 1}" for i in range(len(panels))]
    return tuple(match_dates(pd, _all_by_date(pd, panels, names), names))


def _rank_weights(c: Array, held: Array) -> Array:
    """Weights of Kozak, Nagel and Santosh (2020), eqs. 31-32: in each row, the ranks of the values
    present among the held assets (ties averaged), over their count plus one, centred and divided by
    the sum of absolute deviations; missing values and assets not held weigh zero."""
    from scipy.stats import rankdata

    ok = held & np.isfinite(c)
    n = ok.sum(axis=1, keepdims=True)
    rc = rankdata(np.where(ok, c, np.inf), axis=1) / (n + 1)  # the missing rank last, apart
    dev = np.where(ok, rc - np.sum(np.where(ok, rc, 0.0), axis=1, keepdims=True) / np.maximum(n, 1), 0.0)
    scale = np.abs(dev).sum(axis=1, keepdims=True)
    return np.divide(dev, scale, out=np.zeros_like(dev), where=scale > 0)


def _wide(pd: Any, x: Any, name: str, date: str, asset: str) -> Any:
    """A long pandas or Polars frame as a pandas frame with columns (value column, asset) by date."""
    refuse_lazy(x, name)
    frame = x if hasattr(x, "iloc") else pd.DataFrame({c: _polars_values(x[c]) for c in x.columns})
    missing = [c for c in (date, asset) if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} has no column {_listed(missing)}; name the columns with date and asset")
    for column in (date, asset):
        if frame[column].isna().any():
            row = int(frame[column].isna().argmax())
            raise ValueError(f"{name}: the {column} is missing in row {row}")
    text = len(frame) > 0 and isinstance(frame[date].iloc[0], str | datetime.date)  # a Timestamp is a date
    if text and frame[date].dtype.kind != "M":  # text sorts 02/2001 before 10/2000
        days = pd.Index(list(frame[date].unique()), dtype=object)
        parsed = dict(zip(days, _dates(pd, days, name, f"column {date}"), strict=True))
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
    names = [str(n) for n in c.columns.get_level_values(0).unique()]
    if not names:
        raise ValueError(f"{label} has no column besides {date} and {asset}")
    try:
        dates = r.index.union(c.index).sort_values()
    except TypeError:
        raise TypeError(
            f"the {date} columns of returns and {label} are of different types: give dates"
        ) from None
    # characteristics after the last return, or before the last date ahead of the first, price nothing
    dates = dates[dates <= r.index.max()]
    early = dates[dates < r.index.min()]
    dates = dates[dates >= early[-1]] if len(early) else dates
    given, known = (x.columns.get_level_values(1).unique() for x in (r, c))
    if not given.isin(known).any():
        raise ValueError(f"returns and {label} share no {asset}, such as {given[0]!r} and {known[0]!r}")
    stocks = given.union(known)
    r = r[values[0]].reindex(index=dates, columns=stocks)
    cube = np.stack([_long_values(c[n].reindex(index=dates, columns=stocks), n) for n in names], axis=-1)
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
    zero. A period in which no stock has a characteristic gives that portfolio a return of zero.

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
      from the data is skipped, not a gap.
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
    if coded := column_kinds(r)["coded"]:
        raise ValueError(
            f"returns of stock {coded[0]} (counted from 0) hold a code for a missing value, such as -99.99, "
            "-999 or -99: replace it with NaN"
        )
    held = np.isfinite(r[1:])
    empty = np.flatnonzero(~held.any(axis=1))
    if empty.size:
        raise ValueError(f"no stock has a return in period {empty[0] + 1} (counted from 0)")
    rets = np.where(held, r[1:], 0.0)
    return np.stack(
        [np.sum(_rank_weights(c[:-1, :, k], held) * rets, axis=1) for k in range(c.shape[2])], axis=1
    )


# What check_data tries: every function that needs only test assets and factors.
_FUNCTIONS: dict[str, Callable[[Any, Any], object]] = {
    "alphas": lambda r, f: alphas(r, f, dropna=True),
    "grs": lambda r, f: grs(r, f, dropna=True),
    "csrt": lambda r, f: csrt(r, f, dropna=True),
    "pesaran_yamagata": lambda r, f: pesaran_yamagata(r, f, dropna=True),
    "fan_liao_yao": lambda r, f: fan_liao_yao(r, f, dropna=True),
    "pesaran_cd": lambda r, f: pesaran_cd(r, f, dropna=True),
    "bayes_alpha_test": lambda r, f: bayes_alpha_test(r, f, dropna=True),
    "bryzgalova_huang_julliard": lambda r, f: bryzgalova_huang_julliard(r, f, draws=200, dropna=True, rng=0),
    "step_down": lambda r, f: step_down(r, f, dropna=True),
    "huberman_kandel": lambda r, f: huberman_kandel(r, f, dropna=True),
    "kempf_memmel": lambda r, f: kempf_memmel(r, f, dropna=True),
    "beta_test": lambda r, f: beta_test(r, f, dropna=True),
    "rank_test": lambda r, f: rank_test(r, f, dropna=True),
    "premia_test": lambda r, f: premia_test(r, f, np.zeros(f.shape[1]), dropna=True),
    "fama_macbeth": lambda r, f: fama_macbeth(r, f, dropna=True),
    "four_split": lambda r, f: four_split(r, f, dropna=True),
    "rsquared_value_test": lambda r, f: rsquared_value_test(r, f, dropna=True),
    "traded_premia_test": lambda r, f: traded_premia_test(r, f, dropna=True),
    "residual_factor_check": lambda r, f: residual_factor_check(r, f, dropna=True),
    "giglio_xiu": lambda r, f: giglio_xiu(r, f, dropna=True),
    "supervised_pca": lambda r, f: supervised_pca(r, f, dropna=True),
    "omitted_factor_check": lambda r, f: omitted_factor_check(r, f, dropna=True),
    "sdf_gmm": lambda r, f: sdf_gmm(r, f, dropna=True),
    "hj_distance": lambda r, f: hj_distance(r + 1, f, dropna=True),
    "hj_factor_selection": lambda r, f: hj_factor_selection(r + 1, f, dropna=True),
}


@dataclass(frozen=True, eq=False)
class DataCheckResult(Result):
    """What ``check_data`` found.

    ``issues`` lists the problems in words and is empty when there are none (``ok`` is then true).
    ``refused`` maps the name of each function that cannot run on these data, with its default
    options, to its reason, such as too few periods for the number of test assets.

    ``nobs`` counts the periods in both panels and ``n_complete`` those without a missing value, the
    ones ``dropna=True`` would keep. ``start`` and ``end`` are the first and last date (``None`` for
    data without dates). The arrays have one entry per column, the test assets and then the factors,
    in the order of ``names``: ``missing`` values, ``missing_alone`` (the periods in which no other
    column is missing, so the periods to be gained by leaving the column out), ``means`` and
    ``volatilities`` (standard deviations) of the values present.
    """

    nobs: int
    n_complete: int
    n_assets: int
    n_factors: int
    start: str | None
    end: str | None
    names: list[str]
    missing: Array
    missing_alone: Array
    means: Array
    volatilities: Array
    issues: tuple[str, ...]
    refused: dict[str, str]

    @property
    def ok(self) -> bool:
        """Whether no problem was found."""
        return not self.issues

    def to_frame(self) -> Any:
        """One row per column of the data as a pandas DataFrame (needs pandas)."""
        return pandas_module().DataFrame(
            {
                "panel": ["test_assets"] * self.n_assets + ["factors"] * self.n_factors,
                "means": self.means,
                "volatilities": self.volatilities,
                "missing": self.missing,
                "missing_alone": self.missing_alone,
            },
            index=self.names,
        )

    def summary(self) -> str:
        """The size of the sample, the issues and the functions that cannot run, as text."""
        dates = f", {self.start} to {self.end}" if self.start else ""
        lines = [
            f"{self.n_assets} test asset{'s' * (self.n_assets != 1)}, {self.n_factors} "
            f"factor{'s' * (self.n_factors != 1)}, {self.nobs} periods{dates}; "
            f"{self.n_complete} without missing values",
            "Issues:" if self.issues else "No issues found.",
            *(f"- {issue}" for issue in self.issues),
        ]
        if self.refused:
            lines.append("Functions that cannot run on these data:")
            reasons = dict.fromkeys(self.refused.values())
            lines += [
                f"- {', '.join(n for n, why in self.refused.items() if why == reason)}: {reason}"
                for reason in reasons
            ]
        return "\n".join(lines)


def _unit_issues(x: Array, name: str, source: Any) -> list[str]:
    """Columns that look like something other than returns in decimals (``column_kinds``)."""
    kinds = column_kinds(x)
    coded, dates, prices, gross, percent = (
        kinds[k] for k in ("coded", "dates", "prices", "gross", "percent")
    )
    prices = sorted(prices + kinds["levels"])
    rows = kinds["rows"]
    out = []
    for cols, what in [
        (
            coded,
            "data with codes for missing returns, such as -99.99, -999 or -99 or a hundredth; make them NaN",
        ),
        (dates, "dates, not returns; leave them out or put them in the index"),
        (rows, "row numbers (whole numbers in equal steps), not returns; leave them out"),
        (prices, "prices, index levels or cumulative returns, not returns; use their changes"),
        (gross, "gross returns (around 1); only hj_distance and its relatives take those, as test assets"),
        (percent, "percent, not decimals (median absolute value above 0.2); divide returns by 100"),
    ]:
        if cols:
            label = (
                "every column looks"
                if len(cols) == x.shape[1]
                else (
                    f"column{'s' * (len(cols) > 1)} {_listed(_columns(source, x.shape[1], cols))} "
                    f"look{'s' * (len(cols) == 1)}"
                )
            )
            out.append(f"{name}: {label} like {what}")
    # in percent a stock can lose 99%, so that value is refused in decimals only
    odd = np.isin(x, (-99.9, -99.0, -88.0, -77.0, -66.0, 9999.0, 99999.0)).any(axis=0)
    seen = kinds["coded"] + kinds["dates"] + kinds["rows"]
    if cols := [int(j) for j in np.flatnonzero(odd) if j not in seen]:
        out.append(
            f"{name}: column{'s' * (len(cols) > 1)} {_listed(_columns(source, x.shape[1], cols))} "
            f"{'have' if len(cols) > 1 else 'has'} a value such as -99, a code for missing data in many files"
        )
    return out


def _date_issues(index: Any) -> list[str]:
    """Dates out of order, repeated or with gaps in a DatetimeIndex."""
    out = []
    if not index.is_monotonic_increasing:
        out.append("the dates are not in order, which Newey-West lags and block bootstraps need; sort them")
    if index.has_duplicates:
        out.append(f"date {_day(index[index.duplicated()][0])} appears more than once")
    days = np.diff(index.unique().sort_values().to_numpy()) / np.timedelta64(1, "D")
    if len(days) > 1:
        gaps = np.flatnonzero((days > 1.5 * np.median(days)) & (days > 10))
        if len(gaps):
            first = _day(index.unique().sort_values()[gaps[0]])
            out.append(f"{len(gaps)} gap{'s' * (len(gaps) > 1)} in the dates, the first after {first}")
    return out


def check_data(test_assets: ArrayLike, factors: ArrayLike) -> DataCheckResult:
    """Look for common problems in the data before any test is run.

    The check covers dates that differ, repeat or have gaps, missing values and what they would
    cost with ``dropna=True``, returns that look like percent or gross returns, constant or
    collinear columns, and the functions that cannot run, for example because there are too few
    periods for the number of test assets. The functions are tried on the data, so their own checks
    decide, but their results are not shown. Nothing is changed, and no problem in panels that can be
    paired raises an error or a warning: read ``issues`` and ``refused``, or print the result.

    Panels with dates (see ``align``) are matched by date first, and a difference between their
    dates is an issue. Panels that cannot be paired, with no common date, with a date that repeats in one
    of them only or with different numbers of rows and no dates, raise an error.

    An issue is something to look at, not always a mistake: a macroeconomic factor, for example,
    need not be a return in decimals.
    """
    r_in: Any = test_assets
    f_in: Any = factors
    refuse_lazy(r_in, "test_assets")
    refuse_lazy(f_in, "factors")
    issues: list[str] = []
    start = end = None
    if _has_dates(r_in) and _has_dates(f_in):
        pd = pandas_module("check_data with dated panels")
        names = ("test_assets", "factors")
        dated = _all_by_date(pd, (r_in, f_in), names)
        if dated[0].index.equals(dated[1].index):
            issues += _date_issues(dated[0].index)
            r_in, f_in = (x.sort_index(kind="stable") for x in dated)
        else:
            r_in, f_in = match_dates(pd, dated, names)
            lost = [len(x) - len(r_in) for x in dated]
            how = "differ" if any(lost) else "are in another order"
            issues.append(
                f"the dates {how} ({lost[0]} of {len(dated[0])} in test_assets and {lost[1]} of "
                f"{len(dated[1])} in factors are not in both); call align(test_assets, factors) first"
            )
            index = r_in.index
            issues += _date_issues(index.to_timestamp() if hasattr(index, "to_timestamp") else index)
        start, end = _day(min(r_in.index)), _day(max(r_in.index))
        r_in, f_in = (x.reset_index(drop=True) for x in (r_in, f_in))  # repeated dates are an issue, no error
    r, f = same_periods(r_in, f_in, "test_assets", "factors")
    (t, n), k = r.shape, f.shape[1]
    # Frames keep their column names for the messages; anything else is tried as an array.
    r_in, f_in = (x.to_frame() if hasattr(x, "to_frame") else x for x in (r_in, f_in))
    r_in, f_in = (x if hasattr(x, "columns") else a for x, a in ((r_in, r), (f_in, f)))

    x = np.hstack([r, f])
    bad = ~np.isfinite(x)
    missing = bad.sum(axis=0)
    alone = (bad & (bad.sum(axis=1) == 1)[:, None]).sum(axis=0)
    complete = ~bad.any(axis=1)
    kept = int(complete.sum())
    if kept < t:
        text = f"missing values: dropna=True would keep {kept} of {t} periods"
        worst = int(np.argmax(alone))
        if alone[worst] > 1:
            panel, source, j = ("test_assets", r_in, worst) if worst < n else ("factors", f_in, worst - n)
            label = _columns(source, n if worst < n else k, [j])[0]
            text += f"; {kept + int(alone[worst])} without {panel} column {label}"
        issues.append(text)
    if kept < 2:
        issues.append(f"no test can run on {kept} complete period{'s' * (kept != 1)}")
    issues += _unit_issues(r, "test_assets", r_in) + _unit_issues(f, "factors", f_in)

    refused: dict[str, str] = {}
    if kept > 1:
        rc, fc = r[complete], f[complete]
        checks: list[Callable[[], None]] = [lambda: check_regressors(fc, "factors", f_in)]
        if kept > k + 2:  # otherwise the factors fit any series exactly
            joint = kept > n + k + 1
            checks.append(lambda: check_assets(fc, rc, "test_assets", "factors", r_in, joint=joint))
        for check in checks:
            try:
                check()
            except ValueError as exc:
                issues.append(str(exc))
        for name, function in _FUNCTIONS.items():
            try:
                function(r_in, f_in)
            except ValueError as exc:
                refused[name] = str(exc)
    values = [x[~bad[:, j], j] for j in range(n + k)]
    return DataCheckResult(
        nobs=t,
        n_complete=kept,
        n_assets=n,
        n_factors=k,
        start=start,
        end=end,
        names=[*column_names(r_in, n, "asset"), *column_names(f_in, k, "factor")],
        missing=missing,
        missing_alone=alone,
        means=np.array([v.mean() if len(v) else np.nan for v in values]),
        volatilities=np.array([v.std(ddof=1) if len(v) > 1 else np.nan for v in values]),
        issues=tuple(issues),
        refused=refused,
    )
