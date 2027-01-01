"""Return panels before a test: reading CSV files, matching dates, and checking the data."""

from __future__ import annotations

import codecs
import csv
import io
import itertools
import os
import re
import zipfile
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ._base import check_flag, pandas_module
from ._dates import (
    _MONTH,
    date_columns,
    date_shape,
    day_label,
    parse_dates,
    polars_values,
    written_date_columns,
)
from ._inputs import MISSING_CODES, refuse_lazy

if TYPE_CHECKING:
    from pandas import DataFrame

__all__ = ["align", "read_returns"]

_NAMES = (  # the words of dates
    *("january", "february", "march", "april", "may", "june", "july", "august", "september", "october"),
    *("november", "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"),
    *("quarter", "am", "pm", "utc", "gmt", "z"),
)
# A field that is a date: 200001, 2000-01-31, 1/31/2000 00:00:00, Jan 2000, 31-Jan-2000 or 2000Q1
_DATE_FIELD = re.compile(
    rf"\d[\d/.:TZ+ -]*|(?:\d{{1,2}}[ -]?)?{_MONTH}[ .-]*(?:\d{{1,2}},? )?\d{{2,4}}|\d{{4}}[ -]?Q[1-4]", re.I
)


_NUMBER = re.compile(r"[+-]?[\d.,]*\d(?:e[+-]?\d+)?", re.I)
_MISSING = ("na", "nan", ".", "-")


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
    alike = re.search(r"\d", field) and date_shape(field) == date_shape(like)
    return _is_date(field) or bool(alike and _date_words(field) >= _date_words(like))


def _cut_short(field: str, like: str) -> bool:
    """Whether a field could be the start of a date written like the one above it."""
    start, full = (date_shape(x).replace("y", "0") for x in (field, like))  # a year can be cut too
    return _date_words(field) and full.startswith(start)


def _separator(lines: list[str]) -> str:
    """The separator that cuts the most lines into a date and more, or else the most lines in a row into the
    same number of fields. A comma can also be a decimal mark or stand in a note."""

    def rows(sep: str) -> tuple[int, int]:
        cut = []
        for line in filter(str.strip, lines[:1000]):
            try:
                cut.append(_first_field(line, sep))
            except ValueError:  # too long for one field, as a wide table is with the wrong separator
                cut.append(("", 1))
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
        numbers = re.search(rf"(?:^|{sep})[^\S{sep}]*\"?-?\d*[{mark}]\d", line)  # a row without its date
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
            dates = (x for x, _ in rest if _is_date(x) and date_shape(x) == date_shape(last))
            return block, next(dates, "")
        block, width = ([line], n) if n >= 2 else ([], 0)
    return (block if len(block) > 1 else []), ""


def _first_field(line: str, sep: str) -> tuple[str, int]:
    """The first field of a line and the number of its fields (a quoted one may hold the separator). A
    note that a spreadsheet padded with empty cells has one."""
    try:
        fields = [x.strip() for x in next(csv.reader([line], delimiter=sep))] or [""]  # a lone quote
    except csv.Error as exc:
        raise ValueError(f"cannot read the line that starts with {line[:60]!r}: {exc}") from None
    return fields[0], len(fields) if any(fields[1:]) or _is_date(fields[0]) else 1


def _later(pd: Any, field: str, end: Any) -> bool:
    """Whether a date as written is after ``end`` (False if it can be read in two ways)."""
    try:
        return bool(parse_dates(pd, [field], "").tz_localize(None)[0] > end)
    except ValueError:
        return False


def _second_header(frame: Any, text: list[str]) -> int | None:
    """The first row that holds names, not a date and numbers, and has a row with a date below it."""
    dated = [i for i, x in enumerate(frame.index) if isinstance(x, str) and _is_date(x)]
    for i, first in enumerate(frame.index[: max(dated, default=0)]):
        if isinstance(first, str):
            if not re.search(r"\d", first) and not _date_words(first):
                return i
        elif len(text) == frame.shape[1]:  # without a name for the dates, as in French's files
            cells = [str(x) for x in frame.iloc[i]]
            if all(re.search(r"[^\W\d_]", x) and x != "nan" and not _NUMBER.fullmatch(x) for x in cells):
                return i
    return None


def read_table(pd: Any, path: str) -> tuple[Any, int]:
    """The first table of a CSV file as numbers indexed by date, and how many missing codes it held.

    The separator may be a comma, or a semicolon or a tab (the decimal mark is then a comma if any
    number has one, as in European spreadsheet exports).
    """
    if path.startswith(("http://", "https://")):
        raise ValueError(f"{path} is a web address; download the file first")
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
    if zipfile.is_zipfile(path) and not path.lower().endswith((".xlsx", ".xlsm")):
        raise ValueError(f"{path} is a zip file: unzip it and give the CSV file inside")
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
        raise ValueError(
            f"{path}: no table found (a header line, then one line per date, with commas, semicolons or tabs "
            "between the fields)"
        )
    head = [x.strip() for x in next(csv.reader([table[0]], delimiter=sep, skipinitialspace=True))]
    numbers = all(re.fullmatch(r"-?\d*[.,]\d+", x) for x in head[1:])
    if _dated(head[0], _first_field(table[1], sep)[0] if numbers else ""):
        raise ValueError(f"{path}: the first line starts with a date, not column names; add a header line")
    for name, count in Counter(filter(None, head[1:])).items():
        if count > 1:  # pandas would call the second one name.1
            raise ValueError(f"{path}: two columns are named {name!r}; give each its own name")
    decimal = "," if sep != "," and re.search(r"\d,\d", "\n".join(table[1:])) else "."
    try:
        frame = pd.read_csv(
            io.StringIO("\n".join(table)),
            sep=sep,
            decimal=decimal,
            converters={0: str},  # the dates as written
            skipinitialspace=True,
            na_values=["", "NA", "NaN", "nan", ".", "-"],
        )
        rows = len(frame)
    except IndexError:  # pandas 1.5
        rows = 0
    if rows != len(table) - 1:  # a quote that is not closed takes in the rows after it
        raise ValueError(f"{path}: {len(table) - 1} rows were read as {rows}; is a quote not closed?")
    dates = pd.Index(frame.iloc[:, 0], name=head[0] or "date").str.strip()
    frame = frame.iloc[:, 1:].set_axis(dates.where(~dates.str.lower().isin(["", *_MISSING])), axis=0)
    unnamed = [c for c in frame.columns if str(c).startswith("Unnamed: ") and frame[c].isna().all()]
    frame = frame.drop(columns=unnamed)  # from a separator at the end of every line
    frame.columns = [str(c).strip() for c in frame.columns]
    text = [c for c in frame.columns if frame[c].dtype.kind not in "iuf"]
    names = _second_header(frame, text)
    if names is not None:
        raise ValueError(
            f"{path}: the line {table[names + 1].strip()[:60]!r} looks like a second header, or the start of "
            "a second table; give one table per file, with one header line"
        )
    if text:
        cells = frame[text[0]].dropna().astype(str)
        number = rf"[-+]?\d*(?:[{decimal}]\d*)?(?:[eE][-+]?\d+)?"
        wrong = cells[~cells.str.strip().str.fullmatch(number)]
        cell = ""
        if len(wrong):
            row = (
                f"in the row for {wrong.index[0]}"
                if isinstance(wrong.index[0], str)
                else "in a row without a date"
            )
            shown = wrong.iloc[0] if len(wrong.iloc[0]) <= 60 else wrong.iloc[0][:60] + "..."
            cell = f" (such as {shown!r} {row}{', with a comma as the decimal mark' * (decimal == ',')})"
        raise ValueError(
            f"{path}: column(s) {', '.join(map(repr, text))} are not numbers{cell}; the first column "
            "must hold the dates and every other column one return series"
            + "; delete the % signs and give the returns as percent (percent=True, or --percent)"
            * all(frame[c].dropna().astype(str).str.fullmatch(r"\s*[-+]?[\d.]+\s*%\s*").all() for c in text)
        )
    split = [c for c in frame.columns[:1] if c.lower() in ("month", "quarter", "mo", "mon", "qtr")]
    if split and frame.index.has_duplicates:  # as in the q-factor files: 1967, 1
        raise ValueError(
            f"{path}: the dates are split between the first column and {split[0]!r}; join them in one "
            "column, such as 196701"
        )
    frame.index = parse_dates(pd, frame.index, path).tz_localize(None)
    if later and _later(pd, later, frame.index.max()):
        raise ValueError(
            f"{path}: a second table goes on from {later}, after the end of the first; remove the lines "
            "between them"
        )
    again = frame.index[frame.index.duplicated() & frame.index.notna()]
    if len(again):
        raise ValueError(
            f"{path}: the date {day_label(again[0])} appears more than once; give one row per date and one "
            "column per return series"
        )
    codes = frame.isin(MISSING_CODES)
    return frame.mask(codes), int(codes.to_numpy().sum())


def read_returns(path: str | os.PathLike[str], *, percent: bool = False) -> DataFrame:
    """Read a CSV file of returns into a pandas DataFrame indexed by date (needs pandas).

    The first column holds the dates and every other column one return series. The file may be one
    of Kenneth French's as downloaded, or a spreadsheet export: notes above the table and further
    tables below it (such as his annual returns) are skipped, the separator may be a comma, a
    semicolon or a tab, decimal commas are understood, and dates may be written YYYYMM, YYYYMMDD,
    YYYY or in any form pandas reads. His codes for a missing return, -99.99 and -999, become NaN. A
    file with a broken row, a date twice, or dates written in several ways is refused; a row without a date
    and without any value counts as blank. The rows are returned in order of time.

    With ``percent`` the numbers are divided by 100, so that 1.5 becomes 0.015: aptests takes
    returns in decimals, and French's files are in percent.

    ```pycon
    >>> from pathlib import Path
    >>> import aptests as apt
    >>> text = "date,small,big\\n202001,1.5,0.4\\n202002,-99.99,-0.2\\n202003,-2.0,0.1\\n"
    >>> _ = Path("returns.csv").write_text(text)
    >>> print(apt.read_returns("returns.csv", percent=True))  # -99.99 is French's code for missing
                small    big
    date
    2020-01-01  0.015  0.004
    2020-02-01    NaN -0.002
    2020-03-01 -0.020  0.001
    ```
    """
    check_flag(percent, "percent")
    frame, _ = read_table(pandas_module("read_returns"), os.fspath(path))
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index(kind="stable")
    return frame / 100 if percent else frame


def _by_date(pd: Any, x: Any, name: str) -> Any:
    """``x`` as a pandas object with a DatetimeIndex."""
    refuse_lazy(x, name)
    if not hasattr(x, "iloc"):
        typed = date_columns(x)
        dates = typed or written_date_columns(x)
        if len(dates) != 1:
            found = f"{len(dates)} date columns" if dates else "no dates"
            raise TypeError(
                f"{name} has {found}; give a pandas object with the dates in its index, or a Polars "
                "frame with one column of dates (type Date or Datetime, or as 202001 or 2020-01)"
            )
        out = pd.DataFrame({c: x[c].to_numpy() for c in x.columns if c != dates[0]})
        column = x[dates[0]]
        if typed:
            index = pd.DatetimeIndex(polars_values(column))
        else:
            index = parse_dates(pd, column.to_numpy(), name, f"column {dates[0]!r}")
    else:
        out, index = x.copy(), x.index
        if isinstance(index, pd.PeriodIndex):
            index = index.to_timestamp(how="end")
        elif isinstance(index, pd.MultiIndex):
            raise TypeError(f"{name} has a MultiIndex; give one row per date and one column per series")
        elif isinstance(index, pd.RangeIndex):
            raise TypeError(
                f"{name} has row numbers in its index; put the dates there (set_index), years as text"
            )
        elif not isinstance(index, pd.DatetimeIndex):
            index = parse_dates(pd, index, name, "index")
    if len(index) == 0:
        raise ValueError(f"{name} is empty")
    if index.hasnans:
        raise ValueError(f"{name}: the date is missing in row {int(index.isna().argmax())}")
    out.index = index.tz_localize(None)
    return out


def all_by_date(pd: Any, panels: Sequence[Any], names: Sequence[str]) -> list[Any]:
    """``_by_date`` of each panel. Dates in different time zones are refused, and so are times in a zone
    beside dates without one: the same period can have another day in each."""
    out = [_by_date(pd, p, n) for p, n in zip(panels, names, strict=True)]
    zoned, plain = [], []
    for panel, days, name in zip(panels, [p.index for p in out], names, strict=True):
        typed = [panel[c].dtype for c in date_columns(panel)]
        dates = panel.index if hasattr(panel, "iloc") else next(iter(typed), None)  # others have no zone
        zone = getattr(dates, "tz", None) or getattr(dates, "time_zone", None)
        if zone is None:
            plain.append(name)
        else:
            zoned.append((days, zone, name))
    for d2, z2, n2 in zoned:
        d1, z1, n1 = zoned[0]
        if not (_same_clock(d1, z1, z2) and _same_clock(d2, z2, z1)):
            raise ValueError(
                f"the dates of {n1} are in the time zone {z1} and those of {n2} in {z2}, where the same "
                "period can fall on another day; convert them to one zone (tz_convert) or drop it "
                "(tz_localize(None))"
            )
        if plain and (d2 != d2.normalize()).any():
            raise ValueError(
                f"the dates of {n2} hold times in the time zone {z2} and those of {plain[0]} have no "
                "zone, so the same period can fall on another day; convert them to the zone in which their "
                "days are right (tz_convert), then drop it (tz_localize(None))"
            )
    return out


def _same_clock(local: Any, zone: Any, other: Any) -> bool:
    """Whether the ``local`` times of ``zone`` are the same in ``other``, as for UTC and Etc/UTC."""
    if str(zone) == str(other):
        return True
    times = local.tz_localize(zone, ambiguous=np.zeros(len(local), dtype=bool))
    return bool(times.tz_convert(other).tz_localize(None).equals(local))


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
            what = f"date {day_label(dup[0])}" if same.sum() > 1 else f"the month of {day_label(dup[0])}"
            raise ValueError(f"{name}: {what} appears more than once")
        out.append(panel.sort_index())
    dates = out[0].index
    for panel in out[1:]:
        dates = dates.intersection(panel.index)
    if len(dates) == 0:
        spans = [
            f"{n} runs {day_label(p.index[0])} to {day_label(p.index[-1])}"
            for p, n in zip(out, names, strict=True)
        ]
        raise ValueError(f"the panels share no dates: {', '.join(spans)}")
    return [p.loc[dates] for p in out]


def align(*panels: Any) -> tuple[Any, ...]:
    """Match the rows of two or more return panels by date, keeping the dates that all of them have.

    Every other function pairs row t of one panel with row t of the next, so panels from different
    sources go through ``align`` first:

    ``portfolios, factors = align(portfolios, factors)``

    Each panel is a pandas DataFrame or Series with the dates in its index, or a Polars frame with
    one date column, which can hold numbers such as 202001 or text such as 2020-01. Annual data (at
    most one row per year in every panel) are matched by year and quarterly and monthly data (at most one
    row in each) by quarter or month, so dates at the start and at the end of a period match; other data are
    matched by day.

    Returns the panels in the order given as pandas objects (needs pandas) with the same index,
    sorted by date: a PeriodIndex of the years, quarters or months, or the days. Values are not changed
    and missing ones are kept. Repeated dates, panels without a common date, in different time zones or of
    different frequencies are refused. Dates that a panel lacks are left out without a message: compare the
    lengths, or see the gaps in ``check_data``.

    ```pycon
    >>> import pandas as pd
    >>> import aptests as apt
    >>> portfolios = pd.DataFrame({"small": [0.02, 0.01, -0.03]}, index=["2020-01", "2020-02", "2020-03"])
    >>> factors = pd.DataFrame({"market": [0.01, -0.02, 0.03]}, index=["2020-02", "2020-03", "2020-04"])
    >>> portfolios, factors = apt.align(portfolios, factors)
    >>> print(portfolios.join(factors))
             small  market
    2020-02   0.01    0.01
    2020-03  -0.03   -0.02
    ```
    """
    if len(panels) < 2:
        raise ValueError("align needs at least two panels, as separate arguments: align(portfolios, factors)")
    pd = pandas_module("align")
    names = [f"panel {i + 1}" for i in range(len(panels))]
    return tuple(match_dates(pd, all_by_date(pd, panels, names), names))
