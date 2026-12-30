"""Dates: which values are dates, and how to read them."""

from __future__ import annotations

import re
import warnings
from typing import Any

DATE_RANGES = ((1800, 2200), (180001, 220012), (18000101, 22001231))

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"


def date_shape(field: str) -> str:
    """How a date is written: a for a word, y for a year, 0 for other digits; only digits by their number."""
    if field.isdigit():
        return f"{len(field)} digits"
    words = re.sub(r"[^\W\d_]+\.?", "a", field)
    return re.sub(r"\d+", "0", re.sub(r"\d{4,}", "y", words))


def parse_dates(pd: Any, index: Any, path: str, where: str = "first column") -> Any:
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
    shapes = text.map(date_shape)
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
            "write them as YYYYMM, YYYY-MM-DD or similar, with four-digit years and, if any, one UTC offset"
        ) from None
    if ambiguous:
        raise ValueError(
            f"{path}: the dates in the {where} (first value {text[0]!r}) read differently day-first and "
            "month-first; write them as YYYY-MM-DD or YYYYMM"
        )
    return dates


def has_dates(x: Any) -> bool:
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
    return len(date_columns(x)) > 0


def date_columns(x: Any) -> list[str]:
    schema: Any = getattr(x, "schema", None)
    if not hasattr(schema, "items"):
        return []
    return [str(n) for n, t in schema.items() if str(t).startswith("Date")]  # Date or Datetime


def written_date_columns(x: Any) -> list[str]:
    """The columns of a Polars frame that hold dates as text with a year, such as 2000-01, or as numbers
    such as 200001 or 20000131. The numbers 1990 to 2020 are left out: they can as well be a count or an
    index level."""
    schema: Any = getattr(x, "schema", None)
    if not hasattr(schema, "items"):
        return []
    out = []
    for name, kind in schema.items():
        column = x[name].drop_nulls()
        if len(column) == 0:
            continue
        if str(kind) in ("String", "Utf8"):  # Utf8 before Polars 1.0
            dates = column.str.contains(r"\d{4}").all()
        else:
            dates = str(kind).startswith(("Int", "UInt", "Float")) and any(
                a <= column.min() and column.max() <= b for a, b in DATE_RANGES[1:]
            )
        if dates:
            out.append(str(name))
    return out


def polars_values(column: Any) -> Any:
    """A Polars column as a numpy array; times with a zone as local times, not in UTC."""
    if getattr(column.dtype, "time_zone", None):
        column = column.dt.replace_time_zone(None)
    return column.to_numpy()


def day_label(date: Any) -> str:
    return str(date).split()[0]
