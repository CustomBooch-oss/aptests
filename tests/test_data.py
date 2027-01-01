from __future__ import annotations

import re
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

import aptests as apt
import aptests._base as base
import aptests._dates as _dates
import aptests._inputs as _inputs
from aptests.cli import main

MONTHS = pd.date_range("2000-01-31", periods=240, freq=pd.offsets.MonthEnd())


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean monthly excess returns of 6 test assets and 3 factors, dated at month ends."""
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 3))
    r = f @ rng.uniform(0.5, 1.5, (3, 6)) + 0.02 * rng.standard_normal((240, 6))
    return pd.DataFrame(r, MONTHS, list("ABCDEF")), pd.DataFrame(f, MONTHS, ["Mkt", "SMB", "HML"])


def _month_start(x: pd.DataFrame) -> pd.DataFrame:
    return x.set_axis(x.index.to_period("M").to_timestamp())


def test_align_matches_month_ends_with_month_starts_and_sorts_the_dates() -> None:
    r, f = _frames()
    a, b = apt.align(r.iloc[3:], _month_start(f).iloc[:-5].iloc[::-1])
    assert a.index.equals(b.index) and a.index.is_monotonic_increasing and len(a) == 232
    np.testing.assert_array_equal(a, r.iloc[3:-5])
    np.testing.assert_array_equal(b, f.iloc[3:-5])
    assert apt.grs(a, b) == apt.grs(r.to_numpy()[3:-5], f.to_numpy()[3:-5])


@pytest.mark.parametrize(
    "convert",
    [
        lambda x: pl.from_pandas(x.reset_index(names="date")),
        lambda x: pl.from_pandas(x.assign(month=[int(d.strftime("%Y%m")) for d in x.index])),
        lambda x: pl.from_pandas(x.assign(day=[int(d.strftime("%Y%m%d")) for d in x.index])),
        lambda x: pl.from_pandas(x.assign(month=[float(d.strftime("%Y%m")) for d in x.index])),
        lambda x: pl.from_pandas(x.assign(text=x.index.strftime("%Y-%m").astype(object))),
        lambda x: x.set_axis(x.index.to_period("M")),
        lambda x: x.set_axis(x.index.tz_localize("UTC")),
        lambda x: x.set_axis([int(d.strftime("%Y%m")) for d in x.index]),
        lambda x: x.set_axis([d.date() for d in x.index]),
        lambda x: x.set_axis(x.index.strftime("%Y-%m-%d")),
    ],
)
def test_align_reads_dates_however_the_panel_holds_them(convert) -> None:
    r, f = _frames()
    a, b = apt.align(convert(r), f.iloc[10:])
    assert list(a.columns) == list("ABCDEF")
    np.testing.assert_array_equal(a, r.iloc[10:])
    np.testing.assert_array_equal(b, f.iloc[10:])


def test_align_takes_several_panels_series_and_missing_values_and_leaves_the_input_alone() -> None:
    r, f = _frames()
    r.iloc[7, 2] = np.nan
    before = r.copy()
    rf = _month_start(f)["Mkt"].iloc[:100]
    a, b, c = apt.align(r, f, rf)
    assert isinstance(c, pd.Series) and c.name == "Mkt" and len(a) == len(b) == len(c) == 100
    assert np.isnan(a.iloc[7, 2])
    pd.testing.assert_frame_equal(r, before)


def test_align_matches_daily_data_by_day() -> None:
    days = pd.bdate_range("2020-01-01", periods=300)
    x = pd.DataFrame(np.arange(300.0), index=days)
    a, b = apt.align(x.iloc[5:], x.iloc[:200].set_axis(days[:200] + pd.Timedelta(hours=16)))
    assert len(a) == 195 and a.index[0] == days[5]
    np.testing.assert_array_equal(a, b)


def test_align_explains_panels_it_cannot_match() -> None:
    r, f = _frames()
    polars = pl.from_pandas(r)
    cases = [
        ((r,), ValueError, "at least two"),
        ((r.to_numpy(), f), TypeError, "panel 1 has no dates"),
        ((r, f.reset_index(drop=True)), TypeError, "panel 2 has row numbers"),
        ((r, pl.from_pandas(f.assign(a=MONTHS, b=MONTHS))), TypeError, "panel 2 has 2 date columns"),
        ((pl.from_pandas(r.assign(year=2000, row=range(240))), f), TypeError, "panel 1 has no dates"),
        (
            (polars.with_columns(a=pl.lit(200001), b=pl.lit("2000-01")), f),
            TypeError,
            "panel 1 has 2 date columns",
        ),
        ((polars.with_columns(name=pl.lit("value")), f), TypeError, "panel 1 has no dates"),
        ((polars.with_columns(name=pl.lit("fund 2000")), f), ValueError, "dates in the column 'name'"),
        ((pl.from_pandas(r.assign(n=200050 + np.arange(240))), f), ValueError, "dates in the column 'n'"),
        ((r.reset_index(drop=True).iloc[[1, 5, 8]], f), ValueError, "cannot read the dates in the index"),
        ((r.iloc[:5], f.iloc[9:]), ValueError, "share no dates: panel 1 runs 2000-01 to 2000-05"),
        ((r.iloc[::3], f), ValueError, "different frequencies"),
        ((pd.concat([r, r.iloc[[4]]]), f), ValueError, "panel 1: date 2000-05-31 appears more than once"),
        ((r.set_axis([pd.NaT, *MONTHS[1:]]), f), ValueError, "panel 1: the date is missing in row 0"),
    ]
    for panels, error, message in cases:
        with pytest.raises(error, match=message):
            apt.align(*panels)


def test_align_and_the_reader_explain_that_they_need_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> None:
        raise ImportError(name)

    monkeypatch.setattr(base.importlib, "import_module", missing)
    with pytest.raises(ImportError, match="align needs pandas: pip install pandas"):
        apt.align(1, 2)
    with pytest.raises(ImportError, match="read_returns needs pandas"):
        apt.read_returns("x.csv")
    r, f = _frames()
    assert apt.check_data(r.to_numpy(), f.to_numpy()).ok  # arrays need no pandas


FRENCH = """This file was created using the 202012 CRSP database.

,Mkt-RF,SMB
200001,  -4.74,   5.77
200002,   2.45, -99.99
200003,   5.20, -17.28

 Annual Factors: January-December
,Mkt-RF,SMB
2000, -17.60,  -4.60
2001, -15.20,  18.16
"""


def test_read_returns_reads_the_first_table_of_a_french_file(tmp_path: Path) -> None:
    path = tmp_path / "factors.csv"
    path.write_text(FRENCH, encoding="utf-8")
    raw, decimals = apt.read_returns(path), apt.read_returns(str(path), percent=True)
    assert list(raw.columns) == ["Mkt-RF", "SMB"] and isinstance(raw.index, pd.DatetimeIndex)
    np.testing.assert_array_equal(raw, [[-4.74, 5.77], [2.45, np.nan], [5.20, -17.28]])
    np.testing.assert_allclose(decimals, raw / 100)


def test_read_returns_says_to_unzip_a_zip_file(tmp_path: Path) -> None:
    path = tmp_path / "factors.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("factors.csv", FRENCH)
    with pytest.raises(ValueError, match="unzip it"):
        apt.read_returns(path)


def test_check_command_prints_the_result_and_signals_issues(tmp_path: Path, capsys) -> None:
    r, f = _frames()
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    r.to_csv(a)
    f.to_csv(b)
    assert main(["check", str(a), str(b)]) == 0
    assert "No issues found" in capsys.readouterr().out
    (100 * r).to_csv(a)
    assert main(["check", str(a), str(b)]) == 1
    assert "look like percent" in capsys.readouterr().out.replace("looks", "look")
    (100 * f).to_csv(b)
    assert main(["check", str(a), str(b), "--percent", "--factor-columns", "Mkt,HML"]) == 0


def test_errors_name_the_columns_of_the_panel_the_caller_gave() -> None:
    r, f = _frames()
    with pytest.raises(ValueError, match="factors column 'SMB' is constant"):
        apt.fama_macbeth(r, f.assign(SMB=1.0))
    with pytest.raises(ValueError, match="factors column 1 is constant"):
        apt.fama_macbeth(r.to_numpy(), f.assign(SMB=1.0).to_numpy())
    gaps = r.copy()
    gaps.iloc[3, 1] = gaps.iloc[4, 1] = gaps.iloc[5, 2] = np.nan
    with pytest.raises(ValueError, match=r"in columns 'B' \(2 of 240\) and 'C' \(1 of 240\)"):
        apt.grs(gaps, f)
    with pytest.raises(ValueError, match=r"columns involved: 'A' and 'X'"):
        apt.rank_test(r.assign(X=2 * r.A), f)
    with pytest.raises(ValueError, match=r"'c0' \(1 of 60\), .*'c4' \(1 of 60\) and 5 more"):
        apt.grs(
            pd.DataFrame(np.vstack([np.full(10, np.nan), np.ones((59, 10))])).add_prefix("c"), np.ones(60)
        )


def test_align_and_check_data_name_the_problem_with_panels_they_cannot_use() -> None:
    r, f = _frames()
    with pytest.raises(ValueError, match="panel 1 is empty"):
        apt.align(r.iloc[:0], f)
    with pytest.raises(TypeError, match="panel 2 has a MultiIndex"):
        apt.align(r, f.set_axis(pd.MultiIndex.from_arrays([f.index, range(len(f))])))
    assert "no test can run on 1 complete period" in apt.check_data(r.iloc[:1], f.iloc[:1]).issues
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flat = apt.check_data(0 * r, f)
    assert "constant" in flat.issues[0] and "sdf_gmm" in flat.refused


def test_read_returns_reads_dates_saved_as_floats_and_refuses_dates_that_could_be_day_first(
    tmp_path: Path,
) -> None:
    floats = tmp_path / "floats.csv"
    floats.write_text("date,a\n200001.0,1\n200002.0,2\n200003.0,3\n", encoding="utf-8")
    assert list(apt.read_returns(floats).index.month) == [1, 2, 3]
    european = tmp_path / "european.csv"
    european.write_text("date,a\n01.01.2000,1\n01.02.2000,2\n01.03.2000,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="read differently day-first and month-first"):
        apt.read_returns(european)
    late = tmp_path / "late.csv"  # a day above 12 settles it
    late.write_text("date,a\n31.01.2000,1\n29.02.2000,2\n31.03.2000,3\n", encoding="utf-8")
    assert list(apt.read_returns(late).index.month) == [1, 2, 3]


def test_read_returns_and_align_read_iso_daily_and_month_start_dates(tmp_path: Path) -> None:
    daily = pd.bdate_range("2000-01-03", periods=60)
    starts = pd.date_range("2000-01-01", periods=24, freq="MS")
    for index in (daily, starts):
        path = tmp_path / "iso.csv"
        pd.DataFrame({"a": np.linspace(-1, 1, len(index))}, index=index).to_csv(path)
        assert apt.read_returns(path).shape == (len(index), 1)
    starts = pd.DataFrame({"x": [0.1, 0.2, 0.3]}, index=["2000-01-01", "2000-02-01", "2000-03-01"])
    month_ends = pd.to_datetime(["2000-01-31", "2000-02-29", "2000-03-31"])
    ends = pd.DataFrame({"y": [0.1, 0.2, 0.3]}, index=month_ends)
    assert len(apt.align(starts, ends)[0]) == 3


def test_read_returns_reads_daily_dates_month_first_or_day_first_as_a_later_day_settles(
    tmp_path: Path,
) -> None:
    us = tmp_path / "us.csv"  # 01/13 can only be month-first
    us.write_text("date,a\n01/05/2000,1\n01/13/2000,2\n02/01/2000,3\n", encoding="utf-8")
    assert [(d.month, d.day) for d in apt.read_returns(us).index] == [(1, 5), (1, 13), (2, 1)]
    uk = tmp_path / "uk.csv"  # 13/02 can only be day-first
    uk.write_text("date,a\n01/02/2000,1\n13/02/2000,2\n01/03/2000,3\n", encoding="utf-8")
    assert [(d.month, d.day) for d in apt.read_returns(uk).index] == [(2, 1), (2, 13), (3, 1)]
    mixed = tmp_path / "mixed.csv"  # one row in another format does not switch the check off
    mixed.write_text("date,a\nJan 2000,1\n05/02/2000,2\n06/02/2000,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="written in several ways"):
        apt.read_returns(mixed)


def test_align_matches_years_dated_at_their_start_with_years_dated_at_their_end() -> None:
    years = pd.date_range("2000-01-01", periods=5, freq="YS")
    a = pd.DataFrame({"x": [0.1, 0.2, -0.1, 0.05, 0.0]}, index=years)
    b = pd.DataFrame({"m": [0.08, 0.1, -0.2, 0.1, 0.03]}, index=years + pd.offsets.YearEnd(0))
    x, m = apt.align(a, b)
    assert len(x) == 5 and x.index.equals(m.index)


@pytest.mark.parametrize("style", ["%b-%y", "%m/%d/%y"])
def test_two_digit_years_are_refused_not_put_in_the_wrong_century(tmp_path: Path, style: str) -> None:
    r, _ = _frames()
    path = tmp_path / "r.csv"
    r.set_axis(pd.date_range("1963-07-31", periods=240, freq=pd.offsets.MonthEnd()).strftime(style)).to_csv(
        path
    )
    with pytest.raises(ValueError, match="four-digit years"):
        apt.read_returns(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda line: line + ",note", "has 4 fields but the header has 3"),
        (lambda line: line.rsplit(",", 1)[0], "has 2 fields but the header has 3"),
        (lambda line: '"' + line.split(",")[0] + '",0.01', "has 2 fields but the header has 3"),
        (lambda line: "Jan 2005,0.01", "has 2 fields but the header has 3"),
        (lambda line: "# revised here\n" + line, "'# revised here' interrupts the table"),
        (lambda line: "# revised here\n# and there\n" + line, "'# revised here' interrupts the table"),
    ],
)
def test_a_broken_row_does_not_end_the_table(tmp_path: Path, change, message: str) -> None:
    r, _ = _frames()
    lines = r[["A", "B"]].to_csv().splitlines()
    lines[60] = change(lines[60])
    path = tmp_path / "r.csv"
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        apt.read_returns(path)


@pytest.mark.parametrize("zone", ["Asia/Tokyo", "Europe/London", "America/New_York"])
def test_polars_dates_with_a_time_zone_are_matched_by_local_time(zone: str) -> None:
    r, f = _frames()
    local = _month_start(r).tz_localize(zone)
    polars = pl.DataFrame({"date": local.index.tz_convert("UTC").tz_localize(None), "A": r["A"].to_numpy()})
    polars = polars.with_columns(pl.col("date").dt.replace_time_zone("UTC").dt.convert_time_zone(zone))
    a, b = apt.align(polars, f)
    assert len(a) == 240
    np.testing.assert_array_equal(a["A"], r["A"])
    np.testing.assert_array_equal(b, f)


def test_one_extra_row_in_a_month_is_refused_not_matched_by_day() -> None:
    r, f = _frames()
    trading = r.set_axis(pd.date_range("2000-01-31", periods=240, freq=pd.offsets.BusinessMonthEnd()))
    assert len(apt.align(trading, f)[0]) == 240
    extra = pd.concat([trading, trading.iloc[[50]].set_axis([pd.Timestamp("2004-03-15")])])
    with pytest.raises(ValueError, match=r"panel 1: the month of 2004-03-(15|31) appears more than once"):
        apt.align(extra, f)


def test_a_header_name_with_a_digit_a_windows_file_and_dots_for_missing_values_are_read(
    tmp_path: Path,
) -> None:
    path = tmp_path / "r.csv"
    path.write_bytes("date1,Société\n2000-01,0.01\n2000-02,.\n2000-03,-\n2000-04,0.02\n".encode("cp1252"))
    frame = apt.read_returns(path)
    assert list(frame.columns) == ["Société"] and frame["Société"].isna().tolist() == [
        False,
        True,
        True,
        False,
    ]


_STYLES = ["%d%b%Y", "%d-%b-%Y", "%d %b %Y", '"%b %d, %Y"', "%Y-%m-%dT%H:%M:%SZ", "%Y%m", "%B %Y"]


@pytest.mark.parametrize("style", _STYLES)
def test_dates_in_every_common_form_mark_a_missing_header_and_a_broken_row(
    tmp_path: Path, style: str
) -> None:
    r, _ = _frames()
    rows = [
        f"{d.strftime(style)},{a:.4f},{b:.4f}"
        for d, (a, b) in zip(MONTHS, r[["A", "B"]].to_numpy(), strict=True)
    ]
    path = tmp_path / "r.csv"

    def read(lines: list[str]) -> pd.DataFrame:
        path.write_text("\n".join(lines), encoding="utf-8")
        return apt.read_returns(path)

    assert len(read(["date,A,B", *rows])) == 240
    with pytest.raises(ValueError, match="first line starts with a date"):
        read(rows)
    with pytest.raises(ValueError, match="has 2 fields but the header has 3"):
        read(["date,A,B", *rows[:9], rows[9].rsplit(",", 1)[0], *rows[10:]])
    with pytest.raises(ValueError, match="interrupts the table"):
        read(["date,A,B", *rows[:9], "# a note", *rows[9:]])


def test_footnotes_and_annual_tables_after_the_monthly_one_are_left_out(tmp_path: Path) -> None:
    rows = [f"{2000 + m // 12}{m % 12 + 1:02d},0.0{m % 9 + 1},0.01" for m in range(60)]
    path = tmp_path / "r.csv"
    for tail in (
        ["Copyright 2025, Kenneth R. French"],
        ["CRSP 2024, own calculations"],
        ["", " Annual Factors: January-December", ",A,B", "2000,0.1,0.2", "2001,0.1,0.3"],
        ["Annual Factors", "2000,0.1,0.2", "2001,0.1,0.3"],  # without a header of its own
    ):
        path.write_text("\n".join(["Notes, with commas", "", ",A,B", *rows, *tail]), encoding="utf-8")
        assert len(apt.read_returns(path)) == 60


def test_align_matches_event_days_by_day_with_two_in_a_month() -> None:
    days = pd.to_datetime(
        ["2000-02-02", "2000-03-21", "2000-05-16", "2000-12-19", "2001-01-03", "2001-01-31"]
    )
    events = pd.DataFrame({"x": np.arange(6.0)}, index=days)
    assert len(apt.align(events, events * 2)[0]) == 6


def test_october_written_with_a_dot_is_not_read_as_january(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    path.write_text(
        "date,x\n" + "".join(f"2000.{m:02d},0.0{m % 9}\n" for m in range(1, 13)), encoding="utf-8"
    )
    assert apt.read_returns(path).index.month.tolist() == list(range(1, 13))
    path.write_text("date,x\n" + "".join(f"2000.{m},0.0{m % 9}\n" for m in range(1, 13)), encoding="utf-8")
    assert apt.read_returns(path).index.month.tolist() == list(range(1, 13))
    codes = pd.Index([2000 + m / 10 if m < 10 else 2000 + m / 100 for m in range(1, 13)])  # as numbers
    with pytest.raises(ValueError, match="can be January or October"):
        _dates.parse_dates(pd, codes, "r.csv")


def test_a_first_header_with_a_digit_beside_numeric_names_is_a_header(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    path.write_text("month1,0.1,0.9\n200001,0.01,0.02\n200002,0.03,0.01\n", encoding="utf-8")
    assert list(apt.read_returns(path).columns) == ["0.1", "0.9"]


@pytest.mark.parametrize("style", ["%a %d %b %Y", "%b-%d-%Y"])
def test_a_file_without_a_header_is_refused_in_unusual_date_styles_too(tmp_path: Path, style: str) -> None:
    path = tmp_path / "r.csv"
    path.write_text("\n".join(f"{d.strftime(style)},0.011,0.022" for d in MONTHS[:5]), encoding="utf-8")
    with pytest.raises(ValueError, match="first line starts with a date"):
        apt.read_returns(path)


def test_a_month_written_1_alone_is_refused_and_read_as_october_beside_two_digit_months() -> None:
    for dates in (["2000.1"], ["2000.1", "2001.1", "2002.1"]):
        with pytest.raises(ValueError, match="can be January or October"):
            _dates.parse_dates(pd, pd.Index(dates), "r.csv")
    for dates in (["2000.09", "2000.1"], ["2000.1", "2000.11"]):
        assert 10 in _dates.parse_dates(pd, pd.Index(dates), "r.csv").month


def test_january_beside_october_in_text_dates_is_read() -> None:
    text = [f"{2000 + m // 12}.{m % 12 + 1}" for m in range(24)]
    frame = pd.DataFrame({"x": np.arange(24.0)}, index=text)
    assert apt.align(frame, frame)[0].index.month.tolist() == [*range(1, 13)] * 2


UNUSUAL = ["%A, %B {d}, %Y", "%a {d} %b %Y", "%m/%d/%Y 12:00 AM", "%Y-%b-%d", "%Y %b", "{d}. %B %Y", "{q}Q%Y"]


def _unusual_lines(style: str, start: str = "1999-01-31") -> list[str]:
    dates = pd.date_range(start, periods=30, freq=pd.offsets.QuarterEnd() if "{q}" in style else MONTHS.freq)
    r = np.random.default_rng(3).normal(0.01, 0.04, (30, 2)).round(4)
    labels = [d.strftime(style.replace("{d}", str(d.day)).replace("{q}", str(d.quarter))) for d in dates]
    return ["Date,A,B"] + [f'"{d}",{a},{b}' for d, (a, b) in zip(labels, r, strict=True)]


@pytest.mark.parametrize("style", UNUSUAL)
@pytest.mark.parametrize("row", [1, 2, 15])
def test_a_broken_row_is_refused_in_unusual_date_styles_too(tmp_path: Path, style: str, row: int) -> None:
    lines = _unusual_lines(style)
    path = tmp_path / "r.csv"
    path.write_text("\n".join(lines))
    try:
        assert len(apt.read_returns(path)) == 30
    except ValueError as error:  # a form that pandas cannot read is refused as such
        assert "cannot read the dates" in str(error)
    lines[row] += ",0.01"
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="fields but the header has"):
        apt.read_returns(path)
    lines = _unusual_lines(style)
    path.write_text("\n".join([*lines[:15], "revised", *lines[15:]]))
    with pytest.raises(ValueError, match="'revised' interrupts the table"):
        apt.read_returns(path)


@pytest.mark.parametrize("style", ["%b %Y", "%d %b %Y", "%B %d, %Y"])
def test_dates_that_start_in_may_are_read(tmp_path: Path, style: str) -> None:
    path = tmp_path / "r.csv"
    path.write_text("\n".join(_unusual_lines(style, "1999-05-31")))
    assert (
        apt.read_returns(path).index.to_period("M").equals(pd.period_range("1999-05", periods=30, freq="M"))
    )


def test_notes_a_spreadsheet_padded_with_empty_cells_are_left_out(tmp_path: Path) -> None:
    r, _ = _frames()
    rows = r.to_csv(index_label="Date").splitlines()
    rows[3] = str(r.index[2].date()) + "," * 6  # a month without any return is no note
    path = tmp_path / "r.csv"
    notes = ["Monthly returns" + "," * 6, "," * 6, "In decimals" + "," * 6]
    path.write_text("\n".join([*notes, *rows, "," * 6, "Source: a database" + "," * 6]))
    assert (apt.read_returns(path).index == r.index).all()
    path.write_text("\n".join([*rows[:50], "A note" + "," * 6, "Another" + "," * 6, *rows[50:]]))
    with pytest.raises(ValueError, match="interrupts the table"):
        apt.read_returns(path)


def test_quarter_starts_are_matched_with_quarter_ends() -> None:
    r, f = _frames()
    r, f = r.iloc[2::3], f.iloc[2::3]
    starts = f.set_axis(f.index.to_period("Q").to_timestamp())
    assert apt.align(r, starts)[1].to_numpy() == pytest.approx(f.to_numpy())


def test_daily_dates_with_a_utc_stamp_are_read_and_year_month_codes_are_not_years(tmp_path: Path) -> None:
    r, _ = _frames()
    path = tmp_path / "r.csv"
    r.tz_localize("UTC").to_csv(path)
    back = apt.read_returns(path)
    assert back.index.tz is None and (back.index == r.index).all()
    r.set_axis(r.index.strftime("%y%m").astype(int) + 6300).to_csv(path)
    with pytest.raises(ValueError, match="four-digit years"):
        apt.read_returns(path)


def test_two_days_that_agree_by_chance_are_not_a_repeat() -> None:
    rng = np.random.default_rng(1)
    f = rng.normal(0, 0.01, (10_000, 4)).round(3)
    r = (f @ np.ones((4, 1)) + rng.normal(0, 0.01, (10_000, 1))).round(3)
    r[700], f[700] = r[31], f[31]
    assert apt.alphas(r, f).nobs == 10_000
    with pytest.raises(ValueError, match="same values"):
        apt.alphas(np.vstack([r, r]), np.vstack([f, f]))


def test_panels_in_different_time_zones_are_refused_not_shifted_by_a_day() -> None:
    days = pd.date_range("2000-03-28", periods=40, freq="D", tz="Asia/Tokyo")
    a = pd.DataFrame({"a": np.arange(40.0)}, days)
    b = a.set_axis(days.tz_convert("UTC"))
    with pytest.raises(ValueError, match="time zone Asia/Tokyo and those of panel 2 in UTC"):
        apt.align(a, b)
    polars = pl.DataFrame({"date": days.tz_localize(None), "a": np.arange(40.0)})
    polars = polars.with_columns(pl.col("date").dt.replace_time_zone("Asia/Tokyo"))
    with pytest.raises(ValueError, match="time zone"):
        apt.align(polars, b)
    for x, y in ((a, polars), (a, a.tz_localize(None))):  # one zone, or dates without one
        np.testing.assert_array_equal(*apt.align(x, y))
    np.testing.assert_array_equal(*apt.align(b.tz_convert("Etc/UTC"), b))  # one zone under two names


def test_times_in_a_zone_beside_dates_without_one_are_refused_not_matched_a_month_early() -> None:
    months = pd.date_range("2000-01-01", periods=24, freq="MS")
    plain = pd.DataFrame({"a": np.arange(24.0)}, months)
    utc = plain.tz_localize("Asia/Tokyo").tz_convert("UTC")  # 15:00 on the last day of the month before
    polars = pl.DataFrame({"date": utc.index.tz_localize(None), "a": np.arange(24.0)})
    polars = polars.with_columns(pl.col("date").dt.replace_time_zone("UTC"))
    for panels, message in (
        ((utc, plain), "panel 1 hold times in the time zone UTC and those of panel 2"),
        ((plain, utc), "panel 2 hold times in the time zone UTC and those of panel 1"),
        ((polars, plain), "panel 1 hold times"),
    ):
        with pytest.raises(ValueError, match=message):
            apt.align(*panels)
    right = utc.tz_convert("Asia/Tokyo").tz_localize(None)  # what the message says
    np.testing.assert_array_equal(*apt.align(right, plain))


@pytest.mark.parametrize("dates", [("102010", "112010"), ("10312010", "11302010")])
def test_dates_with_the_month_first_and_no_separator_are_not_years(tmp_path: Path, dates: tuple) -> None:
    path = tmp_path / "r.csv"
    path.write_text(f"date,a\n{dates[0]},0.01\n{dates[1]},0.02\n")
    with pytest.raises(ValueError, match="write them as YYYYMM"):
        apt.read_returns(path)


def test_a_second_line_of_names_or_notes_with_commas_are_refused_not_guessed(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    table = "2000-01-31,1.5,2.5\n2000-02-29,1.0,2.0\n"
    for top in (",SPX Index,NDX Index\n,PX_LAST,PX_LAST\n", "Returns, monthly, all\ndate,a,b\n"):
        path.write_text(top + table)
        with pytest.raises(ValueError):
            apt.read_returns(path)


@pytest.mark.parametrize("last", ["200004", "20", "2.5", "-0.5", "NA,-0.638,1.2", "200004,1.5,2,3"])
def test_a_broken_last_row_is_refused_not_dropped(tmp_path: Path, last: str) -> None:
    path = tmp_path / "r.csv"
    path.write_text(f"date,a\n200001,1.5\n200002,2.5\n200003,3.5\n{last}\n")
    with pytest.raises(ValueError, match="fields but the header has 2"):
        apt.read_returns(path)


@pytest.mark.parametrize(
    "dates",
    [
        ["20150709", "31.12.2015"],
        ["31/12/2015", "2015-07-09"],
        ["200201", "200202", "2002.03"],
        ["May 2015", "2015-07-09", "12/31/2015"],
        ["200901", "200902", "2010-07-31"],
        ["2009-01-31", "200902"],
        ["200901", "20090228"],
        ["200901", "Feb 2009"],
        ["31.10.1967", "1967.11.30"],
    ],
)
def test_dates_written_in_several_ways_are_refused_not_swapped(dates: list[str]) -> None:
    with pytest.raises(ValueError, match="written in several ways"):
        _dates.parse_dates(pd, pd.Index(dates), "r.csv")


def test_thinly_traded_assets_that_agree_by_chance_are_not_a_repeat() -> None:
    rng = np.random.default_rng(0)
    r = np.where(rng.random((1500, 15)) < 0.8, 0.0, rng.normal(0, 0.01, (1500, 15)).round(3))
    f = rng.normal(0, 0.01, (1500, 1)).round(3)
    r[900], f[900] = r[100], f[100]
    assert apt.alphas(r, f).nobs == 1500


@pytest.mark.parametrize("style", ["%d-%b-%Y", "%b %Y", "%d%b%Y", "%B %d %Y", "%d.%m.%Y"])
def test_a_last_line_cut_within_its_date_is_refused_and_a_footnote_is_not(tmp_path: Path, style: str) -> None:
    dates = pd.date_range("2000-01-31", periods=9, freq=MONTHS.freq).strftime(style)
    rows = [f"{d},{x}" for d, x in zip(dates, np.arange(9) / 100, strict=True)]
    path = tmp_path / "r.csv"
    for length in range(1, len(dates[-1])):
        path.write_text("\n".join(["date,a", *rows[:-1], dates[-1][:length]]))
        with pytest.raises(ValueError):
            apt.read_returns(path)
    path.write_text("\n".join(["date,a", *rows, "", "Source: a database"]))
    assert len(apt.read_returns(path)) == 9


def test_abbreviated_months_with_and_without_a_point_are_one_style() -> None:
    dates = _dates.parse_dates(pd, pd.Index(["Apr. 2000", "May 2000", "Jun. 2000"]), "r.csv")
    assert dates.month.tolist() == [4, 5, 6]


def test_two_notes_with_as_many_commas_are_not_the_table(tmp_path: Path) -> None:
    path = tmp_path / "F-F_Research_Data_Factors_daily.csv"  # the notes of his daily factors in 2026
    path.write_text(
        "This file was created by using the 202610 CRSP database.\n"
        "The Tbill return is the simple daily rate that, over the number of trading days\n"
        "compounds to 1-month TBill rate. The 1-month TBill rate data are from Ibbotson, then ICE BofA.\n\n"
        ",Mkt-RF,SMB,HML,RF\n19260701,    0.09,   -0.23,   -0.28,    0.01\n"
        "19260702,    0.45,   -0.34,   -0.03,    0.01\n\nCopyright 2026 Eugene F. Fama\n"
    )
    res = apt.read_returns(path, percent=True)
    assert res.shape == (2, 4) and list(res) == ["Mkt-RF", "SMB", "HML", "RF"]


def test_a_table_whose_first_date_is_blank_is_not_skipped_for_the_next_one(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    path.write_text(
        ",A,B\n,0.01,0.02\n200002,0.01,0.02\n\nAnnual\n,A,B,C\n2000,0.1,0.2,0.3\n2001,0.1,0.2,0.3\n"
    )
    with pytest.raises(ValueError):
        apt.read_returns(path)


@pytest.mark.parametrize("sep", [";", "\t"])
@pytest.mark.parametrize("notes", [0, 3, 9])
@pytest.mark.parametrize("rows", [2, 3, 30])
def test_the_separator_is_that_of_the_table_whatever_the_notes(
    tmp_path: Path, sep: str, notes: int, rows: int
) -> None:
    lines = ["Returns, monthly, in percent", "Source: internal", "Version 1,5"] * 3
    dates = pd.date_range("2000-01-31", periods=rows, freq=MONTHS.freq).strftime("%Y-%m")
    table = ["date" + sep + "A", *(f"{d}{sep}{i},5" for i, d in enumerate(dates))]
    path = tmp_path / "r.csv"
    path.write_text("\n".join([*lines[:notes], *table]))
    assert apt.read_returns(path)["A"].tolist() == [i + 0.5 for i in range(rows)]
    path.write_text("\n".join([*lines[:notes], *table, f"-0,80{sep}0,10{sep}0,40"]))
    with pytest.raises(ValueError, match="fields but the header has 2"):
        apt.read_returns(path)


def test_a_missing_first_value_beside_an_unusual_date_does_not_skip_the_table(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    first = "Date,A\nFri 31 Dec 1999,\nMon 31 Jan 2000,0.02\n"
    path.write_text(first + "\nAnnual\nDate,A\nFri 31 Dec 1999,0.5\nSun 31 Dec 2000,0.6\n")
    res = apt.read_returns(path)
    assert res["A"].isna().tolist() == [True, False] and res["A"].iloc[1] == 0.02


@pytest.mark.parametrize(
    "content",
    [
        "date,a\n20030411\n20030418,0.1\n\nAnnual\ndate,a\n1990,1.5\n1991,1.5\n",  # not the annual table
        "date\ta\n1963-01-31\t1.5\t-0,23\n1963-02-28\t-0,38\n",  # not a file with commas
        "date;a\n2000-01-31;0.1\n2000-02-29;0.2\nnan\n",
        "date;a;b\n2000-01-31;1;2\n-4;-2\n",
        "date,a\n-289.3\n2000-02-29,1\n\nAnnual\ndate,a\n1990,1.5\n1991,1.5\n",
    ],
)
def test_a_damaged_short_table_is_refused(tmp_path: Path, content: str) -> None:
    path = tmp_path / "r.csv"
    path.write_text(content)
    with pytest.raises(ValueError):
        apt.read_returns(path)


def test_a_lone_quote_is_a_broken_row(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    path.write_text('date,a\n2000-01-31,0.1\n"\n2000-02-29,0.2\n')
    with pytest.raises(ValueError):
        apt.read_returns(path)


def test_rows_that_are_not_in_order_of_time_are_refused_and_files_are_sorted(tmp_path: Path) -> None:
    r, f = _frames()
    back = {"dates": (r.iloc[::-1], f.iloc[::-1])}
    back["months"] = tuple(x.set_axis(x.index.to_period("M"), axis=0) for x in back["dates"])
    back["codes"] = tuple(x.set_axis(x.index.strftime("%Y%m").astype(int), axis=0) for x in back["dates"])
    mixed = np.random.default_rng(0).permutation(len(r))
    back["shuffled"] = r.iloc[mixed], f.iloc[mixed]
    for form in ("%Y-%m", "%b %Y", "%Y%m"):
        text = r.index.strftime(form)
        apt.fama_macbeth(
            r.set_axis(text, axis=0), f.set_axis(text, axis=0), lags=3
        )  # in order, if not as text
        back[form] = tuple(x.set_axis(text, axis=0).iloc[mixed] for x in (r, f))
    for a, b in back.values():
        for call in (
            lambda a=a, b=b: apt.out_of_sample(a, {"FF3": b}),
            lambda a=a, b=b: apt.fama_macbeth(a, b, lags=3),
            lambda a=a: apt.sharpe_ratio(a),
        ):
            with pytest.raises(ValueError, match="not in order of time"):
                call()
        assert any("not in order" in x for x in apt.check_data(a, b).issues)
    apt.grs(*(x.reset_index(drop=True).iloc[mixed] for x in (r, f)))  # row numbers say nothing of time
    path = tmp_path / "r.csv"
    r.iloc[::-1].to_csv(path)
    assert (apt.read_returns(path).index == r.index).all()


def test_years_far_from_now_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    for odd in ("Jul 0201", "Jul 2999"):
        path.write_text(f"date,a\nJun 2001,0.1\n{odd},0.2\n")
        with pytest.raises(ValueError, match="four-digit years"):
            apt.read_returns(path)


def test_prices_labelled_by_numbers_in_the_order_of_the_assets_are_accepted() -> None:
    r, f = _frames()
    r = 1 + r.set_axis([10112, 10111, 10110, 10109, 10108, 10107], axis=1)
    prices = pd.Series(1.0, index=r.columns)
    assert apt.hj_distance(r, f, prices=prices).distance == apt.hj_distance(r, f).distance


def test_decimal_years_are_refused_not_read_as_january() -> None:
    for years in (["1995.00", "1995.25", "1995.50"], ["1995.08", "1995.17"], ["1995.5", "1996.5", "1997.5"]):
        with pytest.raises(ValueError, match="decimal years"):
            _dates.parse_dates(pd, pd.Index(years), "r.csv")


def test_a_second_table_that_goes_on_where_the_first_ends_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    rows = [[f"{y}{m:02d},0.0{m % 9}" for m in range(1, 13)] for y in (2001, 2002)]
    path.write_text("\n".join(["date,a", *rows[0], "", "Second part", "date,a", *rows[1]]))
    with pytest.raises(ValueError, match="goes on from 200201"):
        apt.read_returns(path)
    path.write_text("\n".join(["date,a", *rows[1], "", "Equal weights", "date,a", *rows[0], *rows[1]]))
    assert len(apt.read_returns(path)) == 12  # another table of the same months, as in French's files


def test_shuffled_dates_are_refused_when_day_and_month_cannot_be_told_apart() -> None:
    r, _ = _frames()
    text = _month_start(r).index.strftime("%d/%m/%Y")
    apt.sharpe_ratio(r.set_axis(text, axis=0))
    with pytest.raises(ValueError, match="not in order of time"):
        apt.sharpe_ratio(r.set_axis(text, axis=0).iloc[np.random.default_rng(0).permutation(240)])


def test_a_quote_that_is_not_closed_does_not_take_in_the_rows_after_it(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    for rows in ('1999-12-31,"0.1\n2000-12-31,0.2\n', '1999-12-31,"\n2000-12-31,"0.2"\n2001-12-31,0.3\n'):
        path.write_text("date,a\n" + rows)
        with pytest.raises(ValueError):
            apt.read_returns(path)


@pytest.mark.parametrize("form", ["{y}Q{q}", "{y}q{q}", "{y}-Q{q}", "{q}Q{y}"])
def test_quarters_are_read_in_every_form_that_names_them(form: str) -> None:
    quarters = pd.Index([form.format(y=y, q=q) for y in range(2000, 2004) for q in (1, 2, 3, 4)])
    dates = _dates.parse_dates(pd, quarters, "r.csv")
    assert dates.to_period("Q").equals(pd.period_range("2000Q1", periods=16, freq="Q"))


def test_a_month_code_is_not_read_as_a_second() -> None:
    with pytest.raises(ValueError, match="cannot read the dates"):
        _dates.parse_dates(pd, pd.Index(["M1 2000", "M2 2000", "M3 2000"]), "r.csv")
    assert _dates.parse_dates(
        pd, pd.Index(["2000-01-31 16:00", "2000-02-29 16:00"]), "r.csv"
    ).hour.tolist() == [
        16,
        16,
    ]


def test_a_date_split_over_two_columns_is_explained(tmp_path: Path) -> None:
    """The q-factor files give the year and the month apart: the year alone was read as the date."""
    path = tmp_path / "q.csv"
    rows = [f"{y},{m},0.4,{m / 10}" for y in (1967, 1968) for m in range(1, 13)]
    path.write_text("\n".join(["year,month,R_F,R_MKT", *rows]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"split between the first column and 'month'.*such as 196701"):
        apt.read_returns(path)


def test_dates_with_two_utc_offsets_are_refused_naming_the_offset(tmp_path: Path) -> None:
    file = tmp_path / "r.csv"
    file.write_text("Date,A\n2020-01-31 16:00:00-05:00,0.01\n2020-04-30 16:00:00-04:00,0.02\n")
    with pytest.raises(ValueError, match="one UTC offset"):
        apt.read_returns(file)


def test_a_first_column_named_month_is_a_return_unless_the_dates_repeat(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    path.write_text(
        "date,Month,B\n200001,0.01,0.02\n200002,0.03,-0.01\n200003,-0.02,0.01\n", encoding="utf-8"
    )
    assert list(apt.read_returns(path).columns) == ["Month", "B"]


def test_periods_in_which_nothing_moves_are_not_repeated_data() -> None:
    rng = np.random.default_rng(0)
    r = 0.05 * rng.standard_normal((60, 6))
    r[[4, 5, 20, 33]] = 0.0  # no trade
    assert apt.sharpe_ratio(r).nobs[0] == 60
    r[21] = r[7]
    with pytest.raises(ValueError, match="same values"):
        apt.sharpe_ratio(np.vstack([r, r]))


def test_tickers_that_are_numbers_can_be_chosen_by_position() -> None:
    assert _inputs.numbered(["1", "2", "3"]) and _inputs.numbered(["3", "10"]) is False
    assert not _inputs.numbered(["2330", "2317"]) and not _inputs.numbered(["1", "b"])
    assert _inputs.numbered(["2", "3"])  # 2 could be the name or the last position


def test_the_limits_of_what_counts_as_percent() -> None:
    signs = np.tile([1.0, -1.0], 30)
    assert not _inputs.in_percent(0.9 * signs) and _inputs.in_percent(1.1 * signs)
    assert not _inputs.in_percent(np.r_[0.3 * signs, -1.4]) and _inputs.in_percent(np.r_[0.3 * signs, -1.6])
    assert not _inputs.in_percent(np.r_[0.19 * signs, -1.6])


def test_the_limits_of_a_risk_free_rate_beside_decimals() -> None:
    signs = np.tile([1.0, -1.0], 30)
    factor = 0.04 * np.random.default_rng(0).standard_normal((60, 1))

    def taken(rate: float, size: float) -> bool:
        try:
            _inputs.risk_free_column(np.full(60, rate), size * signs[:, None], factor)
        except ValueError:
            return False
        return True

    assert taken(0.19, 0.01) and not taken(0.21, 0.01)
    assert taken(0.44, 0.15) and not taken(0.46, 0.15)  # three times returns of 0.15
    assert taken(2.4, 0.25) and not taken(2.6, 0.25)  # ten times returns above 0.2


def test_a_file_without_a_name_for_the_dates_gives_an_index_named_date(tmp_path: Path) -> None:
    path = tmp_path / "returns.csv"
    path.write_text(",A,B\n2000-01-31,0.01,0.02\n2000-02-29,0.03,0.04\n")
    assert apt.read_returns(path).index.name == "date"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (
            'date,a,b\n202001,1.5,2\n202002,"1,234.5",3\n',
            "'a' are not numbers (such as '1,234.5' in the row for 202002)",
        ),
        (
            "date;a;b\n202001;1,5;2\n202002;1.5;3\n",
            "'1.5' in the row for 202002, with a comma as the decimal mark",
        ),
        ("date,a,b\n,%,%\n202001,1.5,2\n202002,1.0,3\n", "(such as '%' in a row without a date)"),
        (
            "date,a,b\n202001,True,2\n202002,False,3\n",
            "'a' are not numbers (such as 'True' in the row for 202001)",
        ),
        ("date,a,a \n202001,1.5,2\n202002,1.0,3\n", "two columns are named 'a'"),
        ("date,a,a\n202001,1.5,2\n202002,1.0,3\n", "two columns are named 'a'"),
        ("202001,0.5,0.5\n202002,1.0,3\n", "add a header line"),
        ('date, "a", "a"\n202001,1.5,2\n202002,1.0,3\n', "two columns are named 'a'"),
        ("yr,mo,a\n2020,1,2.5\n2020,2,3.5\n", "split between the first column and 'mo'"),
        ("date|a|b\n202001|1.5|2\n", "with commas, semicolons or tabs between the fields"),
    ],
)
def test_a_cell_or_name_that_cannot_be_read_is_named(tmp_path: Path, content: str, message: str) -> None:
    file = tmp_path / "r.csv"
    file.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(message)):
        apt.read_returns(file)


def test_gross_returns_in_percent_and_cumulative_returns_are_refused_as_test_assets() -> None:
    r, f = _frames()
    with pytest.raises(ValueError, match="subtract 100"):
        apt.grs(100 * (1 + r), f)
    with pytest.raises(ValueError, match="subtract 100"):  # too few periods for an autocorrelation
        apt.grs(100 * (1 + r[:20]), f[:20])
    with pytest.raises(ValueError, match="changes"):
        apt.grs((1 + r).cumprod(), f)
    apt.beta_test(r, f.assign(SMB=100 + 100 * f["SMB"]))  # an index as a factor is accepted


def test_true_false_columns_are_dummy_factors_but_not_test_assets() -> None:
    r, f = _frames()
    with pytest.raises(TypeError, match="true/false"):
        apt.grs(r.assign(A=r["A"] > 0), f)
    assert apt.alphas(r, f.assign(up=f["SMB"] > 0)).alphas.shape == (6,)


def test_reading_time_grows_in_line_with_a_run_of_tabs_or_the_number_of_columns(tmp_path: Path) -> None:
    rows = "date\ta\tb\n2000-01\t0.01\t0.02\n2000-02\t0.03\t0.01\n"
    (tmp_path / "tabs.csv").write_text(rows + "note" + "\t" * 300_000 + "x\n")  # over half an hour before
    assert apt.read_returns(tmp_path / "tabs.csv").shape == (2, 2)
    head = ";".join(f"c{i}" for i in range(30_000))  # a field too long for csv with any other separator
    (tmp_path / "wide.csv").write_text(f"date;{head}\n2000-01{';0,1' * 30_000}\n")
    assert apt.read_returns(tmp_path / "wide.csv").shape == (1, 30_000)


def test_a_field_too_long_to_read_names_the_file_and_a_long_cell_is_cut(tmp_path: Path, capsys) -> None:
    rows = "date,a,b\n2000-01,0.01,0.02\n2000-02,0.03,0.01\n"
    path = tmp_path / "x.csv"
    path.write_text(rows + "x" * 200_000 + "\n")
    with pytest.raises(
        ValueError, match=r"x\.csv: cannot read the line that starts with 'x{60}': field larger"
    ):
        apt.read_returns(path)
    with pytest.raises(SystemExit):
        main(["check", str(path), str(path)])
    assert "cannot read the line" in capsys.readouterr().err
    path.write_text(rows + "2000-03,0.01," + "x" * 100_000 + "\n")
    with pytest.raises(ValueError, match=r"such as 'x{60}\.\.\.' in the row for 2000-03") as error:
        apt.read_returns(path)
    assert len(str(error.value)) < 1000


def test_read_returns_refuses_a_file_with_a_date_twice(tmp_path: Path) -> None:
    path = tmp_path / "twice.csv"
    path.write_text("date,a,b\n2020-02-29,0.05,0.06\n2020-01-31,0.01,0.02\n2020-01-31,0.03,0.04\n")
    with pytest.raises(ValueError, match=r"twice\.csv: the date 2020-01-31 appears more than once"):
        apt.read_returns(path)


@pytest.mark.parametrize("header", ["date,b,c", "date,3,4", ",b,c", "\n,b,c", "month,b,c"])
def test_read_returns_says_that_a_second_table_starts(tmp_path: Path, header: str) -> None:
    path = tmp_path / "r.csv"
    rows = "2000-01,0.1,0.2\n2000-02,0.2,0.1\n"
    path.write_text(f"date,a,b\n{rows}{header}\n{rows}")
    with pytest.raises(ValueError, match="looks like a second header, or the start of a second table"):
        apt.read_returns(path)


def test_a_wrong_cell_is_still_named_when_no_second_table_starts(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    path.write_text("date,a\n2000-01,0.1\n2000-02,n/a?\n2000-03,0.2\n")
    with pytest.raises(ValueError, match=r"are not numbers .such as 'n/a.' in the row for 2000-02"):
        apt.read_returns(path)
