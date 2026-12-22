from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

import aptests as apt
import aptests._common as common
import aptests.data as data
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
    cases = [
        ((r,), ValueError, "at least two"),
        ((r.to_numpy(), f), TypeError, "panel 1 has no dates"),
        ((r, f.reset_index(drop=True)), TypeError, "panel 2 has row numbers"),
        ((r, pl.from_pandas(f.assign(a=MONTHS, b=MONTHS))), TypeError, "panel 2 has 2 date columns"),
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

    monkeypatch.setattr(common.importlib, "import_module", missing)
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


def test_check_data_finds_nothing_wrong_with_clean_data() -> None:
    r, f = _frames()
    for a, b in [(r, f), (r.to_numpy(), f.to_numpy()), (pl.from_pandas(r), pl.from_pandas(f))]:
        res = apt.check_data(a, b)
        assert res.ok and res.issues == () and (res.nobs, res.n_complete) == (240, 240)
        np.testing.assert_allclose(res.means, np.r_[r.mean(), f.mean()])
        np.testing.assert_allclose(res.volatilities, np.r_[r.std(), f.std()])
        assert set(res.refused) == {"giglio_xiu", "supervised_pca", "omitted_factor_check", "four_split"}
    assert "No issues found" in res.summary() and res.start is None
    assert apt.check_data(r, f).start == "2000-01-31"


def test_check_data_counts_missing_values_and_what_dropna_would_cost() -> None:
    r, f = _frames()
    r.iloc[:100, 4] = np.nan
    r.iloc[5, 2] = np.nan  # a period already lost to column E
    f.iloc[200, 1] = np.nan
    res = apt.check_data(r, f)
    assert res.n_complete == 139 == apt.alphas(r, f, dropna=True).nobs
    assert dict(zip(res.names, res.missing, strict=True)) == dict(
        A=0, B=0, C=1, D=0, E=100, F=0, Mkt=0, SMB=1, HML=0
    )
    assert res.missing_alone[res.names.index("E")] == 99
    assert res.missing_alone[res.names.index("C")] == 0
    assert res.issues == (
        "missing values: dropna=True would keep 139 of 240 periods; 238 without test_assets column 'E'",
    )
    frame = res.to_frame()
    assert frame.loc["E", "missing"] == 100 and frame.loc["SMB", "panel"] == "factors"


def test_check_data_reports_dates_that_differ_repeat_are_unsorted_or_have_gaps() -> None:
    r, f = _frames()
    res = apt.check_data(r.iloc[3:], _month_start(f))
    assert res.nobs == 237 and "0 of 237 in test_assets and 3 of 240 in factors" in res.issues[0]
    keep = [i for i in range(240) if i not in (50, 51, 90)]
    assert apt.check_data(r.iloc[keep], f.iloc[keep]).issues == (
        "2 gaps in the dates, the first after 2004-02-29",
    )
    assert "not in order" in apt.check_data(r.iloc[::-1], f.iloc[::-1]).issues[0]
    twice = [*range(240), 7]
    assert any(
        "2000-08-31 appears more than once" in i for i in apt.check_data(r.iloc[twice], f.iloc[twice]).issues
    )
    days = pd.bdate_range("2001-08-01", "2002-01-31")  # weekends and a closed week are not gaps
    open_days = days[(days < "2001-09-11") | (days > "2001-09-14")]
    n = len(open_days)
    assert apt.check_data(r.iloc[:n].set_axis(open_days), f.iloc[:n].set_axis(open_days)).ok


def test_check_data_recognises_percent_and_gross_returns() -> None:
    r, f = _frames()
    assert "every column looks like percent" in apt.check_data(100 * r, f).issues[0]
    assert "column 'B' looks like percent" in apt.check_data(r.assign(B=100 * r.B), f).issues[0]
    assert (
        "factors: columns 'Mkt' and 'HML' look like percent" in apt.check_data(r, f * [100, 1, 100]).issues[0]
    )
    assert "gross returns" in apt.check_data(1 + r, f).issues[0]


def test_check_data_names_constant_and_collinear_columns() -> None:
    r, f = _frames()
    for a, b, message in [
        (r, f.assign(SMB=0.01), "factors column 'SMB' is constant"),
        (r, f.assign(X=f.Mkt + f.SMB), "columns involved: 'Mkt', 'SMB' and 'X'"),
        (r.assign(X=r.A + r.B), f, "columns involved: 'A', 'B' and 'X'"),
        (r.assign(X=f.Mkt), f, "test_assets column 'X' is constant or an exact combination of the factors"),
    ]:
        res = apt.check_data(a, b)
        assert any(message in i for i in res.issues) and "grs" in res.refused, message


def test_check_data_says_which_functions_cannot_run() -> None:
    rng = np.random.default_rng(1)
    r, f = 0.05 * rng.standard_normal((60, 80)), 0.04 * rng.standard_normal((60, 2))
    res = apt.check_data(r, f)
    assert res.ok and res.refused["grs"] == "grs needs T - K - N >= 1; got T=60, K=2, N=80"
    for name in ("pesaran_yamagata", "giglio_xiu", "fama_macbeth"):
        assert name not in res.refused
        getattr(apt, name)(r, f)


def test_check_data_tries_every_function_that_needs_only_test_assets_and_factors() -> None:
    import inspect

    needed = {
        name
        for name in apt.__all__
        if inspect.isfunction(fn := getattr(apt, name))
        and [p.name for p in inspect.signature(fn).parameters.values() if p.default is p.empty]
        in (["test_assets", "factors"], ["test_assets", "benchmarks"])
    }
    assert needed - set(data._FUNCTIONS) == {
        "advise",  # runs other tests itself
        "check_data",
        "evaluate",
        "harvey_liu",  # a bootstrap selection: too slow to try on every call
        "kan_zhou_f1",
        "kan_zhou_f2",
        "leave_out",  # as fama_macbeth, but one regression per test asset
        "premia_interval",  # one factor only
        "romano_wolf",  # a bootstrap of the alphas, which alphas tries
    }


def test_check_data_survives_hopeless_data_without_warnings() -> None:
    r, f = _frames()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        empty = apt.check_data(r.assign(A=np.nan), f)
        assert empty.n_complete == 0 and np.isnan(empty.means[0]) and "keep 0 of 240" in empty.issues[0]
        assert apt.check_data(r.iloc[:2], f.iloc[:2]).refused
        assert apt.check_data(r["A"], f["Mkt"]).names == ["A", "Mkt"]
    with pytest.raises(ValueError, match="same number of periods"):
        apt.check_data(r.to_numpy()[3:], f.to_numpy())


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


def test_check_data_tells_missing_codes_dates_and_prices_from_returns_in_percent() -> None:
    rng = np.random.default_rng(3)
    f = 0.04 * rng.standard_normal((120, 1))
    r = pd.DataFrame(0.05 * rng.standard_normal((120, 6)), columns=list("abcdef"))
    r["b"] *= 100
    r.loc[3, "b"] = -99.99
    r.loc[4, "c"] = -0.9999  # a code read in percent
    r["d"] = 100 * np.cumprod(1 + r["d"])
    r["e"] = [y * 100 + m for y in range(2000, 2010) for m in range(1, 13)]
    text = apt.check_data(r, f).issues

    def about(words: str) -> str:
        return next(i for i in text if words in i)

    assert "b" in about("codes for missing returns") and "c" in about("codes for missing returns")
    assert "d" in about("index levels")
    assert "e" in about("dates, not returns")
    assert "b" in about("percent, not decimals")


def _stock_panel(t: int = 6, n: int = 9, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Stock returns and characteristics with missing values and tied characteristics."""
    rng = np.random.default_rng(31)
    r = 0.01 + 0.1 * rng.standard_normal((t, n))
    c = rng.integers(0, 4, (t, n, k)).astype(float)  # few values, so many ties
    r[2, 3] = c[1, 5, 0] = c[4, 0, 1] = np.nan
    return r, c


def test_characteristic_portfolios_follow_the_rank_weights_of_kozak_nagel_and_santosh() -> None:
    r, c = _stock_panel()
    from scipy.stats import rankdata

    expected = np.zeros((r.shape[0] - 1, c.shape[2]))
    for t in range(1, r.shape[0]):
        for k in range(c.shape[2]):
            ok = np.isfinite(r[t]) & np.isfinite(c[t - 1, :, k])  # eqs. 31-32, stock by stock
            rc = rankdata(c[t - 1, ok, k]) / (ok.sum() + 1)
            z = (rc - rc.mean()) / np.abs(rc - rc.mean()).sum()
            expected[t - 1, k] = z @ r[t, ok]
    got = apt.characteristic_portfolios(r, c)
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    w = data._rank_weights(c[:-1, :, 0], np.isfinite(r[1:]))
    np.testing.assert_allclose(np.where(w > 0, w, 0).sum(axis=1), 0.5)  # long half a unit, short half
    np.testing.assert_allclose(apt.characteristic_portfolios(r + 0.003, c), got, atol=1e-15)


def test_long_frames_give_the_portfolios_of_the_arrays_by_date() -> None:
    r, c = _stock_panel()
    dates = pd.date_range("2001-01-31", periods=r.shape[0], freq=pd.offsets.MonthEnd())
    keys = {
        "date": np.repeat(dates, r.shape[1]),
        "permno": np.tile(np.arange(100, 100 + r.shape[1]), r.shape[0]),
    }
    rets = pd.DataFrame({**keys, "ret": r.ravel()}).dropna().sample(frac=1, random_state=0)  # any order
    chars = pd.DataFrame({**keys, "size": c[..., 0].ravel(), "value": c[..., 1].ravel()})
    got = apt.characteristic_portfolios(rets, chars, asset="permno")
    assert list(got.columns) == ["size", "value"] and list(got.index) == list(dates[1:])
    np.testing.assert_allclose(got.to_numpy(), apt.characteristic_portfolios(r, c), rtol=1e-12)
    from_polars = apt.characteristic_portfolios(pl.from_pandas(rets), pl.from_pandas(chars), asset="permno")
    np.testing.assert_allclose(from_polars.to_numpy(), got.to_numpy(), rtol=1e-12)
    ahead = chars[chars["date"] == dates[-1]].assign(date=dates[-1] + pd.offsets.MonthEnd())
    later = apt.characteristic_portfolios(rets, pd.concat([chars, ahead]), asset="permno")  # no returns yet
    pd.testing.assert_frame_equal(later, got, check_freq=False)


def test_a_characteristic_nobody_has_gives_a_zero_return_not_a_missing_one() -> None:
    r, c = _stock_panel()
    c[2, :, 1] = np.nan
    c[3, :, 1] = 1.0
    got = apt.characteristic_portfolios(r, c)
    assert np.isfinite(got).all() and got[2, 1] == 0 and got[3, 1] == 0


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((np.zeros((5, 3)), np.zeros((5, 4, 2))), "periods x stocks x characteristics"),
        ((np.zeros((1, 3)), np.zeros((1, 3, 2))), "at least two periods"),
        ((np.full((3, 2), np.nan), np.zeros((3, 2, 1))), "no stock has a return in period 1"),
        ((np.zeros((3, 2)), np.full((3, 2, 1), np.inf)), "finite"),
        (
            (
                pd.DataFrame({"date": [1], "asset": [1], "a": [0.0], "b": [0.0]}),
                pd.DataFrame({"date": [1], "asset": [1], "x": [1.0]}),
            ),
            "one column besides",
        ),
        (
            (
                pd.DataFrame({"date": [1], "asset": [1], "ret": [0.0]}),
                pd.DataFrame({"date": [1], "asset": [1]}),
            ),
            "no column besides",
        ),
        (
            (
                pd.DataFrame({"day": [1], "asset": [1], "ret": [0.0]}),
                pd.DataFrame({"date": [1], "asset": [1], "x": [1.0]}),
            ),
            "returns has no column date",
        ),
        (
            (
                pd.DataFrame({"date": [1, 1], "asset": [7, 7], "ret": [0.0, 0.1]}),
                pd.DataFrame({"date": [1], "asset": [1], "x": [1.0]}),
            ),
            "asset 7 appears twice",
        ),
        (
            (np.zeros((3, 2)), pd.DataFrame({"date": [1], "asset": [1], "x": [1.0]})),
            "both as long frames or both as arrays",
        ),
    ],
)
def test_characteristic_portfolios_refuse_inputs_they_cannot_use(args: tuple, message: str) -> None:
    with pytest.raises((ValueError, TypeError), match=message):
        apt.characteristic_portfolios(*args)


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


def _stocks(months: int = 24) -> tuple[np.ndarray, np.ndarray, pd.PeriodIndex]:
    """Returns of 12 stocks that last month's characteristic predicts, the characteristic, and the dates."""
    rng = np.random.default_rng(0)
    c = rng.standard_normal((months, 12))
    r = 0.01 * rng.standard_normal((months, 12))
    r[1:] += 0.03 * c[:-1]
    return r, c, pd.period_range("2000-08", periods=months, freq="M")


def _long(x: np.ndarray, dates, name: str, ids=None) -> pd.DataFrame:
    n = x.shape[1]
    ids = range(n) if ids is None else ids
    return pd.DataFrame(
        {"date": np.repeat(np.asarray(dates, dtype=object), n), "asset": [*ids] * len(x), name: x.ravel()}
    )


@pytest.mark.parametrize("style", ["%m/%Y", "%b %Y", "%Y-%m", "%m/%d/%Y"])
def test_characteristic_portfolios_order_text_dates_by_time(style: str) -> None:
    r, c, months = _stocks()
    text = [d.to_timestamp(how="end").strftime(style) for d in months]
    out = apt.characteristic_portfolios(_long(r, text, "ret"), _long(c, text, "size"))
    np.testing.assert_allclose(out["size"], apt.characteristic_portfolios(r, c[:, :, None])[:, 0])
    assert out.index.is_monotonic_increasing and out["size"].mean() > 0.015


def test_characteristic_portfolios_refuse_unmatched_assets_and_missing_codes_and_take_nullable_columns() -> (
    None
):
    r, c, months = _stocks()
    days = months.to_timestamp()
    size = _long(c, days, "size")
    with pytest.raises(ValueError, match="share no asset"):
        apt.characteristic_portfolios(_long(r, days, "ret", [str(i) for i in range(12)]), size)
    coded = r.copy()
    coded[3, 2] = -99.99
    with pytest.raises(ValueError, match=r"stock 2 .* hold a code for a missing value"):
        apt.characteristic_portfolios(_long(coded, days, "ret"), size)
    gaps = _long(r, days, "ret").drop(index=[30, 31])
    expected = apt.characteristic_portfolios(gaps, size)
    nullable = apt.characteristic_portfolios(
        gaps.astype({"ret": "Float64"}), size.astype({"size": "Float64"})
    )
    pd.testing.assert_frame_equal(nullable, expected)
    late = apt.characteristic_portfolios(_long(r[4:], days[4:], "ret"), size)  # characteristics from before
    np.testing.assert_allclose(late["size"], apt.characteristic_portfolios(r, c[:, :, None])[3:, 0])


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


def test_check_data_takes_frames_whose_rows_were_filtered() -> None:
    r, f = (x.reset_index(drop=True) for x in _frames())
    keep = np.arange(240) % 7 != 0
    res = apt.check_data(r[keep], f[keep])
    assert res.nobs == keep.sum() and res.start is None
    labels = [f"t{i}" for i in range(240)]
    assert apt.check_data(r.set_axis(labels), f.set_axis(labels)).nobs == 240
    months = MONTHS.year * 100 + MONTHS.month
    dated = apt.check_data(r.set_axis(months)[3:], f.set_axis(months)[:-2])
    assert dated.nobs == 235 and dated.start == "2000-04"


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


def test_check_data_pairs_row_numbers_and_multi_indexes_by_position() -> None:
    r, f = _frames()
    for index in (
        pd.RangeIndex(1900, 2140),  # rows 1900 to 2139 of a longer frame
        pd.MultiIndex.from_product([range(2000, 2020), range(1, 13)]),
    ):
        assert apt.check_data(r.set_axis(index), f.set_axis(index)).nobs == 240


def test_align_matches_event_days_by_day_with_two_in_a_month() -> None:
    days = pd.to_datetime(
        ["2000-02-02", "2000-03-21", "2000-05-16", "2000-12-19", "2001-01-03", "2001-01-31"]
    )
    events = pd.DataFrame({"x": np.arange(6.0)}, index=days)
    assert len(apt.align(events, events * 2)[0]) == 6


def test_characteristic_portfolios_take_dates_of_every_type() -> None:
    r, c, months = _stocks()
    expected = apt.characteristic_portfolios(r, c[:, :, None])[:, 0]
    days = months.to_timestamp()
    text = [str(d) for d in months]
    weeks = pd.period_range("2000-01-03", periods=24, freq="W")
    for first, second in (
        (months, months),
        (weeks, weeks),
        ([200008 + i + 88 * ((i + 7) // 12) for i in range(24)],) * 2,
        ([d.date() for d in days], days),
        (text, days),
    ):
        out = apt.characteristic_portfolios(_long(r, first, "ret"), _long(c, second, "size"))
        np.testing.assert_allclose(out["size"], expected)
    typed = _long(c, months, "size").astype({"date": "period[M]"})  # Period objects against a Period column
    out = apt.characteristic_portfolios(_long(r, months, "ret"), typed)
    np.testing.assert_allclose(out["size"], expected)
    frames = [_long(x, text, n).astype({"date": "category"}) for x, n in ((r, "ret"), (c, "size"))]
    np.testing.assert_allclose(apt.characteristic_portfolios(*frames)["size"], expected)
    gap = _long(r, text, "ret")
    gap.loc[100, "date"] = None
    with pytest.raises(ValueError, match="returns: the date is missing in row 100"):
        apt.characteristic_portfolios(gap, _long(c, text, "size"))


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
        data._dates(pd, codes, "r.csv")


def test_a_first_header_with_a_digit_beside_numeric_names_is_a_header(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    path.write_text("month1,0.1,0.9\n200001,0.01,0.02\n200002,0.03,0.01\n", encoding="utf-8")
    assert list(apt.read_returns(path).columns) == ["0.1", "0.9"]


def test_text_dates_against_integer_dates_are_explained() -> None:
    r, c, months = _stocks()
    numbers = (months.year * 100 + months.month).astype("int64")
    with pytest.raises(TypeError, match="date columns of returns and characteristics are of different types"):
        apt.characteristic_portfolios(
            _long(r, [str(m) for m in months], "ret"), _long(c, numbers, "size").astype({"date": "int64"})
        )


@pytest.mark.parametrize("style", ["%a %d %b %Y", "%b-%d-%Y"])
def test_a_file_without_a_header_is_refused_in_unusual_date_styles_too(tmp_path: Path, style: str) -> None:
    path = tmp_path / "r.csv"
    path.write_text("\n".join(f"{d.strftime(style)},0.011,0.022" for d in MONTHS[:5]), encoding="utf-8")
    with pytest.raises(ValueError, match="first line starts with a date"):
        apt.read_returns(path)


def test_a_month_written_1_alone_is_refused_and_read_as_october_beside_two_digit_months() -> None:
    for dates in (["2000.1"], ["2000.1", "2001.1", "2002.1"]):
        with pytest.raises(ValueError, match="can be January or October"):
            data._dates(pd, pd.Index(dates), "r.csv")
    for dates in (["2000.09", "2000.1"], ["2000.1", "2000.11"]):
        assert 10 in data._dates(pd, pd.Index(dates), "r.csv").month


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


@pytest.mark.parametrize("library", [pd, pl])
def test_a_missing_asset_name_is_refused_not_dropped(library) -> None:
    names = [None if (t, i) == (1, 2) else f"s{i}" for t in range(4) for i in range(5)]
    long = {"date": np.repeat([1, 2, 3, 4], 5), "asset": names, "x": np.arange(20.0)}
    clean = {**long, "asset": [f"s{i}" for t in range(4) for i in range(5)]}
    for r, c in ((long, clean), (clean, long)):
        with pytest.raises(ValueError, match="the asset is missing in row 7"):
            apt.characteristic_portfolios(library.DataFrame(r), library.DataFrame(c))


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
        data._dates(pd, pd.Index(dates), "r.csv")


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
    dates = data._dates(pd, pd.Index(["Apr. 2000", "May 2000", "Jun. 2000"]), "r.csv")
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
            data._dates(pd, pd.Index(years), "r.csv")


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


def test_repeated_dates_are_refused_by_the_tests_and_quarters_are_not_read_as_months(tmp_path: Path) -> None:
    r, f = _frames()
    both = [
        pd.concat([x.iloc[:60], x.iloc[48:].round(3)]).sort_index() for x in (r, f)
    ]  # overlapping downloads
    with pytest.raises(ValueError, match="the date 2004-01-31 appears more than once"):
        apt.grs(*both)
    codes = [x.set_axis(x.index.strftime("%Y%m").astype(int), axis=0) for x in both]
    with pytest.raises(ValueError, match="the date 200401 appears more than once"):
        apt.grs(*codes)
    assert any("appears more than once" in x for x in apt.check_data(*both).issues)
    apt.grs(*(x.reset_index(drop=True) for x in both))
    quarters = [f"{y}-{q}" for y in range(1980, 1990) for q in (1, 2, 3, 4)]
    with pytest.raises(ValueError, match="quarters or months"):
        data._dates(pd, pd.Index(quarters), "r.csv")
    for form in ("{}m{}", "{}M{:02d}", "{}-M{:02d}"):  # Stata, EViews and SDMX
        months = pd.Index([form.format(y, m) for y in (1980, 1981) for m in range(1, 13)])
        assert data._dates(pd, months, "r.csv").month.tolist() == [*range(1, 13)] * 2


def test_a_quote_that_is_not_closed_does_not_take_in_the_rows_after_it(tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    for rows in ('1999-12-31,"0.1\n2000-12-31,0.2\n', '1999-12-31,"\n2000-12-31,"0.2"\n2001-12-31,0.3\n'):
        path.write_text("date,a\n" + rows)
        with pytest.raises(ValueError):
            apt.read_returns(path)


@pytest.mark.parametrize("form", ["{y}Q{q}", "{y}q{q}", "{y}-Q{q}", "{q}Q{y}"])
def test_quarters_are_read_in_every_form_that_names_them(form: str) -> None:
    quarters = pd.Index([form.format(y=y, q=q) for y in range(2000, 2004) for q in (1, 2, 3, 4)])
    dates = data._dates(pd, quarters, "r.csv")
    assert dates.to_period("Q").equals(pd.period_range("2000Q1", periods=16, freq="Q"))


def test_a_month_code_is_not_read_as_a_second() -> None:
    with pytest.raises(ValueError, match="cannot read the dates"):
        data._dates(pd, pd.Index(["M1 2000", "M2 2000", "M3 2000"]), "r.csv")
    assert data._dates(pd, pd.Index(["2000-01-31 16:00", "2000-02-29 16:00"]), "r.csv").hour.tolist() == [
        16,
        16,
    ]
