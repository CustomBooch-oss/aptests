"""``check_data``: problems found before any test is run."""

from __future__ import annotations

import warnings
from pathlib import Path

import independent
import numpy as np
import pandas as pd
import polars as pl
import pytest

import aptests as apt
import aptests._dates as _dates
import aptests.check as check

MONTHS = pd.date_range("2000-01-31", periods=240, freq=pd.offsets.MonthEnd())


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean monthly excess returns of 6 test assets and 3 factors, dated at month ends."""
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 3))
    r = f @ rng.uniform(0.5, 1.5, (3, 6)) + 0.02 * rng.standard_normal((240, 6))
    return pd.DataFrame(r, MONTHS, list("ABCDEF")), pd.DataFrame(f, MONTHS, ["Mkt", "SMB", "HML"])


def _month_start(x: pd.DataFrame) -> pd.DataFrame:
    return x.set_axis(x.index.to_period("M").to_timestamp())


def test_check_data_finds_nothing_wrong_with_clean_data() -> None:
    r, f = _frames()
    for a, b in [(r, f), (r.to_numpy(), f.to_numpy()), (pl.from_pandas(r), pl.from_pandas(f))]:
        res = apt.check_data(a, b)
        assert res.ok and res.issues == () and (res.nobs, res.n_complete) == (240, 240)
        np.testing.assert_allclose(res.means, np.r_[r.mean(), f.mean()])
        np.testing.assert_allclose(res.volatilities, np.r_[r.std(), f.std()])
        assert set(res.refused) == {
            "giglio_liao_xiu",
            "giglio_xiu",
            "supervised_pca",
            "omitted_factor_check",
            "four_split",
        }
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
    assert res.ok and res.refused["grs"].startswith("grs needs T - K - N >= 1; got T=60, K=2, N=80")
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
    assert needed - set(check._FUNCTIONS) == {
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


def test_check_data_pairs_row_numbers_and_multi_indexes_by_position() -> None:
    r, f = _frames()
    for index in (
        pd.RangeIndex(1900, 2140),  # rows 1900 to 2139 of a longer frame
        pd.MultiIndex.from_product([range(2000, 2020), range(1, 13)]),
    ):
        assert apt.check_data(r.set_axis(index), f.set_axis(index)).nobs == 240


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
        _dates.parse_dates(pd, pd.Index(quarters), "r.csv")
    for form in ("{}m{}", "{}M{:02d}", "{}-M{:02d}"):  # Stata, EViews and SDMX
        months = pd.Index([form.format(y, m) for y in (1980, 1981) for m in range(1, 13)])
        assert _dates.parse_dates(pd, months, "r.csv").month.tolist() == [*range(1, 13)] * 2


def test_dates_of_different_types_are_an_issue() -> None:
    """The tests refuse them, and check_data found nothing."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2001-01-31", periods=60, freq=pd.offsets.MonthEnd())
    f = pd.DataFrame(0.04 * rng.standard_normal((60, 1)), dates)
    r = pd.DataFrame(f.to_numpy() + 0.02 * rng.standard_normal((60, 3)), dates.strftime("%Y-%m-%d"))
    assert any("of different types" in issue for issue in apt.check_data(r, f).issues)
    assert not apt.check_data(*apt.align(r, f)).issues


def _one(change) -> list[str]:
    r, f = _frames()
    change(r)
    return [x for x in apt.check_data(r, f).issues if "missing values: " not in x]


def test_a_change_of_units_within_the_sample_is_reported() -> None:
    for part in (slice(0, 40), slice(0, 120), slice(130, None), slice(215, None)):

        def change(r: pd.DataFrame, part: slice = part) -> None:
            r.iloc[part, [1, 3]] *= 100

        (issue,) = _one(change)
        assert "columns 'B' and 'D' have values that are over ten times as large in one part" in issue
    assert _one(lambda r: None) == []


@pytest.mark.parametrize(("value", "found"), [(-1.5, 1), (12.0, 1), (-1.0, 0), (3.0, 0)])
def test_impossible_returns_are_reported_and_large_ones_are_not(value: float, found: int) -> None:
    def change(r: pd.DataFrame) -> None:
        r.iloc[5, 1] = value

    issues = _one(change)
    assert len(issues) == found and all("'B' has values below -1 or above 10" in x for x in issues)


def test_calm_daily_returns_in_percent_are_not_called_impossible() -> None:
    r, f = _frames()
    calm = r * 4  # typically 0.15 a day
    calm.iloc[5, 1] = -1.5
    assert not any("below -1" in x for x in apt.check_data(calm, f).issues)


@pytest.mark.parametrize(("periods", "found"), [(11, 0), (12, 1), (40, 1)])
def test_values_that_stand_still_are_reported(periods: int, found: int) -> None:
    def change(r: pd.DataFrame) -> None:
        r.iloc[50 : 50 + periods, 0] = 0.0

    issues = _one(change)
    assert len(issues) == found and all("'A' has values that stand still" in x for x in issues)


def test_a_risk_free_rate_that_stands_still_is_no_issue() -> None:
    r, f = _frames()
    rate = np.repeat([0.001, 0.002, 0.003, 0.002], 60)
    assert apt.check_data(r, f.assign(bills=rate)).issues == ()


@pytest.mark.parametrize("name", ["RF", "rf", "Risk-Free"])
def test_a_risk_free_rate_among_the_factors_or_test_assets_is_reported(name: str) -> None:
    r, f = _frames()
    rate = 0.002 + 0.001 * np.random.default_rng(1).standard_normal(len(f))
    with_rate = f.assign(**{name: rate})
    for factors in (with_rate, pl.from_pandas(with_rate)):
        (issue,) = apt.check_data(r.to_numpy(), factors).issues
        assert f"column '{name}' looks like the risk-free rate" in issue
    (issue,) = apt.check_data(r.assign(**{name: rate}), f).issues
    assert issue.startswith(f"test_assets: column '{name}' looks like the risk-free rate")
    assert apt.check_data(r, f.rename(columns={f.columns[0]: "Mkt-RF"})).ok
    assert apt.check_data(r.rename(columns={r.columns[0]: name}), f).ok  # the stock with the ticker RF
    assert not apt.check_data(pd.Series(rate, f.index, name=name), f).ok  # nothing to compare with


def test_a_mistyped_value_is_reported_with_its_row_and_ordinary_extremes_are_not() -> None:
    rng = np.random.default_rng(0)
    f = 0.04 * rng.standard_normal((240, 1))
    r = f + 0.02 * rng.standard_t(4, (240, 5))
    assert not apt.check_data(r, f).issues
    r[17, 2] = 4.12  # 4.12% typed without its decimals
    (issue,) = apt.check_data(r, f).issues
    assert "column 2 has the value 4.12 in row 17" in issue and "typing error" in issue
    r[18, 3] = -0.99999 * 5  # below a loss of 100%: reported as impossible, not twice
    assert sum("typing error" in x for x in apt.check_data(r, f).issues) == 1


def test_missing_returns_point_to_the_functions_that_keep_them() -> None:
    r, f = independent.panel(0, 120, 25, 2)
    r[:70, 3] = np.nan
    assert "keep them all with unbalanced=True" in str(apt.check_data(r, f))
    for call in (apt.fama_macbeth, apt.giglio_liao_xiu):
        with pytest.raises(ValueError, match="or keep them with unbalanced=True"):
            call(r, f)
    with pytest.raises(ValueError, match=r"or pass dropna=True$"):
        apt.grs(r, f)
    r[:60, 3] = 0.01 * np.random.default_rng(0).standard_normal(60)
    assert "unbalanced" not in str(apt.check_data(r, f))


def test_a_risk_free_rate_among_the_factors_gives_one_warning_for_each_call() -> None:
    rng = np.random.default_rng(0)
    f = pd.DataFrame(0.04 * rng.standard_normal((120, 2)), columns=["Mkt", "RF"])
    r = 0.004 + f.to_numpy() @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((120, 8))
    calls = (
        lambda x: apt.grs(r, x),
        lambda x: apt.fama_macbeth(r, factors=x),
        lambda x: apt.evaluate(r, x),
        lambda x: apt.advise(r, x, traded=True),
        lambda x: apt.compare_models(r, {"one": x[["Mkt"]], "two": x}),
        lambda x: apt.out_of_sample(r, {"two": x}),
        lambda x: apt.rsquared_test(r, x[["Mkt"]], x),
        lambda x: apt.premia_confidence_set(r, x.iloc[:, 1:], np.linspace(-0.01, 0.01, 3)),
        lambda x: apt.grs(r, x.iloc[:, 1]),
    )
    for call in calls:
        with pytest.warns(UserWarning, match="a column 'RF'") as caught:
            call(f)
        assert len(caught) == 1 and caught[0].filename == __file__
        call(f.rename(columns={"RF": "SMB"}))  # warnings are errors in this suite
    assert any("'RF'" in issue for issue in apt.check_data(r, f).issues)
    with pytest.warns(UserWarning, match="'RF'"):
        advice = apt.advise(r, f, traded=True)
    advice.run()
