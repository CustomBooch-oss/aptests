"""Portfolio sorts, the monotonicity test and characteristic premia."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from independent import characteristic_regressions, monotonicity, sorted_portfolios

import aptests as apt
from aptests import _bootstrap, characteristics


def _stocks(seed: int = 0, t: int = 30, n: int = 80, k: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns, characteristics and market values with missing values; the first characteristic is priced."""
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((t, n, k))
    r = 0.01 + 0.1 * rng.standard_normal((t, n))
    r[1:] += 0.02 * c[:-1, :, 0]
    value = np.exp(rng.standard_normal((t, n)))
    r[rng.random((t, n)) < 0.05] = np.nan
    c[rng.random((t, n, k)) < 0.05] = np.nan
    value[rng.random((t, n)) < 0.05] = np.nan
    return r, c, value


def _long(x: np.ndarray, name: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
    out = pd.DataFrame(x, dates, [f"s{i}" for i in range(x.shape[1])]).rename_axis("date").reset_index()
    return out.melt("date", var_name="asset", value_name=name).dropna()


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("marked", [False, True])
def test_sorted_portfolios_equal_a_version_written_stock_by_stock(weighted: bool, marked: bool) -> None:
    r, c, value = _stocks()
    options = {
        "market_values": value if weighted else None,
        "breakpoint_stocks": np.random.default_rng(1).random(r.shape) < 0.4 if marked else None,
    }
    got = apt.sort_portfolios(r, c[:, :, 0], n_portfolios=5, **options)
    expected = sorted_portfolios(r, c[:, :, 0], 5, *options.values())
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_long_frames_give_the_same_portfolios_as_arrays() -> None:
    r, c, value = _stocks()
    big = value > 1
    dates = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    frames = [_long(x, name, dates) for x, name in ((r, "ret"), (c[:, :, 0], "size"), (value, "me"))]
    marks = _long(np.where(np.isfinite(value), big, np.nan), "nyse", dates)
    marks["nyse"] = marks["nyse"].astype(bool)
    expected = apt.sort_portfolios(r, c[:, :, 0], n_portfolios=5, market_values=value, breakpoint_stocks=big)
    shuffled = [x.sample(frac=1, random_state=0) for x in (*frames, marks)]
    for convert in (lambda x: x, lambda x: pl.DataFrame({c: x[c].to_list() for c in x})):
        ret, size, me, nyse = map(convert, shuffled)
        got = apt.sort_portfolios(ret, size, n_portfolios=5, market_values=me, breakpoint_stocks=nyse)
        np.testing.assert_allclose(got.to_numpy(), expected, rtol=1e-12)
        assert list(got.columns) == ["1", "2", "3", "4", "5"] and len(got) == len(r) - 1


def test_ties_go_to_the_lower_portfolio_and_empty_portfolios_are_refused() -> None:
    c = np.tile([1.0, 2.0, 3.0, 4.0, 5.0], (2, 1))  # the median is 3
    r = np.array([[0.0] * 5, [0.01, 0.02, 0.03, 0.04, 0.06]])
    np.testing.assert_allclose(apt.sort_portfolios(r, c, n_portfolios=2), [[0.02, 0.05]])
    with pytest.raises(ValueError, match="portfolio 2 of 2 has no stock at the end of period 0"):
        apt.sort_portfolios(r, np.ones_like(c), n_portfolios=2)
    with pytest.raises(ValueError, match="no stock to take the breakpoints from in period 0"):
        apt.sort_portfolios(r, c, n_portfolios=2, breakpoint_stocks=np.zeros(c.shape, dtype=bool))


@pytest.mark.parametrize("stocks", [91, 171, 181])
@pytest.mark.parametrize("kind", ["distinct", "tied", "marked"])
def test_a_stock_equal_to_a_breakpoint_goes_to_the_lower_portfolio(stocks: int, kind: str) -> None:
    # np.quantile rounds the 70% breakpoint of 1, ..., 91, which is 64, to 63.99999999999999
    size = np.random.default_rng(0).permutation(np.arange(1.0, stocks + 1))
    marked = None
    if kind == "tied":
        size = np.append(np.ceil(size / 2), stocks)  # pairs of equal stocks
        marked = np.tile(np.arange(stocks + 1) < stocks, (2, 1))
    elif kind == "marked":  # stocks between the marked ones, and beyond them
        size = np.append(size, np.arange(0.5, stocks + 1))
        marked = np.tile(np.arange(len(size)) < stocks, (2, 1))
    c = np.tile(size, (2, 1))
    returns = np.vstack([np.zeros(len(size)), size / 1000])  # a stock in another portfolio changes the means
    got = apt.sort_portfolios(returns, c, breakpoint_stocks=marked)
    np.testing.assert_allclose(got, sorted_portfolios(returns, c, 10, marked=marked), rtol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 5, 10, 25])
def test_breakpoints_equal_numpys_quantiles_up_to_rounding(n: int) -> None:
    rng = np.random.default_rng(n)
    for size in (1, 2, 7, 26, 200):
        x = rng.standard_normal(size)
        expected = np.quantile(x, np.arange(1, n) / n)
        np.testing.assert_allclose(characteristics._breakpoints(x, n), expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"n_portfolios": 1}, "n_portfolios must be at least 2"),
        ({"market_values": np.ones((3, 3))}, "market_values must have the shape of returns"),
        ({"market_values": -np.ones((30, 80))}, "market_values must not be negative"),
        ({"breakpoint_stocks": np.ones((30, 80))}, "breakpoint_stocks must hold true and false"),
    ],
)
def test_sort_portfolios_refuses_options_it_cannot_use(change: dict, message: str) -> None:
    r, c, _ = _stocks()
    with pytest.raises(ValueError, match=message):
        apt.sort_portfolios(r, c[:, :, 0], **change)


def test_stock_returns_with_codes_and_frames_mixed_with_arrays_are_refused() -> None:
    r, c, value = _stocks()
    dates = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    frames = _long(r, "ret", dates), _long(c[:, :, 0], "size", dates)
    with pytest.raises(TypeError, match="market_values as a long frame"):
        apt.sort_portfolios(*frames, market_values=value)
    with pytest.raises(TypeError, match="both as long frames"):
        apt.sort_portfolios(frames[0], c[:, :, 0])
    with pytest.raises(ValueError, match="characteristic must have one column besides"):
        apt.sort_portfolios(frames[0], frames[1].assign(other=1.0))
    r[3, 7] = -99.0
    for call in (lambda: apt.sort_portfolios(r, c[:, :, 0]), lambda: apt.characteristic_premia(r, c)):
        with pytest.raises(ValueError, match="returns of stock 7"):
            call()


@pytest.mark.parametrize("method", ["conservative", "patton_timmermann"])
@pytest.mark.parametrize("increasing", [True, False])
def test_monotonicity_test_equals_a_version_written_from_the_papers(method: str, increasing: bool) -> None:
    rng = np.random.default_rng(2)
    x = 0.002 * np.arange(5) + 0.02 * rng.standard_normal((150, 5))
    got = apt.monotonicity_test(x, method=method, increasing=increasing, lags=3, bootstrap=199, rng=5)
    rows = _bootstrap.Resamples(150, 199, 3, np.random.default_rng(5), 2)
    stat, p = monotonicity(x if increasing else -x, rows, method == "conservative")
    assert got.statistic == pytest.approx(stat, rel=1e-10) and got.pvalue == pytest.approx(p)


def test_monotonicity_test_finds_a_steady_rise_and_not_one_with_a_flat_step() -> None:
    noise = 0.01 * np.random.default_rng(3).standard_normal((600, 5))
    steady, flat = noise + 0.003 * np.arange(5), noise + np.array([0, 0.003, 0.006, 0.006, 0.009])
    assert apt.monotonicity_test(steady, rng=0).pvalue < 0.01
    assert apt.monotonicity_test(-steady, increasing=False, rng=0).pvalue < 0.01
    assert apt.monotonicity_test(flat, rng=0).pvalue > 0.1
    assert apt.sharpe_ratio(flat[:, 4] - flat[:, 0]).pvalues()[0] < 0.01
    with pytest.raises(ValueError, match="differ by a constant"):
        apt.monotonicity_test(np.column_stack([noise[:, 0], noise[:, 0] + 0.01]), rng=0)
    with pytest.raises(ValueError, match="at least two portfolios"):
        apt.monotonicity_test(noise[:, 0])
    with pytest.raises(ValueError, match="method must be"):
        apt.monotonicity_test(noise, method="cons")


def test_monotonicity_test_refuses_what_cannot_be_returns_as_other_functions_do() -> None:
    x = 0.004 * np.arange(5) + 0.02 * np.random.default_rng(0).standard_normal((240, 5))
    code, percent = x.copy(), x.copy()
    code[7, 2] = -99.99
    percent[:, 2] *= 100
    for bad, message in (
        (code, "column 2 has a value such as -99.99"),
        (100 * np.cumprod(1 + x, axis=0), "looks like prices or index levels"),
        (percent, "column 2 looks like returns in percent"),
        (np.vstack([x, x]), "same values in every column of returns;"),
    ):
        with pytest.raises(ValueError, match=message):
            apt.monotonicity_test(bad, rng=0)
    for same in (100 * x, 1 + x):  # in percent, and gross returns
        assert apt.monotonicity_test(same, rng=0).pvalue == apt.monotonicity_test(x, rng=0).pvalue


@pytest.mark.parametrize("lags", [0, 3])
def test_characteristic_premia_equal_an_independent_version_and_linearmodels(lags: int) -> None:
    linearmodels = pytest.importorskip("linearmodels")
    r, c, _ = _stocks(4)
    got = apt.characteristic_premia(r, c, lags=lags)
    expected = characteristic_regressions(r, c, lags)
    np.testing.assert_allclose(got.premia, expected["premia"], rtol=1e-10)
    np.testing.assert_allclose(got.cov["fama_macbeth"], expected["cov"], rtol=1e-9)
    assert got.mean_rsquared == pytest.approx(expected["rsquared"], rel=1e-10)
    assert (got.nobs, got.lags) == (len(r) - 1, lags)

    index = pd.MultiIndex.from_product([range(r.shape[1]), range(len(r) - 1)])
    frame = pd.DataFrame({"y": r[1:].T.ravel(), "const": 1.0}, index)
    frame["a"], frame["b"] = c[:-1, :, 0].T.ravel(), c[:-1, :, 1].T.ravel()
    frame = frame.dropna()
    fit = linearmodels.FamaMacBeth(frame["y"], frame[["const", "a", "b"]]).fit(
        cov_type="kernel", bandwidth=lags, debiased=False
    )
    np.testing.assert_allclose(got.premia, fit.params, rtol=1e-10)
    np.testing.assert_allclose(got.std_errors(), fit.std_errors, rtol=1e-9)


def test_characteristic_premia_refuse_values_too_large_or_small_to_square() -> None:
    r, c, _ = _stocks()
    base = apt.characteristic_premia(r, c)
    for scale in (1e-90, 1e90):
        got = apt.characteristic_premia(r, scale * c)
        assert got.premia * [1, scale, scale] == pytest.approx(base.premia)
        assert got.tstats() == pytest.approx(base.tstats())
    for scale, word in ((1e-200, "small"), (1e200, "large")):
        with pytest.raises(
            ValueError, match=f"characteristic 1: the largest value is .* too {word} to compute"
        ):
            apt.characteristic_premia(r, c * [1, scale])
        with pytest.raises(ValueError, match=f"returns: the largest value is .* too {word} to compute"):
            apt.characteristic_premia(r * scale, c)


def test_characteristic_premia_from_frames_and_automatic_lags() -> None:
    r, c, _ = _stocks(5)
    dates = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    long = _long(c[:, :, 0], "size", dates).merge(_long(c[:, :, 1], "value", dates), how="outer")
    got = apt.characteristic_premia(_long(r, "ret", dates), long, lags="auto")
    expected = apt.characteristic_premia(r, c, lags="auto")
    np.testing.assert_allclose(got.premia, expected.premia, rtol=1e-10)
    assert got.names == ["const", "size", "value"] and isinstance(got.lags, int)
    assert "size" in str(got) and list(got.to_frame("fama_macbeth").index) == got.names
    assert got.conf_int(fixed_b=True).shape == (3, 2)
    assert apt.characteristic_premia(r, c, lags="andrews").lags == "andrews"


def test_characteristic_premia_do_not_lose_digits_with_a_large_level_and_name_a_bad_period() -> None:
    r, c, _ = _stocks(6)
    moved = c * [1.0, 1e-3] + [0.0, 1e4]
    a, b = apt.characteristic_premia(r, c), apt.characteristic_premia(r, moved)
    np.testing.assert_allclose(b.premia[1:] * [1.0, 1e-3], a.premia[1:], rtol=1e-6)
    np.testing.assert_allclose(b.tstats()[1:], a.tstats()[1:], rtol=1e-6)
    c[7, :, 1] = 2.0
    with pytest.raises(ValueError, match=r"period 7 .* characteristics column 1 is constant"):
        apt.characteristic_premia(r, c)
    c[7, 3:] = np.nan
    with pytest.raises(ValueError, match=r"period 7 .* has . stocks"):
        apt.characteristic_premia(r, c)


def _stock_panel(t: int = 6, n: int = 9, k: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Stock returns and characteristics with missing values and tied characteristics."""
    rng = np.random.default_rng(31)
    r = 0.01 + 0.1 * rng.standard_normal((t, n))
    c = rng.integers(0, 4, (t, n, k)).astype(float)  # few values, so many ties
    r[2, 3] = c[1, 5, 0] = c[4, 0, 1] = np.nan
    return r, c


def _stock_names(months: int = 24) -> tuple[np.ndarray, np.ndarray, pd.PeriodIndex]:
    """Returns of 12 stocks that last month's characteristic predicts, the characteristic, and the dates."""
    rng = np.random.default_rng(0)
    c = rng.standard_normal((months, 12))
    r = 0.01 * rng.standard_normal((months, 12))
    r[1:] += 0.03 * c[:-1]
    return r, c, pd.period_range("2000-08", periods=months, freq="M")


def _long_frame(x: np.ndarray, dates, name: str, ids=None) -> pd.DataFrame:
    n = x.shape[1]
    ids = range(n) if ids is None else ids
    return pd.DataFrame(
        {"date": np.repeat(np.asarray(dates, dtype=object), n), "asset": [*ids] * len(x), name: x.ravel()}
    )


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
    w = characteristics._rank_weights(c[:-1, :, 0], np.isfinite(r[1:]))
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


@pytest.mark.parametrize("value", [np.nan, 1.0])
def test_a_period_in_which_nobody_differs_in_a_characteristic_is_refused_not_zero(value: float) -> None:
    """Zeros for the years before a characteristic starts looked like returns to whatever came next."""
    r, c = _stock_panel()
    c[2, :, 1] = value
    with pytest.raises(
        ValueError, match=r"characteristic 1 is missing or the same at the end of period 2 .*1 such"
    ):
        apt.characteristic_portfolios(r, c)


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


@pytest.mark.parametrize("style", ["%m/%Y", "%b %Y", "%Y-%m", "%m/%d/%Y"])
def test_characteristic_portfolios_order_text_dates_by_time(style: str) -> None:
    r, c, months = _stock_names()
    text = [d.to_timestamp(how="end").strftime(style) for d in months]
    out = apt.characteristic_portfolios(_long_frame(r, text, "ret"), _long_frame(c, text, "size"))
    np.testing.assert_allclose(out["size"], apt.characteristic_portfolios(r, c[:, :, None])[:, 0])
    assert out.index.is_monotonic_increasing and out["size"].mean() > 0.015


def test_characteristic_portfolios_refuse_unmatched_assets_and_missing_codes_and_take_nullable_columns() -> (
    None
):
    r, c, months = _stock_names()
    days = months.to_timestamp()
    size = _long_frame(c, days, "size")
    with pytest.raises(ValueError, match="share no asset"):
        apt.characteristic_portfolios(_long_frame(r, days, "ret", [str(i) for i in range(12)]), size)
    coded = r.copy()
    coded[3, 2] = -99.99
    with pytest.raises(ValueError, match=r"stock 2 .* hold a code for a missing value"):
        apt.characteristic_portfolios(_long_frame(coded, days, "ret"), size)
    gaps = _long_frame(r, days, "ret").drop(index=[30, 31])
    expected = apt.characteristic_portfolios(gaps, size)
    nullable = apt.characteristic_portfolios(
        gaps.astype({"ret": "Float64"}), size.astype({"size": "Float64"})
    )
    pd.testing.assert_frame_equal(nullable, expected)
    late = apt.characteristic_portfolios(
        _long_frame(r[4:], days[4:], "ret"), size
    )  # characteristics from before
    np.testing.assert_allclose(late["size"], apt.characteristic_portfolios(r, c[:, :, None])[3:, 0])


def test_characteristic_portfolios_take_dates_of_every_type() -> None:
    r, c, months = _stock_names()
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
        out = apt.characteristic_portfolios(_long_frame(r, first, "ret"), _long_frame(c, second, "size"))
        np.testing.assert_allclose(out["size"], expected)
    typed = _long_frame(c, months, "size").astype(
        {"date": "period[M]"}
    )  # Period objects against a Period column
    out = apt.characteristic_portfolios(_long_frame(r, months, "ret"), typed)
    np.testing.assert_allclose(out["size"], expected)
    frames = [_long_frame(x, text, n).astype({"date": "category"}) for x, n in ((r, "ret"), (c, "size"))]
    np.testing.assert_allclose(apt.characteristic_portfolios(*frames)["size"], expected)
    gap = _long_frame(r, text, "ret")
    gap.loc[100, "date"] = None
    with pytest.raises(ValueError, match="returns: the date is missing in row 100"):
        apt.characteristic_portfolios(gap, _long_frame(c, text, "size"))


def test_text_dates_against_integer_dates_are_explained() -> None:
    r, c, months = _stock_names()
    numbers = (months.year * 100 + months.month).astype("int64")
    with pytest.raises(TypeError, match="date columns of returns and characteristics are of different types"):
        apt.characteristic_portfolios(
            _long_frame(r, [str(m) for m in months], "ret"),
            _long_frame(c, numbers, "size").astype({"date": "int64"}),
        )


@pytest.mark.parametrize("library", [pd, pl])
def test_a_missing_asset_name_is_refused_not_dropped(library) -> None:
    names = [None if (t, i) == (1, 2) else f"s{i}" for t in range(4) for i in range(5)]
    long = {"date": np.repeat([1, 2, 3, 4], 5), "asset": names, "x": np.arange(20.0)}
    clean = {**long, "asset": [f"s{i}" for t in range(4) for i in range(5)]}
    for r, c in ((long, clean), (clean, long)):
        with pytest.raises(ValueError, match="the asset is missing in row 7"):
            apt.characteristic_portfolios(library.DataFrame(r), library.DataFrame(c))


def test_a_stock_with_a_market_value_of_zero_is_not_held() -> None:
    r = np.array([[0.0] * 4, [0.01, 0.02, 0.03, np.nan]])
    c = np.tile([1.0, 2.0, 3.0, 4.0], (2, 1))
    value = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    np.testing.assert_allclose(
        apt.sort_portfolios(r, c, n_portfolios=2, market_values=value), [[0.015, 0.03]]
    )
    value[0, 0] = 0.0
    np.testing.assert_allclose(apt.sort_portfolios(r, c, n_portfolios=2, market_values=value), [[0.02, 0.03]])
    value[0, 2] = 0.0  # the only stock of the second portfolio with a return
    with pytest.raises(ValueError, match="portfolio 2 of 2 has no stock"):
        apt.sort_portfolios(r, c, n_portfolios=2, market_values=value)


def test_characteristic_premia_take_the_fewest_stocks_and_equal_returns() -> None:
    r = np.array([[0.0] * 3, [0.01, 0.03, 0.04], [0.02] * 3, [0.05, 0.01, 0.03]])
    c = np.tile([1.0, 2.0, 4.0], (4, 1))[:, :, None]
    got = apt.characteristic_premia(r, c)
    assert got.names == ["const", "characteristic_0"] and list(got.n_stocks) == [3, 3, 3]
    np.testing.assert_allclose(got.slopes[1], [0.02, 0.0], atol=1e-15)
    fits = [np.corrcoef(row, c[0, :, 0])[0, 1] ** 2 for row in (r[1], r[3])]
    assert got.mean_rsquared == pytest.approx(sum(fits) / 3)  # nothing to explain in the second


def test_stock_panels_of_other_shapes_are_refused() -> None:
    r, c, _ = _stocks()
    with pytest.raises(ValueError, match="at least two periods"):
        apt.sort_portfolios(r[:1], c[:1, :, 0])
    with pytest.raises(ValueError, match="periods x stocks x characteristics"):
        apt.characteristic_premia(r, c[:, :, 0])
    with pytest.raises(ValueError, match="periods x stocks x characteristics"):
        apt.characteristic_premia(r, c[:, :, :0])
    dates = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    with pytest.raises(TypeError, match="both as long frames"):
        apt.characteristic_premia(r, _long(c[:, :, 0], "size", dates))


def test_dates_and_stocks_can_be_index_levels() -> None:
    r, c, _ = _stocks()
    dates = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    ret, size = _long(r, "ret", dates), _long(c[:, :, 0], "size", dates)
    expected = apt.sort_portfolios(ret, size, n_portfolios=5)
    for keys in (["date", "asset"], ["asset", "date"], ["date"], ["asset"]):
        pd.testing.assert_frame_equal(
            apt.sort_portfolios(ret.set_index(keys), size.set_index(keys), n_portfolios=5), expected
        )


def test_returns_and_characteristics_dated_at_other_days_of_the_month_are_refused() -> None:
    r, c, _ = _stocks()
    end = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    start = end - pd.offsets.MonthBegin()
    for call in (apt.sort_portfolios, apt.characteristic_portfolios, apt.characteristic_premia):
        with pytest.raises(ValueError, match="share no date, such as 2001-01-31"):
            call(_long(r, "ret", end), _long(c[:, :, 0], "size", start))


@pytest.mark.parametrize("stocks", [3, 80])
@pytest.mark.parametrize("day", ["2002-03-15", "2002-04-02"])
def test_a_delisting_dated_within_the_month_is_refused_not_taken_for_a_period(stocks: int, day: str) -> None:
    """It gave a period of its own, and the return of the month became zero."""
    r, c, _ = _stocks(n=stocks)
    dates = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    ret, size = _long(r, "ret", dates), _long(c[:, :, 0], "size", dates)
    late = ret[ret["date"] == "2002-03-31"].index[0]
    assert len(apt.characteristic_portfolios(ret, size)) == len(r) - 1
    ret.loc[late, "date"] = pd.Timestamp(day)
    for call in (apt.characteristic_portfolios, apt.sort_portfolios, apt.characteristic_premia):
        with pytest.raises(ValueError, match=rf"returns has 1 stock on {day}, against \d+ on a date near it"):
            call(ret, size)


@pytest.mark.parametrize("kind", ["int64", "float64", "object"])
def test_two_dates_in_one_month_are_refused_also_when_dates_are_numbers(kind: str) -> None:
    """With dates such as 20020331 a split month counted as two periods, without a message."""
    r, c, _ = _stocks(n=80)
    dates = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    ret, size = _long(r, "ret", dates), _long(c[:, :, 0], "size", dates)
    split = pd.Timestamp("2002-03-28")
    half = (ret["date"] == "2002-03-31") & ret["asset"].isin([f"s{i}" for i in range(40)])
    early = ret.assign(date=ret["date"].where(~half, split))
    both = pd.concat([size, size[size["date"] == "2002-03-31"].assign(date=split)])

    def numbers(x: pd.DataFrame) -> pd.DataFrame:
        return x.assign(date=x["date"].dt.strftime("%Y%m%d").astype("int64").astype(kind))

    for call in (apt.characteristic_portfolios, apt.sort_portfolios, apt.characteristic_premia):
        same = [call(ret, size), call(numbers(ret), numbers(size))]  # one date a month
        np.testing.assert_array_equal(*(getattr(x, "premia", x) for x in same))
        with pytest.raises(ValueError, match=r"returns has \d+ stocks on 20020(328|331).* on a date near it"):
            call(numbers(early), numbers(both))


def test_stocks_can_enter_and_leave_quickly_and_periods_can_be_days_or_years() -> None:
    rng = np.random.default_rng(3)
    r, c = 0.1 * rng.standard_normal((40, 200)), rng.standard_normal((40, 200))
    for t in range(40):
        r[t, 5 * (t + 1) :] = np.nan  # from 5 stocks to 200
    for freq in (pd.offsets.MonthEnd(), pd.offsets.BDay(), pd.offsets.YearEnd(), pd.offsets.Week()):
        dates = pd.date_range("1960-01-29", periods=40, freq=freq)
        for step in (1, -1):  # and back
            got = apt.characteristic_portfolios(_long(r[::step], "ret", dates), _long(c, "size", dates))
            np.testing.assert_allclose(
                got.to_numpy(), apt.characteristic_portfolios(r[::step], c[:, :, None]), atol=1e-12
            )


@pytest.mark.parametrize("code", characteristics._CODES)
def test_codes_for_missing_characteristics_are_refused_unless_other_values_are_near(
    code: float,
) -> None:
    """Stocks with -999 ranked lowest: a premium of 0.4% a month became zero."""
    r, c, _ = _stocks()
    coded = np.where(np.isnan(c), code, c)
    with pytest.raises(ValueError, match=r"characteristic has the value -.* a code for a missing value"):
        apt.sort_portfolios(r, coded[:, :, 0])
    for call in (apt.characteristic_portfolios, apt.characteristic_premia):
        with pytest.raises(ValueError, match="characteristic 0 has the value -"):
            call(r, coded)
    earnings = -0.5 * code * c  # earnings in millions, say, where -999 is a value like others
    earnings[3, 5, 0] = code
    assert np.isfinite(apt.characteristic_premia(r, earnings).premia).all()


def test_market_values_on_other_dates_and_wide_frames_are_explained() -> None:
    r, c, value = _stocks()
    dates = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    ret, size = _long(r, "ret", dates), _long(c[:, :, 0], "size", dates)
    june = _long(value, "me", dates)
    june = june[june["date"].dt.month == 6]
    with pytest.raises(ValueError, match=r"market_values has no value .* on 2001-01-31 \(\d+ such dates\)"):
        apt.sort_portfolios(ret, size, market_values=june)
    wide = pd.DataFrame(r, dates)
    with pytest.raises(ValueError, match=r"neither a column 'date' nor 'asset'.*to_numpy"):
        apt.sort_portfolios(wide, pd.DataFrame(c[:, :, 0], dates))


def test_the_codes_for_missing_characteristics_are_all_negative_runs_of_nines() -> None:
    assert len(characteristics._CODES) == 10
    assert all(c < 0 and set(f"{-c:.10g}") <= {"9", "."} for c in characteristics._CODES)


def test_a_lone_date_is_named_whether_it_comes_before_or_after_the_full_one() -> None:
    r, c, _ = _stocks()
    dates = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    ret, size = _long(r, "ret", dates), _long(c[:, :, 0], "size", dates)
    for full in (dates[5], dates[-1]):  # the second of the two dates of the month is the full one
        few = ret.copy()
        few.loc[few.index[few["date"] == full][0], "date"] = full.replace(day=3)
        with pytest.raises(ValueError, match=f"returns has 1 stock on {full.replace(day=3):%Y-%m-%d}"):
            apt.sort_portfolios(few, size)
    first = ret.copy()  # and here the first one
    first["date"] = first["date"].where(first["date"] != dates[5], dates[5].replace(day=10))
    first.loc[first.index[first["date"] == dates[5].replace(day=10)][0], "date"] = dates[5]
    with pytest.raises(ValueError, match=f"returns has 1 stock on {dates[5]:%Y-%m-%d}"):
        apt.sort_portfolios(first, size)


def test_characteristics_can_start_before_the_returns() -> None:
    r, c, _ = _stocks()
    dates = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    size = _long(c[:, :, 0], "size", dates)
    got = apt.sort_portfolios(_long(r[1:], "ret", dates[1:]), size, n_portfolios=4)
    r[0] = np.nan
    np.testing.assert_allclose(got.to_numpy(), apt.sort_portfolios(r, c[:, :, 0], n_portfolios=4))
    assert got.index[0] == dates[1]


def test_market_values_must_cover_every_date_but_the_last() -> None:
    r, c, value = _stocks()
    dates = pd.date_range("2001-01-31", periods=len(r), freq=pd.offsets.MonthEnd())
    ret, size = _long(r, "ret", dates), _long(c[:, :, 0], "size", dates)
    caps = _long(value, "cap", dates)
    expected = apt.sort_portfolios(ret, size, market_values=caps)
    without_last = apt.sort_portfolios(ret, size, market_values=caps[caps["date"] != dates[-1]])
    pd.testing.assert_frame_equal(without_last, expected)
    with pytest.raises(ValueError, match=f"market_values has no value .* on {dates[-2]:%Y-%m-%d}"):
        apt.sort_portfolios(ret, size, market_values=caps[caps["date"] != dates[-2]])


def test_monotonicity_test_takes_nullable_columns_with_missing_values() -> None:
    x = np.random.default_rng(0).normal(0.01, 0.05, (120, 4))
    x[3, 0] = np.nan
    nullable = pd.DataFrame(x).astype("Float64")
    options = {"bootstrap": 99, "rng": 1, "dropna": True}
    assert apt.monotonicity_test(nullable, **options) == apt.monotonicity_test(x, **options)


def test_data_already_matched_with_the_next_return_can_be_moved_back_a_period_as_the_docstring_says() -> None:
    rng = np.random.default_rng(0)
    t, n = 60, 50
    x = rng.standard_normal((t, n))
    r = 0.01 * x + 0.1 * rng.standard_normal((t, n))  # x is known before the period of r
    by_hand = [np.linalg.lstsq(np.column_stack([np.ones(n), x[i]]), r[i], rcond=None)[0] for i in range(t)]
    gap = np.full((1, n), np.nan)
    arrays = apt.characteristic_premia(
        np.concatenate([gap, r]), np.concatenate([x[:, :, None], gap[:, :, None]])
    )
    months = pd.period_range("2010-01", periods=t, freq="M")
    rows = pd.MultiIndex.from_product([months, range(n)], names=["date", "asset"])
    long = pd.DataFrame({"r": r.ravel(), "x": x.ravel()}, index=rows).reset_index()
    characteristics = long[["date", "asset", "x"]]
    frames = apt.characteristic_premia(
        long[["date", "asset", "r"]], characteristics.assign(date=characteristics["date"] - 1)
    )
    for res in (arrays, frames):
        np.testing.assert_allclose(res.premia, np.mean(by_hand, axis=0), rtol=1e-10)
        assert res.nobs == t


def test_characteristics_named_by_numbers_keep_their_own_columns() -> None:
    idx = pd.MultiIndex.from_product([range(3), range(4)], names=["date", "asset"])
    x = np.tile(np.arange(4.0), 3)
    r = pd.DataFrame({"ret": np.tile([0.0, 0.01, 0.02, 0.03], 3)}, index=idx).reset_index()
    c = pd.DataFrame({1: x, 2: -x}, index=idx).reset_index()
    np.testing.assert_allclose(apt.characteristic_portfolios(r, c), [[0.0125, -0.0125]] * 2)
    with pytest.raises(ValueError, match="more than one '1'"):
        apt.characteristic_portfolios(r, c.rename(columns={2: "1"}))
