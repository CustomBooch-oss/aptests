"""Portfolio sorts, the monotonicity test and characteristic premia."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from independent import characteristic_regressions, monotonicity, sorted_portfolios

import aptests as apt
from aptests import _bootstrap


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


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"n_portfolios": 1}, "n_portfolios must be a whole number"),
        ({"n_portfolios": 2.0}, "n_portfolios must be a whole number"),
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
    rows = _bootstrap.block_indices(150, 199, 3, np.random.default_rng(5), 2)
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
