"""What planted errors showed that no other test noticed: small faults were put into the code one at a time,
and these are the behaviours that could break without a test failing."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import mpmath as mp
import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import stats

import aptests as apt
from aptests import _bootstrap, _chi2, _fixed_b, _hac, _inputs, _regression, _sample, identification

RNG = np.random.default_rng(0)
F = 0.005 + 0.04 * RNG.standard_normal((240, 3))
R = F @ RNG.uniform(0.5, 1.5, (3, 10)) + 0.02 * RNG.standard_normal((240, 10))
STOCKS = 0.05 * RNG.standard_normal((30, 40))
SIZE = RNG.standard_normal((30, 40))
MONTHS = pd.date_range("2000-01-31", periods=30, freq=pd.offsets.MonthEnd())


def _long(x: np.ndarray, name: str, dates: Any = MONTHS) -> pd.DataFrame:
    n = x.shape[1]
    return pd.DataFrame({"date": np.repeat(dates, n), "asset": np.tile(range(n), len(x)), name: x.ravel()})


def _with(x: np.ndarray, value: float) -> np.ndarray:
    out = x.copy()
    out[2, 3] = value
    return out


@pytest.mark.parametrize("expanding", [False, True])
def test_out_of_sample_with_nearly_collinear_factors_equals_a_loop_over_the_windows(expanding: bool) -> None:
    # too close to collinear for the moving sums, so that every window is fitted on its own
    f = F.copy()
    f[:, 2] = f[:, 0] + 0.01 * f[:, 2]
    res = apt.out_of_sample(R, {"model": f}, window=60, expanding=expanding)
    fitted, predicted, portfolio = [], [], []
    for t in range(60, 240):
        rows = slice(0 if expanding else t - 60, t)
        x, y = f[rows], R[rows]
        beta = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0][1:]
        fitted.append(f[t] @ beta)
        predicted.append(x.mean(axis=0) @ beta)
        portfolio.append(f[t] @ np.linalg.solve(np.cov(x, rowvar=False, bias=True), x.mean(axis=0)))
    held = R[60:]
    np.testing.assert_allclose(res.losses[:, 0], ((held - predicted) ** 2).mean(axis=1), rtol=1e-7)
    assert res.sharpe_ratios[0] == pytest.approx(np.mean(portfolio) / np.std(portfolio, ddof=1), rel=1e-7)
    rms = np.sqrt((np.mean(held - fitted, axis=0) ** 2).mean())
    assert res.rms_alphas[0] == pytest.approx(rms, rel=1e-7)


@pytest.mark.parametrize("seed", range(8))
def test_giglio_xiu_chooses_the_number_of_factors_by_the_published_penalty(seed: int) -> None:
    # argmin over j of the j-th eigenvalue plus j times the penalty; weak factors make the 0.5 in it matter
    rng = np.random.default_rng(seed)
    t, n = 200, 40
    f = rng.standard_normal((t, 6))
    r = f @ (rng.standard_normal((6, n)) * np.linspace(0.6, 0.15, 6)[:, None]) + rng.standard_normal((t, n))
    eig = np.sort(np.linalg.eigvalsh(np.cov(r, rowvar=False, bias=True)))[::-1][:20] / n
    penalty = 0.5 * np.median(eig) * (np.log(n) + np.log(t)) * (n**-0.5 + t**-0.5)
    chosen = max(int(np.argmin(eig + np.arange(1, 21) * penalty)), 1)
    assert apt.giglio_xiu(r / 100, f[:, :1] / 100).n_components == chosen


def test_characteristic_premia_takes_the_llsw_lags() -> None:
    res = apt.characteristic_premia(STOCKS, SIZE[:, :, None], lags="llsw")
    assert res.lags == round(1.3 * np.sqrt(29)) - 1  # 29 periods have characteristics before them
    np.testing.assert_array_equal(
        res.std_errors(), apt.characteristic_premia(STOCKS, SIZE[:, :, None], lags=6).std_errors()
    )


def test_a_single_column_name_is_a_group_of_one_for_leave_out() -> None:
    frame = pd.DataFrame(R, columns=[f"p{i}" for i in range(10)])
    one, listed = (apt.leave_out(frame, F, groups={"g": g}) for g in ("p0", ["p0"]))
    assert one == listed


@pytest.mark.parametrize("name", ["rsquared", "n_assets", "tstats_market"])
def test_leave_out_refuses_a_frame_in_which_a_factor_would_be_overwritten(name: str) -> None:
    res = apt.leave_out(R, pd.DataFrame(F[:, :2], columns=[name, "market"]), groups={"a": [0]})
    with pytest.raises(ValueError, match=f"names const, {name}, market is also another column"):
        res.to_frame()


def test_names_of_tests_say_which_version_ran() -> None:
    assert apt.pesaran_cd(R, F, robust=True).name == "Robust Pesaran CD"
    kwargs: dict[str, Any] = {"bootstrap": 99, "rng": 0}
    assert apt.monotonicity_test(R[:, :4], method="patton_timmermann", **kwargs).null == "all means are equal"


def test_a_level_with_missing_values_is_still_recognised() -> None:
    # the correlation between consecutive periods then leaves out the pairs with a gap
    levels = np.cumsum(0.05 * np.random.default_rng(1).standard_normal((240, 2)), axis=0)
    assert _inputs.column_kinds(levels)["levels"] == [0, 1]
    levels[5::40] = np.nan
    assert _inputs.column_kinds(levels)["levels"] == [0, 1]
    returns = R.copy()
    returns[5::40] = np.nan
    assert not any(_inputs.column_kinds(returns).values())


def test_check_data_reports_a_cumulative_series_as_a_level() -> None:
    rising = R.copy()
    rising[:, 2] = np.cumsum(np.abs(R[:, 2]))
    assert any("2" in i and "cumulative returns" in i for i in apt.check_data(rising, F).issues)
    assert not any("cumulative returns" in i for i in apt.check_data(R, F).issues)


def test_advice_for_autocorrelated_data_names_the_lags_of_every_test() -> None:
    e = 0.02 * np.random.default_rng(2).standard_normal((240, 10))
    for t in range(1, 240):
        e[t] += 0.6 * e[t - 1]
    r = F @ np.random.default_rng(3).uniform(0.5, 1.5, (3, 10)) + e
    calls = str(apt.advise(r, F, traded=True))
    assert "alphas(test_assets, factors, lags='llsw')" in calls
    assert "grs(test_assets, factors, robust=True, lags='llsw', fixed_b=True)" in calls
    calls = str(apt.advise(r, F, traded=False))
    assert "rsquared_value_test(test_assets, factors, null='one', lags='llsw')" in calls
    assert "fama_macbeth(test_assets, factors, lags='auto')" in calls


CODES = [-99.0, -99.9, -99.99, -999.0, -999.9, -999.99, -9999.0, -9999.99, -99999.0, -999999.0]


@pytest.mark.parametrize("code", CODES)
def test_every_code_for_a_missing_value_is_refused(code: float) -> None:
    with pytest.raises(ValueError, match="a code for a missing value"):
        apt.sort_portfolios(STOCKS, _with(SIZE, code))
    if code not in (-99.0, -99.9):  # codes of percent files too
        with pytest.raises(ValueError, match=r"missing|code"):
            apt.grs(_with(R, code), F)


@pytest.mark.parametrize("code", [-44.0, -55.0, -66.0, -77.0, -88.0, -99.0, -99.9, 99.0, 99.9, 99.99, 999.0])
def test_codes_that_could_be_percent_are_refused_among_decimals(code: float) -> None:
    with pytest.raises(ValueError, match=r"missing|code"):
        apt.grs(_with(R, code), F)


def _extra(date: str, name: str = "ret", stocks: int = 1) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.Timestamp(date), "asset": range(stocks), name: -0.5})


REFUSED: dict[str, tuple[Callable[[], Any], str]] = {
    "infinite characteristic, sorts": (lambda: apt.sort_portfolios(STOCKS, _with(SIZE, np.inf)), "finite"),
    "infinite characteristic, premia": (
        lambda: apt.characteristic_premia(STOCKS, _with(SIZE, np.inf)[:, :, None]),
        "finite",
    ),
    "a delisting within a month": (
        lambda: apt.sort_portfolios(
            pd.concat([_long(STOCKS, "ret"), _extra("2001-03-15")]), _long(SIZE, "c")
        ),
        "1 stock on 2001-03-15, against 40",
    ),
    "a delisting after the last month": (
        lambda: apt.sort_portfolios(
            pd.concat([_long(STOCKS, "ret"), _extra("2002-07-15")]), _long(SIZE, "c")
        ),
        "1 stock on 2002-07-15, against 40",
    ),
    "half the stocks on another day of the month": (
        lambda: apt.sort_portfolios(
            pd.concat([_long(STOCKS, "ret"), _extra("2001-03-15", stocks=20)]), _long(SIZE, "c")
        ),
        "20 stocks on 2001-03-15, against 40",
    ),
    "characteristics on an extra day": (
        lambda: apt.sort_portfolios(
            _long(STOCKS, "ret"), pd.concat([_long(SIZE, "c"), _extra("2001-03-15", "c", 40)])
        ),
        "no stock has a return on 2001-03-15",
    ),
    "characteristics on other days": (
        lambda: apt.sort_portfolios(_long(STOCKS, "ret"), _long(SIZE, "c", MONTHS - pd.offsets.Day(10))),
        "at the end of the month",
    ),
    "two factors of one name": (
        lambda: apt.harvey_liu(R, pd.DataFrame(F, columns=["a", "a", "b"]), bootstrap=99, rng=0),
        "distinct names",
    ),
    "market values of other assets": (
        lambda: apt.harvey_liu(R, F, market_values=np.ones((240, 5)), bootstrap=99, rng=0),
        "the shape of test_assets",
    ),
    "a period without market value": (
        lambda: apt.harvey_liu(
            R, F, market_values=np.arange(240.0)[:, None] * np.ones(10), bootstrap=99, rng=0
        ),
        "a positive total in every period",
    ),
    "a missing p-value": (lambda: apt.adjust_pvalues([0.1, np.nan]), "1 NaN values"),
    "no complete period": (
        lambda: apt.out_of_sample(R * np.nan, {"a": F}, dropna=True),
        "no period has complete data",
    ),
    "too few periods": (lambda: apt.fan_liao_yao(R[:4], F[:4], small_sample=False), "T > K"),
    "no periods": (lambda: apt.kozak_nagel_santosh(R[:0]), "returns is empty"),
    "as many assets as periods with GLS": (
        lambda: apt.fama_macbeth(R[:10], F[:10], weighting="gls"),
        "GLS weights need T > N",
    ),
    "fixed-b without a Newey-West covariance": (
        lambda: apt.fama_macbeth(R, F).pvalues("fama_macbeth", fixed_b=True),
        "Newey-West covariance alone",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_bad_data_are_refused_with_the_reason(case: str) -> None:
    call, reason = REFUSED[case]
    with pytest.raises(ValueError, match=reason):
        call()


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("centre", [0.43, 0.5, 0.57])
def test_a_range_narrower_than_the_search_steps_is_found(sign: float, centre: float) -> None:
    # accepted (or rejected) only within 0.0316 of the centre, between points 0.25 apart
    ends = identification._crossings(
        lambda x: sign * (0.1 - 100 * (x - centre) ** 2), np.linspace(0.0, 1.0, 5)
    )
    np.testing.assert_allclose(ends, [centre - np.sqrt(0.001), centre + np.sqrt(0.001)], rtol=1e-10)
    # one that stays short of zero has none
    assert not identification._crossings(lambda x: sign * (-0.1 - (x - centre) ** 2), np.linspace(0, 1, 5))


def test_the_null_hypothesis_names_the_model_tested() -> None:
    assert apt.rank_test(R, F).null == "rank([1, B]) = K"
    assert apt.rank_test(R, F, intercept=False).null == "rank(B) = K - 1"
    assert apt.sdf_gmm(R, F, intercept=False).test.null == "E[R m] = 0"
    premia = F.mean(axis=0)
    assert apt.premia_test(R, F, premia, method="jgls").null.startswith("E[R] = B gamma_1 at")
    assert apt.premia_test(R, F, premia).null.startswith("gamma_1 = ")


@pytest.mark.parametrize(
    ("call", "error", "reason"),
    [
        (lambda: apt.fama_macbeth(R, F, bootstrap=True), TypeError, "number of draws, got bool"),
        (lambda: apt.fama_macbeth(R, F, bootstrap=99.5), TypeError, "number of draws, got float"),
        (lambda: apt.bayes_alpha_test(R, F, k0=-1.0), ValueError, "k0"),
        (lambda: apt.bryzgalova_huang_julliard(R, F, spike="small"), TypeError, "spike must be a number"),
        (lambda: apt.bryzgalova_huang_julliard(R, F, spike=True), TypeError, "spike must be a number"),
        (lambda: apt.premia_test(R, F, F.mean(axis=0), method="wald"), ValueError, "wald"),
    ],
)
def test_bad_options_are_refused_by_name(
    call: Callable[[], Any], error: type[Exception], reason: str
) -> None:
    with pytest.raises(error, match=reason):
        call()


def _holes(x: Any, every: int = 9) -> np.ndarray:
    """``x`` as a column, without every ninth value."""
    out = np.array(x, dtype=float).reshape(-1, 1)
    out[::every] = np.nan
    return out


NOISE = np.random.default_rng(5).standard_normal(240)
DAYS = 20000100.0 + 100 * (np.arange(240) % 12) + np.arange(240) // 12 + 1


@pytest.mark.parametrize(
    ("column", "kind"),
    [
        (_holes(np.where(np.arange(240) % 100 == 1, 99.0, 0.02 * NOISE)), "coded"),  # a missing-value code
        (_holes(1 + 0.02 * NOISE), "gross"),
        (_holes(50 + np.cumsum(NOISE)), "prices"),
        (np.random.default_rng(0).permutation(DAYS)[:, None], "dates"),  # YYYYMMDD out of order
        (np.where(np.arange(240) < 80, 0.05 * NOISE, np.nan)[:, None], None),  # mostly missing returns
        (np.array([0.1] * 10 + [0.3] * 10 + [np.nan] * 5)[:, None], None),  # half of the values up to 0.2
    ],
)
def test_what_a_column_with_gaps_holds_is_recognised(column: np.ndarray, kind: str | None) -> None:
    kinds = _inputs.column_kinds(column)
    assert {k: v for k, v in kinds.items() if v} == ({kind: [0]} if kind else {})


def test_a_column_is_named_by_its_own_place_beside_an_empty_one() -> None:
    x = np.column_stack([np.full(240, np.nan), 50 + np.cumsum(NOISE), _holes(1 + 0.02 * NOISE)])
    kinds = _inputs.column_kinds(x)
    assert (kinds["prices"], kinds["gross"]) == ([1], [2])
    assert _inputs.typical_size(np.zeros(9)) == 0.0


def test_collinear_columns_are_accepted_where_each_is_used_alone() -> None:
    x = np.random.default_rng(0).standard_normal((60, 5))
    near = np.column_stack(
        [x[:, 0], x[:, 0] + 1e-7 * x[:, 1]]
    )  # factors that leave the quick check undecided
    assets = np.column_stack([x[:, 2:], x[:, 2] + x[:, 3], 100 + 1e-5 * x[:, 1]])
    _inputs.check_assets(near, assets[:, :4], "test_assets", "factors", joint=False)
    _inputs.check_returns(assets, "returns", joint=False)
    with pytest.raises(ValueError, match="collinear"):
        _inputs.check_assets(near, assets[:, :4], "test_assets", "factors")
    with pytest.raises(ValueError, match="collinear"):
        _inputs.check_returns(assets, "returns")


@pytest.mark.parametrize("shape", [(239,), (120, 2)])
def test_a_risk_free_rate_must_have_one_value_per_period(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"one rate per period \(240\)"):
        apt.evaluate(R, F, risk_free=np.full(shape, 0.003))


def test_a_risk_free_rate_near_one_percent_is_not_taken_for_gross_returns() -> None:
    rate = 1 + 0.05 * NOISE[:, None]  # monthly, in percent, as around 1980
    _inputs.check_values(rate, "risk_free")
    with pytest.raises(ValueError, match="gross returns"):
        _inputs.check_values(rate, "factors")


def test_polars_columns_keep_their_names_when_periods_are_dropped() -> None:
    kept = _inputs.select_rows(pl.DataFrame({"a": [1.0, 2.0, 3.0]}), np.array([True, False, True]))
    assert kept.columns == ["a"] and kept["a"].to_list() == [1.0, 3.0]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("2000-01,1.5,2.5\n2000-02,1.6,2.6\n2000-03,1.7,2.7\n", "starts with a date, not column names"),
        ("date,a,b\n", "no table found"),
        ("date,a,b\n2000-01,1.5,2.5\n2000-02,1.6;1.7,2.6\n2000-03,1.7,2.7\n", "semicolon or a tab beside"),
        (
            'date,a,b\n2000-01,1.5,2.5\n2000-02,1.6,"2.6\n2000-03,1.7,2.7"\n2000-04,1.8,2.8\n',
            "4 rows were read",
        ),
        (
            "date;a;b\n2000-01;1,5;2,5\n2000-02;1,6;2,6\nx;1,8;2,8;3,8\n2000-05;1,9;2,9\n",
            "row for x has 4 fields",
        ),
    ],
)
def test_a_broken_file_is_refused_for_its_own_fault(tmp_path: Any, text: str, reason: str) -> None:
    (tmp_path / "x.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        apt.read_returns(tmp_path / "x.csv")


def test_a_footer_of_whole_numbers_ends_the_table(tmp_path: Any) -> None:
    (tmp_path / "x.csv").write_text("date,a,b\n2000-01,1.5,2.5\n2000-02,1.6,2.6\nx,1,8,3,4\nNote: a file\n")
    assert apt.read_returns(tmp_path / "x.csv").shape == (2, 2)


def test_weekly_periods_are_aligned() -> None:
    weeks = pd.period_range("2000-01-01", periods=4, freq="W")
    a, b = (
        pd.DataFrame({c: [0.01, 0.02, 0.03, 0.04]}, weeks[i:].append(weeks[:i])) for i, c in enumerate("ab")
    )
    a, b = apt.align(a, b)
    assert len(a) == 4 and a.index.equals(b.index)


def _dated(index: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.DataFrame(R.copy(), index, [f"p{i}" for i in range(10)]), pd.DataFrame(
        F.copy(), index, ["mkt", "smb", "hml"]
    )


def test_check_data_reads_lists_and_frames_of_two_libraries() -> None:
    r, f = _dated(pd.date_range("2000-01-31", periods=240, freq=pd.offsets.MonthEnd()))
    checked = [
        apt.check_data(R.tolist(), F.tolist()),
        apt.check_data(r, pl.from_pandas(f.rename_axis("date").reset_index())),
    ]
    for res in checked:
        assert (res.nobs, res.n_assets, res.n_factors, res.issues) == (240, 10, 3, ())
    assert "240 periods, 2000-01-31 to 2019-12-31" in checked[1].summary()
    assert "Functions that cannot run on these data:\n- giglio_" in checked[1].summary()


def test_check_data_says_how_daily_dates_differ_and_which_factor_has_the_gaps() -> None:
    r, f = _dated(pd.bdate_range("2000-01-03", periods=240))
    assert apt.check_data(r, f.iloc[:-7]).nobs == 233
    assert "the dates differ (7 of 240 in test_assets" in apt.check_data(r, f.iloc[:-7]).issues[0]
    assert "are in another order or of another type" in apt.check_data(r, f.iloc[::-1]).issues[0]
    f.iloc[[3, 9, 15], 1] = np.nan
    assert "240 without factors column 'smb'" in apt.check_data(r, f).issues[0]


def test_a_console_that_cannot_show_a_column_name_gets_an_escape(tmp_path: Any) -> None:
    r, f = _dated(pd.period_range("2000-01", periods=240, freq="M"))
    r = r.rename(columns={"p0": "\u00e9t\u00e9"})
    r.iloc[5, 0] = 99.0
    for x, name in ((r, "r.csv"), (f, "f.csv")):
        x.to_csv(tmp_path / name, encoding="utf-8")
    code = "import sys; from aptests.cli import main; sys.exit(main(sys.argv[1:]))"
    out = subprocess.run(
        [sys.executable, "-c", code, "check", "r.csv", "f.csv"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONIOENCODING": "ascii",
            "PYTHONPATH": os.pathsep.join(map(os.path.abspath, sys.path)),
        },
        capture_output=True,
        text=True,
    )
    assert out.returncode == 1 and "\\xe9t\\xe9" in out.stdout + out.stderr


def test_stock_panels_of_one_date_or_with_dates_for_numbers_are_refused() -> None:
    one = MONTHS[:1]
    with pytest.raises(ValueError, match="at least two periods"):
        apt.sort_portfolios(_long(STOCKS[:1], "ret", one), _long(SIZE[:1], "size", one), n_portfolios=3)
    r, c = _long(STOCKS, "ret"), _long(SIZE, "size")
    c["size"] = pd.Timestamp("1990-01-01") + pd.to_timedelta(np.arange(len(c)), unit="D")
    with pytest.raises(TypeError, match="must be real numbers"):
        apt.characteristic_premia(r, c)
    marks = _long(np.where(SIZE > 0, "True", "False"), "nyse")
    with pytest.raises(ValueError, match="breakpoint_stocks must hold true and false"):
        apt.sort_portfolios(r, _long(SIZE, "size"), n_portfolios=3, breakpoint_stocks=marks)


def test_advice_in_errors_can_be_followed() -> None:
    for call in (
        lambda: apt.harvey_liu(R, F, bootstrap=50),
        lambda: apt.romano_wolf(R, F, bootstrap=50),
        lambda: apt.monotonicity_test(R, bootstrap=50),
        lambda: apt.model_confidence_set(R**2, bootstrap=50),
    ):
        with pytest.raises(ValueError, match="needs at least 99 draws; got 50"):
            call()
    again = np.random.default_rng(0).integers(0, 240, 240)
    with pytest.raises(ValueError, match="such as 1e-10, to returns"):
        apt.sharpe_ratio(R[again])
    with pytest.raises(ValueError, match="such as 1e-10, to factors"):
        apt.grs(R[again], F[again])


def test_model_comparisons_in_either_order_with_prices_and_without_a_difference() -> None:
    a, b = apt.sharpe_model_test(F, F[:, :2]), apt.sharpe_model_test(F[:, :2], F)
    assert (a.name, a.statistic) == ("Nested Sharpe ratio test", pytest.approx(b.statistic, rel=1e-12))
    centred = F - F.mean(axis=0)
    with pytest.raises(ValueError, match="no sampling variation"):
        apt.sharpe_model_test(centred[:, :1], centred[:, 1:])
    # payoffs divided by their prices are gross returns, but the HJ distance is of the payoffs themselves
    prices = np.linspace(0.8, 1.2, 10)
    res = apt.hj_distance_test((1 + R) * prices, F[:, :1], F[:, 1:], prices=prices)
    assert res.statistic == pytest.approx(apt.hj_distance_test(1 + R, F[:, :1], F[:, 1:]).statistic, rel=1e-8)


def test_rank_test_refuses_collinear_assets_in_the_shortest_sample_it_takes() -> None:
    r = R[:14, :10].copy()  # T = N + K + 1
    apt.rank_test(r, F[:14])
    r[:, 1] = r[:, 0] + r[:, 2] - r[:, 4]
    with pytest.raises(ValueError, match="test_assets are collinear"):
        apt.rank_test(r, F[:14])
    with pytest.raises(ValueError, match="needs T > N"):
        apt.rank_test(r[:13], F[:13])


def test_a_bootstrap_with_lags_uses_the_residuals_and_the_lags() -> None:
    r = R.copy()
    for i in range(1, 240):  # residuals that need more lags than the factors
        r[i] += 0.6 * (r[i - 1] - F[i - 1] @ np.linalg.lstsq(F, R, rcond=None)[0])
    less = r - r.mean(axis=1, keepdims=True)
    x = np.column_stack([np.ones(240), F])
    lags = _bootstrap.block_lags(less - x @ np.linalg.lstsq(x, less, rcond=None)[0])
    assert lags != _bootstrap.block_lags(F)
    options: dict[str, Any] = {"null": "equal", "robust": True, "bootstrap": 99, "rng": 1}
    assert apt.beta_test(r, F, lags="auto", **options) == apt.beta_test(r, F, lags=lags, **options)

    f = np.column_stack([F[:, 0], 0.04 * NOISE])  # a factor the assets do not load on
    base = R - F[:, 1:] @ np.linalg.lstsq(x, R, rcond=None)[0][2:]
    d = base[:, :-1] - base[:, -1:]
    stat, b, e = identification._kp(f, d, 3, closest=True)
    assert b is not None
    signs = _bootstrap.sign_weights(240, 199, 3, np.random.default_rng(1))
    fitted = (f - f.mean(axis=0)) @ b.T
    draws = [identification._kp(f, fitted + e * w[:, None], 3, closest=False)[0] for w in signs]
    res = apt.rank_test(base, f, lags=3, bootstrap=199, rng=1)
    assert res.pvalue == _bootstrap.pvalue(stat, np.array(draws))


def test_alphas_the_factors_explain_or_a_resample_cannot_show_get_no_p_value() -> None:
    r = R.copy()
    r[:, 0] = 2 * F[:, 0]
    with pytest.raises(ValueError, match="column 0 is constant or an exact combination of the factors"):
        apt.romano_wolf(r, F, bootstrap=99, rng=0)
    r[:, 0] = 0.0
    r[[3, 100], 0] = [0.05, -0.04]  # some resamples hold neither period
    with pytest.raises(ValueError, match="left the data degenerate"):
        apt.romano_wolf(r, None, bootstrap=199, rng=0)


def test_the_summary_of_many_alphas_shows_the_largest_of_either_sign() -> None:
    rng = np.random.default_rng(0)
    r = F @ rng.uniform(0.5, 1.5, (3, 60)) + 0.02 * rng.standard_normal((240, 60))
    r[:, 7] -= 0.02
    assert "asset_7 " in apt.romano_wolf(r, F, bootstrap=99, rng=0).summary()
    assert "asset_7 " not in apt.romano_wolf(r, F, bootstrap=99, rng=0, alternative="greater").summary()


def test_assets_that_hidden_factors_explain_exactly_are_refused() -> None:
    rng = np.random.default_rng(1)
    f = 0.04 * rng.standard_normal((200, 1))
    two = 0.002 + 0.03 * rng.standard_normal((200, 2)) @ rng.uniform(0.3, 1.5, (2, 30))
    two += 1e-12 * rng.standard_normal(two.shape)
    two[5:40, 1] = np.nan
    with pytest.raises(ValueError, match="no residual variation left"):
        apt.giglio_liao_xiu(two, f, n_components=2, unbalanced=True)


def test_statistics_that_are_not_finite_have_no_p_value() -> None:
    assert np.isnan(_fixed_b.sf(np.inf, 1, 5, 100)) and np.isnan(_fixed_b.sf(np.inf, 1, 0, 100))
    for x in (np.nan, np.inf):
        with pytest.raises(ValueError, match="x must be a finite number"):
            apt.weighted_chi2_sf(x, [1.0, 0.5, 0.25])


def test_a_factor_correlated_alike_with_every_asset_has_no_posterior() -> None:
    rng = np.random.default_rng(3)
    f = rng.standard_normal((120, 1))
    q = np.linalg.qr(np.column_stack([np.ones(120), f, rng.standard_normal((120, 5))]))[0]
    with pytest.raises(ValueError, match="same correlation with every test asset"):
        apt.bryzgalova_huang_julliard(5 * q[:, [1]] + 3 * q[:, 2:], f, rng=0)
    with pytest.raises(ValueError, match="needs T - N - K >= 1"):
        apt.bayes_alpha_test(R[:13], F[:13])


def test_the_selected_model_keeps_the_names_of_its_factors() -> None:
    f = pd.DataFrame({"none": 0.04 * NOISE, "mkt": F[:, 0] + 0.015})
    res = apt.hj_factor_selection(1 + np.outer(f["mkt"], np.linspace(-1, 3, 10)) + 0.1 * (R - F[:, :1]), f)
    assert res.hj_distance is not None and res.kept == ["mkt"]
    assert res.hj_distance.names == ["const", "mkt"]


def test_market_values_follow_the_periods_that_are_kept() -> None:
    f, r = F.copy(), R.copy()
    f[7, 1], r[30:50, 2] = np.nan, np.nan
    value = np.exp(np.random.default_rng(0).standard_normal(R.shape))
    options: dict[str, Any] = {"unbalanced": True, "bootstrap": 99, "rng": 1}
    res = apt.harvey_liu(r, f, market_values=value, dropna=True, **options)
    r, f, value = (np.delete(x, 7, axis=0) for x in (r, f, value))
    assert res.pvalues == apt.harvey_liu(r, f, market_values=value, **options).pvalues


def test_a_deflated_sharpe_ratio_below_the_hurdle_is_never_long_enough() -> None:
    x = np.column_stack([0.04 * NOISE - 0.04 * NOISE.mean() + m for m in (0.0001, 0.02)])
    needed = apt.deflated_sharpe(x, n_trials=50, sharpe_variance=0.0004).minimum_periods
    assert needed[0] == np.inf and needed[1] < np.inf
    x[5, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite values in column 0"):
        apt.deflated_sharpe(x, n_trials=50)


def test_giglio_xiu_takes_as_many_components_as_a_short_wide_panel_has() -> None:
    r = np.random.default_rng(0).standard_normal((30, 40))
    assert apt.giglio_xiu(r, F[:30], n_components=29).n_components == 29
    with pytest.raises(ValueError, match="between 1 and 29"):
        apt.giglio_xiu(r, F[:30], n_components=30)


def _nearly_equal_loadings(gap: float) -> tuple[np.ndarray, np.ndarray]:
    """Test assets whose mean returns are exactly the factor's mean times their loadings, 1 +- ``gap``."""
    rng = np.random.default_rng(1)
    f = rng.normal(0.006, 0.04, 120)
    u, e, x = f - f.mean(), rng.normal(0, 0.015, (120, 30)), rng.normal(size=30)
    e -= e.mean(axis=0)
    e -= np.outer(u, u @ e / (u @ u))
    b = 1 + gap * (x - x.mean())
    return np.outer(f, b) + (e - np.outer(e @ b, b / (b @ b))), f


@pytest.mark.parametrize("gap", [1e-3, 1e-7])
def test_giglio_xiu_keeps_the_premium_when_loadings_hardly_differ(gap: float) -> None:
    r, f = _nearly_equal_loadings(gap)
    for y in (r, r[:, ::-1]):
        np.testing.assert_allclose(apt.giglio_xiu(y, f, n_components=1).risk_premia[1], f.mean(), rtol=1e-6)


def test_giglio_xiu_refuses_equal_loadings() -> None:
    with pytest.raises(ValueError, match="the same loadings on a latent factor"):
        r, f = _nearly_equal_loadings(0.0)
        apt.giglio_xiu(r, f, n_components=1)


def test_the_fixed_b_wald_test_takes_newey_west_covariances_alone() -> None:
    gaps = R.copy()
    gaps[:30, 0] = np.nan
    res = apt.fama_macbeth(gaps, F, unbalanced=True, lags=2)
    assert res.wald_test(fixed_b=True).pvalue > res.wald_test().pvalue
    res = apt.fama_macbeth(R, F, lags=2, bootstrap=99, rng=0)
    for kind in ("fama_macbeth", "shanken", "bootstrap"):
        with pytest.raises(ValueError, match="Newey-West covariance alone"):
            res.wald_test(kind, fixed_b=True)


def test_mean_returns_that_do_not_differ_leave_no_r_squared() -> None:
    r = R.copy()
    r[:30, 0] = np.nan
    assert np.isnan(apt.fama_macbeth(r - np.nanmean(r, axis=0), F, unbalanced=True).rsquared)


def _advised(rho: float, traded: bool, n: int = 10, t: int = 240) -> tuple[dict[str, dict[str, Any]], str]:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((t, n + 2))
    for i in range(1, t):
        x[i] += rho * x[i - 1]
    f = 0.04 * x[:, :1]
    r = f + 0.02 * x[:, 2:] + 0.03 * x[:, [1]] * rng.uniform(0.3, 1.0, n)
    res = apt.advise(r, f, traded=traded)
    return {rec.function: rec.options for rec in res.recommendations}, res.summary()


def test_advise_corrects_for_autocorrelation_only_where_there_is_some() -> None:
    clean, words = _advised(0.0, True, n=30)
    assert clean["giglio_liao_xiu"] == {} and "factor autocorrelation: not significant" in words
    auto, words = _advised(0.5, True, n=30)
    assert auto["giglio_liao_xiu"] == {"lags": 4} and "factor autocorrelation: significant" in words
    assert "exact F" not in words
    wide, _ = _advised(0.0, False, n=150, t=120)
    assert wide["rsquared_value_test"] == {"null": "one"}


def test_a_report_survives_tests_that_cannot_run() -> None:
    constant = np.column_stack([np.full(240, 0.01), R])
    assert "The alphas could not be computed: " in apt.evaluate(constant, F).summary()
    words = " ".join(apt.evaluate(R[:, :1], F[:, :1]).summary().split())
    assert "could not be computed: fama_macbeth needs at least as many test assets" in words


@pytest.mark.parametrize(
    "call",
    [
        lambda x: apt.model_confidence_set(x, dropna=True, rng=0),
        lambda x: apt.kozak_nagel_santosh(x, dropna=True),
    ],
)
def test_data_without_one_complete_period_are_refused_in_words(call: Callable[[Any], Any]) -> None:
    with pytest.raises(ValueError, match="no period has complete data in"):
        call(np.full((60, 4), np.nan))


def test_evaluate_refuses_a_risk_free_rate_that_is_missing_throughout() -> None:
    with pytest.raises(ValueError, match="risk_free is missing in every period"):
        apt.evaluate(R, F, risk_free=np.full(240, np.nan), dropna=True)


def test_premia_of_characteristics_need_two_cross_sections() -> None:
    size = SIZE[:, :, None]
    with pytest.raises(ValueError, match="needs at least 3 periods, got 2"):
        apt.characteristic_premia(STOCKS[:2], size[:2])
    assert apt.characteristic_premia(STOCKS[:3], size[:3]).std_errors()[1] > 0


def test_supervised_pca_names_a_factor_that_stands_still_in_a_fold() -> None:
    rng = np.random.default_rng(7)
    f = pd.DataFrame(rng.normal(0, 0.03, (120, 2)), columns=["market", "event"])
    f["event"] = 0.0
    f.loc[[50, 70, 90, 110], "event"] = [0.25, -0.25, 0.25, -0.25]
    r = f.to_numpy() @ rng.uniform(0.2, 1, (2, 30)) + rng.normal(0.005, 0.015, (120, 30))
    with pytest.raises(ValueError, match=r"column 'event' stays at its mean .* in periods 1 to 40; give"):
        apt.supervised_pca(r, f)
    assert apt.supervised_pca(r, f, n_components=2, n_selected=30).n_components == 2


def test_the_out_of_sample_window_is_named() -> None:
    for expanding, word in ((True, "expanding"), (False, "rolling")):
        res = apt.out_of_sample(R, {"m": F}, window=120, expanding=expanding)
        assert f"{word} window of 120 periods" in res.summary()


def _hidden_components(e: np.ndarray, k: int) -> tuple[int, float]:
    """``common_components`` written again from the papers, with the tabulated 95% point of the Tracy-Widom
    distribution (0.9793) in place of its approximation; the second value is the distance from that point."""
    t, n = e.shape
    df = t - k - 1
    z = e / e.std(axis=0)
    z = z / np.sqrt(np.mean(z**2, axis=1, keepdims=True))
    z = z / np.sqrt(np.sum(z**2, axis=0) / df)
    values = np.linalg.svd(z, compute_uv=False) ** 2
    p, q = np.sqrt(df - 0.5), np.sqrt(n - 0.5)
    distance = (values[0] - (p + q) ** 2) / ((p + q) * (1 / p + 1 / q) ** (1 / 3)) - 0.9793
    gaps = [i + 1 for i in range(max(1, min(8, (min(n, df) - 1) // 2))) if values[i] > 1.5 * values[i + 1]]
    return (gaps[-1] if distance > 0 and gaps else 0), distance


def test_the_check_for_a_missing_factor_has_the_published_critical_value() -> None:
    rng = np.random.default_rng(3)
    x = np.column_stack([np.ones(24), rng.standard_normal((24, 2))])
    counts, near = [], 0
    for _ in range(4000):
        e = rng.standard_normal((24, 12)) + 0.6 * rng.standard_normal((24, 1))
        e -= x @ np.linalg.lstsq(x, e, rcond=None)[0]
        count, distance = _hidden_components(e, 2)
        if abs(distance) > 0.02:  # the approximation is that close to the table
            assert _regression.common_components(e, 2)[0] == count, distance
            counts.append(count)
            near += abs(distance) < 0.1
    assert near > 50 and 0.2 < np.mean(np.array(counts) > 0) < 0.8


@pytest.mark.parametrize("a, b", [(1.0, 0.5), (1.0, 0.9), (1.0, 0.02)])
def test_each_formula_for_weighted_chi_squares_is_exact_by_itself(a: float, b: float) -> None:
    """A sum with the weights a, a, b, b is a sum of two exponential variables, known in closed form."""
    w = np.array([a, a, b, b])
    with mp.workdps(40):

        def upper(x: float) -> Any:
            return (a * mp.exp(-mp.mpf(x) / (2 * a)) - b * mp.exp(-mp.mpf(x) / (2 * b))) / (mp.mpf(a) - b)

        for x in np.geomspace(1e-3, 0.95, 25) * w.sum():
            assert float(abs(_chi2._far_tail(x, w) / (1 - upper(x)) - 1)) < 1e-9, x
        for x in np.geomspace(1.05, 40, 25) * w.sum():
            assert float(abs(_chi2._far_tail(x, w) / upper(x) - 1)) < 1e-9, x
        for x in np.geomspace(0.01, 3, 25) * w.sum():
            cdf = _chi2._ruben_cdf(x, w)
            assert cdf is None or float(abs(cdf - (1 - upper(x)))) < 1e-13, x
        assert _chi2._ruben_cdf(0.5 * w.sum(), w) is not None or b < 0.1


def test_options_left_out_are_the_documented_ones() -> None:
    left_out = apt.bryzgalova_huang_julliard(R, F, draws=200, rng=1)
    options: dict[str, Any] = {"psi": 1.0, "spike": 0.001, "prior_inclusion": (1.0, 1.0)}
    given = apt.bryzgalova_huang_julliard(R, F, **options, draws=200, rng=1)
    np.testing.assert_array_equal(left_out.risk_prices, given.risk_prices)
    assert left_out.psi == 1.0


def test_the_automatic_lag_of_a_bootstrapped_rank_test_comes_from_its_residuals() -> None:
    e = 0.02 * np.random.default_rng(2).standard_normal((240, 10))
    for i in range(1, 240):  # residuals that need more lags than the factors
        e[i] += 0.8 * e[i - 1]
    r = R + e
    x = np.column_stack([np.ones(240), F])
    resid = r - x @ np.linalg.lstsq(x, r, rcond=None)[0]
    lag = _bootstrap.block_lags(resid - resid.mean(axis=1, keepdims=True))  # of the assets less their average
    assert lag != _bootstrap.auto_lags("auto", 99, F)
    res = apt.rank_test(r, F, lags="auto", bootstrap=99, rng=1)
    assert res == apt.rank_test(r, F, lags=lag, bootstrap=99, rng=1)


def test_an_automatic_lag_is_shorter_than_the_sample() -> None:
    assert _hac.nw_lag(np.array([1.0, -0.4999]), 50) == 49


def test_the_squared_correlation_test_says_how_many_assets_it_needs() -> None:
    with pytest.raises(ValueError, match=r"rsquared_value_test needs N > K \+ 1 test assets; got N=4, K=3"):
        apt.rsquared_value_test(R[:, :4], F)


def test_the_j_test_does_not_depend_on_the_units_of_each_asset() -> None:
    r = R + 0.004 * np.random.default_rng(4).standard_normal(10)
    units = np.where(np.arange(10) < 6, 1e-6, 1.0)
    for lags in (0, 3):
        res, scaled = (
            apt.sdf_gmm(x, F, weighting="gls", intercept=False, lags=lags).test for x in (r, r * units)
        )
        assert scaled.statistic == pytest.approx(res.statistic, rel=1e-6)


def test_the_chi_square_of_the_j_test_counts_the_estimated_parameters() -> None:
    res = apt.sdf_gmm(R, F, fixed_b=False).test
    assert res.df == (6,)
    assert res.pvalue == pytest.approx(stats.chi2.sf(res.statistic, 6), rel=1e-12)


def test_the_automatic_lag_of_csrt_is_the_same_in_every_basis_of_the_pricing_errors() -> None:
    seen = set()
    for seed in range(8):
        e = 0.02 * np.random.default_rng(seed).standard_normal((240, 10))
        for i in range(1, 240):
            e[i] += 0.5 * e[i - 1]
        res, reordered = (apt.csrt(x, F, robust=True, lags="auto") for x in (R + e, (R + e)[:, ::-1]))
        assert res.lags == reordered.lags
        assert res.statistic == pytest.approx(reordered.statistic, rel=1e-9)
        seen.add(res.lags)
    assert len(seen) > 2


@pytest.mark.parametrize("means", ["fixed", "estimated"])
def test_with_one_asset_more_than_factors_the_whole_statistic_is_its_lm_part(means: Any) -> None:
    far, lm, gls = (
        apt.premia_test(R[:, :3], F[:, :2], [0.005, 0.005], method=method, factor_means=means)
        for method in ("grs_far", "fm_lm", "gls_lm")
    )
    assert lm.statistic == pytest.approx(far.statistic, rel=1e-9)
    assert np.isfinite(gls.statistic)


def test_a_control_of_zeros_is_a_constant_control() -> None:
    controls = np.column_stack([NOISE, np.zeros(240)])
    with pytest.raises(ValueError, match="controls column control_1 is constant"):
        apt.feng_giglio_xiu(R, F[:, :1], controls)


@pytest.mark.parametrize("usual", [0.001, 0.05, 0.3])
def test_a_factor_constant_in_a_resample_is_refused_whatever_its_usual_value(usual: float) -> None:
    # demeaning it leaves rounding error, which gave standard errors 68 times too large and NaN draws
    event = np.full(240, usual)
    event[[30, 100, 170]] += [0.1, -0.08, 0.12]
    f = np.column_stack([F[:, 0], event])
    r = R + np.outer(event - usual, np.linspace(-1, 1, 10))
    options: dict[str, Any] = {"bootstrap": 199, "rng": 0}
    with pytest.raises(ValueError, match="left the data degenerate"):
        apt.fama_macbeth(r, f, weighting="gls", **options)
    with pytest.raises(ValueError, match="left the data degenerate"):
        apt.harvey_liu(r, f, baseline=1, **options)
    with pytest.raises(ValueError, match="left the data degenerate"):
        apt.harvey_liu(r, f, **options)
    rare = np.column_stack([R[:, :9], event])
    with pytest.raises(ValueError, match="left the data degenerate"):
        apt.fama_macbeth(rare, F[:, 0], weighting="gls", **options)


@pytest.mark.parametrize("gaps", [False, True])
def test_more_hidden_factors_than_can_be_estimated_are_refused(gaps: bool) -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 10))
    hidden = 0.01 + 0.04 * rng.standard_normal((240, 1))
    r = f @ rng.uniform(-0.5, 1.5, (10, 21)) + hidden @ rng.uniform(0.5, 1.5, (1, 21))
    r += 0.01 * rng.standard_normal(r.shape)
    if gaps:
        r[3, 0] = np.nan
    with pytest.raises(ValueError, match="at most 0 here, and more hidden factors stand out"):
        apt.giglio_liao_xiu(r, f, unbalanced=gaps)
    assert apt.giglio_liao_xiu(r, f, unbalanced=gaps, n_components=0).n_components == 0


def test_automatic_lags_do_not_depend_on_the_units_of_the_factors() -> None:
    noise = np.random.default_rng(3).standard_normal((240, 2))
    for t in range(1, 240):
        noise[t] += 0.6 * noise[t - 1]
    r = noise @ np.random.default_rng(4).uniform(0.5, 1.5, (2, 10)) / 25 + (R - R.mean(axis=0)) / 2 + 0.005
    for test in (apt.fama_macbeth, apt.sdf_gmm, apt.rank_test):
        options: dict[str, Any] = {"bootstrap": 0} if test is apt.rank_test else {}
        one, other = (test(r, noise * unit, lags="auto", **options).lags for unit in (1, [1e-7, 1e7]))
        assert one == other, test.__name__


def test_feng_giglio_xiu_names_very_small_units_as_a_cause() -> None:
    with pytest.raises(ValueError, match="with data in very small units, nearly zero"):
        apt.feng_giglio_xiu(R * 1e-6, F[:, :1] * 1e-6, F[:, 1:] * 1e-6, rng=0)


def test_advice_for_two_assets_does_not_rule_out_a_component() -> None:
    assert "needs more test assets or periods" in str(apt.advise(R[:, :2], F[:, :1], traded=True))


@pytest.mark.parametrize("intercept", [True, False])
def test_csrt_is_shankens_statistic(intercept: bool) -> None:
    # Hotelling's T^2 of the errors in the directions orthogonal to the betas, from residuals with
    # T - K - 1 degrees of freedom, over 1 + c
    t, n = R.shape
    b, *_ = np.linalg.lstsq(np.column_stack([np.ones(t), F]), R, rcond=None)
    u = R - np.column_stack([np.ones(t), F]) @ b
    x = np.column_stack([np.ones(n), b[1:].T]) if intercept else b[1:].T
    gamma = np.linalg.lstsq(x, R.mean(axis=0), rcond=None)[0][-3:]
    away = np.linalg.svd(x)[0][:, x.shape[1] :]
    e, p, free = away.T @ R.mean(axis=0), n - x.shape[1], t - 4
    c = gamma @ np.linalg.solve(np.cov(F.T, bias=True), gamma)
    hotelling = t * e @ np.linalg.solve(away.T @ u.T @ u @ away / free, e) / (1 + c)
    res = apt.csrt(R, F, intercept=intercept)
    assert res.df == (p, free - p + 1)
    np.testing.assert_allclose(res.statistic, hotelling * (free - p + 1) / (free * p))


def test_andrews_lags_warn_in_a_joint_test_of_a_short_sample() -> None:
    for call in (
        lambda: apt.grs(R, F, robust=True, lags="andrews"),
        lambda: apt.sdf_gmm(R, F, lags="andrews"),
        lambda: apt.premia_interval(R, F[:, 0], lags="andrews"),
        lambda: apt.premia_confidence_set(R, F[:, 0], [0.0], lags="andrews"),
    ):
        with pytest.warns(UserWarning, match="lags='andrews' has no fixed-b p-value"):
            call()
    # the caller's own choice, a test of one asset and t-tests are quiet (a warning is an error here)
    apt.grs(R, F, robust=True, lags="andrews", fixed_b=False)
    apt.grs(R[:, :1], F, robust=True, lags="andrews")
    apt.alphas(R, F, lags="andrews")
    apt.fama_macbeth(R, F, lags="andrews")


def test_a_fit_that_is_exact_by_construction_says_so() -> None:
    assert "ignore the R^2" in str(apt.fama_macbeth(R[:, :4], F))
    assert "ignore the R^2" not in str(apt.fama_macbeth(R[:, :5], F))


def test_messages_say_where_p_values_and_bootstrap_errors_are() -> None:
    fit = apt.fama_macbeth(R, F)
    for result in (fit, apt.beta_test(R, F)):
        with pytest.raises(AttributeError, match=r"no attribute 'pvalue'; its p-values are in \.pvalues"):
            result.pvalue  # noqa: B018
    with pytest.raises(AttributeError, match=r"no attribute 'nothing'$"):
        fit.nothing  # noqa: B018
    with pytest.raises(ValueError, match="'bootstrap' needs a fit with bootstrap=999"):
        fit.conf_int("bootstrap")
    with pytest.raises(TypeError, match="risk_premia must be numbers, got a dict; use a list"):
        apt.premia_test(R, F, {"a": 0.1})  # type: ignore[arg-type]


def test_confidence_sets_refuse_fixed_b_where_the_test_does() -> None:
    grid = [0.0, 0.01]
    with pytest.raises(ValueError, match="fixed_b=True applies to method='ar'"):
        apt.premia_interval(R, F[:, 0], method="gls_lm", fixed_b=True)
    with pytest.raises(ValueError, match="fixed_b=True applies to method='ar'"):
        apt.premia_confidence_set(R, F[:, 0], grid, method="gls_lm", fixed_b=True)
    with pytest.raises(ValueError, match="needs a number of Newey-West lags"):
        apt.premia_confidence_set(R, F[:, 0], grid, lags="andrews", fixed_b=True)


def test_a_missing_factor_is_not_ruled_out_with_two_assets() -> None:
    assert apt.fama_macbeth(R[:, :2], F[:, 0]).missing_factor is None
    assert apt.fama_macbeth(R, F).missing_factor is False


def test_an_sdf_without_an_intercept_names_the_factors_alone() -> None:
    assert apt.sdf_gmm(R, F, intercept=False).names == apt.sdf_gmm(R, F).names[1:]
    assert len(apt.sdf_gmm(R, F, intercept=False).names) == 3


def test_a_result_from_an_inner_call_keeps_its_own_sample() -> None:
    inner = apt.TestResult("t", 1.0, 0.5, "chi2", (1,), "a", nobs=50, n_dropped=3)
    assert _sample._fill(inner, 100, 90, 0) == inner
    assert _sample._fill(inner, 100, 50, 0).n_dropped == 50


def test_supervised_components_try_thirty_percent_of_the_assets() -> None:
    rng = np.random.default_rng(5)
    f = 0.03 * rng.standard_normal((120, 2))
    beta = np.zeros((100, 2))
    beta[:30] = rng.uniform(0.5, 1.5, (30, 2))
    assert apt.supervised_pca(f @ beta.T + 0.05 * rng.standard_normal((120, 100)), f[:, :1]).n_selected == 30
