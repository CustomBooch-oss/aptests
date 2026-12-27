"""What planted errors showed that no other test noticed: small faults were put into the code one at a time,
and these are the behaviours that could break without a test failing."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

import aptests as apt
from aptests import _bootstrap, _fixed_b, _inputs, identification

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


def test_advice_for_autocorrelated_data_names_the_lags_of_every_test() -> None:
    e = 0.02 * np.random.default_rng(2).standard_normal((240, 10))
    for t in range(1, 240):
        e[t] += 0.6 * e[t - 1]
    r = F @ np.random.default_rng(3).uniform(0.5, 1.5, (3, 10)) + e
    calls = str(apt.advise(r, F))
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
    diff = r[:, :-1] - r[:, -1:]
    x = np.column_stack([np.ones(240), F])
    lags = _bootstrap.block_lags(diff - x @ np.linalg.lstsq(x, diff, rcond=None)[0])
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
    q = np.linalg.qr(np.column_stack([np.ones(200), f, rng.standard_normal((200, 30))]))[0][:, 2:]
    one = 0.002 + q * np.r_[1.0, np.full(29, 0.01)]  # the first asset is the only component
    with pytest.raises(ValueError, match="no residual variation left"):
        apt.giglio_liao_xiu(one, f, n_components=1)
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


def test_the_out_of_sample_window_is_named() -> None:
    for expanding, word in ((True, "expanding"), (False, "rolling")):
        res = apt.out_of_sample(R, {"m": F}, window=120, expanding=expanding)
        assert f"{word} window of 120 periods" in res.summary()
