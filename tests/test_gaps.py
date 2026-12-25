"""What planted errors showed that no other test noticed: small faults were put into the code one at a time,
and these are the behaviours that could break without a test failing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import aptests as apt
from aptests import _inputs, identification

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
