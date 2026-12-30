"""Degenerate data and bad options raise clear errors, never warnings, NaN or linear-algebra errors."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import aptests as apt

T, K, N = 120, 2, 6
RNG = np.random.default_rng(0)
F = 0.005 + 0.04 * RNG.standard_normal((T, K))
R = F @ RNG.uniform(0.5, 1.5, (K, N)) + 0.02 * RNG.standard_normal((T, N))


def _first_and_rest(f: Any) -> tuple[Any, Any]:
    """Split a factor panel into its first column and the others (two non-nested models)."""
    if hasattr(f, "iloc"):
        return f.iloc[:, :1], f.iloc[:, 1:]
    f = np.asarray(f)
    return f[:, :1], f[:, 1:]


# Each takes (test_assets, factors) as excess returns.
CALLS: dict[str, Callable[[Any, Any], Any]] = {
    "grs": lambda r, f: apt.grs(r, f),
    "pesaran_yamagata": lambda r, f: apt.pesaran_yamagata(r, f),
    "pesaran_cd": lambda r, f: apt.pesaran_cd(r, f, bootstrap=0),
    "fan_liao_yao": lambda r, f: apt.fan_liao_yao(r, f).test,
    "kan_zhou_f1": lambda r, f: apt.kan_zhou_f1(r, f),
    "kan_zhou_f2": lambda r, f: apt.kan_zhou_f2(r, f),
    "huberman_kandel": lambda r, f: apt.huberman_kandel(r, f),
    "kempf_memmel": lambda r, f: apt.kempf_memmel(r, f),
    "step_down": lambda r, f: apt.step_down(r, f),
    "bayes_alpha_test": lambda r, f: apt.bayes_alpha_test(r, f),
    "bryzgalova_huang_julliard": lambda r, f: apt.bryzgalova_huang_julliard(r, f, draws=200, rng=0),
    "beta_test": lambda r, f: apt.beta_test(r, f),
    "beta_test robust": lambda r, f: apt.beta_test(r, f, robust=True, bootstrap=0),
    "beta_test equal": lambda r, f: apt.beta_test(r, f, null="equal"),
    "rank_test": lambda r, f: apt.rank_test(r, f, bootstrap=0),
    "rank_test no intercept": lambda r, f: apt.rank_test(r, f, intercept=False, bootstrap=0),
    "premia_test": lambda r, f: apt.premia_test(r, f, np.full(np.shape(f)[1], 0.005)),
    "premia_test gls_lm": lambda r, f: apt.premia_test(r, f, np.full(np.shape(f)[1], 0.005), method="gls_lm"),
    "premia_test grs_far": lambda r, f: apt.premia_test(
        r, f, np.full(np.shape(f)[1], 0.005), method="grs_far"
    ),
    "premia_test estimated": lambda r, f: apt.premia_test(
        r, f, np.full(np.shape(f)[1], 0.005), method="gls_lm", factor_means="estimated"
    ),
    "fama_macbeth": lambda r, f: apt.fama_macbeth(r, f),
    "four_split": lambda r, f: apt.four_split(r, f, bootstrap=99, rng=0).traded_premia_test(),
    "leave_out": lambda r, f: apt.leave_out(r, f).full,  # its other results depend on the order
    "csrt": lambda r, f: apt.csrt(r, f),
    "csrt robust": lambda r, f: apt.csrt(r, f, robust=True),
    "traded_premia_test": lambda r, f: apt.traded_premia_test(r, f),
    "rsquared_value_test": lambda r, f: apt.rsquared_value_test(r, f),
    "rsquared_value_test zero": lambda r, f: apt.rsquared_value_test(r, f, null="zero"),
    "grs robust": lambda r, f: apt.grs(r, f, robust=True),
    "alphas": lambda r, f: apt.alphas(r, f, lags=2),
    "fama_macbeth gls": lambda r, f: apt.fama_macbeth(r, f, weighting="gls"),
    "hj_distance": lambda r, f: apt.hj_distance(1 + r, f, bootstrap=0),
    "hj_factor_selection": lambda r, f: apt.hj_factor_selection(1 + r, f),
    "harvey_liu": lambda r, f: apt.harvey_liu(r, f, bootstrap=99, rng=0),
    "feng_giglio_xiu": lambda r, f: apt.feng_giglio_xiu(r, *_first_and_rest(f), penalty=(1e-3, 1e-3, 1e-3)),
    "residual_factor_check": lambda r, f: apt.residual_factor_check(r, f),
    "sdf_gmm": lambda r, f: apt.sdf_gmm(r, f),
    "sdf_gmm gls": lambda r, f: apt.sdf_gmm(r, f, weighting="gls", intercept=False),
    "rsquared_test": lambda r, f: apt.rsquared_test(r, *_first_and_rest(f)),
    "hj_distance_test": lambda r, f: apt.hj_distance_test(1 + r, *_first_and_rest(f)),
    "compare_models": lambda r, f: apt.compare_models(r, {"all": f}, risk_free=np.full(len(r), 0.002)),
    "evaluate": lambda r, f: apt.evaluate(r, f, risk_free=np.full(len(r), 0.002)),
    "evaluate choose": lambda r, f: apt.evaluate(r, f, choose=True),
    "advise": lambda r, f: [float(len(apt.advise(r, f, traded=True).recommendations))],
    "out_of_sample": lambda r, f: apt.out_of_sample(
        r, {"first": _first_and_rest(f)[0], "all": f}
    ).predictive_rsquared.tolist(),
    "model_confidence_set": lambda r, f: apt.out_of_sample(
        r, {"first": _first_and_rest(f)[0], "all": f}
    ).model_confidence_set(rng=0),
    "kozak_nagel_santosh": lambda r, f: apt.kozak_nagel_santosh(np.hstack([np.asarray(r), np.asarray(f)])),
}
# Which calls must refuse data where a test asset is constant, duplicated or equal to a factor.
# The others are well defined there: a risk-free asset in HJ, factors used as test assets in
# Fama-MacBeth and the premia test, duplicated assets in Pesaran-Yamagata, a constant asset (beta 0)
# in the equal-beta test.
NEEDS_INVERTIBLE_RESIDUALS = {
    "grs",
    "kan_zhou_f1",
    "kan_zhou_f2",
    "huberman_kandel",
    "kempf_memmel",
    "step_down",
    "bayes_alpha_test",
    "bryzgalova_huang_julliard",
    "beta_test",
    "beta_test robust",
    "rank_test",
}

ORDERED_PERIODS = {
    "four_split",
    "harvey_liu",
    "out_of_sample",
    "model_confidence_set",
    "kozak_nagel_santosh",
    "advise",
    "evaluate choose",
    "compare_models",
    "evaluate",
}
ONE_PANEL = {"kozak_nagel_santosh"}  # given the returns and factors side by side: no second panel to mismatch
SPANNING = {"kan_zhou_f1", "kan_zhou_f2", "huberman_kandel", "kempf_memmel", "step_down"}


def _no_warnings(fn: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            return fn()


@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize(
    "case",
    ["constant factor", "duplicated factor"],
)
def test_constant_or_collinear_factors_are_refused(name: str, case: str) -> None:
    f = np.column_stack([F[:, 0], np.full(T, 0.01) if case == "constant factor" else 2 * F[:, 0]])
    with pytest.raises(ValueError, match=r"constant|collinear"):
        _no_warnings(lambda: CALLS[name](R, f))


@pytest.mark.parametrize("name", sorted(CALLS))
@pytest.mark.parametrize("case", ["constant asset", "duplicated asset", "asset equal to a factor"])
def test_degenerate_test_assets_are_refused_or_handled(name: str, case: str) -> None:
    extra = {
        "constant asset": np.full(T, 0.01),
        "duplicated asset": R[:, 0],
        "asset equal to a factor": F[:, 0],
    }
    r = np.column_stack([R, extra[case]])
    if name in NEEDS_INVERTIBLE_RESIDUALS:
        with pytest.raises(ValueError, match=r"constant|collinear|combination"):
            _no_warnings(lambda: CALLS[name](r, F))
        return
    try:
        res = _no_warnings(lambda: CALLS[name](r, F))
    except ValueError as exc:
        assert "constant" in str(exc) or "collinear" in str(exc) or "singular" in str(exc)
        return
    for x in res if isinstance(res, tuple) else [res]:
        if isinstance(x, apt.TestResult):
            assert np.isfinite(x.statistic) and 0 <= x.pvalue <= 1


@pytest.mark.parametrize("name", sorted(CALLS))
def test_missing_values_mismatched_periods_and_bad_shapes_are_refused(name: str) -> None:
    r = R.copy()
    r[3, 1] = np.nan
    with pytest.raises(ValueError, match="dropna"):
        CALLS[name](r, F)
    if name not in ONE_PANEL:
        with pytest.raises(ValueError, match="same number of periods"):
            CALLS[name](R, F[:-1])
        with pytest.raises(ValueError, match="1-D or 2-D"):
            CALLS[name](R, F[:, :, None])
    with pytest.raises(TypeError, match="complex"):
        CALLS[name](R.astype(complex), F)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_values_too_large_or_too_small_for_floating_point_are_refused(name: str) -> None:
    # 1e20 made least squares drop the intercept (grs p = 1) and 1e160 overflowed.
    for r, f in ((R * 1e160, F), (R, F * 1e-160), (R * 1e20, F * 1e20), (R, F * [1, 1e12])):
        with pytest.raises(ValueError, match="rescale it"):
            _no_warnings(lambda r=r, f=f: CALLS[name](r, f))
    _no_warnings(lambda: CALLS[name](R, F * [1, 1e-9]))  # within the limits: runs
    if name in SPANNING:  # benchmarks and test assets are returns, so in the same units
        with pytest.raises(ValueError, match="different units"):
            CALLS[name](R * 1e-7, F)
    elif name.startswith("evaluate"):  # its report takes returns in decimals, which 1e6 * r is not
        with pytest.raises(ValueError, match="looks like returns in percent"):
            CALLS[name](R * 1e6, F * 1e-7)
    elif name.startswith("hj_"):  # these take gross returns, 1 + r, which 1e6 * r is not
        with pytest.raises(ValueError, match="does not look like gross returns"):
            CALLS[name](R * 1e6, F * 1e-7)
    elif name == "model_confidence_set":  # its losses are squared errors, about 1e12 here
        with pytest.raises(ValueError, match="losses column 0 has values as large as"):
            CALLS[name](R * 1e6, F * 1e-7)
    else:
        _no_warnings(lambda: CALLS[name](R * 1e6, F * 1e-7))  # within the limits apart: runs


@pytest.mark.parametrize("name", sorted(CALLS))
def test_pandas_inputs_with_different_indexes_are_refused(name: str) -> None:
    if name in ONE_PANEL:
        pytest.skip("one panel")
    f = pd.DataFrame(F, index=pd.period_range("2000-01", periods=T, freq="M"))
    r = pd.DataFrame(R, index=pd.period_range("2000-02", periods=T, freq="M"))
    with pytest.raises(ValueError, match="different indexes"):
        CALLS[name](r, f)


def test_results_are_the_same_in_percent_and_in_decimal_units() -> None:
    for name, call in CALLS.items():
        if name in (
            "hj_distance",
            "hj_distance_test",
            "hj_factor_selection",
            "evaluate",
            "evaluate choose",
            "compare_models",
            "premia_test",
            "premia_test gls_lm",
            "premia_test grs_far",
            "premia_test estimated",
        ):  # gross returns, and gamma, scale
            continue
        a, b = call(R, F), call(100 * R, 100 * F)
        for x, y in zip(a if isinstance(a, tuple) else [a], b if isinstance(b, tuple) else [b], strict=True):
            if isinstance(x, apt.TestResult):
                assert y.statistic == pytest.approx(x.statistic, rel=1e-6), name


def _scalars(result: Any) -> list[float]:
    """Every number a result holds outside arrays, in field order, nested results included."""
    if isinstance(result, (tuple, list)):
        return [x for item in result for x in _scalars(item)]
    if isinstance(result, dict):
        return _scalars(list(result.values()))
    if dataclasses.is_dataclass(result):
        return [x for field in dataclasses.fields(result) for x in _scalars(getattr(result, field.name))]
    if isinstance(result, (float, np.floating)):
        return [float(result)]
    return []


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("name", sorted(CALLS))
def test_results_do_not_depend_on_the_order_of_assets_or_periods(name: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    f = 0.005 + 0.04 * rng.standard_normal((T, K))
    r = f @ rng.uniform(0.5, 1.5, (K, N)) + 0.02 * rng.standard_normal((T, N))
    base = _scalars(CALLS[name](r, f))
    assert base, name
    periods = rng.permutation(T)
    assets = rng.permutation(N)
    # four_split splits the periods into four consecutive blocks on purpose, and the seeded bootstrap of
    # harvey_liu draws different periods once they are reordered; so do the rolling windows of
    # out_of_sample, the block bootstrap of the model confidence set, the consecutive folds of
    # kozak_nagel_santosh, the autocorrelation checks of advise and the seeded bootstrap of evaluate
    if name not in ORDERED_PERIODS:
        np.testing.assert_allclose(
            _scalars(CALLS[name](r[periods], f[periods])), base, rtol=1e-8, atol=1e-12, err_msg=name
        )
    np.testing.assert_allclose(
        _scalars(CALLS[name](r[:, assets], f)), base, rtol=1e-8, atol=1e-12, err_msg=name
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda: apt.fama_macbeth(R, F, lags=1.5),
        lambda: apt.rank_test(R, F, bootstrap=99.5),
        lambda: apt.sharpe_ratio(R, lags=True),
    ],
)
def test_options_of_the_wrong_type_raise_type_error(call: Callable[[], Any]) -> None:
    with pytest.raises(TypeError, match="integer"):
        call()


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: apt.fan_liao_yao(R, F, threshold_c=True), "threshold_c must be a number"),
        (lambda: apt.fan_liao_yao(R, F, threshold_c="1"), "threshold_c must be a number"),
        (lambda: apt.pesaran_yamagata(R, F, threshold_p="0.05"), "threshold_p must be a number"),
        (lambda: apt.alphas(R, F).conf_int(confidence_level="95%"), "confidence_level must be a number"),
    ],
)
def test_numeric_options_given_another_type_raise_type_error_naming_them(
    call: Callable[[], Any], match: str
) -> None:
    with pytest.raises(TypeError, match=match):
        call()


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: apt.pesaran_yamagata(R, F, threshold_p=2.0), "threshold_p"),
        (lambda: apt.fan_liao_yao(R, F, thresholding="scad"), "thresholding"),
        (lambda: apt.fan_liao_yao(R, F, threshold_c=-1), "threshold_c"),
        (lambda: apt.fan_liao_yao(R, F, threshold_c=np.inf), "threshold_c"),
        (lambda: apt.premia_test(R, F, [np.nan, 0.0]), "risk_premia"),
        (lambda: apt.premia_confidence_set(R, F[:, :1], [np.nan, 0.0]), "grid"),
        (lambda: apt.premia_confidence_set(R, F[:, :1], []), "grid"),
        (lambda: apt.sharpe_test(R[:, 0], 2 * R[:, 0]), "proportional"),
        (lambda: apt.hj_distance(1 + R, F, prices=np.zeros(N)), "prices"),
        (lambda: apt.hj_distance(1 + R[:, :1] + 1e-12 * R, F), "singular"),
        (lambda: apt.sdf_gmm(R, F, weighting="iv"), "weighting"),
        (lambda: apt.beta_test(R, F, null="one"), "null"),
        (lambda: apt.beta_test(R[:, :1], F, null="equal"), "at least 2"),
        (lambda: apt.sdf_gmm(R[:, :3], F), "more test assets than parameters"),
        (lambda: apt.sdf_gmm(R[:5], F[:5], weighting="gls"), "T > N"),
        (lambda: apt.sdf_gmm(R[:, :1] + np.arange(N) / 1000, F), "not identified"),
        (lambda: apt.evaluate(R, F, risk_free=np.ones(5)), "risk_free"),
        (lambda: apt.evaluate(R, F, lags=-1), "lags"),
        (lambda: apt.weighted_chi2_sf(1.0, [1.0, -1.0]), "non-negative"),
        (lambda: apt.weighted_chi2_sf(1.0, []), "non-empty"),
        (lambda: apt.bayes_alpha_test(R, F - F.mean(axis=0)), "zero mean"),
    ],
)
def test_bad_options_and_degenerate_cases_name_the_problem(call: Callable[[], Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _no_warnings(call)


def test_fama_macbeth_refuses_betas_collinear_with_the_intercept() -> None:
    r = F[:, :1] + 0.001 * np.arange(N)  # every asset has a beta of exactly 1
    with pytest.raises(ValueError, match="collinear with the intercept"):
        apt.fama_macbeth(r, F[:, :1])


@pytest.mark.parametrize("lags", [T, 10**6])
@pytest.mark.parametrize(
    "call",
    [
        lambda lags: apt.alphas(R, F, lags=lags),
        lambda lags: apt.fama_macbeth(R, F, lags=lags),
        lambda lags: apt.sharpe_ratio(R, lags=lags),
        lambda lags: apt.sdf_gmm(R, F, lags=lags),
        lambda lags: apt.premia_test(R, F, [0.005, 0.005], lags=lags),
    ],
)
def test_as_many_lags_as_periods_are_refused(call: Callable[[int], Any], lags: int) -> None:
    with pytest.raises(ValueError, match="lags must be less than the number of periods"):
        call(lags)


def test_a_bootstrap_needs_two_blocks_and_a_possible_number_of_draws() -> None:
    apt.fama_macbeth(R, F, lags=T // 2 - 1, bootstrap=99)
    with pytest.raises(ValueError, match="needs at least two"):
        apt.fama_macbeth(R, F, lags=T // 2, bootstrap=99)
    with pytest.raises(ValueError, match="at most 1,000,000"):
        apt.fama_macbeth(R, F, bootstrap=10**12)


def test_text_for_a_true_or_false_option_is_refused() -> None:
    for call in [
        lambda: apt.csrt(R, F, robust="False"),
        lambda: apt.grs(R, F, dropna="no"),
        lambda: apt.fama_macbeth(R, F, unbalanced="no"),
        lambda: apt.sharpe_ratio(R, dropna="no"),
        lambda: apt.premia_confidence_set(R, F[:, 0], [0.0], intercept="no"),
    ]:
        with pytest.raises(TypeError, match="must be True or False"):
            call()
    assert apt.csrt(R, F, robust=np.bool_(True)) == apt.csrt(R, F, robust=True)


@pytest.mark.parametrize(
    ("x", "weights", "expected"),
    [
        (1.0, [1e-200, 1e200], 1.0),
        (1e-300, [1e-300, 1e300], 1.0),
        (1e200, [1e-200, 1e200], 0.31731050786291415),  # one chi-square: the small weight adds nothing
        (1e200, [1e-200, 2e-200], 0.0),
    ],
)
def test_weighted_chi2_with_weights_hundreds_of_digits_apart(
    x: float, weights: list[float], expected: float
) -> None:
    assert _no_warnings(lambda: apt.weighted_chi2_sf(x, weights)) == pytest.approx(expected, rel=1e-12)


def test_complex_numbers_and_dates_are_not_read_as_numbers() -> None:
    for call in [
        lambda x: apt.adjust_pvalues(x),
        lambda x: apt.weighted_chi2_sf(1.0, x),
        lambda x: apt.premia_test(R, F, x),
        lambda x: apt.premia_confidence_set(R, F[:, 0], x),
    ]:
        for bad in [np.array([0.1 + 1j, 0.2]), np.array(["2020-01", "2020-02"], dtype="datetime64[M]")]:
            with pytest.raises(TypeError, match="must be real numbers"):
                call(bad)


def test_values_given_in_another_order_than_the_columns_are_refused() -> None:
    f = pd.DataFrame(F, columns=["Mkt", "SMB"])
    premia = pd.Series([0.005, 0.002], index=["Mkt", "SMB"])
    assert apt.premia_test(R, f, premia) == apt.premia_test(R, f, premia.to_numpy())
    with pytest.raises(ValueError, match="not in the order of the factors"):
        apt.premia_test(R, f, premia[::-1])
    r = pd.DataFrame(1 + R, columns=list("abcdef"))
    with pytest.raises(ValueError, match="not in the order of the test_assets"):
        apt.hj_distance(1 + r, f, prices=pd.Series(1.0, index=list("fedcba")))


def test_infinite_prior_settings_are_refused() -> None:
    for setting in ({"sharpe_multiple": np.inf}, {"k": np.inf}, {"k0": np.inf}):
        with pytest.raises(ValueError, match="must be finite"):
            apt.bayes_alpha_test(R, F, **setting)
    with pytest.raises(ValueError, match="too large"):
        apt.bayes_alpha_test(R, F, sharpe_multiple=1e300)


def test_premia_and_grid_values_beyond_1e8_are_refused_rather_than_overflowing() -> None:
    with pytest.raises(ValueError, match="risk_premia must be at most 1e8"):
        apt.premia_test(R, F, [1e300, 0])
    with pytest.raises(ValueError, match="grid values must be at most 1e8"):
        apt.premia_confidence_set(R, F[:, :1], [0.0, 1e300])


def test_data_repeated_in_a_single_series_or_an_unbalanced_panel_is_refused() -> None:
    twice = np.r_[R[:, 0], R[:, 0]]
    with pytest.raises(ValueError, match="periods 1 to 12 and 121 to 132 have the same values"):
        apt.sharpe_ratio(twice)
    with pytest.raises(ValueError, match="same values in every column of returns1 and returns2"):
        apt.sharpe_test(twice, np.r_[R[:, 1], R[:, 1]])
    with pytest.raises(ValueError, match="periods 1 and 121 have the same values"):
        apt.fama_macbeth(np.vstack([R, R]), np.vstack([F, F]), unbalanced=True)
    coarse = np.round(np.abs(RNG.normal(0, 0.01, 240)), 2)  # a risk-free rate in percent repeats by chance
    apt.sharpe_ratio(coarse)


def test_compare_models_checks_the_values_of_every_model_and_the_risk_free_rate() -> None:
    with pytest.raises(ValueError, match="factors of 'a' column 0 looks like gross returns"):
        apt.compare_models(R, {"a": 1 + F})
    rf = np.r_[np.full(60, 0.9), np.full(60, 1.1)] + 0.05 * RNG.standard_normal(T)  # percent, 1980-81
    apt.compare_models(100 * R, {"a": 100 * F}, risk_free=rf)


def test_a_polars_lazyframe_is_refused_with_the_way_out() -> None:
    pl = pytest.importorskip("polars")
    lazy = pl.DataFrame(R).lazy()
    for call in (lambda: apt.grs(lazy, F), lambda: apt.check_data(lazy, F), lambda: apt.align(lazy, lazy)):
        with pytest.raises(TypeError, match="collect"):
            call()


def test_a_factor_with_a_huge_level_is_exact_or_refused() -> None:
    for level in (1e2, 1e4, 1e6, 1e8 / 2):
        a, b = apt.alphas(R, F + level), apt.alphas(R, F)
        np.testing.assert_allclose(a.rsquared, b.rsquared, rtol=1e-7)
        np.testing.assert_allclose(a.alphas, b.alphas - level * b.betas.sum(axis=1), rtol=1e-6)
        assert apt.pesaran_cd(R, F + level).statistic == pytest.approx(
            apt.pesaran_cd(R, F).statistic, rel=1e-6
        )
    limit = [t(R, F + 1e4).statistic for t in (apt.grs, apt.pesaran_yamagata)]  # as the level grows
    for level in (1e6, 1e8 / 2):
        got = [t(R, F + level).statistic for t in (apt.grs, apt.pesaran_yamagata)]
        assert got == pytest.approx(limit, rel=1e-4)
    with pytest.raises(ValueError, match="subtract its mean"):
        apt.harvey_liu(R, F + 1e6, bootstrap=99)
    with pytest.raises(ValueError, match="subtract its mean"):
        apt.huberman_kandel(R, F + 1e4, robust=True)


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (lambda: apt.fama_macbeth(R, F, bootstrap=99, rng=1.5), TypeError, "rng must be .* got 1.5"),
        (lambda: apt.model_confidence_set(np.abs(R), rng=-1), ValueError, "rng must be .* got -1"),
        (lambda: apt.grs([["a", "b"]] * 60, F[:60]), TypeError, "test_assets must be numbers"),
        (
            lambda: apt.grs([[0.1, 0.2], [0.3]], F[:2]),
            ValueError,
            "test_assets must have rows of equal length",
        ),
        (lambda: apt.advise(R, F, dropna="no", traded=True), TypeError, "dropna must be True or False"),
        (lambda: apt.fama_macbeth(R, F, weighting="wls"), ValueError, "'ols' or 'gls', got 'wls'"),
        (
            lambda: apt.monotonicity_test(np.full((60, 3), np.nan), dropna=True),
            ValueError,
            "no period has complete data in returns$",
        ),
        (lambda: apt.grs("returns.csv", F), TypeError, "got text .returns.csv.: .* aptests.read_returns"),
        (lambda: apt.grs(R, ["Mkt-RF", "SMB"]), TypeError, "factors must be numbers, got text .Mkt-RF."),
        (lambda: apt.grs({"a": R[:, 0]}, F), TypeError, r"got a dict; use pandas.DataFrame\(test_assets\)"),
        (lambda: apt.grs(None, F), ValueError, "test_assets must be an array or data frame .* got None"),
        (lambda: apt.evaluate(R, F, risk_free=0.002), ValueError, "risk_free must be an array .* got 0.002"),
        (lambda: apt.grs(R[:5], F[:5]), ValueError, "use fewer test assets or more periods"),
        (lambda: apt.align([R, F]), ValueError, "as separate arguments"),
        (lambda: apt.tests_frame(apt.alphas(R, F)), TypeError, r"its own table, to_frame\(\)"),
        (lambda: apt.read_returns("https://example.org/a.csv"), ValueError, "download the file first"),
        (lambda: apt.grs_power(10, 240, 3, 0.2), ValueError, "nobs, n_assets and n_factors in that order"),
    ],
)
def test_messages_name_the_argument_and_the_value(call, error, message) -> None:
    with pytest.raises(error, match=message):
        call()
