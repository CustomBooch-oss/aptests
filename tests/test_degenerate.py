"""Degenerate data and bad options raise clear errors, never warnings, NaN or linear-algebra errors."""

from __future__ import annotations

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

# Each takes (factors, test_assets) as excess returns.
CALLS: dict[str, Callable[[Any, Any], Any]] = {
    "grs": apt.grs,
    "pesaran_yamagata": apt.pesaran_yamagata,
    "kan_zhou_f1": apt.kan_zhou_f1,
    "kan_zhou_f2": apt.kan_zhou_f2,
    "huberman_kandel": apt.huberman_kandel,
    "kempf_memmel": apt.kempf_memmel,
    "step_down": apt.step_down,
    "bayes_alpha_test": apt.bayes_alpha_test,
    "beta_test": apt.beta_test,
    "beta_test robust": lambda f, r: apt.beta_test(f, r, robust=True),
    "rank_test": apt.rank_test,
    "rank_test no intercept": lambda f, r: apt.rank_test(f, r, intercept=False),
    "premia_test": lambda f, r: apt.premia_test(f, r, np.full(np.shape(f)[1], 0.005)),
    "fama_macbeth": apt.fama_macbeth,
    "fama_macbeth gls": lambda f, r: apt.fama_macbeth(f, r, weighting="gls"),
    "hj_distance": lambda f, r: apt.hj_distance(f, 1 + r),
    "evaluate": lambda f, r: apt.evaluate(f, r, risk_free=np.full(len(r), 0.002)),
}
# Which calls must refuse data where a test asset is constant, duplicated or equal to a factor.
# The others are well defined there: a risk-free asset in HJ, factors used as test assets in
# Fama-MacBeth and the premia test, duplicated assets in Pesaran-Yamagata.
NEEDS_INVERTIBLE_RESIDUALS = {
    "grs",
    "kan_zhou_f1",
    "kan_zhou_f2",
    "huberman_kandel",
    "kempf_memmel",
    "step_down",
    "bayes_alpha_test",
    "beta_test",
    "beta_test robust",
    "rank_test",
}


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
        _no_warnings(lambda: CALLS[name](f, R))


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
            _no_warnings(lambda: CALLS[name](F, r))
        return
    try:
        res = _no_warnings(lambda: CALLS[name](F, r))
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
        CALLS[name](F, r)
    with pytest.raises(ValueError, match="same number of periods"):
        CALLS[name](F[:-1], R)
    with pytest.raises(ValueError, match="1-D or 2-D"):
        CALLS[name](F[:, :, None], R)


@pytest.mark.parametrize("name", sorted(CALLS))
def test_pandas_inputs_with_different_indexes_are_refused(name: str) -> None:
    f = pd.DataFrame(F, index=pd.period_range("2000-01", periods=T, freq="M"))
    r = pd.DataFrame(R, index=pd.period_range("2000-02", periods=T, freq="M"))
    with pytest.raises(ValueError, match="different indexes"):
        CALLS[name](f, r)


def test_results_are_the_same_in_percent_and_in_decimal_units() -> None:
    for name, call in CALLS.items():
        if name in ("hj_distance", "evaluate", "premia_test"):  # gross returns, and gamma, scale
            continue
        a, b = call(F, R), call(100 * F, 100 * R)
        for x, y in zip(a if isinstance(a, tuple) else [a], b if isinstance(b, tuple) else [b], strict=True):
            if isinstance(x, apt.TestResult):
                assert y.statistic == pytest.approx(x.statistic, rel=1e-6), name


@pytest.mark.parametrize(
    "call",
    [
        lambda: apt.fama_macbeth(F, R, lags=1.5),
        lambda: apt.rank_test(F, R, bootstrap=9.5),
        lambda: apt.sharpe_ratio(R, lags=True),
    ],
)
def test_options_of_the_wrong_type_raise_type_error(call: Callable[[], Any]) -> None:
    with pytest.raises(TypeError, match="integer"):
        call()


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: apt.fama_macbeth(F, R).se("hac"), "unknown standard-error type"),
        (lambda: apt.pesaran_yamagata(F, R, threshold_p=2.0), "threshold_p"),
        (lambda: apt.premia_test(F, R, [np.nan, 0.0]), "gamma"),
        (lambda: apt.premia_confidence_set(F[:, :1], R, [np.nan, 0.0]), "grid"),
        (lambda: apt.premia_confidence_set(F[:, :1], R, []), "grid"),
        (lambda: apt.sharpe_test(R[:, 0], 2 * R[:, 0]), "proportional"),
        (lambda: apt.hj_distance(F, 1 + R, prices=np.zeros(N)), "prices"),
        (lambda: apt.hj_distance(F, 1 + R[:, :1] + 1e-12 * R), "singular"),
        (lambda: apt.evaluate(F, R, risk_free=np.ones(5)), "risk_free"),
        (lambda: apt.evaluate(F, R, lags=-1), "lags"),
        (lambda: apt.weighted_chi2_sf(1.0, [1.0, -1.0]), "non-negative"),
        (lambda: apt.weighted_chi2_sf(1.0, []), "non-empty"),
        (lambda: apt.bayes_alpha_test(F - F.mean(axis=0), R), "zero mean"),
    ],
)
def test_bad_options_and_degenerate_cases_name_the_problem(call: Callable[[], Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _no_warnings(call)


def test_fama_macbeth_refuses_betas_collinear_with_the_intercept() -> None:
    r = F[:, :1] + 0.001 * np.arange(N)  # every asset has a beta of exactly 1
    with pytest.raises(ValueError, match="collinear with the intercept"):
        apt.fama_macbeth(F[:, :1], r)
