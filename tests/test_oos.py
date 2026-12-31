from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import aptests as apt


def _market_and_value(t: int = 300, seed: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Ten test assets priced by two traded factors."""
    rng = np.random.default_rng(seed)
    f = np.array([0.006, 0.003]) + np.array([0.045, 0.03]) * rng.standard_normal((t, 2))
    r = f @ rng.uniform(0.3, 1.4, (2, 10)) + 0.02 * rng.standard_normal((t, 10))
    return r, f


@pytest.mark.parametrize("expanding", [False, True])
def test_out_of_sample_measures_follow_their_definitions_period_by_period(expanding: bool) -> None:
    r, f = _market_and_value()
    res = apt.out_of_sample(r, {"CAPM": f[:, :1], "two": f}, window=120, expanding=expanding)
    for m, x in enumerate((f[:, :1], f)):
        fitted, predicted, tangency = [], [], []
        for t in range(120, len(r)):
            rows = slice(0 if expanding else t - 120, t)
            design = np.column_stack([np.ones(t - rows.start), x[rows]])
            beta = np.linalg.lstsq(design, r[rows], rcond=None)[0][1:]
            lam, cov = x[rows].mean(axis=0), np.cov(x[rows], rowvar=False, bias=True).reshape(len(beta), -1)
            fitted.append(x[t] @ beta)
            predicted.append(lam @ beta)
            tangency.append(x[t] @ np.linalg.solve(cov, lam))
        out, fitted, predicted = r[120:], np.array(fitted), np.array(predicted)
        assert res.sharpe_ratios[m] == pytest.approx(np.mean(tangency) / np.std(tangency, ddof=1), rel=1e-10)
        assert res.rms_alphas[m] == pytest.approx(
            np.sqrt(np.mean((out - fitted).mean(axis=0) ** 2)), rel=1e-10
        )
        assert res.total_rsquared[m] == pytest.approx(
            1 - np.sum((out - fitted) ** 2) / np.sum(out**2), rel=1e-10
        )
        assert res.predictive_rsquared[m] == pytest.approx(
            1 - np.sum((out - predicted) ** 2) / np.sum(out**2), rel=1e-10
        )
        np.testing.assert_allclose(res.losses[:, m], ((out - predicted) ** 2).mean(axis=1), rtol=1e-10)
    assert res.losses.shape == (180, 2) and res.nobs == 300 and res.window == 120
    assert list(res.to_frame().index) == ["CAPM", "two"]


def test_out_of_sample_uses_half_the_periods_by_default_and_drops_missing_ones_with_dropna() -> None:
    r, f = _market_and_value()
    assert apt.out_of_sample(r, {"two": f}).window == 150
    holed = r.copy()
    holed[[3, 200], 2] = np.nan
    res = apt.out_of_sample(holed, {"two": f}, window=100, dropna=True)
    assert (res.nobs, res.n_dropped) == (298, 2)
    expected = apt.out_of_sample(np.delete(r, [3, 200], 0), {"two": np.delete(f, [3, 200], 0)}, window=100)
    np.testing.assert_array_equal(res.losses, expected.losses)


@pytest.mark.parametrize(
    ("models", "options", "message"),
    [
        ({}, {}, "models is empty"),
        ([1], {}, "models must map a name"),
        ({"a": "f"}, {"window": 3}, "window must be from 4"),
        ({"a": "f"}, {"window": 299}, "to 298"),
        ({"a": "f"}, {"window": 50.0}, "window must be an integer"),
    ],
)
def test_out_of_sample_refuses_inputs_it_cannot_use(models: object, options: dict, message: str) -> None:
    r, f = _market_and_value()
    if isinstance(models, dict):
        models = {k: f for k in models}
    with pytest.raises((ValueError, TypeError), match=message):
        apt.out_of_sample(r, models, **options)  # type: ignore[arg-type]


def _losses(t: int = 300, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((t, 5)) + rng.standard_normal((t, 1))
    return 1 + np.array([0.0, 0.0, 0.02, 0.3, 0.5]) + 0.3 * e


@pytest.mark.parametrize("method", ["range", "max"])
def test_the_set_keeps_the_models_with_mcs_pvalues_above_one_minus_the_level(method: str) -> None:
    x = pd.DataFrame(_losses(), columns=list("ABCDE"))
    res = apt.model_confidence_set(x, method=method, lags=2, rng=1)
    assert res.pvalues.max() == 1 and res.included[0] in "AB"
    assert res.included == [n for n, p in zip(res.names, res.pvalues, strict=True) if p > 0.1]
    assert set(res.included) | set(res.eliminated) == set("ABCDE") and "E" in res.eliminated
    order = [res.names.index(n) for n in res.eliminated]
    assert np.all(np.diff(res.pvalues[order]) >= 0)  # eliminated worst first, p-values only rise
    assert apt.model_confidence_set(x, method=method, lags=2, rng=1) == res
    wider = apt.model_confidence_set(x, method=method, lags=2, rng=1, confidence_level=0.99)
    assert set(res.included) <= set(wider.included)
    assert "MCS p-value" in res.summary() and res.lags == 2 and res.n_draws == 999


def test_auto_lags_choose_the_block_length_from_the_losses() -> None:
    from aptests._bootstrap import block_lags

    x = _losses()
    assert apt.model_confidence_set(x, rng=0).lags == block_lags(x)


@pytest.mark.parametrize(
    ("losses", "options", "message"),
    [
        (np.ones((50, 1)), {}, "at least two models"),
        (None, {"method": "sum"}, "method must be 'range' or 'max'"),
        (None, {"bootstrap": 0}, "model_confidence_set is a bootstrap test"),
        (None, {"lags": "andrews"}, "needs a block length"),
        (np.column_stack([_losses()[:, 0]] * 2), {}, "by the same amount in every period"),
        (np.column_stack([_losses()[:, 0]] * 2), {"method": "max"}, "by the same amount in every period"),
        (np.where(np.arange(300)[:, None] == 4, np.nan, _losses()), {}, "dropna=True"),
    ],
)
def test_the_model_confidence_set_refuses_inputs_it_cannot_use(
    losses: object, options: dict, message: str
) -> None:
    with pytest.raises((ValueError, TypeError), match=message):
        apt.model_confidence_set(_losses() if losses is None else losses, rng=0, **options)


def test_the_result_runs_the_model_confidence_set_with_the_models_names() -> None:
    r, f = _market_and_value()
    res = apt.out_of_sample(r, {"CAPM": f[:, :1], "two": f}, window=120)
    mcs = res.model_confidence_set(rng=3, lags=1)
    plain = apt.model_confidence_set(res.losses, rng=3, lags=1)
    assert mcs.names == ["CAPM", "two"] and set(mcs.included) | set(mcs.eliminated) == {"CAPM", "two"}
    np.testing.assert_array_equal(mcs.pvalues, plain.pvalues)


def test_the_default_window_leaves_room_for_the_widest_model() -> None:
    r, f = _market_and_value(t=12)
    wide = np.hstack([f, f[:, :1] ** 2, f[:, 1:] ** 2, f[:, :1] * f[:, 1:]])
    assert apt.out_of_sample(r, {"five": wide}).window == 7


def test_a_factor_constant_within_a_window_is_refused_with_the_window_named() -> None:
    r, f = _market_and_value(t=120)
    f[:40, 1] = 0.0
    with pytest.raises(ValueError, match="window ending at period 30"):
        apt.out_of_sample(r, {"two": f}, window=30)


def test_the_confidence_set_refuses_negative_lags_too_few_periods_and_text_flags() -> None:
    x = _losses()
    with pytest.raises(ValueError, match="non-negative"):
        apt.model_confidence_set(x, lags=-1)
    with pytest.raises(ValueError, match="too few periods"):
        apt.model_confidence_set(x[:2], lags=0)
    with pytest.raises(TypeError, match="dropna must be True or False"):
        apt.model_confidence_set(x, dropna="no")  # type: ignore[arg-type]
    assert apt.model_confidence_set(x[:6], rng=0).lags >= 0  # automatic lags on a short sample


def test_the_result_holds_the_method_given_and_copies_up_to_rounding_error_are_refused() -> None:
    rng = np.random.default_rng(0)
    losses = rng.standard_normal((100, 3)) ** 2
    for method, label in (("range", "T_R "), ("max", "T_max ")):
        res = apt.model_confidence_set(losses, method=method, bootstrap=99, rng=0)
        assert res.method == method and label in res.summary()
    f = 0.005 + 0.04 * rng.standard_normal((120, 1))
    r = f @ rng.uniform(0.5, 1.5, (1, 5)) + 0.02 * rng.standard_normal((120, 5))
    for method in ("range", "max"):
        with pytest.raises(ValueError, match="by the same amount in every period"):
            apt.out_of_sample(r, {"decimals": f, "percent": 100 * f}).model_confidence_set(method=method)


def test_a_model_whose_factors_stand_still_out_of_sample_is_named() -> None:
    rng = np.random.default_rng(0)
    f = 0.04 * rng.standard_normal((100, 1))
    f[60:] = 0.0  # a sparse factor
    r = f + 0.02 * rng.standard_normal((100, 4))
    with pytest.raises(
        ValueError, match="model 'sparse': the returns of its portfolio do not vary over the 40 out-of-sample"
    ):
        apt.out_of_sample(r, {"sparse": f}, window=60, expanding=True)


def test_the_confidence_level_is_printed_without_rounding() -> None:
    losses = np.random.default_rng(0).random((60, 3))
    res = apt.model_confidence_set(losses, confidence_level=0.975, bootstrap=99, rng=0)
    assert "in the 97.5% set" in res.summary()


@pytest.mark.parametrize("expanding", [False, True])
@pytest.mark.parametrize("data", ["plain", "nearly collinear", "level", "calm then wild"])
def test_moving_windows_equal_a_fit_of_each_window_on_its_own(data, expanding) -> None:
    from aptests.oos import _fit, _moving_fits

    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((700, 3))
    if data == "nearly collinear":
        f[:, 2] = f[:, 0] + 1e-4 * f[:, 2]
    if data == "calm then wild":
        f[:350] /= 1000
    r = f @ rng.uniform(0.3, 1.4, (3, 4)) + 0.03 * rng.standard_normal((700, 4))
    if data == "level":
        f[:, 0] += 50
    accurate = 0
    for these, *fits, good in _moving_fits(f, r, 60, expanding):
        for i in np.flatnonzero(good):
            end = 60 + these.start + int(i)
            rows = slice(0 if expanding else end - 60, end)
            for got, expected in zip(fits, _fit(f[rows], r[rows]), strict=True):
                np.testing.assert_allclose(got[i], expected, rtol=1e-8, atol=1e-10 * np.abs(expected).max())
        accurate += good.sum()
    assert accurate == {"plain": 640, "level": 640, "nearly collinear": 0}.get(data, accurate)


@pytest.mark.parametrize(("in_factor", "in_asset"), [(1e3, 1e3), (5e5, 0.0), (5e5, 1e7)])
def test_a_spike_that_has_left_the_window_leaves_no_rounding_error(in_factor: float, in_asset: float) -> None:
    from aptests.oos import _moving_fits

    rng = np.random.default_rng(0)
    f = rng.standard_normal((300, 2))
    r = f @ rng.standard_normal((2, 4)) + rng.standard_normal((300, 4))
    f[100, 0] += in_factor
    r[120, 1] += in_asset
    checked = 0
    for windows, _, beta, _, good in _moving_fits(f, r, 30, False):
        for j in np.flatnonzero(good):
            rows = slice(windows.start + j, windows.start + j + 30)
            x, y = f[rows] - f[rows].mean(axis=0), r[rows] - r[rows].mean(axis=0)
            np.testing.assert_allclose(beta[j], np.linalg.lstsq(x, y, rcond=None)[0], rtol=1e-6, atol=1e-7)
            checked += 1
    assert checked  # the others go to _fit


def test_out_of_sample_refuses_an_evaluation_sample_of_zeros() -> None:
    rng = np.random.default_rng(7)
    f = 0.005 + 0.04 * rng.standard_normal((60, 1))
    r = 0.8 * f + 0.02 * rng.standard_normal((60, 2))
    r[40:] = 0
    with pytest.raises(ValueError, match="zero in all 20 out-of-sample periods"):
        apt.out_of_sample(r, {"model": f}, window=40)


def test_models_with_different_dates_are_refused_when_the_test_assets_have_none() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((120, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((120, 6))
    early = pd.date_range("2000-01-01", periods=120, freq="MS")
    models = {"a": pd.DataFrame(f, early), "b": pd.DataFrame(f[:, :1], early + pd.DateOffset(years=3))}
    with pytest.raises(ValueError, match="factors of 'a' and factors of 'b' have different indexes"):
        apt.out_of_sample(r, models)
