from __future__ import annotations

from collections.abc import Callable

import independent
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import aptests as apt


def _panel(seed: int, t: int, n: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Three priced factors and N misspecified test assets (each has its own pricing error)."""
    rng = np.random.default_rng(seed)
    f = 0.006 + 0.045 * rng.standard_normal((t, 3))
    r = 0.01 * rng.standard_normal(n) + f @ rng.uniform(0.3, 1.5, (3, n)) + 0.03 * rng.standard_normal((t, n))
    return f, r


def _rsquared(r: np.ndarray, f: np.ndarray, weighting: str) -> float:
    return apt.fama_macbeth(r, f, weighting=weighting).rsquared  # type: ignore[arg-type]


@pytest.mark.parametrize("weighting", ["ols", "gls"])
def test_non_nested_standard_error_matches_the_jackknife(weighting: str) -> None:
    f, r = _panel(5, 400)
    a, b = f[:, :2], f[:, 1:]
    z = apt.rsquared_test(r, a, b, weighting=weighting).statistic  # type: ignore[arg-type]
    t = len(r)
    keep = np.ones(t, dtype=bool)
    loo = []
    for i in range(t):
        keep[i] = False
        loo.append(_rsquared(r[keep], a[keep], weighting) - _rsquared(r[keep], b[keep], weighting))
        keep[i] = True
    d = np.asarray(loo)
    jackknife_se = np.sqrt((t - 1) / t * np.sum((d - d.mean()) ** 2))
    diff = _rsquared(r, a, weighting) - _rsquared(r, b, weighting)
    assert z == pytest.approx(diff / jackknife_se, rel=0.03)


def test_swapping_non_nested_models_flips_the_sign() -> None:
    f, r = _panel(1, 300)
    ab = apt.rsquared_test(r, f[:, :2], f[:, 1:], fixed_b=False)
    ba = apt.rsquared_test(r, f[:, 1:], f[:, :2], fixed_b=False)
    assert ba.statistic == pytest.approx(-ab.statistic, rel=1e-12)
    assert ba.pvalue == pytest.approx(ab.pvalue, rel=1e-12)
    assert ab.distribution == "normal"


def test_nested_test_keeps_its_size_when_the_extra_factor_is_not_priced() -> None:
    rng = np.random.default_rng(3)
    b = rng.uniform(0.3, 1.5, (2, 10))
    p = []
    for _ in range(300):
        f = np.column_stack([0.005 + 0.04 * rng.standard_normal(400), 0.04 * rng.standard_normal(400)])
        r = f @ b + 0.03 * rng.standard_normal((400, 10))  # the second factor has mean zero: no premium
        p.append(apt.rsquared_test(r, f[:, :1], f).pvalue)
    assert 0.02 < np.mean(np.asarray(p) < 0.05) < 0.09


def test_models_spanning_the_same_factors_are_refused() -> None:
    f, r = _panel(4, 200)
    with pytest.raises(ValueError, match="span the same factors"):
        apt.rsquared_test(r, f[:, :2], f[:, :2] @ np.array([[1.0, 1.0], [0.0, 2.0]]))


def _jackknife_se(stat: Callable[[np.ndarray], float], t: int) -> float:
    keep = np.ones(t, dtype=bool)
    loo = []
    for i in range(t):
        keep[i] = False
        loo.append(stat(keep))
        keep[i] = True
    d = np.asarray(loo)
    return float(np.sqrt((t - 1) / t * np.sum((d - d.mean()) ** 2)))


def _theta2(f: np.ndarray) -> float:
    mu = f.mean(axis=0)
    fc = f - mu
    return float(mu @ np.linalg.solve(fc.T @ fc / len(f), mu))


def test_non_nested_sharpe_test_standard_error_matches_the_jackknife() -> None:
    rng = np.random.default_rng(5)
    f = 0.004 + 0.04 * rng.standard_t(6, (600, 3)) / np.sqrt(1.5)
    f[:, 1] += 0.3 * f[:, 0]
    a, b = f[:, :2], f[:, [2]]
    z = apt.sharpe_model_test(a, b).statistic
    se = _jackknife_se(lambda k: _theta2(a[k]) - _theta2(b[k]), len(f))
    assert z == pytest.approx((_theta2(a) - _theta2(b)) / se, rel=0.03)
    assert apt.sharpe_model_test(b, a).statistic == pytest.approx(-z, rel=1e-12)


@pytest.mark.parametrize("lags", [0, 3])
def test_nested_sharpe_test_is_the_robust_wald_test_of_the_extra_alpha(lags: int) -> None:
    rng = np.random.default_rng(6)
    f = 0.004 + 0.04 * rng.standard_normal((500, 2)) * (1 + np.abs(rng.standard_normal((500, 1))))
    kw = (
        {"cov_type": "HC0"}
        if lags == 0
        else {"cov_type": "HAC", "cov_kwds": {"maxlags": lags, "use_correction": False}}
    )
    ols = sm.OLS(f[:, 1], sm.add_constant(f[:, 0])).fit(**kw)
    res = apt.sharpe_model_test(f[:, [0]], f, lags=lags)
    assert res.statistic == pytest.approx(ols.tvalues[0] ** 2, rel=1e-10)
    assert res.df == (1.0, (lags + 1) / 500)


def _hj_closed_form(r: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, float]:
    """lambda and delta^2 of the HJ distance in closed form (fast enough for a jackknife)."""
    t = len(r)
    d = r.T @ np.hstack([np.ones((t, 1)), f]) / t
    g = r.T @ r / t
    lam = np.linalg.solve(d.T @ np.linalg.solve(g, d), d.T @ np.linalg.solve(g, np.ones(r.shape[1])))
    e = d @ lam - 1.0
    return lam, float(e @ np.linalg.solve(g, e))


def test_non_nested_hj_test_standard_error_matches_the_jackknife() -> None:
    f, r = _panel(7, 500)
    r = 1.005 + r

    def d2(rows: np.ndarray, cols: list[int]) -> float:
        return _hj_closed_form(r[rows], f[rows][:, cols])[1]

    every = np.ones(len(r), dtype=bool)
    z = apt.hj_distance_test(r, f[:, :2], f[:, 1:]).statistic
    se = _jackknife_se(lambda k: d2(k, [0, 1]) - d2(k, [1, 2]), len(r))
    assert z == pytest.approx((d2(every, [0, 1]) - d2(every, [1, 2])) / se, rel=0.03)


def test_nested_hj_test_is_the_wald_test_of_the_extra_sdf_coefficient() -> None:
    f, r = _panel(8, 400)
    r = 1.005 + r
    res = apt.hj_distance_test(r, f[:, [1]], f[:, [0, 1]], lags=2)
    fit = apt.hj_distance(r, f[:, [0, 1]], lags=2)
    lam, var = fit.params[1], fit.cov["misspecification_robust"][1, 1]
    assert res.statistic == pytest.approx(lam**2 / var, rel=1e-12)


def test_sharpe_test_refuses_factor_sets_spanning_the_same_factors() -> None:
    f, _ = _panel(4, 200)
    with pytest.raises(ValueError, match="span the same factors"):
        apt.sharpe_model_test(f[:, :2], f[:, :2] @ np.array([[1.0, 1.0], [0.0, 2.0]]))


def _rsquared_from_moments(theta: np.ndarray, n: int, k: int, cols: list[int], gls: bool) -> float:
    """Cross-sectional R-squared (intercept included) as a function of the sample moments
    E[r], E[f], E[r f'], E[f f'] (and E[r r'] for GLS), written without aptests' code."""
    mu_r, mu_f = theta[:n], theta[n : n + k]
    erf = theta[n + k : n + k + n * k].reshape(n, k)
    eff = theta[n + k + n * k : n + k + n * k + k * k].reshape(k, k)
    cov_rf, cov_ff = erf - np.outer(mu_r, mu_f), eff - np.outer(mu_f, mu_f)
    beta = cov_rf[:, cols] @ np.linalg.inv(cov_ff[np.ix_(cols, cols)])
    w = np.eye(n)
    if gls:
        w = np.linalg.inv(theta[n + k + n * k + k * k :].reshape(n, n) - np.outer(mu_r, mu_r))
    x = np.column_stack([np.ones(n), beta])
    e = mu_r - x @ np.linalg.solve(x.T @ w @ x, x.T @ w @ mu_r)
    e0 = mu_r - np.sum(w @ mu_r) / np.sum(w)
    return float(1 - (e @ w @ e) / (e0 @ w @ e0))


@pytest.mark.parametrize("weighting", ["ols", "gls"])
@pytest.mark.parametrize("lags", [0, 3])
def test_non_nested_rsquared_test_equals_the_delta_method_on_sample_moments(
    weighting: str, lags: int
) -> None:
    # An outside check that shares no code or algebra with aptests: both R-squared written as
    # functions of sample moments, numerical gradients, and the moments' (Newey-West) covariance.
    rng = np.random.default_rng(3)
    t, n, k = 600, 12, 3
    g = 0.005 + 0.04 * rng.standard_normal((t, k))
    b = rng.uniform(-0.5, 1.5, (n, k))
    noise = 0.02 * rng.standard_normal((t, n)) + 0.002 * rng.standard_normal(n)
    r = 0.002 + b @ np.array([0.006, 0.003, -0.002]) + (g - g.mean(0)) @ b.T + noise
    gls = weighting == "gls"
    parts = [r, g, np.einsum("ti,tj->tij", r, g).reshape(t, -1), np.einsum("ti,tj->tij", g, g).reshape(t, -1)]
    m = np.hstack([*parts, np.einsum("ti,tj->tij", r, r).reshape(t, -1)] if gls else parts)
    theta = m.mean(axis=0)

    def diff(th: np.ndarray) -> float:
        return _rsquared_from_moments(th, n, k, [0, 1], gls) - _rsquared_from_moments(th, n, k, [0, 2], gls)

    grad = np.empty_like(theta)
    for i in range(theta.size):
        h = 1e-6 * max(abs(theta[i]), 1e-4)
        up, down = theta.copy(), theta.copy()
        up[i] += h
        down[i] -= h
        grad[i] = (diff(up) - diff(down)) / (2 * h)
    s = independent.bartlett(m, lags)
    z = diff(theta) / np.sqrt(grad @ s @ grad / t)
    res = apt.rsquared_test(r, g[:, [0, 1]], g[:, [0, 2]], weighting=weighting, lags=lags)
    assert res.statistic == pytest.approx(z, rel=1e-7)


def test_models_nested_by_a_combination_or_other_units_are_refused() -> None:
    f, r = _panel(3, 400)
    small = f[:, :1]
    for large in (np.column_stack([f[:, 0] + f[:, 1], f[:, 1]]), np.column_stack([100 * f[:, 0], f[:, 1]])):
        for test in (
            lambda a, b: apt.sharpe_model_test(a, b),
            lambda a, b: apt.rsquared_test(r, a, b),
            lambda a, b: apt.hj_distance_test(1 + r, a, b),
        ):
            with pytest.raises(ValueError, match="factors1 are combinations of factors2"):
                test(small, large)
            with pytest.raises(ValueError, match="factors2 are combinations of factors1"):
                test(large, small)


def _named_models() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], np.ndarray]:
    f, r = _panel(4, 240)
    assets = pd.DataFrame(r).add_prefix("p")
    factors = pd.DataFrame(f[:, :3], columns=["Mkt", "SMB", "HML"])
    models = {"CAPM": factors[["Mkt"]], "FF3": factors}
    return assets, factors, models, np.full(240, 0.002)


def test_compare_models_holds_the_results_of_the_separate_functions() -> None:
    r, _, models, rf = _named_models()
    res = apt.compare_models(r, models, risk_free=rf, lags=2)
    frame = res.to_frame()
    assert list(frame.index) == ["CAPM", "FF3"] and list(frame["n_factors"]) == [1, 3]
    for name, f in models.items():
        a, fm = apt.alphas(r, f, lags=2), apt.fama_macbeth(r, f, lags=2)
        assert res.alphas[name] == a and res.fama_macbeth[name] == fm and res.grs[name] == apt.grs(r, f)
        assert res.hj_distance[name].distance == pytest.approx(
            apt.hj_distance(1.002 + r, f).distance, rel=1e-9
        )
        row = frame.loc[name]
        assert row["grs_pvalue"] == apt.grs(r, f).pvalue and row["rsquared"] == fm.rsquared
        assert row["mean_absolute_alpha"] == a.mean_absolute_alpha
        x = f.to_numpy()
        assert row["sharpe_ratio"] == pytest.approx(
            np.sqrt(x.mean(0) @ np.linalg.solve(np.cov(x.T, bias=True).reshape(x.shape[1], -1), x.mean(0)))
        )
    text = res.summary()
    assert "T = 240" in text and "HJ dist." in text and len(text.splitlines()) == 7
    assert "hj_distance" not in apt.compare_models(r, models).to_frame()


def test_compare_models_drops_a_period_missing_in_any_model_for_all_of_them() -> None:
    r, f, models, rf = _named_models()
    f.iloc[3, 2] = np.nan  # only in FF3
    r.iloc[8, 0] = np.nan
    rf[11] = np.nan
    models = {"CAPM": f[["Mkt"]], "FF3": f}
    res = apt.compare_models(r, models, risk_free=rf, dropna=True)
    keep = [i for i in range(240) if i not in (3, 8, 11)]
    expected = apt.compare_models(
        r.iloc[keep], {n: m.iloc[keep] for n, m in models.items()}, risk_free=rf[keep]
    )
    pd.testing.assert_frame_equal(res.to_frame(), expected.to_frame())
    assert (res.nobs, res.n_dropped) == (237, 3) and "3 of 240 periods dropped" in res.summary()
    for name in models:
        for result in (res.grs[name], res.alphas[name], res.fama_macbeth[name], res.hj_distance[name]):
            assert (result.nobs, result.n_dropped) == (237, 3)
    with pytest.raises(ValueError, match=r"factors of 'FF3' contains NaN .* in column 'HML'"):
        apt.compare_models(r.fillna(0), models)
    with pytest.raises(ValueError, match="risk_free contains NaN"):
        apt.compare_models(r.fillna(0), {"CAPM": f[["Mkt"]]}, risk_free=rf)


def test_compare_models_reports_a_test_that_cannot_run_and_refuses_bad_models() -> None:
    rng = np.random.default_rng(0)
    r, f = 0.05 * rng.standard_normal((60, 80)), 0.04 * rng.standard_normal((60, 2))
    res = apt.compare_models(r, {"wide": f})
    assert "needs T - K - N >= 1" in res.grs["wide"] and np.isnan(res.to_frame().loc["wide", "grs"])
    assert "n/a" in res.summary()
    for models, error, message in [
        (f, TypeError, "models must map a name"),
        ({}, ValueError, "models is empty"),
        ({"a": f, "b": f[:-1]}, ValueError, "factors of 'b' and test_assets need the same number"),
        ({"a": f * 0}, ValueError, "factors of 'a' column 0 is constant"),
    ]:
        with pytest.raises(error, match=message):
            apt.compare_models(r, models)


def test_compare_models_refuses_two_models_with_the_same_name() -> None:
    r, f, _, _ = _named_models()
    with pytest.raises(ValueError, match="models has more than one '1'"):
        apt.compare_models(r, {1: f, "1": f})


def test_compare_models_counts_the_test_assets_also_when_no_model_could_run() -> None:
    rng = np.random.default_rng(0)
    r, f = rng.standard_normal((8, 10)), rng.standard_normal((8, 7))
    result = apt.compare_models(r, {"a": f})
    assert result.n_assets == 10
    assert "same 10 test assets" in str(result)


def test_with_dropna_both_models_use_the_periods_that_neither_misses() -> None:
    f, r = _panel(3, 240)
    frame = pd.DataFrame(f, columns=["a", "b", "c"])
    frame.loc[5, "c"] = np.nan  # an extra factor that starts later, say
    assets = pd.DataFrame(r)
    assets.iloc[9, 2] = np.nan
    keep = frame.notna().all(axis=1) & assets.notna().all(axis=1)
    for fn, data in [(apt.rsquared_test, assets), (apt.hj_distance_test, 1 + assets)]:
        for small, large in [(frame[["a"]], frame), (frame[["a", "b"]], frame[["c"]])]:
            got = fn(data, small, large, dropna=True)
            want = fn(data[keep], small[keep], large[keep])
            assert (got.nobs, got.n_dropped) == (238, 2), fn.__name__
            assert got.statistic == pytest.approx(want.statistic, rel=1e-10), fn.__name__


@pytest.mark.parametrize("weighting", ["ols", "gls"])
@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("lags", [0, 3])
def test_nested_models_are_compared_by_the_extra_prices_of_covariance_risk(
    weighting: str, intercept: bool, lags: int
) -> None:
    f, r = _panel(2, 300)
    f[:, 0] += 0.7 * f[:, 2]
    small, large = f[:, [2]], f[:, [0, 2, 1]]  # the extra factors are columns 0 and 2 of the larger model
    options = {"weighting": weighting, "intercept": intercept, "lags": lags}
    res = apt.rsquared_test(r, small, large, **options)
    fit = apt.sdf_gmm(r, large, **options)  # the same prices, with a covariance derived on its own
    b = fit.params[int(intercept) :][[0, 2]]
    i = np.array([0, 2]) + int(intercept)
    v = fit.cov["misspecification_robust"][np.ix_(i, i)]
    assert res.statistic == pytest.approx(b @ np.linalg.solve(v, b), rel=1e-9)
    assert res.df == (2.0, (lags + 1) / 300)
    assert apt.rsquared_test(r, large, small, **options).statistic == pytest.approx(res.statistic, rel=1e-10)


def test_nested_test_keeps_its_size_when_the_extra_factor_is_correlated_with_the_others() -> None:
    rng = np.random.default_rng(5)
    b = np.vstack([rng.normal(1, 0.5, 20), rng.normal(0.5, 0.5, 20)])
    x = np.vstack([np.ones(20), b])
    alpha = rng.normal(size=20)
    alpha -= alpha @ np.linalg.pinv(x) @ x  # misspecified, by what the betas do not explain
    p = []
    for _ in range(300):
        f = 0.02 + 0.04 * rng.standard_normal((250, 1))
        f = np.hstack([f, 0.7 * f + 0.03 * rng.standard_normal((250, 1))])  # its premium is that of the first
        r = 0.01 * alpha + f @ b + 0.04 * rng.standard_normal((250, 20))
        p.append(apt.rsquared_test(r, f[:, :1], f).pvalue)
    assert 0.02 < np.mean(np.asarray(p) < 0.05) < 0.09


@pytest.mark.parametrize("which", ["sharpe", "hj"])
def test_influence_functions_are_the_derivatives_in_the_weight_of_each_period(which: str) -> None:
    from aptests.compare import _hj_influence, _sharpe_influence

    f, r = _panel(7, 60)
    f = f + 0.02  # a large Sharpe ratio, so that every term of the influence function counts
    r = 1 + r
    q = np.ones(r.shape[1])
    y = np.hstack([np.ones((60, 1)), f])

    def value(w: np.ndarray) -> float:
        w = w / w.sum()
        if which == "sharpe":
            mu = w @ f
            return float(mu @ np.linalg.solve((f - mu).T @ (w[:, None] * (f - mu)), mu))
        d, g = r.T @ (w[:, None] * y), r.T @ (w[:, None] * r)
        lam = np.linalg.solve(d.T @ np.linalg.solve(g, d), d.T @ np.linalg.solve(g, q))
        e = d @ lam - q
        return float(e @ np.linalg.solve(g, e))

    if which == "sharpe":
        v, h = _sharpe_influence(f)
    else:
        d, g = r.T @ y / 60, r.T @ r / 60
        lam = np.linalg.solve(d.T @ np.linalg.solve(g, d), d.T @ np.linalg.solve(g, q))
        v, h = _hj_influence(r, f, q, lam)
    assert v == pytest.approx(value(np.ones(60)), rel=1e-9)
    step = 1e-5 * np.eye(60)
    slope = np.array([(value(1 + s) - value(1 - s)) / 2e-5 for s in step])
    np.testing.assert_allclose(h / 60, slope, rtol=1e-5, atol=1e-7 * np.abs(slope).max())


def test_compare_models_refuses_a_risk_free_rate_in_percent() -> None:
    """With returns in decimals it changed the HJ distance without a word."""
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((240, 6))
    rate = np.linspace(0.0, 0.0045, 240)
    assert apt.compare_models(r, {"both": f}, risk_free=rate).hj_distance
    with pytest.raises(ValueError, match="risk_free looks like a rate in percent"):
        apt.compare_models(r, {"both": f}, risk_free=100 * rate)


def test_a_yearly_rate_in_decimals_can_exceed_30_percent() -> None:
    rng = np.random.default_rng(1)
    f = 0.1 + 0.4 * rng.standard_normal((40, 1))
    r = f @ np.ones((1, 5)) + 0.2 * rng.standard_normal((40, 5))
    rate = np.r_[np.full(10, 0.45), np.full(30, 0.08)]  # high inflation, then not
    assert apt.compare_models(r, {"one": f}, risk_free=rate).hj_distance
    with pytest.raises(ValueError, match="risk_free looks like a rate in percent"):
        apt.compare_models(r, {"one": f}, risk_free=100 * rate)


def test_rsquared_test_refuses_a_repeated_factor() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((240, 8))
    with pytest.raises(ValueError, match="factors1 are collinear"):
        apt.rsquared_test(r, f[:, [0, 0]], f)


def test_models_with_different_dates_are_refused_when_the_test_assets_have_none() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((120, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((120, 6))
    early = pd.date_range("2000-01-01", periods=120, freq="MS")
    models = {"a": pd.DataFrame(f, early), "b": pd.DataFrame(f[:, :1], early + pd.DateOffset(years=3))}
    with pytest.raises(ValueError, match="factors of 'a' and factors of 'b' have different indexes"):
        apt.compare_models(r, models)


def test_a_fixed_fee_changes_the_sharpe_ratio_and_a_multiple_does_not() -> None:
    gross = np.random.default_rng(0).normal(0.01, 0.03, 140)
    net = gross - 0.001
    test = apt.sharpe_model_test(gross, net)
    theta, u = zip(
        *((x.mean() / x.std(), x.mean() * (x - x.mean()) / x.var()) for x in (gross, net)), strict=True
    )
    h1, h2 = (2 * v - v**2 + s**2 for s, v in zip(theta, u, strict=True))
    assert test.statistic == pytest.approx((theta[0] ** 2 - theta[1] ** 2) / ((h1 - h2).std() / 140**0.5))
    with pytest.raises(ValueError, match="the same Sharpe ratio"):
        apt.sharpe_model_test(gross, 2 * gross)
    with pytest.raises(ValueError, match="needs at least 3 periods"):
        apt.sharpe_model_test(gross[:2], net[:2])
    with pytest.raises(ValueError, match="the same HJ distance"):  # there a constant changes nothing
        apt.hj_distance_test(1 + np.random.default_rng(1).normal(0.01, 0.04, (140, 5)), gross, net)


def test_automatic_lags_are_reported_as_one_number_only_when_every_fit_used_it() -> None:
    rng = np.random.default_rng(5)
    f = 0.004 + 0.03 * rng.standard_normal((240, 3))
    r = f @ rng.uniform(0.5, 1.5, (3, 20)) + 0.02 * rng.standard_normal((240, 20))
    left = apt.leave_out(r, f, lags="auto")
    assert isinstance(left.lags, int) and left.lags == apt.fama_macbeth(r, f, lags="auto").lags
    assert {fit.lags for fit in left.left_out.values()} == {left.lags}
    again = apt.leave_out(r, f, lags=left.lags)
    for name, fit in left.left_out.items():
        np.testing.assert_array_equal(fit.tstats(), again.left_out[name].tstats())

    models = apt.compare_models(r, {"two": f[:, :2], "three": f}, lags="auto")
    fits = [*models.alphas.values(), *models.fama_macbeth.values()]
    assert models.lags == "auto" and len({fit.lags for fit in fits}) > 1
    selection = apt.hj_factor_selection(1 + r, f, lags="auto")
    assert selection.lags == "auto"
    for lags, used in ((3, 3), ("llsw", 19), ("andrews", "andrews")):
        assert apt.compare_models(r, {"all": f}, lags=lags).lags == used
        assert apt.hj_factor_selection(1 + r, f, lags=lags).lags == used
        assert apt.leave_out(r, f, lags=lags).lags == used
