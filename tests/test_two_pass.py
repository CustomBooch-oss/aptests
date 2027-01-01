from __future__ import annotations

import dataclasses
import json
import warnings
from pathlib import Path

import independent
import numpy as np
import pandas as pd
import pytest
from scipy import signal, stats

import aptests as apt
from aptests import _bootstrap
from aptests._bootstrap import block_lags
from aptests._hac import long_run, nw_bandwidth
from aptests.two_pass import _four_split


def _panel(
    t: int, n: int = 10, k: int = 2, alpha: float = 0.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = 0.006 + 0.045 * rng.standard_normal((t, k))
    beta = rng.uniform(0.3, 1.5, (k, n))
    hetero = np.sqrt(0.5 + f[:, :1] ** 2 / 0.002)
    r = alpha * rng.standard_normal(n) + f @ beta + 0.03 * rng.standard_normal((t, n)) * hetero
    return f, r


def test_gamma_is_the_average_of_period_by_period_cross_sectional_regressions() -> None:
    f, r = _panel(300, alpha=0.003)
    for weighting in ("ols", "gls"):
        res = apt.fama_macbeth(r, f, weighting=weighting)
        x = np.hstack([np.ones((r.shape[1], 1)), res.betas])
        w = np.linalg.inv(np.cov(r, rowvar=False, ddof=0)) if weighting == "gls" else np.eye(r.shape[1])
        per_period = np.linalg.solve(x.T @ w @ x, x.T @ w @ r.T).T
        np.testing.assert_allclose(per_period.mean(axis=0), res.risk_premia, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(res.pricing_errors, r.mean(axis=0) - x @ res.risk_premia, atol=1e-14)


@pytest.mark.parametrize("intercept", [True, False])
def test_point_estimates_and_errors_match_linearmodels(intercept: bool) -> None:
    lm = pytest.importorskip("linearmodels.asset_pricing")
    f, r = _panel(600, alpha=0.002, seed=7)
    ours = apt.fama_macbeth(r, f, intercept=intercept)
    theirs = lm.LinearFactorModel(pd.DataFrame(r), pd.DataFrame(f), risk_free=intercept).fit(
        cov_type="robust"
    )
    np.testing.assert_allclose(theirs.risk_premia.to_numpy(), ours.risk_premia, rtol=1e-10)
    # linearmodels' GMM covariance is the misspecification-robust one with a T / (T - K - 1) factor.
    t, k = f.shape
    np.testing.assert_allclose(
        theirs.risk_premia_se.to_numpy(),
        ours.std_errors("misspecification_robust") * np.sqrt(t / (t - k - 1)),
        rtol=1e-8,
    )


@pytest.mark.parametrize(("weighting", "intercept"), [("ols", True), ("gls", True), ("gls", False)])
def test_misspecification_robust_variance_matches_the_jackknife(weighting: str, intercept: bool) -> None:
    f, r = _panel(1200, alpha=0.01, seed=5)
    t = len(r)
    full = apt.fama_macbeth(r, f, weighting=weighting, intercept=intercept)  # type: ignore[arg-type]
    keep = np.ones(t, dtype=bool)
    loo = []
    for i in range(t):
        keep[i] = False
        loo.append(apt.fama_macbeth(r[keep], f[keep], weighting=weighting, intercept=intercept).risk_premia)  # type: ignore[arg-type]
        keep[i] = True
    d = np.array(loo) - np.mean(loo, axis=0)
    jackknife_se = np.sqrt(np.diag((t - 1) / t * d.T @ d))
    np.testing.assert_allclose(jackknife_se, full.std_errors("misspecification_robust"), rtol=0.03)


def test_lags_change_the_robust_covariance() -> None:
    f, r = _panel(300, alpha=0.004)
    base = apt.fama_macbeth(r, f)
    assert not np.allclose(apt.fama_macbeth(r, f, lags=6).cov["robust"], base.cov["robust"])


def test_result_helpers_and_r2() -> None:
    f, r = _panel(300)
    res = apt.fama_macbeth(r, f)
    assert res.names == ["const", "factor_0", "factor_1"]
    np.testing.assert_allclose(res.tstats("shanken"), res.risk_premia / np.sqrt(np.diag(res.cov["shanken"])))
    assert res.rsquared <= 1.0
    exact = apt.fama_macbeth(f @ np.array([[1.0, 0.5, 2.0], [0.3, 1.2, -0.4]]) + 0.01, f)
    assert exact.rsquared == pytest.approx(1.0)


def test_validation() -> None:
    f, r = _panel(50)
    with pytest.raises(ValueError, match="weighting"):
        apt.fama_macbeth(r, f, weighting="wls")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least as many test assets"):
        apt.fama_macbeth(r[:, :2], f)
    with pytest.raises(ValueError, match="lags"):
        apt.fama_macbeth(r, f, lags=-1)


def test_pvalues_and_confidence_intervals_follow_from_the_standard_errors() -> None:
    f, r = _panel(600, alpha=0.002, seed=7)
    res = apt.fama_macbeth(r, f, lags=2)
    for kind in apt.SE_TYPES:
        t = res.risk_premia / res.std_errors(kind)
        np.testing.assert_allclose(res.tstats(kind), t)
        np.testing.assert_allclose(res.pvalues(kind), 2 * stats.norm.sf(np.abs(t)))
        ci = res.conf_int(kind, confidence_level=0.9)
        z = stats.norm.ppf(0.95)
        np.testing.assert_allclose(ci[:, 0], res.risk_premia - z * res.std_errors(kind))
        np.testing.assert_allclose(ci[:, 1], res.risk_premia + z * res.std_errors(kind))
    assert res.conf_int().shape == (len(res.names), 2)
    with pytest.raises(ValueError, match="level"):
        res.conf_int(confidence_level=1.5)


def _ar1_series() -> list[np.ndarray]:
    rng = np.random.default_rng(1)
    out = []
    for t, rho in ((120, 0.0), (600, 0.3), (600, 0.7), (2000, 0.5)):
        e, x = rng.standard_normal(t), np.zeros(t)
        for i in range(1, t):
            x[i] = rho * x[i - 1] + e[i]
        out.append(x)
    return out


def test_automatic_lags_match_r_sandwich() -> None:
    # R 4.6.1, sandwich 3.1.3: lrvar(x, type = "Newey-West", prewhite = FALSE, adjust = FALSE)
    r_values = [3.811225934587733e-03, 3.319401901311628e-03, 1.441634214055772e-02, 1.635752851261319e-03]
    for x, expected in zip(_ar1_series(), r_values, strict=True):
        h = (x - x.mean())[:, None]
        assert long_run(h, "auto")[0, 0] / len(x) == pytest.approx(expected, rel=1e-12)


SANDWICH = json.loads((Path(__file__).parent / "data" / "sandwich_reference.json").read_text())


@pytest.mark.parametrize("case", [k for k in SANDWICH if k != "_provenance"])
def test_long_run_covariances_with_automatic_lags_match_r_sandwich(case: str) -> None:
    name, kind, kernel = case.split("/")
    x = np.loadtxt(Path(__file__).parent / "data" / f"{name}_r2.csv", delimiter=",", ndmin=2)
    if kind != "raw":
        x = signal.lfilter([1], [1, -0.6], x, axis=0)
    if kind == "one":
        x = x[:, :1]
    expected = np.reshape(SANDWICH[case], (x.shape[1],) * 2)
    np.testing.assert_allclose(
        long_run(x - x.mean(axis=0), "andrews" if kernel == "Andrews" else "auto"),
        expected,
        rtol=0,
        atol=1e-11 * np.abs(expected).max(),
    )


def test_andrews_needs_more_periods_than_moments_and_a_stationary_var() -> None:
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError, match="needs more than 21 periods; got T=21"):
        long_run(rng.standard_normal((21, 10)), "andrews")
    walk = 1.02 ** np.arange(100.0)[:, None]
    with pytest.raises(ValueError, match="not stationary"):
        long_run(walk, "andrews")
    np.testing.assert_array_equal(long_run(np.zeros((50, 2)), "andrews"), np.zeros((2, 2)))
    assert np.isnan(long_run(np.full((50, 1), np.nan), "andrews")).all()


def test_automatic_lags_work_through_the_public_functions() -> None:
    rng = np.random.default_rng(2)
    f = 0.005 + 0.04 * rng.standard_normal((300, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((300, 6))
    assert np.all(np.isfinite(apt.fama_macbeth(r, f, lags="auto").std_errors()))
    assert np.isfinite(apt.rank_test(r, f, lags="auto").statistic)
    boot = apt.rank_test(r, f, lags="auto", bootstrap=99, rng=0)
    assert 0 < boot.pvalue <= 1 and isinstance(boot.lags, int)
    with pytest.raises(ValueError, match="not 'andrews'"):
        apt.fama_macbeth(r, f, lags="andrews", bootstrap=99)
    with pytest.raises(TypeError, match="'auto'"):
        apt.fama_macbeth(r, f, lags="three")  # type: ignore[arg-type]


def test_wald_test_of_the_premia_is_the_squared_t_statistic_for_one_factor() -> None:
    rng = np.random.default_rng(41)
    f = 0.005 + 0.04 * rng.standard_normal((300, 1))
    r = 0.002 + f @ rng.uniform(0.5, 1.5, (1, 8)) + 0.02 * rng.standard_normal((300, 8))
    res = apt.fama_macbeth(r, f)
    for kind in apt.SE_TYPES:
        assert res.wald_test(kind).statistic == pytest.approx(res.tstats(kind)[1] ** 2)
    assert res.wald_test().df == (1,) and res.wald_test().null == "all factor premia = 0"
    noint = apt.fama_macbeth(r, f, intercept=False)
    assert noint.wald_test().statistic == pytest.approx(noint.tstats()[0] ** 2)
    with pytest.raises(ValueError, match="unknown standard-error type"):
        res.wald_test("hac")


def _krs_economy(
    rng: np.random.Generator, gamma: float, t: int = 600, n: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    beta = rng.uniform(0.5, 1.5, (1, n))
    f = 0.04 * rng.standard_normal((t, 1))
    return 0.003 + gamma * beta + f @ beta + 0.03 * rng.standard_normal((t, n)), f


def test_krs_rsquared_tests_have_roughly_correct_size() -> None:
    rng = np.random.default_rng(42)
    one = [apt.rsquared_value_test(*_krs_economy(rng, 0.005)).pvalue for _ in range(300)]
    zero = [apt.rsquared_value_test(*_krs_economy(rng, 0.0), null="zero").pvalue for _ in range(300)]
    assert 0.02 <= np.mean(np.array(one) < 0.05) <= 0.10
    assert 0.02 <= np.mean(np.array(zero) < 0.05) <= 0.10
    r, f = _krs_economy(rng, 0.01)
    assert apt.rsquared_value_test(r, f, null="zero").pvalue < 1e-3
    assert apt.rsquared_value_test(r + np.linspace(-0.01, 0.01, 10), f).pvalue < 1e-3
    with pytest.raises(ValueError, match="null"):
        apt.rsquared_value_test(r, f, null="half")
    with pytest.raises(ValueError, match="N > K"):
        apt.rsquared_value_test(r[:, :2], f)


def test_bootstrap_premia_are_reproducible_and_close_to_the_robust_errors() -> None:
    rng = np.random.default_rng(43)
    f = 0.005 + 0.04 * rng.standard_normal((600, 2))
    r = 0.002 + f @ rng.uniform(0.5, 1.5, (2, 10)) + 0.03 * rng.standard_normal((600, 10))
    res = apt.fama_macbeth(r, f, bootstrap=499, rng=1)
    assert res.bootstrap_draws is not None and res.bootstrap_draws.shape == (499, 3)
    np.testing.assert_allclose(res.std_errors("bootstrap"), res.std_errors(), rtol=0.15)
    np.testing.assert_array_equal(
        res.bootstrap_draws, apt.fama_macbeth(r, f, bootstrap=499, rng=1).bootstrap_draws
    )
    ci = res.conf_int("bootstrap", confidence_level=0.9)
    np.testing.assert_allclose(ci, np.quantile(res.bootstrap_draws, [0.05, 0.95], axis=0).T)
    assert "bootstrap" in res.summary() and "std_errors_bootstrap" in res.to_frame()
    plain = apt.fama_macbeth(r, f)
    assert plain.bootstrap_draws is None and "bootstrap" not in plain.cov
    np.testing.assert_array_equal(plain.risk_premia, res.risk_premia)
    with pytest.raises(ValueError, match="unknown standard-error type"):
        plain.conf_int("bootstrap")
    auto = apt.fama_macbeth(r, f, lags="auto", bootstrap=99, rng=1)
    assert auto.lags == block_lags(np.hstack([f, r]))  # Politis-White on the resampled series


def test_bootstrap_percentile_intervals_cover_the_true_premium() -> None:
    rng = np.random.default_rng(44)
    gamma, covered = 0.005, []
    for _ in range(80):
        beta = rng.uniform(0.5, 1.5, (1, 10))
        f = 0.04 * rng.standard_normal((300, 1))
        r = 0.002 + gamma * beta + f @ beta + 0.03 * rng.standard_normal((300, 10))
        lo, hi = apt.fama_macbeth(r, f, bootstrap=99, rng=rng).conf_int("bootstrap")[1]
        covered.append(lo <= gamma <= hi)
    assert 0.85 <= np.mean(covered) <= 1.0


def test_traded_premia_test_has_roughly_correct_size_and_power() -> None:
    rng = np.random.default_rng(47)
    p_true, p_false = [], []
    for _ in range(300):
        beta = rng.uniform(0.5, 1.5, (1, 10))
        f = 0.006 + 0.045 * rng.standard_normal((600, 1))
        e = 0.03 * rng.standard_normal((600, 10))
        p_true.append(apt.traded_premia_test(f @ beta + e, f)[0].pvalue)  # E[R] = beta E[f]
        p_false.append(apt.traded_premia_test(0.004 * beta + f @ beta + e, f)[0].pvalue)  # premium too large
    assert 0.02 <= np.mean(np.array(p_true) < 0.05) <= 0.09
    assert np.mean(np.array(p_false) < 0.05) > 0.5


def test_residual_factor_check_is_the_top_eigenvalue_share_of_the_residual_covariance() -> None:
    rng = np.random.default_rng(3)
    f = 0.04 * rng.standard_normal((400, 3))
    r = f @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((400, 10))
    res = apt.residual_factor_check(r, f[:, :1], n_components=2)
    x = np.column_stack([np.ones(400), f[:, 0]])
    e = r - x @ np.linalg.lstsq(x, r, rcond=None)[0]
    lam = np.sort(np.linalg.eigvalsh(np.cov(e.T)))[::-1]
    raw = np.sort(np.linalg.eigvalsh(np.cov(r.T)))[::-1]
    assert res.share == pytest.approx(lam[:2].sum() / lam.sum())
    assert res.raw_share == pytest.approx(raw[:2].sum() / raw.sum())
    assert res.eigenvalues == pytest.approx(lam * 399 / 400)
    # The true factors leave no structure; a useless factor leaves all of it.
    assert apt.residual_factor_check(r, f).share < 0.4
    useless = apt.residual_factor_check(r, rng.standard_normal((400, 1)))
    assert useless.share == pytest.approx(useless.raw_share, abs=0.02)
    assert "residuals" in res.summary()


def test_residual_factor_check_refuses_a_bad_number_of_components() -> None:
    f, r = _panel(200)
    with pytest.raises(ValueError, match="less than the"):
        apt.residual_factor_check(r, f, n_components=r.shape[1])
    with pytest.raises(TypeError, match="integer"):
        apt.residual_factor_check(r, f, n_components=2.0)  # type: ignore[arg-type]


def test_fama_macbeth_and_four_split_refuse_fewer_than_99_bootstrap_draws() -> None:
    f, r = _panel(200, k=1)
    for draws in (1, 98):
        with pytest.raises(ValueError, match="at least 99 draws"):
            apt.fama_macbeth(r, f, bootstrap=draws, rng=0)
        with pytest.raises(ValueError, match="at least 99 draws"):
            apt.four_split(r, f, bootstrap=draws, rng=0)
    apt.fama_macbeth(r, f, bootstrap=99, rng=0)


def test_bootstrap_wald_test_needs_more_draws_than_premia() -> None:
    f, r = _panel(200, k=3)
    res = apt.fama_macbeth(r, f, bootstrap=99, rng=0)
    res = dataclasses.replace(res, bootstrap_draws=res.bootstrap_draws[:3])
    with pytest.raises(ValueError, match="needs more than 3 draws"):
        res.wald_test("bootstrap")


def test_rsquared_is_not_defined_when_the_mean_returns_do_not_differ() -> None:
    f, r = _panel(300)
    for same in (r - r.mean(axis=0), r - r.mean(axis=0) + 0.01):
        res = apt.fama_macbeth(same, f)
        assert np.isnan(res.rsquared) and np.isnan(res.rsquared_std_error)
        assert np.all(np.isfinite(res.risk_premia))
        with pytest.raises(ValueError, match="mean returns of test_assets do not differ"):
            apt.rsquared_value_test(same, f)
        with pytest.raises(ValueError, match="mean returns of test_assets do not differ"):
            apt.rsquared_test(same, f[:, :1], f[:, 1:])


def _with_gaps() -> tuple[np.ndarray, np.ndarray]:
    """Assets that start late, end early or have gaps, and two periods with too few assets."""
    f, r = _panel(180, n=8, alpha=0.002, seed=5)
    rng = np.random.default_rng(6)
    r[:70, 0] = r[120:, 1] = r[40:60, 2] = np.nan
    r[rng.random(r.shape) < 0.05] = np.nan
    r[10, 2:] = r[90, 1:] = np.nan
    return f, r


@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("lags", [0, 3])
def test_unbalanced_fama_macbeth_matches_linearmodels(intercept: bool, lags: int) -> None:
    panel = pytest.importorskip("linearmodels.panel")
    f, r = _with_gaps()
    res = apt.fama_macbeth(r, f, unbalanced=True, intercept=intercept, lags=lags)
    for i in range(r.shape[1]):  # each beta from the asset's own periods
        own = np.isfinite(r[:, i])
        x = np.column_stack([np.ones(own.sum()), f[own]])
        np.testing.assert_allclose(res.betas[i], np.linalg.lstsq(x, r[own, i], rcond=None)[0][1:], rtol=1e-10)
    t, n = r.shape
    index = pd.MultiIndex.from_product([range(n), range(t)])
    data = pd.DataFrame(np.repeat(res.betas, t, axis=0), index=index, columns=["b0", "b1"])
    if intercept:
        data.insert(0, "const", 1.0)
    y = pd.Series(r.T.ravel(), index=index, name="r")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # linearmodels warns about the missing values
        expected = panel.FamaMacBeth(y, data).fit(
            cov_type="kernel", kernel="bartlett", bandwidth=lags, debiased=False
        )
    np.testing.assert_allclose(res.risk_premia, expected.params, rtol=1e-10)
    np.testing.assert_allclose(res.cov["fama_macbeth"], expected.cov, rtol=1e-9)
    assert res.nobs == expected.all_params.notna().all(axis=1).sum() and res.nobs + res.n_dropped == 180
    assert res.n_dropped >= 1 and res.lags == lags


def test_unbalanced_fama_macbeth_without_missing_returns_is_the_ordinary_one() -> None:
    f, r = _panel(200, alpha=0.002)
    ordinary, res = apt.fama_macbeth(r, f), apt.fama_macbeth(r, f, unbalanced=True)
    for name in ("risk_premia", "betas", "pricing_errors", "rsquared"):
        np.testing.assert_allclose(getattr(res, name), getattr(ordinary, name), rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(res.cov["fama_macbeth"], ordinary.cov["fama_macbeth"], rtol=1e-9)
    assert list(res.cov) == ["fama_macbeth"]  # and it is the default
    np.testing.assert_array_equal(res.std_errors(), res.std_errors("fama_macbeth"))
    assert res.wald_test().statistic == res.wald_test("fama_macbeth").statistic
    assert "(se" not in res.summary() and "(se" in ordinary.summary()
    with pytest.raises(ValueError, match="unknown standard-error type 'robust'"):
        res.std_errors("robust")


def test_unbalanced_fama_macbeth_drops_periods_without_factors_and_refuses_what_it_cannot_do() -> None:
    f, r = _with_gaps()
    gap = f.copy()
    gap[5, 0] = np.nan
    with pytest.raises(ValueError, match="factors contains NaN"):
        apt.fama_macbeth(r, gap, unbalanced=True)
    res = apt.fama_macbeth(r, gap, unbalanced=True, dropna=True)
    expected = apt.fama_macbeth(np.delete(r, 5, 0), np.delete(f, 5, 0), unbalanced=True)
    np.testing.assert_array_equal(res.risk_premia, expected.risk_premia)
    assert (res.nobs, res.n_dropped) == (expected.nobs, expected.n_dropped + 1)
    for options in ({"weighting": "gls"}, {"bootstrap": 99}):
        with pytest.raises(ValueError, match="unbalanced=True works with"):
            apt.fama_macbeth(r, f, unbalanced=True, **options)
    short = pd.DataFrame(r).rename(columns=lambda j: f"P{j}")
    short.iloc[:, 4] = np.where(np.arange(len(r)) < 3, 0.01, np.nan)
    with pytest.raises(ValueError, match="column 'P4' has 3 periods with a return, too few"):
        apt.fama_macbeth(short, f, unbalanced=True)
    apart = np.full((60, 4), np.nan)  # never three assets in the same period
    apart[:30, :2], apart[30:, 2:] = np.random.default_rng(0).standard_normal((2, 30, 2))
    with pytest.raises(ValueError, match="fewer than 2 periods have the 3 test assets"):
        apt.fama_macbeth(apart, f[:60], unbalanced=True)


def test_leave_out_equals_refitting_by_hand() -> None:
    f, r = _panel(200, n=6, alpha=0.002)
    r[4, 2] = np.nan  # the period is dropped for every regression, also without asset C
    names = list("ABCDEF")
    frame = pd.DataFrame(r, columns=names)
    factors = pd.DataFrame(f, columns=["Mkt", "HML"])
    rows = np.arange(200) != 4
    res = apt.leave_out(frame, factors, weighting="gls", lags=2, dropna=True)
    assert res.full == apt.fama_macbeth(frame, factors, weighting="gls", lags=2, dropna=True)
    assert list(res.left_out) == names and (res.nobs, res.n_dropped, res.lags) == (199, 1, 2)
    for j, name in enumerate(names):
        by_hand = apt.fama_macbeth(np.delete(r[rows], j, 1), f[rows], weighting="gls", lags=2)
        one = res.left_out[name]
        np.testing.assert_allclose(one.risk_premia, by_hand.risk_premia, rtol=1e-9)
        np.testing.assert_allclose(one.std_errors(), by_hand.std_errors(), rtol=1e-9)
        assert one.rsquared == pytest.approx(by_hand.rsquared, rel=1e-9) and one.asset_names == [
            n for n in names if n != name
        ]
        assert (one.names, one.nobs, one.n_dropped) == (["const", "Mkt", "HML"], 199, 1)
    table = res.to_frame("shanken")
    assert (
        list(table.index[:2]) == ["all test assets", "without A"] and list(table["n_assets"]) == [6] + [5] * 6
    )
    assert table.loc["without B", "tstats_HML"] == res.left_out["B"].tstats("shanken")[2]
    assert table.loc["without B", "HML"] == res.left_out["B"].risk_premia[2]


@pytest.mark.parametrize("intercept", [True, False])
def test_leave_out_matches_linearmodels_without_the_assets(intercept: bool) -> None:
    lm = pytest.importorskip("linearmodels.asset_pricing")
    rng = np.random.default_rng(3)
    t, k = 240, 2
    f = 0.005 + 0.04 * rng.standard_normal((t, k))
    r = 0.002 + f @ rng.uniform(0.3, 1.6, (k, 8)) + 0.02 * rng.standard_t(5, (t, 8))
    frame, factors = pd.DataFrame(r, columns=list("ABCDEFGH")), pd.DataFrame(f, columns=["x", "y"])
    groups = {"one": ["C"], "three": ["A", "D", "H"]}
    res = apt.leave_out(frame, factors, groups=groups, intercept=intercept)
    for name, columns in groups.items():
        ours = res.left_out[name]
        theirs = lm.LinearFactorModel(frame.drop(columns=columns), factors, risk_free=intercept).fit(
            cov_type="robust"
        )
        np.testing.assert_allclose(theirs.risk_premia.to_numpy(), ours.risk_premia, rtol=1e-9)
        se = ours.std_errors("misspecification_robust") * np.sqrt(t / (t - k - 1))
        np.testing.assert_allclose(theirs.risk_premia_se.to_numpy(), se, rtol=1e-8)


def test_the_leave_out_table_tells_long_factor_names_apart() -> None:
    rng = np.random.default_rng(0)
    names = ["quality_minus_junk_US", "quality_minus_junk_EU"]
    f = pd.DataFrame(rng.normal(size=(120, 2)), columns=names)
    r = f.to_numpy() @ rng.normal(1, 0.5, (2, 6)) + rng.normal(size=(120, 6))
    header, *rows = str(apt.leave_out(r, f)).splitlines()[2:]
    assert all(n in header for n in names) and {len(row) for row in rows} == {len(header)}


def test_leave_out_takes_groups_by_name_or_number() -> None:
    f, r = _panel(200, n=7)
    frame = pd.DataFrame(r, columns=list("ABCDEFG"))
    res = apt.leave_out(frame, f, groups={"ends": ["A", 6], "middle": "D"})
    assert res.left_out["ends"].asset_names == list("BCDEF")
    assert res.left_out["middle"].asset_names == list("ABCEFG")
    assert "without ends" in res.summary() and len(res.summary().splitlines()) == 6
    for groups, error, message in [
        ([["A"]], TypeError, "groups must map"),
        ({}, ValueError, "groups is empty"),
        ({"a": []}, ValueError, "a group without columns"),
        ({"a": ["Z"]}, ValueError, "group 'a': test_assets has no column 'Z'"),
        ({"a": [7]}, ValueError, "has no column 7"),
        ({"a": list("ABCDEFG")}, ValueError, "group 'a' holds every test asset"),
        ({"a": list("ABCDE")}, ValueError, "without a: fama_macbeth needs at least as many"),
    ]:
        with pytest.raises(error, match=message):
            apt.leave_out(frame, f, groups=groups)


def test_leave_out_refuses_repeated_names() -> None:
    f, r = _panel(60, n=4)
    with pytest.raises(ValueError, match="test_assets has more than one 'A'"):
        apt.leave_out(pd.DataFrame(r, columns=list("AABC")), f)
    with pytest.raises(ValueError, match="groups has more than one '1'"):
        apt.leave_out(r, f, groups={1: [0], "1": [1]})


def _four_split_by_hand(
    r: np.ndarray, f: np.ndarray, a: np.ndarray, lags: int
) -> tuple[np.ndarray, np.ndarray]:
    """Anatolyev and Mikusheva's section 5.2 written out: betas by OLS with a constant in each block,
    TSLS through the projection matrix, and the covariance of step 5."""
    t, k = f.shape
    n, kv = r.shape[1], a.shape[0]
    betas = []
    for rows in np.array_split(np.arange(t), 4):
        x = np.column_stack([np.ones(len(rows)), f[rows]])
        betas.append(np.linalg.lstsq(x, r[rows], rcond=None)[0][1:].T)
    rbar = r.mean(axis=0)
    lam, gs, h = [], [], []
    for j in range(4):
        b1, b2, b3, b4 = betas[j], betas[(j + 1) % 4], betas[(j + 2) % 4], betas[(j + 3) % 4]
        x = np.column_stack([b1, (b1 - b2) @ a.T])
        z = np.column_stack([b3, b3 - b4])
        pz = z @ np.linalg.inv(z.T @ z) @ z.T
        theta = np.linalg.inv(x.T @ pz @ x) @ x.T @ pz @ rbar
        lam.append(theta[:k])
        gs.append(x.T @ pz @ x / n)
        eps = rbar - x @ theta
        h.append(np.array([x.T @ z @ np.linalg.inv(z.T @ z) @ z[i] * eps[i] for i in range(n)]))
    hs = np.hstack(h)
    w = k + kv
    g = np.zeros((4 * w, 4 * w))
    for j in range(4):
        g[j * w : (j + 1) * w, j * w : (j + 1) * w] = gs[j]
    rmat = np.kron(np.ones((4, 1)), np.vstack([np.eye(k) / 4, np.zeros((kv, k))]))
    gi = np.linalg.inv(g)
    cov = rmat.T @ gi @ (hs.T @ hs / n) @ gi @ rmat / n + long_run(f - f.mean(axis=0), lags) / t
    return np.mean(lam, axis=0), cov


@pytest.mark.parametrize(("k", "kv", "lags"), [(1, 1, 0), (2, 1, 3), (3, 2, 0), (2, 0, 0)])
def test_four_split_equals_its_algorithm_written_out(k: int, kv: int, lags: int) -> None:
    rng = np.random.default_rng(k + kv)
    t, n = 203, 60  # not divisible by 4: blocks of 51, 51, 51 and 50 periods
    f = 0.5 + 4 * rng.standard_normal((t, k))
    v = 4 * rng.standard_normal((t, 2))
    r = (
        (0.5 + f) @ rng.standard_normal((k, n))
        + v @ rng.standard_normal((2, n))
        + 5 * rng.standard_normal((t, n))
    )
    a = rng.standard_normal((kv, k))
    res = apt.four_split(r, f, n_missing=kv, proxy_weights=a, lags=lags)
    lam, cov = _four_split_by_hand(r, f, a, lags)
    np.testing.assert_allclose(res.risk_premia, lam, rtol=1e-10)
    np.testing.assert_allclose(res.cov["robust"], cov, rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(res.block_premia.mean(axis=0), res.risk_premia, rtol=1e-12)
    assert res.block_premia.shape == (4, k) and res.n_assets == n and res.nobs == t


def test_four_split_default_proxy_weights_are_the_first_rows_of_the_identity() -> None:
    rng = np.random.default_rng(3)
    f = rng.standard_normal((160, 3))
    r = f @ rng.standard_normal((3, 40)) + rng.standard_normal((160, 40))
    for kv in (1, 2):
        assert apt.four_split(r, f, n_missing=kv) == apt.four_split(
            r, f, n_missing=kv, proxy_weights=np.eye(kv, 3)
        )


def test_four_split_keeps_coverage_where_fama_macbeth_loses_it() -> None:
    # A weak observed factor and a strong missing factor whose loadings are related to its betas, the
    # case of Anatolyev and Mikusheva's Corollary 3: the two-pass intervals miss the premium.
    rng = np.random.default_rng(1)
    t, n, reps, lam = 480, 200, 200, 0.5
    cover = {"fama_macbeth": 0, "four_split": 0}
    for _ in range(reps):
        beta = 0.05 * rng.standard_normal(n)
        mu = 1 + 2 * (0.3 * rng.standard_normal(n) + 2 * beta)
        f = 4 * rng.standard_normal((t, 1))
        r = 0.6 * mu + (lam + f) @ beta[None] + np.outer(4 * rng.standard_normal(t), mu)
        r += 5 * rng.standard_normal((t, n))
        fm = apt.fama_macbeth(r, f)
        fs = apt.four_split(r, f)
        cover["fama_macbeth"] += abs(fm.risk_premia[-1] - lam) < 1.96 * fm.std_errors("shanken")[-1]
        cover["four_split"] += abs(fs.risk_premia[0] - lam) < 1.96 * fs.std_errors()[0]
    assert cover["four_split"] / reps > 0.88 and cover["fama_macbeth"] / reps < 0.6


def test_four_split_traded_premia_test_divides_premia_minus_means_by_their_bootstrap_variance() -> None:
    rng = np.random.default_rng(4)
    t, n = 400, 80
    f = 0.5 + 4 * rng.standard_normal((t, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, n)) + 3 * rng.standard_normal((t, n))
    res = apt.four_split(r, f, n_missing=0, bootstrap=99, rng=3)
    first = np.random.default_rng(3).integers(0, t, t)  # the first i.i.d. resample of the periods
    assert res.bootstrap_draws is not None and res.bootstrap_factor_means is not None
    # the resample repeats periods, which four_split itself refuses, so the estimator is called directly
    assert res.bootstrap_draws[0] == pytest.approx(_four_split(f[first], r[first], np.eye(0, 2))[0])
    assert res.bootstrap_factor_means[0] == pytest.approx(f[first].mean(axis=0))
    assert res.cov["bootstrap"] == pytest.approx(np.cov(res.bootstrap_draws.T))
    tests = res.traded_premia_test()
    d = res.risk_premia - f.mean(axis=0)
    var = (res.bootstrap_draws - res.bootstrap_factor_means).var(axis=0, ddof=1)
    assert [x.statistic for x in tests] == pytest.approx(d**2 / var, rel=1e-12)
    assert tests[1].df == (1,) and tests[1].pvalue == pytest.approx(stats.chi2.sf(tests[1].statistic, 1))
    assert tests[1].name.endswith("factor_1")
    assert "missing factors" in str(res) and "N = 80" in str(res)


def test_four_split_traded_premia_test_needs_bootstrap_draws() -> None:
    rng = np.random.default_rng(5)
    f = rng.standard_normal((100, 1))
    r = f @ rng.standard_normal((1, 20)) + rng.standard_normal((100, 20))
    with pytest.raises(ValueError, match="bootstrap=999"):
        apt.four_split(r, f).traded_premia_test()


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"n_missing": 3}, ValueError, "between 0 and the number of factors"),
        ({"n_missing": -1}, ValueError, "between 0"),
        ({"n_missing": True}, TypeError, "integer"),
        ({"proxy_weights": [[1.0, 0.0]]}, ValueError, "1 x 1 matrix"),
        ({"proxy_weights": [[0.0]]}, ValueError, "of rank 1"),
    ],
)
def test_four_split_refuses_impossible_options(kwargs: dict, error: type, match: str) -> None:
    rng = np.random.default_rng(5)
    f = rng.standard_normal((100, 1))
    r = f @ rng.standard_normal((1, 20)) + rng.standard_normal((100, 20))
    if "n_missing" in kwargs and kwargs["n_missing"] == 3:
        f = rng.standard_normal((100, 2))
    with pytest.raises(error, match=match):
        apt.four_split(r, f, **kwargs)
    with pytest.raises(ValueError, match="at least 12 periods"):
        apt.four_split(r[:11], f[:11, :1])
    with pytest.raises(ValueError, match="more test assets than 2K"):
        apt.four_split(r[:, :2], f[:, :1])
    same = np.vstack([r[:50], r[50:75], r[50:75]])  # blocks 3 and 4 equal: repeated periods
    with pytest.raises(ValueError, match="same values in every column"):
        apt.four_split(same, np.vstack([f[:50], f[50:75], f[50:75]])[:, :1], n_missing=0)


def test_a_bootstrap_resample_that_leaves_a_rare_factor_collinear_gives_one_clear_error() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((120, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 10)) + 0.02 * rng.standard_normal((120, 10))
    f[:, 1] = 0.0
    f[[3, 40, 80, 110], 1] = 0.05  # non-zero in four periods: fine in the sample, not in every resample
    apt.fama_macbeth(r, f)
    apt.four_split(r, f)
    for fit in (
        lambda: apt.fama_macbeth(r, f, bootstrap=199, rng=0),
        lambda: apt.four_split(r, f, bootstrap=199, rng=0),
    ):
        with pytest.raises(ValueError, match="bootstrap resample of the periods left the data degenerate"):
            fit()


def test_four_split_bootstrap_intervals_are_percentiles_of_the_draws() -> None:
    rng = np.random.default_rng(1)
    f = 0.005 + 0.04 * rng.standard_normal((200, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 30)) + 0.02 * rng.standard_normal((200, 30))
    res = apt.four_split(r, f, bootstrap=99, rng=0)
    assert res.bootstrap_draws is not None
    expected = np.quantile(res.bootstrap_draws, [0.05, 0.95], axis=0).T
    assert res.conf_int("bootstrap", confidence_level=0.9) == pytest.approx(expected)
    with pytest.raises(ValueError, match="more periods"):
        apt.four_split(r[:30], f[:30], bootstrap=99, rng=0)


def test_four_split_names_the_factor_and_block_where_a_factor_is_constant() -> None:
    rng = np.random.default_rng(2)
    f = rng.standard_normal((120, 2))
    f[30:60, 1] = 0.0  # a dummy that is constant in the second quarter
    r = f @ rng.standard_normal((2, 20)) + rng.standard_normal((120, 20))
    with pytest.raises(ValueError, match=r"constant within block 2 of 4 \(periods 31 to 60\): factor_1"):
        apt.four_split(r, f)


def test_automatic_lags_give_the_nan_r_squared_when_the_mean_returns_do_not_differ() -> None:
    f, r = _panel(240)
    flat = r - r.mean(axis=0) + 0.01
    assert np.isnan(apt.fama_macbeth(flat, f, lags="auto").rsquared)


def test_unbalanced_fama_macbeth_refuses_infinite_returns() -> None:
    f, r = _with_gaps()
    r[3, 2] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        apt.fama_macbeth(r, f, unbalanced=True)


def test_the_finite_sample_csrt_runs_with_as_many_periods_as_assets_and_the_robust_one_needs_more() -> None:
    f, r = _panel(6, n=6, k=1)
    assert np.isfinite(apt.csrt(r, f).pvalue)
    with pytest.raises(ValueError, match="the robust csrt needs T > N; got T=6, N=6"):
        apt.csrt(r, f, robust=True)


def _period_influence(statistic, f: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Each period's influence on ``statistic(f, r, weights)``, by numerical derivatives."""
    t = len(f)
    out = []
    for s in range(t):
        ends = []
        for step in (1e-5, -1e-5):
            w = np.full(t, (1 - step) / t)
            w[s] += step
            ends.append(np.atleast_1d(statistic(f, r, w)))
        out.append((ends[0] - ends[1]) / 2e-5)
    return np.array(out)


def _weighted_two_pass(f, r, w, weighting: str, intercept: bool) -> tuple[np.ndarray, float, np.ndarray]:
    """Premia, R-squared and factor means with the periods weighted by ``w``, written out."""
    mr, mf = w @ r, w @ f
    rc, fc = r - mr, f - mf
    b = np.linalg.solve((fc * w[:, None]).T @ fc, (fc * w[:, None]).T @ rc).T
    n = r.shape[1]
    x = np.column_stack([np.ones(n), b]) if intercept else b
    m = np.linalg.inv((rc * w[:, None]).T @ rc) if weighting == "gls" else np.eye(n)
    gamma = np.linalg.solve(x.T @ m @ x, x.T @ m @ mr)
    one = np.ones(n)
    e, e0 = mr - x @ gamma, mr - one * (one @ m @ mr) / (one @ m @ one) if intercept else mr
    return gamma, 1 - (e @ m @ e) / (e0 @ m @ e0), mf


@pytest.mark.parametrize("weighting", ["ols", "gls"])
@pytest.mark.parametrize("intercept", [True, False])
def test_every_weighting_and_intercept_agrees_with_formulas_written_out(
    weighting: str, intercept: bool
) -> None:
    rng = np.random.default_rng(4)
    t, n, lags = 90, 6, 3
    f = np.array([0.02, -0.01]) + 0.04 * rng.standard_normal((t, 2))
    r = (
        0.003 * rng.standard_normal(n)
        + f @ rng.uniform(0.3, 1.5, (2, n))
        + 0.03 * rng.standard_normal((t, n))
    )
    options = {"weighting": weighting, "intercept": intercept}
    res = apt.fama_macbeth(r, f, lags=lags, bootstrap=99, rng=1, **options)
    even = np.full(t, 1 / t)
    gamma, rsquared, means = _weighted_two_pass(f, r, even, **options)
    np.testing.assert_allclose(res.risk_premia, gamma, rtol=1e-9)
    assert res.rsquared == pytest.approx(rsquared, abs=1e-10)

    h = _period_influence(lambda *a: _weighted_two_pass(*a, **options)[0], f, r)
    np.testing.assert_allclose(
        res.cov["misspecification_robust"], independent.bartlett(h, lags) / t, rtol=1e-5
    )
    h = _period_influence(lambda *a: _weighted_two_pass(*a, **options)[1], f, r)
    assert res.rsquared_std_error == pytest.approx(np.sqrt(independent.bartlett(h, lags)[0, 0] / t), rel=1e-5)
    c = int(intercept)
    h = _period_influence(lambda *a: _weighted_two_pass(*a, **options)[0][c:] - a[2] @ a[0], f, r)
    for j, test in enumerate(apt.traded_premia_test(r, f, lags=lags, **options)):
        expected = (gamma[c + j] - means[j]) ** 2 / (independent.bartlett(h, lags)[j, j] / t)
        assert test.statistic == pytest.approx(expected, rel=1e-5)

    rc, fc = r - r.mean(axis=0), f - means  # Shanken (1992)
    v = fc.T @ fc / t
    b = np.linalg.solve(fc.T @ fc, fc.T @ rc).T
    x = np.column_stack([np.ones(n), b]) if intercept else b
    m = np.linalg.inv(rc.T @ rc / t) if weighting == "gls" else np.eye(n)
    a = np.linalg.solve(x.T @ m @ x, x.T @ m)
    e = rc - fc @ b.T
    shanken = (1 + gamma[c:] @ np.linalg.solve(v, gamma[c:])) * a @ (e.T @ e / t) @ a.T
    shanken[c:, c:] += v
    np.testing.assert_allclose(res.cov["shanken"], shanken / t, rtol=1e-9)

    need = 1 + max(3, n if weighting == "gls" else 0)
    rows = _bootstrap.Resamples(t, 99, lags, np.random.default_rng(1), need)
    draws = [_weighted_two_pass(f[ix], r[ix], even, **options)[0] for ix in rows]
    np.testing.assert_allclose(res.bootstrap_draws, draws, rtol=1e-8)


@pytest.mark.parametrize("lags", ["auto", "andrews", 3])
@pytest.mark.filterwarnings("ignore:lags='andrews' has no fixed-b")
def test_specification_tests_do_not_depend_on_the_order_of_the_assets(lags) -> None:
    rng = np.random.default_rng(3)
    f = 0.005 + 0.04 * rng.standard_normal((400, 2))
    e = 0.02 * rng.standard_normal((400, 12))
    for i in range(1, 400):
        e[i] += 0.3 * e[i - 1]
    r = f @ rng.uniform(0.5, 1.5, (2, 12)) + e
    for _ in range(5):
        q = rng.permutation(12)
        for intercept in (True, False):
            one = apt.csrt(r, f, robust=True, lags=lags, intercept=intercept)
            two = apt.csrt(r[:, q], f, robust=True, lags=lags, intercept=intercept)
            assert two.pvalue == pytest.approx(one.pvalue, rel=1e-8) and two.lags == one.lags
        one, two = (apt.rsquared_value_test(x, f, lags=lags) for x in (r, r[:, q]))
        assert two.pvalue == pytest.approx(one.pvalue, rel=1e-6) and two.lags == one.lags


def test_a_premium_that_equals_the_factor_mean_by_construction_is_not_rejected() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((240, 8))
    for assets, options in ((np.hstack([r, f]), {"weighting": "gls"}), (f, {})):
        for test in apt.traded_premia_test(assets, f, intercept=False, **options):
            assert (test.statistic, test.pvalue) == (0.0, 1.0)
    one = apt.traded_premia_test(np.hstack([r, f[:, :1]]), f, weighting="gls", intercept=False)
    assert one[0].pvalue == 1.0 and 0 < one[1].pvalue < 1  # only the first factor is a test asset
    assert all(test.statistic > 0 for test in apt.traded_premia_test(np.hstack([r, f]), f, intercept=False))


@pytest.mark.parametrize("level", [0.0, 0.01, 0.07, 0.1, 0.33])
def test_a_factor_that_stands_still_in_a_block_or_an_assets_life_is_refused(level: float) -> None:
    rng = np.random.default_rng(1)
    f = 0.04 * rng.standard_normal((120, 1))
    f[30:60] = level
    r = f @ rng.uniform(0.5, 1.5, (1, 8)) + 0.02 * rng.standard_normal((120, 8))
    with pytest.raises(ValueError, match="constant within block 2"):
        apt.four_split(r, f, n_missing=0)
    r[:30, 0] = r[60:, 0] = np.nan
    with pytest.raises(ValueError, match="column 0 has 30 periods with a return"):
        apt.fama_macbeth(r, f, unbalanced=True)


def test_the_result_explains_fixed_b_with_andrews_lags_and_repeated_factor_names() -> None:
    rng = np.random.default_rng(2)
    f = 0.005 + 0.04 * rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 5)) + 0.02 * rng.standard_normal((240, 5))
    with pytest.raises(ValueError, match="fixed_b=True needs a number of Newey-West lags"):
        apt.fama_macbeth(r, f, lags="andrews").wald_test(fixed_b=True)
    with pytest.raises(ValueError, match="more than one 'a'"):
        apt.fama_macbeth(r, pd.DataFrame(f, columns=["a", "a"])).asset_frame()
    with pytest.raises(ValueError, match="no residuals to check"):
        apt.residual_factor_check(f @ rng.uniform(0.5, 1.5, (2, 5)), f)


def test_an_unbalanced_period_counts_with_as_many_returns_as_coefficients() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((60, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((60, 8))
    r[5, 3:] = np.nan  # three returns for the constant and two premia
    r[9, 2:] = np.nan
    assert apt.fama_macbeth(r, f, unbalanced=True).nobs == 59


def test_numbers_are_names_when_the_columns_are_named_by_numbers() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((120, 1))
    r = pd.DataFrame(
        f @ rng.uniform(0.5, 1.5, (1, 6)) + 0.02 * rng.standard_normal((120, 6)), columns=range(1, 7)
    )
    assert apt.leave_out(r, f, groups={"g": [1, 2]}).left_out["g"].asset_names == ["3", "4", "5", "6"]
    with pytest.raises(ValueError, match="no column 0"):
        apt.leave_out(r, f, groups={"g": [0, 1]})


def test_tickers_that_are_numbers_leave_numbers_to_mean_positions() -> None:
    rng = np.random.default_rng(1)
    f = 0.04 * rng.standard_normal((120, 1))
    r = f + 0.02 * rng.standard_normal((120, 6))
    frame = pd.DataFrame(r, columns=["1101", "2330", "2412", "2317", "1301", "2881"])
    by_position = apt.leave_out(frame, f, groups={"first two": [0, 1]})
    by_name = apt.leave_out(frame, f, groups={"first two": ["1101", "2330"]})
    pd.testing.assert_frame_equal(by_position.to_frame(), by_name.to_frame())


def test_the_result_warns_of_a_missing_factor_and_only_then() -> None:
    rng = np.random.default_rng(8)
    f = 0.005 + 0.04 * rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 30)) + 0.02 * rng.standard_normal((240, 30))
    full, short = apt.fama_macbeth(r, f), apt.fama_macbeth(r, f[:, :1])
    assert full.missing_factor is False and "giglio_xiu" not in str(full)
    assert short.missing_factor is True and "giglio_xiu" in str(short)
    assert apt.fama_macbeth(r, f, bootstrap=99, rng=0).missing_factor is False
    assert apt.fama_macbeth(r, f, unbalanced=True).missing_factor is None
    own = np.column_stack([r, f[:, 0]])  # a factor among the test assets has no residuals
    assert apt.fama_macbeth(own, f).missing_factor is False


def test_automatic_lags_are_zero_where_the_pilot_variance_is_negative() -> None:
    x = np.tile([1.0, -1.0], 30)[:, None]
    assert nw_bandwidth(x) == 0


def test_rsquared_value_test_keeps_its_digits_when_the_fit_is_nearly_perfect() -> None:
    f, r = _panel(240)
    b = np.linalg.lstsq(np.c_[np.ones(240), f], r, rcond=None)[0][1:]
    r = r - r.mean(axis=0) + 0.002 + np.array([0.004, 0.003]) @ b  # priced by its betas but for the next line
    r = r + 1e-10 * np.resize([1.0, -1.0, 0.0], 10)
    res = apt.fama_macbeth(r, f)
    e, m = res.pricing_errors, r.mean(axis=0)
    assert apt.rsquared_value_test(r, f).statistic == pytest.approx(
        240 * float(e @ e) / float(((m - m.mean()) ** 2).sum()), rel=1e-10
    )


def test_traded_premia_test_refuses_a_fixed_difference_and_accepts_an_exact_factor() -> None:
    f, r = _panel(120, n=6, k=1)
    exact = apt.traded_premia_test(np.c_[r, f], f, weighting="gls", intercept=False)[0]
    assert (exact.statistic, exact.pvalue) == (0.0, 1.0)
    with pytest.raises(ValueError, match="by a fixed amount"):
        apt.traded_premia_test(f + 0.01, f, intercept=False)


def test_four_split_refuses_proxy_weights_with_the_factors_in_another_order() -> None:
    rng = np.random.default_rng(0)
    f = pd.DataFrame(0.005 + 0.04 * rng.standard_normal((120, 2)), columns=["mkt", "smb"])
    r = f.to_numpy() @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((120, 8))
    weights = pd.DataFrame([[0.0, 1.0]], columns=["smb", "mkt"])
    with pytest.raises(ValueError, match="proxy_weights is not in the order of the factors"):
        apt.four_split(r, f, proxy_weights=weights)
    with pytest.raises(ValueError, match="proxy_weights is not in the order of the factors"):
        apt.four_split(r, f, proxy_weights=weights.iloc[0])
    right = apt.four_split(r, f, proxy_weights=weights[f.columns])
    assert apt.four_split(r, f, proxy_weights=weights.iloc[0][f.columns]) == right


def test_fama_macbeth_shanken_tstat_stays_finite_on_noiseless_returns() -> None:
    rng = np.random.default_rng(0)
    hidden = 0.04 * rng.standard_normal((120, 3))
    returns = hidden @ rng.uniform(0.5, 1.5, (3, 25))
    factors = 0.04 * rng.standard_normal((120, 3))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = apt.fama_macbeth(returns, factors)

    se = res.std_errors("shanken")
    assert np.isfinite(se).all()
    assert np.isfinite(res.risk_premia / se).all()
    assert np.all(np.diag(res.cov["shanken"]) >= 0.0)


@pytest.mark.parametrize("gap", [1e-8, 1e-9, 1e-11])
def test_almost_identical_betas_are_refused_not_solved_to_wrong_premia(gap: float) -> None:
    # Issue 5: the premia came out wrong without a warning, or NumPy raised LinAlgError.
    for seed in range(20):
        g = np.random.default_rng(seed)
        f = 0.005 + 0.04 * g.standard_normal((120, 2))
        beta = g.uniform(0.5, 1.5, 10)
        far, near = (f @ np.vstack([beta, beta + d * g.standard_normal(10)]) for d in (1e-4, gap))
        np.testing.assert_allclose(apt.fama_macbeth(far, f).risk_premia[1:], f.mean(axis=0), atol=1e-6)
        with pytest.raises(ValueError, match="collinear"):
            apt.fama_macbeth(near, f)


@pytest.mark.parametrize("noise", [0.0, 1e-11])
def test_four_split_refuses_returns_made_of_other_factors(noise: float) -> None:
    for seed in range(20):
        g = np.random.default_rng(seed)
        r = 0.04 * g.standard_normal((120, 3)) @ g.uniform(0.5, 1.5, (3, 25)) + noise * g.standard_normal(
            (120, 25)
        )
        with pytest.raises(ValueError, match="betas of the four blocks are collinear"):
            apt.four_split(r, 0.04 * g.standard_normal((120, 3)))


def test_a_factor_may_not_have_the_name_of_the_intercept() -> None:
    rng = np.random.default_rng(0)
    f = pd.DataFrame(0.005 + 0.04 * rng.standard_normal((240, 2)), columns=["const", "alpha"])
    r = f.to_numpy() @ rng.uniform(0.5, 1.5, (2, 20)) + 0.02 * rng.standard_normal((240, 20))
    rows = pd.MultiIndex.from_product([range(60), range(50)], names=["date", "asset"])
    signal = pd.DataFrame({"const": rng.standard_normal(3000)}, index=rows)
    stocks = pd.DataFrame({"return": 0.1 * rng.standard_normal(3000)}, index=rows)
    for call in (
        lambda: apt.fama_macbeth(r, f),
        lambda: apt.giglio_xiu(r, f, n_components=2),
        lambda: apt.hj_distance(1 + r, f),
        lambda: apt.leave_out(r, f),
        lambda: apt.characteristic_premia(stocks, signal),
    ):
        with pytest.raises(ValueError, match="a column is named 'const'"):
            call()
    with pytest.raises(ValueError, match="a column is named 'alpha'"):
        apt.sdf_gmm(r, f, intercept=True)
    assert apt.fama_macbeth(r, f, intercept=False).names == ["const", "alpha"]
    assert apt.sdf_gmm(r, f, intercept=False).names == ["const", "alpha"]
