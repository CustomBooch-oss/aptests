from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import aptests as apt
from aptests.two_pass import _long_run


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


def test_shanken_adds_c_times_a_sigma_a_to_fama_macbeth() -> None:
    f, r = _panel(400)
    res = apt.fama_macbeth(r, f)
    x = np.hstack([np.ones((r.shape[1], 1)), res.betas])
    a = np.linalg.solve(x.T @ x, x.T)
    eps = (r - r.mean(0)) - (f - f.mean(0)) @ res.betas.T
    sigma = eps.T @ eps / len(r)
    c = res.risk_premia[1:] @ np.linalg.solve(np.cov(f, rowvar=False, ddof=0), res.risk_premia[1:])
    np.testing.assert_allclose(
        res.cov["shanken"] - res.cov["fama_macbeth"], c * a @ sigma @ a.T / len(r), rtol=1e-9, atol=1e-18
    )


@pytest.mark.parametrize("intercept", [True, False])
def test_point_estimates_and_errors_match_linearmodels(intercept: bool) -> None:
    pd = pytest.importorskip("pandas")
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


def test_lags_zero_is_the_plain_robust_covariance_and_lags_change_it() -> None:
    f, r = _panel(300, alpha=0.004)
    base = apt.fama_macbeth(r, f)
    assert not np.allclose(apt.fama_macbeth(r, f, lags=6).cov["robust"], base.cov["robust"])
    np.testing.assert_array_equal(apt.fama_macbeth(r, f, lags=0).cov["robust"], base.cov["robust"])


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
        assert _long_run(h, "auto")[0, 0] / len(x) == pytest.approx(expected, rel=1e-12)


def test_automatic_lags_work_through_the_public_functions() -> None:
    rng = np.random.default_rng(2)
    f = 0.005 + 0.04 * rng.standard_normal((300, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((300, 6))
    assert np.all(np.isfinite(apt.fama_macbeth(r, f, lags="auto").std_errors()))
    assert np.isfinite(apt.rank_test(r, f, lags="auto").statistic)
    with pytest.raises(ValueError, match="integer number of lags"):
        apt.rank_test(r, f, lags="auto", bootstrap=9)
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
    with pytest.raises(ValueError, match="'auto'"):
        apt.fama_macbeth(r, f, lags="auto", bootstrap=9)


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


def _weighted_gap(r: np.ndarray, f: np.ndarray, p: np.ndarray, weighting: str, intercept: bool) -> np.ndarray:
    """gamma_k - mean(f_k) of the two-pass regression with every sample moment weighted by p."""
    rc, fc = r - p @ r, f - p @ f
    betas = ((rc * p[:, None]).T @ fc) @ np.linalg.inv((fc * p[:, None]).T @ fc)
    x = np.hstack([np.ones((r.shape[1], 1)), betas]) if intercept else betas
    w = np.linalg.inv((rc * p[:, None]).T @ rc) if weighting == "gls" else np.eye(r.shape[1])
    gamma = np.linalg.solve(x.T @ w @ x, x.T @ w @ (p @ r))
    return gamma[int(intercept) :] - p @ f


@pytest.mark.parametrize("weighting", ["ols", "gls"])
@pytest.mark.parametrize("intercept", [True, False])
def test_traded_premia_test_uses_the_variance_of_the_numerical_influence_functions(
    weighting: str, intercept: bool
) -> None:
    rng = np.random.default_rng(46)
    t, eps = 300, 1e-6
    f = 0.006 + 0.045 * rng.standard_normal((t, 2))
    r = (
        0.003 * rng.standard_normal(8)
        + f @ rng.uniform(0.3, 1.5, (2, 8))
        + 0.03 * rng.standard_normal((t, 8))
    )
    base = np.full(t, 1 / t)
    gap = _weighted_gap(r, f, base, weighting, intercept)
    psi = np.array(
        [
            (_weighted_gap(r, f, (1 - eps) * base + eps * one, weighting, intercept) - gap) / eps
            for one in np.eye(t)
        ]
    )
    expected = gap**2 / (np.diag(psi.T @ psi) / t**2)
    res = apt.traded_premia_test(r, f, weighting=weighting, intercept=intercept)
    np.testing.assert_allclose([x.statistic for x in res], expected, rtol=1e-4)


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


def test_fama_macbeth_refuses_a_single_bootstrap_draw() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="at least 2 draws"):
        apt.fama_macbeth(rng.standard_normal((60, 5)), rng.standard_normal((60, 1)), bootstrap=1, rng=0)


def test_bootstrap_wald_test_needs_more_draws_than_premia() -> None:
    f, r = _panel(200, k=3)
    with pytest.raises(ValueError, match="needs more than 3 draws"):
        apt.fama_macbeth(r, f, bootstrap=3, rng=0).wald_test("bootstrap")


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
