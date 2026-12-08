from __future__ import annotations

import numpy as np
import pytest

import aptests as apt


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
        res = apt.fama_macbeth(f, r, weighting=weighting)
        x = np.hstack([np.ones((r.shape[1], 1)), res.betas])
        w = np.linalg.inv(np.cov(r, rowvar=False, ddof=0)) if weighting == "gls" else np.eye(r.shape[1])
        per_period = np.linalg.solve(x.T @ w @ x, x.T @ w @ r.T).T
        np.testing.assert_allclose(per_period.mean(axis=0), res.gamma, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(res.pricing_errors, r.mean(axis=0) - x @ res.gamma, atol=1e-14)


def test_shanken_adds_c_times_a_sigma_a_to_fama_macbeth() -> None:
    f, r = _panel(400)
    res = apt.fama_macbeth(f, r)
    x = np.hstack([np.ones((r.shape[1], 1)), res.betas])
    a = np.linalg.solve(x.T @ x, x.T)
    eps = (r - r.mean(0)) - (f - f.mean(0)) @ res.betas.T
    sigma = eps.T @ eps / len(r)
    c = res.gamma[1:] @ np.linalg.solve(np.cov(f, rowvar=False, ddof=0), res.gamma[1:])
    np.testing.assert_allclose(
        res.cov["shanken"] - res.cov["fama_macbeth"], c * a @ sigma @ a.T / len(r), rtol=1e-9, atol=1e-18
    )


@pytest.mark.parametrize("intercept", [True, False])
def test_point_estimates_and_errors_match_linearmodels(intercept: bool) -> None:
    pd = pytest.importorskip("pandas")
    lm = pytest.importorskip("linearmodels.asset_pricing")
    f, r = _panel(600, alpha=0.002, seed=7)
    ours = apt.fama_macbeth(f, r, intercept=intercept)
    theirs = lm.LinearFactorModel(pd.DataFrame(r), pd.DataFrame(f), risk_free=intercept).fit(
        cov_type="robust"
    )
    np.testing.assert_allclose(theirs.risk_premia.to_numpy(), ours.gamma, rtol=1e-10)
    # linearmodels' GMM covariance is the misspecification-robust one with a T / (T - K - 1) factor.
    t, k = f.shape
    np.testing.assert_allclose(
        theirs.risk_premia_se.to_numpy(),
        ours.se("misspecification_robust") * np.sqrt(t / (t - k - 1)),
        rtol=1e-8,
    )


@pytest.mark.parametrize(("weighting", "intercept"), [("ols", True), ("gls", True), ("gls", False)])
def test_misspecification_robust_variance_matches_the_jackknife(weighting: str, intercept: bool) -> None:
    f, r = _panel(1200, alpha=0.01, seed=5)
    t = len(r)
    full = apt.fama_macbeth(f, r, weighting=weighting, intercept=intercept)  # type: ignore[arg-type]
    keep = np.ones(t, dtype=bool)
    loo = []
    for i in range(t):
        keep[i] = False
        loo.append(apt.fama_macbeth(f[keep], r[keep], weighting=weighting, intercept=intercept).gamma)  # type: ignore[arg-type]
        keep[i] = True
    d = np.array(loo) - np.mean(loo, axis=0)
    jackknife_se = np.sqrt(np.diag((t - 1) / t * d.T @ d))
    np.testing.assert_allclose(jackknife_se, full.se("misspecification_robust"), rtol=0.03)


def test_lags_zero_is_the_plain_robust_covariance_and_lags_change_it() -> None:
    f, r = _panel(300, alpha=0.004)
    base = apt.fama_macbeth(f, r)
    assert not np.allclose(apt.fama_macbeth(f, r, lags=6).cov["robust"], base.cov["robust"])
    np.testing.assert_array_equal(apt.fama_macbeth(f, r, lags=0).cov["robust"], base.cov["robust"])


def test_result_helpers_and_r2() -> None:
    f, r = _panel(300)
    res = apt.fama_macbeth(f, r)
    assert res.names == ["const", "factor_0", "factor_1"]
    np.testing.assert_allclose(res.tstat("shanken"), res.gamma / np.sqrt(np.diag(res.cov["shanken"])))
    assert res.r2 <= 1.0
    exact = apt.fama_macbeth(f, f @ np.array([[1.0, 0.5, 2.0], [0.3, 1.2, -0.4]]) + 0.01)
    assert exact.r2 == pytest.approx(1.0)


def test_validation() -> None:
    f, r = _panel(50)
    with pytest.raises(ValueError, match="weighting"):
        apt.fama_macbeth(f, r, weighting="wls")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least as many test assets"):
        apt.fama_macbeth(f, r[:, :2])
    with pytest.raises(ValueError, match="lags"):
        apt.fama_macbeth(f, r, lags=-1)
