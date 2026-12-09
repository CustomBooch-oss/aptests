from __future__ import annotations

import numpy as np
import pytest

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
    ab = apt.rsquared_test(r, f[:, :2], f[:, 1:])
    ba = apt.rsquared_test(r, f[:, 1:], f[:, :2])
    assert ba.statistic == pytest.approx(-ab.statistic, rel=1e-12)
    assert ba.pvalue == pytest.approx(ab.pvalue, rel=1e-12)
    assert ab.distribution == "normal"


def test_nested_models_are_compared_by_the_wald_test_of_the_extra_premia() -> None:
    f, r = _panel(2, 300)
    small, large = f[:, [2]], f[:, [0, 2]]  # the extra factor is column 0 of the larger model
    res = apt.rsquared_test(r, small, large, lags=2)
    fit = apt.fama_macbeth(r, large, lags=2)
    g, v = fit.risk_premia[1], fit.cov["misspecification_robust"][1, 1]
    assert res.statistic == pytest.approx(g**2 / v, rel=1e-12)
    assert res.df == (1.0,)
    assert apt.rsquared_test(r, large, small, lags=2).statistic == pytest.approx(res.statistic, rel=1e-12)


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
