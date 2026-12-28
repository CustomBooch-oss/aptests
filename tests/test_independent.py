"""aptests against second implementations written from the papers (independent.py)."""

from __future__ import annotations

from typing import Any

import independent as ind
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats

import aptests as apt

# T, N, K: ordinary, near-square, one asset, many factors; four kinds of errors by seed
SHAPES = [(0, 240, 10, 3), (1, 120, 6, 2), (2, 300, 12, 1), (3, 60, 8, 4), (4, 45, 25, 2), (5, 600, 20, 3)]
WIDE = [s for s in SHAPES if s[1] > 4 * s[2]]  # T well above N, for GLS
WEIGHTS = [("ols", True), ("ols", False), ("gls", True), ("gls", False)]


def same(test: apt.TestResult, reference: tuple[float, float], rtol: float = 1e-7) -> None:
    assert_allclose([test.statistic, test.pvalue], reference, rtol=rtol, atol=1e-13)


@pytest.mark.parametrize("shape", [*SHAPES, (6, 100, 1, 2)])
def test_time_series_tests(shape: tuple[int, int, int, int]) -> None:
    r, f = ind.panel(*shape)
    same(apt.grs(r, f), ind.grs(r, f))
    for name, reference in ind.spanning(r, f).items():
        same(getattr(apt, name)(r, f), reference)
    for test, name in zip(apt.step_down(r, f), ("kan_zhou_f1", "kan_zhou_f2"), strict=True):
        same(test, ind.spanning(r, f)[name])
    for lags in (0, 3):
        same(
            apt.sharpe_test(r[:, 0], f[:, 0], lags=lags, fixed_b=False),
            ind.sharpe_difference(r[:, 0], f[:, 0], lags),
        )
    assert apt.bayes_alpha_test(r, f).bayes_factor == pytest.approx(ind.bayes_factor(r, f), rel=1e-8)
    if r.shape[1] > 1:
        for p in (0.05, 0.01, None):
            same(apt.pesaran_yamagata(r, f, threshold_p=p, small_sample=False), ind.pesaran_yamagata(r, f, p))
        same(apt.pesaran_cd(r, f, robust=False), ind.pesaran_cd(r, f))
        for c in (0.5, 1.0, 1.5):
            for small in (True, False):
                res = apt.fan_liao_yao(r, f, threshold_c=c, small_sample=small)
                statistic, normal = ind.fan_liao_yao(r, f, c, small)
                v = r.shape[0] - f.shape[1] - 1
                nu = r.shape[1] * (v - 4) / (v - 1)  # a chi-square with the variance of the sum of squares
                skewed = float(stats.chi2.sf(nu + np.sqrt(2 * nu) * statistic, nu))
                same(res.test, (statistic, skewed if small else normal))


@pytest.mark.parametrize("lags", [0, 3, "auto", "llsw", "andrews"])
@pytest.mark.parametrize("shape", WIDE)
def test_robust_alpha_tests_and_every_choice_of_lags(shape: tuple[int, int, int, int], lags: Any) -> None:
    r, f = ind.panel(*shape)
    alphas, test = apt.alphas(r, f, lags=lags), apt.grs(r, f, robust=True, lags=lags, fixed_b=False)
    h = ind.alpha_influence(r, f)
    used = {"auto": ind.newey_west_1994(h), "llsw": round(1.3 * np.sqrt(len(r))) - 1}.get(lags, lags)
    assert alphas.lags == test.lags == used
    assert_allclose(alphas.cov["robust"], ind.long_run(h, used) / len(r), rtol=1e-7)
    same(test, ind.grs_robust(r, f, used))


@pytest.mark.parametrize(("weighting", "intercept"), WEIGHTS)
@pytest.mark.parametrize("shape", WIDE)
def test_two_pass_regressions(shape: tuple[int, int, int, int], weighting: str, intercept: bool) -> None:
    r, f = ind.panel(*shape)
    options: dict[str, Any] = {"weighting": weighting, "intercept": intercept}
    for lags in (0, 2):
        res = apt.fama_macbeth(r, f, lags=lags, **options)
        expected = ind.fama_macbeth(r, f, lags=lags, **options)
        assert_allclose(res.risk_premia, expected["risk_premia"], rtol=1e-8)
        assert res.rsquared == pytest.approx(expected["rsquared"], abs=1e-9)
        assert res.rsquared_std_error == pytest.approx(expected["rsquared_std_error"], rel=1e-6)
        for kind, cov in res.cov.items():
            assert_allclose(cov, expected[kind], rtol=1e-6, atol=1e-7 * np.abs(cov).max())
        tests = apt.traded_premia_test(r, f, lags=lags, fixed_b=False, **options)
        for test, *reference in zip(tests, *ind.traded_premia(r, f, lags=lags, **options), strict=True):
            same(test, reference, rtol=1e-5)
        if f.shape[1] > 1:
            pair = f[:, :1], f[:, 1:]
            same(
                apt.rsquared_test(r, *pair, lags=lags, fixed_b=False, **options),
                ind.rsquared_difference(r, *pair, lags=lags, **options),
                rtol=1e-5,
            )


@pytest.mark.parametrize("shape", SHAPES)
def test_specification_tests_and_estimators_robust_to_omitted_factors(shape) -> None:
    r, f = ind.panel(*shape)
    for lags in (0, 3):
        reference = ind.specification(r, f, lags)
        same(apt.csrt(r, f, robust=True, lags=lags, fixed_b=False), reference["csrt"])
        same(apt.rsquared_value_test(r, f, lags=lags), reference["rsquared"], rtol=1e-6)
    r, f = ind.panel(shape[0], max(shape[1], 120), 30, shape[3])
    for missing in range(f.shape[1] + 1):
        got = apt.four_split(r, f, n_missing=missing).risk_premia
        assert_allclose(got, ind.four_split(r, f, missing), rtol=1e-5)
    for p in (1, 3):
        assert_allclose(apt.giglio_xiu(r, f, n_components=p).risk_premia, ind.giglio_xiu(r, f, p), rtol=1e-7)
        got = apt.supervised_pca(r, f, n_components=p, n_selected=15).risk_premia
        assert_allclose(got, ind.supervised_pca(r, f, p, 15), rtol=1e-7)


@pytest.mark.parametrize("shape", WIDE)
def test_identification_tests(shape: tuple[int, int, int, int]) -> None:
    r, f = ind.panel(*shape)
    gamma = np.full(f.shape[1], 0.007)
    for lags in (0, 3):
        for j, test in enumerate(apt.beta_test(r, f, robust=True, lags=lags, bootstrap=0)):
            same(test, ind.robust_beta(r, f, j, lags))
        for j, test in enumerate(apt.beta_test(r, f, null="equal", robust=True, lags=lags, bootstrap=0)):
            same(test, ind.robust_beta(r[:, :1] - r[:, 1:], f, j, lags))
        same(apt.rank_test(r, f, lags=lags, bootstrap=0), ind.rank(r, f, lags))
        same(apt.premia_test(r, f, gamma, lags=lags, fixed_b=False), ind.anderson_rubin(r, f, gamma, lags))
    for method, statistic in ind.kleibergen(r, f, gamma).items():
        got = apt.premia_test(r, f, gamma, method=method, factor_means="fixed").statistic  # type: ignore[arg-type]
        assert got == pytest.approx(statistic, rel=1e-8)


@pytest.mark.parametrize("shape", WIDE)
def test_stochastic_discount_factors(shape: tuple[int, int, int, int]) -> None:
    r, f = ind.panel(*shape)
    n, k = r.shape[1], f.shape[1]
    for lags, prices in ((0, np.ones(n)), (3, np.linspace(0.9, 1.1, n))):
        if n > k + 1:
            res, expected = (
                apt.hj_distance(1 + r, f, prices=prices, lags=lags, bootstrap=0),
                ind.hj_distance(1 + r, f, prices, lags),
            )
            assert_allclose(res.params, expected["params"], rtol=1e-7)
            assert res.distance == pytest.approx(expected["distance"], rel=1e-8)
            assert res.test.pvalue == pytest.approx(expected["pvalue"], abs=1e-7)
            for kind, cov in res.cov.items():
                assert_allclose(cov, expected[kind], rtol=1e-6, atol=1e-7 * np.abs(cov).max())
        for weighting, intercept in WEIGHTS:
            options: dict[str, Any] = {"weighting": weighting, "intercept": intercept, "lags": lags}
            res, expected = apt.sdf_gmm(r, f, **options), ind.sdf_gmm(r, f, **options)
            assert_allclose(res.params, expected["params"], rtol=1e-7)
            cov = res.cov["misspecification_robust"]
            assert_allclose(
                cov, expected["misspecification_robust"], rtol=1e-5, atol=1e-7 * np.abs(cov).max()
            )


def test_out_of_sample_and_the_shrinkage_sdf() -> None:
    r, f = ind.panel(1, 150, 6, 3)
    for expanding in (False, True):
        res = apt.out_of_sample(r, {"one": f[:, :1], "all": f}, window=60, expanding=expanding)
        for j, x in enumerate((f[:, :1], f)):
            for name, value in ind.out_of_sample(r, x, 60, expanding).items():
                assert getattr(res, name)[j] == pytest.approx(value, rel=1e-9), name
    for kappa in (0.05, 0.5):
        got = apt.kozak_nagel_santosh(r, kappa=kappa)
        assert_allclose(got.params, ind.shrinkage_sdf(r, kappa), rtol=1e-9)
    chosen = apt.kozak_nagel_santosh(r, folds=3)
    scores = ind.shrinkage_scores(r, np.logspace(-3, 1, 100), 3)
    assert_allclose(chosen.cross_validated_rsquared, scores, atol=1e-9)
    assert chosen.kappa == pytest.approx(np.logspace(-3, 1, 100)[scores.argmax()])
