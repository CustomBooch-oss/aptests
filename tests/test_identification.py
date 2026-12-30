from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

import aptests as apt
from aptests import _bootstrap, _hac

DATA = Path(__file__).parent / "data"


def _panel(
    seed: int, t: int, betas: np.ndarray, heteroskedastic: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    k = betas.shape[1]
    f = 0.01 + 0.05 * rng.standard_normal((t, k))
    scale = 1.0 + 10.0 * np.abs(f[:, :1]) if heteroskedastic else 1.0
    r = f @ betas.T + 0.03 * scale * rng.standard_normal((t, betas.shape[0]))
    return f, r


def _betas(seed: int, n: int, k: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1.0, 1.5, (n, k))


def test_beta_test_for_one_asset_is_the_squared_ols_t_statistic() -> None:
    f, r = _panel(0, 200, _betas(0, 1, 3), heteroskedastic=False)
    ols = sm.OLS(r[:, 0], sm.add_constant(f)).fit()
    for j, res in enumerate(apt.beta_test(r, f)):
        assert res.statistic == pytest.approx(ols.tvalues[j + 1] ** 2, rel=1e-10)
        assert res.pvalue == pytest.approx(ols.pvalues[j + 1], rel=1e-8)


@pytest.mark.parametrize("lags", [0, 3])
def test_robust_beta_test_for_one_asset_matches_statsmodels_wald(lags: int) -> None:
    f, r = _panel(1, 300, _betas(1, 1, 2))
    model = sm.OLS(r[:, 0], sm.add_constant(f))
    if lags:
        ols = model.fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False})
    else:
        ols = model.fit(cov_type="HC0")
    cov = ols.cov_params()
    for j, res in enumerate(apt.beta_test(r, f, robust=True, lags=lags)):
        assert res.statistic == pytest.approx(ols.params[j + 1] ** 2 / cov[j + 1, j + 1], rel=1e-10)


def test_exact_beta_test_has_uniform_pvalues_under_the_null() -> None:
    betas = np.c_[_betas(2, 5, 1), np.zeros(5)]
    p = [apt.beta_test(*_panel(s, 30, betas, heteroskedastic=False)[::-1])[1].pvalue for s in range(2000)]
    assert stats.kstest(p, "uniform").pvalue > 0.01


def test_beta_test_rejects_a_factor_with_betas_and_not_a_useless_one() -> None:
    betas = np.c_[_betas(3, 10, 1), np.zeros(10)]
    priced, useless = apt.beta_test(*_panel(3, 600, betas)[::-1])
    assert priced.pvalue < 1e-6
    assert useless.pvalue > 0.01


def test_rank_test_with_one_factor_and_no_intercept_equals_robust_beta_test() -> None:
    f, r = _panel(4, 400, _betas(4, 6, 1))
    rank = apt.rank_test(r, f, intercept=False, lags=2, bootstrap=0)
    (beta,) = apt.beta_test(r, f, robust=True, lags=2, bootstrap=0)
    assert rank.statistic == pytest.approx(beta.statistic, rel=1e-10)
    assert rank.df == (6,)


@pytest.mark.parametrize("intercept", [False, True])
@pytest.mark.parametrize("lags", [0, 3])
@pytest.mark.parametrize("k", [1, 2])
def test_premia_test_equals_a_wald_test_on_the_joint_covariance_of_linearmodels(
    k: int, lags: int, intercept: bool
) -> None:
    """The default method: mean returns less betas times the premia, by the delta method from a system of
    time-series regressions and factor means."""
    system = pytest.importorskip("linearmodels.system")
    f, r = _panel(8, 120, _betas(8, 6, k))
    d = r[:, :-1] - r[:, -1:] if intercept else r
    n, one = d.shape[1], np.ones((len(d), 1))
    equations = {f"r{i}": {"dependent": d[:, [i]], "exog": np.hstack([one, f])} for i in range(n)}
    equations |= {f"f{j}": {"dependent": f[:, [j]], "exog": one} for j in range(k)}
    cov = {"cov_type": "kernel", "kernel": "bartlett", "bandwidth": lags} if lags else {"cov_type": "robust"}
    fit = system.SUR(equations).fit(method="ols", debiased=False, **cov)
    estimates = np.asarray(fit.params)
    lines, means = estimates[:-k].reshape(n, k + 1), estimates[-k:]

    def wald(premia: np.ndarray) -> float:
        gap = means - premia
        jac = np.hstack([np.kron(np.eye(n), np.r_[1.0, gap]), lines[:, 1:]])
        error = lines[:, 0] + lines[:, 1:] @ gap
        return float(error @ np.linalg.solve(jac @ np.asarray(fit.cov) @ jac.T, error))

    options = {"lags": lags, "intercept": intercept, "fixed_b": False}
    for premia in (np.zeros(k), means, np.full(k, 0.02)):
        assert apt.premia_test(r, f, premia, **options).statistic == pytest.approx(wald(premia), rel=1e-9)
    if k == 1:
        intervals = np.asarray(apt.premia_interval(r, f, **options).intervals)
        ends = intervals[np.isfinite(intervals)]
        assert len(ends)
        for end in ends:
            assert wald(np.array([end])) == pytest.approx(stats.chi2.isf(0.05, n), rel=1e-7)


FIXEST = json.loads((DATA / "fixest_reference.json").read_text())


@pytest.mark.parametrize("case", [c for c in FIXEST if c != "_provenance"])
def test_rank_test_with_as_many_assets_as_factors_matches_r_fixest(case: str) -> None:
    panel, intercept, lags = case.split("/")
    f, r = (np.loadtxt(DATA / f"{panel}_{s}.csv", delimiter=",", ndmin=2) for s in ("r1", "r2"))
    const = intercept == "intercept"
    out = apt.rank_test(r[:, : f.shape[1] + const], f, intercept=const, lags=int(lags), bootstrap=0)
    assert out.statistic == pytest.approx(FIXEST[case]["stat"], rel=1e-10)
    assert out.pvalue == pytest.approx(FIXEST[case]["pval"], rel=1e-8)


@pytest.mark.parametrize("intercept", [False, True])
def test_rank_test_does_not_depend_on_how_factors_are_scaled_or_combined(intercept: bool) -> None:
    f, r = _panel(5, 500, _betas(5, 6, 2))
    mix = np.array([[2.0, 0.5], [-1.0, 3.0]])
    assert apt.rank_test(r, f @ mix + 0.1, intercept=intercept).statistic == pytest.approx(
        apt.rank_test(r, f, intercept=intercept).statistic, rel=1e-8
    )


def test_rank_test_without_intercept_does_not_depend_on_portfolios_formed_from_the_assets() -> None:
    f, r = _panel(6, 500, _betas(6, 6, 2))
    mix = np.random.default_rng(6).standard_normal((6, 6))
    assert apt.rank_test(r @ mix, f, intercept=False).statistic == pytest.approx(
        apt.rank_test(r, f, intercept=False).statistic, rel=1e-8
    )


def test_rank_test_with_intercept_does_not_depend_on_which_asset_comes_last() -> None:
    f, r = _panel(7, 500, _betas(7, 6, 2))
    mix = np.random.default_rng(7).standard_normal((6, 6))
    mix += (1.0 - mix.sum(axis=0)) / 6  # each column sums to 1: portfolios of the assets
    base = apt.rank_test(r, f).statistic
    assert apt.rank_test(r[:, ::-1], f).statistic == pytest.approx(base, rel=1e-8)
    assert apt.rank_test(r @ mix, f).statistic == pytest.approx(base, rel=1e-8)


def test_rank_test_tells_identified_models_from_useless_and_level_factors() -> None:
    n, reps = 5, 200
    full = _betas(8, n, 2)
    useless = np.c_[full[:, :1], np.zeros(n)]
    level = np.c_[np.ones(n), full[:, 1:]]  # same beta for every asset: collinear with the intercept
    reject = {"full": 0, "useless": 0, "level": 0, "level_no_intercept": 0}
    for s in range(reps):
        reject["full"] += apt.rank_test(*_panel(s, 1000, full)[::-1]).pvalue < 0.05
        reject["useless"] += apt.rank_test(*_panel(s, 1000, useless)[::-1], intercept=False).pvalue < 0.05
        f, r = _panel(s, 1000, level)
        reject["level"] += apt.rank_test(r, f).pvalue < 0.05
        reject["level_no_intercept"] += apt.rank_test(r, f, intercept=False).pvalue < 0.05
    assert reject["full"] / reps > 0.95
    assert reject["level_no_intercept"] / reps > 0.95
    assert reject["useless"] / reps < 0.10
    assert reject["level"] / reps < 0.10


def test_input_validation() -> None:
    f, r = _panel(9, 100, _betas(9, 4, 2))
    with pytest.raises(ValueError, match="robust=True"):
        apt.beta_test(r, f, lags=2)
    with pytest.raises(ValueError, match="non-negative"):
        apt.beta_test(r, f, robust=True, lags=-1)
    with pytest.raises(ValueError, match="non-negative"):
        apt.rank_test(r, f, lags=-1)
    with pytest.raises(ValueError, match="T > N"):
        apt.beta_test(r[:6], f[:6])
    with pytest.raises(ValueError, match="at least K"):
        apt.rank_test(r[:, :2], f)
    with pytest.raises(ValueError, match="two test assets"):
        apt.rank_test(r[:, :1], f[:, :1])
    with pytest.raises(ValueError, match="collinear"):
        apt.rank_test(np.c_[r, r[:, :1]], f, intercept=False)


def test_bootstrap_pvalues_are_reproducible_and_labelled() -> None:
    f, r = _panel(10, 300, np.c_[_betas(10, 6, 1), np.zeros(6)])
    first = apt.rank_test(r, f, intercept=False, bootstrap=99, rng=1)
    again = apt.rank_test(r, f, intercept=False, bootstrap=99, rng=1)
    assert first == again
    assert first.distribution == "wild bootstrap, 99 draws"
    assert 1 / 100 <= first.pvalue <= 1
    useless = apt.beta_test(r, f, robust=True, bootstrap=99, rng=1)[1]
    assert useless.statistic == apt.beta_test(r, f, robust=True)[1].statistic


def test_bootstrap_keeps_size_where_chi2_over_rejects_and_keeps_power() -> None:
    n, reps = 12, 60
    useless = np.c_[_betas(11, n, 1), np.zeros(n)]
    full = _betas(12, n, 2)
    null_boot = null_chi2 = power = 0
    for s in range(reps):
        f, r = _panel(s, 150, useless)
        null_boot += apt.rank_test(r, f, intercept=False, bootstrap=99, rng=s).pvalue < 0.05
        null_chi2 += apt.rank_test(r, f, intercept=False).pvalue < 0.05
        power += apt.rank_test(*_panel(s, 150, full)[::-1], bootstrap=99, rng=s).pvalue < 0.05
    assert null_boot / reps <= 0.12
    assert null_boot < null_chi2
    assert power / reps > 0.9


def test_bootstrap_options_are_validated() -> None:
    f, r = _panel(13, 100, _betas(13, 4, 2))
    with pytest.raises(ValueError, match="only with robust=True"):
        apt.beta_test(r, f, bootstrap=99)
    with pytest.raises(ValueError, match="non-negative number of draws"):
        apt.rank_test(r, f, bootstrap=-1)


def _priced(seed: int, t: int, n: int, scale: float, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = rng.normal(0.5, 4.0, (t, 1))
    b = scale * rng.normal(1.0, 0.5, n)
    e = rng.normal(0.0, 3.0, (t, n)) * rng.uniform(0.5, 1.5, (t, 1))
    return f, 0.3 + gamma * b + (f - 0.5) * b + e


def test_premia_test_at_zero_without_intercept_is_the_squared_mean_t_statistic() -> None:
    f, r = _priced(0, 250, 1, 1.0, 0.5)
    res = apt.premia_test(r, f, [0.0], intercept=False)
    x = r[:, 0]
    assert res.statistic == pytest.approx(len(x) * x.mean() ** 2 / x.var(), rel=1e-10)
    assert res.df == (1, 1 / 250)  # and the bandwidth over T of the fixed-b distribution


def test_premia_test_does_not_depend_on_which_asset_comes_last() -> None:
    f, r = _priced(1, 300, 6, 1.0, 0.5)
    a = apt.premia_test(r, f, [0.2], lags=2).statistic
    assert apt.premia_test(r[:, ::-1], f, [0.2], lags=2).statistic == pytest.approx(a, rel=1e-9)


def _autocorrelated(n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(43)
    f, e = rng.standard_normal((240, 2)), rng.standard_normal((240, n))
    for i in range(1, 240):
        f[i] += 0.3 * f[i - 1]
        e[i] += 0.3 * e[i - 1]
    f = 0.045 * f
    return f, f[:, :1] * rng.uniform(0.7, 1.3, n) + 0.02 * e


@pytest.mark.parametrize(
    "test",
    [
        lambda r, f: [apt.rank_test(r, f, lags="auto", bootstrap=99, rng=0)],
        lambda r, f: [apt.rank_test(r, f, lags="auto", bootstrap=0)],
        lambda r, f: apt.beta_test(r, f, null="equal", robust=True, lags="auto", bootstrap=99, rng=0),
        lambda r, f: apt.beta_test(r, f, null="equal", robust=True, lags="auto", bootstrap=0),
        lambda r, f: [apt.premia_test(r, f, [0.0, 0.01], lags="auto")],
    ],
    ids=["rank_test bootstrap", "rank_test", "beta_test bootstrap", "beta_test", "premia_test"],
)
def test_automatic_lags_do_not_depend_on_the_order_of_the_assets(test) -> None:
    f, r = _autocorrelated(10)
    base = test(r, f)
    for i in range(1, 10):  # every asset first once, and last once
        for new, old in zip(test(np.roll(r, i, axis=1), f), base, strict=True):
            assert new.lags == old.lags
            assert new.statistic == pytest.approx(old.statistic, rel=1e-8)
            assert new.pvalue == pytest.approx(old.pvalue, rel=1e-6)


def test_premia_sets_with_automatic_lags_do_not_depend_on_the_order_of_the_assets() -> None:
    f, r = _autocorrelated(10)
    f, grid = f[:, :1], np.linspace(-0.05, 0.05, 101)
    interval = apt.premia_interval(r, f, lags="auto")
    kept = apt.premia_confidence_set(r, f, grid, lags="auto")
    for i in range(1, 10):
        turned = np.roll(r, i, axis=1)
        new = apt.premia_interval(turned, f, lags="auto")
        assert new.lags == interval.lags
        np.testing.assert_allclose(new.intervals, interval.intervals, rtol=1e-6)
        np.testing.assert_array_equal(apt.premia_confidence_set(turned, f, grid, lags="auto"), kept)


def test_two_assets_keep_the_automatic_lags_of_their_difference() -> None:
    """Less their average they would cancel in the sum the lags are chosen from, which gives 0 lags."""
    f, r = _autocorrelated(2)
    diff = r[:, :1] - r[:, 1:]
    for assets in (r, r[:, ::-1]):
        res = apt.premia_test(assets, f[:, :1], [0.0], lags="auto")
        assert res.lags == _hac.nw_bandwidth(diff - diff.mean(axis=0)) > 0


@pytest.mark.parametrize("scale", [1.0, 0.1, 0.0])
def test_premia_test_keeps_its_size_however_weak_the_factor(scale: float) -> None:
    p = [apt.premia_test(*_priced(s, 600, 10, scale, 0.5)[::-1], [0.5]).pvalue for s in range(300)]
    assert 0.02 < np.mean(np.array(p) < 0.05) < 0.09


def test_premia_confidence_set_covers_the_truth_and_is_unbounded_for_a_useless_factor() -> None:
    grid = np.linspace(-5.0, 5.0, 101)
    strong = apt.premia_confidence_set(*_priced(0, 2000, 10, 1.0, 0.5)[::-1], grid)
    assert strong.min() < 0.5 < strong.max() and len(strong) < len(grid)
    assert len(apt.premia_confidence_set(*_priced(2, 2000, 10, 0.0, 0.5)[::-1], grid)) == len(grid)


def test_premia_test_input_validation() -> None:
    f, r = _priced(3, 100, 4, 1.0, 0.5)
    with pytest.raises(ValueError, match="one premium per factor"):
        apt.premia_test(r, f, [0.1, 0.2])
    with pytest.raises(ValueError, match="at least two test assets"):
        apt.premia_test(r[:, :1], f, [0.1])
    with pytest.raises(ValueError, match="lags"):
        apt.premia_test(r, f, [0.1], lags=-1)
    with pytest.raises(ValueError, match="level"):
        apt.premia_confidence_set(r, f, [0.0], confidence_level=1.0)
    with pytest.raises(ValueError, match="one-factor"):
        apt.premia_confidence_set(r, np.hstack([f, f**2]), [0.0])


def _iid_priced(seed: int, t: int, n: int, scale: float, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = rng.normal(0.5, 4.0, (t, 1))
    b = scale * rng.normal(1.0, 0.5, n)
    return f, gamma * b + (f - f.mean()) * b + rng.normal(0.0, 3.0, (t, n))


KLEIBERGEN = ["grs_far", "gls_lm", "jgls", "fm_lm", "jfm", "clr"]


def test_kleibergen_statistics_split_the_factor_ar_statistic() -> None:
    f, r = _iid_priced(0, 200, 8, 1.0, 0.3)
    t, k, n = 200, 1, 8

    def raw(method: str) -> float:
        res = apt.premia_test(r, f, [0.5], method=method, factor_means="fixed", intercept=False)
        scale = {
            "grs_far": (t - k - n) / ((t - k - 1) * n),
            "jgls": (t - n) / ((t - k - 1) * (n - k)),
            "fm_lm": (t - 2 * k) / ((t - k - 1) * k),
        }.get(method, 1.0)
        return res.statistic / scale

    assert raw("gls_lm") + raw("jgls") == pytest.approx(raw("grs_far"), rel=1e-10)
    assert raw("fm_lm") + raw("jfm") == pytest.approx(raw("grs_far"), rel=1e-10)


def test_clr_pvalue_moves_between_its_two_limits() -> None:
    from aptests.identification import _clr_pvalue

    assert _clr_pvalue(15.0, 0.0, 10) == pytest.approx(stats.chi2.sf(15.0, 10), rel=1e-9)
    assert _clr_pvalue(3.0, 1e9, 10) == pytest.approx(stats.chi2.sf(3.0, 1), rel=1e-6)
    pvalues = [_clr_pvalue(3.0, rank, 10) for rank in [0.0, 1.0, 10.0, 100.0, 1e4]]
    assert pvalues == sorted(pvalues, reverse=True)


@pytest.mark.parametrize("method", ["grs_far", "gls_lm", "jgls", "clr"])
def test_invariant_kleibergen_tests_do_not_depend_on_which_asset_comes_last(method: str) -> None:
    f, r = _iid_priced(1, 300, 6, 1.0, 0.5)
    a = apt.premia_test(r, f, [0.2], method=method, factor_means="fixed").statistic
    b = apt.premia_test(r[:, ::-1], f, [0.2], method=method, factor_means="fixed").statistic
    assert b == pytest.approx(a, rel=1e-9)


@pytest.mark.parametrize("scale", [1.0, 0.0])
def test_exact_kleibergen_tests_keep_their_size_however_weak_the_factor(scale: float) -> None:
    # T close to N, where the chi-square versions over-reject and the exact F versions should not
    draws = [_iid_priced(s, 40, 20, scale, 0.5) for s in range(1500)]
    for method in ["grs_far", "jgls", "fm_lm"]:
        p = np.array(
            [
                apt.premia_test(r, f, [0.5], method=method, factor_means="fixed", intercept=False).pvalue
                for f, r in draws
            ]
        )
        assert 0.035 < np.mean(p < 0.05) < 0.065, method


def test_clr_and_gls_lm_reject_a_wrong_premium_that_ar_misses_with_many_assets() -> None:
    p = {m: [] for m in ["grs_far", "gls_lm", "clr"]}
    for s in range(200):
        f, r = _iid_priced(s, 240, 25, 1.0, 0.5)
        for m in p:
            p[m].append(
                apt.premia_test(r, f, [0.6], method=m, factor_means="fixed", intercept=False).pvalue < 0.05
            )
    assert np.mean(p["gls_lm"]) > np.mean(p["grs_far"]) + 0.3  # about 0.83 against 0.27
    assert np.mean(p["clr"]) > np.mean(p["grs_far"]) + 0.3


def test_premia_confidence_set_accepts_every_premia_method() -> None:
    f, r = _iid_priced(2, 600, 10, 1.0, 0.5)
    grid = np.linspace(-1.5, 2.5, 81)
    for method in ["ar", "grs_far", "gls_lm", "fm_lm", "clr"]:
        kept = apt.premia_confidence_set(r, f, grid, method=method, factor_means="fixed")
        assert kept.min() < 0.5 < kept.max(), method


def test_kleibergen_method_validation() -> None:
    f, r = _iid_priced(3, 100, 4, 1.0, 0.5)
    with pytest.raises(ValueError, match="method must be one of"):
        apt.premia_test(r, f, [0.1], method="klm")
    with pytest.raises(ValueError, match="takes no lags"):
        apt.premia_test(r, f, [0.1], method="gls_lm", lags=2)
    with pytest.raises(ValueError, match="one-factor"):
        apt.premia_test(r, np.hstack([f, f**2]), [0.1, 0.0], method="clr", factor_means="fixed")
    with pytest.raises(ValueError, match="more test assets than factors"):
        apt.premia_test(r[:, :2], f, [0.1], method="jgls")
    with pytest.raises(ValueError, match="method must be"):
        apt.premia_confidence_set(r, f, [0.0], method="jgls")


def test_equal_beta_test_is_exact_and_rejects_dispersed_betas() -> None:
    rng = np.random.default_rng(31)
    t, n = 30, 6
    p = []
    for _ in range(2000):
        f = rng.standard_normal((t, 2))
        r = f @ np.array([[0.8] * n, rng.uniform(0.5, 1.5, n)]) + rng.standard_normal((t, n))
        p.append(apt.beta_test(r, f, null="equal")[0].pvalue)  # first factor: equal betas
    assert stats.kstest(p, "uniform").pvalue > 0.01
    f = rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, n)) + 0.3 * rng.standard_normal((240, n))
    res = apt.beta_test(r, f, null="equal")
    assert res[0].pvalue < 1e-6 and res[0].name == "Equal-beta test, factor_0"
    assert res[0].df == (n - 1, 240 - 2 - (n - 1))
    shifted = apt.beta_test(r + 0.7 * f[:, :1], f, null="equal")  # same beta added to every asset
    assert shifted[0].statistic == pytest.approx(res[0].statistic)


def test_exact_beta_tests_do_not_depend_on_a_large_factor_mean() -> None:
    rng = np.random.default_rng(5)
    f = 0.04 * rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((240, 8))
    for null in ("zero", "equal"):
        base = [x.statistic for x in apt.beta_test(r, f, null=null)]
        shifted = [x.statistic for x in apt.beta_test(r, f + 1e6, null=null)]
        np.testing.assert_allclose(shifted, base, rtol=1e-6)


def test_kleibergen_kong_zhan_size_claims_hold_with_fixed_factors() -> None:
    # Their section 3.1: one factor, T = 55, 31 assets; factors fixed (Assumption 2).
    from aptests.identification import _kleibergen, _moments

    rng = np.random.default_rng(21)
    t, n, reps = 55, 31, 600
    b = rng.uniform(0.5, 2.0, n)
    f = rng.standard_normal((t, 1))
    f -= f.mean()
    exact = dict.fromkeys(("grs_far", "jgls", "fm_lm"), 0)
    far_chi2 = fm_chi2 = 0
    for _ in range(reps):
        r = 1.0 + 2.0 * b + f @ b[None, :] + rng.standard_normal((t, n))
        for m in exact:
            exact[m] += apt.premia_test(r, f, [2.0], method=m).pvalue < 0.05
        s = _kleibergen(_moments(f, r[:, :-1] - r[:, -1:]), np.array([2.0]))
        far_chi2 += stats.chi2.sf(s["far"], n - 1) < 0.05
        fm_chi2 += stats.chi2.sf(s["fm_lm"], 1) < 0.05
    assert all(0.025 < v / reps < 0.08 for v in exact.values()), exact
    assert far_chi2 / reps > 0.5  # the chi-square FAR fails with N close to T
    assert abs(fm_chi2 - exact["fm_lm"]) / reps < 0.025  # FM-LM barely depends on N (their Theorem 6)


def test_clr_conditional_pvalue_matches_monte_carlo_of_its_limiting_distribution() -> None:
    # Independent of the numerical integration in aptests: simulate Kleibergen's (2009) limit
    # given the rank statistic, GLS-LM ~ chi2(1) and JGLS ~ chi2(n - 1) independent.
    from aptests.identification import _kleibergen, _moments

    rng = np.random.default_rng(9)
    n_assets = 8
    sims = rng.chisquare(1, 400_000), rng.chisquare(n_assets - 2, 400_000)
    # Weak betas (p-values 0.38, 0.90, 0.097) and strong betas (0.011, 0.75, 0.003).
    cases = []
    for t, low, high, sd, gammas in [
        (120, 0.2, 0.8, 0.03, (0.0, 0.01, 0.03)),
        (240, 0.8, 1.5, 0.02, (0.0, 0.004, 0.01)),
    ]:
        f = 0.04 * rng.standard_normal((t, 1))
        r = 0.004 + f @ rng.uniform(low, high, (1, n_assets)) + sd * rng.standard_normal((t, n_assets))
        cases += [(f, r, gamma) for gamma in gammas]
    for f, r, gamma in cases:
        res = apt.premia_test(r, f, [gamma], method="clr", factor_means="fixed")
        s = _kleibergen(_moments(f, r[:, :-1] - r[:, -1:]), np.array([gamma]))
        lm, j = sims
        far = lm + j
        clr = 0.5 * (far - s["rank"] + np.sqrt((far + s["rank"]) ** 2 - 4 * s["rank"] * j))
        p_mc = float(np.mean(clr >= res.statistic))
        assert abs(res.pvalue - p_mc) < 4 * np.sqrt(p_mc * (1 - p_mc) / clr.size) + 1e-4, (
            gamma,
            res.pvalue,
            p_mc,
        )


@pytest.mark.parametrize(("lags", "t"), [(0, 150), (1, 150), (4, 152), (11, 150), (40, 150)])
def test_beta_bootstrap_shortcut_equals_rerunning_the_regression_for_each_draw(lags, t) -> None:
    from aptests import identification

    f, r = _panel(31, t, _betas(31, 5, 2))
    _, b, e = identification._wald(f, r, 0)
    fc = f - f.mean(axis=0)
    a = identification._betas(f, r)[3]
    z = np.linalg.qr(np.column_stack([np.ones(len(f)), fc]))[0]
    signs = _bootstrap.sign_weights(t, 20, lags, np.random.default_rng(0))
    for j in range(2):
        b_null = b.copy()
        b_null[:, j] = 0.0
        loop = [identification._wald(f, fc @ b_null.T + e * w[:, None], lags)[0][j] for w in signs]
        np.testing.assert_allclose(
            identification._wald_draws(e, a, z, j, signs, lags), loop, rtol=1e-11, atol=1e-20
        )


def _traded(seed: int, t: int = 300, n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    g = 0.005 + 0.045 * rng.standard_normal((t, 1))
    return g, 0.001 + g @ rng.uniform(0.8, 1.3, (1, n)) + 0.02 * rng.standard_normal((t, n))


def test_estimated_factor_means_add_their_sampling_error_to_the_covariance_of_the_pricing_errors() -> None:
    f, r = _traded(40)
    rd, gamma, t = r[:, :-1] - r[:, -1:], 0.004, len(f)
    z = np.c_[f - f.mean() + gamma]
    b = np.linalg.lstsq(z, rd, rcond=None)[0].T  # restricted betas, no intercept
    x = np.c_[np.ones(t), f]
    u = rd - x @ np.linalg.lstsq(x, rd, rcond=None)[0]
    q = float(np.var(f))
    c = 1.0 / (1.0 + gamma**2 / q)
    omega = c * u.T @ u / (t - 2) + c**2 * q * b @ b.T
    e = rd.mean(axis=0) - b[:, 0] * gamma
    far = t * e @ np.linalg.solve(omega, e)
    lm = t * (b[:, 0] @ np.linalg.solve(omega, e)) ** 2 / (b[:, 0] @ np.linalg.solve(omega, b[:, 0]))
    fm = t * (b[:, 0] @ e) ** 2 / (b[:, 0] @ omega @ b[:, 0])
    got = {
        m: apt.premia_test(r, f, [gamma], method=m, factor_means="estimated")
        for m in ("grs_far", "gls_lm", "jgls", "fm_lm")
    }
    m = rd.shape[1]  # the exact-F scalings of the fixed-factor case, applied to the corrected statistics
    np.testing.assert_allclose(
        [got["grs_far"].statistic, got["gls_lm"].statistic, got["jgls"].statistic, got["fm_lm"].statistic],
        [
            (t - 1 - m) / ((t - 2) * m) * far,
            lm,
            (t - m) / ((t - 2) * (m - 1)) * (far - lm),
            (t - 2) / (t - 2) * fm,
        ],
        rtol=1e-10,
    )
    assert got["jgls"].df == (10, t - m) and got["gls_lm"].distribution == "chi2"


def test_estimated_factor_means_keep_the_size_for_a_traded_factor_where_fixed_over_rejects() -> None:
    rejected = {"fixed": 0, "estimated": 0}
    for seed in range(300):
        f, r = _traded(1000 + seed)
        for kind in rejected:
            rejected[kind] += apt.premia_test(r, f, [0.005], method="gls_lm", factor_means=kind).pvalue < 0.05
    assert rejected["fixed"] / 300 > 0.12
    assert 0.02 < rejected["estimated"] / 300 < 0.09


def test_factor_means_leave_ar_unchanged_and_refuse_methods_without_a_correction() -> None:
    f, r = _traded(41)
    fixed = apt.premia_test(r, f, [0.005])
    assert apt.premia_test(r, f, [0.005], factor_means="estimated") == fixed
    for method in ("jfm", "clr"):
        with pytest.raises(ValueError, match="factor_means='estimated'"):
            apt.premia_test(r, f, [0.005], method=method, factor_means="estimated")
    with pytest.raises(ValueError, match="factor_means must be"):
        apt.premia_confidence_set(r, f, [0.0], factor_means="random")  # type: ignore[arg-type]
    grid = np.linspace(-0.02, 0.03, 51)
    assert apt.premia_confidence_set(r, f, grid, method="gls_lm", factor_means="estimated").size > 0


def test_factor_means_default_to_estimated_except_for_the_methods_without_a_correction() -> None:
    f, r = _traded(41)
    for method in ("grs_far", "gls_lm", "jgls", "fm_lm"):
        default = apt.premia_test(r, f, [0.005], method=method)
        assert default == apt.premia_test(r, f, [0.005], method=method, factor_means="estimated")
        fixed = apt.premia_test(r, f, [0.005], method=method, factor_means="fixed")
        # the error of the factor means lies along the betas, where JGLS does not look
        assert (default.statistic == pytest.approx(fixed.statistic, rel=1e-9)) == (method == "jgls")
    for method in ("jfm", "clr"):
        with pytest.warns(UserWarning, match="factor means"):
            default = apt.premia_test(r, f, [0.005], method=method)
        assert default == apt.premia_test(r, f, [0.005], method=method, factor_means="fixed")


def test_premia_test_writes_several_premia_as_one_vector_in_the_null() -> None:
    rng = np.random.default_rng(0)
    f = 0.04 * rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((240, 6))
    assert apt.premia_test(r, f, [0.005, 0.002]).null == "gamma_1 = (0.005, 0.002)"
    assert apt.premia_test(r, f[:, :1], [0.005]).null == "gamma_1 = 0.005"


@pytest.mark.parametrize("factor_means", ["fixed", "estimated"])
def test_premia_tests_with_fewer_return_differences_than_factors(factor_means) -> None:
    for seed in range(20):
        rng = np.random.default_rng(seed)
        f = rng.standard_normal((100, 3))
        r = f @ rng.normal(1, 0.5, (3, 3)) + rng.standard_normal((100, 3))
        res = apt.premia_test(r, f, [0.0] * 3, method="grs_far", factor_means=factor_means)
        assert res.df == (2, 95) and np.isfinite(res.statistic) and 0 <= res.pvalue <= 1
        for method in ("gls_lm", "fm_lm"):
            with pytest.raises(ValueError, match="at least as many assets as factors"):
                apt.premia_test(r, f, [0.0] * 3, method=method, factor_means=factor_means)


def test_iid_premia_tests_refuse_test_assets_that_the_factors_span() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((160, 2))
    r = f @ rng.normal(1, 0.5, (2, 8)) + 0.03 * rng.standard_normal((160, 8))
    with_factors = np.column_stack([r, f])
    assert np.isfinite(apt.premia_test(with_factors, f, [0.0, 0.0]).statistic)
    for method in ("grs_far", "gls_lm", "jgls", "fm_lm", "jfm"):
        with pytest.raises(ValueError, match="that the factors span"):
            apt.premia_test(with_factors, f, [0.0, 0.0], method=method, factor_means="fixed")
        # one factor among them is fine
        apt.premia_test(with_factors[:, :9], f, [0.0, 0.0], method=method, factor_means="fixed")


def test_equal_beta_test_takes_a_factor_among_the_test_assets() -> None:
    rng = np.random.default_rng(0)
    f = rng.standard_normal((120, 1))
    r = np.hstack([f, 1.1 * f + rng.standard_normal((120, 3))])  # the factor itself is test asset 0
    assert 0 < apt.beta_test(r, f, null="equal")[0].pvalue < 1
    r[:, 3] = r[:, 0] - 0.5 * f[:, 0]  # its difference from asset 0 is a multiple of the factor
    with pytest.raises(ValueError, match="differences of test_assets column '0 - 3' is constant or an exact"):
        apt.beta_test(r, f, null="equal")


def test_equal_beta_test_refuses_two_assets_that_differ_by_a_constant() -> None:
    f, r = _panel(0, 300, _betas(0, 5, 2))
    r[:, 3] = r[:, 0] + 0.01
    with pytest.raises(ValueError, match="columns 0 and 3 are the same, up to a constant"):
        apt.beta_test(r, f, null="equal")


def _grs_far_set(f: np.ndarray, r: np.ndarray, level: float = 0.95) -> np.ndarray:
    """The GRS-FAR confidence set from its quadratic inequality: T (m - b g)'S^-1 (m - b g) / (1 + g^2/q)
    is below the critical value, for the return differences' means m, betas b and residual covariance S."""
    d = r[:, :-1] - r[:, -1:]
    (t, n), fd, m = d.shape, f - f.mean(), d.mean(axis=0)
    q = float((fd**2).mean())
    b = ((d - m).T @ fd)[:, 0] / (t * q)
    u = d - m - fd * b
    s_inv = np.linalg.inv(u.T @ u / (t - 2))
    c = stats.f.isf(1 - level, n, t - 1 - n) * n * (t - 2) / (t - 1 - n) / t
    coefs = [b @ s_inv @ b - c / q, -2 * b @ s_inv @ m, m @ s_inv @ m - c]
    if coefs[1] ** 2 < 4 * coefs[0] * coefs[2]:
        return np.array([[-np.inf, np.inf]]) if coefs[0] < 0 else np.empty((0, 2))
    low, high = sorted(np.roots(coefs))
    return np.array([[low, high]] if coefs[0] > 0 else [[-np.inf, low], [high, np.inf]])


def test_premia_interval_solves_the_quadratic_of_grs_far_for_every_shape_of_set() -> None:
    shapes = set()
    for seed in range(30):
        rng = np.random.default_rng(seed)
        t, n, unit = int(rng.choice([60, 600, 5000])), int(rng.choice([2, 8])), 10.0 ** rng.uniform(-3, 2)
        f = unit * (rng.choice([0, 0.1, 1]) + rng.standard_normal((t, 1)))
        r = f @ (rng.choice([0, 0.05, 1]) * rng.standard_normal((1, n))) + unit * rng.standard_normal((t, n))
        r += unit * rng.choice([0, 0.2]) * rng.standard_normal(n)
        exact, got = (
            _grs_far_set(f, r),
            apt.premia_interval(r, f, method="grs_far", factor_means="fixed").intervals,
        )
        assert got.shape == exact.shape, seed
        np.testing.assert_allclose(got, exact, rtol=1e-7, atol=1e-9 * unit)
        shapes.add((len(exact), int(np.isinf(exact).sum())))
    assert shapes == {(0, 0), (1, 0), (1, 2), (2, 2)}  # empty, bounded, the line, outside an interval


@pytest.mark.parametrize(
    ("method", "options"),
    [
        ("ar", {}),
        ("ar", {"lags": 3, "intercept": False}),
        ("ar", {"lags": "auto"}),
        ("grs_far", {"factor_means": "estimated"}),
        ("gls_lm", {}),
        ("fm_lm", {"factor_means": "estimated"}),
        ("clr", {"factor_means": "fixed"}),
    ],
)
def test_premia_interval_holds_exactly_the_premia_that_are_not_rejected(method: str, options: dict) -> None:
    for seed, strength in [(0, 1.0), (1, 0.15), (2, 0.0)]:
        rng = np.random.default_rng(seed)
        f = 0.005 + 0.04 * rng.standard_normal((240, 1))
        r = f @ (1 + strength * rng.standard_normal((1, 6))) + 0.05 * rng.standard_normal((240, 6))
        sets = apt.premia_interval(r, f, method=method, confidence_level=0.9, **options).intervals
        points = np.concatenate([0.04 * np.tan(rng.uniform(-1.5, 1.5, 40)), rng.normal(0.005, 0.01, 20)])
        for x in points:
            p = apt.premia_test(r, f, [x], method=method, **options).pvalue
            inside = bool(((sets[:, 0] <= x) & (x <= sets[:, 1])).any())
            assert inside == (p >= 0.1) or abs(p - 0.1) < 1e-6, (seed, x, p)


def test_premia_interval_says_when_the_set_is_empty_or_unbounded() -> None:
    rng = np.random.default_rng(3)
    f = pd.DataFrame(0.005 + 0.04 * rng.standard_normal((240, 1)), columns=["Mkt"])
    noise = 0.02 * rng.standard_normal((240, 6))
    strong = f.to_numpy() @ rng.uniform(0.5, 1.5, (1, 6)) + noise
    res = apt.premia_interval(strong, f)
    assert res.name == "Mkt" and res.intervals.shape == (1, 2) and "unbounded" not in str(res)
    grid = np.linspace(-0.05, 0.05, 2001)
    cs = apt.premia_confidence_set(strong, f, grid)
    assert res.intervals[0, 0] <= cs.min() < res.intervals[0, 0] + 5e-5
    assert res.intervals[0, 1] - 5e-5 < cs.max() <= res.intervals[0, 1]
    weak = apt.premia_interval(noise, f)
    assert np.isinf(weak.intervals).any() and "too weak to identify" in str(weak) and "inf]" not in str(weak)
    empty = apt.premia_interval(strong + 0.05 * rng.standard_normal(6), f)
    assert empty.intervals.shape == (0, 2) and "empty" in str(empty)
    with pytest.raises(ValueError, match="one-factor models"):
        apt.premia_interval(strong, np.hstack([f, rng.standard_normal((240, 1))]))
    with pytest.raises(ValueError, match="method must be"):
        apt.premia_interval(strong, f, method="jgls")  # type: ignore[arg-type]


def test_equal_beta_and_premia_errors_name_the_test_assets_as_given() -> None:
    rng = np.random.default_rng(0)
    f = 0.04 * rng.standard_normal((120, 1))
    r = pd.DataFrame(
        f @ rng.uniform(0.5, 1.5, (1, 6)) + 0.02 * rng.standard_normal((120, 6)), columns=list("abcdef")
    )
    r["e"] = (r["c"] + r["d"]) / 2  # weights summing to one: the differences from 'a' are collinear
    with pytest.raises(ValueError, match="columns involved: 'a - c', 'a - d' and 'a - e'"):
        apt.beta_test(r, f, null="equal")
    with pytest.raises(ValueError, match=r"premia_test needs T > N \+ K; got T=4, K=1, N=3"):
        apt.premia_test(r.iloc[:4, :3], f[:4], [0.005], intercept=True)


def test_the_interval_gives_no_warning_when_the_factor_is_a_test_asset() -> None:
    for seed in range(40):  # its residual is exactly zero in some of these samples
        rng = np.random.default_rng(seed)
        f = np.round(0.005 + 0.04 * rng.standard_normal((60, 1)), 4)
        r = np.hstack([f, f * [0.8, 1.2] + 0.02 * rng.standard_normal((60, 2))])
        res = apt.premia_interval(r, f, intercept=False)
        for end in res.intervals[np.isfinite(res.intervals)]:
            assert apt.premia_test(r, f, [end], intercept=False).pvalue == pytest.approx(0.05, abs=1e-6)


def test_andrews_lags_with_almost_as_many_assets_as_periods_are_refused_not_negative() -> None:
    for seed in range(20):  # the statistic was up to 1e19 in size, and negative with p = 1 in some samples
        rng = np.random.default_rng(seed)
        r, f = 0.03 * rng.standard_normal((60, 40)), 0.04 * rng.standard_normal((60, 1))
        with pytest.raises(ValueError, match="lags='andrews'"):
            apt.rank_test(r, f, lags="andrews")


@pytest.mark.parametrize("means", ["fixed", "estimated"])
def test_premia_interval_finds_the_narrow_part_of_a_set_around_the_worst_premium(means: str) -> None:
    g = np.random.default_rng(0)
    f = g.normal(0.006, 0.045, (240, 1))
    beta = np.r_[1, 2, 3, g.normal(1, 0.3, 6)]  # an index fund, two leveraged ones and six portfolios
    r = f @ beta[None] + g.normal(size=(240, 9)) * np.r_[[0.004] * 3, np.full(6, 0.025)]
    sets = apt.premia_interval(r, f, method="gls_lm", factor_means=means).intervals
    assert len(sets) == 2 and sets[0][1] - sets[0][0] < 0.002
    for low, high in sets:
        for x, inside in ((low, True), (high, True), (low, False), (high, False)):
            step = (1 if (x == low) == inside else -1) * 1e-3 * (high - low)
            p = apt.premia_test(r, f, [x + step], method="gls_lm", factor_means=means).pvalue
            assert (p > 0.05) == inside


def test_the_lm_tests_run_with_as_many_assets_as_factors_after_the_intercept() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((120, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 3)) + 0.02 * rng.standard_normal((120, 3))
    for method in ("gls_lm", "fm_lm"):
        res = apt.premia_test(r, f, [0.004, 0.004], method=method)
        assert np.isfinite(res.statistic) and res.df[0] == 2


@pytest.mark.parametrize("lags", [0, 1, 6, "auto", "llsw"])
def test_the_anderson_rubin_curve_is_the_statistic_computed_from_the_periods(lags) -> None:
    from aptests.identification import _ar, _ar_curve

    rng = np.random.default_rng(3)
    f = 0.005 + 0.04 * rng.standard_normal((200, 1))
    e = 0.03 * rng.standard_normal((200, 5))
    for i in range(1, 200):
        e[i] += 0.5 * e[i - 1]
    r = f @ rng.uniform(0.2, 1.4, (1, 5)) + e
    r[:, 0] = f[:, 0]  # without residuals
    for differenced in (False, True):
        curve = _ar_curve(f, r, lags, differenced)
        for gamma in (-1e4, -0.3, -0.01, 0.0, 0.004, 0.02, 1.0, 1e4):
            expected = _ar(f, r, np.array([gamma]), lags, differenced)
            np.testing.assert_allclose(curve(gamma)[0], expected, rtol=1e-9)


def test_rank_test_bootstrap_draws_equal_those_of_the_resampled_data() -> None:
    from aptests import identification

    f, r = _panel(7, 150, _betas(7, 6, 2))
    r = r[:, :-1] - r[:, -1:]
    _, b_null, e = identification._kp(f, r, 0)
    signs = _bootstrap.sign_weights(150, 20, 0, np.random.default_rng(1))
    base = (f - f.mean(axis=0)) @ b_null.T
    each = [identification._kp(f, base + e * w[:, None], 0, closest=False)[0] for w in signs]
    np.testing.assert_allclose(identification._kp_draws(f, e, b_null, signs), each, rtol=1e-10)


def test_andrews_lags_take_one_asset_given_as_a_series_of_returns() -> None:
    f, r = _panel(0, 240, np.linspace(0.5, 1.5, 6)[:, None])
    for call in (apt.premia_interval, partial(apt.premia_confidence_set, grid=np.linspace(-0.1, 0.1, 21))):
        call(r[:, 0], f, lags="andrews", intercept=False)
