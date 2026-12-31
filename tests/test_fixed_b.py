from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize, stats

import aptests as apt
from aptests import _fixed_b, report
from aptests._results import fixed_b_test


def _economy(seed: int, t: int = 240, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = 0.006 + 0.045 * rng.standard_normal((t, 1))
    return f @ rng.uniform(0.5, 1.5, (1, n)) + 0.02 * rng.standard_normal((t, n)), f


# Kiefer and Vogelsang (2005), Table I (CAE working paper 05-08): 90%, 95%, 97.5% and 99% quantiles of t with
# the Bartlett kernel, from 50,000 simulated samples; those at b = 1 are exact.
KIEFER_VOGELSANG = {
    0.02: (1.323, 1.690, 2.018, 2.377),
    0.1: (1.414, 1.861, 2.235, 2.709),
    0.2: (1.563, 2.081, 2.553, 3.140),
    0.3: (1.709, 2.324, 2.878, 3.580),
    0.5: (2.022, 2.781, 3.514, 4.480),
    0.7: (2.325, 3.198, 4.054, 5.190),
    0.9: (2.618, 3.616, 4.568, 5.782),
    1.0: (2.740, 3.764, 4.771, 6.090),
}


@pytest.mark.parametrize("b", KIEFER_VOGELSANG)
def test_critical_values_match_the_table_of_kiefer_and_vogelsang(b: float) -> None:
    ours = [_fixed_b.t_critical(level, round(b * 1000) - 1, 1000) for level in (0.8, 0.9, 0.95, 0.98)]
    np.testing.assert_allclose(ours, KIEFER_VOGELSANG[b], rtol=0.003 if b == 1 else 0.016)


def test_with_few_lags_in_a_long_sample_the_p_values_are_nearly_the_normal_ones() -> None:
    assert _fixed_b.t_critical(0.95, 0, 5000) == pytest.approx(1.96, abs=0.01)
    assert _fixed_b.sf(3.84, 1, 0, 5000) == pytest.approx(0.05, abs=0.003)
    assert _fixed_b.sf(11.07, 5, 0, 5000) == pytest.approx(0.05, abs=0.004)


def test_p_values_rise_with_the_lags_and_fall_with_the_statistic() -> None:
    by_lags = [_fixed_b.sf(6.0, 2, lags, 240) for lags in (0, 12, 60, 239)]
    assert by_lags == sorted(by_lags) and by_lags[0] < 0.06 and by_lags[-1] > 0.3
    by_stat = [_fixed_b.sf(w, 3, 24, 240) for w in (0.0, 5.0, 20.0, 200.0)]
    assert by_stat == sorted(by_stat, reverse=True) and by_stat[0] == pytest.approx(1.0)


def test_fixed_b_keeps_the_size_of_t_tests_with_many_lags() -> None:
    normal, fixed = [], []
    for seed in range(150):
        r, f = _economy(seed)
        res = apt.alphas(r, f, lags=120)
        normal.append(np.mean(res.pvalues("robust") < 0.05))
        fixed.append(np.mean(res.pvalues("robust", fixed_b=True) < 0.05))
    assert np.mean(normal) > 0.15
    assert 0.02 < np.mean(fixed) < 0.085


def test_intervals_and_p_values_agree() -> None:
    r, f = _economy(1)
    res = apt.alphas(r, f, lags=30)
    lo, hi = res.conf_int("robust", confidence_level=0.9, fixed_b=True).T
    se = res.std_errors("robust")
    crit = (hi - lo) / (2 * se)
    np.testing.assert_allclose(crit, crit[0])
    assert crit[0] > stats.norm.ppf(0.95)
    # an estimate on the interval's edge has the fixed-b p-value 0.1
    assert _fixed_b.sf(float(crit[0]) ** 2, 1, 30, 240, f.shape[1]) == pytest.approx(0.1, abs=1e-6)


def test_every_test_with_fixed_b_has_the_fixed_b_p_value_of_its_statistic() -> None:
    r, f = _economy(2, n=6)
    g = 0.005 + 0.04 * np.random.default_rng(3).standard_normal((240, 1))
    calls = [
        lambda **kw: apt.grs(r, f, robust=True, lags=12, **kw),
        lambda **kw: apt.huberman_kandel(f, r[:, :2], robust=True, lags="auto", **kw),
        lambda **kw: apt.beta_test(r, f, robust=True, lags=6, bootstrap=0, **kw),
        lambda **kw: apt.premia_test(r, f, [0.006], lags=6, **kw),
        lambda **kw: apt.csrt(r, f, robust=True, lags=6, **kw),
        lambda **kw: apt.sdf_gmm(r, f, lags=6, **kw).test,
        lambda **kw: apt.sharpe_test(r[:, 0], r[:, 1], lags=12, **kw),
        lambda **kw: apt.traded_premia_test(r, f, lags=6, **kw),
        lambda **kw: apt.rsquared_test(r, np.hstack([f, g]), f, lags=6, **kw),
        lambda **kw: apt.sharpe_model_test(np.hstack([f, g]), f, lags=6, **kw),
        lambda **kw: apt.sharpe_model_test(np.hstack([f, g]), np.hstack([f[::-1], g]), lags=6, **kw),
        lambda **kw: apt.hj_distance_test(1 + r, np.hstack([f, g]), f, lags=6, **kw),
        lambda **kw: apt.hj_distance_test(1 + r, g, f, lags=6, **kw),
    ]
    factors = {
        0: f.shape[1],
        1: 2,
        2: f.shape[1],
        4: f.shape[1],
        5: f.shape[1],
    }  # tests of a regression's residuals
    for i, call in enumerate(calls):
        plain, fixed, default = call(fixed_b=False), call(fixed_b=True), call()
        assert default == (plain if call is calls[2] else fixed)  # beta_test: here without the bootstrap
        plain, fixed = (plain, fixed) if isinstance(plain, tuple) else ((plain,), (fixed,))
        for a, b in zip(plain, fixed, strict=True):
            assert a.distribution in ("chi2", "normal") and b.distribution == "fixed-b"
            assert b.statistic == a.statistic and b.lags == a.lags and b.nobs == a.nobs
            assert b == fixed_b_test(a, a.lags, a.nobs, factors.get(i, 0))
            assert b.df == (a.df[0] if a.df else 1.0, (a.lags + 1) / a.nobs)
            assert b.pvalue >= a.pvalue


def test_result_methods_use_the_lags_and_periods_of_the_result() -> None:
    r, f = _economy(4)
    fm = apt.fama_macbeth(r, f, lags="auto")
    lag = fm.lags
    assert isinstance(lag, int)
    t = fm.tstats("robust")
    expected = [_fixed_b.sf(x * x, 1, lag, 240) for x in t]
    np.testing.assert_allclose(fm.pvalues("robust", fixed_b=True), expected)
    assert fm.wald_test("robust", fixed_b=True) == fixed_b_test(fm.wald_test("robust"), lag, 240)
    sr = apt.sharpe_ratio(r, lags="auto")
    ci = sr.conf_int(fixed_b=True)
    for i in range(r.shape[1]):
        c = _fixed_b.t_critical(0.95, int(sr.lags[i]), int(sr.nobs[i]))
        np.testing.assert_allclose(ci[i], sr.sharpe_ratios[i] + np.array([-c, c]) * sr.std_errors()[i])


def test_fixed_b_is_refused_where_it_does_not_apply() -> None:
    r, f = _economy(5)
    with pytest.raises(ValueError, match="only with robust=True"):
        apt.grs(r, f, fixed_b=True)
    with pytest.raises(ValueError, match="only with robust=True"):
        apt.beta_test(r, f, fixed_b=True)
    with pytest.raises(ValueError, match="choose one"):
        apt.beta_test(r, f, robust=True, fixed_b=True, bootstrap=99, rng=1)
    with pytest.raises(ValueError, match="method='ar'"):
        apt.premia_test(r, f, [0.006], method="gls_lm", fixed_b=True)
    with pytest.raises(ValueError, match="andrews"):
        apt.grs(r, f, robust=True, lags="andrews", fixed_b=True)
    with pytest.raises(ValueError, match="andrews"):
        apt.alphas(r, f, lags="andrews").pvalues("robust", fixed_b=True)
    fm = apt.fama_macbeth(r, f, lags=4)
    for kind in ("fama_macbeth", "shanken"):
        with pytest.raises(ValueError, match="Newey-West covariance alone"):
            fm.pvalues(kind, fixed_b=True)
    with pytest.raises(ValueError, match="Newey-West covariance alone"):
        apt.alphas(r, f).conf_int("ols", fixed_b=True)
    rng = np.random.default_rng(6)
    big = f @ rng.uniform(0.5, 1.5, (1, 40)) + 0.02 * rng.standard_normal((240, 40))
    with pytest.raises(ValueError, match="FourSplitResult's 'robust' is not one"):
        apt.four_split(big, f).pvalues(fixed_b=True)
    with pytest.raises(TypeError, match="fixed_b must be True or False"):
        apt.grs(r, f, robust=True, fixed_b="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="fixed_b must be True or False"):
        fm.pvalues("robust", fixed_b="no")  # type: ignore[arg-type]


def test_an_unbalanced_panel_takes_fixed_b_on_its_fama_macbeth_errors() -> None:
    r, f = _economy(7, n=8)
    r[:100, :4] = np.nan
    res = apt.fama_macbeth(r, f, unbalanced=True, lags=6)
    expected = [_fixed_b.sf(x * x, 1, 6, res.nobs) for x in res.tstats()]
    np.testing.assert_allclose(res.pvalues(fixed_b=True), expected)


def test_automatic_lags_are_one_number_per_test_so_fixed_b_uses_the_lag_behind_the_statistic() -> None:
    rng = np.random.default_rng(1)
    f = 0.005 + 0.04 * rng.standard_normal((240, 2))
    e = 0.02 * rng.standard_normal((240, 12))
    for i in range(1, 240):
        e[i] += 0.5 * e[i - 1]
    r = f @ rng.uniform(0.5, 1.5, (2, 12)) + e
    for fn, data, options in [
        (apt.fama_macbeth, r, {}),
        (apt.sdf_gmm, r, {}),
        (apt.hj_distance, 1 + r, {"rng": 0}),
        (apt.hj_distance, 1 + r, {"bootstrap": 0}),
    ]:
        auto = fn(data, f, lags="auto", **options)
        assert isinstance(auto.lags, int) and auto == fn(data, f, lags=auto.lags, **options), fn.__name__
    for fn, data in [(apt.rsquared_test, r), (apt.hj_distance_test, 1 + r)]:
        auto = fn(data, f[:, :1], f, lags="auto", fixed_b=True)
        assert auto == fn(data, f[:, :1], f, lags=auto.lags, fixed_b=True), fn.__name__
    traded = apt.traded_premia_test(r, f, lags="auto", fixed_b=True)
    assert traded == apt.traded_premia_test(r, f, lags=traded[0].lags, fixed_b=True)


def test_fixed_b_is_refused_if_a_test_ever_chose_two_automatic_lags() -> None:
    from aptests._inputs import paired
    from aptests._results import TestResult
    from aptests._sample import record_lag, with_sample

    @with_sample
    def two_lags(x: np.ndarray, *, lags: str = "auto", fixed_b: bool = False) -> TestResult:
        paired(x, x, "x", "x", False)
        record_lag(2), record_lag(5)
        return TestResult("t", 1.0, 0.3, "chi2", (1,), "null")

    assert two_lags(np.array([0.01, -0.02, 0.03, 0.0, 0.01, -0.01]), lags="auto").lags == 5  # the largest
    with pytest.raises(ValueError, match=r"needs one bandwidth.*\(2, 5\)"):
        two_lags(np.array([0.01, -0.02, 0.03, 0.0, 0.01, -0.01]), lags="auto", fixed_b=True)


@pytest.mark.parametrize(("t", "p"), [(150, 5), (300, 25), (300, 100), (300, 298), (5000, 100)])
def test_without_lags_the_p_values_are_those_of_hotellings_exact_f_test(t: int, p: int) -> None:
    for level in (0.2, 0.05, 0.01):  # W = T p / (T - p) F(p, T - p) for a mean of normal data
        w = stats.f.isf(level, p, t - p) * p * t / (t - p)
        assert _fixed_b.sf(w, p, 0, t) == pytest.approx(level, rel=1e-9)
    if p <= 100:  # and the draws, which the tests with lags use, agree
        q = _fixed_b._q(p, t, 1.0)
        w = stats.f.isf(0.05, p, t - p) * p * t / (t - p)
        assert np.mean(stats.chi2.sf(w * q, p)) == pytest.approx(0.05, abs=0.002)


@pytest.mark.parametrize(("t", "p", "lags"), [(1500, 25, 2), (1500, 60, 5), (1500, 25, 40), (1200, 5, 20)])
def test_long_samples_have_the_p_values_of_the_exact_distribution(t: int, p: int, lags: int) -> None:
    j = np.arange(t)  # every eigenvalue of the T x T matrix, drawn one by one
    k = np.maximum(0.0, 1.0 - np.abs(j[:, None] - j) / (lags + 1))
    k = k - k.mean(axis=0) - k.mean(axis=1)[:, None] + k.mean()
    lam = np.clip(np.linalg.eigvalsh(k / t), 0.0, None)
    rng = np.random.default_rng(0)
    q = []
    for _ in range(1000):
        x = np.sqrt(lam)[:, None] * rng.standard_normal((t, p))
        q.append(1 / np.linalg.inv(x.T @ x)[0, 0])
    w = optimize.brentq(lambda w: np.mean(stats.chi2.sf(w * np.array(q), p)) - 0.05, 1e-3, 1e6)
    assert _fixed_b.sf(w, p, lags, t) == pytest.approx(0.05, abs=0.006)  # 3 standard errors


@pytest.mark.parametrize(("t", "p", "lags"), [(1100, 300, 5), (1250, 200, 5)])
def test_hundreds_of_restrictions_on_daily_data_are_near_the_exact_distribution(t, p, lags) -> None:
    # grouped eigenvalues gave a p-value of 0.09 at the second and an error at the first
    lam = _fixed_b._eigenvalues(t, float(lags + 1))
    rng = np.random.default_rng(0)
    q = []
    for _ in range(150):
        x = np.sqrt(lam)[:, None] * rng.standard_normal((len(lam), p))
        q.append(1 / np.linalg.inv(x.T @ x)[0, 0])
    w = optimize.brentq(lambda w: np.mean(stats.chi2.sf(w * np.array(q), p)) - 0.05, 1e-3, 1e6)
    assert _fixed_b.sf(w, p, lags, t) == pytest.approx(0.05, abs=0.02)


@pytest.mark.parametrize("lags", [0, 3, 20])
@pytest.mark.parametrize("nobs", [12, 60, 240])
def test_the_critical_value_is_where_the_p_value_is_one_minus_the_level(lags: int, nobs: int) -> None:
    from aptests._fixed_b import sf, t_critical

    if lags < nobs:
        assert sf(t_critical(0.9, lags, nobs) ** 2, 1, lags, nobs) == pytest.approx(0.1, abs=1e-8)


def test_long_samples_with_few_lags_agree_with_every_eigenvalue_drawn() -> None:
    from aptests._fixed_b import _eigenvalues, sf

    for p, lags in ((1, 10), (4, 10), (4, 30)):  # 2,000 periods: groups of eigenvalues are Wishart draws
        lam = _eigenvalues(2000, float(lags + 1))
        rng = np.random.default_rng(1)
        q = np.empty(1500)
        for i in range(len(q)):
            x = np.sqrt(lam)[:, None] * rng.standard_normal((len(lam), p))
            q[i] = 1 / np.linalg.inv(x.T @ x)[0, 0]
        w = stats.chi2.isf(0.05, p)
        assert sf(w, p, lags, 2000) == pytest.approx(np.mean(stats.chi2.sf(w * q, p)), abs=0.002)


def test_eigenvalues_of_a_narrow_bandwidth_come_largest_first_as_the_first_are_drawn_one_by_one() -> None:
    lam = _fixed_b._eigenvalues(3000, 5.0)
    assert len(lam) == 2999 and (np.diff(lam) <= 0).all() and lam[0] > 100 * lam[-1]


def test_an_automatic_lag_of_zero_from_a_noisy_pilot_counts_as_a_choice() -> None:
    from aptests._hac import nw_lag
    from aptests._inputs import paired
    from aptests._results import TestResult
    from aptests._sample import record_lag, with_sample

    @with_sample
    def two_lags(x: np.ndarray, *, lags: str = "auto", fixed_b: bool = False) -> TestResult:
        paired(x, x, "x", "x", False)
        nw_lag(np.array([1.0, -0.6]), 50), record_lag(6)
        return TestResult("t", 1.0, 0.3, "chi2", (1,), "null")

    with pytest.raises(ValueError, match=r"needs one bandwidth.*\(0, 6\)"):
        two_lags(np.array([0.01, -0.02, 0.03, 0.0, 0.01, -0.01]), lags="auto", fixed_b=True)


def test_many_restrictions_in_a_long_sample_use_the_exact_eigenvalues() -> None:
    t, lags = 1008, 17
    lag = np.abs(np.arange(t)[:, None] - np.arange(t))
    centre = np.eye(t) - 1 / t
    exact = np.linalg.eigvalsh(centre @ np.maximum(1 - lag / (lags + 1), 0) @ centre / t)[::-1]
    found = _fixed_b._eigenvalues(t, lags + 1, 500)
    np.testing.assert_allclose(found, exact, atol=1e-12)
    assert (found > 1e-9).sum() == t - 1  # the Fourier transform has zeros, which made p-values 1
    few = _fixed_b._eigenvalues(t, lags + 1, 25)
    assert (few > 1e-9).sum() < t - 1  # unchanged: the transform, which is accurate there


@pytest.mark.parametrize("k", [1, 6])
def test_without_lags_an_alpha_has_students_distribution_with_the_degrees_of_freedom_of_the_residuals(
    k,
) -> None:
    rng = np.random.default_rng(k)
    f = 0.005 + 0.04 * rng.standard_normal((60, k))
    r = f @ rng.uniform(0.5, 1.5, (k, 3)) + 0.02 * rng.standard_normal((60, 3))
    res = apt.alphas(r, f)
    df = 60 - k - 1
    t = np.sqrt(df / 60) * res.tstats("robust")
    np.testing.assert_allclose(res.pvalues("robust", fixed_b=True), 2 * stats.t.sf(np.abs(t), df))
    half = np.diff(res.conf_int("robust", fixed_b=True))[:, 0] / 2
    np.testing.assert_allclose(half, stats.t.ppf(0.975, df) * np.sqrt(60 / df) * res.std_errors("robust"))


def test_a_simulated_p_value_is_not_given_beyond_what_the_draws_reach() -> None:
    r, f = _economy(0)
    options = {"robust": True, "fixed_b": True}
    simulated, exact = (apt.beta_test(r, f, lags=lags, **options)[0] for lags in (3, 0))
    assert simulated.pvalue == 1e-10 and "p < 1e-10 " in str(simulated)
    assert report.pvalue(simulated.pvalue) == "<1e-10"
    assert 0 < exact.pvalue < 1e-20 and f"p = {exact.pvalue:.3g} " in str(exact)
    res = apt.alphas(r + 0.1, f, lags=3)
    assert (res.pvalues("robust", fixed_b=True) == 1e-10).all()


@pytest.mark.parametrize("null", ["zero", "equal"])
def test_without_lags_the_beta_test_has_hotellings_distribution_for_the_residuals(null: str) -> None:
    r, f = _economy(5, n=4)
    x = np.hstack([f, 0.04 * np.random.default_rng(6).standard_normal((240, 4))])
    res = apt.beta_test(r, x, null=null, robust=True, fixed_b=True)[-1]
    p, df = int(res.df[0]), 240 - x.shape[1] - 1
    f_statistic = res.statistic * (df - p + 1) / (240 * p)
    assert p == (4 if null == "zero" else 3)
    assert res.pvalue == pytest.approx(stats.f.sf(f_statistic, p, df - p + 1), rel=1e-12)
