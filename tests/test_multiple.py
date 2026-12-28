from __future__ import annotations

import independent
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

import aptests as apt
from aptests import _bootstrap
from aptests._hac import _shrunk_partials, shared_inflation
from aptests._regression import masked_components, weighted_components

STATSMODELS = {"bonferroni": "bonferroni", "holm": "holm", "bh": "fdr_bh", "by": "fdr_by"}


@pytest.mark.parametrize("method", list(STATSMODELS))
def test_adjusted_pvalues_match_statsmodels(method: str) -> None:
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.uniform(size=40), rng.uniform(0, 0.01, 10), [0.03, 0.03, 1.0, 0.0]])
    expected = multipletests(p, method=STATSMODELS[method])[1]
    np.testing.assert_allclose(apt.adjust_pvalues(p, method=method), expected, rtol=1e-12, atol=1e-15)


def test_adjustment_keeps_the_input_shape_and_never_lowers_a_pvalue() -> None:
    p = np.random.default_rng(1).uniform(size=(3, 4))
    for method in STATSMODELS:
        adj = apt.adjust_pvalues(p, method=method)
        assert adj.shape == p.shape and np.all(adj >= p)


def test_holm_controls_familywise_error_and_bh_rejects_more_when_many_are_false() -> None:
    rng = np.random.default_rng(2)
    any_false, holm_n, bh_n = [], [], []
    for _ in range(400):
        z = rng.standard_normal(50)
        z[:25] += 3.0  # 25 real effects, 25 nulls
        p = 2 * (1 - stats.norm.cdf(np.abs(z)))
        holm, bh = apt.adjust_pvalues(p, method="holm") < 0.05, apt.adjust_pvalues(p, method="bh") < 0.05
        any_false.append(holm[25:].any())
        holm_n.append(holm.sum())
        bh_n.append(bh.sum())
    assert np.mean(any_false) <= 0.06
    assert np.mean(bh_n) > np.mean(holm_n)


def test_adjust_pvalues_input_validation() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        apt.adjust_pvalues([0.1, 1.2])
    with pytest.raises(ValueError, match="between 0 and 1"):
        apt.adjust_pvalues([])
    with pytest.raises(ValueError, match="unknown method"):
        apt.adjust_pvalues([0.1], method="sidak")  # type: ignore[arg-type]


def test_tests_frame_stacks_results_and_tuples_and_adjusts_their_pvalues() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((240, 6))
    grs, betas = apt.grs(r, f), apt.beta_test(r, f)
    frame = apt.tests_frame(grs, betas)
    assert list(frame["name"]) == [grs.name, betas[0].name, betas[1].name]
    assert list(frame["nobs"]) == [240] * 3 and "adjusted_pvalues" not in frame
    adjusted = apt.tests_frame(grs, betas, method="bh")["adjusted_pvalues"]
    np.testing.assert_array_equal(
        adjusted, apt.adjust_pvalues([grs.pvalue, *(b.pvalue for b in betas)], method="bh")
    )
    for bad in [(), (grs, 0.05), ([grs],)]:
        with pytest.raises(TypeError, match="takes TestResult objects"):
            apt.tests_frame(*bad)
    with pytest.raises(TypeError, match=r"separate arguments: tests_frame\(\*results\)"):
        apt.tests_frame([grs, betas[0]])


def test_text_that_is_not_a_number_is_a_type_error() -> None:
    with pytest.raises(TypeError, match="pvalues must be numbers"):
        apt.adjust_pvalues(["0.1", "x"])


def test_the_adjusted_p_values_stand_beside_the_p_values() -> None:
    x = np.random.default_rng(0).standard_normal((60, 2))
    frame = apt.tests_frame(apt.sharpe_test(x[:, 0], x[:, 1]), method="holm")
    assert list(frame.columns[2:4]) == ["pvalue", "adjusted_pvalues"]


@pytest.mark.parametrize("two_sided", [True, False])
@pytest.mark.parametrize("model", [True, False])
def test_romano_wolf_equals_a_version_with_a_regression_per_resample(two_sided: bool, model: bool) -> None:
    r, f = independent.panel(4, 120, 12, 3)
    alternative = "two-sided" if two_sided else "greater"
    got = apt.romano_wolf(r, f if model else None, alternative=alternative, lags=2, bootstrap=199, rng=3)
    rows = _bootstrap.Resamples(120, 199, 2, np.random.default_rng(3), (3 if model else 0) + 3)
    tstats, pvalues = independent.step_down(r, f if model else None, rows, two_sided)
    np.testing.assert_allclose(got.tstats, tstats, rtol=1e-9)
    np.testing.assert_allclose(got.pvalues, pvalues, rtol=1e-12)
    assert (got.pvalues >= got.single_pvalues).all()


def test_romano_wolf_finds_the_real_alpha_among_many_and_reports_it() -> None:
    rng = np.random.default_rng(8)
    f = 0.04 * rng.standard_normal((300, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 60)) + 0.02 * rng.standard_normal((300, 60))
    r[:, 7] += 0.008
    res = apt.romano_wolf(pd.DataFrame(r).add_prefix("s"), f, rng=0)
    assert res.rejected() == ["s7"]
    assert "s7" in str(res) and "and 40 smaller t-statistics" in str(res) and len(res.to_frame()) == 60
    assert res.alphas == pytest.approx(apt.alphas(r, f).alphas)
    assert res.tstats == pytest.approx(apt.alphas(r, f).tstats("ols"))
    only_low = r.copy()
    only_low[:, 7] -= 0.016
    assert apt.romano_wolf(only_low, f, alternative="greater", rng=0).rejected() == []


def test_romano_wolf_refuses_what_it_cannot_test() -> None:
    r, f = independent.panel(0, 60, 4, 1)
    with pytest.raises(ValueError, match="needs at least 99 draws"):
        apt.romano_wolf(r, f, bootstrap=0)
    with pytest.raises(ValueError, match="alternative must be"):
        apt.romano_wolf(r, f, alternative="less")
    with pytest.raises(ValueError, match="T >= K"):
        apt.romano_wolf(r[:3], f[:3])
    rare = np.zeros((60, 1))
    rare[3] = 1.0
    with pytest.raises(ValueError, match="resample of the periods left the data degenerate"):
        apt.romano_wolf(r, rare, rng=0)


@pytest.mark.parametrize("method", ["bonferroni", "holm", "bh", "by"])
def test_the_best_pvalues_with_n_tests_equal_those_of_the_full_family(method: str) -> None:
    p = np.concatenate([[1e-5, 0.0004, 0.002], np.ones(47)])  # the rest is as bad as can be
    np.testing.assert_allclose(
        apt.adjust_pvalues(p[:3], method=method, n_tests=50), apt.adjust_pvalues(p, method=method)[:3]
    )
    with pytest.raises(ValueError, match="at least the 3 p-values given"):
        apt.adjust_pvalues(p[:3], n_tests=2)


def test_tests_frame_labels_its_rows() -> None:
    r, f = independent.panel(0, 120, 4, 2)
    frame = apt.tests_frame(apt.grs(r, f[:, :1]), apt.grs(r, f), names=["one", "two"])
    assert list(frame.index) == ["one", "two"]
    with pytest.raises(ValueError, match="one label for each of the 1 tests"):
        apt.tests_frame(apt.grs(r, f), names=["one", "two"])


def test_romano_wolf_rejects_at_a_pvalue_of_exactly_the_level() -> None:
    res = apt.RomanoWolfResult(
        ["a", "b"], *np.array([[1.0, 1.0], [2.0, 2.0], [0.05, 0.051], [0.05, 0.05]]), "greater", 999
    )
    assert res.rejected() == ["a"] and res.rejected(0.9) == ["a", "b"]


def test_n_tests_can_be_the_number_of_pvalues_given() -> None:
    p = [0.01, 0.04]
    np.testing.assert_array_equal(apt.adjust_pvalues(p, n_tests=2), apt.adjust_pvalues(p))
    assert apt.adjust_pvalues([0.01], n_tests=1)[0] == 0.01


def _funds(seed: int = 0, t: int = 240, n: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Funds of which the first ten have skill and all load on a hidden, priced factor."""
    rng = np.random.default_rng(seed)
    f = 0.005 + 0.04 * rng.standard_normal((t, 3))
    hidden = 0.01 + 0.03 * rng.standard_normal((t, 1))
    r = f @ rng.uniform(0, 1, (3, n)) + 0.015 * rng.standard_normal((t, n))
    r[:, :10] += 0.007
    return r + hidden @ rng.normal(0, 0.5, (1, n)), f, hidden


@pytest.mark.parametrize("traded", [True, False])
@pytest.mark.parametrize("p", [0, 1, 3])
def test_giglio_liao_xiu_equals_weighted_regressions_fund_by_fund(p: int, traded: bool) -> None:
    for seed, t in ((0, 240), (1, 60)):
        r, f, _ = _funds(seed, t, 90)
        r[: t // 4] += 0.03 * np.random.default_rng(seed).standard_normal((t // 4, 90))  # turbulent months
        got = apt.giglio_liao_xiu(r, f, n_components=p, traded=traded)
        v, time = independent.hidden_factors(r, f, p) if p else (got.components, np.ones(t))
        alpha, tstat = independent.giglio_liao_xiu_weighted(r, f, v, time, traded)
        np.testing.assert_allclose(got.alphas, alpha, atol=1e-11)
        np.testing.assert_allclose(got.tstats, tstat, rtol=1e-7)
        np.testing.assert_allclose(np.abs(np.sum(v * got.components, axis=0)) / t, 1, rtol=1e-8)


def test_giglio_liao_xiu_is_the_papers_test_where_volatilities_are_equal_and_samples_long() -> None:
    r, f, _ = _funds(0, 240, 90)
    got = apt.giglio_liao_xiu(r, f, n_components=0)
    alpha, tstat, pvalues = independent.giglio_liao_xiu(r, f, 0, True)  # exactly, without hidden factors
    np.testing.assert_allclose(got.alphas, alpha, atol=1e-12)
    np.testing.assert_allclose(got.tstats, tstat, rtol=1e-8)
    np.testing.assert_allclose(got.pvalues, pvalues, rtol=1e-8)
    for traded in (True, False):
        r, f, _ = _funds(2, 3000, 300)
        got = apt.giglio_liao_xiu(r, f, traded=traded)
        alpha, tstat, _ = independent.giglio_liao_xiu(r, f, 1, traded)
        assert np.corrcoef(got.alphas, alpha)[0, 1] > 0.999 < np.corrcoef(got.tstats, tstat)[0, 1]


@pytest.mark.parametrize("traded", [True, False])
@pytest.mark.parametrize("p", [0, 1, 3])
def test_giglio_liao_xiu_without_the_corrections_is_the_test_the_paper_prints(p: int, traded: bool) -> None:
    for seed, t in ((0, 240), (1, 60)):
        r, f, _ = _funds(seed, t, 90)
        r *= np.random.default_rng(seed).uniform(0.3, 3, 90)  # the corrections would react to this
        got = apt.giglio_liao_xiu(r, f, n_components=p, traded=traded, small_sample=False)
        alpha, tstat, pvalues = independent.giglio_liao_xiu(r, f, p, traded, small_sample=False)
        np.testing.assert_allclose(got.alphas, alpha, atol=1e-11)
        np.testing.assert_allclose(got.tstats, tstat, rtol=1e-7)
        np.testing.assert_allclose(got.pvalues, pvalues, rtol=1e-6)
    with pytest.raises(ValueError, match="which has no lags"):
        apt.giglio_liao_xiu(r, f, lags=4, small_sample=False)
    r[3, 5] = np.nan
    with pytest.raises(ValueError, match="matrix completion"):
        apt.giglio_liao_xiu(r, f, unbalanced=True, small_sample=False)


def test_giglio_liao_xiu_finds_the_skilled_funds_that_a_hidden_factor_buries() -> None:
    r, f, hidden = _funds()
    skilled = {f"fund{i}" for i in range(10)}
    res = apt.giglio_liao_xiu(pd.DataFrame(r).add_prefix("fund"), pd.DataFrame(f))
    found = set(res.rejected())
    assert res.n_components == 1 and abs(np.corrcoef(res.components[:, 0], hidden[:, 0])[0, 1]) > 0.98
    assert len(found & skilled) >= 9 and len(found - skilled) <= 2
    ignoring = apt.giglio_liao_xiu(r, f, n_components=0)
    assert len(ignoring.rejected()) > 30 and ignoring.components.shape == (240, 0)
    assert "1 hidden factor, T = 240" in str(res) and "smaller t-statistics" in str(res)
    assert list(res.to_frame().columns) == ["alphas", "tstats", "single_pvalues", "pvalues"]
    assert len(res.rejected(0.5)) >= len(found)


def test_giglio_liao_xiu_without_hidden_factors_is_a_test_of_ordinary_alphas() -> None:
    r, f, hidden = _funds()
    both = np.column_stack([f, hidden])
    res = apt.giglio_liao_xiu(r, both)
    assert res.n_components == 0
    np.testing.assert_allclose(res.alphas, apt.alphas(r, both).alphas, atol=1e-14)


def test_giglio_liao_xiu_screens_out_very_negative_alphas() -> None:
    r, f, _ = _funds()
    r[:, 100:] -= 0.02
    res = apt.giglio_liao_xiu(r, f, n_components=1)
    assert res.n_tested <= 100 and np.all(res.pvalues[res.tstats < -5] == 1)


def test_giglio_liao_xiu_refuses_what_it_cannot_test() -> None:
    r, f, _ = _funds()
    with pytest.raises(ValueError, match="at least 20 test assets"):
        apt.giglio_liao_xiu(r[:, :19], f)
    with pytest.raises(ValueError, match="T=22"):
        apt.giglio_liao_xiu(r[:22], f[:22])
    with pytest.raises(ValueError, match="n_components must be at most 97"):
        apt.giglio_liao_xiu(r, f, n_components=98)
    with pytest.raises(TypeError, match="n_components"):
        apt.giglio_liao_xiu(r, f, n_components=1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NaN"):
        gaps = r.copy()
        gaps[:5, 0] = np.nan
        apt.giglio_liao_xiu(gaps, f)
    with pytest.raises(ValueError, match="collinear with a constant"):  # equal betas on a factor
        apt.giglio_liao_xiu(np.tile(f[:, :1], 30) + _same_residuals(), f[:, :1], traded=False, n_components=0)


def _same_residuals() -> np.ndarray:
    e = np.random.default_rng(1).standard_normal((240, 30))
    f = _funds()[1][:, :1]
    x = np.column_stack([np.ones(240), f])
    return 0.01 * (e - x @ np.linalg.lstsq(x, e, rcond=None)[0])


def test_giglio_liao_xiu_does_not_depend_on_the_units_or_the_order_of_funds_and_periods() -> None:
    r, f, _ = _funds()
    base = apt.giglio_liao_xiu(r, f)
    scaled = apt.giglio_liao_xiu(100 * r, 100 * f)
    np.testing.assert_allclose(scaled.alphas, 100 * base.alphas, rtol=1e-8)
    np.testing.assert_allclose(scaled.pvalues, base.pvalues, rtol=1e-8)
    rng = np.random.default_rng(4)
    funds, periods = rng.permutation(200), rng.permutation(240)
    mixed = apt.giglio_liao_xiu(r[periods][:, funds], f[periods][:, ::-1])
    np.testing.assert_allclose(mixed.tstats, base.tstats[funds], rtol=1e-8)
    np.testing.assert_allclose(mixed.pvalues, base.pvalues[funds], rtol=1e-8)


def test_giglio_liao_xiu_refuses_degenerate_funds_and_factors() -> None:
    r, f, _ = _funds()
    with pytest.raises(ValueError, match="column 3 is constant or an exact combination"):
        apt.giglio_liao_xiu(np.column_stack([r[:, :3], f[:, 0], r[:, 3:]]), f)
    with pytest.raises(ValueError, match="collinear"):
        apt.giglio_liao_xiu(r, np.column_stack([f, f[:, 0]]))
    copies = apt.giglio_liao_xiu(np.repeat(r[:, :10], 5, axis=1), f, n_components=1)
    np.testing.assert_allclose(copies.tstats[::5], copies.tstats[1::5], rtol=1e-8)
    with pytest.raises(ValueError, match=r"no residual variation|must be at most"):
        apt.giglio_liao_xiu(np.repeat(r[:, :10], 5, axis=1), f, n_components=10)


def _with_gaps(r: np.ndarray, seed: int = 0) -> np.ndarray:
    """A third of the funds opens late, a third closes early, and 5% of the other returns are missing."""
    rng = np.random.default_rng(seed)
    (t, n), out = r.shape, r.copy()
    out[rng.random(r.shape) < 0.05] = np.nan
    for i in range(n):
        if i % 3 == 1:
            out[: rng.integers(1, t // 2), i] = np.nan
        elif i % 3 == 2:
            out[-rng.integers(1, t // 2) :, i] = np.nan
    return out


@pytest.mark.parametrize("traded", [True, False])
@pytest.mark.parametrize("p", [0, 1, 2])
def test_giglio_liao_xiu_with_gaps_equals_weighted_regressions_fund_by_fund(p: int, traded: bool) -> None:
    r, f, _ = _funds(3, 120, 90)
    gaps = _with_gaps(r)
    got = apt.giglio_liao_xiu(gaps, f, n_components=p, traded=traded, unbalanced=True)
    x, w = np.column_stack([np.ones(120), f]), np.isfinite(gaps).astype(float)
    v, _, _, time = weighted_components(x, np.where(w > 0, gaps, 0.0), w, p)
    np.testing.assert_allclose(np.abs(np.sum(v * got.components, axis=0)) / 120, 1, rtol=1e-8)
    alpha, tstat = independent.giglio_liao_xiu_weighted(gaps, f, v, time[:, 0], traded)
    np.testing.assert_allclose(got.alphas, alpha, atol=1e-9)
    np.testing.assert_allclose(got.tstats, tstat, rtol=1e-6)
    np.testing.assert_allclose(v.T @ v / 120, np.eye(p), atol=1e-10)
    np.testing.assert_allclose(x.T @ v, 0, atol=1e-9)


@pytest.mark.parametrize("p", [1, 2])
def test_hidden_factors_with_gaps_are_a_fixed_point_period_by_period(p: int) -> None:
    r, f, _ = _funds(3, 120, 90)
    gaps, x = _with_gaps(r), np.column_stack([np.ones(120), f])
    w = np.isfinite(gaps).astype(float)
    time = np.random.default_rng(0).uniform(0.5, 1.5, (120, 1))
    v, slopes, e = masked_components(x, np.where(w > 0, gaps, 0.0), w, p, time)
    ridge, again = (e * e * time).sum() / w.sum(), np.empty((120, p))
    for s in range(120):  # estimated again from their own loadings they are the same
        here = w[s] > 0
        loads, rest = slopes[here, 4:], gaps[s, here] - slopes[here, :4] @ x[s]
        again[s] = np.linalg.solve(loads.T @ loads + ridge * np.eye(p), loads.T @ rest)
    again -= x @ np.linalg.lstsq(x, again, rcond=None)[0]
    again = v @ np.linalg.lstsq(v, again, rcond=None)[0] @ np.linalg.inv(v.T @ again / 120)
    np.testing.assert_allclose(again, v, atol=1e-5)


@pytest.mark.parametrize("volatility", ["of funds", "of months"])
def test_giglio_liao_xiu_keeps_its_rate_when_volatilities_differ(volatility: str) -> None:
    wrong = []
    for seed in range(30):  # a fifth of the funds load on a hidden factor of moderate size
        rng = np.random.default_rng(seed)
        f, hidden = 0.005 + 0.04 * rng.standard_normal((120, 3)), 0.006 + 0.02 * rng.standard_normal((120, 1))
        size = np.full((120, 300), 0.018)
        if volatility == "of funds":
            size = size * np.exp(rng.uniform(-1.7, 1.2, 300))
        else:
            size[:30] *= 3
        r = f @ rng.uniform(0, 1, (3, 300)) + size * rng.standard_normal((120, 300))
        r[:, :60] += hidden @ rng.normal(0.5, 0.3, (1, 60))
        skilled = np.arange(300) % 10 == 0  # also among those with the hidden factor
        r[:, skilled] += 0.01
        named = apt.giglio_liao_xiu(r, f, n_components=1).pvalues <= 0.05
        wrong.append(named[~skilled].sum() / max(1, named.sum()))
    assert np.mean(wrong) < 0.08


def test_giglio_liao_xiu_with_gaps_finds_the_skilled_funds() -> None:
    r, f, hidden = _funds()
    frame = pd.DataFrame(_with_gaps(r)).add_prefix("fund")
    res = apt.giglio_liao_xiu(frame, pd.DataFrame(f), unbalanced=True)
    found, skilled = set(res.rejected()), {f"fund{i}" for i in range(10)}
    assert res.n_components == 1 and abs(np.corrcoef(res.components[:, 0], hidden[:, 0])[0, 1]) > 0.98
    assert len(found & skilled) >= 8 and len(found - skilled) <= 2 and res.nobs == 240


@pytest.mark.parametrize("traded", [True, False])
def test_giglio_liao_xiu_with_one_gap_is_nearly_the_ordinary_test(traded: bool) -> None:
    r, f, _ = _funds()
    ordinary = apt.giglio_liao_xiu(r, f, traded=traded)
    complete = apt.giglio_liao_xiu(r, f, traded=traded, unbalanced=True)
    np.testing.assert_array_equal(complete.tstats, ordinary.tstats)
    r[5, 0] = np.nan
    near = apt.giglio_liao_xiu(r, f, traded=traded, unbalanced=True)
    np.testing.assert_allclose(near.tstats[1:], ordinary.tstats[1:], atol=2e-3)
    np.testing.assert_allclose(near.components, ordinary.components, atol=1e-2)


def test_giglio_liao_xiu_with_gaps_does_not_depend_on_units_or_order() -> None:
    r, f, _ = _funds()
    gaps, rng = _with_gaps(r), np.random.default_rng(4)
    base = apt.giglio_liao_xiu(gaps, f, unbalanced=True)
    scaled = apt.giglio_liao_xiu(100 * gaps, 100 * f, unbalanced=True)
    np.testing.assert_allclose(scaled.tstats, base.tstats, rtol=1e-5)
    funds = rng.permutation(200)
    mixed = apt.giglio_liao_xiu(gaps[:, funds], f[:, ::-1], unbalanced=True)
    np.testing.assert_allclose(mixed.tstats, base.tstats[funds], rtol=1e-5)


def test_giglio_liao_xiu_with_gaps_refuses_what_it_cannot_test() -> None:
    r, f, _ = _funds()
    base = _with_gaps(r)

    def refused(match: str, change: object = None, factors: np.ndarray = f, **options: object) -> None:
        gaps = base.copy()
        if callable(change):
            change(gaps)
        with pytest.raises(ValueError, match=match):
            apt.giglio_liao_xiu(gaps, factors, unbalanced=True, **options)  # type: ignore[arg-type]

    def put(rows: slice, columns: object, value: object) -> object:
        return lambda x: x.__setitem__((rows, columns), value)

    refused("1 of the 200 test assets have fewer than K [+] 20 = 23.*column 7", put(slice(0, 220), 7, np.nan))
    refused("period 4 .*returns for 7 test assets", put(slice(4, 5), slice(10, None), np.nan))
    refused("infinite", put(slice(0, 1), 0, np.inf))
    refused("column 2 is constant or an exact", put(slice(None), 2, 0.01))
    refused("column 0 is constant or an exact", put(slice(None), 0, f[:, 0]))
    refused("n_components must be at most", n_components=90)

    def generations(x: np.ndarray) -> None:  # five funds span the sample
        x[:] = r
        x[:120, 5:100] = np.nan
        x[120:, 100:] = np.nan

    refused(
        "test assets have 10 returns both up to period 1.. .counted from 0. and after it",
        generations,
        n_components=1,
    )

    def every_other(x: np.ndarray) -> None:
        x[:] = r
        x[1::2, 15:100], x[::2, 100:] = np.nan, np.nan

    refused("only 15 test assets have 10 pairs of returns 1 apart in time", every_other, lags=1)
    late = np.column_stack([f, np.r_[np.zeros(100), np.random.default_rng(0).standard_normal(140)]])
    refused(
        "collinear in the periods with a return of test_assets column", put(slice(100, None), 4, np.nan), late
    )
    with pytest.raises(ValueError, match="NaN"):
        apt.giglio_liao_xiu(base, f)


def _uneven_funds(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """100 funds with a strong hidden factor, a few with very little noise; 60% live for part of the time."""
    rng = np.random.default_rng(seed)
    f, hidden = 0.03 * rng.standard_normal((200, 3)), 0.06 * rng.standard_normal(200)
    r = f @ rng.normal(0.5, 0.4, (3, 100)) + rng.uniform(0.0005, 0.05, 100) * rng.standard_normal((200, 100))
    r += np.outer(hidden, rng.standard_normal(100))
    for i in range(60):
        life = rng.integers(24, 201)
        start = rng.integers(0, 201 - life)
        r[:start, i], r[start + life :, i] = np.nan, np.nan
    return r, f


def test_giglio_liao_xiu_with_gaps_counts_one_hidden_factor_when_some_funds_have_little_noise() -> None:
    for seed in range(12):
        r, f = _uneven_funds(seed)
        assert apt.giglio_liao_xiu(r, f, unbalanced=True).n_components == 1


def test_giglio_liao_xiu_with_too_many_hidden_factors_does_not_bend_one_to_a_short_history() -> None:
    for seed in range(10):  # 60 of 100 funds live for K + 20 = 24 of the 190 periods; nothing is hidden
        rng = np.random.default_rng(seed)
        f = 0.03 * rng.standard_normal((190, 4))
        r = f @ rng.normal(0.5, 0.4, (4, 100))
        r += rng.uniform(0.001, 0.05, 100) * rng.standard_normal((190, 100))
        for i in range(60):
            start = rng.integers(0, 167)
            r[:start, i], r[start + 24 :, i] = np.nan, np.nan
        assert np.abs(apt.giglio_liao_xiu(r, f, unbalanced=True, n_components=4).tstats).max() < 7


@pytest.mark.parametrize("lags", [1, 4])
def test_the_effect_of_autocorrelation_equals_a_quadratic_form_fund_by_fund(lags: int) -> None:
    rng = np.random.default_rng(2)
    h, rho = rng.standard_normal((90, 30)), np.where(np.arange(30) % 2, 0.6, -0.1)
    for i in range(1, 90):
        h[i] += rho * h[i - 1]
    for w in (np.ones(h.shape), np.isfinite(_with_gaps(h)).astype(float)):
        df = w.sum(axis=0) - 6
        got, expected = (f(h * w, w, lags, df) for f in (shared_inflation, independent.shared_inflation))
        np.testing.assert_allclose(got, expected, rtol=1e-8)


@pytest.mark.parametrize("unbalanced", [False, True])
def test_giglio_liao_xiu_with_lags_keeps_its_rate_when_returns_are_autocorrelated(unbalanced: bool) -> None:
    wrong = {0: [], 4: []}  # type: dict[int, list[float]]
    for seed in range(30):
        r, f, _ = _funds(seed)
        e = np.random.default_rng(1000 + seed).standard_normal(r.shape)
        for i in range(1, len(e)):
            e[i] = 0.5 * e[i - 1] + np.sqrt(0.75) * e[i]
        r = r + 0.03 * e
        r = _with_gaps(r) if unbalanced else r
        for lags, shares in wrong.items():
            named = apt.giglio_liao_xiu(r, f, lags=lags, unbalanced=unbalanced).pvalues <= 0.05
            shares.append(named[10:].sum() / max(1, named.sum()))
    assert np.mean(wrong[0]) > 0.3 and np.mean(wrong[4]) < 0.12


def test_the_variance_of_a_sum_stays_positive_when_autocorrelations_change_sign() -> None:
    rng = np.random.default_rng(0)
    h = rng.standard_normal((60, 40))
    slow = rng.random(40) < 0.7
    for i in range(1, 60):
        h[i] += np.where(slow, 0.9, -0.9) * h[i - 1]  # the common decay does not fit the others
    for lags in (1, 2, 3, 4):
        ratio, loss = shared_inflation(h, np.ones(h.shape), lags, 50)
        assert (ratio > 0).all() and (loss >= 1).all() and ratio[slow].min() > ratio[~slow].max()


def test_giglio_liao_xiu_with_lags_changes_little_without_autocorrelation() -> None:
    r, f, _ = _funds()
    plain, lagged = apt.giglio_liao_xiu(r, f), apt.giglio_liao_xiu(r, f, lags=4)
    np.testing.assert_array_equal(plain.alphas, lagged.alphas)
    assert np.abs(plain.tstats - lagged.tstats).max() < 0.5
    assert lagged.lags == 4 and "autocorrelation of 4 lags" in str(lagged) and "lags" not in str(plain)
    thirds = r.copy()
    thirds[np.arange(240) % 3 != 0, 0] = np.nan  # no two neighbouring months: the other funds' lags are used
    assert np.isfinite(apt.giglio_liao_xiu(thirds, f, lags=2, unbalanced=True).tstats).all()
    with pytest.raises(ValueError, match="lags must be between 0 and 60"):
        apt.giglio_liao_xiu(r, f, lags=61)
    with pytest.raises(TypeError, match="lags must be an integer"):
        apt.giglio_liao_xiu(r, f, lags="auto")  # type: ignore[arg-type]


def test_results_do_not_change_when_the_fast_svd_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    r, f, _ = _funds()
    calls = (
        lambda: apt.giglio_liao_xiu(r, f).tstats,
        lambda: apt.giglio_liao_xiu(_with_gaps(r), f, unbalanced=True).tstats,
        lambda: apt.giglio_xiu(r, f).tstats(),
    )
    before = [call() for call in calls]
    fast = np.linalg.svd

    def fails(a: np.ndarray, *args: object, **options: object) -> object:
        if options.get("full_matrices", True):
            return fast(a, *args, **options)
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", fails)
    for call, expected in zip(calls, before, strict=True):
        np.testing.assert_allclose(call(), expected, rtol=1e-6)


def test_romano_wolf_counts_ties_and_takes_any_integer_number_of_draws() -> None:
    r, f = independent.panel(0, 60, 4, 1)
    small, plain = (apt.romano_wolf(r, f, bootstrap=b, rng=0) for b in (np.int8(127), 127))
    np.testing.assert_array_equal(small.pvalues, plain.pvalues)
    assert small.pvalues.min() > 0
    x = 0.01 * np.random.default_rng(0).integers(-2, 3, (12, 2))  # many resamples give the same t
    scaled = [apt.romano_wolf(x * c, None, rng=0).pvalues for c in (1.0, 3.0, 0.7)]
    np.testing.assert_array_equal(scaled[0], scaled[1])
    np.testing.assert_array_equal(scaled[0], scaled[2])


def test_giglio_liao_xiu_refuses_two_generations_of_funds_in_a_short_sample() -> None:
    r, f, _ = _funds()
    r, f = r[:60].copy(), f[:60]
    r[:30, :100], r[30:, 100:] = np.nan, np.nan
    with pytest.raises(ValueError, match=r"only 0 test assets have \d+ returns both up to period"):
        apt.giglio_liao_xiu(r, f, n_components=1, unbalanced=True)


def test_funds_with_too_few_pairs_leave_the_autocorrelation_of_the_others_alone() -> None:
    r, known = np.zeros((2, 60)), np.full((2, 60), 100.0)
    r[0], r[1, :10], r[1, 10:20], known[1, 20:] = 1, -0.5, 0.5, 5
    few, alone = _shrunk_partials(r, known)[0], _shrunk_partials(r[:, :20], known[:, :20])[0]
    np.testing.assert_allclose(few[:, :20], alone, atol=1e-12)
    np.testing.assert_allclose(few[:, 20:], 0, atol=1e-12)


def test_giglio_liao_xiu_counts_the_pairs_of_every_distance_up_to_the_lag_together() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(80)
    f = rng.normal(0.005, 0.035, (80, 1))
    r = f @ rng.uniform(0.5, 1.2, (1, 60)) + rng.normal(0.003, 0.02, (80, 60))
    r[t % 2 == 1, :20] = np.nan  # pairs 2 apart but none 1 apart
    r[t % 2 == 0, 20:40] = np.nan
    r[t % 4 >= 2, 40:] = np.nan  # pairs 1 apart but none 2 apart
    with pytest.raises(ValueError, match="only 0 test assets have 10 pairs of returns each of 1 to 2 apart"):
        apt.giglio_liao_xiu(r, f, unbalanced=True, n_components=0, lags=2)
