from __future__ import annotations

import independent
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

import aptests as apt
from aptests import _bootstrap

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
    rows = _bootstrap.block_indices(120, 199, 2, np.random.default_rng(3), (3 if model else 0) + 3)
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
