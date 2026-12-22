from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

import aptests as apt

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
