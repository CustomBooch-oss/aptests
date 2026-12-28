from __future__ import annotations

import numpy as np
import pytest

import aptests as apt
from aptests import _bootstrap


def test_sign_weights_are_plus_or_minus_one_and_constant_within_blocks() -> None:
    w = _bootstrap.sign_weights(10, 50, 2, np.random.default_rng(0))
    assert w.shape == (50, 10)
    assert set(np.unique(w)) == {-1.0, 1.0}
    assert np.all(w[:, 0] == w[:, 2]) and np.all(w[:, 3] == w[:, 5]) and np.all(w[:, 6] == w[:, 8])


def test_block_indices_are_circular_runs_of_consecutive_periods() -> None:
    idx = np.array(list(_bootstrap.Resamples(10, 20, 3, np.random.default_rng(1), 1)))
    assert idx.shape == (20, 10)
    assert np.all((idx[:, 1:4] - idx[:, 0:3]) % 10 == 1)
    assert idx.min() >= 0 and idx.max() <= 9
    iid = _bootstrap.Resamples(10, 5, 0, np.random.default_rng(1), 1)
    np.testing.assert_array_equal(np.array(list(iid)), np.random.default_rng(1).integers(0, 10, (5, 10)))


@pytest.mark.parametrize(("t", "lags"), [(10, 0), (10, 1), (10, 4), (11, 1), (11, 2), (23, 3), (23, 6)])
def test_counts_say_how_often_each_period_is_in_a_resample(t: int, lags: int) -> None:
    rows = _bootstrap.Resamples(t, 40, lags, np.random.default_rng(1), 1)
    want = [np.bincount(ix, minlength=t) for ix in rows]
    for size in (0, 1, 7):
        np.testing.assert_array_equal(np.concatenate([c.copy() for c in rows.counts(size)]), want)


def test_a_draw_equal_to_the_statistic_counts_whatever_its_last_digit() -> None:
    stat = -1.1084222541037581
    for tie in (stat, np.nextafter(stat, -2), np.nextafter(stat, 0)):
        assert _bootstrap.pvalue(stat, np.array([tie, -2.0, 1.0])) == 0.75
    for zero in (0.0, 1e-18, -1e-18):  # a statistic of 0 has no size to measure rounding by: the draws do
        assert _bootstrap.pvalue(0.0, np.array([zero, -2.0, 1.0])) == 0.75


def test_resamples_drawn_in_parts_are_those_drawn_at_once() -> None:
    used, at_once = np.random.default_rng(7), np.random.default_rng(7)
    long = _bootstrap.Resamples(40_000, 60, 0, used, 5)
    drawn = at_once.integers(0, 40_000, (60, 40_000))
    for _ in range(2):  # the second pass repeats the draws of the first
        np.testing.assert_array_equal(list(long), drawn)
    assert used.random() == at_once.random()  # the generator of the caller has moved on by one pass
    assert sum(len(c) for c in long.counts()) == len(long) == 60
    np.testing.assert_allclose(long.means(np.arange(40_000.0)[:, None])[:, 0], drawn.mean(axis=1))
    signs = _bootstrap.sign_weights(40_000, 60, 0, np.random.default_rng(7))
    np.testing.assert_array_equal(signs, np.random.default_rng(7).choice([-1, 1], (60, 40_000)))


def test_block_lags_are_zero_for_noise_longer_for_persistent_series_and_the_longest_over_columns() -> None:
    rng = np.random.default_rng(3)
    noise = rng.standard_normal((500, 1))
    persistent = np.cumsum(rng.standard_normal((500, 1)), axis=0) * 0.1 + rng.standard_normal((500, 1))
    assert _bootstrap.block_lags(noise) == 0
    assert _bootstrap.block_lags(persistent) > 5
    both = np.hstack([noise, persistent])
    assert _bootstrap.block_lags(both) == _bootstrap.block_lags(persistent)
    assert _bootstrap.block_lags(np.hstack([np.ones((500, 1)), noise])) == 0  # a constant column is skipped
    assert (
        _bootstrap.block_lags(np.r_[1.0, -1.0, np.zeros(10)][:, None]) == 3
    )  # no long-run variance: the most


def test_auto_lags_change_only_automatic_lags_with_a_bootstrap() -> None:
    x = np.random.default_rng(4).standard_normal((100, 2))
    assert _bootstrap.auto_lags("auto", 0, x) == "auto"
    assert _bootstrap.auto_lags(3, 99, x) == 3
    assert _bootstrap.auto_lags("auto", 99, x) == _bootstrap.block_lags(x)


def test_pvalue_counts_the_observed_statistic() -> None:
    assert _bootstrap.pvalue(5.0, np.array([1.0, 2.0, 6.0])) == 0.5
    assert _bootstrap.pvalue(10.0, np.array([1.0, 2.0, 3.0])) == 0.25


def test_the_bootstraps_that_invert_a_resampled_covariance_refuse_resamples_with_too_few_periods() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((40, 2))
    r = f @ rng.uniform(0.3, 1.5, (2, 30)) + 0.02 * rng.standard_normal((40, 30))
    for run in (
        lambda: apt.fama_macbeth(r, f, weighting="gls", bootstrap=99, rng=1),
        lambda: apt.hj_distance(1 + r, f, bootstrap=99, rng=1),
    ):
        with pytest.raises(ValueError, match="too few periods for the bootstrap"):
            run()
    assert np.all(apt.fama_macbeth(r, f, bootstrap=99, rng=1).std_errors("bootstrap") > 0)
