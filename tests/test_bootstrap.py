from __future__ import annotations

import numpy as np
import pytest

import aptests as apt
from aptests import _bootstrap


def test_sign_weights_are_plus_or_minus_one_and_constant_within_blocks() -> None:
    w = _bootstrap.sign_weights(10, 50, 2, np.random.default_rng(0))
    assert w.shape == (50, 10)
    assert set(np.unique(w)) == {-1.0, 1.0}
    assert np.all(w[:, 0] == w[:, 2]) and np.all(w[:, 3] == w[:, 5]) and np.all(w[:, 9] == w[:, 9])


def test_block_indices_are_circular_runs_of_consecutive_periods() -> None:
    idx = _bootstrap.block_indices(10, 20, 3, np.random.default_rng(1), 1)
    assert idx.shape == (20, 10)
    assert np.all((idx[:, 1:4] - idx[:, 0:3]) % 10 == 1)
    assert idx.min() >= 0 and idx.max() <= 9
    iid = _bootstrap.block_indices(10, 5, 0, np.random.default_rng(1), 1)
    assert iid.shape == (5, 10)


def test_pvalue_counts_the_observed_statistic() -> None:
    assert _bootstrap.pvalue(5.0, np.array([1.0, 2.0, 6.0])) == 0.5
    assert _bootstrap.pvalue(10.0, np.array([1.0, 2.0, 3.0])) == 0.25


def test_the_bootstraps_that_invert_a_resampled_covariance_refuse_resamples_with_too_few_periods() -> None:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((40, 2))
    r = f @ rng.uniform(0.3, 1.5, (2, 30)) + 0.02 * rng.standard_normal((40, 30))
    for run in (
        lambda: apt.fama_macbeth(r, f, weighting="gls", bootstrap=50, rng=1),
        lambda: apt.hj_distance(1 + r, f, bootstrap=50, rng=1),
    ):
        with pytest.raises(ValueError, match="too few periods for the bootstrap"):
            run()
    assert np.all(apt.fama_macbeth(r, f, bootstrap=50, rng=1).std_errors("bootstrap") > 0)
