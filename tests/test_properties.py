"""What must hold for any data, tried by Hypothesis on data it makes up; a failure is cut down to the smallest
example. The same examples every time; APTESTS_RANDOM_CALLS (the weekly workflow) tries that many new ones."""

from __future__ import annotations

import os
import pathlib
import tempfile
from typing import Any

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy import stats

import aptests as apt
from aptests import _bootstrap, _hac

CALLS = os.environ.get("APTESTS_RANDOM_CALLS")
anything = settings(
    max_examples=int(CALLS or 25),
    derandomize=CALLS is None,
    database=None,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
# whole numbers of basis points, as in published files: ties, repeated values and zeros are common
RETURN = st.integers(-3000, 3000).map(lambda x: x / 10_000)
PVALUE = st.one_of(st.floats(0, 1), st.sampled_from([0.0, 0.01, 0.05, 1.0]))


@st.composite
def panels(draw: Any) -> tuple[np.ndarray, np.ndarray]:
    """Test assets and factors that a regression can use."""
    n, k = draw(st.integers(1, 5)), draw(st.integers(1, 3))
    t = draw(st.integers(n + k + 3, 40))
    x = draw(arrays(float, (t, n + k), elements=RETURN))
    s = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    assume(s[-1] > 1e-3 * s[0])
    return x[:, k:], x[:, :k]


@anything
@given(panels(), st.data())
def test_grs_is_the_same_for_any_portfolios_of_the_same_assets_and_factors(xy: Any, data: Any) -> None:
    r, f = xy
    n, k = r.shape[1], f.shape[1]
    weights = arrays(float, (n, n), elements=st.integers(-3, 3).map(float))
    a = np.eye(n) + np.triu(data.draw(weights), 1)  # triangular with ones: always invertible
    b = np.eye(k) + np.tril(np.ones((k, k)), -1)
    one, other = apt.grs(r, f), apt.grs(r @ a, f @ b)
    np.testing.assert_allclose(other.statistic, one.statistic, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(other.pvalue, one.pvalue, rtol=1e-6, atol=1e-9)


@anything
@given(panels(), st.sampled_from([0.01, 2.0, 100.0]), st.integers(0, 3))
def test_units_do_not_change_a_test(xy: Any, unit: float, lags: int) -> None:
    r, f = xy
    for robust in (False, True):
        try:
            one = apt.grs(r, f, robust=robust, lags=lags if robust else 0)
        except ValueError:
            continue
        other = apt.grs(unit * r, unit * f, robust=robust, lags=lags if robust else 0)
        np.testing.assert_allclose(other.statistic, one.statistic, rtol=1e-6, atol=1e-9)


@anything
@given(panels(), st.integers(0, 3))
def test_the_sharpe_test_changes_sign_when_the_series_trade_places(xy: Any, lags: int) -> None:
    x = np.hstack(xy)
    one, other = (apt.sharpe_test(x[:, [i]], x[:, [1 - i]], lags=lags) for i in (0, 1))
    np.testing.assert_allclose(other.statistic, -one.statistic, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(other.pvalue, one.pvalue, rtol=1e-9, atol=1e-12)


@anything
@given(panels(), st.sampled_from([0, 1, 2, 5, "auto", "llsw", "andrews"]))
def test_a_long_run_covariance_has_no_negative_variance_and_follows_portfolios(xy: Any, lags: Any) -> None:
    h = np.hstack(xy)
    assume(lags != "andrews" or len(h) > 2 * h.shape[1] + 1)  # it refuses fewer periods
    h = h - h.mean(axis=0)
    s = _hac.long_run(h, lags)
    assert np.linalg.eigvalsh(s)[0] >= -1e-12 * np.trace(s)
    if isinstance(lags, int):  # the automatic choices depend on the columns
        a = np.arange(h.shape[1] * 2.0).reshape(-1, 2)
        np.testing.assert_allclose(_hac.long_run(h @ a, lags), a.T @ s @ a, atol=1e-12)


@anything
@given(st.integers(2, 60), st.integers(0, 29), st.integers(1, 9), st.integers(0, 50), st.integers(0, 2**32))
def test_the_counts_of_a_resample_are_those_of_its_periods(
    t: int, lags: int, draws: int, size: int, seed: int
) -> None:
    assume(lags == 0 or 2 * (lags + 1) <= t)
    rows = _bootstrap.Resamples(t, draws, lags, np.random.default_rng(seed), 1)
    counts = np.concatenate([c.copy() for c in rows.counts(size)])
    np.testing.assert_array_equal(counts, [np.bincount(ix, minlength=t) for ix in rows])
    assert (counts.sum(axis=1) == t).all()


@anything
@given(st.lists(PVALUE, min_size=1, max_size=12), st.randoms(use_true_random=False))
def test_adjusted_pvalues_keep_their_order_and_the_known_ranking_of_the_methods(p: Any, random: Any) -> None:
    p = np.array(p)
    out = {m: apt.adjust_pvalues(p, method=m) for m in ("bonferroni", "holm", "bh", "by")}
    shuffle = np.array(random.sample(range(len(p)), len(p)))
    for method, q in out.items():
        assert ((q >= p) & (q <= 1)).all()
        assert (np.diff(q[np.argsort(p)]) >= 0).all()
        np.testing.assert_array_equal(apt.adjust_pvalues(p[shuffle], method=method), q[shuffle])
    assert (out["bh"] <= out["holm"] + 1e-15).all() and (out["holm"] <= out["bonferroni"] + 1e-15).all()
    assert (out["bh"] <= out["by"] + 1e-15).all()


@anything
@given(st.lists(st.floats(0.01, 100), min_size=1, max_size=6), st.floats(0, 200), st.floats(0.01, 50))
def test_a_weighted_chi2_probability_falls_with_x_and_lies_between_the_chi2_bounds(
    weights: list[float], x: float, more: float
) -> None:
    p, n = apt.weighted_chi2_sf(x, weights), len(weights)
    assert 0 <= p <= 1
    assert apt.weighted_chi2_sf(x + more, weights) <= p + 1e-7
    np.testing.assert_allclose(apt.weighted_chi2_sf(3 * x, 3 * np.array(weights)), p, atol=1e-6)
    low, high = stats.chi2.sf(x / min(weights), n), stats.chi2.sf(x / max(weights), n)
    assert low - 1e-6 <= p <= high + 1e-6


@anything
@given(panels(), st.sampled_from(["range", "max"]), st.sampled_from([0, 2]))
def test_a_loss_shared_by_all_models_leaves_the_confidence_set_as_it_is(xy: Any, how: Any, lags: int) -> None:
    x = np.hstack(xy)
    assume(len(x) >= 6)  # two blocks
    one = apt.model_confidence_set(x, method=how, lags=lags, bootstrap=99, rng=0)
    assert one.pvalues.max() == 1
    other = apt.model_confidence_set(4 * (x + x[:, :1] ** 2), method=how, lags=lags, bootstrap=99, rng=0)
    np.testing.assert_allclose(other.pvalues, one.pvalues, atol=1e-12)


@anything
@given(st.integers(2, 6), st.integers(2, 5), st.integers(0, 2**32))
def test_a_sort_depends_only_on_the_ranks_of_the_characteristic(t: int, groups: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    r, c = rng.integers(-300, 300, (t, 20)) / 1000, rng.permuted(np.tile(np.arange(20.0), (t, 1)), axis=1)
    sorted_ = apt.sort_portfolios(r, c, n_portfolios=groups)
    np.testing.assert_array_equal(apt.sort_portfolios(r, 5 * c - 7, n_portfolios=groups), sorted_)
    assert (sorted_ >= r[1:].min(axis=1, keepdims=True) - 1e-15).all()
    assert (sorted_ <= r[1:].max(axis=1, keepdims=True) + 1e-15).all()


@anything
@given(st.integers(2, 5), st.integers(24, 60), st.integers(0, 2**32), st.sampled_from([",", ";", "\t"]))
def test_a_written_file_of_returns_is_read_back(n: int, t: int, seed: int, sep: str) -> None:
    dates = pd.date_range("1990-01-31", periods=t, freq=pd.offsets.MonthEnd(), name="date")
    x = np.random.default_rng(seed).integers(-3000, 3000, (t, n)) / 10_000
    frame = pd.DataFrame(x, index=dates, columns=[f"asset {i}" for i in range(n)])
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder, "returns.csv")
        frame.to_csv(path, sep=sep)
        back = apt.read_returns(path)
    np.testing.assert_array_equal(back.to_numpy(), x)
    assert list(back.columns) == list(frame.columns) and list(back.index) == list(dates)
