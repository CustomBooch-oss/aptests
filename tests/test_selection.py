"""Tests of aptests.selection: Harvey and Liu (2021)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import aptests as apt
from aptests.selection import _intercepts, _null_shift

T, N = 240, 20


def _panel(seed: int, premium: float = 0.006, missing: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Returns driven by a priced market factor, and candidates: the market and two useless factors."""
    rng = np.random.default_rng(seed)
    mkt = premium + 0.045 * rng.standard_normal(T)
    useless = 0.03 * rng.standard_normal((T, 2))
    r = np.outer(mkt, 0.5 + rng.random(N)) + 0.03 * rng.standard_normal((T, N))
    if missing:
        r[rng.random((T, N)) < missing] = np.nan
    return r, np.column_stack([mkt, useless])


@pytest.mark.parametrize("missing", [0.0, 0.25])
def test_intercepts_and_standard_errors_match_each_assets_own_regression(missing: float) -> None:
    r, f = _panel(0, missing=missing)
    present = np.isfinite(r).astype(float)
    a, s, plus, _ = _intercepts(np.where(present > 0, r, 0.0), present, f[:, :1], f[:, 1:], np.ones(N, bool))
    for i in range(N):
        own = present[:, i] > 0
        x = np.column_stack([np.ones(own.sum()), f[own, :1]])
        coef = np.linalg.lstsq(x, r[own, i], rcond=None)[0]
        e = r[own, i] - x @ coef
        se = np.sqrt(e @ e / (own.sum() - 2) * np.linalg.inv(x.T @ x)[0, 0])
        for j in range(2):
            aug = np.linalg.lstsq(np.column_stack([x, f[own, 1 + j]]), r[own, i], rcond=None)[0]
            assert plus[i, j] == pytest.approx(aug[0], abs=1e-14)
        assert (a[i], s[i]) == (pytest.approx(coef[0], abs=1e-14), pytest.approx(se, rel=1e-10))


def test_a_candidate_with_no_alpha_on_the_selected_factors_has_a_statistic_of_zero() -> None:
    r, f = _panel(1)
    x = np.column_stack([np.ones(T), f[:, 0]])
    pseudo = f[:, 1] - np.linalg.lstsq(x, f[:, 1], rcond=None)[0][0]  # the null of Harvey and Liu
    res = apt.harvey_liu(r, np.column_stack([f[:, 0], pseudo]), baseline=[0], bootstrap=99, rng=0)
    assert res.steps[0]["factor_1"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("missing", [0.0, 0.25])
def test_the_null_leaves_every_assets_intercept_unchanged_over_its_own_periods(missing: float) -> None:
    r, f = _panel(4, missing=missing)
    present = np.isfinite(r).astype(float)
    y, ok = np.where(present > 0, r, 0.0), np.ones(N, bool)
    shift = _null_shift(present, f[:, :1], f[:, 1:])
    a, _, plus, _ = _intercepts(y, present, f[:, :1], f[:, 1:], ok, shift)
    np.testing.assert_allclose(plus, np.repeat(a[:, None], 2, axis=1), atol=1e-13)


def test_a_priced_factor_is_selected_first_and_useless_factors_are_not() -> None:
    r, f = _panel(2, premium=0.012)
    res = apt.harvey_liu(r, f, bootstrap=199, rng=0)
    assert res.selected == ["factor_0"]
    assert res.pvalues[0] <= 0.05 < res.pvalues[1]
    assert res.steps[0]["factor_0"] < min(res.steps[0]["factor_1"], res.steps[0]["factor_2"])


def test_with_missing_returns_the_priced_factor_is_still_selected_first() -> None:
    r, f = _panel(2, premium=0.012, missing=0.3)
    with pytest.raises(ValueError, match="test_assets"):
        apt.harvey_liu(r, f, bootstrap=99)
    res = apt.harvey_liu(r, f, unbalanced=True, bootstrap=199, rng=0)
    assert res.selected == ["factor_0"]


def test_the_multiple_test_pvalue_is_at_least_the_best_candidates_own_pvalue() -> None:
    r, f = _panel(3)
    res = apt.harvey_liu(r, f, bootstrap=199, rng=1)
    for step, singles, p in zip(res.steps, res.single_pvalues, res.pvalues, strict=True):
        best = min(step, key=step.__getitem__)
        assert p >= singles[best]


def test_equal_market_values_give_the_equally_weighted_statistic() -> None:
    r, f = _panel(4)
    plain = apt.harvey_liu(r, f, bootstrap=99, rng=0)
    weighted = apt.harvey_liu(r, f, market_values=np.full((T, N), 5.0), bootstrap=99, rng=0)
    assert weighted.steps[0] == pytest.approx(plain.steps[0], abs=1e-12)
    assert weighted.pvalues == plain.pvalues


def test_market_values_weight_the_statistic_towards_the_large_assets() -> None:
    r, f = _panel(4)
    big = np.ones((T, N))
    big[:, 0] = 1e6
    res = apt.harvey_liu(r, f, market_values=big, bootstrap=99, rng=0)
    present = np.ones((T, N))
    a, _, plus, _ = _intercepts(r, present, f[:, :0], f, np.ones(N, bool))
    alone = (abs(plus[0]) - abs(a[0])) / abs(a[0])  # asset 0 has nearly all the weight
    assert list(res.steps[0].values()) == pytest.approx(alone, rel=1e-3)


def test_the_median_statistic_and_the_block_bootstrap_run_and_are_reproducible() -> None:
    r, f = _panel(5)
    a = apt.harvey_liu(r, f, method="median", lags=3, bootstrap=99, rng=7)
    b = apt.harvey_liu(r, f, method="median", lags=3, bootstrap=99, rng=7)
    assert a == b and a.method == "median" and a.n_draws == 99


def test_names_from_pandas_columns_reach_the_result_its_summary_and_frame() -> None:
    r, f = _panel(2, premium=0.012)
    f = pd.DataFrame(f, columns=["mkt", "noise1", "noise2"])
    res = apt.harvey_liu(r, f, baseline=["noise2"], bootstrap=99, rng=0)
    assert res.baseline == ["noise2"] and res.selected == ["mkt"]
    assert "noise1" not in res.steps[0] or set(res.steps[0]) == {"mkt", "noise1"}
    text = str(res)
    assert "Baseline: noise2" in text and "Step 1: mkt" in text and "Selected: mkt" in text
    frame = res.to_frame()
    assert list(frame.columns) == ["step", "factor", "statistic", "single_pvalue", "selected"]
    assert frame["selected"].sum() == 1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"bootstrap": 0}, "needs at least 99 draws"),
        ({"bootstrap": 50}, "at least 99 draws"),
        ({"method": "max"}, "method must be"),
        ({"method": "median", "market_values": np.ones((T, N))}, "market_values apply to method='mean'"),
        ({"lags": "auto"}, "lags must be an integer"),
        ({"baseline": ["nope"]}, "is not a column of factors"),
        ({"baseline": [5]}, "column numbers 0 to 2"),
        ({"baseline": [0, 0]}, "names a factor twice"),
        ({"baseline": [0, 1, 2]}, "at least one candidate"),
        ({"market_values": -np.ones((T, N))}, "non-negative"),
        ({"market_values": np.ones((T, N - 1))}, "shape"),
        ({"market_values": np.ones((T, N)), "dropna": True}, "use unbalanced=True"),
        ({"confidence_level": 1.5}, "confidence_level"),
    ],
)
def test_bad_options_are_refused_with_a_message_that_names_them(options: dict, message: str) -> None:
    r, f = _panel(6)
    with pytest.raises(ValueError, match=message):
        apt.harvey_liu(r, f, **options)


def test_an_asset_with_no_returns_and_too_short_a_sample_are_refused() -> None:
    r, f = _panel(6)
    r[:, 3] = np.nan
    with pytest.raises(ValueError, match="column 3 has no return"):
        apt.harvey_liu(r, f, unbalanced=True, bootstrap=99)
    with pytest.raises(ValueError, match="needs at least 8 periods"):
        apt.harvey_liu(r[:7, :2], f[:7], bootstrap=99)


# ---- feng_giglio_xiu ---------------------------------------------------------------------------


def _zoo(seed: int, n: int = 60, p: int = 12, t: int = 300) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns priced by controls 0 and 1; the tested factor tracks control 0 but has SDF loading 0."""
    rng = np.random.default_rng(seed)
    h = 0.03 * rng.standard_normal((t, p))
    g = 0.5 * h[:, :1] + 0.02 * rng.standard_normal((t, 1))
    betas = rng.standard_normal((n, p + 1))
    mu = 0.004 + betas[:, :3] @ np.array([0.006, 0.012, 0.009])  # g's premium comes from h_0 alone
    r = mu + np.column_stack([g, h]) @ betas.T + 0.02 * rng.standard_normal((t, n))
    return r, g, h


def _cov(r: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (r - r.mean(axis=0)).T @ (x - x.mean(axis=0)) / len(r)


def test_the_lasso_path_matches_scikit_learns() -> None:
    sklearn = pytest.importorskip("sklearn.linear_model")
    from aptests.selection import _lars_path, _lasso_at

    for seed, (n, p) in enumerate([(100, 20), (50, 120), (30, 30), (200, 150)]):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n, p))
        x[:, 1] = x[:, 0] + 0.1 * rng.standard_normal(n)  # nearly collinear, so variables also leave
        y = x[:, :3] @ np.array([1.0, -0.5, 0.3]) + rng.standard_normal(n)
        x, y = x - x.mean(axis=0), y - y.mean()
        mine, theirs = _lars_path(x, y), sklearn.lars_path(x, y, method="lasso")
        grid = mine[0][0] * np.logspace(0, -2.5, 40)
        np.testing.assert_allclose(
            _lasso_at(*mine, grid), _lasso_at(theirs[0], theirs[2].T, grid), atol=1e-9, err_msg=f"{n}x{p}"
        )


def test_with_negligible_penalties_every_control_is_kept_and_the_estimate_is_the_full_regression() -> None:
    r, g, h = _zoo(0)
    res = apt.feng_giglio_xiu(r, g, h, penalty=(1e-12, 1e-12, 1e-12))
    assert len(res.selected) == h.shape[1]
    x = np.column_stack([np.ones(r.shape[1]), _cov(r, g), _cov(r, h)])
    full = np.linalg.lstsq(x, r.mean(axis=0), rcond=None)[0]
    assert res.params[0] == pytest.approx(full[1], rel=1e-8)


def test_with_large_penalties_no_control_is_kept_and_the_standard_error_is_theorem_2s() -> None:
    r, g, h = _zoo(1)
    res = apt.feng_giglio_xiu(r, g, h, penalty=(1.0, 1.0, 1.0), lags=2)
    assert res.selected == [] and res.params[0] == res.params_single[0]
    x = np.column_stack([np.ones(r.shape[1]), _cov(r, g)])
    lam = np.linalg.lstsq(x, r.mean(axis=0), rcond=None)[0]
    assert res.params[0] == pytest.approx(lam[1], rel=1e-10)
    z = g - g.mean(axis=0)  # nothing projected out of g
    u = (1.0 - z[:, 0] * lam[1]) * z[:, 0] / (z[:, 0] @ z[:, 0] / len(z))
    s = u @ u / len(u) + sum((1 - k / 3) * 2 * u[k:] @ u[:-k] / len(u) for k in (1, 2))
    assert res.std_errors()[0] == pytest.approx(np.sqrt(s / len(u)), rel=1e-10)


def test_cross_validation_keeps_the_pricing_controls_and_is_reproducible() -> None:
    r, g, h = _zoo(2)
    a = apt.feng_giglio_xiu(r, g, h, repeats=3, rng=5)
    b = apt.feng_giglio_xiu(r, g, h, repeats=3, rng=5)
    assert a == b
    assert {"control_0", "control_1"} <= set(a.selected_first)
    assert "control_0" in a.selected_second  # the control the tested factor tracks
    assert set(a.selection_frequency) == set(a.control_names)
    assert all(0.0 <= v <= 1.0 for v in a.selection_frequency.values())
    assert a.selection_frequency["control_0"] == a.selection_frequency["control_1"] == 1.0
    assert all(p > 0 for p in a.penalties)


def test_names_from_pandas_reach_the_result_and_its_summary() -> None:
    r, g, h = _zoo(3)
    g = pd.DataFrame(g, columns=["new"])
    h = pd.DataFrame(h, columns=[f"z{j}" for j in range(h.shape[1])])
    res = apt.feng_giglio_xiu(r, g, h, repeats=1, rng=0)
    assert res.names == ["new"] and res.control_names[0] == "z0"
    text = str(res)
    assert "new" in text and "Controls selected" in text and "Single-selection" in text
    assert list(res.to_frame().index) == ["new"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"penalty": (1.0, 1.0)}, "three positive numbers"),
        ({"penalty": (1.0, -1.0, 1.0)}, "three positive numbers"),
        ({"folds": 1}, "folds must be between 2"),
        ({"repeats": 0}, "repeats must be between 1"),
    ],
)
def test_feng_giglio_xiu_refuses_bad_options(options: dict, message: str) -> None:
    r, g, h = _zoo(4)
    with pytest.raises(ValueError, match=message):
        apt.feng_giglio_xiu(r, g, h, **options)


def test_feng_giglio_xiu_refuses_degenerate_data() -> None:
    r, g, h = _zoo(4)
    flat = h.copy()
    flat[:, 3] = 0.01
    with pytest.raises(ValueError, match="controls column control_3 is constant"):
        apt.feng_giglio_xiu(r, g, flat, repeats=1)
    with pytest.raises(ValueError, match="at least 5 test assets"):
        apt.feng_giglio_xiu(r[:, :4], g, h, repeats=1)
    with pytest.raises(ValueError, match="needs at least 20 periods"):
        apt.feng_giglio_xiu(r[:15], g[:15], h[:15], repeats=1)
    with pytest.raises(ValueError, match="post-selection regression"):
        apt.feng_giglio_xiu(r[:, :10], g, h, penalty=(1e-12, 1e-12, 1e-12))


def test_the_lasso_path_is_exact_with_exactly_tied_columns() -> None:
    from scipy.linalg import hadamard

    from aptests.selection import _lars_path, _lasso_at

    x = hadamard(16)[:, 1:5].astype(float)  # orthogonal and centred, with x'x = n: ties bit for bit
    y = x @ np.array([1.0, 1.0, 1.0, 0.25])
    alphas, coefs = _lars_path(x, y)
    grid = alphas[0] * np.logspace(0, -3, 40)
    z = x.T @ y / len(y)  # with x'x = n the solution soft-thresholds z (scikit-learn's path is wrong here)
    exact = np.sign(z) * np.maximum(np.abs(z)[None, :] - grid[:, None], 0)
    np.testing.assert_allclose(_lasso_at(alphas, coefs, grid), exact, atol=1e-12)


def test_the_lasso_path_takes_a_column_tied_when_another_leaves() -> None:
    from aptests.selection import _lars_path

    rows = [[1.8, 1.4, -1.6, -0.2], [-0.2, -0.6, 0.4, -0.2], [-2.2, -1.6, 0.4, -0.2], [0.8, 1.4, 1.4, 1.8]]
    x = np.array([*rows, [-0.2, -0.6, -0.6, -1.2]])  # column 1 is tied when column 0 leaves the path
    alphas, coefs = _lars_path(x, np.array([7.5, -1.5, -13.5, 15, -7.5]))
    assert alphas[-1] == 0 and np.allclose(coefs[-1], [6, 0, 1.5, 4.5], atol=1e-10)  # least squares


def test_the_lasso_path_matches_scikit_learns_with_a_duplicate_column() -> None:
    sklearn = pytest.importorskip("sklearn.linear_model")
    from aptests.selection import _lars_path, _lasso_at

    rng = np.random.default_rng(0)
    dup = rng.standard_normal((40, 6))
    dup[:, 1] = dup[:, 0]
    cases = [(dup, dup[:, 0] + rng.standard_normal(40), [1])]
    rng = np.random.default_rng(1381)  # the copy of a column that leaves the path must not enter in its place
    x = rng.standard_normal((15, 5))
    beta, scale = rng.standard_normal(5), rng.choice([0.3, 1.0])
    cases.append((np.hstack([x, x[:, :1]]), scale * (x @ beta) + rng.standard_normal(15), [5]))
    # scikit-learn's own path can diverge on an exact duplicate, so its reference drops the copy: the
    # LASSO optimum is the same, as splitting a coefficient between equal columns leaves fit and L1 alike
    for x, y, copies in cases:
        x, y = x - x.mean(axis=0), y - y.mean()
        xr = np.delete(x, copies, axis=1)
        mine, theirs = _lars_path(x, y), sklearn.lars_path(xr, y, method="lasso")
        grid = mine[0][0] * np.logspace(0, -3, 40)
        ours, ref = _lasso_at(*mine, grid), _lasso_at(theirs[0], theirs[2].T, grid)

        def objective(b: np.ndarray, a: float, x: np.ndarray, y: np.ndarray = y) -> float:
            return float(((y - x @ b) ** 2).sum() / (2 * len(y)) + a * np.abs(b).sum())

        np.testing.assert_allclose(
            [objective(b, a, x) for b, a in zip(ours, grid, strict=True)],
            [objective(b, a, xr) for b, a in zip(ref, grid, strict=True)],
            rtol=1e-10,
        )


def test_numpy_numbers_are_accepted_as_penalties() -> None:
    r, g, h = _zoo(0)
    assert apt.feng_giglio_xiu(r, g, h, penalty=(np.float32(1.0),) * 3) == apt.feng_giglio_xiu(
        r, g, h, penalty=(1.0, 1.0, 1.0)
    )


def test_the_same_data_as_an_array_and_as_a_frame_give_the_same_selection_and_estimates() -> None:
    for seed in range(40):  # rounding error in the order of memory could let another control in
        rng = np.random.default_rng(seed)
        f = 0.005 + 0.04 * rng.standard_normal((60, 4))
        r = f @ rng.uniform(0.5, 1.5, (4, 10)) + 0.02 * rng.standard_normal((60, 10))
        one = apt.feng_giglio_xiu(r, f[:, :1], f[:, 1:], folds=3, repeats=1, rng=0)
        frames = pd.DataFrame(r), pd.DataFrame(f[:, :1]), pd.DataFrame(f[:, 1:])
        two = apt.feng_giglio_xiu(*frames, folds=3, repeats=1, rng=0)
        np.testing.assert_array_equal(two.params, one.params)
        np.testing.assert_array_equal(two.cov["robust"], one.cov["robust"])
        assert len(two.selected) == len(one.selected)
