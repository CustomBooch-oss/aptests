"""Tests of aptests.selection: Harvey and Liu (2021)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import aptests as apt
from aptests import _bootstrap, _lasso, selection
from aptests._lasso import _GRID, lars_path, lasso_at
from aptests.selection import _fit, _null_shift, _sums

T, N = 240, 20


def _intercepts(y, present, base, cand, ok, shift=None, mult=None):  # type: ignore[no-untyped-def]
    """One sample's intercepts: ``_fit`` of the sums of ``[1, base, cand]`` (``mult`` counts repeats)."""
    t, k = base.shape[0], base.shape[1] + 1
    f1 = np.hstack([np.ones((t, 1)), base, cand])
    sums = _sums(np.ones((1, t)) if mult is None else mult[None], y, present, f1)
    return tuple(x[0] for x in _fit(sums, np.arange(k), np.arange(k, f1.shape[1]), ok[None], shift))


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


def test_the_null_leaves_every_assets_intercept_unchanged() -> None:
    r, f = _panel(4)
    shift = _null_shift(f[:, :1], f[:, 1:])
    a, _, plus, _ = _intercepts(r, np.ones((T, N)), f[:, :1], f[:, 1:], np.ones(N, bool), shift)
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
    assert set(res.steps[0]) == {"mkt", "noise1"}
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
        ({"lags": "andrews"}, "an integer or 'auto'"),
        ({"lags": "llsw"}, "an integer or 'auto'"),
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

    for seed, (n, p) in enumerate([(100, 20), (50, 120), (30, 30), (200, 150)]):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n, p))
        x[:, 1] = x[:, 0] + 0.1 * rng.standard_normal(n)  # nearly collinear, so variables also leave
        y = x[:, :3] @ np.array([1.0, -0.5, 0.3]) + rng.standard_normal(n)
        x, y = x - x.mean(axis=0), y - y.mean()
        mine, theirs = lars_path(x, y), sklearn.lars_path(x, y, method="lasso")
        grid = mine[0][0] * np.logspace(0, -2.5, 40)
        np.testing.assert_allclose(
            lasso_at(*mine, grid), lasso_at(theirs[0], theirs[2].T, grid), atol=1e-9, err_msg=f"{n}x{p}"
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
    res = apt.feng_giglio_xiu(r, g, h, penalty=(1.0, 1.0, 1.0), small_sample=False, lags=2)
    assert res.selected == [] and res.params[0] == res.params_single[0]
    x = np.column_stack([np.ones(r.shape[1]), _cov(r, g)])
    lam = np.linalg.lstsq(x, r.mean(axis=0), rcond=None)[0]
    assert res.params[0] == pytest.approx(lam[1], rel=1e-10)
    z = g - g.mean(axis=0)  # nothing projected out of g
    u = (1.0 - z[:, 0] * lam[1]) * z[:, 0] / (z[:, 0] @ z[:, 0] / len(z))
    u = u - u.mean()  # its mean is -lambda, which the proof of Theorem 1 takes out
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

    x = hadamard(16)[:, 1:5].astype(float)  # orthogonal and centred, with x'x = n: ties bit for bit
    y = x @ np.array([1.0, 1.0, 1.0, 0.25])
    alphas, coefs = lars_path(x, y)
    grid = alphas[0] * np.logspace(0, -3, 40)
    z = x.T @ y / len(y)  # with x'x = n the solution soft-thresholds z (scikit-learn's path is wrong here)
    exact = np.sign(z) * np.maximum(np.abs(z)[None, :] - grid[:, None], 0)
    np.testing.assert_allclose(lasso_at(alphas, coefs, grid), exact, atol=1e-12)


def test_the_lasso_path_takes_a_column_tied_when_another_leaves() -> None:
    from aptests._lasso import lars_path

    rows = [[1.8, 1.4, -1.6, -0.2], [-0.2, -0.6, 0.4, -0.2], [-2.2, -1.6, 0.4, -0.2], [0.8, 1.4, 1.4, 1.8]]
    x = np.array([*rows, [-0.2, -0.6, -0.6, -1.2]])  # column 1 is tied when column 0 leaves the path
    alphas, coefs = lars_path(x, np.array([7.5, -1.5, -13.5, 15, -7.5]))
    assert alphas[-1] == 0 and np.allclose(coefs[-1], [6, 0, 1.5, 4.5], atol=1e-10)  # least squares


def test_the_lasso_path_matches_scikit_learns_with_a_duplicate_column() -> None:
    sklearn = pytest.importorskip("sklearn.linear_model")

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
        mine, theirs = lars_path(x, y), sklearn.lars_path(xr, y, method="lasso")
        grid = mine[0][0] * np.logspace(0, -3, 40)
        ours, ref = lasso_at(*mine, grid), lasso_at(theirs[0], theirs[2].T, grid)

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


def test_harvey_liu_equals_an_asset_by_asset_computation_with_gaps_blocks_and_market_values() -> None:
    rng = np.random.default_rng(5)
    t, n = 120, 8
    f = np.column_stack([0.01 + 0.04 * rng.standard_normal(t), 0.03 * rng.standard_normal((t, 2))])
    r = f[:, :1] * rng.uniform(0.5, 1.5, n) + 0.03 * rng.standard_normal((t, n))
    r[:40, 0] = np.nan
    r[rng.random((t, n)) < 0.1] = np.nan
    values = np.exp(rng.standard_normal((t, n)))
    here = np.isfinite(r)
    shares = np.where(here, values, 0.0)
    shares /= shares.sum(axis=1, keepdims=True)

    def statistic(rows: np.ndarray, model: list[int], j: int, null: bool) -> float:
        a, plus, w = [], [], []
        for i in range(n):
            q = rows[here[rows, i]]
            if len(set(q)) < len(model) + 6:
                continue
            x, c = np.column_stack([np.ones(len(q)), f[q][:, model]]), f[q, j]
            if null:
                z = np.column_stack([np.ones(t), f[:, model]])
                c = c - np.linalg.lstsq(z, f[:, j], rcond=None)[0][0]
            b = np.linalg.lstsq(x, r[q, i], rcond=None)[0]
            e = r[q, i] - x @ b
            se = np.sqrt(e @ e / (len(q) - x.shape[1]) * np.linalg.inv(x.T @ x)[0, 0])
            a.append(abs(b[0]) / se)
            plus.append(abs(np.linalg.lstsq(np.column_stack([x, c]), r[q, i], rcond=None)[0][0]) / se)
            w.append(shares[rows, i].sum())
        return float(np.dot(w, np.subtract(plus, a)) / np.dot(w, a))

    res = apt.harvey_liu(r, f, unbalanced=True, market_values=values, lags=2, bootstrap=99, rng=3)
    draws = _bootstrap.Resamples(t, 99, 2, np.random.default_rng(3), 8)
    model, left = [], [0, 1, 2]
    for step, given in enumerate(res.steps):
        real = np.array([statistic(np.arange(t), model, j, False) for j in left])
        np.testing.assert_allclose(real, list(given.values()), rtol=1e-9)
        boot = np.array([min(statistic(q, model, j, True) for j in left) for q in draws])
        assert res.pvalues[step] == pytest.approx((1 + np.sum(boot <= real.min())) / 100)  # over all left
        model.append(left.pop(int(real.argmin())))
    assert res.selected == ["factor_0"]


def test_harvey_liu_ignores_or_refuses_assets_that_cannot_enter_the_statistic() -> None:
    rng = np.random.default_rng(0)
    f = np.column_stack([0.01 + 0.03 * rng.standard_normal(120), 0.03 * rng.standard_normal(120)])
    r = f[:, :1] * rng.uniform(0.5, 1.5, 10) + 0.02 * rng.standard_normal((120, 10))
    with pytest.raises(ValueError, match="column 10 is constant"):
        apt.harvey_liu(np.column_stack([r, np.full(120, 0.0025)]), f, bootstrap=99)
    short = np.where(np.arange(120) < 40, 0.003, np.nan)  # constant over its own periods
    alone = apt.harvey_liu(r, f, unbalanced=True, bootstrap=99, rng=0)
    beside = apt.harvey_liu(np.column_stack([r, short]), f, unbalanced=True, bootstrap=99, rng=0)
    assert beside.selected == alone.selected == ["factor_0"]
    assert beside.steps[0] == pytest.approx(alone.steps[0], rel=1e-9)
    spanned = apt.harvey_liu(np.column_stack([r, f[:, 0] + 0.001]), f, baseline=[0], bootstrap=99, rng=0)
    np.testing.assert_allclose(
        list(spanned.steps[0].values()),
        list(apt.harvey_liu(r, f, baseline=[0], bootstrap=99, rng=0).steps[0].values()),
        rtol=1e-9,
    )
    late = f.copy()
    late[:40, 1] = 0.0071
    gaps = r.copy()
    gaps[40:, 0] = np.nan
    with pytest.raises(ValueError, match="'factor_1' is constant over the periods of test_assets column 0"):
        apt.harvey_liu(gaps, late, unbalanced=True, bootstrap=99)


def test_harvey_liu_takes_one_baseline_name_and_refuses_market_values_in_another_order() -> None:
    rng = np.random.default_rng(1)
    f = pd.DataFrame(0.005 + 0.03 * rng.standard_normal((120, 2)), columns=["mkt", "smb"])
    r = pd.DataFrame(f.to_numpy()[:, :1] + 0.02 * rng.standard_normal((120, 5)), columns=list("abcde"))
    one = apt.harvey_liu(r, f, baseline="mkt", bootstrap=99, rng=0)
    assert one == apt.harvey_liu(r, f, baseline=["mkt"], bootstrap=99, rng=0) and one.baseline == ["mkt"]
    values = r.abs() + 1.0
    apt.harvey_liu(r, f, market_values=values, bootstrap=99, rng=0)
    with pytest.raises(ValueError, match="market_values has the columns of test_assets in another order"):
        apt.harvey_liu(r, f, market_values=values[list("edcba")], bootstrap=99)


def test_a_p_value_equal_to_the_level_selects() -> None:
    rng = np.random.default_rng(210)
    f = 0.03 * rng.standard_normal((100, 1))
    r = 0.004 + f @ rng.uniform(0.5, 1.5, (1, 6)) + 0.03 * rng.standard_normal((100, 6))
    for level, threshold in ((0.9, 0.1), (0.8, 0.2)):
        assert apt.harvey_liu(r, f, confidence_level=level, bootstrap=99, rng=0).threshold == threshold


def test_the_cross_validated_penalties_equal_a_by_hand_loop_over_the_folds() -> None:
    rng = np.random.default_rng(0)
    t, n = 150, 40
    h = 0.03 * rng.standard_normal((t, 6))
    g = 0.5 * h[:, :1] + 0.02 * rng.standard_normal((t, 1))
    b = rng.standard_normal((n, 7))
    r = 0.004 + b[:, :3] @ [0.006, 0.012, 0.009] + np.column_stack([g, h]) @ b.T
    r += 0.02 * rng.standard_normal((t, n))
    res = apt.feng_giglio_xiu(r, g, h, folds=5, repeats=2, rng=4)
    every, gen = np.arange(t), np.random.default_rng(4)
    w = 1 / np.linalg.norm(_cov(r, h) / h.var(axis=0), axis=0)  # the paper's: the inverse norm of the betas
    w /= w.mean()
    designs = [
        (lambda q: (_cov(r[q], h[q]), r[q].mean(axis=0)), w),
        (lambda q: (_cov(r[q], h[q]), _cov(r[q], g[q])[:, 0]), w),
        (lambda q: (h[q], g[q, 0]), np.ones(6)),
    ]
    chosen, penalties = [], []
    for design, weights in designs:
        x, y = design(every)
        z = (x - x.mean(axis=0)) / x.std(axis=0)
        grid = np.abs(z.T @ (y - y.mean()) / len(y) / weights).max() * _GRID
        best = []
        for _ in range(2):
            err = np.zeros(len(grid))
            for test in np.array_split(gen.permutation(t), 5):
                xa, ya = design(np.setdiff1d(every, test))  # fitted without the held-out periods
                xb, yb = design(test)
                fit = _descend((xa - xa.mean(axis=0)) / xa.std(axis=0), ya - ya.mean(), weights, grid)
                held = (xb - xa.mean(axis=0)) / xa.std(axis=0)
                err += ((ya.mean() + fit @ held.T - yb) ** 2).mean(axis=1)
            best.append(grid[err.argmin()])
        penalties.append(np.exp(np.mean(np.log(best))))
        at = _descend(z, y - y.mean(), weights, np.array([penalties[-1]]))[0]
        chosen.append([f"control_{j}" for j in np.flatnonzero(at)])
    np.testing.assert_allclose(res.penalties, penalties, rtol=1e-9)
    assert [res.selected_first, res.selected_second] == chosen[:2]
    assert res.selected == sorted(set(chosen[0]) | set(chosen[1]))


def _descend(x: np.ndarray, y: np.ndarray, weights: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """LASSO coefficients at each penalty, by coordinate descent."""
    n, p = x.shape
    b, out = np.zeros(p), []
    for alpha in grid:
        for _ in range(5000):
            old = b.copy()
            for j in range(p):
                c = x[:, j] @ (y - x @ b) / n + b[j]
                b[j] = np.sign(c) * max(abs(c) - alpha * weights[j], 0.0)
            if np.abs(b - old).max() <= 1e-13 * max(np.abs(b).max(), 1e-300):
                break
        out.append(b.copy())
    return np.array(out)


def test_a_tested_factor_that_is_also_a_control_is_named() -> None:
    r, _, h = _zoo(0)
    with pytest.raises(
        ValueError, match="'factor_0' is also among the controls \\(collinear with 'control_2'"
    ):
        apt.feng_giglio_xiu(r, 2 * h[:, 2:3], h, penalty=(1.0, 1.0, 1.0))


def test_factors_collinear_over_one_assets_periods_are_named() -> None:
    rng = np.random.default_rng(0)
    f = 0.03 * rng.standard_normal((120, 3))
    f[:40, 2] = 2 * f[:40, 1]
    r = f[:, :1] + 0.02 * rng.standard_normal((120, 6))
    r[40:, 0] = np.nan
    with pytest.raises(ValueError, match="collinear over the periods of test_assets column 0"):
        apt.harvey_liu(r, f, baseline=[1], unbalanced=True, bootstrap=99)


def test_controls_that_are_combinations_of_others_are_refused_where_the_path_stops() -> None:
    rng = np.random.default_rng(3)
    h = 0.04 * rng.standard_normal((300, 12))
    h[:, 11] = h[:, 0] + h[:, 1]
    g = 0.005 + 0.04 * rng.standard_normal((300, 1))
    r = 0.005 + np.hstack([g, h]) @ rng.uniform(-1, 1, (13, 60)) + 0.02 * rng.standard_normal((300, 60))
    with pytest.raises(ValueError, match="controls are combinations of others"):
        apt.feng_giglio_xiu(r, g, h, penalty=(1e-9, 1e-9, 1e-9))
    apt.feng_giglio_xiu(r, g, h[:, :11], penalty=(1e-9, 1e-9, 1e-9))
    assert apt.feng_giglio_xiu(r, g, h, penalty=(1.0, 1.0, 1.0)).selected == []  # above where it stops


@pytest.mark.parametrize("size", [0.01, 1.0, 100.0])
def test_the_lasso_path_is_that_of_scikit_learn_when_columns_leave_it(size: float) -> None:
    from sklearn.linear_model import lars_path as reference_path

    from aptests._lasso import lars_path

    left = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        n, p = int(rng.integers(8, 40)), int(rng.integers(2, 15))
        x = rng.standard_normal((n, p)) @ rng.standard_normal((p, p))  # correlated, so that columns leave
        x = size * (x - x.mean(axis=0)) * rng.uniform(0.5, 2, p)
        y = x @ (rng.standard_normal(p) * (rng.random(p) < 0.5)) / size + rng.standard_normal(n)
        y -= y.mean()
        alphas, coefs = lars_path(x, y)
        expected, _, b = reference_path(x, y, method="lasso")
        left += any((np.abs(b[:, :-1]) > 0).sum(axis=0) > (np.abs(b[:, 1:]) > 0).sum(axis=0))
        for a in expected[0] * np.array([0.7, 0.3, 0.1, 0.01, 0.001]):
            ours = [np.interp(a, alphas[::-1], coefs[::-1, j]) for j in range(p)]
            theirs = [np.interp(a, expected[::-1], b[j, ::-1]) for j in range(p)]
            np.testing.assert_allclose(ours, theirs, atol=1e-7 * np.abs(b).max(), err_msg=str(seed))
    assert left > 10


def test_each_penalty_of_feng_giglio_xiu_goes_to_its_own_selection() -> None:
    from sklearn.linear_model import Lasso

    rng = np.random.default_rng(0)
    g, h = 0.04 * rng.standard_normal((240, 1)), 0.04 * rng.standard_normal((240, 12))
    b = rng.uniform(-1, 1, (13, 80))
    r = 0.01 * b[1] + 0.004 * b[3] + np.hstack([g, h]) @ b + 0.02 * rng.standard_normal((240, 80))
    c = np.array([[np.cov(r[:, i], h[:, j], ddof=0)[0, 1] for j in range(12)] for i in range(80)])
    cg = np.array([np.cov(r[:, i], g[:, 0], ddof=0)[0, 1] for i in range(80)])
    w = 1 / np.linalg.norm(c / h.var(axis=0), axis=0)
    w /= w.mean()
    x = (c - c.mean(axis=0)) / c.std(axis=0) / w

    def picks(y: np.ndarray, share: float) -> tuple[float, list[int]]:
        y = y - y.mean()
        penalty = share * np.abs(x.T @ y).max() / 80
        fit = Lasso(alpha=penalty, fit_intercept=False, tol=1e-12, max_iter=100_000).fit(x, y)
        return penalty, [int(j) for j in np.flatnonzero(np.abs(fit.coef_) > 1e-10)]

    p1, first = picks(r.mean(axis=0), 0.4)
    p2, second = picks(cg, 0.7)
    res = apt.feng_giglio_xiu(r, g, h, penalty=(p1, p2, 1e-3))
    assert 0 < len(first) < 12 and 0 < len(second) < 12 and first != second
    assert res.selected_first == [f"control_{j}" for j in first]
    assert res.selected_second == [f"control_{j}" for j in second]


def test_an_asset_enters_harvey_liu_with_four_periods_more_than_coefficients() -> None:
    rng = np.random.default_rng(0)
    f = 0.004 + 0.04 * rng.standard_normal((120, 3))
    r = f @ rng.uniform(0.5, 1.5, (3, 8)) + 0.02 * rng.standard_normal((120, 8))
    alone = apt.harvey_liu(r, f, bootstrap=99, rng=0, unbalanced=True, confidence_level=0.999).steps[0]
    for periods, same in ((5, True), (6, False)):  # the first step fits an intercept and one candidate
        extra = np.full((120, 1), np.nan)
        extra[10 : 10 + periods] = 0.05 * rng.standard_normal((periods, 1))
        res = apt.harvey_liu(
            np.hstack([r, extra]), f, bootstrap=99, rng=0, unbalanced=True, confidence_level=0.999
        )
        assert (res.steps[0] == pytest.approx(alone, rel=1e-12)) == same


def test_a_baseline_number_is_a_name_when_the_factors_are_named_by_numbers() -> None:
    rng = np.random.default_rng(0)
    f = pd.DataFrame(0.005 + 0.04 * rng.standard_normal((120, 3)), columns=[1, 2, 3])
    r = f.to_numpy() @ rng.uniform(0.5, 1.5, (3, 8)) + 0.02 * rng.standard_normal((120, 8))
    for b in (1, "1"):
        assert apt.harvey_liu(r, f, baseline=[b], bootstrap=99, rng=0).baseline == ["1"]
    with pytest.raises(ValueError, match="baseline factor 0 is not a column"):
        apt.harvey_liu(r, f, baseline=[0], bootstrap=99, rng=0)
    assert apt.harvey_liu(r, f.to_numpy(), baseline=[0], bootstrap=99, rng=0).baseline == ["factor_0"]


def test_every_knot_of_the_lasso_path_meets_the_optimality_conditions() -> None:
    """A column that had just left came back at once through rounding, with the wrong sign."""
    from aptests._lasso import lars_path

    for seed in range(150):
        rng = np.random.default_rng(seed)
        n, p, k = int(rng.choice([30, 120])), int(rng.choice([20, 50, 100])), int(rng.choice([2, 4, 10]))
        x = rng.standard_normal((n, k)) @ rng.standard_normal((k, p)) + 0.5 * rng.standard_normal((n, p))
        y = x[:, :3] @ rng.standard_normal(3) + rng.standard_normal(n)
        x, y = (x - x.mean(axis=0)) / x.std(axis=0), y - y.mean()
        for alpha, b in zip(*lars_path(x, y), strict=True):
            if alpha > 1e-6 * np.abs(x.T @ y).max() / n:
                gradient = x.T @ (y - x @ b) / n
                assert np.abs(gradient).max() < alpha * (1 + 1e-5), seed
                assert np.abs(gradient - alpha * np.sign(b))[b != 0].max(initial=0.0) < 1e-5 * alpha, seed


def test_controls_and_strategies_of_the_same_name_are_refused() -> None:
    """The selection frequencies are looked up by name: of two controls named mkt one was lost."""
    rng = np.random.default_rng(0)
    g, h = 0.04 * rng.standard_normal((240, 1)), 0.04 * rng.standard_normal((240, 4))
    r = h @ rng.uniform(0.5, 1.5, (4, 30)) + 0.02 * rng.standard_normal((240, 30))
    with pytest.raises(ValueError, match="controls has more than one 'mkt'"):
        apt.feng_giglio_xiu(r, g, pd.DataFrame(h, columns=["mkt", "smb", "hml", "mkt"]), rng=0)
    twice = pd.DataFrame(r[:, :3], columns=["s1", "s2", "s1"])
    with pytest.raises(ValueError, match="test_assets has more than one 's1'"):
        apt.romano_wolf(twice, h, rng=0)


def test_a_set_of_dummies_among_the_controls_changes_nothing_that_is_chosen() -> None:
    """Month dummies add up to a constant: the LASSO is not unique at small penalties, which are left out."""
    rng = np.random.default_rng(8)
    h, g = 0.03 * rng.standard_normal((240, 12)), 0.04 * rng.standard_normal((240, 1))
    r = 0.002 + h[:, :3] @ rng.normal(0.8, 0.4, (3, 60)) + 0.03 * rng.standard_normal((240, 60))
    options = {"folds": 5, "repeats": 2, "rng": 2}
    alone = apt.feng_giglio_xiu(r, g, h, **options)
    months = np.column_stack([h, np.eye(12)[np.arange(240) % 12]])
    with_months = apt.feng_giglio_xiu(r, g, months, **options)
    assert with_months.selected == alone.selected
    np.testing.assert_allclose(with_months.params, alone.params, rtol=1e-10)


def test_collinear_controls_run_or_are_refused_in_words() -> None:
    rng = np.random.default_rng(0)
    for seed in range(40):
        rng = np.random.default_rng(seed)
        h = 0.03 * rng.standard_normal((60, 2))
        h = np.column_stack([h, h.sum(axis=1)])
        g = 0.04 * rng.standard_normal((60, 1))
        r = h @ rng.normal(0.5, 0.5, (3, 12)) + 0.03 * rng.standard_normal((60, 12))
        try:
            apt.feng_giglio_xiu(r, g, h, folds=5, repeats=2, rng=seed)
        except ValueError as error:
            assert "zero-size" not in str(error)


def test_the_lowest_penalty_of_a_path_is_its_end_or_zero_at_least_squares() -> None:
    def lowest(*alphas: float) -> float:
        k = len(alphas)
        return _lasso.Lasso(np.array(alphas), np.zeros((k, 1)), np.ones(1), np.zeros(1), 0.0).lowest()

    assert lowest(1e-5, 1e-7) == pytest.approx(1e-7, rel=1e-8) and lowest(1e-5, 1e-7) < 1e-7
    assert lowest(1e-5, 1e-20) == 0.0


@pytest.mark.parametrize("missing", [False, True])
def test_a_resample_as_counts_of_periods_equals_one_with_its_rows_copied(missing) -> None:
    rng = np.random.default_rng(0)
    f, cand = rng.normal(size=(90, 2)), rng.normal(size=(90, 3))
    y = f @ rng.normal(size=(2, 7)) + rng.normal(size=(90, 7))
    present = (rng.random((90, 7)) > 0.2 * missing).astype(float)
    y *= present
    ix, ok, shift = rng.integers(0, 90, 90), np.ones(7, dtype=bool), rng.normal(size=(7, 3))
    copied = _intercepts(y[ix], present[ix], f[ix], cand[ix], ok, shift)
    counted = _intercepts(y, present, f, cand, ok, shift, np.bincount(ix, minlength=90).astype(float))
    for a, b in zip(copied, counted, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10)
    # the augmented intercept of one asset, by least squares on the copied rows
    keep = ix[present[ix, 4] > 0]
    x = np.column_stack([np.ones(len(keep)), f[keep], cand[keep, 1] - shift[4, 1]])
    assert np.isclose(counted[2][4, 1], np.linalg.lstsq(x, y[keep, 4], rcond=None)[0][0], rtol=1e-10)


@pytest.mark.parametrize("missing", [False, True])
def test_a_block_of_resamples_gives_each_resamples_statistics(missing) -> None:
    rng = np.random.default_rng(1)
    f = rng.normal(size=(60, 4))
    y = f[:, :2] @ rng.normal(size=(2, 6)) + rng.normal(size=(60, 6))
    present = (rng.random((60, 6)) > 0.2 * missing).astype(float)
    y *= present
    mult = np.stack([np.bincount(rng.integers(0, 60, 60), minlength=60) for _ in range(5)]).astype(float)
    sums = _sums(mult, y, present, np.column_stack([np.ones(60), f]))
    shift, ok = rng.normal(size=(6, 2)), np.ones((5, 6), dtype=bool)
    block = _fit(sums, np.array([0, 1, 2]), np.array([3, 4]), ok, shift)
    for i in range(5):
        alone = _intercepts(y, present, f[:, :2], f[:, 2:], ok[i], shift, mult[i])
        for a, b in zip(alone, block, strict=True):
            np.testing.assert_allclose(a, b[i], rtol=1e-10)


def test_cross_validation_from_sums_over_folds_chooses_what_passes_over_the_periods_choose(
    monkeypatch,
) -> None:
    rng = np.random.default_rng(2)
    t = 300
    h = 1e3 + 0.04 * rng.normal(size=(t, 8))  # a large level beside the variation
    g = 0.04 * rng.normal(size=(t, 1)) + 0.3 * h[:, :1]
    r = (
        1e2
        + g @ rng.uniform(0.5, 1.5, (1, 20))
        + h[:, :3] @ rng.normal(size=(3, 20))
        + rng.normal(size=(t, 20))
    )
    fast = apt.feng_giglio_xiu(r, g, h, rng=0, repeats=3)
    by_rows = selection.cross_validated_lasso
    monkeypatch.setattr(selection, "cross_validated_lasso", lambda *a: by_rows(*a[:6]))
    slow = apt.feng_giglio_xiu(r, g, h, rng=0, repeats=3)
    assert fast.penalties == slow.penalties and fast.selected == slow.selected
    assert fast.selection_frequency == slow.selection_frequency


def test_folds_from_sums_and_triangles_are_those_of_the_rows_also_with_a_rare_dummy() -> None:
    """A dummy that is one in a single period is constant in the training data when that period is held out:
    the sums over the other periods then leave rounding error, which must not become a regressor."""
    rng = np.random.default_rng(0)
    t = 2500
    h = 0.04 * rng.standard_normal((t, 5))
    h[:, 1:3] = 0.0
    h[[70, 1900], [1, 2]] = 1.0
    h[:, 4] += 30.0  # a large level
    g = 0.04 * rng.standard_normal(t) + 0.3 * h[:, 0]
    r = np.column_stack([g, h - h.mean(axis=0)]) @ rng.uniform(
        0.2, 1.3, (6, 20)
    ) + 0.03 * rng.standard_normal((t, 20))
    hc, gc, weights = h - h.mean(axis=0), g - g.mean(), np.array([1.0, 2.0, 1.0, 0.5, 1.0])

    def cov(a: np.ndarray, rows: np.ndarray) -> np.ndarray:
        x = a[rows] - a[rows].mean(axis=0)
        return (r[rows] - r[rows].mean(axis=0)).T @ x / len(rows)

    groups = np.array_split(rng.permutation(t), 10)
    designs = [
        (lambda q: (cov(h, q), r[q].mean(axis=0)), _lasso.covariance_folds(r, hc, None, groups, weights)),
        (lambda q: (cov(h, q), cov(g, q)), _lasso.covariance_folds(r, hc, gc, groups, weights)),
        (lambda q: (hc[q], gc[q]), _lasso.series_folds(hc, gc, groups, weights)),
    ]
    for design, folds in designs:
        for test, (fold, error) in zip(groups, folds, strict=True):
            slow = _lasso.Lasso.fit(*design(np.setdiff1d(np.arange(t), test)), weights)
            grid = slow.alphas[0] * _GRID
            np.testing.assert_allclose(
                fold.beta(grid), slow.beta(grid), rtol=1e-7, atol=1e-9 * abs(slow.beta(grid)).max()
            )
            x, y = design(test)
            np.testing.assert_allclose(
                error(grid), ((slow.predict(x, grid) - y) ** 2).mean(axis=1), rtol=1e-8
            )


def test_dates_are_compared_between_panels_that_an_array_keeps_apart() -> None:
    rng = np.random.default_rng(1)
    f = 0.005 + 0.03 * rng.standard_normal((120, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((120, 6))
    early = pd.date_range("2000-01-01", periods=120, freq="MS")
    late = early + pd.DateOffset(years=3)
    with pytest.raises(ValueError, match="controls and test_assets have different indexes"):
        apt.feng_giglio_xiu(pd.DataFrame(r, early), f, pd.DataFrame(r + f[:, :1], late))
    with pytest.raises(ValueError, match="factors and market_values have different indexes"):
        apt.harvey_liu(r, pd.DataFrame(f, early), market_values=pd.DataFrame(np.abs(r), late))


def test_market_values_named_101_0_and_102_0_in_another_order_are_refused() -> None:
    rng = np.random.default_rng(1)
    f = 0.005 + 0.03 * rng.standard_normal((120, 2))
    r = pd.DataFrame(f[:, :1] + 0.02 * rng.standard_normal((120, 2)), columns=[101, 102])
    values = pd.DataFrame(r.abs().to_numpy() + 1, columns=[102.0, 101.0])
    with pytest.raises(ValueError, match="market_values has the columns of test_assets in another order"):
        apt.harvey_liu(r, f, market_values=values, bootstrap=99)


def test_tied_controls_that_would_enter_with_the_wrong_sign_stay_out() -> None:
    q = np.linalg.qr(np.c_[np.ones(120), np.random.default_rng(1).normal(size=(120, 3))])[0][:, 1:]
    a, b, c = q.T * np.sqrt(120)
    x = np.c_[0.6 * a + 0.6 * b + np.sqrt(0.28) * c, a, b]
    y = 0.007 * (a + b - 0.2 / np.sqrt(0.28) * c)  # every column has the covariance 0.007 with y
    alphas, coefs = lars_path(x, y)
    np.testing.assert_allclose(
        lasso_at(alphas, coefs, np.array([0.0035]))[0], [0, 0.0035, 0.0035], atol=1e-12
    )


@pytest.mark.parametrize("method", ["mean", "median"])
def test_harvey_liu_refuses_returns_without_means(method: str) -> None:
    rng = np.random.default_rng(0)
    half = rng.integers(-120, 121, (120, 5)) / 4096
    exact = np.column_stack([half, -half]).reshape(240, 5)  # each value and its negative: means exactly zero
    rounded = rng.normal(0, 0.04, (240, 5))
    rounded -= rounded.mean(axis=0)
    for x in (exact, rounded):
        with pytest.raises(ValueError, match=r"mean returns of the test assets .* are zero"):
            apt.harvey_liu(x[:, 2:], 0.005 + x[:, :2], method=method, bootstrap=99, rng=0)


@pytest.mark.parametrize("small_sample", [True, False])
def test_feng_giglio_xiu_with_automatic_lags_reports_the_lags_that_repeat_its_standard_errors(
    small_sample: bool,
) -> None:
    lags = set()
    for seed in range(4):
        rng = np.random.default_rng(seed)
        g, h = rng.normal(0.004, 0.03, (120, 1)), rng.normal(0.002, 0.03, (120, 3))
        r = g @ rng.uniform(0.3, 1.7, (1, 12)) + rng.normal(0, 0.025, (120, 12))
        options = {"penalty": (1e-3, 1e-3, 1e-3), "small_sample": small_sample}
        auto = apt.feng_giglio_xiu(r, g, h, lags="auto", **options)
        assert auto == apt.feng_giglio_xiu(r, g, h, lags=auto.lags, **options)
        lags.add(auto.lags)
    assert len(lags) > 1


def test_feng_giglio_xiu_refuses_to_choose_a_penalty_when_cross_validation_scored_none() -> None:
    rng = np.random.default_rng(0)
    r, g, h = (
        rng.normal(0.005, 0.03, (4, 5)),
        rng.normal(0.003, 0.02, (4, 1)),
        rng.normal(0.003, 0.03, (4, 2)),
    )
    with pytest.raises(ValueError, match="with 4 periods cross-validation cannot compare any penalties"):
        apt.feng_giglio_xiu(r, g, h, folds=2, repeats=1, rng=0)
