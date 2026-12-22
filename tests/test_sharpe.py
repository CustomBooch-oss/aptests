from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import aptests as apt


def _pair() -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(1, 301)
    x = 0.01 + 0.04 * np.sin(1.7 * t) + 0.02 * np.cos(0.31 * t**1.1)
    return x, 0.005 + 0.03 * np.sin(2.3 * t + 1) + 0.6 * x


def test_sharpe_test_matches_peerperformance_up_to_its_degrees_of_freedom() -> None:
    # PeerPerformance 2.4.1 sharpeTesting(x, y, control = list(hac = FALSE, ttype = 1)) on the same data gives
    # tstat -1.4747330855912413; it divides the variances by T - 1, which scales z by (T - 1) / T.
    res = apt.sharpe_test(*_pair())
    assert res.statistic * 299 / 300 == pytest.approx(-1.4747330855912413, rel=1e-12)
    assert res.distribution == "normal" and res.df == ()


def test_sharpe_ratio_for_normal_returns_has_the_textbook_standard_error() -> None:
    x = np.random.default_rng(0).normal(0.5, 2.0, 200_000)
    res = apt.sharpe_ratio(x)
    assert res.sharpe_ratios[0] == pytest.approx(x.mean() / x.std(), rel=1e-12)
    assert res.std_errors()[0] == pytest.approx(
        np.sqrt((1 + res.sharpe_ratios[0] ** 2 / 2) / len(x)), rel=0.01
    )
    ci = res.conf_int()
    assert ci[0, 0] < res.sharpe_ratios[0] < ci[0, 1]


def test_sharpe_interval_covers_the_true_ratio_for_fat_tailed_returns() -> None:
    rng = np.random.default_rng(1)
    true = 0.2 / np.sqrt(5 / 3)  # mean 0.2, t(5) variance 5/3
    covered = [
        (lambda r: r.conf_int()[0, 0] < true < r.conf_int()[0, 1])(
            apt.sharpe_ratio(0.2 + rng.standard_t(5, 600))
        )
        for _ in range(500)
    ]
    assert 0.92 < np.mean(covered) < 0.98


def test_sharpe_test_keeps_its_size_for_correlated_series_with_equal_ratios() -> None:
    rng = np.random.default_rng(2)
    p = []
    for _ in range(500):
        common = rng.standard_t(6, 500)
        a, b = 0.1 + common + rng.normal(0, 1, 500), 0.2 + 2 * (common + rng.normal(0, 1, 500))
        p.append(apt.sharpe_test(a, b).pvalue)
    assert 0.025 < np.mean(np.array(p) < 0.05) < 0.08


def test_newey_west_lags_widen_the_interval_for_autocorrelated_returns() -> None:
    rng = np.random.default_rng(3)
    e = rng.normal(0, 1, 2000)
    x = 0.1 + e + 0.8 * np.concatenate([[0.0], e[:-1]])
    assert apt.sharpe_ratio(x, lags=6).std_errors()[0] > 1.3 * apt.sharpe_ratio(x).std_errors()[0]


def test_sharpe_ratio_names_columns_and_drops_missing_values_per_column() -> None:
    pd = pytest.importorskip("pandas")
    x, y = _pair()
    y = y.copy()
    y[:10] = np.nan
    res = apt.sharpe_ratio(pd.DataFrame({"a": x, "b": y}), dropna=True)
    assert res.names == ["a", "b"]
    assert res.sharpe_ratios[1] == pytest.approx(apt.sharpe_ratio(y[10:]).sharpe_ratios[0])
    assert "95% interval" in res.summary() and "a" in res.summary()
    with pytest.raises(ValueError, match="NaN"):
        apt.sharpe_ratio(y)


def test_sharpe_input_validation() -> None:
    x, y = _pair()
    with pytest.raises(ValueError, match="level"):
        apt.sharpe_ratio(x, confidence_level=0)
    with pytest.raises(ValueError, match="lags"):
        apt.sharpe_ratio(x, lags=-1)
    with pytest.raises(ValueError, match="lags"):
        apt.sharpe_test(x, y, lags=-1)
    with pytest.raises(ValueError, match="constant"):
        apt.sharpe_ratio(np.ones(10))
    with pytest.raises(ValueError, match="three observations"):
        apt.sharpe_ratio([0.1, 0.2])
    with pytest.raises(ValueError, match="two single"):
        apt.sharpe_test(np.column_stack([x, y]), y)


def test_sharpe_result_shares_the_estimates_interface_and_keeps_its_confidence_level() -> None:
    rng = np.random.default_rng(5)
    x = 0.01 + 0.04 * rng.standard_normal((400, 2))
    res = apt.sharpe_ratio(x, confidence_level=0.9)
    se = res.std_errors()
    np.testing.assert_allclose(res.tstats(), res.sharpe_ratios / se)
    np.testing.assert_allclose(res.conf_int()[:, 1] - res.sharpe_ratios, stats.norm.ppf(0.95) * se)
    np.testing.assert_allclose(
        res.conf_int(confidence_level=0.99)[:, 1] - res.sharpe_ratios, stats.norm.ppf(0.995) * se
    )
    assert list(res.to_frame().columns) == ["sharpe_ratio", "std_errors", "lower", "upper"]


def test_a_constant_series_is_refused_whatever_its_value() -> None:
    # The sample variance of most constants is rounding error, not zero.
    other = 0.04 * np.random.default_rng(0).standard_normal(241)
    for c in np.random.default_rng(1).uniform(-0.1, 0.1, 100):
        constant = np.full(241, c)
        with pytest.raises(ValueError, match="constant"):
            apt.sharpe_ratio(constant)
        with pytest.raises(ValueError, match="constant"):
            apt.sharpe_test(constant, other)


def test_one_kind_alone_gives_the_frame_with_t_statistics() -> None:
    res = apt.sharpe_ratio(0.005 + 0.04 * np.random.default_rng(0).standard_normal((120, 3)))
    assert {"tstats", "pvalues"} <= set(res.to_frame("robust").columns) & set(
        res.to_frame(confidence_level=0.9).columns
    )
