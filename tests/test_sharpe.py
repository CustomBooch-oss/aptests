from __future__ import annotations

import json
from pathlib import Path

import independent
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import aptests as apt

DATA = Path(__file__).parent / "data"
R = json.loads((DATA / "sharpe_reference.json").read_text())["cases"]


def _pair() -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(1, 301)
    x = 0.01 + 0.04 * np.sin(1.7 * t) + 0.02 * np.cos(0.31 * t**1.1)
    return x, 0.005 + 0.03 * np.sin(2.3 * t + 1) + 0.6 * x


def test_sharpe_test_matches_peerperformance_up_to_its_degrees_of_freedom() -> None:
    # PeerPerformance 2.4.1 sharpeTesting(x, y, control = list(hac = FALSE, ttype = 1)) on the same data gives
    # tstat -1.4747330855912413; it divides the variances by T - 1, which scales z by (T - 1) / T.
    res = apt.sharpe_test(*_pair(), fixed_b=False)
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
    assert "95% interval" in res.summary() and "\na " in res.summary()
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
    for frame, level in (
        (res.to_frame(), 0.9),
        (res.to_frame("robust"), 0.9),
        (res.to_frame(confidence_level=0.8), 0.8),
    ):
        np.testing.assert_array_equal(frame[["lower", "upper"]], res.conf_int(confidence_level=level))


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


def test_deflated_sharpe_gives_the_published_example() -> None:
    """Bailey and López de Prado (2014): 1,250 days, annual ratio 2.5, skewness -3, kurtosis 10, 100 trials
    whose annual ratios have variance 0.5."""
    from aptests.sharpe import _expected_maximum

    assert _expected_maximum(100) * np.sqrt(0.5 / 250) == pytest.approx(0.1132, abs=5e-5)
    # with a kurtosis of 1 plus the squared skewness the returns take two values, the low one 8.4% of the time
    x = np.where(np.random.default_rng(0).permutation(1250) < 105, 0.0, 1.0)
    x = (x - x.mean()) / x.std() + 2.5 / np.sqrt(250)
    assert stats.skew(x) == pytest.approx(-3, abs=0.005)
    got = apt.deflated_sharpe(x, 100, sharpe_variance=0.5 / 250)
    assert got.probabilities[0] == pytest.approx(0.9004, abs=2e-4)


@pytest.mark.parametrize("case", R, ids=lambda c: f"{c[0]}-{c[1]}")
def test_sharpe_ratio_and_deflated_sharpe_match_r(case: list) -> None:
    """SharpeR with sandwich; quantstrat, and PerformanceAnalytics with one trial."""
    name, column, sharpe, se, se_lags, auto, andrews, one, *many, given = case
    x = np.loadtxt(DATA / f"{name}_r2.csv", delimiter=",", ndmin=2)[:, column]
    for lags, expected, tol in (
        (0, se, 1e-11),
        (3, se_lags, 1e-11),
        ("auto", auto, 1e-11),
        ("andrews", andrews, 1e-7),
    ):
        got = apt.sharpe_ratio(x, lags=lags)
        assert got.sharpe_ratios[0] == pytest.approx(sharpe, rel=1e-11)
        assert got.std_errors()[0] == pytest.approx(expected, rel=tol)
    for trials, expected in zip((2, 50, 1000), many, strict=True):
        assert apt.deflated_sharpe(x, trials).probabilities[0] == pytest.approx(expected, abs=1e-11)
    assert apt.deflated_sharpe(x, 50, sharpe_variance=0.002).probabilities[0] == pytest.approx(
        given, abs=1e-11
    )
    assert apt.deflated_sharpe(x, 1).probabilities[0] == pytest.approx(one, abs=1e-11)


@pytest.mark.parametrize("seed", range(4))
def test_deflated_sharpe_equals_an_independent_version(seed: int) -> None:
    x = independent.panel(seed, 200, 3, 1)[0]
    got = apt.deflated_sharpe(x, 40)
    for i in range(3):
        best, probability = independent.deflated_sharpe(x[:, i], 40, 1 / 200)
        assert got.expected_maximum[i] == pytest.approx(best, rel=1e-12)
        assert got.probabilities[i] == pytest.approx(probability, rel=1e-10)
    alone = apt.deflated_sharpe(x, 1)
    assert (alone.expected_maximum == 0).all() and (alone.probabilities >= got.probabilities).all()


def test_with_the_minimum_periods_the_probability_is_95_percent() -> None:
    x = 0.01 + 0.03 * np.random.default_rng(0).standard_normal((150, 3))
    got = apt.deflated_sharpe(x, 10, sharpe_variance=0.002)
    z = stats.norm.ppf(got.probabilities) * np.sqrt((got.minimum_periods - 1) / 149)
    np.testing.assert_allclose(stats.norm.cdf(z), 0.95, rtol=1e-12)
    assert np.isinf(apt.deflated_sharpe(-x, 10).minimum_periods).all()


@pytest.mark.parametrize("trials", [1, 100])
def test_the_minimum_periods_allow_for_less_luck_in_a_longer_sample(trials: int) -> None:
    """Without the trials' variance the best by luck falls with T: a ratio below it can still be enough."""
    z = np.random.default_rng(0).standard_normal(100)
    x = 0.2 + (z - z.mean()) / z.std()
    got = apt.deflated_sharpe(x, trials)
    assert trials == 1 or got.expected_maximum[0] > got.sharpe_ratios[0]
    need = got.minimum_periods[0]
    spread = 1 - stats.skew(x) * 0.2 + (stats.kurtosis(x) + 2) / 4 * 0.2**2
    best = 0.0 if trials == 1 else independent.deflated_sharpe(x, trials, 1 / need)[0]
    assert stats.norm.cdf((0.2 - best) * np.sqrt((need - 1) / spread)) == pytest.approx(0.95, abs=1e-9)


def test_deflated_sharpe_takes_missing_values_and_refuses_bad_options() -> None:
    x = 0.03 * np.random.default_rng(0).standard_normal((100, 2))
    x[:10, 1] = np.nan
    got = apt.deflated_sharpe(pd.DataFrame(x, columns=["a", "b"]), 5, dropna=True)
    assert list(got.nobs) == [100, 90] and list(got.n_dropped) == [0, 10]
    assert "10 missing values dropped" in str(got) and list(got.to_frame().index) == ["a", "b"]
    for change, message in [
        ({"n_trials": 0}, "n_trials must be"),
        ({"n_trials": 5, "sharpe_variance": 0.0}, "sharpe_variance must be a positive number"),
    ]:
        with pytest.raises(ValueError, match=message):
            apt.deflated_sharpe(x[:, 0], **change)
    with pytest.raises(ValueError, match="takes only two values"):
        apt.deflated_sharpe(0.75 + np.where(np.arange(50) % 10 == 0, 3, -1 / 3), 5)
