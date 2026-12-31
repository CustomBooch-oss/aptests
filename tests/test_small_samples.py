"""The corrections for short samples that are the defaults: what they are, how to get the published version,
and that they keep the size the published version loses."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import stats

import aptests as apt


def _panel(seed: int = 0, t: int = 120, n: int = 25, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    f = 0.005 + 0.04 * rng.standard_normal((t, k))
    return f @ rng.uniform(0.5, 1.5, (k, n)) + 0.02 * rng.standard_normal((t, n)), f


R, F = _panel()

WALD: list[Any] = [
    lambda **o: apt.grs(R, F, robust=True, **o),
    lambda **o: apt.huberman_kandel(R[:, :5], F, robust=True, **o),
    lambda **o: apt.csrt(R, F, robust=True, **o),
    lambda **o: apt.sdf_gmm(R, F, **o).test,
    lambda **o: apt.premia_test(R, F, [0.005], **o),
    lambda **o: apt.traded_premia_test(R, F, **o)[0],
    lambda **o: apt.sharpe_test(R[:, 0], R[:, 1], **o),
    lambda **o: apt.rsquared_test(R, F, R[:, :1] + F, **o),
]


@pytest.mark.parametrize("call", WALD)
@pytest.mark.parametrize("lags", [0, 3])
def test_wald_tests_take_the_fixed_b_distribution_unless_told_otherwise(call: Any, lags: int) -> None:
    default, published = call(lags=lags), call(lags=lags, fixed_b=False)
    assert default == call(lags=lags, fixed_b=True) and default.distribution == "fixed-b"
    assert published.distribution in ("chi2", "normal") and published.statistic == default.statistic
    assert default.pvalue > published.pvalue


def test_without_lags_the_fixed_b_distribution_is_hotellings() -> None:
    res = apt.grs(R, F, robust=True)
    left = 95 - F.shape[1]  # the factors take a degree of freedom each
    assert res.pvalue == pytest.approx(stats.f.sf(res.statistic * left / (25 * 120), 25, left), rel=1e-12)


@pytest.mark.parametrize("call", WALD[:4])
@pytest.mark.filterwarnings("ignore:lags='andrews' has no fixed-b")
def test_andrews_lags_have_no_number_so_the_limit_is_used(call: Any) -> None:
    assert call(lags="andrews") == call(lags="andrews", fixed_b=False)
    with pytest.raises(ValueError, match="fixed_b=True"):
        call(lags="andrews", fixed_b=True)


def test_the_premia_of_the_interval_are_those_the_default_test_accepts() -> None:
    (low, high), *_ = apt.premia_interval(R, F).intervals
    assert apt.premia_test(R, F, [low]).pvalue == pytest.approx(0.05, abs=1e-5)
    assert apt.premia_test(R, F, [high]).pvalue == pytest.approx(0.05, abs=1e-5)
    (a, b), *_ = apt.premia_interval(R, F, fixed_b=False).intervals
    assert low < a < b < high  # the published interval is too short


@pytest.mark.parametrize(
    "call",
    [
        lambda **o: apt.rank_test(R, F, **o),
        lambda **o: apt.beta_test(R, F, robust=True, **o)[0],
        lambda **o: apt.hj_distance(1.003 + R, F, **o).test,
        lambda **o: apt.pesaran_cd(R, F, **o),
    ],
)
def test_the_bootstrap_is_the_default_where_no_formula_keeps_the_size(call: Any) -> None:
    default = call(rng=0)
    assert default == call(rng=0, bootstrap=999) and "999 draws" in default.distribution
    published = call(bootstrap=0)
    assert "bootstrap" not in published.distribution and published.statistic == default.statistic


@pytest.mark.parametrize("name", ["rank_test", "beta_test", "hj_distance"])
def test_andrews_lags_give_no_block_length_so_no_bootstrap(name: str) -> None:
    options = {"robust": True} if name == "beta_test" else {}
    res = getattr(apt, name)(R + 1.003 * (name == "hj_distance"), F, lags="andrews", **options)
    test = res[0] if name == "beta_test" else getattr(res, "test", res)
    assert "bootstrap" not in test.distribution
    with pytest.raises(ValueError, match="integer number of lags"):
        getattr(apt, name)(R + 1.003 * (name == "hj_distance"), F, lags="andrews", bootstrap=99, **options)


def test_the_published_cd_test_has_no_bootstrap() -> None:
    assert apt.pesaran_cd(R, F, robust=False).distribution == "normal"
    with pytest.raises(ValueError, match="robust=True"):
        apt.pesaran_cd(R, F, robust=False, bootstrap=99)


def test_sums_of_squares_are_compared_with_a_chi_square_of_the_same_variance() -> None:
    res, normal = apt.pesaran_yamagata(R, F), apt.pesaran_yamagata(R, F, small_sample=False)
    assert res.statistic == normal.statistic and normal.pvalue == pytest.approx(stats.norm.sf(res.statistic))
    (df,) = res.df
    x = stats.chi2(df)
    assert res.pvalue == pytest.approx(x.sf(x.mean() + res.statistic * x.std()), rel=1e-12)
    # uncorrelated assets: a sum of N squared t-statistics, whose variance the degrees of freedom match
    alone = apt.pesaran_yamagata(R, F, threshold_p=1e-12)
    v = 120 - 1 - 1
    t2 = stats.f(1, v)
    assert alone.df[0] == pytest.approx(2 * 25 * t2.mean() ** 2 / t2.var(), rel=1e-9)


def _rate(run: Any, samples: int) -> np.ndarray:
    return np.mean([run(s) for s in range(samples)], axis=0)


def test_the_defaults_keep_the_size_the_published_tests_lose() -> None:
    def run(seed: int) -> list[bool]:
        r, f = _panel(seed)
        calls = [
            lambda **o: apt.grs(r, f, robust=True, **o),
            lambda **o: apt.sdf_gmm(r, f, **o).test,
            lambda **o: apt.premia_test(r, f, [f.mean()], factor_means="fixed", **o),
        ]
        return [c(**o).pvalue < 0.05 for c in calls for o in ({}, {"fixed_b": False})]

    rate = _rate(run, 400)
    assert (rate[::2] < 0.09).all() and (rate[1::2] > 0.18).all(), rate


def test_the_bootstrap_rank_and_hj_tests_keep_their_size_with_many_assets() -> None:
    def run(seed: int) -> list[bool]:
        r, f = _panel(seed)
        useless = 0.04 * np.random.default_rng([seed, 1]).standard_normal((120, 1))
        return [
            apt.rank_test(r, useless, bootstrap=199, rng=0).pvalue < 0.05,
            apt.rank_test(r, useless, bootstrap=0).pvalue < 0.05,
            apt.hj_distance(1.003 + r, f, bootstrap=199, rng=0).test.pvalue < 0.05,
            apt.hj_distance(1.003 + r, f, bootstrap=0).test.pvalue < 0.05,
        ]

    rate = _rate(run, 300)
    assert rate[0] < 0.1 and rate[1] > 0.5 and rate[2] < 0.08 and rate[3] > 0.15, rate


def test_feng_giglio_xiu_counts_the_assets_own_noise() -> None:
    def run(seed: int) -> list[bool]:
        rng = np.random.default_rng(seed)
        controls = 0.005 + 0.04 * rng.standard_normal((240, 5))
        r = controls @ rng.normal(1, 0.3, (5, 25)) + 0.02 * rng.standard_normal((240, 25))
        noise = 0.04 * rng.standard_normal((240, 1))  # the assets do not move with it
        args = {"penalty": (1e-6, 1e-6, 1e-6), "rng": 0}
        new = apt.feng_giglio_xiu(r, noise, controls, **args)
        old = apt.feng_giglio_xiu(r, noise, controls, small_sample=False, **args)
        assert new.params[0] == old.params[0] and new.std_errors()[0] > old.std_errors()[0]
        return [new.pvalues()[0] < 0.05, old.pvalues()[0] < 0.05]

    new, old = _rate(run, 200)
    assert new < 0.1 and old > 0.4, (new, old)


def test_the_results_of_beta_test_are_a_tuple_with_names_and_a_table() -> None:
    import pickle

    pd = pytest.importorskip("pandas")
    r, f = _panel(k=2)
    res = apt.beta_test(r, pd.DataFrame(f, columns=["Mkt", "SMB"]))
    first, second = res
    assert isinstance(res, tuple) and res[1] is second and len(res) == 2
    assert res.names == ["Mkt", "SMB"]
    assert res.pvalues.tolist() == [first.pvalue, second.pvalue]
    assert res.statistics.tolist() == [first.statistic, second.statistic]
    assert str(res) == f"{first}\n{second}"
    table = res.to_frame()
    assert list(table.index) == res.names and table["pvalue"].tolist() == res.pvalues.tolist()
    assert pickle.loads(pickle.dumps(res)) == res


def test_advise_asks_whether_the_factors_are_traded() -> None:
    with pytest.warns(FutureWarning, match="traded"):
        silent = apt.advise(R, F)
    assert silent == apt.advise(R, F, traded=True)


@pytest.mark.parametrize("method", ["jfm", "clr"])
def test_methods_that_take_the_factor_means_as_fixed_say_so(method: Any) -> None:
    with pytest.warns(UserWarning, match="rejects the true premium too often"):
        apt.premia_test(R, F, [0.005], method=method)
