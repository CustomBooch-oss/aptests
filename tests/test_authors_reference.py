"""aptests against the code of the methods' own authors (values in data/authors_reference.json), and
``factor_means="estimated"`` against the general GMM of statsmodels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import linalg, optimize
from statsmodels.regression.rolling import RollingOLS
from statsmodels.sandbox.regression.gmm import GMM

import aptests as apt
from aptests._bootstrap import block_lags
from aptests.identification import _clr_pvalue

REF = json.loads((Path(__file__).parent / "data" / "authors_reference.json").read_text(encoding="utf-8"))


def panel(seed: int, t: int, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns on ``n`` assets driven by four latent factors and ``k`` noisy observable factors."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((t, 4))
    r = 0.004 + 0.02 * v @ (0.5 + rng.standard_normal((4, n))) + 0.03 * rng.standard_normal((t, n))
    f = 0.005 + 0.03 * v @ rng.standard_normal((4, k)) + 0.02 * rng.standard_normal((t, k))
    return r, f


def _block_series() -> list[np.ndarray]:
    """AR(1) with five coefficients, an MA(2) and absolute t(4) draws, for T = 60 to 1000."""
    rng = np.random.default_rng(REF["block_lags"]["seed"])
    out = []
    for t in (60, 120, 240, 600, 1000):
        for phi in (0.0, 0.3, 0.6, 0.9, -0.4):
            e = rng.standard_normal(t + 100)
            x = np.zeros(t + 100)
            for i in range(1, t + 100):
                x[i] = phi * x[i - 1] + e[i]
            out.append(x[100:])
        e = rng.standard_normal(t + 2)
        out.append(e[2:] + 0.8 * e[1:-1] + 0.5 * e[:-2])
        out.append(np.abs(rng.standard_t(4, t)))
    return out


def _bhj_panel() -> tuple[np.ndarray, np.ndarray]:
    """Three factors that price 25 assets exactly and three useless ones, T = 600."""
    rng = np.random.default_rng(REF["bryzgalova_huang_julliard"]["seed"])
    t, n = 600, 25
    strong = np.array([0.008, 0.005, 0.004]) + np.array([0.045, 0.03, 0.03]) * rng.standard_normal((t, 3))
    b = rng.uniform(0.2, 1.6, (3, n))
    r = strong @ b + 0.02 * rng.standard_normal((t, n))
    return r, np.hstack([strong, 0.03 * rng.standard_normal((t, 3))])


@pytest.mark.parametrize(
    "case", REF["bryzgalova_huang_julliard"]["cases"], ids=lambda c: f"{c['weighting']}-psi{c['psi']:g}"
)
def test_bayesian_factor_selection_matches_the_code_of_bryzgalova_huang_and_julliard(case: dict) -> None:
    # Both are Markov chains of 20,000 draws: across seeds this one's probabilities move by up to 0.06
    # and its prices of risk by up to 0.003.
    r, f = _bhj_panel()
    res = apt.bryzgalova_huang_julliard(
        r, f, psi=case["psi"], weighting=case["weighting"], draws=20_000, rng=3
    )
    np.testing.assert_allclose(res.probabilities, case["probabilities"], atol=0.06)
    np.testing.assert_allclose(res.risk_prices, case["risk_prices"], atol=0.003)


def test_block_lengths_match_b_star_of_the_r_package_np() -> None:
    got = [block_lags(x[:, None]) + 1 for x in _block_series()]
    assert got == REF["block_lags"]["BstarCB_rounded"]


@pytest.mark.parametrize("case", REF["supervised_pca"], ids=lambda c: f"K{c['k']}-p{c['p']}-lags{c['lags']}")
def test_supervised_pca_matches_the_code_of_giglio_xiu_and_zhang(case: dict) -> None:
    r, f = panel(case["seed"], case["t"], case["n"], case["k"])
    res = apt.supervised_pca(r, f, n_components=case["p"], n_selected=case["selected"], lags=case["lags"])
    np.testing.assert_allclose(res.risk_premia, case["premia"], rtol=1e-9)
    np.testing.assert_allclose(np.diag(res.cov["robust"]), case["variance"], rtol=1e-9)
    np.testing.assert_allclose(res.sdf_weights[:5], case["sdf_weights_first_5"], rtol=1e-8)


@pytest.mark.parametrize("case", REF["fan_liao_yao"], ids=lambda c: f"T{c['t']}-N{c['n']}")
def test_fan_liao_yao_matches_the_code_of_its_authors_once_their_adjustments_are_undone(case: dict) -> None:
    t, n = case["t"], case["n"]
    rng = np.random.default_rng(case["seed"])
    f = 0.005 + 0.04 * rng.standard_normal((t, 3))
    u = rng.standard_normal((t, n))
    u[:, 1::2] += 0.5 * u[:, ::2]  # pairs of assets with correlated residuals
    r = f @ rng.uniform(0.5, 1.5, (3, n)) + 0.05 * u
    r[:, :2] += 0.03
    rate = np.sqrt(np.log(n) / t)
    level = 1.5 * (1 / np.sqrt(n) + rate) if n > 0.3 * t else 0.0  # theirs; the paper has c * rate
    res = apt.fan_liao_yao(r, f, threshold_c=level / rate, small_sample=False)
    # They divide the residual covariance by T - 4, the paper by T.
    adjust = (t - 4) / t
    assert (res.wald.statistic * np.sqrt(2 * n) + n) * adjust == pytest.approx(case["WaldTh"], rel=1e-10)
    # Their screen is 1.06 times the paper's and leaves out a = cc / T; their J0 has no factor sqrt(N).
    tstats = np.abs(res.tstats) * np.sqrt(adjust)
    passed = tstats > 1.06 * res.screening_threshold * np.sqrt(case["cc"] / t)
    assert (np.flatnonzero(passed) + 1).tolist() == case["S_hat"]
    assert np.sum(tstats[passed] ** 2) == pytest.approx(case["J"], rel=1e-10)


@pytest.mark.parametrize("case", REF["premia_test"], ids=lambda c: f"K{c['k']}-seed{c['seed']}")
def test_premia_tests_with_fixed_factors_match_the_code_of_kleibergen_and_zhan(case: dict) -> None:
    t, n, k = case["t"], case["n"], case["k"]
    r, f = panel(case["seed"], t, n, k)

    def far(premia: np.ndarray | list[float]) -> float:
        # They divide the residual covariance by T, aptests by T - K - 1; GRS-FAR also has its F scaling.
        res = apt.premia_test(r, f, premia, method="grs_far", factor_means="fixed")
        return res.statistic * t * (n - 1) / (t - k - n + 1)

    assert far(case["premia"]) == pytest.approx(case["far"], rel=1e-9)
    lm = apt.premia_test(r, f, case["premia"], method="gls_lm", factor_means="fixed").statistic
    assert lm * t / (t - k - 1) == pytest.approx(case["gls_lm"], rel=1e-9)
    starts = (np.zeros(k), apt.fama_macbeth(r, f).risk_premia[-k:])
    tight = {"xatol": 1e-10, "fatol": 1e-11, "maxiter": 4_000}
    lowest = min(optimize.minimize(far, x, method="Nelder-Mead", options=tight).fun for x in starts)
    assert lowest == pytest.approx(case["minimum"], rel=1e-9)
    if k == 1:

        def clr(s: float, lm: float, rank: float) -> float:
            return 0.5 * (s - rank + np.sqrt((s + rank) ** 2 - 4 * (s - lm) * rank))

        theirs = np.array([case["far"], case["gls_lm"], case["rank"]])
        res = apt.premia_test(r, f, case["premia"], method="clr", factor_means="fixed")
        assert res.statistic == pytest.approx(clr(*(theirs * (t - k - 1) / t)), rel=1e-9)
        # their p-value is simulated with 1,000,000 draws
        assert _clr_pvalue(clr(*theirs), case["rank"], n - 1) == pytest.approx(case["clr_pvalue"], abs=0.004)


@pytest.mark.parametrize("case", REF["premia_interval"], ids=lambda c: f"{c['method']}-{c['seed']}")
def test_premia_intervals_have_the_ends_found_with_the_code_of_kleibergen_and_zhan(case: dict) -> None:
    r, f = panel(case["seed"], case["t"], case["n"], 1)
    options = {"method": case["method"], "factor_means": "fixed"}
    intervals = np.asarray(apt.premia_interval(r, f, **options).intervals)
    ends = np.array(case["ends"])
    np.testing.assert_allclose(intervals[np.isfinite(intervals)], ends, rtol=1e-9)
    grid = np.r_[np.linspace(-1.0, 1.0, 81), np.linspace(-0.05, 0.05, 80)]
    inside = (np.searchsorted(ends, grid) % 2 == 1) != case["from_minus_infinity"]
    assert (np.isin(grid, apt.premia_confidence_set(r, f, grid, **options)) == inside).all()


@pytest.mark.parametrize("case", REF["kozak_nagel_santosh"], ids=lambda c: f"seed{c['seed']}")
def test_shrinkage_sdf_matches_the_code_of_kozak(case: dict) -> None:
    rng = np.random.default_rng(case["seed"])
    t, h = int(rng.choice([120, 300, 600])), int(rng.integers(4, 31))
    assert h == len(case["coefficients"])
    rng.choice(4)  # the generator of the stored cases drew kappa here
    f = 0.005 + 0.04 * rng.standard_normal((t, 3))
    r = f @ rng.uniform(-0.5, 1.5, (3, h)) + 0.02 * rng.standard_normal((t, h))
    kappa = case["kappa"]
    res = apt.kozak_nagel_santosh(r, kappa=[kappa, 1.01 * kappa])
    assert res.cross_validated_rsquared is not None
    assert res.cross_validated_rsquared[0] == pytest.approx(case["cv_rsquared"], rel=1e-9)
    res = apt.kozak_nagel_santosh(r, kappa=kappa)
    np.testing.assert_allclose(res.params, case["coefficients"], rtol=1e-8)
    np.testing.assert_allclose(res.std_errors(), case["std_errors"], rtol=1e-9)
    sparse = apt.kozak_nagel_santosh(r, kappa=kappa, n_factors=case["n_factors"])
    np.testing.assert_allclose(sparse.params, case["sparse_coefficients"], rtol=1e-8, atol=1e-12)


def test_weighted_chi_square_tail_matches_davies_in_the_r_package_compquadform() -> None:
    for case in REF["weighted_chi2_sf"]:
        assert apt.weighted_chi2_sf(case["x"], case["weights"]) == pytest.approx(case["davies"], abs=2e-9)


@pytest.mark.parametrize("case", REF["monotonicity_test"], ids=lambda c: f"seed{c['seed']}")
def test_monotonicity_test_matches_the_r_package_given_the_same_resamples(case: dict) -> None:
    rng = np.random.default_rng(case["seed"])
    t, n = case["t"], case["n"]
    x = np.linspace(0, rng.choice([0, 0.003, 0.008]), n) + 0.03 * rng.standard_normal((t, 1))
    x = x + 0.02 * rng.standard_normal((t, n))
    res = apt.monotonicity_test(x, method="patton_timmermann", lags=case["lags"], rng=case["seed"])
    assert res.pvalue == pytest.approx(
        (1 + 999 * case["pvalue"]) / 1000, abs=1e-12
    )  # theirs leaves out the +1


class _Pricing(GMM):
    """The moments of R_t = B(f_t - mu + gamma) + e_t and f_t = mu + v_t, with ``gamma`` given or a
    parameter. Nothing else: statsmodels derives the covariance, with the error in ``mu``."""

    def __init__(self, r: np.ndarray, f: np.ndarray, gamma: np.ndarray | None) -> None:
        self.r, self.f, self.gamma = r, f, gamma
        n, k = r.shape[1], f.shape[1]
        super().__init__(
            r[:, 0], f, None, k_moms=n * (k + 1) + k, k_params=n * k + k + (k if gamma is None else 0)
        )

    def momcond(self, params: np.ndarray) -> np.ndarray:
        n, k = self.r.shape[1], self.f.shape[1]
        b, mu, rest = np.split(params, [n * k, n * k + k])
        v = self.f - mu
        e = self.r - (v + (rest if self.gamma is None else self.gamma)) @ b.reshape(n, k).T
        return np.hstack([e, (e[:, :, None] * v[:, None, :]).reshape(len(e), -1), v])


def _j(r: np.ndarray, f: np.ndarray, gamma: np.ndarray | None) -> float:
    """The J statistic, weighted for errors with a constant covariance, as premia_test assumes."""
    t = len(r)
    x = np.column_stack([np.ones(t), f - f.mean(axis=0)])
    b = np.linalg.lstsq(x, r, rcond=None)[0]
    sigma, q = (e.T @ e / t for e in (r - x @ b, x[:, 1:]))
    weights = np.linalg.inv(linalg.block_diag(sigma, np.kron(sigma, q), q))
    start = np.concatenate([b[1:].T.ravel(), f.mean(axis=0), f.mean(axis=0) if gamma is None else []])
    gmm = _Pricing(r, f, gamma)
    params = gmm.fitgmm(start, weights=weights, optim_method="bfgs", optim_args={"disp": 0, "gtol": 1e-10})
    return float(t * gmm.gmmobjective(params, weights))


@pytest.mark.parametrize("k", [1, 2])
def test_estimated_factor_means_match_a_general_gmm_that_estimates_them(k: int) -> None:
    # The covariances are estimated at different betas, so they agree as T grows.
    t, n = 40_000, 4
    rng = np.random.default_rng(k)
    f = 0.5 + rng.standard_normal((t, k))
    r = 0.1 + f @ rng.uniform(0.3, 1.5, (k, n)) + 0.5 * rng.standard_normal((t, n))
    gamma = np.full(k, 0.5) + 0.02
    diffs = r[:, :-1] - r[:, -1:]
    j = _j(diffs, f, gamma)
    expected = {"far": j, "gls_lm": j - _j(diffs, f, None)}
    got = {}
    for means in ("estimated", "fixed"):
        far = apt.premia_test(r, f, gamma, method="grs_far", factor_means=means)  # type: ignore[arg-type]
        lm = apt.premia_test(r, f, gamma, method="gls_lm", factor_means=means)  # type: ignore[arg-type]
        n1, d2 = far.df
        got[means] = {"far": far.statistic * n1 * (t - k - 1) / d2, "gls_lm": lm.statistic}
    assert got["estimated"] == pytest.approx(expected, rel=0.005)
    assert min(got["fixed"][s] / expected[s] for s in expected) > 1.2  # the fixed-factor tests ignore it
    # JGLS tests the model at any premia, so the factor means do not matter: it equals the version with fixed
    # means, which is compared with the authors' code, and the smallest J.
    jgls = [
        apt.premia_test(r, f, gamma, method="jgls", factor_means=means).statistic  # type: ignore[arg-type]
        for means in ("estimated", "fixed")
    ]
    assert jgls[0] == pytest.approx(jgls[1], rel=1e-9)
    n -= 1  # the return differences
    assert jgls[0] * (t - k - 1) * (n - k) / (t - n) == pytest.approx(j - expected["gls_lm"], rel=0.005)


@pytest.mark.parametrize("k", [1, 2])
def test_fm_lm_with_estimated_factor_means_matches_a_wald_test_on_linearmodels_premia(k: int) -> None:
    # Its covariance counts the error in the factor means, but uses other betas: they agree as T grows.
    lm = pytest.importorskip("linearmodels.asset_pricing")
    t = 400_000
    rng = np.random.default_rng(k)
    f = 0.5 + rng.standard_normal((t, k))
    r = 0.1 + f @ rng.uniform(0.3, 1.5, (k, k + 3)) + 0.5 * rng.standard_normal((t, k + 3))
    res = lm.LinearFactorModel(r[:, :-1] - r[:, -1:], f, risk_free=False).fit(cov_type="robust")
    premia, cov = np.asarray(res.risk_premia), np.asarray(res.cov)[-k:, -k:]  # the premia come last
    away = 3 * np.sqrt(np.diag(cov))
    wald = away @ np.linalg.solve(cov, away)
    got = {
        means: apt.premia_test(r, f, premia + away, method="fm_lm", factor_means=means).statistic  # type: ignore[arg-type]
        * ((t - k - 1) * k / (t - 2 * k))
        for means in ("estimated", "fixed")
    }
    assert got["estimated"] == pytest.approx(wald, rel=0.015)
    assert got["fixed"] > 1.15 * wald  # it ignores that error, by how much depends on the betas
    if k == 1:
        sets = apt.premia_interval(r, f, method="fm_lm", factor_means="estimated").intervals
        ends = next(s for s in sets if s[0] < premia[0] < s[1])
        half = 1.959964 * away[0] / 3
        np.testing.assert_allclose(ends, [premia[0] - half, premia[0] + half], atol=0.015 * half)


def _weak_panel(seed: int, t: int, n: int, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """One factor whose betas are multiplied by ``strength``."""
    rng = np.random.default_rng([59, seed])
    f = 0.005 + 0.04 * rng.standard_normal((t, 1))
    b = strength * rng.uniform(0.3, 1.5, (1, n))
    return 0.002 + f @ b + 0.02 * rng.standard_normal((t, n)), f


@pytest.mark.parametrize("case", REF["clr"], ids=lambda c: f"T{c['t']}-N{c['n']}-strength{c['strength']}")
def test_clr_and_jgls_match_the_code_of_kleibergen_kong_and_zhan(case: dict) -> None:
    r, f = _weak_panel(case["seed"], case["t"], case["n"], case["strength"])
    jgls = apt.premia_test(r, f, [case["premium"]], method="jgls", factor_means="fixed")
    assert jgls.statistic == pytest.approx(case["jgls"], rel=1e-10)
    assert jgls.pvalue == pytest.approx(case["jgls_pvalue"], rel=1e-10)
    clr = apt.premia_test(r, f, [case["premium"]], method="clr", factor_means="fixed")
    assert clr.statistic == pytest.approx(case["clr"], rel=1e-10)
    # their p-value is simulated with 2,000,000 draws, and so are the ends, where it crosses 5%
    assert clr.pvalue == pytest.approx(case["clr_pvalue"], abs=0.0015)
    intervals = np.asarray(apt.premia_interval(r, f, method="clr", factor_means="fixed").intervals)
    ends = np.array(case["ends"])
    np.testing.assert_allclose(intervals[np.isfinite(intervals)], ends, rtol=0.01)
    grid = np.linspace(-1.0, 1.0, 81)
    grid = grid[[np.all(np.abs(g - ends) > 0.02 * np.abs(ends)) for g in grid]]
    inside = (np.searchsorted(ends, grid) % 2 == 1) != case["from_minus_infinity"]
    assert (
        np.isin(grid, apt.premia_confidence_set(r, f, grid, method="clr", factor_means="fixed")) == inside
    ).all()


def _linear_case(case: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    r, f = panel(case["seed"], case["t"], case["n"], 4)
    return r, f, {"lags": case["lags"], "fixed_b": False}


linear_models = pytest.mark.parametrize("case", REF["linear_models"], ids=lambda c: f"T{c['t']}-N{c['n']}")


@linear_models
def test_model_comparisons_match_the_code_of_kan_robotti_and_their_coauthors(case: dict) -> None:
    r, f, options = _linear_case(case)
    one, other, gross = f[:, :2], f[:, [0, 2, 3]], 1 + r
    for weighting, ref in case["rsquared"].items():
        for second, kind in ((other, "non_nested"), (f, "nested")):
            res = apt.rsquared_test(r, one, second, weighting=weighting, **options)
            assert res.statistic == pytest.approx(ref[kind], rel=1e-9)
        traded = [t.statistic for t in apt.traded_premia_test(r, f, weighting=weighting, **options)]
        assert traded == pytest.approx(np.square(case["traded"][weighting]), rel=1e-9)
    assert apt.sharpe_model_test(one, other, **options).statistic == pytest.approx(case["sharpe"], rel=1e-9)
    ref = case["hj"]
    for second, kind in ((other, "non_nested"), (f, "nested")):
        assert apt.hj_distance_test(gross, one, second, **options).statistic == pytest.approx(
            ref[kind], rel=1e-8
        )
    res = apt.hj_distance(gross, f, lags=case["lags"], bootstrap=0)
    assert res.distance == pytest.approx(ref["distance"], rel=1e-9)
    assert res.test.pvalue == pytest.approx(ref["limit_pvalue"], abs=1e-6)  # their integral stops at 1e-6
    assert res.params == pytest.approx(ref["params"], rel=1e-8)
    assert res.tstats("robust") == pytest.approx(ref["t_robust"], rel=1e-8)
    assert res.tstats("misspecification_robust") == pytest.approx(ref["t_misspecified"], rel=1e-8)
    boot = apt.hj_distance(gross, f, lags=case["lags"], bootstrap=199, rng=case["seed"])
    assert boot.test.pvalue == pytest.approx((1 + ref["bootstrap_at_least"]) / 200)


@linear_models
def test_the_fama_macbeth_bootstrap_matches_other_code_given_the_same_draws(case: dict) -> None:
    r, f, _ = _linear_case(case)
    res = apt.fama_macbeth(r, f, lags=case["lags"], bootstrap=199, rng=case["seed"])
    draws, ref = res.bootstrap_draws, case["fama_macbeth"]
    np.testing.assert_allclose(draws[:3], ref["first_draws"], rtol=1e-8)
    np.testing.assert_allclose(res.std_errors("bootstrap"), ref["std"], rtol=1e-8)
    # MATLAB's percentiles take the draws as the middles of their steps, NumPy's default does not
    ends = np.quantile(draws, [0.025, 0.975], axis=0, method="hazen")
    np.testing.assert_allclose(ends, ref["ends"], rtol=1e-8)


@linear_models
@pytest.mark.parametrize("kind", ["complete", "gaps"])
def test_harvey_liu_matches_the_authors_code_given_the_same_draws(case: dict, kind: str) -> None:
    r, f, _ = _linear_case(case)
    gaps = kind == "gaps"
    if gaps:
        r[: case["t"] // 3, 0] = np.nan
        r[-30:, 3] = np.nan
    for method, ref in case["harvey_liu"][kind].items():
        res = apt.harvey_liu(
            r,
            f,
            baseline=["factor_0"] if gaps else (),
            method=method,
            unbalanced=gaps,
            lags=case["lags"],
            bootstrap=199,
            rng=case["seed"],
        )
        np.testing.assert_allclose(list(res.steps[0].values()), ref["statistics"], rtol=1e-8)
        # they count the draws below the statistic and divide by 199
        np.testing.assert_allclose(list(res.single_pvalues[0].values()), (1 + np.array(ref["below"])) / 200)
        assert res.pvalues[0] == pytest.approx((1 + ref["below_multiple"]) / 200)


@linear_models
def test_out_of_sample_matches_lettau_and_pelgers_code_and_statsmodels(case: dict) -> None:
    r, f, _ = _linear_case(case)
    t, window = case["t"], case["t"] // 2
    res = apt.out_of_sample(r, {"model": f}, window=window)
    assert res.sharpe_ratios[0] == pytest.approx(case["sharpe_out_of_sample"], rel=1e-9)
    betas = np.stack(
        [RollingOLS(y, sm.add_constant(f), window).fit().params[window - 1 : -1, 1:] for y in r.T], axis=1
    )
    means = np.array([f[i - window : i].mean(axis=0) for i in range(window, t)])
    out, size = r[window:], np.sum(r[window:] ** 2)
    error = out - np.einsum("tnk,tk->tn", betas, f[window:])
    assert res.total_rsquared[0] == pytest.approx(1 - np.sum(error**2) / size, rel=1e-9)
    assert res.rms_alphas[0] == pytest.approx(np.sqrt(np.mean(error.mean(axis=0) ** 2)), rel=1e-9)
    error = out - np.einsum("tnk,tk->tn", betas, means)
    assert res.predictive_rsquared[0] == pytest.approx(1 - np.sum(error**2) / size, rel=1e-9)


@pytest.mark.parametrize(
    "case", [c for c in REF["linear_models"] if "latent_sharpe" in c], ids=lambda c: c["t"]
)
def test_omitted_factor_check_matches_the_authors_portfolio_of_latent_factors(case: dict) -> None:
    r, f, _ = _linear_case(case)
    res = apt.omitted_factor_check(r, f, n_components=3, n_selected=12)
    assert res.latent_sharpe == pytest.approx(case["latent_sharpe"], rel=1e-9)


def _mcs_losses(seed: int) -> np.ndarray:
    """Seven models' losses with a common shock and autocorrelation (as generated for the arch run)."""
    rng = np.random.default_rng(seed)
    t, k = 400, 7
    e = rng.standard_normal((t, k)) + rng.standard_normal((t, 1))
    for i in range(1, t):
        e[i] += 0.4 * e[i - 1]
    return 1 + np.array([0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12]) + 0.3 * e


@pytest.mark.parametrize(
    "case", REF["model_confidence_set"]["cases"], ids=lambda c: f"{c['method']}-{c['block_size']}"
)
def test_model_confidence_set_equals_arch_given_the_same_bootstrap_draws(case: dict) -> None:
    ref = REF["model_confidence_set"]
    res = apt.model_confidence_set(
        _mcs_losses(ref["seed"]),
        method="range" if case["method"] == "r" else "max",
        bootstrap=ref["reps"],
        lags=case["block_size"] - 1,
        rng=case["seed"],
        confidence_level=0.9,  # arch was run with size 0.1
    )
    np.testing.assert_allclose(res.pvalues, case["pvalues"], atol=1e-12)
    assert [res.names.index(n) for n in res.included] == case["included"]
