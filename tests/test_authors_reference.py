"""aptests against the code of the methods' own authors (values in data/authors_reference.json), and
``factor_means="estimated"`` against the general GMM of statsmodels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from statsmodels.sandbox.regression.gmm import GMM

import aptests as apt
from aptests._bootstrap import block_lags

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


@pytest.mark.parametrize("case", REF["premia_test"], ids=lambda c: f"K{c['k']}")
def test_premia_tests_with_fixed_factors_match_the_code_of_kleibergen_and_zhan(case: dict) -> None:
    t, n, k = case["t"], case["n"], case["k"]
    r, f = panel(case["seed"], t, n, k)
    far = apt.premia_test(r, f, case["premia"], method="grs_far", factor_means="fixed").statistic
    lm = apt.premia_test(r, f, case["premia"], method="gls_lm", factor_means="fixed").statistic
    # They divide the residual covariance by T, aptests by T - K - 1; GRS-FAR also has its F scaling.
    assert far * t * (n - 1) / (t - k - n + 1) == pytest.approx(case["far"], rel=1e-9)
    assert lm * t / (t - k - 1) == pytest.approx(case["gls_lm"], rel=1e-9)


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
    betas = np.linalg.lstsq(np.column_stack([np.ones(len(f)), f]), r, rcond=None)[0][1:].T
    start = np.concatenate([betas.ravel(), f.mean(axis=0), f.mean(axis=0) if gamma is None else []])
    fit = _Pricing(r, f, gamma).fit(
        start, maxiter=5, optim_method="bfgs", optim_args={"disp": 0}, wargs={"centered": True}
    )
    return float(fit.jtest()[0])


@pytest.mark.parametrize("k", [1, 2])
def test_estimated_factor_means_match_a_general_gmm_that_estimates_them(k: int) -> None:
    # GMM is robust to heteroskedasticity and premia_test assumes none, so they agree as T grows.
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
    assert got["estimated"] == pytest.approx(expected, rel=0.05)
    assert min(got["fixed"][s] / expected[s] for s in expected) > 1.2  # the fixed-factor tests ignore it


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
