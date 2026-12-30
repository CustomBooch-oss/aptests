"""The bootstraps of rank_test and romano_wolf against the same steps in other packages (values in
data/bootstrap_reference.json, made by scripts/bootstrap_reference.py, which takes the panels from here)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import aptests as apt
from aptests import _bootstrap

FILE = Path(__file__).parent / "data" / "bootstrap_reference.json"
REF = json.loads(FILE.read_text()) if FILE.exists() else {"rank_test": [], "romano_wolf": []}
DRAWS, SEED = 199, 7


def rank_panel(seed: int, t: int, n: int, k: int, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Heteroskedastic errors; ``strength`` multiplies the betas of the last factor."""
    rng = np.random.default_rng([56, seed])
    f = 0.005 + 0.04 * rng.standard_normal((t, k))
    b = rng.uniform(0.3, 1.5, (k, n))
    b[-1] *= strength
    return 0.003 + f @ b + 0.02 * rng.standard_t(5, (t, n)) * (1 + 10 * np.abs(f[:, :1])), f


def block_panel(seed: int, t: int, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Autocorrelated errors; the first three alphas are not zero."""
    rng = np.random.default_rng([55, seed])
    f = 0.005 + 0.04 * rng.standard_normal((t, k))
    e = 0.02 * rng.standard_t(5, (t, n)) + 0.01 * rng.standard_normal((t, 1))
    for i in range(1, t):
        e[i] += 0.4 * e[i - 1]
    return np.r_[0.012, -0.009, 0.006, np.zeros(n - 3)] + f @ rng.uniform(0.3, 1.5, (k, n)) + e, f


@pytest.mark.parametrize("case", REF["rank_test"], ids=lambda c: f"T{c['t']}-K{c['k']}-lags{c['lags']}")
def test_rank_test_bootstrap_matches_rrpack_and_ranktest(case: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    r, f = rank_panel(case["seed"], case["t"], case["n"], case["k"], case["strength"])
    seen = []
    pvalue = _bootstrap.pvalue
    monkeypatch.setattr(_bootstrap, "pvalue", lambda stat, draws: seen.append(draws) or pvalue(stat, draws))
    out = apt.rank_test(
        r, f, intercept=case["intercept"], lags=case["lags"], bootstrap=len(case["draws"]), rng=SEED
    )
    assert out.statistic == pytest.approx(case["statistic"], rel=1e-9)
    np.testing.assert_allclose(seen[0], case["draws"], rtol=1e-9)
    reached = np.sum(np.array(case["draws"]) >= case["statistic"])
    assert out.pvalue == pytest.approx((1 + reached) / (1 + len(case["draws"])), abs=1e-12)


@pytest.mark.parametrize("case", REF["romano_wolf"], ids=lambda c: f"T{c['t']}-K{c['k']}-lags{c['lags']}")
def test_romano_wolf_with_lags_matches_arch_statsmodels_and_stepwisetest(case: dict) -> None:
    r, f = block_panel(case["seed"], case["t"], case["n"], case["k"])
    out = apt.romano_wolf(
        r,
        f if case["k"] else None,
        lags=case["lags"],
        alternative=case["alternative"],
        bootstrap=DRAWS,
        rng=SEED,
    )
    np.testing.assert_allclose(out.single_pvalues, (1 + np.array(case["reached"])) / (DRAWS + 1), atol=1e-12)
    # StepwiseTest does not count the sample itself among the draws, and rejects at (m + 1/2) / 199
    reached = np.rint(out.pvalues * (DRAWS + 1) - 1)
    assert [None if m == DRAWS else int(m) for m in reached] == case["first_rejected"]
