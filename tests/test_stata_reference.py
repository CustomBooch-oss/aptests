"""aptests against Stata's ranktest and rwolf2 (values in data/stata_reference.json, made by
scripts/stata_reference.py, which takes the panels from here)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import aptests as apt
from aptests import _bootstrap

FILE = Path(__file__).parent / "data" / "stata_reference.json"
REF = json.loads(FILE.read_text()) if FILE.exists() else {"ranktest": [], "rwolf2": []}


def rank_panel(seed: int, t: int, n: int, k: int, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Autocorrelated and heteroskedastic errors; ``strength`` multiplies the betas of the last factor."""
    rng = np.random.default_rng([51, seed])
    f = 0.005 + 0.04 * rng.standard_normal((t, k))
    b = rng.uniform(0.3, 1.5, (k, n))
    b[-1] *= strength
    e = 0.02 * rng.standard_t(5, (t, n)) * (1 + 75 * np.abs(f[:, :1]))
    for i in range(1, t):
        e[i] += 0.3 * e[i - 1]
    return 0.003 + f @ b + e, f


def alpha_panel(seed: int, t: int, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Correlated errors; the first three alphas are not zero."""
    rng = np.random.default_rng([52, seed])
    f = 0.005 + 0.04 * rng.standard_normal((t, k))
    a = np.r_[0.012, -0.009, 0.006, np.zeros(n - 3)]
    e = 0.02 * rng.standard_t(5, (t, n)) + 0.01 * rng.standard_normal((t, 1))
    return a + f @ rng.uniform(0.3, 1.5, (k, n)) + e, f


@pytest.mark.parametrize(
    "case", REF["ranktest"], ids=lambda c: f"T{c['t']}-N{c['n']}-K{c['k']}-lags{c['lags']}"
)
def test_rank_test_matches_ranktest_in_stata(case: dict) -> None:
    r, f = rank_panel(case["seed"], case["t"], case["n"], case["k"], case["strength"])
    out = apt.rank_test(r, f, intercept=case["intercept"], lags=case["lags"], bootstrap=0)
    assert out.statistic == pytest.approx(case["statistic"], rel=1e-9)
    assert out.pvalue == pytest.approx(case["pvalue"], rel=1e-7, abs=1e-300)
    assert out.df == (case["df"],)


@pytest.mark.parametrize(
    "case", REF["rwolf2"], ids=lambda c: f"T{c['t']}-N{c['n']}-K{c['k']}-{c['alternative']}"
)
def test_romano_wolf_equals_rwolf2_in_stata_given_the_same_resamples(
    case: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    r, f = alpha_panel(case["seed"], case["t"], case["n"], case["k"])
    counts = np.array([[int(c) for c in row] for row in case["counts"]], dtype=float)
    assert (counts.sum(axis=1) == len(r)).all()
    resamples = SimpleNamespace(counts=lambda: iter([counts]))
    monkeypatch.setattr(_bootstrap, "Resamples", lambda *args: resamples)
    out = apt.romano_wolf(
        r, f if case["k"] else None, alternative=case["alternative"], bootstrap=len(counts), rng=0
    )
    np.testing.assert_allclose(out.pvalues, case["pvalues"], atol=1e-12)
    np.testing.assert_allclose(out.single_pvalues, case["single_pvalues"], atol=1e-12)
