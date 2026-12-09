"""Full-size simulations behind the figures in README.md ("How it is checked").

Slow (several minutes); the test suite runs smaller versions. Run: python scripts/validation.py
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import stats

import aptests as apt

FAILED: list[str] = []


def check(ok: bool, what: str) -> None:
    """Record a figure outside its band; bands are several Monte Carlo standard errors wide."""
    if not ok:
        FAILED.append(what)
        print(f"  FAILED: {what}")


def spanning_size(reps: int = 20_000) -> None:
    rng = np.random.default_rng(1)
    t, k, n = 20, 2, 3
    chol = np.linalg.cholesky(np.full((n, n), 0.3) + 0.7 * np.eye(n))
    tests = {"F1": apt.kan_zhou_f1, "F2": apt.kan_zhou_f2, "HK": apt.huberman_kandel, "KM": apt.kempf_memmel}
    p: dict[str, list[float]] = {name: [] for name in tests}
    for _ in range(reps):
        f = 0.01 + 0.05 * rng.standard_normal((t, k))
        b = rng.uniform(-0.5, 1.5, (k - 1, n))
        r = f @ np.vstack([b, 1 - b.sum(axis=0)]) + 0.03 * rng.standard_normal((t, n)) @ chol.T
        for name, test in tests.items():
            p[name].append(test(r, f).pvalue)
    print(f"Spanning tests, T={t}, K={k}, N={n}, {reps} null samples")
    for name, values in p.items():
        v = np.asarray(values)
        ks = stats.kstest(v, "uniform").pvalue
        print(f"  {name}: reject 5% {np.mean(v < 0.05):.4f}  10% {np.mean(v < 0.10):.4f}  KS p {ks:.3f}")
        check(0.04 < np.mean(v < 0.05) < 0.06 and ks > 0.001, f"{name} size")


def jackknife_convergence() -> None:
    print("GLS two-pass, misspecified model: jackknife SE / analytic SE")
    for t in (500, 2000, 6000):
        rng = np.random.default_rng(5)
        f = 0.006 + 0.045 * rng.standard_normal((t, 2))
        r = (
            0.01 * rng.standard_normal(10)
            + f @ rng.uniform(0.3, 1.5, (2, 10))
            + 0.03 * rng.standard_normal((t, 10))
        )
        full = apt.fama_macbeth(r, f, weighting="gls")
        keep = np.ones(t, dtype=bool)
        loo = []
        for i in range(t):
            keep[i] = False
            loo.append(apt.fama_macbeth(r[keep], f[keep], weighting="gls").risk_premia)
            keep[i] = True
        d = np.asarray(loo) - np.mean(loo, axis=0)
        jk = np.sqrt(np.diag((t - 1) / t * d.T @ d))
        mis = np.round(jk / full.std_errors("misspecification_robust"), 4)
        rob = np.round(jk / full.std_errors("robust"), 3)
        print(f"  T={t}: vs misspecification_robust {mis}  vs robust {rob}")
        check(bool(np.all(np.abs(mis - 1) < 20 / t)), f"jackknife T={t}")


def hj_size(reps: int = 2000) -> None:
    rng = np.random.default_rng(12)
    mu, sd, lam0, lam1 = 0.01, 0.05, 1.0, -3.0
    e_m, e_mf = lam0 + lam1 * mu, lam0 * mu + (sd**2 + mu**2) * lam1
    print(f"Jagannathan-Wang HJ test, correct linear SDF, N=8, {reps} samples")
    for t in (600, 3000):
        p = []
        for _ in range(reps):
            b = rng.uniform(0.5, 1.5, 8)
            f = mu + sd * rng.standard_normal((t, 1))
            r = (1 - e_mf * b) / e_m + f @ b[None, :] + 0.03 * rng.standard_normal((t, 8))
            p.append(apt.hj_distance(r, f).test.pvalue)
        v = np.asarray(p)
        ks = stats.kstest(v, "uniform").pvalue
        print(f"  T={t}: reject 5% {np.mean(v < 0.05):.4f}  10% {np.mean(v < 0.10):.4f}  KS p {ks:.3f}")
        if t == 3000:
            check(0.035 < np.mean(v < 0.05) < 0.07, f"HJ size T={t}")


if __name__ == "__main__":
    spanning_size()
    jackknife_convergence()
    hj_size()
    print(f"{len(FAILED)} checks failed: {FAILED}" if FAILED else "all checks passed")
    sys.exit(1 if FAILED else 0)
