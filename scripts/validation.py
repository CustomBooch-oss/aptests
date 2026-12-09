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


def premia_size(reps: int = 2000) -> None:
    """premia_test size. (1) Kleibergen, Kong and Zhan (2023), section 3.1: one factor, T = 55,
    31 assets, factors held fixed (their Assumption 2): the exact versions keep their size and the
    chi-square versions of FAR and JGLS over-reject. (2) A traded factor drawn afresh in each sample
    and tested at its true mean: the i.i.d. methods, which condition on the factors, over-reject;
    the robust "ar" does not."""
    from scipy import stats as st

    from aptests.identification import _kleibergen

    rng = np.random.default_rng(21)
    t, n = 55, 31
    b = rng.uniform(0.5, 2.0, n)
    chol = np.linalg.cholesky(np.eye(n) + 0.09 * (a := rng.standard_normal((n, n))) @ a.T)
    f = rng.standard_normal((t, 1))
    f -= f.mean()
    exact = {"grs_far": 0, "jgls": 0, "fm_lm": 0}
    asym = {"far": 0, "jgls": 0, "fm_lm": 0}
    for _ in range(reps):
        r = 1.0 + 2.0 * b + f @ b[None, :] + rng.standard_normal((t, n)) @ chol.T
        for m in exact:
            exact[m] += apt.premia_test(r, f, [2.0], method=m).pvalue < 0.05
        s = _kleibergen(f, r[:, :-1] - r[:, -1:], np.array([2.0]))
        asym["far"] += st.chi2.sf(s["far"], n - 1) < 0.05
        asym["jgls"] += st.chi2.sf(s["far"] - s["gls_lm"], n - 2) < 0.05
        asym["fm_lm"] += st.chi2.sf(s["fm_lm"], 1) < 0.05
    print(f"Kleibergen-Kong-Zhan design, T={t}, N={n}, fixed factor, {reps} samples")
    print(
        "  exact:",
        {k: v / reps for k, v in exact.items()},
        " chi-square:",
        {k: v / reps for k, v in asym.items()},
    )
    for m, v in exact.items():
        check(0.035 < v / reps < 0.065, f"KKZ exact {m} size")
    check(asym["far"] / reps > 0.5 and asym["jgls"] / reps > 0.5, "KKZ chi-square FAR and JGLS over-reject")
    check(abs(asym["fm_lm"] - exact["fm_lm"]) / reps < 0.02, "KKZ FM-LM chi-square close to exact")

    methods = ("ar", "grs_far", "gls_lm", "jgls", "fm_lm", "jfm", "clr")
    b = rng.uniform(0.8, 1.3, 25)
    print(f"Traded factor (mean 0.005, sd 0.045), T=600, N=25, tested at its true mean, {reps // 2} samples")
    for fixed in (False, True):
        rej = dict.fromkeys(methods, 0)
        for _ in range(reps // 2):
            g = 0.005 + 0.045 * rng.standard_normal((600, 1))
            if fixed:
                g += 0.005 - g.mean()
            r = 0.001 + g @ b[None, :] + 0.02 * rng.standard_normal((600, 25))
            for m in methods:
                rej[m] += apt.premia_test(r, g, [0.005], method=m).pvalue < 0.05
        size = {m: v / (reps // 2) for m, v in rej.items()}
        print(f"  {'sample mean fixed at 0.005' if fixed else 'factor drawn afresh       '}: {size}")
        check(size["ar"] < 0.08, "AR size, traded factor")
        if fixed:
            check(all(v < 0.10 for v in size.values()), "i.i.d. methods with the factor mean fixed")
    print(f"  GLS-LM at T=4000, {reps // 4} samples:")
    for fixed in (False, True):
        rej = 0
        for _ in range(reps // 4):
            g = 0.005 + 0.045 * rng.standard_normal((4000, 1))
            if fixed:
                g += 0.005 - g.mean()
            r = 0.001 + g @ b[None, :] + 0.02 * rng.standard_normal((4000, 25))
            rej += apt.premia_test(r, g, [0.005], method="gls_lm").pvalue < 0.05
        print(f"    {'sample mean fixed' if fixed else 'drawn afresh     '}: {rej / (reps // 4):.3f}")


def factor_means_size(reps: int = 10000) -> None:
    """premia_test(..., factor_means="estimated") size with factors drawn afresh in each sample, at the
    true premia: traded factors (premium = mean) and non-traded ones (premium != mean), several T, N, K.
    The i.i.d. errors are normal with a random covariance; the betas spread around 1."""
    from aptests.identification import _premia

    methods = ("grs_far", "gls_lm", "jgls", "fm_lm")
    print(f"factor_means='estimated', factors drawn afresh, tested at the true premia, {reps} samples each")
    rng = np.random.default_rng(37)
    for t, n, k in ((120, 10, 1), (120, 25, 1), (240, 25, 2), (600, 25, 1), (600, 25, 3)):
        b = rng.uniform(0.5, 1.5, (n, k))
        chol = np.linalg.cholesky(0.0004 * (np.eye(n) + 0.05 * (a := rng.standard_normal((n, n))) @ a.T / n))
        sd = np.linspace(0.03, 0.05, k)
        for traded in (True, False):
            mu = np.full(k, 0.005)
            gamma = mu if traded else np.full(k, 0.002)
            rej = dict.fromkeys(methods, 0)
            for _ in range(reps):
                f = mu + sd * rng.standard_normal((t, k))
                r = 0.001 + (f - mu + gamma) @ b.T + rng.standard_normal((t, n)) @ chol.T
                rd = r[:, :-1] - r[:, -1:]
                for m in methods:
                    rej[m] += _premia(f, rd, gamma, m, 0, "estimated")[1] < 0.05
            size = {m: round(v / reps, 4) for m, v in rej.items()}
            print(f"  T={t}, N={n}, K={k}, {'traded    ' if traded else 'non-traded'}: {size}")
            check(all(0.035 < v < 0.065 for v in size.values()), f"factor_means size T={t} N={n} K={k}")


if __name__ == "__main__":
    spanning_size()
    jackknife_convergence()
    hj_size()
    premia_size()
    factor_means_size()
    print(f"{len(FAILED)} checks failed: {FAILED}" if FAILED else "all checks passed")
    sys.exit(1 if FAILED else 0)
