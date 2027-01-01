"""Full-size simulations behind the figures in docs/validation.md and the guides.

Slow (hours in all); the test suite runs smaller versions. Run: python scripts/validation.py, or name the
checks to run, such as python scripts/validation.py spanning_size hj_size (the weekly workflow runs each
check in its own job). Every check has fixed seeds, so the same number of samples gives the same figures.
Set APTESTS_WORKERS to spread the samples of the checks that use ``samples`` over that many processes; each
of those samples has its own random generator, so the figures do not depend on the number of processes.
APTESTS_REPS replaces every check's number of samples (tests/test_scripts.py runs them all with 2).
"""

from __future__ import annotations

import inspect
import os
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any

import numpy as np
from scipy import optimize, signal, stats

import aptests as apt

FAILED: list[str] = []
WORKERS = int(os.environ.get("APTESTS_WORKERS", "1"))


def samples(fn: Callable[..., Any], reps: int, seed: int, *args: Any) -> list[Any]:
    """``fn(rng, *args)`` for ``reps`` samples, sample i with the generator ``default_rng([seed, i])``,
    in WORKERS processes."""
    jobs = [(fn, seed, i, args) for i in range(reps)]
    if WORKERS <= 1:
        return [_sample(job) for job in jobs]
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")  # one thread per process
    # New processes read that; forked ones, the default on Linux, would keep the threads numpy started with,
    # far more than there are cores: some checks then took hours instead of minutes.
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        return list(pool.map(_sample, jobs, chunksize=max(1, reps // (8 * WORKERS))))


def _sample(job: tuple[Callable[..., Any], int, int, tuple[Any, ...]]) -> Any:
    fn, seed, i, args = job
    return fn(np.random.default_rng([seed, i]), *args)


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


def _robust_sample(rng: np.random.Generator, t: int, n: int, k: int) -> list[bool]:
    f = 0.005 + 0.04 * rng.standard_normal((t, k))
    r = f @ rng.dirichlet(np.ones(k), n).T + 0.02 * rng.standard_normal((t, n))
    return [
        test(r, f, robust=True, fixed_b=fixed_b).pvalue < 0.05
        for test in (apt.grs, apt.huberman_kandel)
        for fixed_b in (False, None)
    ]


def robust_wald_size(reps: int = 5_000) -> None:
    """Size at 5% of the robust Wald tests of alphas (N restrictions) and of spanning (2N), as published and
    by default: the more restrictions and factors, the more is left of the over-rejection."""
    cases = ((120, 25, 1), (120, 25, 3), (120, 25, 5), (240, 25, 3), (600, 25, 3), (120, 5, 3), (240, 5, 3))
    for t, n, k in cases:
        rate = np.mean(samples(_robust_sample, reps, 211, t, n, k), axis=0)
        print(f"T={t}, N={n}, K={k}, {reps} samples, published and default, at 5%:", flush=True)
        print("  grs {:.4f}  {:.4f}   huberman_kandel {:.4f}  {:.4f}".format(*rate), flush=True)
        check(bool(rate[1] < 0.08 or k * n > 60), f"robust GRS size (T={t}, N={n}, K={k})")
        check(bool(rate[3] < 0.1 or 2 * n > t / 10), f"robust spanning size (T={t}, N={n}, K={k})")


def _several_factors_sample(rng: np.random.Generator, t: int, k: int) -> list[bool]:
    n = 25
    f = 0.005 + 0.04 * rng.standard_normal((t, k))
    noise = 0.02 * rng.standard_normal((t, n))
    r = f @ rng.uniform(0.3, 1.4, (k, n)) + noise
    benchmarks = f + 0.003
    funds = benchmarks @ rng.dirichlet(np.ones(k), n).T + noise
    wrong = funds + 0.01 * rng.standard_normal(n)
    tests = [apt.grs(r, f), apt.csrt(r, f), apt.grs(r, f, robust=True), apt.csrt(r, f, robust=True)]
    tests += [apt.sdf_gmm(r, f).test]
    tests += [
        apt.huberman_kandel(x, benchmarks, robust=robust) for x in (funds, wrong) for robust in (False, True)
    ]
    return [test.pvalue < 0.05 for test in tests]


def several_factors_size(reps: int = 10_000) -> None:
    """Size at 5% of the joint tests with one and with six factors and 25 assets priced exactly, by default;
    for spanning also the power when the alphas of the funds have a standard deviation of 1% a month."""
    names = (
        "grs",
        "csrt",
        "grs robust",
        "csrt robust",
        "sdf_gmm",
        "hk",
        "hk robust",
        "hk power",
        "hk robust power",
    )
    for t, k in ((60, 1), (60, 6), (80, 6), (120, 6), (240, 6)):
        rate = np.mean(samples(_several_factors_sample, reps, 223, t, k), axis=0)
        print(f"T={t}, N=25, K={k}, {reps} samples, rejections at 5%:", flush=True)
        print("  " + "  ".join(f"{name} {x:.4f}" for name, x in zip(names, rate, strict=True)), flush=True)
        check(
            bool((np.abs(rate[[0, 1, 5]] - 0.05) < 0.015).all()),
            f"size of the F tests and csrt (T={t}, K={k})",
        )


def alpha_and_beta_rates(reps: int = 10_000) -> None:
    """Rejection rates at 5% with normal returns on three traded factors and correlated errors: the alpha
    tests and csrt when the factors price the assets (size) and with alphas of standard deviation 0.2% a
    month (power), and the identification tests on one useless factor (size)."""
    common, local = "0.2 between all errors", "0.5^|i-j|"
    for t, n, corr in (
        (120, 10, common),
        (120, 25, common),
        (600, 25, common),
        (60, 200, local),
        (60, 200, common),
    ):
        rng = np.random.default_rng(31)
        beta = rng.normal([1.0, 0.0, 0.0], [0.2, 0.5, 0.4], (n, 3))
        dist = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        chol = 0.02 * np.linalg.cholesky(0.8 * np.eye(n) + 0.2 if corr == common else 0.5**dist)
        mispricing = 0.002 * rng.standard_normal(n)
        rej: dict[str, list[int]] = {}

        def count(name: str, test: apt.TestResult, rej: dict[str, list[int]] = rej) -> None:
            rej.setdefault(name, []).append(test.pvalue < 0.05)

        for _ in range(reps):
            f = np.array([0.006, 0.002, 0.003]) + np.array([0.045, 0.03, 0.03]) * rng.standard_normal((t, 3))
            r = f @ beta.T + rng.standard_normal((t, n)) @ chol.T
            for label, x in (("size", r), ("power", r + mispricing)):
                count(f"pesaran_yamagata {label}", apt.pesaran_yamagata(x, f, small_sample=False))
                if n < t:
                    count(f"grs {label}", apt.grs(x, f))
                    count(f"grs robust {label}", apt.grs(x, f, robust=True, fixed_b=False))
                    count(f"csrt {label}", apt.csrt(x, f))
                    count(f"csrt robust {label}", apt.csrt(x, f, robust=True, fixed_b=False))
            if n < t:
                useless = rng.standard_normal((t, 1))
                count("beta_test useless factor", apt.beta_test(r, useless)[0])
                chi2 = apt.beta_test(r, useless, robust=True, bootstrap=0)[0]
                count("beta_test robust useless factor", chi2)
                count("rank_test useless factor", apt.rank_test(r, useless, bootstrap=0))
        print(
            f"Alpha, csrt and identification tests, T={t}, N={n}, correlation {corr}, {reps} samples, at 5%:"
        )
        for name, hits in sorted(rej.items()):
            print(f"  {name:32s} {np.mean(hits):.4f}", flush=True)
        if n < t:
            check(0.04 < np.mean(rej["grs size"]) < 0.06, f"GRS size T={t} N={n}")
            check(0.04 < np.mean(rej["beta_test useless factor"]) < 0.06, f"beta_test size T={t} N={n}")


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


def _many_assets_sample(rng: np.random.Generator, t: int) -> list[bool]:
    f = 0.006 + 0.045 * rng.standard_normal((t, 1))
    r = f @ rng.uniform(0.5, 1.5, (1, 25)) + 0.03 * rng.standard_normal((t, 25))  # priced exactly
    return [
        apt.sdf_gmm(r, f, fixed_b=False).test.pvalue < 0.05,
        # gross returns with a risk-free rate of 0.3%
        apt.hj_distance(1.003 + r, f, bootstrap=0).test.pvalue < 0.05,
        apt.grs(r, f).pvalue < 0.05,
    ]


def gmm_many_assets_size(reps: int = 10_000) -> None:
    """Size at 5% of sdf_gmm's J test and hj_distance's test with 25 test assets priced exactly by one
    traded factor (mean 0.6%, sd 4.5%, betas U(0.5, 1.5), errors with sd 3%), T = 120, 240 and 600; the
    exact GRS test on the same samples for comparison. Both asymptotic tests over-reject when N is not
    small relative to T; the check is that they come closer to 5% as T grows."""
    print(f"25 test assets priced exactly, {reps} samples, rejections at 5%:")
    rates = []
    for t in (120, 240, 600):
        x = np.mean(samples(_many_assets_sample, reps, 92, t), axis=0)
        rates.append(x)
        print(f"  T={t}: sdf_gmm J {x[0]:.4f}  hj_distance {x[1]:.4f}  grs {x[2]:.4f}", flush=True)
    j, hj, grs_rate = np.array(rates).T
    check(bool((np.diff(j) < 0).all() and (np.diff(hj) < 0).all()), "J and HJ size improves with T")
    check(bool((np.abs(grs_rate - 0.05) < 0.01).all()), "exact GRS keeps its size with 25 assets")


def hj_size(reps: int = 10_000) -> None:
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
            p.append(apt.hj_distance(r, f, bootstrap=0).test.pvalue)
        v = np.asarray(p)
        ks = stats.kstest(v, "uniform").pvalue
        print(f"  T={t}: reject 5% {np.mean(v < 0.05):.4f}  10% {np.mean(v < 0.10):.4f}  KS p {ks:.3f}")
        if t == 3000:
            check(0.035 < np.mean(v < 0.05) < 0.07, f"HJ size T={t}")


def premia_size(reps: int = 10_000) -> None:
    """premia_test size. (1) Kleibergen, Kong and Zhan (2023), section 3.1: one factor, T = 55,
    31 assets, factors held fixed (their Assumption 2): the exact versions keep their size and the
    chi-square versions of FAR and JGLS over-reject. (2) A traded factor drawn afresh in each sample
    and tested at its true mean: the i.i.d. methods, which condition on the factors, over-reject;
    the robust "ar" does not."""
    from aptests.identification import _kleibergen, _moments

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
            exact[m] += apt.premia_test(r, f, [2.0], method=m, factor_means="fixed").pvalue < 0.05
        s = _kleibergen(_moments(f, r[:, :-1] - r[:, -1:]), np.array([2.0]))
        asym["far"] += stats.chi2.sf(s["far"], n - 1) < 0.05
        asym["jgls"] += stats.chi2.sf(s["far"] - s["gls_lm"], n - 2) < 0.05
        asym["fm_lm"] += stats.chi2.sf(s["fm_lm"], 1) < 0.05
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
    print(f"Traded factor (mean 0.005, sd 0.045), T=600, N=25, tested at its true mean, {reps} samples")
    for fixed in (False, True):
        rej = dict.fromkeys(methods, 0)
        for _ in range(reps):
            g = 0.005 + 0.045 * rng.standard_normal((600, 1))
            if fixed:
                g += 0.005 - g.mean()
            r = 0.001 + g @ b[None, :] + 0.02 * rng.standard_normal((600, 25))
            for m in methods:
                rej[m] += apt.premia_test(r, g, [0.005], method=m, factor_means="fixed").pvalue < 0.05
        size = {m: v / reps for m, v in rej.items()}
        print(f"  {'sample mean fixed at 0.005' if fixed else 'factor drawn afresh       '}: {size}")
        check(size["ar"] < 0.08, "AR size, traded factor")
        if fixed:
            check(all(v < 0.10 for v in size.values()), "i.i.d. methods with the factor mean fixed")
    print(f"  GLS-LM at T=4000, {reps} samples:")
    for fixed in (False, True):
        rej = 0
        for _ in range(reps):
            g = 0.005 + 0.045 * rng.standard_normal((4000, 1))
            if fixed:
                g += 0.005 - g.mean()
            r = 0.001 + g @ b[None, :] + 0.02 * rng.standard_normal((4000, 25))
            rej += apt.premia_test(r, g, [0.005], method="gls_lm", factor_means="fixed").pvalue < 0.05
        print(f"    {'sample mean fixed' if fixed else 'drawn afresh     '}: {rej / reps:.4f}")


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


def gkr_selection(reps: int = 10000) -> None:
    """hj_factor_selection in a design like Gospodinov, Kan and Robotti (2014), Table 4: gross returns on 25
    assets, f1 and f2 priced, f3 correlated with the returns but unpriced (SDF coefficient 0), f4 useless
    (independent of everything). Correctly specified (the SDF prices the assets exactly) and misspecified
    (pricing errors added, f3's pseudo-true coefficient kept at 0). Survival rates of each factor with the
    misspecification-robust t-tests (the procedure) and with the usual robust t-tests."""

    n, mu, sd = 25, np.array([0.006, 0.004, 0.002, 0.0]), np.array([0.045, 0.03, 0.03, 1.0])
    rng = np.random.default_rng(11)
    beta = np.c_[rng.uniform(0.5, 1.5, n), rng.uniform(-0.5, 1.0, n), rng.uniform(-0.5, 1.0, n), np.zeros(n)]
    sig_f, sig_e = np.diag(sd**2), 0.02**2 * (0.7 * np.eye(n) + 0.3)
    chol, gam = np.linalg.cholesky(sig_e), np.array([-3.0, -4.0, 0.0, 0.0])
    a_exact = (1 - beta @ sig_f @ gam) / (1 / 1.003) - beta @ mu  # E[R m] = 1 with E[m] = 1/1.003
    shift = 0.002 * rng.standard_normal(n)

    def pseudo_true(a: np.ndarray) -> tuple[np.ndarray, float]:
        mr = a + beta @ mu
        u = beta @ sig_f @ beta.T + sig_e + np.outer(mr, mr)
        b = np.c_[mr, np.outer(mr, mu[:3]) + beta[:, :3] @ sig_f[:3, :3]]  # E[R (1, f1, f2, f3)']
        g = np.linalg.solve(b.T @ np.linalg.solve(u, b), b.T @ np.linalg.solve(u, np.ones(n)))
        err = b @ g - 1
        return g, float(np.sqrt(err @ np.linalg.solve(u, err)))

    def by_hand(
        r: np.ndarray, f: np.ndarray, kind: str
    ) -> list[int]:  # the same procedure, any standard errors
        keep = [0, 1, 2, 3]
        while keep:
            t = apt.hj_distance(r, f[:, keep], bootstrap=0).tstats(kind)[1:]
            weak = [i for i, v in enumerate(t) if 2 * stats.norm.sf(abs(v)) > 0.05 / 4]
            if not weak:
                return keep
            keep.pop(min(weak, key=lambda i: abs(t[i])))
        return keep

    print(f"Gospodinov-Kan-Robotti selection, f1 f2 priced, f3 unpriced, f4 useless, N={n}, {reps} samples")
    for misspecified in (False, True):
        a = a_exact
        if misspecified:
            c = optimize.brentq(lambda c: pseudo_true(a_exact + shift + c * beta[:, 2])[0][3], -0.05, 0.05)
            a = a_exact + shift + c * beta[:, 2]
        g, delta = pseudo_true(a)
        label = "misspecified" if misspecified else "correct"
        print(f"  {label}: SDF coefficients {np.round(g, 3)}, HJ distance {delta:.3f}")
        for t in (200, 600, 1000):
            draw = np.random.default_rng(100 + t + misspecified)
            kept = {"m": np.zeros(4), "c": np.zeros(4)}
            wrong = {"m": 0, "c": 0}
            for _ in range(reps):
                f = mu + sd * draw.standard_normal((t, 4))
                r = a + f @ beta.T + draw.standard_normal((t, n)) @ chol.T
                res = apt.hj_factor_selection(r, f)
                for key, k in (("m", [int(x[-1]) for x in res.kept]), ("c", by_hand(r, f, "robust"))):
                    kept[key][k] += 1
                    wrong[key] += bool({2, 3} & set(k))
            m, c = kept["m"] / reps, kept["c"] / reps
            print(
                f"    T={t}: misspecification-robust {np.round(m, 3)}, "
                f"an irrelevant factor kept {wrong['m'] / reps:.3f}; "
                f"usual {np.round(c, 3)}, {wrong['c'] / reps:.3f}"
            )
            check(wrong["m"] / reps < 0.05, f"GKR selection keeps an irrelevant factor rarely, T={t}")
            if misspecified and t >= 600:
                check(
                    c[3] > 0.2 and m[3] < 0.05,
                    f"GKR useless factor: usual t keeps it, robust t drops it, T={t}",
                )


def kz_residual_check(reps: int = 10000) -> None:
    """residual_factor_check in a design like Kleibergen and Zhan (2015), Panels 1 and 2: 25 assets, T = 141,
    three priced factors with flat market betas; the second pass uses one, two or three of the true factors
    or one, two or three useless ones (independent noise). Medians of the OLS R-squared and of the residual
    share of the three largest components, over the replications."""
    n, t = 25, 141
    rng = np.random.default_rng(7)
    beta = np.c_[rng.uniform(0.9, 1.2, n), rng.uniform(-0.3, 1.3, n), rng.uniform(-0.4, 0.9, n)]
    sd, lam = np.array([0.085, 0.055, 0.055]), np.array([0.015, 0.008, 0.012])
    chol, mu = np.linalg.cholesky(0.03**2 * (0.8 * np.eye(n) + 0.2)), 0.01 + beta @ lam
    out: dict[str, list[tuple[float, float, float]]] = {}
    for _ in range(reps):
        f = sd * rng.standard_normal((t, 3))
        r = mu + f @ beta.T + rng.standard_normal((t, n)) @ chol.T
        u = rng.standard_normal((t, 3))
        for k in (1, 2, 3):
            for kind, g in (("true", f[:, :k]), ("useless", u[:, :k])):
                c = apt.residual_factor_check(r, g)
                out.setdefault(f"{k} {kind}", []).append(
                    (apt.fama_macbeth(r, g).rsquared, c.share, c.raw_share)
                )
    med = {key: np.median(np.array(v), axis=0) for key, v in out.items()}
    print(f"Kleibergen-Zhan residual check, {reps} replications (medians):")
    for key, (r2, share, raw) in med.items():
        print(f"  {key:10s} R^2 {r2:.3f}  residual share {share:.3f}  returns share {raw:.3f}")
    check(med["1 true"][1] > med["2 true"][1] > med["3 true"][1], "true factors lower the residual share")
    check(med["3 true"][1] < 0.5, "three true factors leave a residual share below 0.5")
    check(
        all(abs(med[f"{k} useless"][1] - med[f"{k} useless"][2]) < 0.01 for k in (1, 2, 3)),
        "useless factors leave the residual share at the returns' share",
    )
    check(med["3 useless"][0] > med["1 true"][0], "three useless factors beat one true factor on R^2 (KZ)")


def gxz_panel(
    rng: np.random.Generator, t: int, n: int, rho: float, exposed: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Giglio, Xiu and Zhang's (2025) scenario (f): market, size, value (HML) and a weak factor V whose
    loadings are minus HML's plus a term that is large for a tenth of the assets only; AR(1) errors. Returns
    the assets and the four factors with their premia as means (``exposed=False``: no asset loads on V)."""
    beta = rng.standard_normal((n, 4))
    beta[:, 0] += 1
    extra = np.where(rng.random(n) < 0.1, 1.0, 0.1) * rng.standard_normal(n)
    beta[:, 3] = extra - beta[:, 2] if exposed else 0.0
    f = GXZ_PREMIA + np.array([0.04, 0.03, 0.03, 0.02]) * rng.standard_normal((t, 4))
    u = 0.04 * rng.standard_normal((t, n))
    for s in range(1, t):
        u[s] = rho * u[s - 1] + np.sqrt(1 - rho**2) * u[s]
    return f @ beta.T + u, f


GXZ_PREMIA = np.array([0.00537, 0.00217, 0.00254, 0.0040])


def _spca_sample(rng: np.random.Generator, t: int, n: int, rho: float, tuned: bool) -> tuple[Any, ...]:
    r, f = gxz_panel(rng, t, n, rho)
    g = f + 0.5 * np.array([0.04, 0.03, 0.03, 0.02]) * rng.standard_normal((t, 4))
    fixed = {} if tuned else {"n_components": 4, "n_selected": n // 10}
    s, p = apt.supervised_pca(r, g, **fixed), apt.giglio_xiu(r, g, n_components=4)
    return s.n_components, s.risk_premia, s.std_errors(), p.risk_premia[1:], p.std_errors()[1:]


def spca_premia(reps: int = 10_000, tuned_reps: int = 10_000, n: int = 1000, t: int = 240) -> None:
    """supervised_pca and giglio_xiu in scenario (f) with noisy factors (noise sd half the factor's): bias and
    RMSE in basis points and rejection of the true premia at 5%, with four components, then tuned."""
    for rho, tuned, count in ((0.8, False, reps), (0.0, False, reps), (0.8, True, tuned_reps)):
        out = samples(_spca_sample, count, 21, t, n, rho, tuned)
        comps = [o[0] for o in out]
        err = {"SPCA": [o[1] - GXZ_PREMIA for o in out], "PCA": [o[3] - GXZ_PREMIA for o in out]}
        z = {
            "SPCA": [e / o[2] for e, o in zip(err["SPCA"], out, strict=True)],
            "PCA": [e / o[4] for e, o in zip(err["PCA"], out, strict=True)],
        }
        print(f"Scenario (f), T={t}, N={n}, rho={rho}, {count} reps, components {np.mean(comps):.2f}:")
        bias = {}
        for key, e in err.items():
            bias[key] = 1e4 * np.mean(e, axis=0)
            rmse, size = 1e4 * np.sqrt(np.mean(np.square(e), axis=0)), np.mean(np.abs(z[key]) > 1.96, axis=0)
            print(
                f"  {key:4s} bias {bias[key].round(1)} RMSE {rmse.round(1)} size {size.round(4)}", flush=True
            )
        check(bool((np.abs(bias["SPCA"]) < 8).all()), f"SPCA bias below 8 bp (rho={rho}, tuned={tuned})")
        if rho > 0:
            check(abs(bias["PCA"][3]) > 20, f"PCA misses the weak factor (tuned={tuned})")


def _omitted_sample(
    rng: np.random.Generator, t: int, n: int, rho: float, cols: list[int], exposed: bool, lags: int
) -> tuple[float, float, float]:
    r, f = gxz_panel(rng, t, n, rho, exposed)
    res = apt.omitted_factor_check(r, f[:, cols], lags=lags)
    return res.model_sharpe, res.latent_sharpe, res.test.statistic


def omitted_factor_rates(reps: int = 10_000, n: int = 300, t: int = 480) -> None:
    """omitted_factor_check in scenario (f) with traded factors: how often each Sharpe ratio is significantly
    higher (one-sided, 5%) when the model is right, misses V, has only the market, or no asset loads on V."""
    for rho, lags in ((0.0, 0), (0.8, 0), (0.8, 12)):
        print(f"Omitted-factor check, T={t}, N={n}, rho={rho}, lags={lags}, {reps} reps:")
        for label, cols, exposed in (
            ("all four", [0, 1, 2, 3], True),
            ("V missing", [0, 1, 2], True),
            ("market only", [0], True),
            ("V not in assets", [0, 1, 2, 3], False),
        ):
            out = samples(_omitted_sample, reps, 22, t, n, rho, cols, exposed, lags)
            model, latent, stat = np.array(out).T
            up, down = np.mean(stat > 1.645), np.mean(stat < -1.645)
            print(
                f"  {label:16s} Sharpe model {model.mean():.3f} latent {latent.mean():.3f}; latent higher "
                f"{np.mean(latent > model):.3f}, significantly {up:.3f}; model significantly {down:.3f}",
                flush=True,
            )
            if (rho == 0.0 or lags) and label == "all four":
                check(bool(up < 0.08), "a right model is seldom reported as missing a factor")


def ar_panel(rng: np.random.Generator, t: int, n: int, rho: float) -> np.ndarray:
    """Stationary AR(1) series with unit variance, one per column."""
    e = np.sqrt(1 - rho**2) * rng.standard_normal((t + 100, n))
    return np.asarray(signal.lfilter([1.0], [1.0, -rho], e, axis=0)[100:])


def lag_choice_size(reps: int = 10_000) -> None:
    """Rejection rates at 5% of true zero alphas with one traded factor when the factor (rho 0.3) and the
    errors are AR(1): the t-tests of ``alphas`` (average over assets) and the joint robust GRS test."""
    choices = (0, 4, "auto", "andrews")
    for rho, t, n in ((0.0, 120, 10), (0.5, 120, 10), (0.5, 600, 10), (0.5, 600, 25), (0.8, 600, 10)):
        rng, single, joint = np.random.default_rng(41), {c: 0.0 for c in choices}, {c: 0 for c in choices}
        refused = 0
        for _ in range(reps):
            f = 0.005 + 0.045 * ar_panel(rng, t, 1, 0.3)
            r = f @ np.ones((1, n)) + 0.02 * ar_panel(rng, t, n, rho)
            for c in choices:
                try:
                    single[c] += np.mean(apt.alphas(r, f, lags=c).pvalues("robust") < 0.05) / reps
                    joint[c] += apt.grs(r, f, robust=True, lags=c, fixed_b=False).pvalue < 0.05
                except ValueError:
                    refused += 1
        print(f"Lag choice, rho={rho}, T={t}, N={n}, {reps} reps ({refused} refusals)")
        for c in choices:
            print(
                f"  lags={c!s:8s} alpha t-tests {single[c]:.4f}  robust GRS {joint[c] / reps:.4f}", flush=True
            )
        if t == 600:
            check(0.04 < single["andrews"] < 0.08, f"andrews alpha t-tests (rho={rho}, N={n})")


def beta_bootstrap_rates(
    reps: int = 10_000,
    draws: int = 199,
    t: int = 240,
    n: int = 10,
    lag_choices: tuple = (0, 3, 6, 11, "auto"),
) -> None:
    """Rejection rates at 5% of the robust beta test, chi-square and wild block bootstrap, for a factor and
    errors that are AR(1) with rho 0.5: a useless factor (size) and one with small betas (power). With
    "auto" the chi-square test takes the Newey-West lags and the bootstrap the Politis-White ones."""
    for label, beta_sd in (("size", 0.0), ("power", 0.06)):
        for lags in lag_choices:
            rng = np.random.default_rng(42)
            beta = beta_sd * rng.standard_normal((1, n))
            chi = boot = chosen = 0
            for _ in range(reps):
                f = 0.045 * ar_panel(rng, t, 1, 0.5)
                r = f @ beta + 0.02 * ar_panel(rng, t, n, 0.5)
                chi += apt.beta_test(r, f, robust=True, lags=lags, bootstrap=0)[0].pvalue < 0.05
                res = apt.beta_test(r, f, robust=True, lags=lags, bootstrap=draws, rng=rng)
                boot += res[0].pvalue < 0.05
                chosen += res[0].lags
            print(
                f"Robust beta test, AR(1) 0.5, T={t}, N={n}, lags={lags}, {label}, {reps} reps: "
                f"chi-square {chi / reps:.4f}  bootstrap {boot / reps:.4f}  "
                f"mean bootstrap lags {chosen / reps:.2f}",
                flush=True,
            )
            if lags and label == "size":
                check(boot / reps < 0.09, f"block bootstrap of the beta test (lags={lags})")


def pesaran_cd_rates(reps: int = 10_000) -> None:
    """Rejection rates of pesaran_cd at 5%: independent residuals (size), a missing factor on which every
    asset loads positively, and one on which the loadings average zero (power)."""
    for t, n, k in ((60, 25, 1), (60, 25, 5), (240, 25, 3), (120, 200, 3), (600, 25, 3)):
        rng, rates = np.random.default_rng(51), {"none": 0, "positive": 0, "mixed": 0}
        for _ in range(reps):
            f, g = rng.standard_normal((t, k)), rng.standard_normal((t, 1))
            r = f @ rng.normal(0.5, 0.5, (k, n)) + rng.standard_normal((t, n))
            b = rng.uniform(0, 0.4, (1, n))
            for label, missing in (("none", 0.0), ("positive", g @ b), ("mixed", g @ (2 * (b - b.mean())))):
                rates[label] += apt.pesaran_cd(r + missing, f, robust=False).pvalue < 0.05
        print(
            f"Pesaran CD, T={t}, N={n}, K={k}, {reps} reps: size {rates['none'] / reps:.4f}  missing factor "
            f"with positive loadings {rates['positive'] / reps:.4f}, mean zero {rates['mixed'] / reps:.4f}",
            flush=True,
        )
        if t >= 120:
            check(0.04 < rates["none"] / reps < 0.06, f"Pesaran CD size (T={t}, N={n}, K={k})")


def unbalanced_premia(reps: int = 10_000) -> None:
    """Fama-MacBeth when half the assets start at mid-sample and 5% of the returns are missing at random:
    rejection at 5% of the true premium of a traded factor and its root mean squared error, for
    ``unbalanced=True`` and for the assets with a full history alone (their random gaps filled in)."""
    for t, n in ((120, 25), (240, 25), (600, 25), (240, 100)):
        rng = np.random.default_rng(52)
        beta = rng.uniform(0.2, 1.8, (1, n))
        out = []
        for _ in range(reps):
            f = 0.005 + 0.045 * rng.standard_normal((t, 1))
            r = f @ beta + 0.05 * rng.standard_normal((t, n))
            gaps = r.copy()
            gaps[: t // 2, ::2] = np.nan
            gaps[rng.random(r.shape) < 0.05] = np.nan
            res = apt.fama_macbeth(gaps, f, unbalanced=True)
            old = apt.fama_macbeth(r[:, 1::2], f)
            err = [res.risk_premia[1] - 0.005, old.risk_premia[1] - 0.005]
            out.append((*err, err[0] / res.std_errors()[1], err[1] / old.std_errors("fama_macbeth")[1]))
        e = np.array(out)
        rmse, size = 100 * np.sqrt(np.mean(e[:, :2] ** 2, axis=0)), np.mean(np.abs(e[:, 2:]) > 1.96, axis=0)
        bias = 100 * e[:, 0].mean()
        print(
            f"Unbalanced Fama-MacBeth, T={t}, N={n}, {reps} reps: size {size[0]:.4f} bias {bias:.4f}% RMSE "
            f"{rmse[0]:.4f}%; full histories only: size {size[1]:.4f} RMSE {rmse[1]:.4f}%",
            flush=True,
        )
        check(0.03 < size[0] < 0.08, f"unbalanced Fama-MacBeth size (T={t}, N={n})")


def _fly_sample(rng: np.random.Generator, t: int, chol: np.ndarray, alpha: np.ndarray) -> list[bool]:
    mu_b = np.array([0.9833, -0.1233, 0.0839])
    s_b = np.array([[0.0921, -0.0178, 0.0436], [-0.0178, 0.0862, -0.0211], [0.0436, -0.0211, 0.7624]])
    mu_f = np.array([0.0260, 0.0211, -0.0043])
    s_f = np.array([[3.2351, 0.1783, 0.7783], [0.1783, 0.5069, 0.0102], [0.7783, 0.0102, 0.6586]])
    n = len(alpha)
    beta = rng.multivariate_normal(mu_b, s_b, n)
    f = rng.multivariate_normal(mu_f, s_f, t)
    r = alpha + f @ beta.T + rng.standard_normal((t, n)) @ chol.T
    r, f = r / 100, f / 100  # decimals: the same tests, and the input checks are faster
    res = apt.fan_liao_yao(r, f)
    paper = apt.fan_liao_yao(r, f, threshold_c=1.0, small_sample=False)
    py = apt.pesaran_yamagata(r, f, small_sample=False)
    return [x.pvalue < 0.05 for x in (res.test, res.wald, paper.test, paper.wald, py)] + [not res.screened]


def fan_liao_yao_rates(reps: int = 4_000) -> None:
    """Fan, Liao and Yao (2015) section 6.1: their Table 1 calibration of the Fama-French three-factor
    model, block-diagonal residual covariance (blocks of 4, equicorrelation drawn from U[0, 0.5], drawn
    once per design), the null, the sparse alternative (0.3 for i <= N/T) and the weak one
    (sqrt(log N / T) for i <= N^0.4). Rejection rates at 5% of J = J0 + J_wald and J_wald, of the same with
    the paper's formulas (``threshold_c=1, small_sample=False``) and of pesaran_yamagata on the same
    samples, and the share with no alpha past the screen. Then the null with uncorrelated residuals."""
    for t, n, blocks in (
        (300, 500, True),
        (300, 1000, True),
        (500, 500, True),
        (500, 1000, True),
        (60, 200, True),
        (120, 300, True),
        (60, 200, False),
        (120, 300, False),
        (300, 500, False),
        (500, 500, False),
        (500, 1000, False),
    ):
        rng = np.random.default_rng(42)
        sd = np.sqrt(1 + (rng.normal(0, 0.1, (n, 3)) ** 2).sum(axis=1))
        cov = np.eye(n)
        if blocks:
            for b in range(n // 4):
                rho = rng.uniform(0, 0.5)
                cov[4 * b : 4 * b + 4, 4 * b : 4 * b + 4] = rho + (1 - rho) * np.eye(4)
        chol = np.linalg.cholesky(cov * np.outer(sd, sd))
        i = np.arange(1, n + 1)
        designs = {
            "null": np.zeros(n),
            "sparse": np.where(i <= n / t, 0.3, 0.0),
            "weak": np.where(i <= n**0.4, np.sqrt(np.log(n) / t), 0.0),
        }
        print(
            f"Fan-Liao-Yao, T={t}, N={n}, {'blocks' if blocks else 'uncorrelated'}, {reps} samples, at 5%:",
            flush=True,
        )
        for label, alpha in designs.items() if blocks and t >= 300 else [("null", designs["null"])]:
            pe, wald, paper_pe, paper_wald, py, empty = np.mean(
                samples(_fly_sample, reps, 42, t, chol, alpha), axis=0
            )
            print(
                f"  {label:7s} J {pe:.4f}  J_wald {wald:.4f}  the paper's J {paper_pe:.4f}  J_wald "
                f"{paper_wald:.4f}  pesaran_yamagata {py:.4f}  no alpha screened {empty:.4f}",
                flush=True,
            )
            if label == "null":
                check(bool(pe < 0.09), f"Fan-Liao-Yao size (T={t}, N={n})")
            if label == "sparse":
                check(bool(pe > wald + 0.2), f"Fan-Liao-Yao power gain, sparse (T={t}, N={n})")


def _four_split_time_draw(
    rng: np.random.Generator, c: dict[str, Any], scale: int, section_draws: int
) -> dict:
    """One draw of the factors and ``section_draws`` draws of the loadings (Anatolyev-Mikusheva design):
    the errors of each estimate, whether its interval covers, and the traded-factor tests."""
    t, n, lam = c["t"], c["n"], c["lam"]
    g3 = rng.standard_normal((t, 3)) / np.sqrt(t)
    g = rng.standard_normal(t) / np.sqrt(t)
    f = c["cf"][0] + g3 @ c["eta_f"].T + rng.multivariate_normal(np.zeros(3), c["s_res"], t)
    u = np.sqrt((1 - c["phi"]) * c["s2_mom"]) * rng.standard_normal(t)
    m = c["cm"][0] + g3 @ c["eta_m"] + u + np.sqrt(c["phi"] * c["s2_mom"]) * rng.standard_normal(t)
    factors = np.column_stack([f, m])
    keys = ("two-pass", "four-split", "three-pass", "three-pass 5", "three-pass 6", "three-pass 8")
    out: dict[str, Any] = {k: [] for k in keys} | {"cover": dict.fromkeys(keys, 0), "traded": [], "wald": []}
    for _ in range(section_draws):
        gam = rng.multivariate_normal(c["mu_g"], c["v_g"], n)
        ph = scale * (c["mu_p"] + np.sqrt(c["v_p"]) * rng.standard_normal(n))
        delta = (c["alpha_c"] * ph / np.sqrt(t) + np.sqrt(c["s2_xi"]) * rng.standard_normal(n)) / np.sqrt(
            (1 - c["phi"]) * c["s2_mom"]
        )
        beta = np.linalg.solve(
            c["var_fm"],
            np.vstack(
                [c["eta_f"] @ gam.T / t, c["eta_m"] @ gam.T / t + (1 - c["phi"]) * c["s2_mom"] * delta]
            ),
        ).T
        r = (
            g3 @ gam.T
            + np.outer(g, ph)
            + np.outer(u, delta)
            + np.sqrt(c["s2_eps"]) * rng.standard_normal((t, n))
        )
        r += beta @ lam
        tp = apt.fama_macbeth(r, factors, intercept=False)
        fs = apt.four_split(r, factors, bootstrap=199, rng=rng)
        out["traded"].append(np.mean([x.pvalue < 0.05 for x in fs.traded_premia_test()]))
        d = fs.risk_premia - fs.factor_means
        cross = fs.cov["robust"] - np.cov(factors.T, ddof=0) / t
        out["wald"].append(stats.chi2.sf(d @ np.linalg.solve(cross, d), 4) < 0.05)
        estimates = [
            ("two-pass", tp.risk_premia[3], tp.std_errors("shanken")[3]),
            ("four-split", fs.risk_premia[3], fs.std_errors()[3]),
        ]
        for key, k in (("three-pass", None), ("three-pass 5", 5), ("three-pass 6", 6), ("three-pass 8", 8)):
            gx = apt.giglio_xiu(r, factors) if k is None else apt.giglio_xiu(r, factors, n_components=k)
            estimates.append((key, gx.risk_premia[-1], gx.std_errors()[-1]))
        for key, est, se in estimates:
            out[key].append(est - lam[3])
            out["cover"][key] += abs(est - lam[3]) < 1.96 * se
    return out


def four_split_rates(time_draws: int = 100, section_draws: int = 100) -> None:
    """Anatolyev and Mikusheva (2022) section 7.1: the design calibrated to Kenneth French's 100 size and
    book-to-market portfolios (value-weighted, missing values set to zero; 504 months, January 1975 to
    December 2016, as N = 100 and T = 504 in the paper), the three Fama-French factors and momentum,
    downloaded at run time. Bias, absolute bias, standard deviation and 95% coverage of the momentum
    premium for the two-pass estimator without intercept, four_split with one missing factor and
    giglio_xiu, as the missing factor's strength grows (their Figure 1): time_draws x section_draws
    samples each, and giglio_xiu with 5, 6 and 8 latent factors fixed. four_split also takes 199
    bootstrap draws: how often traded_premia_test and the paper's Wald test (first term of the
    covariance) reject the true premia (each factor's mean) at 5%, averaged over the four factors."""
    from real_data import _first_monthly_table

    tables = {
        key: _first_monthly_table(name)
        for key, name in (
            ("ff3", "F-F_Research_Data_Factors_CSV.zip"),
            ("mom", "F-F_Momentum_Factor_CSV.zip"),
            ("p100", "100_Portfolios_10x10_CSV.zip"),
        )
    }
    data = {}
    for key, (_, dates, values) in tables.items():
        data[key] = (
            100 * values[(dates >= 197501) & (dates <= 201612)]
        )  # in percent, as the paper's constants
    p100 = np.where(data["p100"] <= -99.99, 0.0, data["p100"]) - data["ff3"][:, [3]]
    ff, mom = data["ff3"][:, :3], data["mom"][:, 0]
    t, n = p100.shape
    rc = p100 - p100.mean(axis=0)
    u_svd, _, _ = np.linalg.svd(rc, full_matrices=False)
    pcs = u_svd[:, :4]  # sum over t of pcs pcs' = I: each has variance 1/T
    load = rc.T @ pcs  # (N, 4)
    resid = rc - pcs @ load.T
    s2_eps = resid.var()
    x = np.column_stack([np.ones(t), pcs[:, :3]])
    cf = np.linalg.lstsq(x, ff, rcond=None)[0]
    s_res = np.cov((ff - x @ cf).T)
    cm = np.linalg.lstsq(x, mom, rcond=None)[0]
    s2_mom = (mom - x @ cm).var()
    eta_f, eta_m = cf[1:].T, cm[1:]  # (3, 3) and (3,)
    mu_g, v_g = load[:, :3].mean(axis=0), np.cov(load[:, :3].T)
    mu_p, v_p = load[:, 3].mean(), load[:, 3].var()
    lam = np.r_[ff.mean(axis=0), mom.mean()]
    phi, alpha_c, s2_xi = 0.001, 0.1, 0.3
    var_fm = np.zeros((4, 4))
    var_fm[:3, :3] = eta_f @ eta_f.T / t + s_res
    var_fm[:3, 3] = var_fm[3, :3] = eta_f @ eta_m / t
    var_fm[3, 3] = eta_m @ eta_m / t + s2_mom
    strengths = [float(load[:, k] @ load[:, k] / t) for k in range(4)]  # their (1/T) sum of squared loadings
    print(
        f"Anatolyev-Mikusheva design, T={t}, N={n}, {time_draws} x {section_draws} samples; strength of the "
        f"four PCs {', '.join(f'{x:.0f}' for x in strengths)} (theirs 2816, 239, 113, 50):",
        flush=True,
    )
    c = {
        "t": t,
        "n": n,
        "lam": lam,
        "cf": cf,
        "eta_f": eta_f,
        "s_res": s_res,
        "cm": cm,
        "eta_m": eta_m,
        "s2_mom": s2_mom,
        "phi": phi,
        "mu_g": mu_g,
        "v_g": v_g,
        "mu_p": mu_p,
        "v_p": v_p,
        "alpha_c": alpha_c,
        "s2_xi": s2_xi,
        "var_fm": var_fm,
        "s2_eps": s2_eps,
    }
    for scale in (0, 1, 2, 3, 4, 5):
        draws = samples(_four_split_time_draw, time_draws, 42, c, scale, section_draws)
        keys = ("two-pass", "four-split", "three-pass", "three-pass 5", "three-pass 6", "three-pass 8")
        err = {k: [d[k] for d in draws] for k in keys}
        cover = {k: sum(d["cover"][k] for d in draws) for k in keys}
        traded = float(np.mean([x for d in draws for x in d["traded"]]))
        wald = float(np.mean([x for d in draws for x in d["wald"]]))
        reps = time_draws * section_draws
        line = []
        for key, e in err.items():
            a = np.array(e)
            line.append(
                f"{key} bias {a.mean():+.4f} absolute bias {np.abs(a.mean(axis=1)).mean():.4f} "
                f"sd {a.std():.4f} coverage {cover[key] / reps:.3f}"
            )
        line.append(f"traded_premia_test size {traded:.4f}, paper's Wald test {wald:.4f}")
        print(f"  strength {scale**2 * strengths[3]:5.0f}: " + "; ".join(line), flush=True)
        check(0.88 < cover["four-split"] / reps < 0.99, f"four_split coverage (scale {scale})")


def _traded_sample(
    rng: np.random.Generator,
    betas: np.ndarray,
    loadings: np.ndarray,
    missing: bool,
    n_missing: int,
    shift: float,
    draws: int,
) -> tuple[np.ndarray, bool]:
    t, n = 504, betas.shape[0]
    means, sds = np.array([0.006, 0.002, 0.003]), np.array([0.045, 0.03, 0.03])
    f = means + sds * rng.standard_normal((t, 3))
    r = f @ betas.T + 0.02 * rng.standard_normal((t, n)) + betas[:, 0] * shift
    if missing:
        r += np.outer(0.03 * rng.standard_normal(t), loadings)
    res = apt.four_split(r, f, n_missing=n_missing, bootstrap=draws, rng=rng)
    reject = np.array([x.pvalue < 0.05 for x in res.traded_premia_test()])
    d = res.risk_premia - res.factor_means
    cross = res.cov["robust"] - np.cov(f.T, ddof=0) / t  # the first term of the covariance (lags 0)
    return reject, bool(stats.chi2.sf(d @ np.linalg.solve(cross, d), 3) < 0.05)


def four_split_traded_rates(reps: int = 10_000, draws: int = 199) -> None:
    """Size and power of four_split's traded_premia_test, with ``draws`` bootstrap resamples, beside the
    paper's Wald test with the first term of the covariance (Anatolyev and Mikusheva 2022, end of
    section 6), which aptests does not offer. Three traded factors (means 0.6%, 0.2% and 0.3% a month,
    standard deviations 4.5%, 3% and 3%), T = 504, N = 100, betas with means 1, 0.3 and 0.2 and
    standard deviation 0.5 drawn once, errors with standard deviation 2%. With a missing factor in the
    errors (standard deviation 3%), its loadings are 0.5 + beta_1 / 2 plus noise of standard deviation
    0.5, so related to the betas; as in the paper it carries no premium. Null: the premia are the
    factors' means (size: rejections averaged over the three factors). Alternative: factor 1's premium
    is its mean plus 0.2% a month (power: rejections of factor 1). Rates at 5%."""
    t, n = 504, 100
    rng = np.random.default_rng(7)
    betas = np.array([1.0, 0.3, 0.2]) + 0.5 * rng.standard_normal((n, 3))
    loadings = 0.5 + betas[:, 0] / 2 + 0.5 * rng.standard_normal(n)
    print(f"four_split traded-factor tests, T={t}, N={n}, {reps} samples, {draws} draws:", flush=True)
    for missing, n_missing in ((False, 0), (False, 1), (True, 1)):
        args = (betas, loadings, missing, n_missing)
        null = samples(_traded_sample, reps, 7, *args, 0.0, draws)
        alt = samples(_traded_sample, reps, 8, *args, 0.002, draws)
        size = float(np.mean([rej.mean() for rej, _ in null]))
        wald = sum(w for _, w in null)
        power = sum(rej[0] for rej, _ in alt)
        label = f"{'missing factor' if missing else 'nothing missing'}, n_missing={n_missing}"
        print(
            f"  {label:34s} size {size:.4f} power {power / reps:.4f}; paper's Wald test {wald / reps:.4f}",
            flush=True,
        )
        check(0.01 < size < 0.08, f"four_split traded_premia_test size ({label})")


def _one_factor(rng: np.random.Generator, t: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Excess returns on one traded factor (mean 0.6%, sd 4.5%), betas from U(0.5, 1.5), independent normal
    errors with sd 2%: the model is right and every alpha is zero."""
    f = 0.006 + 0.045 * rng.standard_normal((t, 1))
    return f @ rng.uniform(0.5, 1.5, (1, n)) + 0.02 * rng.standard_normal((t, n)), f


LAG_GRID = (0, 4, 12, 24, 60, 120, 239)


def _lag_sample(rng: np.random.Generator) -> list[float]:
    r, f = _one_factor(rng, 240, 5)
    return [float(np.mean(apt.alphas(r, f, lags=lags).pvalues("robust") < 0.05)) for lags in LAG_GRID]


def lag_size(reps: int = 10_000) -> None:
    """Rejection rates at 5% of the t-tests of true zero alphas (five assets, ``_one_factor``, T = 240) as
    the Newey-West lags grow towards T. The p-values assume few lags relative to T; with many they reject
    too often although the errors are independent (Kiefer and Vogelsang 2005)."""
    rates = np.mean(samples(_lag_sample, reps, 31), axis=0)
    print(f"Alpha t-tests by lags, T=240, N=5, independent errors, {reps} samples, at 5%:")
    print("  " + "  ".join(f"lags={k} {x:.4f}" for k, x in zip(LAG_GRID, rates, strict=True)), flush=True)
    check(bool(rates[0] < 0.065 and rates[-1] > 0.2), "alpha t-tests over-reject with many lags")


GRS_ASSETS = (1, 2, 5, 10, 25)


def _grs_sample(rng: np.random.Generator) -> list[bool]:
    r, f = _one_factor(rng, 240, 25)
    return [
        apt.grs(r[:, :n], f, robust=True, lags=lags, fixed_b=False).pvalue < 0.05
        for n in GRS_ASSETS
        for lags in (0, 4)
    ]


def grs_robust_size(reps: int = 10_000) -> None:
    """Size at 5% of grs(robust=True, fixed_b=False), ``_one_factor`` with T = 240, by the number of test
    assets (the first N of 25) and lags 0 and 4. The robust Wald test rejects too often as N grows (Ferson
    and Foerster 1994); the classical GRS test keeps its size (``spanning_size``)."""
    rates = np.mean(samples(_grs_sample, reps, 32), axis=0).reshape(len(GRS_ASSETS), 2)
    print(f"Robust GRS, one traded factor, T=240, independent errors, {reps} samples, at 5%:")
    for n, (plain, nw) in zip(GRS_ASSETS, rates, strict=True):
        print(f"  N={n:2d}  lags=0 {plain:.4f}  lags=4 {nw:.4f}", flush=True)
    check(bool(rates[0, 0] < 0.06 and rates[-1, 0] > 0.1), "robust GRS over-rejects with many test assets")


LAM3, SD3 = np.full(3, 0.006), np.array([0.045, 0.0315, 0.0315])


def _three_factor(rng: np.random.Generator, t: int, betas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Excess returns on three traded factors (means 0.6%, sd 4.5%, 3.15% and 3.15%) with the given betas
    (3 x N) and independent normal errors with sd 2%: every premium is its factor's mean, ``LAM3``."""
    f = LAM3 + SD3 * rng.standard_normal((t, 3))
    return f @ betas + 0.02 * rng.standard_normal((t, betas.shape[1])), f


KINDS = ("shanken", "robust", "misspecification_robust")


def _gls_sample(rng: np.random.Generator, t: int, betas: np.ndarray) -> list[float]:
    r, f = _three_factor(rng, t, betas)
    res = apt.fama_macbeth(r, f, weighting="gls")
    return [float(np.mean(np.abs(res.risk_premia[1:] - LAM3) < 1.96 * res.std_errors(k)[1:])) for k in KINDS]


def gls_coverage(reps: int = 10_000) -> None:
    """Coverage of the 95% intervals of GLS fama_macbeth for the three premia (``_three_factor``, N = 25,
    betas from U(0.5, 1.5) drawn once), by T: the weights invert a 25 x 25 covariance estimated from T
    periods, so short samples cover too little."""
    betas = np.random.default_rng(2).uniform(0.5, 1.5, (3, 25))
    print(f"GLS Fama-MacBeth, three traded factors, N=25, {reps} samples, coverage of 95% intervals:")
    for t in (30, 40, 60, 120, 240):
        cover = np.mean(samples(_gls_sample, reps, 33, t, betas), axis=0)
        print(
            "  " + f"T={t:3d}  " + "  ".join(f"{k} {x:.4f}" for k, x in zip(KINDS, cover, strict=True)),
            flush=True,
        )
        if t == 240:
            check(bool((cover > 0.93).all()), "GLS Fama-MacBeth coverage at T = 240")


def _fly_short_sample(rng: np.random.Generator, t: int, betas: np.ndarray) -> tuple[bool, bool]:
    r, f = _three_factor(rng, t, betas)
    return apt.fan_liao_yao(r, f).test.pvalue < 0.05, apt.pesaran_yamagata(
        r, f, small_sample=False
    ).pvalue < 0.05


def fan_liao_yao_short_samples(reps: int = 10_000) -> None:
    """Size at 5% of fan_liao_yao and pesaran_yamagata with few periods (``_three_factor``, betas from
    U(0.5, 1.5) drawn once)."""
    print(f"Fan-Liao-Yao and Pesaran-Yamagata in short samples, independent errors, {reps} samples, at 5%:")
    for t, n in ((60, 100), (120, 100), (120, 300), (200, 300), (300, 300)):
        betas = np.random.default_rng(3).uniform(0.5, 1.5, (3, n))
        fly, py = np.mean(samples(_fly_short_sample, reps, 34, t, betas), axis=0)
        print(f"  T={t:3d} N={n}  fan_liao_yao {fly:.4f}  pesaran_yamagata {py:.4f}", flush=True)
        check(bool(fly < 0.08), f"Fan-Liao-Yao size (T={t}, N={n})")
        check(bool(py < 0.075), f"Pesaran-Yamagata size (T={t}, N={n})")


BOOT_SUBSETS = (9, 19, 49, 99, 999)


def _boot_sample(rng: np.random.Generator, betas: np.ndarray) -> list[float]:
    r, f = _three_factor(rng, 240, betas)
    draws = apt.fama_macbeth(r, f, bootstrap=999, rng=rng).bootstrap_draws
    assert draws is not None
    out = []
    for m in BOOT_SUBSETS:  # the first m draws are a bootstrap with m draws
        lo, hi = np.quantile(draws[:m, 1:], [0.025, 0.975], axis=0)
        out.append(float(np.mean((lo <= LAM3) & (LAM3 <= hi))))
    return out


def _boot_one_sample(rng: np.random.Generator, t: int) -> bool:
    beta = rng.uniform(0.5, 1.5, (1, 10))
    f = 0.04 * rng.standard_normal((t, 1))
    r = 0.002 + 0.005 * beta + f @ beta + 0.03 * rng.standard_normal((t, 10))
    lo, hi = apt.fama_macbeth(r, f, bootstrap=999, rng=rng).conf_int("bootstrap")[1]
    return bool(lo <= 0.005 <= hi)


def bootstrap_coverage(reps: int = 10_000) -> None:
    """Coverage of the 95% percentile intervals of fama_macbeth's bootstrap. (1) By the number of draws
    (``_three_factor``, T = 240, N = 25, betas drawn once): the first m of 999 draws are a bootstrap with m
    draws. (2) With 999 draws, one non-traded factor (sd 4%, premium 0.5%), ten assets with betas from
    U(0.5, 1.5) and a zero-beta rate of 0.2%, errors with sd 3%, at T = 120 and 600."""
    betas = np.random.default_rng(0).uniform(0.5, 1.5, (3, 25))
    cover = np.mean(samples(_boot_sample, reps, 35, betas), axis=0)
    print(f"Fama-MacBeth bootstrap, three traded factors, T=240, N=25, {reps} samples, 95% coverage:")
    print(
        "  " + "  ".join(f"{m} draws {x:.4f}" for m, x in zip(BOOT_SUBSETS, cover, strict=True)), flush=True
    )
    check(bool(cover[-1] > 0.93), "bootstrap coverage with 999 draws")
    for t in (120, 600):
        x = float(np.mean(samples(_boot_one_sample, reps, 36, t)))
        print(f"  one factor, N=10, T={t}, 999 draws: coverage {x:.4f}", flush=True)
        check(0.93 < x < 0.975, f"bootstrap coverage, one factor, T={t}")


def _krs_sample(rng: np.random.Generator, t: int) -> tuple[bool, bool]:
    beta = rng.uniform(0.5, 1.5, (1, 10))
    f = 0.04 * rng.standard_normal((t, 1))
    common = f @ beta + 0.03 * rng.standard_normal((t, 10))
    one = apt.rsquared_value_test(0.003 + 0.005 * beta + common, f).pvalue < 0.05
    zero = apt.rsquared_value_test(0.003 + common, f, null="zero").pvalue < 0.05
    return one, zero


def rsquared_value_size(reps: int = 10_000) -> None:
    """Size at 5% of rsquared_value_test (Kan, Robotti and Shanken 2013): one factor (sd 4%), ten assets with
    betas from U(0.5, 1.5), errors with sd 3%. Null one: the mean returns are 0.3% plus 0.5% times the
    betas; null zero: they are all 0.3%."""
    print(f"rsquared_value_test, one factor, N=10, {reps} samples, at 5%:")
    for t in (240, 600):
        one, zero = np.mean(samples(_krs_sample, reps, 37, t), axis=0)
        print(f"  T={t}  null='one' {one:.4f}  null='zero' {zero:.4f}", flush=True)
        check(bool(0.03 < one < 0.07 and 0.03 < zero < 0.07), f"rsquared_value_test size (T={t})")


def _gx_sample(rng: np.random.Generator, t: int) -> tuple[bool, float, float, bool, float]:
    lam = np.array([0.006, 0.003, 0.004])
    beta = rng.uniform(0.2, 1.5, (3, 100))
    v = 0.04 * rng.standard_normal((t, 3))
    r = 0.001 + lam @ beta + v @ beta + 0.03 * rng.standard_normal((t, 100))
    eta = np.array([1.0, -0.5, 0.0])
    g = v @ eta + 0.01 * rng.standard_normal(t)
    truth = float(eta @ lam)
    res = apt.giglio_xiu(r, g)
    (lo0, hi0), (lo, hi) = res.conf_int()
    fm = apt.fama_macbeth(r, g).risk_premia[1] - truth
    zero_beta = bool(lo0 <= 0.001 <= hi0), res.risk_premia[0] - 0.001
    return bool(lo <= truth <= hi), res.risk_premia[1] - truth, fm, *zero_beta


def giglio_xiu_coverage(reps: int = 10_000) -> None:
    """giglio_xiu when the model leaves out factors: 100 assets on three latent factors (premia 0.6%, 0.3% and
    0.4%, sd 4%, betas from U(0.2, 1.5)), errors with sd 3%, T = 600 and 120, and one observed factor, the
    first latent factor minus half the second plus noise with sd 1%. Its premium is 0.45%. Coverage of
    the 95% interval and bias, beside the bias of fama_macbeth on the observed factor alone, and the same
    for the zero-beta rate of 0.1%."""
    for t in (600, 120):
        out = samples(_gx_sample, reps, 38, t)
        cover, gx, fm, cover0, gx0 = (np.array(x, float) for x in zip(*out, strict=True))
        print(f"giglio_xiu, omitted factors and a noisy proxy, T={t}, N=100, {reps} samples:")
        print(
            f"  coverage {cover.mean():.4f}  bias {1e4 * gx.mean():.2f} bp (sd {1e4 * gx.std():.2f}); "
            f"fama_macbeth bias {1e4 * fm.mean():.2f} bp (sd {1e4 * fm.std():.2f})\n"
            f"  zero-beta rate: coverage {cover0.mean():.4f}  bias {1e4 * gx0.mean():.2f} bp "
            f"(sd {1e4 * gx0.std():.2f})",
            flush=True,
        )
        check(bool(0.92 < cover.mean() < 0.975), f"giglio_xiu coverage with omitted factors (T={t})")


def _corollary3_sample(rng: np.random.Generator) -> tuple[bool, bool, bool]:
    t, n, lam = 480, 200, 0.5
    beta = 0.05 * rng.standard_normal(n)
    mu = 1 + 2 * (0.3 * rng.standard_normal(n) + 2 * beta)
    f = 4 * rng.standard_normal((t, 1))
    r = 0.6 * mu + (lam + f) @ beta[None] + np.outer(4 * rng.standard_normal(t), mu)
    r += 5 * rng.standard_normal((t, n))
    fm, fs = apt.fama_macbeth(r, f), apt.four_split(r, f)
    return (
        bool(abs(fm.risk_premia[-1] - lam) < 1.96 * fm.std_errors("shanken")[-1]),
        bool(abs(fm.risk_premia[-1] - lam) < 1.96 * fm.std_errors()[-1]),
        bool(abs(fs.risk_premia[0] - lam) < 1.96 * fs.std_errors()[0]),
    )


def four_split_coverage(reps: int = 10_000) -> None:
    """Coverage of 95% intervals for the premium of a weak observed factor (betas with sd 0.05, premium 0.5,
    sd 4) when a strong missing factor (sd 4) has loadings related to its betas, Anatolyev and Mikusheva's
    Corollary 3: T = 480, N = 200, errors with sd 5. fama_macbeth (Shanken and default errors) against
    four_split."""
    fm, robust, fs = np.mean(samples(_corollary3_sample, reps, 39), axis=0)
    print(f"Weak factor with a related missing factor, T=480, N=200, {reps} samples, 95% coverage:")
    print(f"  fama_macbeth {fm:.4f} (default errors {robust:.4f})  four_split {fs:.4f}", flush=True)
    check(bool(fs > 0.9 and fm < 0.7), "four_split keeps its coverage where fama_macbeth loses it")


def _sdf_sample(rng: np.random.Generator) -> list[bool]:
    mu, sd, b = 0.006, 0.045, 3.0
    beta = rng.uniform(0.5, 1.5, 8)
    f = mu + sd * rng.standard_normal((600, 1))
    r = beta * sd**2 * b + (f - mu) @ beta[None, :] + 0.03 * rng.standard_normal((600, 8))
    out = []
    for weighting in ("ols", "gls"):
        for intercept in (True, False):
            res = apt.sdf_gmm(r, f, weighting=weighting, intercept=intercept, fixed_b=False)
            out += [res.test.pvalue < 0.05, abs(res.params[-1] - b) > 1.96 * res.std_errors("robust")[-1]]
    return out


def sdf_gmm_size(reps: int = 10_000) -> None:
    """Size at 5% of sdf_gmm's J test and of the robust t-test of the true b = 3, for each weighting with and
    without the common pricing error: one factor (mean 0.6%, sd 4.5%), eight assets with betas from
    U(0.5, 1.5) priced exactly by m = 1 - b (f - E f), errors with sd 3%, T = 600."""
    rates = np.mean(samples(_sdf_sample, reps, 40), axis=0).reshape(4, 2)
    print(f"sdf_gmm, one factor, T=600, N=8, {reps} samples, at 5%:")
    for (weighting, intercept), (j, tb) in zip(
        [(w, c) for w in ("ols", "gls") for c in (True, False)], rates, strict=True
    ):
        print(f"  weighting={weighting} intercept={intercept!s:5s}  J {j:.4f}  t of b {tb:.4f}", flush=True)
    check(bool((rates < 0.08).all() and (rates > 0.03).all()), "sdf_gmm J and t-test size")


FIXED_B_LAGS = (0, 4, 12, 24, 60, 120, "auto", "llsw")


def _fixed_b_sample(rng: np.random.Generator, rho: float, alpha: float) -> list[float]:
    t, n = 240, 5
    f = 0.006 + 0.045 * ar_panel(rng, t, 1, 0.3 if rho else 0.0)
    r = alpha + f @ rng.uniform(0.5, 1.5, (1, n)) + 0.02 * ar_panel(rng, t, n, rho)
    out = []
    for lags in FIXED_B_LAGS:
        res = apt.alphas(r, f, lags=lags)
        out += [
            float(np.mean(res.pvalues("robust") < 0.05)),
            float(np.mean(res.pvalues("robust", fixed_b=True) < 0.05)),
        ]
    for lags in (4, 24):
        out += [apt.grs(r, f, robust=True, lags=lags, fixed_b=fb).pvalue < 0.05 for fb in (False, True)]
    return out


def fixed_b_rates(reps: int = 10_000) -> None:
    """Rejection rates at 5% of the alpha t-tests (five assets, one traded factor, T = 240) and of the
    robust GRS test, with the normal or chi-square p-values and with ``fixed_b=True``, by lags: with
    independent errors, with errors of autocorrelation 0.5 and a factor of autocorrelation 0.3 (size),
    and with every alpha 0.3% a month in the autocorrelated design (power)."""
    labels = [f"lags={k}" for k in FIXED_B_LAGS] + ["GRS lags=4", "GRS lags=24"]
    for rho, alpha, what in (
        (0.0, 0.0, "size, independent"),
        (0.5, 0.0, "size, AR(1) 0.5"),
        (0.5, 0.003, "power"),
    ):
        rates = np.mean(samples(_fixed_b_sample, reps, 41, rho, alpha), axis=0).reshape(-1, 2)
        print(f"fixed_b, T=240, N=5, {what}, {reps} samples, at 5% (usual / fixed-b):")
        for label, (usual, fixed) in zip(labels, rates, strict=True):
            print(f"  {label:12s} {usual:.4f} / {fixed:.4f}", flush=True)
        if alpha == 0.0:  # lags 0 and 4 under AR(1) 0.5 are too few for any p-value to hold its size
            kept = np.append(rates[:6, 1] if rho == 0.0 else rates[2:6, 1], rates[7, 1])  # and "llsw"
            check(bool((kept < 0.07).all()), f"fixed-b t-tests keep their size ({what})")


def _bhj_sample(rng: np.random.Generator, t: int, psi: float, draws: int) -> list[float]:
    sd = np.array([0.04, 0.03])
    strong = 0.3 * sd + sd * rng.standard_normal((t, 2))
    r = strong @ rng.uniform(0.2, 1.6, (2, 25)) + 0.02 * rng.standard_normal((t, 25))
    f = np.hstack([strong, 0.03 * rng.standard_normal((t, 3))])
    res = apt.bryzgalova_huang_julliard(r, f, psi=psi, draws=draws, rng=rng)
    lo, hi = res.conf_int().T
    useless = slice(2, None)
    return [
        float(res.probabilities[:2].mean()),
        float(res.probabilities[useless].mean()),
        float(np.mean(res.probabilities[:2] > 0.5)),
        float(np.mean(res.probabilities[useless] > 0.5)),
        float(np.mean((lo[useless] > 0) | (hi[useless] < 0))),
    ]


def bhj_selection_rates(reps: int = 10_000, draws: int = 2000) -> None:
    """bryzgalova_huang_julliard on two factors (Sharpe ratio 0.3 per period) that price 25 assets and
    three useless ones: mean posterior probabilities, how often each kind is above 1/2, and how often a
    useless factor's 95% interval excludes zero. 2,000 draws in each sample's chain."""
    for t, psi in ((240, 20), (600, 20), (1200, 20), (600, 1)):
        x = np.array(samples(_bhj_sample, reps, 61, t, psi, draws))
        m = x.mean(axis=0)
        print(
            f"BHJ T={t} psi={psi}, {reps} samples of {draws} draws: probability true {m[0]:.3f}, useless "
            f"{m[1]:.3f}; above 1/2: true {m[2]:.3f}, useless {m[3]:.3f}; "
            f"useless interval excludes 0 {m[4]:.4f}",
            flush=True,
        )
        check(bool(m[4] < 0.05), f"BHJ useless factors' intervals (T={t}, psi={psi})")
        if psi == 20 and t >= 600:
            check(bool(m[0] > m[1] + 0.2), f"BHJ separates true from useless factors (T={t})")


def _kns_sample(rng: np.random.Generator, t: int, kappa: float) -> list[float]:
    h = 25
    d = 0.0016 / np.arange(1, h + 1) ** 1.5  # variances of the principal components, decaying
    q = np.linalg.qr(rng.standard_normal((h, h)))[0]
    sigma = (q * d) @ q.T
    b = rng.standard_normal(h) * kappa / np.sqrt(d.sum())  # the prior: E[b' Sigma b] = kappa^2
    mu = sigma @ b
    x = mu + rng.standard_normal((t, h)) @ (q * np.sqrt(d)).T

    def r2(coef: np.ndarray) -> float:  # out of sample: on the population moments
        e = mu - sigma @ coef
        return float(1 - e @ e / (mu @ mu))

    res = apt.kozak_nagel_santosh(x)
    ols = np.linalg.solve(np.cov(x, rowvar=False), x.mean(axis=0))
    fixed = apt.kozak_nagel_santosh(x, kappa=kappa).params
    return [r2(res.params), r2(ols), r2(fixed), float(np.log(res.kappa / kappa))]


def kns_shrinkage_rates(reps: int = 10_000) -> None:
    """kozak_nagel_santosh on 25 portfolios whose SDF coefficients are drawn from the paper's prior
    (root expected maximum squared Sharpe ratio kappa per period): the out-of-sample R-squared of the
    means, on the population moments, with kappa chosen by 3-fold cross-validation, with the true kappa,
    and without shrinkage (b = Sigma^-1 mu); and the median ratio of the chosen kappa to the true one."""
    for t, kappa in ((240, 0.3), (600, 0.3), (600, 0.1)):
        x = np.array(samples(_kns_sample, reps, 71, t, kappa))
        m, med = x[:, :3].mean(axis=0), float(np.exp(np.median(x[:, 3])))
        print(
            f"KNS T={t} kappa={kappa}, {reps} samples: out-of-sample R2 cross-validated {m[0]:.3f}, "
            f"true kappa {m[2]:.3f}, no shrinkage {m[1]:.3f}; median chosen/true kappa {med:.2f}",
            flush=True,
        )
        gain = x[:, 0] - x[:, 1]  # paired, so the band is three standard errors of the mean difference
        print(f"  gain over no shrinkage {gain.mean():.4f} (standard error {gain.std() / np.sqrt(reps):.4f})")
        check(
            bool(gain.mean() > 3 * gain.std() / np.sqrt(reps)),
            f"KNS shrinkage beats none (T={t}, kappa={kappa})",
        )
        check(
            bool(m[0] > m[2] - 0.15), f"KNS cross-validation close to the true kappa (T={t}, kappa={kappa})"
        )


def _mcs_null_sample(rng: np.random.Generator, t: int, rho: float, gap: float) -> list[float]:
    e = rng.standard_normal((t, 5)) + rng.standard_normal((t, 1))  # a common shock, as in forecast losses
    for i in range(1, t):
        e[i] += rho * e[i - 1]
    losses = 1 + 0.3 * e + np.array([0, 0, 0, gap, 2 * gap])
    out = []
    for method in ("range", "max"):
        res = apt.model_confidence_set(losses, method=method, confidence_level=0.9, rng=rng)
        out += [
            float(not {"model_0", "model_1", "model_2"} <= set(res.included)),
            float("model_4" in res.eliminated),
        ]
    return out


def _oos_sample(rng: np.random.Generator, t: int) -> list[float]:
    sd = np.array([0.045, 0.03])
    f = np.array([0.006, 0.004]) + sd * rng.standard_normal((t, 2))
    r = f @ rng.uniform(0.3, 1.4, (2, 10)) + 0.02 * rng.standard_normal((t, 10))
    noise = 0.03 * rng.standard_normal((t, 1))
    models = {"CAPM": f[:, :1], "true": f, "true + noise": np.hstack([f, noise])}
    res = apt.out_of_sample(r, models)
    mcs = res.model_confidence_set(confidence_level=0.9, rng=rng)
    return [
        *res.predictive_rsquared,
        *res.sharpe_ratios,
        float("true" in mcs.included),
        float("CAPM" in mcs.eliminated),
    ]


def mcs_rates(reps: int = 10_000) -> None:
    """The model confidence set (90%, 999 draws, automatic blocks) on five models' losses with a common
    shock, independent or with autocorrelation 0.4, T = 250: how often it leaves out one of the three
    equally good models (at most 10% in theory) and drops the worst, for loss gaps of 0, 0.05 and 0.1
    (standard deviation of the losses about 0.5). Then out_of_sample on ten assets priced by two traded
    factors, with the CAPM, the true model and the true model plus a useless factor, T = 480, a rolling
    window of 240: mean predictive R-squared and Sharpe ratios, how often the true model is in the 90%
    set and the CAPM out."""
    for rho, gap in ((0.0, 0.0), (0.4, 0.0), (0.4, 0.05), (0.4, 0.1)):
        x = np.array(samples(_mcs_null_sample, reps, 81, 250, rho, gap)).mean(axis=0)
        print(
            f"MCS T=250 autocorrelation {rho} gap {gap}, {reps} samples: leaves out a best model (range / "
            f"max) {x[0]:.4f} / {x[2]:.4f}; drops the worst {x[1]:.4f} / {x[3]:.4f}",
            flush=True,
        )
        if (
            rho == 0
        ):  # with autocorrelated losses it leaves out 10% to 15% (arch's MCS 15% to 25%): reported only
            check(bool(x[0] < 0.115 and x[2] < 0.115), "MCS keeps the best models (independent losses)")
        if gap == 0.1:
            check(bool(x[1] > 0.95 and x[3] > 0.95), "MCS drops a clearly worse model")
    x = np.array(samples(_oos_sample, reps, 82, 480)).mean(axis=0)
    print(
        f"out_of_sample T=480 window 240, {reps} samples: predictive R2 CAPM {x[0]:.4f}, true {x[1]:.4f}, "
        f"true + noise {x[2]:.4f}; Sharpe ratio {x[3]:.3f}, {x[4]:.3f}, {x[5]:.3f}; true model in the 90% "
        f"set {x[6]:.4f}, CAPM dropped {x[7]:.4f}",
        flush=True,
    )
    check(bool(x[6] > 0.885), "out_of_sample: the true model stays in the 90% set")


def _advise_sample(rng: np.random.Generator, kind: str) -> list[float]:
    t, n = 240, 12
    f = 0.005 + 0.04 * rng.standard_normal((t, 2))
    e = 0.02 * rng.standard_normal((t, n))
    if kind == "autocorrelated":
        for i in range(1, t):
            e[i] += 0.3 * e[i - 1]
    r = f @ rng.uniform(0.5, 1.5, (2, n)) + e
    if kind == "missing factor":
        r += 0.02 * rng.standard_normal((t, 1)) @ rng.uniform(0.2, 1, (1, n))
    if kind == "useless factor":
        f = np.hstack([f, 0.04 * rng.standard_normal((t, 1))])
    advice = apt.advise(r, f, traded=True)
    called = {rec.function for rec in advice.recommendations}
    missing = "giglio_xiu" in called or any("a factor may be missing" in x for x in advice.findings)  # N < 20
    return [float(advice.chosen_lags == "auto"), float(missing), float("rank_test" in called)]


def advise_rates(reps: int = 10_000) -> None:
    """How often each diagnostic of advise fires: on clean data (two traded factors price 12 assets,
    T = 240), with AR(1) residuals of 0.3, with a factor missing from the model (loadings 0.2 to 1, as
    volatile as the residuals) and with a useless third factor. Each is a 5% test (the autocorrelation
    one with a Bonferroni correction), so on clean data each should fire at most about 5% of the time."""
    for kind in ("clean", "autocorrelated", "missing factor", "useless factor"):
        x = np.array(samples(_advise_sample, reps, 91, kind)).mean(axis=0)
        print(
            f"advise, {kind}, {reps} samples: Newey-West lags {x[0]:.4f}, missing-factor checks {x[1]:.4f}, "
            f"rank_test (weak betas) {x[2]:.4f}",
            flush=True,
        )
        if kind == "clean":
            check(bool((x < 0.06).all()), "advise: diagnostics fire at most 5% on clean data")
        else:  # each diagnostic finds what it looks for
            k = {"autocorrelated": 0, "missing factor": 1, "useless factor": 2}[kind]
            check(bool(x[k] > 0.8), f"advise: the {kind} is found")


def _missing_factor_flag_sample(rng: np.random.Generator, t: int, n: int, kind: str) -> list[float]:
    f = 0.04 * rng.standard_normal((t, 3))
    e = rng.standard_normal((t, n))
    if kind == "volatility":  # a log volatility common to all the residuals, AR(1) 0.95; t(5) errors
        h = np.zeros(t)
        for i in range(1, t):
            h[i] = 0.95 * h[i - 1] + 0.25 * rng.standard_normal()
        e = rng.standard_t(5, (t, n)) * np.exp(h / 2)[:, None]
    if kind == "autocorrelated":
        for i in range(1, t):
            e[i] += 0.5 * e[i - 1]
    e = e * rng.uniform(0.01, 0.03, n)
    loading = {"missing": 0.5, "weak missing": 0.25}.get(kind)
    if loading:  # both signs, so that they average zero
        e += 0.02 * rng.standard_normal((t, 1)) @ rng.normal(0, loading, (1, n))
    r = f @ rng.uniform(0.5, 1.5, (3, n)) + e
    return [
        float(apt.fama_macbeth(r, f).missing_factor),
        float(apt.pesaran_cd(r, f, robust=True).pvalue < 0.05),
    ]


def _priced_missing_premium_sample(rng: np.random.Generator) -> list[float]:
    t, n = 600, 100
    b = rng.normal(0, 0.6, n)
    c = 0.6 * b + rng.normal(0, 0.5, n)  # loadings on the missing factor, related to the betas
    f = 0.04 * rng.standard_normal((t, 1))
    r = 0.002 * b + 0.005 * c + f @ b[None] + 0.03 * rng.standard_normal((t, 1)) @ c[None]
    r += 0.02 * rng.standard_normal((t, n))
    fm, gx = apt.fama_macbeth(r, f), apt.giglio_xiu(r, f)
    out = [float(fm.missing_factor)]
    for res in (fm, gx):
        low, high = res.conf_int()[-1]
        out += [float(res.risk_premia[-1]), float(low <= 0.002 <= high)]
    return out


def missing_factor_rates(reps: int = 2_000) -> None:
    """The ``missing_factor`` of fama_macbeth and advise: how often it fires on residuals without a common
    factor (independent; t(5) with volatility that moves in common; AR(1) 0.5) and with one whose loadings
    average zero (standard deviation 0.5 or 0.25, times a factor of 2%, beside residuals of 1% to 3%), next
    to the robust pesaran_cd. Then the premium of a factor (0.2% a month) when a priced factor is missing."""
    for kind in ("independent", "volatility", "autocorrelated", "missing", "weak missing"):
        for t in (60, 120, 240, 600):
            cells = []
            for n in (10, 25, 100, 500):
                x = np.array(
                    samples(
                        _missing_factor_flag_sample, reps if n < 500 else max(2, reps // 4), 97, t, n, kind
                    )
                )
                cells.append(f"N={n} {x[:, 0].mean():.3f} (CD {x[:, 1].mean():.3f})")
                if "missing" not in kind:
                    check(x[:, 0].mean() < 0.03, f"missing_factor fires at T={t}, N={n}, {kind}")
                elif kind == "missing" and n >= 25:
                    check(x[:, 0].mean() > 0.9, f"missing_factor finds the factor at T={t}, N={n}")
            print(f"missing_factor, {kind}, T={t}: " + ", ".join(cells), flush=True)
    x = np.array(samples(_priced_missing_premium_sample, reps, 98))
    m = x.mean(axis=0)
    print(
        f"a priced factor missing, true premium 0.200%: flagged {m[0]:.3f}; "
        f"fama_macbeth mean {100 * m[1]:.3f}%, 95% coverage {m[2]:.3f}; "
        f"giglio_xiu mean {100 * m[3]:.3f}%, coverage {m[4]:.3f}"
    )
    check(m[0] > 0.99 and m[4] > 0.9 and m[2] < 0.8, "a priced missing factor biases fama_macbeth only")


def _skilled_funds_sample(
    rng: np.random.Generator, t: int, n: int, kind: str, bad: float, good: float
) -> list[float]:
    """Funds on five factors; ``bad`` of them have alphas from N(-2s, s^2) and ``good`` from N(2s, s^2)."""
    hidden = {"no hidden factor": 0, "two hidden factors": 2}.get(kind, 1)
    size = np.array([0.045, 0.03, 0.03, 0.02, 0.03 if kind != "weak hidden factor" else 0.01])
    f = np.array([0.005, 0.002, 0.003, 0.003, 0.2 * size[4]]) + size * rng.standard_normal((t, 5))
    e = rng.standard_normal((t, n))
    if kind == "volatility":  # a log volatility common to all the residuals, AR(1) 0.95; t(5) errors
        h = np.zeros(t)
        for i in range(1, t):
            h[i] = 0.95 * h[i - 1] + 0.25 * rng.standard_normal()
        e = rng.standard_t(5, (t, n)) / np.sqrt(5 / 3) * np.exp(h / 2 - 0.16)[:, None]
    r = f @ rng.normal([[0.8], [0.1], [0], [0], [0]], [[0.3], [0.3], [0.3], [0.4], [0.4]], (5, n))
    r += e * rng.uniform(0.01, 0.025, n)
    s = 0.0021 * np.sqrt(240 / t)
    u = rng.random(n)
    alpha = np.where(u < bad, rng.normal(-2 * s, s, n), np.where(u < bad + good, rng.normal(2 * s, s, n), 0))
    r += alpha
    known = f[:, : 5 - hidden]
    out = []
    for res in (
        apt.giglio_liao_xiu(r, f),
        apt.giglio_liao_xiu(r, known, n_components=0),
        apt.giglio_liao_xiu(r, known),
        apt.giglio_liao_xiu(r, known, n_components=hidden + 1),
    ):
        named = res.pvalues <= 0.05
        out += [
            (named & (alpha <= 0)).sum() / max(1, named.sum()),
            named[alpha > 0].sum() / max(1, (alpha > 0).sum()),
        ]
        found = res.n_components
    printed = apt.giglio_liao_xiu(r, known, small_sample=False)
    named = printed.pvalues <= 0.05
    out += [float(printed.n_components), float(found), (named & (alpha <= 0)).sum() / max(1, named.sum())]
    return [*out, named[alpha > 0].sum() / max(1, (alpha > 0).sum())]


def _funds_with_gaps_sample(rng: np.random.Generator, t: int, n: int, hidden: int, gaps: str) -> list[float]:
    """The funds of ``_skilled_funds_sample`` (10% bad, 10% good) with returns missing."""
    f = np.array([0.005, 0.002, 0.003, 0.003, 0.006])
    f = f + np.array([0.045, 0.03, 0.03, 0.03, 0.03]) * rng.standard_normal((t, 5))
    r = f @ rng.normal([[0.8], [0.1], [0], [0], [0]], [[0.3], [0.3], [0.3], [0.4], [0.4]], (5, n))
    r += rng.standard_normal((t, n)) * rng.uniform(0.01, 0.025, n)
    s, u = 0.0021 * np.sqrt(240 / t), rng.random(n)
    alpha = np.where(u < 0.1, rng.normal(-2 * s, s, n), np.where(u < 0.2, rng.normal(2 * s, s, n), 0))
    r += alpha
    if gaps == "30% at random":
        r[rng.random((t, n)) < 0.3] = np.nan
    for i in range(n):
        if gaps == "opens and closes" and rng.random() < 0.7:  # any 36 periods or more
            life = rng.integers(36, t + 1)
            start = rng.integers(0, t - life + 1)
            r[:start, i], r[start + life :, i] = np.nan, np.nan
        if gaps == "closes after bad returns" and i % 2:  # may close after one of its worst years
            year = np.convolve(r[:, i], np.ones(12), "valid")
            end = np.arange(12, t + 1)
            closes = np.flatnonzero(
                (year < np.quantile(year, 0.03)) & (end >= 36) & (rng.random(len(end)) < 0.25)
            )
            if len(closes):
                r[end[closes[0]] :, i] = np.nan
        if gaps == "most open halfway" and i % 5:
            r[: t // 2, i] = np.nan
    known = f[:, : 5 - hidden]
    out = []
    for x, p in ((f, 0), (known, 0), (known, None), (known, hidden + 1)):
        res = apt.giglio_liao_xiu(r, x, n_components=p, unbalanced=True)
        named = res.pvalues <= 0.05
        out += [(named & (alpha <= 0)).sum() / max(1, named.sum()), named[alpha > 0].mean()]
        if p is None:
            found = res.n_components
    return [*out, float(found), float(np.isnan(r).mean())]


def giglio_liao_xiu_rates(reps: int = 1_000) -> None:
    """giglio_liao_xiu at a false discovery rate of 5%: the share of wrong names and of the positive alphas
    found. First as in Giglio, Liao and Xiu (2021), Table 1 (T = 240, N = 1,000, five factors, one hidden):
    their factors come from hedge fund data and the size of their alphas is not given, so it is chosen here
    to give the power of their column (a). Then other sample sizes, hidden factors and residuals."""

    def show(label: str, x: np.ndarray, *paper: str) -> None:
        cells = []
        for j, name in enumerate(("all factors", "hidden ignored", "default", "one too many")):
            given = f" [paper {paper[j]}]" if j < len(paper) else ""
            cells.append(f"{name} {100 * x[:, 2 * j].mean():.1f} / {100 * x[:, 2 * j + 1].mean():.1f}{given}")
        if x.shape[1] > 10:
            cells.append(f"as the paper prints it {100 * x[:, 10].mean():.1f} / {100 * x[:, 11].mean():.1f}")
        spread = " ".join(f"{100 * x[:, 2 * j].std():.1f}" for j in range(4))
        print(
            f"{label}: {', '.join(cells)}; spread of the share {spread}; found {x[:, 8].mean():.2f}",
            flush=True,
        )

    published = {
        (0.1, 0.1): ("5.2 / 64.8", "8.1 / 53.6", "5.6 / 65.5"),
        (0.1, 0.3): ("3.7 / 71.3", "4.9 / 60.1", "3.9 / 72.0"),
        (0.3, 0.1): ("3.9 / 62.1", "6.5 / 51.3", "5.0 / 63.7"),
    }
    for (bad, good), paper in published.items():
        args = (240, 1000, "one hidden factor", bad, good)
        x = np.array(samples(_skilled_funds_sample, max(2, reps // 2), 101, *args))
        show(f"their design, {bad:.0%} bad and {good:.0%} good", x, *paper)
        check(bool(x[:, 4].mean() < 0.065), f"giglio_liao_xiu false discoveries, {bad} bad, {good} good")
    for kind in (
        "no hidden factor",
        "one hidden factor",
        "two hidden factors",
        "weak hidden factor",
        "volatility",
    ):
        for t, n in ((60, 200), (120, 50), (120, 200), (240, 50), (240, 200), (600, 200)):
            x = np.array(samples(_skilled_funds_sample, reps, 102, t, n, kind, 0.1, 0.1))
            show(f"{kind}, T={t}, N={n}", x)
            if kind != "weak hidden factor":
                check(bool(x[:, 4].mean() < 0.085), f"giglio_liao_xiu, {kind}, T={t}, N={n}")
    for gaps in ("30% at random", "opens and closes", "closes after bad returns", "most open halfway"):
        for hidden in (1, 2):
            for t, n in ((120, 200), (240, 200)):
                x = np.array(samples(_funds_with_gaps_sample, max(2, reps // 2), 103, t, n, hidden, gaps))
                show(f"{gaps} ({x[:, 9].mean():.0%} missing), {hidden} hidden, T={t}, N={n}", x)
                check(bool(x[:, 4].mean() < 0.085), f"giglio_liao_xiu, {gaps}, {hidden} hidden, T={t}, N={n}")


def _hard_funds_sample(
    rng: np.random.Generator, t: int, n: int, hidden: int, share: float, size: float, sharpe: float, kind: str
) -> list[float]:
    """The same funds; the hidden factors, of volatility ``size`` and yearly Sharpe ratio ``sharpe``, are held
    by ``share`` of the funds each, with loadings N(0.5, 0.2^2)."""
    f = np.array([0.005, 0.002, 0.003, 0.003]) + np.array([0.045, 0.03, 0.03, 0.03]) * rng.standard_normal(
        (t, 4)
    )
    h = size * (sharpe / np.sqrt(12) + rng.standard_normal((t, hidden)))
    e = rng.standard_normal((t, n))
    if kind == "volatility moves together":
        level = np.zeros(t)
        for i in range(1, t):
            level[i] = 0.9 * level[i - 1] + 0.3 * rng.standard_normal()
        e *= np.exp(level - level.std() ** 2)[:, None]
    unequal = kind == "volatilities 0.3% to 6%"
    e *= np.exp(rng.uniform(np.log(0.003), np.log(0.06), n)) if unequal else rng.uniform(0.01, 0.025, n)
    r = f @ rng.normal([[0.8], [0.1], [0], [0]], [[0.3], [0.3], [0.3], [0.4]], (4, n)) + e
    r += h @ (rng.normal(0.5, 0.2, (hidden, n)) * (rng.random((hidden, n)) < share))
    s, u = 0.0021 * np.sqrt(240 / t), rng.random(n)
    alpha = np.where(u < 0.1, rng.normal(-2 * s, s, n), np.where(u < 0.2, rng.normal(2 * s, s, n), 0))
    out = []
    for x, p in ((np.hstack([f, h]), 0), (f, None), (f, hidden), (f, hidden + 1)):
        res = apt.giglio_liao_xiu(r + alpha, x, n_components=p)
        named = res.pvalues <= 0.05
        out += [(named & (alpha <= 0)).sum() / max(1, named.sum()), named[alpha > 0].mean()]
        out += [res.n_components] if p is None else []
    named = apt.giglio_liao_xiu(r + alpha, f, small_sample=False).pvalues <= 0.05
    return [*out, (named & (alpha <= 0)).sum() / max(1, named.sum()), named[alpha > 0].mean()]


def _shared_style_sample(rng: np.random.Generator, good: float, tilt: float) -> list[float]:
    """400 funds over 240 months with a hidden style, on which the skilled funds load by ``tilt`` more."""
    t, n = 240, 400
    f = np.array([0.005, 0.002, 0.003, 0.003]) + np.array([0.045, 0.03, 0.03, 0.03]) * rng.standard_normal(
        (t, 4)
    )
    style = 0.006 + 0.03 * rng.standard_normal((t, 1))
    size, skilled = rng.uniform(0.01, 0.025, n), np.arange(n) < good * n
    r = f @ rng.normal([[0.8], [0.1], [0], [0]], [[0.3], [0.3], [0.3], [0.4]], (4, n))
    r += style * (rng.normal(0, 0.4, n) + tilt * skilled) + size * rng.standard_normal((t, n))
    r += 0.3 * size * skilled
    out = []
    for x in (np.hstack([f, style]), f):
        named = apt.giglio_liao_xiu(r, x).pvalues <= 0.05
        out += [100 * (named & ~skilled).sum() / max(1, named.sum()), 100 * named[skilled].mean()]
    return out


def hard_funds_rates(reps: int = 1_000) -> None:
    """giglio_liao_xiu where hidden factors are weak or held by few funds, or volatilities differ."""
    for t, n, hidden, share, size, sharpe, kind in (
        (240, 200, 1, 0.05, 0.015, 0.7, "ordinary"),
        (240, 200, 1, 0.05, 0.015, 1.4, "ordinary"),
        (240, 200, 1, 0.2, 0.01, 1.4, "ordinary"),
        (120, 500, 1, 0.2, 0.02, 0.5, "volatility moves together"),
        (120, 500, 1, 0.2, 0.02, 1.0, "volatility moves together"),
        (120, 500, 3, 0.2, 0.02, 0.7, "volatility moves together"),
        (120, 500, 1, 0.2, 0.02, 0.5, "volatilities 0.3% to 6%"),
        (120, 500, 1, 0.2, 0.02, 1.0, "volatilities 0.3% to 6%"),
        (120, 500, 3, 0.2, 0.02, 0.7, "volatilities 0.3% to 6%"),
    ):
        x = np.array(samples(_hard_funds_sample, reps, 105, t, n, hidden, share, size, sharpe, kind))
        x[:, [0, 1, 2, 3, 5, 6, 7, 8, 9, 10]] *= 100
        m = x.mean(axis=0)
        print(
            f"{hidden} held by {share:.0%}, volatility {size:.1%}, Sharpe {sharpe}, {kind}, T={t}, N={n}: "
            f"wrong / found: all factors {m[0]:.1f} / {m[1]:.0f}, default {m[2]:.1f} / {m[3]:.0f} "
            f"({m[4]:.2f} counted), right number {m[5]:.1f} / {m[6]:.0f}, one more {m[7]:.1f} / {m[8]:.0f}, "
            f"as the paper prints it {m[9]:.1f} / {m[10]:.0f}",
            flush=True,
        )
        if kind != "ordinary":
            check(bool(m[5] < 8), f"giglio_liao_xiu, {hidden} hidden, {kind}, Sharpe {sharpe}")
    for good in (0.1, 0.3):
        for tilt in (0.0, 0.4, 0.8):
            m = np.mean(samples(_shared_style_sample, reps, 106, good, tilt), axis=0)
            print(
                f"{good:.0%} skilled, which load {tilt} more on a hidden style: wrong / found: all factors "
                f"{m[0]:.1f} / {m[1]:.0f}, default {m[2]:.1f} / {m[3]:.0f}",
                flush=True,
            )


def _smoothed_funds_sample(rng: np.random.Generator, t: int, n: int, gaps: bool, kind: str) -> list[float]:
    """The same funds with autocorrelated residuals of the same variance, or with returns that are moving
    averages (Getmansky, Lo and Makarov 2004); the alphas are larger where the means are less certain."""
    f = np.array([0.005, 0.002, 0.003, 0.003, 0.006])
    f = f + np.array([0.045, 0.03, 0.03, 0.03, 0.03]) * rng.standard_normal((t + 2, 5))
    z = rng.standard_normal((t + 60, n))
    theta = np.where(rng.random(n) < 0.5, [[0.5], [0.3], [0.2]], [[1.0], [0.0], [0.0]])
    if kind == "returns smoothed":
        e, ratio = z, np.full(n, 1.0)
    elif kind == "moving average":
        e = theta[0] * z + theta[1] * np.roll(z, 1, axis=0) + theta[2] * np.roll(z, 2, axis=0)
        ratio = 1 / (theta**2).sum(axis=0)
        e = e * np.sqrt(ratio)
    elif kind == "slow and fast":  # half the variance is white noise
        e = np.sqrt(0.5) * (_ar1(z, np.full(n, 0.8)) + rng.standard_normal(z.shape))
        ratio = np.full(n, 5.0)
    else:
        rho = rng.uniform(0, 0.6, n) if kind == "0 to 0.6" else np.full(n, float(kind))
        e, ratio = _ar1(z, rho), (1 + rho) / (1 - rho)
    r = f @ rng.normal([[0.8], [0.1], [0], [0], [0]], [[0.3], [0.3], [0.3], [0.4], [0.4]], (5, n))
    r += e[-t - 2 :] * rng.uniform(0.01, 0.025, n)
    s, u = 0.0021 * np.sqrt(240 / t * ratio.mean()), rng.random(n)
    alpha = np.where(u < 0.1, rng.normal(-2 * s, s, n), np.where(u < 0.2, rng.normal(2 * s, s, n), 0))
    r += alpha
    if kind == "returns smoothed":
        r[2:] = theta[0] * r[2:] + theta[1] * r[1:-1] + theta[2] * r[:-2]
    r, now, lagged = r[2:], f[2:, :4], np.hstack([f[2:, :4], f[1:-1, :4], f[:-2, :4]])
    for i in range(n if gaps else 0):
        if rng.random() < 0.7:
            life = rng.integers(36, t + 1)
            start = rng.integers(0, t - life + 1)
            r[:start, i], r[start + life :, i] = np.nan, np.nan
    out = []
    for x, lags in ((now, 0), (now, 4), *([(lagged, 0), (lagged, 4)] if kind == "returns smoothed" else [])):
        named = apt.giglio_liao_xiu(r, x, lags=lags, unbalanced=gaps).pvalues <= 0.05
        out += [(named & (alpha <= 0)).sum() / max(1, named.sum()), named[alpha > 0].mean()]
    return out


def _ar1(z: np.ndarray, rho: np.ndarray) -> np.ndarray:
    e = z.copy()
    for i in range(1, len(e)):
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho**2) * z[i]
    return e


def smoothed_funds_rates(reps: int = 1_000) -> None:
    """giglio_liao_xiu with autocorrelated returns at a false discovery rate of 5%, without lags and with 4:
    the share of wrong names and of the positive alphas found."""
    for gaps, t, n in (
        (False, 240, 200),
        (False, 120, 200),
        (False, 60, 200),
        (False, 240, 1000),
        (True, 240, 200),
        (True, 120, 200),
    ):
        for kind in (
            *("0", "0.1", "0.2", "0.4", "0.6", "0 to 0.6"),
            *("moving average", "slow and fast", "returns smoothed"),
        ):
            x = 100 * np.mean(
                samples(_smoothed_funds_sample, max(2, reps // (5 if n > 200 else 2)), 104, t, n, gaps, kind),
                axis=0,
            )
            cells = [
                f"{name} {a:.1f} / {b:.1f}"
                for name, a, b in zip(
                    ("no lags", "4 lags", "lagged factors, no lags", "lagged factors, 4 lags"),
                    x[::2],
                    x[1::2],
                    strict=False,
                )
            ]
            print(f"{kind}, gaps={gaps}, T={t}, N={n}: {', '.join(cells)}", flush=True)
            if kind[0] in "0m":
                check(bool(x[2] < 10), f"giglio_liao_xiu with 4 lags, {kind}, gaps={gaps}, T={t}, N={n}")


def _autocorrelated_sample(rng: np.random.Generator, n: int, t: int, rho: float) -> list[float]:
    def series(scale: float, columns: int) -> np.ndarray:
        z = rng.standard_normal((t + 50, columns))
        for i in range(1, len(z)):
            z[i] = rho * z[i - 1] + np.sqrt(1 - rho**2) * z[i]
        return scale * z[50:]

    f, useless = 0.005 + series(0.04, 1), series(0.04, 1)
    r = f @ rng.uniform(0.5, 1.5, (1, n)) + series(0.02, n)
    both = np.hstack([f, useless])
    pvalues = [
        apt.grs(r, f, robust=True, lags="llsw", fixed_b=True).pvalue,
        apt.pesaran_yamagata(r, f, small_sample=False).pvalue,
        apt.csrt(r, f, robust=True, lags="auto", fixed_b=False).pvalue,
        apt.rsquared_value_test(r, f, lags="llsw").pvalue,
        apt.premia_test(r, f, [0.005], lags="auto", fixed_b=False).pvalue,
        apt.rank_test(r, both, lags="auto", bootstrap=0).pvalue,
        apt.rank_test(r, both, lags="auto", bootstrap=199, rng=rng).pvalue,
        apt.beta_test(r, both, robust=True, lags="auto", bootstrap=0)[1].pvalue,
        apt.beta_test(r, both, robust=True, lags="auto", bootstrap=199, rng=rng)[1].pvalue,
    ]
    return [float(x < 0.05) for x in pvalues]


def autocorrelated_sizes(reps: int = 10_000) -> None:
    """Why advise leaves some tests out with autocorrelated data: size at 5% when one traded factor prices
    the assets exactly, a second factor is useless and factors and errors are AR(1)."""
    names = (
        "robust grs llsw fixed-b",
        "pesaran_yamagata",
        "robust csrt",
        "rsquared_value_test llsw",
        "premia_test ar",
        "rank_test",
        "rank_test bootstrap",
        "beta_test robust",
        "beta_test bootstrap",
    )
    for n, t, rho in ((25, 400, 0.5), (25, 240, 0.5), (12, 240, 0.5), (25, 400, 0.2)):
        x = np.array(samples(_autocorrelated_sample, reps, 92, n, t, rho)).mean(axis=0)
        text = ", ".join(f"{name} {v:.4f}" for name, v in zip(names, x, strict=True))
        print(f"AR(1) {rho}, N={n}, T={t}, {reps} samples: {text}", flush=True)
        check(bool(x[3] < 0.12), f"rsquared_value_test keeps its size, N={n}, T={t}, AR {rho}")


def _nested_rsquared_sample(rng: np.random.Generator, alpha: np.ndarray, b: np.ndarray) -> list[bool]:
    f = 0.02 + 0.04 * rng.standard_normal((250, 1))
    f = np.hstack([f, 0.7 * f + 0.02 * rng.standard_normal((250, 1))])
    r = alpha + f @ b + 0.04 * rng.standard_normal((250, 20))
    premia = apt.fama_macbeth(r, f)
    old = 2 * stats.norm.sf(abs(premia.tstats("misspecification_robust")[2]))
    return [apt.rsquared_test(r, f[:, :1], f, fixed_b=False).pvalue < 0.05, bool(old < 0.05)]


def nested_rsquared_size(reps: int = 10_000) -> None:
    """rsquared_test with nested models when the extra factor has a premium only through its correlation (0.8)
    with the other: the two models have the same R-squared, and miss the mean returns by the same alphas."""
    rng = np.random.default_rng(5)
    b = np.vstack([rng.normal(1, 0.5, 20), rng.normal(0.5, 0.5, 20)])
    x = np.vstack([np.ones(20), b])
    alpha = 0.01 * rng.normal(size=20)
    alpha -= alpha @ np.linalg.pinv(x) @ x
    size, old = np.array(samples(_nested_rsquared_sample, reps, 93, alpha, b)).mean(axis=0)
    print(f"nested rsquared_test, {reps} samples: rejects {size:.4f}; the test of the premium {old:.4f}")
    check(abs(size - 0.05) < 0.015, "nested rsquared_test size")


def _nonnested_rsquared_sample(
    rng: np.random.Generator, t: int, b: np.ndarray, alpha: np.ndarray
) -> list[bool]:
    f = 0.005 + 0.04 * rng.standard_normal((t, 2))
    r = alpha + f @ b + 0.02 * rng.standard_normal((t, b.shape[1]))
    return [apt.rsquared_test(r, f[:, :1], f[:, 1:], weighting=w).pvalue < 0.05 for w in ("ols", "gls")]


def nonnested_rsquared_size(reps: int = 10_000) -> None:
    """rsquared_test with two one-factor models that are mirror images: every asset has a twin with the two
    betas swapped and the same alpha, so both are misspecified and have the same R-squared."""
    half = np.random.default_rng(7).uniform(0.4, 1.6, (2, 6))
    alpha = np.tile(0.002 * np.random.default_rng(8).standard_normal(6), 2)
    for t in (60, 120, 240, 600, 1200):
        x = samples(_nonnested_rsquared_sample, reps, 94, t, np.hstack([half, half[::-1]]), alpha)
        ols, gls = np.array(x).mean(axis=0)
        print(f"non-nested rsquared_test, T={t}, {reps} samples: OLS {ols:.4f}, GLS {gls:.4f}", flush=True)
        check(ols < 0.15 and gls < 0.07, f"non-nested rsquared_test size, T={t}")


HL_SETTINGS = (
    ("useless candidates, mean 0", 0.0, 0.0, False),
    ("useless candidates, mean 0.5%", 0.005, 0.0, False),
    ("first candidate priced", 0.0, 0.004, False),
    ("useless, mean 0, 20% missing", 0.0, 0.0, True),
)


def _harvey_liu_sample(
    rng: np.random.Generator, noise_mean: float, premium: float, unbalanced: bool
) -> list[bool]:
    t, n = 240, 25
    mkt = 0.006 + 0.045 * rng.standard_normal(t)
    cand = noise_mean + 0.03 * rng.standard_normal((t, 3))
    r = np.outer(mkt, 0.5 + rng.random(n)) + 0.03 * rng.standard_normal((t, n))
    if premium:
        cand[:, 0] += premium - noise_mean
        r += np.outer(cand[:, 0], rng.uniform(-1.0, 1.0, n))
    if unbalanced:
        r[rng.random((t, n)) < 0.2] = np.nan
    res = apt.harvey_liu(
        r, np.column_stack([mkt, cand]), baseline=[0], unbalanced=unbalanced, bootstrap=199, rng=rng
    )
    return [
        len(res.selected) > 0,
        res.single_pvalues[0]["factor_1"] <= 0.05,
        res.selected[:1] == ["factor_1"],
    ]


def harvey_liu_rates(reps: int = 10_000) -> None:
    """``harvey_liu`` with 25 assets priced by a market factor (the baseline), T = 240, three candidate
    factors and 199 bootstrap draws, at 5%: how often any candidate is selected, the single test of the first
    candidate rejects, and the first candidate is the one selected. Useless candidates with mean 0 (size),
    with mean 0.5% a month (the bootstrap, which demeans the candidates' null, then understates the spread
    of the statistic and over-rejects), the first candidate priced (0.4% a month, exposures from -1 to 1),
    and useless candidates with 20% of returns missing (``unbalanced=True``)."""
    print(
        f"harvey_liu, T=240, N=25, 3 candidates, {reps} samples, at 5%"
        " (any selected / single / first selected):"
    )
    for label, *args in HL_SETTINGS:
        rates = np.mean(samples(_harvey_liu_sample, reps, 51, *args), axis=0)
        print(f"  {label:32s} {rates[0]:.4f} / {rates[1]:.4f} / {rates[2]:.4f}", flush=True)
        if label.endswith("mean 0") or label.endswith("missing"):
            check(bool(rates[0] < 0.07 and rates[1] < 0.07), f"harvey_liu size ({label})")
        if label.endswith("0.5%"):
            check(bool(rates[0] > 0.1), "harvey_liu over-rejects useless candidates with a nonzero mean")


def _romano_wolf_sample(rng: np.random.Generator, tails: bool, priced: float) -> list[float]:
    t, n = 240, 50
    f = 0.005 + 0.04 * rng.standard_normal((t, 3))
    e = np.sqrt(0.5) * (rng.standard_normal((t, 1)) + rng.standard_normal((t, n)))
    if tails:  # t(4) errors with a common scale, so volatility moves in common
        e /= np.sqrt(rng.chisquare(4, (t, 1)) / 2)
    r = f @ rng.uniform(0.5, 1.5, (3, n)) + 0.03 * e
    r[:, :5] += priced
    res = apt.romano_wolf(r, f, bootstrap=399, rng=rng)
    holm = apt.adjust_pvalues(apt.alphas(r, f).pvalues())
    first = 5 if priced else 0
    return [
        (res.pvalues[first:] <= 0.05).any(),
        (holm[first:] <= 0.05).any(),
        (res.pvalues[:5] <= 0.05).mean(),
        (holm[:5] <= 0.05).mean(),
    ]


def romano_wolf_rates(reps: int = 10_000) -> None:
    """``romano_wolf`` with 50 test assets whose errors have correlation 0.5, three factors, T = 240 and 399
    draws, at 5%: how often it rejects any true null, and the share of five false ones (alphas of 0.7% a
    month) it finds, beside Holm's adjustment of normal p-values."""
    print(
        f"romano_wolf, T=240, N=50, {reps} samples, at 5% (any false rejection: RW / Holm; found: RW / Holm):"
    )
    for tails in (False, True):
        for priced in (0.0, 0.007):
            rates = np.mean(samples(_romano_wolf_sample, reps, 77, tails, priced), axis=0)
            label = f"{'t(4)' if tails else 'normal'} errors, {'5 alphas' if priced else 'no alpha'}"
            found = f"; {rates[2]:.4f} / {rates[3]:.4f}" if priced else ""
            print(f"  {label:26s} {rates[0]:.4f} / {rates[1]:.4f}{found}", flush=True)
            check(bool(rates[0] < 0.07), f"romano_wolf family-wise size ({label})")


MONOTONICITY = {
    "equal means": lambda n: np.zeros(n),
    "one flat step": lambda n: 0.01 * np.r_[np.arange(n - 1), n - 2],
    "rise of 0.2%": lambda n: 0.002 * np.arange(n),
    "rise of 0.4%": lambda n: 0.004 * np.arange(n),
}


def _monotonicity_sample(rng: np.random.Generator, n: int, label: str) -> list[bool]:
    x = 0.05 * rng.standard_normal((480, 1)) + 0.015 * rng.standard_normal((480, n)) + MONOTONICITY[label](n)
    p = [
        apt.monotonicity_test(x, method=method, bootstrap=399, rng=rng).pvalue
        for method in ("conservative", "patton_timmermann")
    ]
    return [v <= 0.05 for v in p]


def monotonicity_rates(reps: int = 10_000) -> None:
    """``monotonicity_test`` on 5 and 10 portfolios, T = 480 and 399 draws, at 5%: equal means, steep steps
    but one flat (both true nulls), and rises of 0.2% and 0.4% a month from each portfolio to the next."""
    print(f"monotonicity_test, T=480, {reps} samples, at 5% (conservative / patton_timmermann):")
    for n in (5, 10):
        for label in MONOTONICITY:
            rates = np.mean(samples(_monotonicity_sample, reps, 78, n, label), axis=0)
            print(f"  N={n:2d}, {label:14s} {rates[0]:.4f} / {rates[1]:.4f}", flush=True)
            if not label.startswith("rise"):
                check(bool(rates[0] < 0.07), f"monotonicity_test size (N={n}, {label})")
            if label == "one flat step":
                check(bool(rates[1] > 0.3), "patton_timmermann over-rejects with one flat step")


def _fgx_design(kind: str, n: int, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Mean returns, betas, factor covariance and the new factor's SDF loading, following Feng, Giglio and
    Xiu (2020), Internet Appendix A.1, steps 1-6, with a sparse structure: the new factor's covariances with
    the assets load on two of four priced controls, the other controls track those four, and the new factor
    itself is correlated with two controls. ``kind`` is redundant (SDF loading 0, covariances spanned by the
    controls'), useless (loading 0, unrelated covariances) or useful (loading 4)."""
    rng, s2 = np.random.default_rng(2020), 0.03**2
    sig_h = np.diag(np.full(p, s2))
    eta = np.zeros((1, p))
    eta[0, :2] = [0.4, 0.3]
    c1 = rng.standard_normal((n, 4)) * s2
    link = np.zeros((4, p - 4))
    link[rng.integers(0, 4, p - 4), np.arange(p - 4)] = rng.choice([-0.6, 0.6], p - 4)
    ch = np.hstack([c1, c1 @ link + rng.standard_normal((n, p - 4)) * s2 * 0.8])
    theta = np.zeros(p)
    theta[:2] = [0.7, 0.5]
    ce = rng.standard_normal(n) * s2 * (1.0 if kind == "useless" else 0.6)
    cg = (ce if kind == "useless" else ch @ theta + ce)[:, None]
    lam_g = 4.0 if kind == "useful" else 0.0
    mu = 0.004 + cg[:, 0] * lam_g + ch @ np.r_[4.0, -3.0, 3.0, 2.0, np.zeros(p - 4)]
    sig_v = np.block([[eta @ sig_h @ eta.T + 0.5 * s2, eta @ sig_h], [sig_h @ eta.T, sig_h]])
    return mu, np.hstack([cg, ch]) @ np.linalg.inv(sig_v), sig_v, lam_g


def _fgx_sample(
    rng: np.random.Generator, t: int, mu: np.ndarray, beta: np.ndarray, sig_v: np.ndarray, truth: float
) -> list[float]:
    v = rng.standard_normal((t, beta.shape[1])) @ np.linalg.cholesky(sig_v).T
    r = mu + v @ beta.T + 0.02 * rng.standard_t(5, (t, beta.shape[0])) / np.sqrt(5 / 3)
    res = apt.feng_giglio_xiu(r, v[:, :1], v[:, 1:], repeats=1, rng=rng)
    se = float(res.std_errors()[0])
    est, single = float(res.params[0]), float(res.params_single[0])
    return [abs(est - truth) > 1.96 * se, abs(single - truth) > 1.96 * se, est - truth, single - truth, se]


FGX_SETTINGS = ((480, 200, 50), (240, 100, 50), (480, 100, 100))


def feng_giglio_xiu_rates(reps: int = 10_000) -> None:
    """``feng_giglio_xiu`` in the simulation design of Feng, Giglio and Xiu (2020), Internet Appendix A.1
    (``_fgx_design``), with t(5) errors, one cross-validation split per sample (``repeats=1``): rejection
    at 5% of the true SDF loading and bias of the double-selection estimate and of the single-selection
    one, with the spread of the estimate against the mean standard error."""
    for t, n, p in FGX_SETTINGS:
        print(f"feng_giglio_xiu, T={t}, N={n}, {p} controls, {reps} samples (double / single selection):")
        for kind in ("redundant", "useless", "useful"):
            mu, beta, sig_v, truth = _fgx_design(kind, n, p)
            x = np.array(samples(_fgx_sample, reps, 52, t, mu, beta, sig_v, truth))
            print(
                f"  {kind:9s} rejects {x[:, 0].mean():.4f} / {x[:, 1].mean():.4f}"
                f"  bias {x[:, 2].mean():+.3f} / {x[:, 3].mean():+.3f}"
                f"  sd {x[:, 2].std():.3f}  mean se {x[:, 4].mean():.3f}",
                flush=True,
            )
            if 2 * p <= n:  # with as many controls as assets it over-rejects (documented)
                check(bool(x[:, 0].mean() < 0.1), f"feng_giglio_xiu size ({kind}, T={t}, N={n})")


def _fgx_few_assets_sample(rng: np.random.Generator, n: int, spread: float, noise: bool) -> list[float]:
    t, lam = 480, np.array([0.0, 4.0, 4.0, 0.0, 0.0, 0.0])
    v, b = 0.04 * rng.standard_normal((t, 6)), spread * rng.standard_normal((n, 6))
    if noise:
        b[:, 0] = 0  # no asset moves with the tested factor
    r = 0.004 + 0.04**2 * b @ lam + v @ b.T + 0.02 * rng.standard_normal((t, n))
    res = apt.feng_giglio_xiu(r, v[:, :1], v[:, 1:], penalty=(1e-9, 1e-9, 1e-9))
    est, se = float(res.params[0]), float(res.std_errors()[0])
    return [abs(est) > 1.96 * se, est, se]


def feng_giglio_xiu_few_assets(reps: int = 5_000) -> None:
    """feng_giglio_xiu with 5 controls, all kept, and few test assets, T = 480, factors with 4% and residuals
    with 2% a month: rejection at 5% of a true loading of zero. Theorem 2's standard error leaves out the
    assets' own noise in the mean returns, which vanishes as their number and the spread of betas grow.
    For a factor of pure noise, with betas of zero, it is too small by about sqrt(1 + T/N)."""
    for spread, noise in ((0.3, False), (0.1, False), (0.3, True)):
        for n in (25, 100, 200):
            x = np.array(samples(_fgx_few_assets_sample, reps, 102, n, spread, noise))
            print(
                f"feng_giglio_xiu, betas with sd {spread}{', factor of pure noise' if noise else ''}, "
                f"N={n}, {reps} samples: rejects "
                f"{x[:, 0].mean():.4f}, sd {x[:, 1].std():.3f}, mean se {x[:, 2].mean():.3f}",
                flush=True,
            )


def _many_assets_beta_sample(rng: np.random.Generator, t: int) -> list[float]:
    n = 25
    f = np.array([0.006, 0.002, 0.003]) + np.array([0.045, 0.03, 0.03]) * rng.standard_normal((t, 3))
    beta = rng.normal([1.0, 0.0, 0.0], [0.2, 0.5, 0.4], (n, 3))
    r = f @ beta.T + 0.02 * (
        np.sqrt(0.2) * rng.standard_normal((t, 1)) + np.sqrt(0.8) * rng.standard_normal((t, n))
    )
    useless = 0.03 * rng.standard_normal((t, 1))
    out = []
    for x in (useless, f[:, 1:2]):  # size, then power
        for boot in (0, 199):
            options = {"bootstrap": boot, "rng": rng}
            out.append(apt.beta_test(r, x, robust=True, **options)[0].pvalue)
            out.append(apt.rank_test(r, x, **options).pvalue)
    return [float(p < 0.05) for p in out]


def many_assets_sizes(reps: int = 10_000) -> None:
    """The robust beta test and the rank test with 25 assets and one useless factor: chi-square p-values
    against 199 wild bootstrap draws, and their power against a factor with betas."""
    for t in (120, 720):
        x = np.array(samples(_many_assets_beta_sample, reps, 93, t)).mean(axis=0)
        for label, y in (("size", x[:4]), ("power", x[4:])):
            print(
                f"N=25, T={t}, {reps} samples, {label}: chi2 beta test {y[0]:.4f}, rank test {y[1]:.4f}; "
                f"bootstrap beta test {y[2]:.4f}, rank test {y[3]:.4f}",
                flush=True,
            )
        check(bool((x[2:4] < 0.07).all()), f"bootstrap beta and rank test size, N=25, T={t}")


def _rank_size_sample(rng: np.random.Generator, n: int, t: int) -> bool:
    f = 0.04 * rng.standard_normal((t, 2))  # the second is useless
    r = f[:, :1] * rng.uniform(0.5, 1.5, n) + 0.02 * rng.standard_normal((t, n))
    return apt.rank_test(r, f, bootstrap=199, rng=rng).pvalue < 0.05


def rank_test_wide_sizes(reps: int = 5_000) -> None:
    """The bootstrap rank test of a priced and a useless factor when the assets are nearly as many as the
    periods."""
    for n, t in ((25, 120), (50, 120), (100, 120), (100, 240)):
        size = np.mean(samples(_rank_size_sample, reps, 95, n, t))
        print(f"rank_test bootstrap, N={n}, T={t}, {reps} samples: {size:.4f}", flush=True)
        check(size < 0.07 or t < 2 * n, f"rank_test bootstrap size, N={n}, T={t}")


def _hj_bootstrap_sample(rng: np.random.Generator, error: float) -> list[float]:
    mu, sd, lam0, lam1, t = 0.01, 0.05, 1.0, -3.0, 300  # the design of hj_size
    e_m, e_mf = lam0 + lam1 * mu, lam0 * mu + (sd**2 + mu**2) * lam1
    b = rng.uniform(0.5, 1.5, 8)
    f = mu + sd * rng.standard_normal((t, 1))
    r = (1 - e_mf * b) / e_m + f @ b[None, :] + 0.03 * rng.standard_normal((t, 8))
    r += error * rng.standard_normal(8)
    asymptotic = apt.hj_distance(r, f, bootstrap=0).test.pvalue
    return [float(asymptotic < 0.05), float(apt.hj_distance(r, f, bootstrap=199, rng=rng).test.pvalue < 0.05)]


def hj_bootstrap_size(reps: int = 10_000) -> None:
    """The HJ-distance test at T = 300 with its weighted chi-square and with 199 bootstrap draws: a correct
    SDF, and one with pricing errors of standard deviation 0.4% a period."""
    for error in (0.0, 0.004):
        a, b = np.array(samples(_hj_bootstrap_sample, reps, 94, error)).mean(axis=0)
        print(f"HJ test, N=8, T=300, errors {error}, {reps} samples: asymptotic {a:.4f}, bootstrap {b:.4f}")
        if not error:
            check(bool(b < 0.065), "HJ bootstrap size")


def _grs_far_set(f: np.ndarray, r: np.ndarray) -> np.ndarray:
    """The 95% set of premia of ``grs_far`` with fixed factors: a quadratic inequality."""
    t, n = r.shape
    x = np.column_stack([np.ones(t), f])
    y = r[:, :-1] - r[:, -1:]
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    e = y - x @ coef
    s_inv = np.linalg.inv(e.T @ e / (t - 2))
    m, b = y.mean(axis=0), coef[1]
    q = float(f.var())
    c = stats.f.ppf(0.95, n - 1, t - n) * (n - 1) * (t - 2) / (t * (t - n))
    a2, a1, a0 = b @ s_inv @ b - c / q, -2 * b @ s_inv @ m, m @ s_inv @ m - c
    if a1**2 < 4 * a2 * a0:
        return np.array([[-np.inf, np.inf]]) if a2 < 0 else np.empty((0, 2))
    low, high = sorted(np.roots([a2, a1, a0]))
    return np.array([[low, high]] if a2 > 0 else [[-np.inf, low], [high, np.inf]])


def premia_interval_shapes(reps: int = 600) -> None:
    """premia_interval against the exact set of the GRS-FAR statistic with fixed factors, in panels where
    it is bounded, empty, the whole line and everything outside an interval."""
    shapes: dict[str, int] = {}
    gap = 0.0
    for seed in range(reps):
        rng = np.random.default_rng([95, seed])
        t, n = int(rng.choice([60, 600, 5000])), int(rng.integers(2, 13))
        unit = 10.0 ** rng.uniform(-3, 2)
        f = unit * (rng.choice([0, 0.1, 1]) + rng.standard_normal((t, 1)))
        r = f @ (rng.choice([0, 0.05, 1]) * rng.standard_normal((1, n))) + unit * rng.standard_normal((t, n))
        r += unit * rng.choice([0, 0.2]) * rng.standard_normal(n)
        exact = _grs_far_set(f, r)
        got = apt.premia_interval(r, f, method="grs_far", factor_means="fixed").intervals
        same = got.shape == exact.shape
        check(same, f"premia_interval shape, panel {seed}")
        kind = "empty" if len(exact) == 0 else "outside an interval" if len(exact) == 2 else "bounded"
        kind = "the whole line" if len(exact) == 1 and np.isinf(exact).all() else kind
        shapes[kind] = shapes.get(kind, 0) + 1
        ends = np.isfinite(exact)
        if same and ends.any():
            gap = max(gap, float(np.max(np.abs(got[ends] / exact[ends] - 1))))
    print(f"premia_interval, {reps} panels: {dict(sorted(shapes.items()))}; largest relative gap {gap:.1e}")
    check(gap < 1e-6, "premia_interval ends")


def _traded_premia_sample(rng: np.random.Generator, t: int) -> list[float]:
    f = 0.005 + 0.04 * rng.standard_normal((t, 2))
    b = np.random.default_rng(96).uniform(0.3, 1.5, (2, 10))
    r = f @ b + 0.02 * rng.standard_normal((t, 10))
    out = [
        np.mean([x.pvalue < 0.05 for x in apt.traded_premia_test(r, f, weighting=w, fixed_b=False)])
        for w in ("ols", "gls")
    ]
    fit = apt.fama_macbeth(r, f, bootstrap=199, rng=rng)
    ratio = fit.std_errors("bootstrap") / fit.std_errors("misspecification_robust")
    return [*map(float, out), float(ratio.mean())]


def traded_premia_sizes(reps: int = 10_000) -> None:
    """Size at 5% of traded_premia_test with two traded factors that price ten assets, and the bootstrap
    standard errors of fama_macbeth over its misspecification-robust ones."""
    for t in (120, 600):
        ols, gls, ratio = np.array(samples(_traded_premia_sample, reps, 97, t)).mean(axis=0)
        print(f"T={t}, {reps} samples: traded OLS {ols:.4f}, GLS {gls:.4f}; bootstrap/robust SE {ratio:.3f}")
        check(bool(max(ols, gls) < 0.08), f"traded_premia_test size, T={t}")


def _ar_sample(rng: np.random.Generator, t: int, n: int) -> float:
    f = 0.005 + 0.045 * rng.standard_normal((t, 1))
    r = 0.001 + f @ rng.uniform(0.8, 1.3, (1, n)) + 0.02 * rng.standard_normal((t, n))
    return float(apt.premia_test(r, f, [0.005], fixed_b=False).pvalue < 0.05)


def _lm_power_sample(rng: np.random.Generator) -> list[float]:
    f = 0.005 + 0.045 * rng.standard_normal((240, 1))
    f += 0.005 - f.mean()  # as the methods that treat the factors as fixed assume
    r = 0.001 + f @ rng.uniform(0.8, 1.3, (1, 25)) + 0.02 * rng.standard_normal((240, 25))
    options = {"factor_means": "fixed"}
    return [
        float(apt.premia_test(r, f, [g], method=m, **options).pvalue < 0.05)
        for g in (0.005, 0.01)
        for m in ("gls_lm", "clr", "grs_far")
    ]


def ar_size_and_lm_power(reps: int = 10_000) -> None:
    """The robust "ar" premia test at a traded factor's true mean, with 5 and 31 assets, and the power of
    GLS-LM and CLR against GRS-FAR with 25 assets, T = 240 and a premium 0.5% a period too high."""
    for t, n in ((500, 31), (2000, 31), (500, 5), (2000, 5)):
        rate = np.mean(samples(_ar_sample, reps, 98, t, n))
        print(
            f"premia_test ar, N={n}, T={t}, {reps} samples: rejects the true premium {rate:.4f}", flush=True
        )
    x = np.array(samples(_lm_power_sample, reps, 99)).mean(axis=0)
    for label, y in (("size", x[:3]), ("power", x[3:])):
        print(f"N=25, T=240, {reps} samples, {label}: GLS-LM {y[0]:.4f}, CLR {y[1]:.4f}, GRS-FAR {y[2]:.4f}")
    check(bool(x[3] > x[5]), "GLS-LM has more power than GRS-FAR")


def _hard_threshold_sample(rng: np.random.Generator, blocks: bool) -> list[float]:
    f, e = 0.005 + 0.04 * rng.standard_normal((240, 3)), rng.standard_normal((240, 100))
    if blocks:
        e = np.sqrt(0.6) * e + np.sqrt(0.4) * np.repeat(rng.standard_normal((240, 20)), 5, axis=1)
    r = f @ rng.uniform(0.5, 1.5, (3, 100)) + 0.05 * e
    out = []
    for kind in ("soft", "hard"):
        try:
            out.append(float(apt.fan_liao_yao(r, f, thresholding=kind).test.pvalue < 0.05))
        except ValueError:  # the thresholded covariance is not positive definite
            out.append(np.nan)
    return out


def hard_threshold_size(reps: int = 2_000) -> None:
    """fan_liao_yao with soft and hard thresholding at the default c, N = 100, T = 240: independent residuals,
    and correlations of 0.4 within blocks of 5 assets."""
    for blocks in (False, True):
        soft, hard = np.nanmean(samples(_hard_threshold_sample, reps, 101, blocks), axis=0)
        print(f"{'blocks' if blocks else 'independent'}, {reps} samples: soft {soft:.4f}, hard {hard:.4f}")


def _csrt_sample(rng: np.random.Generator, t: int, n: int, k: int = 1) -> float:
    f = 0.005 + 0.04 * rng.standard_normal((t, k))
    r = f @ rng.uniform(0.5, 1.5, (k, n)) + 0.02 * rng.standard_normal((t, n))
    return float(apt.csrt(r, f).pvalue < 0.05)


def csrt_short_samples(reps: int = 10_000) -> None:
    """The F version of csrt with almost as many assets as periods, and with three factors."""
    for t, n, k in ((12, 10, 1), (27, 25, 1), (30, 25, 1), (60, 25, 1), (60, 25, 3)):
        rate = np.mean(samples(_csrt_sample, reps, 100, t, n, k))
        print(f"csrt, T={t}, N={n}, K={k}, {reps} samples: rejects a true model {rate:.4f}", flush=True)


def _volatility(rng: np.random.Generator, t: int, strength: float) -> np.ndarray:
    h = rng.standard_normal((t, 1))
    for i in range(1, t):
        h[i] = 0.95 * h[i - 1] + np.sqrt(1 - 0.95**2) * h[i]
    return np.exp(strength * h - strength**2)


def _common_volatility_sample(rng: np.random.Generator, n: int, strength: float) -> list[float]:
    h = _volatility(rng, 240, strength)
    f = 0.005 + 0.04 * h * rng.standard_normal((240, 1))
    r = f @ rng.uniform(0.5, 1.5, (1, n)) + 0.02 * h * rng.standard_normal((240, n))
    return [float(apt.pesaran_cd(r, f, robust=robust).pvalue < 0.05) for robust in (False, True)]


def _priced_missing_sample(rng: np.random.Generator, t: int, sharpe: float, noise: float) -> list[float]:
    f, v = 0.005 + 0.04 * rng.standard_normal((t, 1)), 0.04 * (sharpe + rng.standard_normal((t, 1)))
    r = f @ rng.uniform(0.5, 1.5, (1, 100)) + v @ (1 + 0.5 * rng.standard_normal((1, 100)))
    r += noise * rng.standard_normal((t, 100))
    out = []
    for res in (apt.four_split(r, f), apt.giglio_xiu(r, f)):
        out.append(float(abs(res.risk_premia[-1] - 0.005) < 1.96 * res.std_errors()[-1]))
    return out


def _missing_factor_sample(rng: np.random.Generator, strength: float) -> float:
    f = 0.005 + 0.04 * rng.standard_normal((480, 1))
    r = f @ rng.uniform(0.5, 1.5, (1, 100)) + 0.02 * rng.standard_normal((480, 100))
    r += strength * rng.standard_normal((480, 1)) @ rng.uniform(0.3, 1.0, (1, 100))
    try:
        return float(apt.fan_liao_yao(r, f).test.pvalue < 0.05)
    except ValueError:  # the thresholded covariance is not positive definite: a factor is missing, it says
        return np.nan


def _noisy_factor_sample(rng: np.random.Generator, noise: float) -> list[float]:
    f = 0.005 + 0.04 * rng.standard_normal((480, 1))
    r = f @ rng.uniform(0.5, 1.5, (1, 25)) + 0.02 * rng.standard_normal((480, 25))
    x = f + noise * 0.04 * rng.standard_normal((480, 1))
    return [
        apt.fama_macbeth(r, x).risk_premia[-1],
        apt.giglio_xiu(r, x).risk_premia[-1],
        float(apt.traded_premia_test(r, x, fixed_b=False)[0].pvalue < 0.05),
    ]


def unstated_assumptions(reps: int = 2_000) -> None:
    """What the docstrings say about assumptions that real returns often break: volatility that moves in
    common in pesaran_cd, a missing factor with a premium in four_split, any missing factor in fan_liao_yao,
    and a factor measured with noise in fama_macbeth and traded_premia_test."""
    for n in (10, 50):
        for strength in (0.0, 0.5, 0.8):
            a, b = np.array(samples(_common_volatility_sample, reps, 101, n, strength)).mean(axis=0)
            print(
                f"pesaran_cd, N={n}, T=240, log-volatility sd {strength}: rejects {a:.4f}, robust {b:.4f}",
                flush=True,
            )
            check(bool(b < 0.12), f"robust pesaran_cd, N={n}, volatility {strength}")
    for noise in (0.03, 0.06):
        for t, sharpe in ((240, 0.0), (600, 0.0), (600, 0.1), (600, 0.2), (600, 0.45)):
            a, b = np.array(samples(_priced_missing_sample, reps, 102, t, sharpe, noise)).mean(axis=0)
            print(
                f"missing factor, errors sd {noise}, T={t}, its t-statistic {sharpe * np.sqrt(t):.1f}: "
                f"95% intervals cover, four_split {a:.4f}, giglio_xiu {b:.4f}",
                flush=True,
            )
            check(bool(b > 0.92), f"giglio_xiu with a priced missing factor, T={t}")
    for strength in (0.0, 0.005, 0.01, 0.02):
        x = np.array(samples(_missing_factor_sample, reps, 103, strength))
        ran = x[~np.isnan(x)]
        print(
            f"fan_liao_yao, N=100, T=480, errors sd 0.02, unpriced missing factor sd {strength}: refuses "
            f"{np.isnan(x).mean():.4f}, rejects {ran.mean():.4f} of the {len(ran)} others",
            flush=True,
        )
    for noise in (0.0, 0.3, 0.7):
        x = np.array(samples(_noisy_factor_sample, reps, 104, noise)).mean(axis=0)
        print(
            f"factor with noise {noise} of its sd, true premium 0.50%: fama_macbeth {100 * x[0]:.2f}%, "
            f"giglio_xiu {100 * x[1]:.2f}%, traded_premia_test rejects {x[2]:.4f}",
            flush=True,
        )


def _french_sample(
    rng: np.random.Generator, t: int, f: np.ndarray, beta: np.ndarray, chol: np.ndarray, scale: np.ndarray
) -> list[float]:
    month = rng.integers(0, len(f), t)
    x = f[month] + 1e-10 * rng.standard_normal((t, f.shape[1]))  # a month drawn twice is refused as repeated
    r = x @ beta + scale[month, None] * (rng.standard_normal((t, len(chol))) @ chol.T)
    n = len(chol)
    return [
        apt.grs(r, x).pvalue < 0.05 if t > n + f.shape[1] else np.nan,
        apt.pesaran_yamagata(r, x, small_sample=False).pvalue < 0.05,
        apt.pesaran_yamagata(r, x).pvalue < 0.05,
        apt.fan_liao_yao(r, x, small_sample=False, threshold_c=1.0).test.pvalue < 0.05,
        apt.fan_liao_yao(r, x).test.pvalue < 0.05,
        *(
            test.pvalue < 0.05 if t > n else np.nan
            for fixed_b in (False, True)
            for test in (
                [apt.grs(r, x, robust=True, fixed_b=fixed_b), apt.sdf_gmm(r, x, fixed_b=fixed_b).test]
                if t > n
                else [None, None]
            )
        ),
    ]


def french_portfolio_rates(reps: int = 5_000) -> None:
    """Size at 5% of tests of the alphas, as published and with the defaults, on returns that resemble
    Kenneth French's 25 and 100 size and book-to-market
    portfolios (those without gaps from July 1963 to December 2025; downloaded at run time), with his three
    and five factors and alphas of zero. The betas and the residual covariance are those of the data. Factors
    are drawn from its months, and the residuals are normal times the size of the residuals in that month,
    which keeps fat tails and volatility that moves in common."""
    from real_data import _first_monthly_table

    names = (
        "grs",
        "pesaran_yamagata published",
        "default",
        "fan_liao_yao published",
        "default",
        "grs robust published",
        "sdf_gmm published",
        "grs robust default",
        "sdf_gmm default",
    )
    print(f"Returns that resemble French's portfolios, alphas of zero, {reps} samples, at 5%:")
    for file in ("25_Portfolios_5x5_CSV.zip", "100_Portfolios_10x10_CSV.zip"):
        for model in ("F-F_Research_Data_Factors_CSV.zip", "F-F_Research_Data_5_Factors_2x3_CSV.zip"):
            (_, dates, p), (_, months, x) = _first_monthly_table(file), _first_monthly_table(model)
            p, x = (v[(d >= 196307) & (d <= 202512)] for d, v in ((dates, p), (months, x)))
            f = x[:, :-1]
            r = p[:, (p > -0.99).all(axis=0)] - x[:, -1:]
            z = np.column_stack([np.ones(len(f)), f])
            coef = np.linalg.lstsq(z, r, rcond=None)[0]
            e = r - z @ coef
            cov = e.T @ e / (len(e) - z.shape[1])
            scale = np.sqrt((e * np.linalg.solve(cov, e.T).T).mean(axis=1))
            for t in (60, 120, 750):
                draws = samples(_french_sample, reps, 105, t, f, coef[1:], np.linalg.cholesky(cov), scale)
                rate = np.mean(draws, axis=0)
                line = "  ".join(f"{name} {v:.4f}" for name, v in zip(names, rate, strict=True))
                print(f"  N={r.shape[1]} K={f.shape[1]} T={t}  {line}", flush=True)
                check(bool(np.isnan(rate[0]) or abs(rate[0] - 0.05) < 0.02), f"GRS size (T={t})")


def _default_sample(rng: np.random.Generator, t: int, n: int, lags: int) -> list[float]:
    f = 0.005 + 0.04 * rng.standard_normal((t, 1))
    r = f @ rng.uniform(0.5, 1.5, (1, n)) + 0.02 * rng.standard_normal((t, n))
    useless = 0.04 * rng.standard_normal((t, 1))
    both: Any = [
        lambda **o: apt.grs(r, f, robust=True, lags=lags, **o),
        lambda **o: apt.csrt(r, f, robust=True, lags=lags, **o),
        lambda **o: apt.sdf_gmm(r, f, lags=lags, **o).test,
        lambda **o: apt.premia_test(r, f, [0.005], lags=lags, **o),
    ]
    out = [call(fixed_b=x).pvalue for call in both for x in (False, None)]
    drawn: Any = [
        lambda **o: apt.rank_test(r, useless, lags=lags, **o),
        lambda **o: apt.beta_test(r, useless, robust=True, lags=lags, **o)[0],
    ]
    if t > 2 * n:  # the resamples of hj_distance hold about 63% of the periods
        drawn.append(lambda **o: apt.hj_distance(1.003 + r, f, lags=lags, **o).test)
    out += [call(bootstrap=x, rng=rng).pvalue for call in drawn for x in (0, 199)]
    return [float(p < 0.05) for p in out]


def small_sample_defaults(reps: int = 5_000) -> None:
    """Size at 5% of the tests whose p-value is corrected for short samples by default, as published and as
    corrected (the bootstrap with 199 draws in place of 999): one traded factor prices the assets, errors are
    independent, and the rank and beta tests are given a useless factor."""
    names = ("grs robust", "csrt robust", "sdf_gmm", "premia_test ar", "rank_test", "beta_test robust", "hj")
    for t, n, lags in ((120, 25, 0), (240, 25, 0), (600, 25, 0), (240, 25, 3), (120, 95, 0), (240, 95, 0)):
        rate = np.mean(samples(_default_sample, reps, 107, t, n, lags), axis=0)
        print(f"T={t}, N={n}, lags={lags}, {reps} samples, published and default, at 5%:")
        for name, published, default in zip(names, rate[::2], rate[1::2], strict=False):
            print(f"  {name:18s} {published:.4f}  {default:.4f}", flush=True)
            check(bool(default < 0.08 or n > 25 or lags > 0), f"{name} size with the defaults (T={t}, N={n})")


CHECKS = (
    small_sample_defaults,
    spanning_size,
    robust_wald_size,
    several_factors_size,
    alpha_and_beta_rates,
    jackknife_convergence,
    hj_size,
    premia_size,
    factor_means_size,
    gkr_selection,
    kz_residual_check,
    spca_premia,
    omitted_factor_rates,
    lag_choice_size,
    beta_bootstrap_rates,
    pesaran_cd_rates,
    unbalanced_premia,
    fan_liao_yao_rates,
    four_split_rates,
    four_split_traded_rates,
    lag_size,
    grs_robust_size,
    gls_coverage,
    fan_liao_yao_short_samples,
    french_portfolio_rates,
    bootstrap_coverage,
    rsquared_value_size,
    giglio_xiu_coverage,
    four_split_coverage,
    sdf_gmm_size,
    gmm_many_assets_size,
    fixed_b_rates,
    bhj_selection_rates,
    kns_shrinkage_rates,
    mcs_rates,
    advise_rates,
    missing_factor_rates,
    giglio_liao_xiu_rates,
    smoothed_funds_rates,
    hard_funds_rates,
    autocorrelated_sizes,
    nested_rsquared_size,
    nonnested_rsquared_size,
    hard_threshold_size,
    many_assets_sizes,
    rank_test_wide_sizes,
    hj_bootstrap_size,
    premia_interval_shapes,
    traded_premia_sizes,
    ar_size_and_lm_power,
    csrt_short_samples,
    unstated_assumptions,
    harvey_liu_rates,
    romano_wolf_rates,
    monotonicity_rates,
    feng_giglio_xiu_rates,
    feng_giglio_xiu_few_assets,
)

if __name__ == "__main__":
    by_name = {c.__name__: c for c in CHECKS}
    unknown = [a for a in sys.argv[1:] if a not in by_name]
    if unknown:
        sys.exit(f"unknown checks {unknown}; choose from {list(by_name)}")
    for name in sys.argv[1:] or by_name:
        reps = os.environ.get("APTESTS_REPS")
        options = {}
        for p in inspect.signature(by_name[name]).parameters if reps else ():
            if p.endswith("reps"):
                options[p] = int(reps)
            elif p.endswith("_draws"):  # the samples are time_draws x section_draws
                options[p] = max(2, round(int(reps) ** 0.5))
        by_name[name](**options)
    print(f"{len(FAILED)} checks failed: {FAILED}" if FAILED else "all checks passed")
    sys.exit(1 if FAILED else 0)
