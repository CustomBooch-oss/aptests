"""Full-size simulations behind the figures in README.md ("How it is checked").

Slow (hours in all); the test suite runs smaller versions. Run: python scripts/validation.py, or name the
checks to run, such as python scripts/validation.py spanning_size hj_size (the weekly workflow runs each
check in its own job).
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import signal, stats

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
                count(f"pesaran_yamagata {label}", apt.pesaran_yamagata(x, f))
                if n < t:
                    count(f"grs {label}", apt.grs(x, f))
                    count(f"grs robust {label}", apt.grs(x, f, robust=True))
                    count(f"csrt {label}", apt.csrt(x, f))
                    count(f"csrt robust {label}", apt.csrt(x, f, robust=True))
            if n < t:
                useless = rng.standard_normal((t, 1))
                count("beta_test useless factor", apt.beta_test(r, useless)[0])
                count("beta_test robust useless factor", apt.beta_test(r, useless, robust=True)[0])
                count("rank_test useless factor", apt.rank_test(r, useless))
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
            p.append(apt.hj_distance(r, f).test.pvalue)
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


def gkr_selection(reps: int = 10000) -> None:
    """hj_factor_selection in a design like Gospodinov, Kan and Robotti (2014), Table 4: gross returns on 25
    assets, f1 and f2 priced, f3 correlated with the returns but unpriced (SDF coefficient 0), f4 useless
    (independent of everything). Correctly specified (the SDF prices the assets exactly) and misspecified
    (pricing errors added, f3's pseudo-true coefficient kept at 0). Survival rates of each factor with the
    misspecification-robust t-tests (the procedure) and with the usual robust t-tests."""
    from scipy import optimize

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
            t = apt.hj_distance(r, f[:, keep]).tstats(kind)[1:]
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


def spca_premia(reps: int = 10_000, tuned_reps: int = 1000, n: int = 1000, t: int = 240) -> None:
    """supervised_pca and giglio_xiu in scenario (f) with noisy factors (noise sd half the factor's): bias and
    RMSE in basis points and rejection of the true premia at 5%, with four components, then tuned."""
    for rho, tuned, count in ((0.8, False, reps), (0.0, False, reps), (0.8, True, tuned_reps)):
        rng = np.random.default_rng(21)
        err: dict[str, list[np.ndarray]] = {"SPCA": [], "PCA": []}
        z: dict[str, list[np.ndarray]] = {"SPCA": [], "PCA": []}
        comps = []
        for _ in range(count):
            r, f = gxz_panel(rng, t, n, rho)
            g = f + 0.5 * np.array([0.04, 0.03, 0.03, 0.02]) * rng.standard_normal((t, 4))
            fixed = {} if tuned else {"n_components": 4, "n_selected": n // 10}
            s, p = apt.supervised_pca(r, g, **fixed), apt.giglio_xiu(r, g, n_components=4)
            comps.append(s.n_components)
            for key, est, se in (
                ("SPCA", s.risk_premia, s.std_errors()),
                ("PCA", p.risk_premia[1:], p.std_errors()[1:]),
            ):
                err[key].append(est - GXZ_PREMIA)
                z[key].append(err[key][-1] / se)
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


def omitted_factor_rates(reps: int = 1000, n: int = 300, t: int = 480) -> None:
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
            rng, out = np.random.default_rng(22), []
            for _ in range(reps):
                r, f = gxz_panel(rng, t, n, rho, exposed)
                res = apt.omitted_factor_check(r, f[:, cols], lags=lags)
                out.append((res.model_sharpe, res.latent_sharpe, res.test.statistic))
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
                    joint[c] += apt.grs(r, f, robust=True, lags=c).pvalue < 0.05
                except ValueError:
                    refused += 1
        print(f"Lag choice, rho={rho}, T={t}, N={n}, {reps} reps ({refused} refusals)")
        for c in choices:
            print(
                f"  lags={c!s:8s} alpha t-tests {single[c]:.4f}  robust GRS {joint[c] / reps:.4f}", flush=True
            )
        if t == 600:
            check(0.04 < single["andrews"] < 0.08, f"andrews alpha t-tests (rho={rho}, N={n})")


def beta_bootstrap_rates(reps: int = 10_000, draws: int = 199, t: int = 240, n: int = 10) -> None:
    """Rejection rates at 5% of the robust beta test, chi-square and wild block bootstrap, for a factor and
    errors that are AR(1) with rho 0.5: a useless factor (size) and one with small betas (power)."""
    for label, beta_sd in (("size", 0.0), ("power", 0.06)):
        for lags in (0, 3, 6, 11):
            rng = np.random.default_rng(42)
            beta = beta_sd * rng.standard_normal((1, n))
            chi = boot = 0
            for _ in range(reps):
                f = 0.045 * ar_panel(rng, t, 1, 0.5)
                r = f @ beta + 0.02 * ar_panel(rng, t, n, 0.5)
                chi += apt.beta_test(r, f, robust=True, lags=lags)[0].pvalue < 0.05
                res = apt.beta_test(r, f, robust=True, lags=lags, bootstrap=draws, rng=rng)
                boot += res[0].pvalue < 0.05
            print(
                f"Robust beta test, AR(1) 0.5, T={t}, N={n}, lags={lags}, {label}, {reps} reps: "
                f"chi-square {chi / reps:.4f}  bootstrap {boot / reps:.4f}",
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
                rates[label] += apt.pesaran_cd(r + missing, f).pvalue < 0.05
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


def fan_liao_yao_rates(reps: int = 10_000) -> None:
    """Fan, Liao and Yao (2015) section 6.1: their Table 1 calibration of the Fama-French three-factor
    model, block-diagonal residual covariance (blocks of 4, equicorrelation drawn from U[0, 0.5], drawn
    once per design), the null, the sparse alternative (0.3 for i <= N/T) and the weak one
    (sqrt(log N / T) for i <= N^0.4). Rejection rates at 5% of J_wald, J = J0 + J_wald and
    pesaran_yamagata on the same samples, and the share with no alpha past the screen. Then the size
    at T = 120, N = 300 with uncorrelated residuals, where dividing by T over-rejects."""
    mu_b = np.array([0.9833, -0.1233, 0.0839])
    s_b = np.array([[0.0921, -0.0178, 0.0436], [-0.0178, 0.0862, -0.0211], [0.0436, -0.0211, 0.7624]])
    mu_f = np.array([0.0260, 0.0211, -0.0043])
    s_f = np.array([[3.2351, 0.1783, 0.7783], [0.1783, 0.5069, 0.0102], [0.7783, 0.0102, 0.6586]])
    for t, n, blocks in (
        (300, 500, True),
        (300, 1000, True),
        (500, 500, True),
        (500, 1000, True),
        (120, 300, False),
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
        for label, alpha in designs.items() if blocks else [("null", designs["null"])]:
            wald = pe = py = empty = 0
            for _ in range(reps):
                beta = rng.multivariate_normal(mu_b, s_b, n)
                f = rng.multivariate_normal(mu_f, s_f, t)
                r = alpha + f @ beta.T + rng.standard_normal((t, n)) @ chol.T
                res = apt.fan_liao_yao(r, f)
                wald += res.wald.pvalue < 0.05
                pe += res.test.pvalue < 0.05
                empty += not res.screened
                py += apt.pesaran_yamagata(r, f).pvalue < 0.05
            print(
                f"  {label:7s} J_wald {wald / reps:.4f}  J {pe / reps:.4f}  pesaran_yamagata {py / reps:.4f}"
                f"  no alpha screened {empty / reps:.4f}",
                flush=True,
            )
            if label == "null" and blocks:
                # with threshold_c = 1 the test is conservative at T = 500 (about 2.5%); over-rejection fails
                check(0.015 < pe / reps < 0.08, f"Fan-Liao-Yao size (T={t}, N={n})")
            if label == "sparse":
                check(pe / reps > wald / reps + 0.2, f"Fan-Liao-Yao power gain, sparse (T={t}, N={n})")


def four_split_rates(time_draws: int = 100, section_draws: int = 100) -> None:
    """Anatolyev and Mikusheva (2022) section 7.1: the design calibrated to Kenneth French's 100 size and
    book-to-market portfolios (value-weighted, missing values set to zero; 504 months, January 1975 to
    December 2016, as N = 100 and T = 504 in the paper), the three Fama-French factors and momentum,
    downloaded at run time. Bias, absolute bias, standard deviation and 95% coverage of the momentum
    premium for the two-pass estimator without intercept, four_split with one missing factor and
    giglio_xiu, as the missing factor's strength grows (their Figure 1): time_draws x section_draws
    samples each. In the first five section draws of each time draw, four_split also takes 199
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
    for scale in (0, 1, 2, 3, 4, 5):
        rng = np.random.default_rng(42)
        err: dict[str, list[list[float]]] = {"two-pass": [], "four-split": [], "three-pass": []}
        cover = dict.fromkeys(err, 0)
        traded, wald, booted = 0.0, 0, 0
        for _ in range(time_draws):
            g3 = rng.standard_normal((t, 3)) / np.sqrt(t)
            g = rng.standard_normal(t) / np.sqrt(t)
            f = cf[0] + g3 @ eta_f.T + rng.multivariate_normal(np.zeros(3), s_res, t)
            u = np.sqrt((1 - phi) * s2_mom) * rng.standard_normal(t)
            m = cm[0] + g3 @ eta_m + u + np.sqrt(phi * s2_mom) * rng.standard_normal(t)
            factors = np.column_stack([f, m])
            for key in err:
                err[key].append([])
            for s in range(section_draws):
                gam = rng.multivariate_normal(mu_g, v_g, n)
                ph = scale * (mu_p + np.sqrt(v_p) * rng.standard_normal(n))
                delta = (alpha_c * ph / np.sqrt(t) + np.sqrt(s2_xi) * rng.standard_normal(n)) / np.sqrt(
                    (1 - phi) * s2_mom
                )
                beta = np.linalg.solve(
                    var_fm, np.vstack([eta_f @ gam.T / t, eta_m @ gam.T / t + (1 - phi) * s2_mom * delta])
                ).T
                r = (
                    g3 @ gam.T
                    + np.outer(g, ph)
                    + np.outer(u, delta)
                    + np.sqrt(s2_eps) * rng.standard_normal((t, n))
                )
                r += beta @ lam
                tp = apt.fama_macbeth(r, factors, intercept=False)
                fs = apt.four_split(r, factors, bootstrap=199 if s < 5 else 0, rng=s)
                if s < 5:
                    booted += 1
                    traded += np.mean([x.pvalue < 0.05 for x in fs.traded_premia_test()])
                    d = fs.risk_premia - fs.factor_means
                    cross = fs.cov["robust"] - np.cov(factors.T, ddof=0) / t
                    wald += stats.chi2.sf(d @ np.linalg.solve(cross, d), 4) < 0.05
                gx = apt.giglio_xiu(r, factors)
                for key, est, se in (
                    ("two-pass", tp.risk_premia[3], tp.std_errors("shanken")[3]),
                    ("four-split", fs.risk_premia[3], fs.std_errors()[3]),
                    ("three-pass", gx.risk_premia[-1], gx.std_errors()[-1]),
                ):
                    err[key][-1].append(est - lam[3])
                    cover[key] += abs(est - lam[3]) < 1.96 * se
        reps = time_draws * section_draws
        line = []
        for key, e in err.items():
            a = np.array(e)
            line.append(
                f"{key} bias {a.mean():+.4f} absolute bias {np.abs(a.mean(axis=1)).mean():.4f} "
                f"sd {a.std():.4f} coverage {cover[key] / reps:.3f}"
            )
        line.append(f"traded_premia_test size {traded / booted:.3f}, paper's Wald test {wald / booted:.3f}")
        print(f"  strength {scale**2 * strengths[3]:5.0f}: " + "; ".join(line), flush=True)
        check(0.88 < cover["four-split"] / reps < 0.99, f"four_split coverage (scale {scale})")


def four_split_traded_rates(reps: int = 2000, draws: int = 199) -> None:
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
    means, sds = np.array([0.006, 0.002, 0.003]), np.array([0.045, 0.03, 0.03])
    rng = np.random.default_rng(7)
    betas = np.array([1.0, 0.3, 0.2]) + 0.5 * rng.standard_normal((n, 3))
    loadings = 0.5 + betas[:, 0] / 2 + 0.5 * rng.standard_normal(n)
    print(f"four_split traded-factor tests, T={t}, N={n}, {reps} samples, {draws} draws:", flush=True)
    for missing, n_missing in ((False, 0), (False, 1), (True, 1)):
        size, power, wald = 0.0, 0, 0
        for shift in (0.0, 0.002):
            for i in range(reps):
                f = means + sds * rng.standard_normal((t, 3))
                r = f @ betas.T + 0.02 * rng.standard_normal((t, n)) + betas[:, 0] * shift
                if missing:
                    r += np.outer(0.03 * rng.standard_normal(t), loadings)
                res = apt.four_split(r, f, n_missing=n_missing, bootstrap=draws, rng=i)
                reject = np.array([x.pvalue < 0.05 for x in res.traded_premia_test()])
                if shift:
                    power += reject[0]
                    continue
                size += reject.mean() / reps
                d = res.risk_premia - res.factor_means
                cross = (
                    res.cov["robust"] - np.cov(f.T, ddof=0) / t
                )  # the first term of the covariance (lags 0)
                wald += stats.chi2.sf(d @ np.linalg.solve(cross, d), 3) < 0.05
        label = f"{'missing factor' if missing else 'nothing missing'}, n_missing={n_missing}"
        print(
            f"  {label:34s} size {size:.4f} power {power / reps:.4f}; paper's Wald test {wald / reps:.4f}",
            flush=True,
        )
        check(0.01 < size < 0.08, f"four_split traded_premia_test size ({label})")


CHECKS = (
    spanning_size,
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
)

if __name__ == "__main__":
    by_name = {c.__name__: c for c in CHECKS}
    unknown = [a for a in sys.argv[1:] if a not in by_name]
    if unknown:
        sys.exit(f"unknown checks {unknown}; choose from {list(by_name)}")
    for name in sys.argv[1:] or by_name:
        by_name[name]()
    print(f"{len(FAILED)} checks failed: {FAILED}" if FAILED else "all checks passed")
    sys.exit(1 if FAILED else 0)
