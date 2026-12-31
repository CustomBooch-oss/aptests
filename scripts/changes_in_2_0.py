"""The before-and-after figures in the full changelog of 1.5.3 and 2.0.0 (v2.1.0), for the installed aptests.

With aptests==2.0.0 it prints the new figures, with aptests==1.5.2 the old ones. Later versions have other
defaults (2.1 for ``csrt`` and ``feng_giglio_xiu``) and print other figures.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

import aptests as apt


def fixed_b_at_an_exact_p_value() -> None:
    """A test of zero means whose exact (Hotelling) p-value is 0.05, with fixed_b=True and no lags."""
    for t, p in ((300, 25), (300, 100), (600, 50)):
        rng = np.random.default_rng(0)
        x, f = rng.standard_normal((t, p)), rng.standard_normal((t, 1))
        w = stats.f.isf(0.05, p, t - p) * p * t / (t - p)
        x -= x.mean(axis=0)
        mean = rng.standard_normal(p)
        x += mean * np.sqrt(w / t / (mean @ np.linalg.solve(x.T @ x / t, mean)))
        got = apt.premia_test(x, f, [0.0], intercept=False, fixed_b=True).pvalue
        print(f"fixed-b p-value where the exact one is 0.05, T={t}, {p} restrictions: {got:.4f}")


def order_of_the_assets() -> None:
    """The robust csrt with automatic lags over 30 orders of the same 25 assets."""
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((600, 3))
    r = f @ rng.uniform(0.3, 1.5, (3, 25)) + 0.02 * rng.standard_normal((600, 25))
    out = [apt.csrt(r[:, rng.permutation(25)], f, robust=True, lags="auto") for _ in range(30)]
    lags, p = [x.lags for x in out], [x.pvalue for x in out]
    print(f"csrt over 30 orders: lags {min(lags)} to {max(lags)}, p-value {min(p):.3f} to {max(p):.3f}")


def premium_equal_to_the_mean_by_construction(reps: int = 1000) -> None:
    """traded_premia_test by GLS without an intercept, with the factors among the test assets."""
    hits = 0
    for seed in range(reps):
        rng = np.random.default_rng(seed)
        f = 0.005 + 0.04 * rng.standard_normal((240, 2))
        r = f @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((240, 8))
        tests = apt.traded_premia_test(np.hstack([r, f]), f, weighting="gls", intercept=False)
        hits += tests[0].pvalue < 0.05
    print(f"traded_premia_test where nothing is left to test: rejects {hits / reps:.3f} at 5%")


def feng_giglio_xiu_standard_error(reps: int = 500) -> None:
    """The standard error of a priced factor's loading of 8 with 12 lags, and the spread of the estimate."""
    t, n, p = 480, 200, 6
    est, se = [], []
    for seed in range(reps):
        rng = np.random.default_rng([7, seed])
        x = 0.04 * rng.standard_normal((t, p + 1))
        b = np.random.default_rng(8).normal(0.5, 0.5, (n, p + 1))
        lam = np.array([8.0, 4.0, 4.0, *[0.0] * (p - 2)])
        r = x @ b.T + b @ (0.04**2 * lam) + 0.03 * rng.standard_normal((t, n))
        res = apt.feng_giglio_xiu(r, x[:, :1], x[:, 1:], penalty=(1e-9, 1e-9, 1e-9), lags=12)
        est.append(res.params[0])
        se.append(res.std_errors()[0])
    print(f"feng_giglio_xiu, loading 8, 12 lags: spread {np.std(est):.2f}, mean SE {np.mean(se):.2f}")


if __name__ == "__main__":
    print(f"aptests {apt.__version__}")
    fixed_b_at_an_exact_p_value()
    order_of_the_assets()
    premium_equal_to_the_mean_by_construction()
    feng_giglio_xiu_standard_error()
