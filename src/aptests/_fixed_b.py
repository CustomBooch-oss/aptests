r"""Fixed-b reference distribution of Wald and t statistics with a Newey-West (Bartlett) covariance.

Kiefer and Vogelsang (2005) keep the bandwidth a fixed fraction \(b\) of the sample as \(T\) grows. A
Wald statistic \(W\) of \(p\) restrictions then converges to \(Z' Q^{-1} Z\), where \(Z \sim N(0, I_p)\)
and \(Q = \int\!\int k_b(r - s)\, dV_p(r)\, dV_p(s)'\), \(V_p\) a Brownian bridge independent of \(Z\)
and \(k_b(x) = \max(0, 1 - |x|/b)\) the Bartlett kernel (Kiefer and Vogelsang 2005; for GMM
estimators, Sun 2014). With Newey-West weights \(1 - j/(L + 1)\), \(b = (L + 1)/T\).

\(Q\) is drawn on a grid of \(n = \min(T, 1000)\) points, as Kiefer and Vogelsang and Sun do: \(Q =
X' \tilde K X / n\) with \(X\) an \(n \times p\) matrix of independent standard normals and \(\tilde K\)
the demeaned Bartlett weight matrix. With \(n = T\) this is the exact distribution of the statistic for
a mean of independent normal data. Because \(Q\) is orthogonally invariant, \(W\) has the distribution
of \(\chi^2_p / q\) with \(q = 1/[Q^{-1}]_{11}\) independent of the \(\chi^2_p\), so
\(P(W > w) = E[P(\chi^2_p > w q)]\): the p-values average a smooth function over the draws of \(q\).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from scipy import optimize, stats

Array = np.ndarray

GRID = 1000  # points of the Brownian bridge, as in Kiefer and Vogelsang (2005) and Sun (2014)
DRAWS = 10_000
SEED = 20051130


def bandwidth(lags: Any, nobs: int | None, p: int = 1) -> tuple[int, float]:
    """``(n, m)``: grid points and Bartlett bandwidth on that grid for ``lags`` Newey-West lags with
    ``nobs`` periods, so that ``b = m / n = (lags + 1) / nobs``; a finer grid with very many (``p``)
    restrictions, as Q needs more points than that. Raises for lags without a number."""
    if isinstance(lags, str) or lags is None or nobs is None:
        raise ValueError(
            "fixed_b=True needs a number of Newey-West lags (an integer or 'auto'); "
            f"got lags={lags!r}. lags='andrews' uses another kernel and prewhitening"
        )
    n = min(int(nobs), max(GRID, 4 * p))
    return n, (int(lags) + 1) * n / int(nobs)


@lru_cache(maxsize=64)
def _q(p: int, n: int, m: float) -> Array:
    """Draws of \\(q = 1/[Q^{-1}]_{11}\\) for ``p`` restrictions, ``n`` grid points and bandwidth ``m``."""
    j = np.arange(n)
    k = np.maximum(0.0, 1.0 - np.abs(j[:, None] - j[None, :]) / m)
    k = k - k.mean(axis=0) - k.mean(axis=1)[:, None] + k.mean()
    lam = np.clip(np.linalg.eigvalsh(k / n), 0.0, None)
    rng = np.random.default_rng(SEED)
    out = np.empty(max(1000, min(DRAWS, 500_000 // p)))  # q varies less, and costs more, with large p
    chunk = max(1, min(500, 5_000_000 // (n * p)))  # at most 40 MB of normals at a time
    for s in range(0, len(out), chunk):
        xi = np.sqrt(lam)[:, None] * rng.standard_normal((min(chunk, len(out) - s), n, p))
        q = xi.transpose(0, 2, 1) @ xi
        out[s : s + chunk] = 1.0 / np.linalg.inv(q)[:, 0, 0]
    out.flags.writeable = False
    return out


def sf(statistic: float, p: int, lags: Any, nobs: int | None) -> float:
    """Fixed-b p-value of a Wald statistic of ``p`` restrictions (a squared t-statistic when ``p = 1``)."""
    n, m = bandwidth(lags, nobs, p)
    if not np.isfinite(statistic):
        return float("nan")
    return float(np.mean(stats.chi2.sf(max(statistic, 0.0) * _q(p, n, round(m, 6)), p)))


def t_critical(level: float, lags: Any, nobs: int | None) -> float:
    """Two-sided fixed-b critical value of a t-statistic: \\(c\\) with \\(P(|t| > c) = 1 - \\) ``level``."""
    n, m = bandwidth(lags, nobs)
    q = _q(1, n, round(m, 6))
    alpha = 1.0 - level
    z = float(stats.norm.ppf(1 - alpha / 2))
    hi = z
    while np.mean(stats.chi2.sf(hi * hi * q, 1)) > alpha:
        hi *= 2
    return float(optimize.brentq(lambda c: np.mean(stats.chi2.sf(c * c * q, 1)) - alpha, 0.0, hi, xtol=1e-10))
