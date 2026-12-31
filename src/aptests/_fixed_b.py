r"""Fixed-b reference distribution of Wald and t statistics with a Newey-West (Bartlett) covariance.

Kiefer and Vogelsang (2005) keep the bandwidth a fixed fraction \(b\) of the sample as \(T\) grows. A
Wald statistic \(W\) of \(p\) restrictions then converges to \(Z' Q^{-1} Z\), where \(Z \sim N(0, I_p)\)
and \(Q = \int\!\int k_b(r - s)\, dV_p(r)\, dV_p(s)'\), \(V_p\) a Brownian bridge independent of \(Z\)
and \(k_b(x) = \max(0, 1 - |x|/b)\) the Bartlett kernel (Kiefer and Vogelsang 2005; for GMM
estimators, Sun 2014). With Newey-West weights \(1 - j/(L + 1)\), \(b = (L + 1)/T\).

\(Q = \sum_j \lambda_j x_j x_j'\) with \(x_j\) independent standard normal vectors and \(\lambda_j\)
the eigenvalues of the demeaned Bartlett weight matrix over \(n\). With \(n = T\) this is the exact
distribution of the statistic for a mean of independent normal data, which is Hotelling's \(T^2\)
without lags. Up to ``GRID`` periods \(n = T\); beyond it, wide bandwidths use a grid of ``GRID`` points,
as Kiefer and Vogelsang and Sun do, and narrow ones (\(b \le 0.02\)) all \(T\) eigenvalues from the
kernel's Fourier transform, since \(Q\) then has far more degrees of freedom than the grid has points
That is accurate while \(p b \le 1\); with more restrictions, up to ``EXACT`` periods, the eigenvalues
are computed exactly (the transform made a p-value of 5.0% 5.8% with 200 restrictions and \(b = 0.009\)).
Because \(Q\) is orthogonally invariant, \(W\) has the distribution
of \(\chi^2_p / q\) with \(q = 1/[Q^{-1}]_{11}\) independent of the \(\chi^2_p\), so
\(P(W > w) = E[P(\chi^2_p > w q)]\): the p-values average a smooth function over the draws of \(q\).

A Wald statistic from the residuals of a regression on a constant and \(K\) factors has \(T - K - 1\)
degrees of freedom in its covariance, not \(T - 1\): it is taken as \((T - K)/T\) times the statistic from
\(T - K\) periods. Without lags that is Hotelling's \(T^2\) with \(T - K - 1\) degrees of freedom.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from scipy import optimize, stats

Array = np.ndarray

GRID = 1000  # points of the Brownian bridge, as in Kiefer and Vogelsang (2005) and Sun (2014)
DRAWS = 10_000
NARROW = 0.02  # the widest bandwidth, as a share of T, for which the Fourier eigenvalues are used
KEPT = 200  # eigenvalues drawn one by one when there are more than the grid's
EXACT = 5000  # periods up to which the matrix of the weights, T x T, is worth its memory and time
SEED = 20051130
LEAST = 1e-10  # the draws do not reach further into the tail


def bandwidth(lags: Any, nobs: int | None, p: int = 1) -> tuple[int, float]:
    """``(n, m)``: grid points and Bartlett bandwidth on that grid for ``lags`` Newey-West lags with
    ``nobs`` periods, so that ``b = m / n = (lags + 1) / nobs``: every period, or fewer points in a long
    sample with a wide bandwidth (at least 4 for each of the ``p`` restrictions). Raises for lags without
    a number."""
    if isinstance(lags, str) or lags is None or nobs is None:
        raise ValueError(
            "fixed_b=True needs a number of Newey-West lags (an integer or 'auto'); "
            f"got lags={lags!r}. lags='andrews' uses another kernel and prewhitening"
        )
    narrow = int(lags) + 1 <= NARROW * int(nobs)
    n = int(nobs) if narrow else min(int(nobs), max(GRID, 4 * p))
    return n, (int(lags) + 1) * n / int(nobs)


def _eigenvalues(n: int, m: float, p: int = 1) -> Array:
    """The eigenvalues of the demeaned Bartlett weight matrix over ``n``, largest first, for ``p``
    restrictions."""
    if n > GRID and m <= NARROW * n and (p * m <= n or n > EXACT):
        # a Toeplitz matrix with a narrow band is nearly circulant, so these are its Fourier transform;
        # m is then the number of lags plus one
        w = np.pi * np.arange(1, n) / n
        narrow: Array = np.sort((np.sin(m * w) / np.sin(w)) ** 2 / (m * n))[::-1]
        return narrow
    j = np.arange(n)
    k = np.maximum(0.0, 1.0 - np.abs(j[:, None] - j[None, :]) / m)
    k = k - k.mean(axis=0) - k.mean(axis=1)[:, None] + k.mean()
    out: Array = np.clip(np.linalg.eigvalsh(k / n), 0.0, None)[::-1]
    return out


def _wisharts(lam: Array, p: int) -> list[tuple[float, float]]:
    r"""``(c, v)`` of Wishart matrices \(c W_p(v)\) with the mean and variance of the sums of
    \(\lambda_j x_j x_j'\) over groups of neighbouring eigenvalues, which are nearly equal."""
    size = max(3 * p, len(lam) // 12 + 1)
    cuts = list(range(size, len(lam) - size + 1, size))
    return [(float(g @ g / g.sum()), float(g.sum() ** 2 / (g @ g))) for g in np.split(lam, cuts)]


@lru_cache(maxsize=64)
def _q(p: int, n: int, m: float) -> Array:
    r"""Draws of \(q = 1/[Q^{-1}]_{11}\) for ``p`` restrictions, ``n`` grid points and bandwidth ``m``."""
    lam = _eigenvalues(n, m, p)
    groups: list[tuple[float, float]] = []
    if n > GRID and m <= NARROW * n:  # thousands: the smaller ones by groups
        groups = _wisharts(lam[KEPT:], p)
        if min(v for _, v in groups) >= 2 * p:  # with fewer degrees of freedom two moments are not enough
            lam = lam[:KEPT]
        else:
            groups = []
    rng = np.random.default_rng(SEED)
    out = np.empty(max(1000, min(DRAWS, 500_000 // p)))  # q varies less, and costs more, with large p
    chunk = max(1, min(500, 5_000_000 // (max(len(lam), p) * p)))  # at most 40 MB of normals at a time
    below = np.tril_indices(p, -1)
    for s in range(0, len(out), chunk):
        size = min(chunk, len(out) - s)
        xi = np.sqrt(lam)[:, None] * rng.standard_normal((size, len(lam), p))
        q = xi.transpose(0, 2, 1) @ xi
        for c, v in groups:  # by the Bartlett decomposition
            a = np.zeros((size, p, p))
            a[:, below[0], below[1]] = rng.standard_normal((size, len(below[0])))
            a[:, np.arange(p), np.arange(p)] = np.sqrt(rng.chisquare(v - np.arange(p), (size, p)))
            q += c * (a @ a.transpose(0, 2, 1))
        out[s : s + chunk] = 1.0 / np.linalg.inv(q)[:, 0, 0]
    out.flags.writeable = False
    return out


def _less(nobs: int | None, factors: int) -> tuple[int | None, float]:
    """The periods left after ``factors`` slopes, and their share of ``nobs``."""
    return (nobs, 1.0) if not factors or nobs is None else (nobs - factors, (nobs - factors) / nobs)


def sf(statistic: float, p: int, lags: Any, nobs: int | None, factors: int = 0) -> float:
    """Fixed-b p-value of a Wald statistic of ``p`` restrictions (a squared t-statistic when ``p = 1``) from
    the residuals of a regression on ``factors`` factors."""
    nobs, share = _less(nobs, factors)
    statistic *= share
    n, m = bandwidth(lags, nobs, p)
    if not np.isfinite(statistic):
        return float("nan")
    if int(lags) == 0 and n > p:  # Hotelling's T^2
        return float(stats.f.sf(max(statistic, 0.0) * (n - p) / (n * p), p, n - p))
    return float(np.mean(stats.chi2.sf(max(statistic, 0.0) * _q(p, n, round(m, 6)), p)))


def pvalue(statistic: float, p: int, lags: Any, nobs: int | None, factors: int = 0) -> float:
    """``sf``, but not below ``LEAST`` where it is simulated."""
    out = sf(statistic, p, lags, nobs, factors)
    return LEAST if int(lags) > 0 and out < LEAST else out


def t_critical(level: float, lags: Any, nobs: int | None, factors: int = 0) -> float:
    """Two-sided fixed-b critical value of a t-statistic: \\(c\\) with \\(P(|t| > c) = 1 - \\) ``level``."""
    if factors:
        nobs, share = _less(nobs, factors)
        return t_critical(level, lags, nobs) / float(np.sqrt(share))
    n, m = bandwidth(lags, nobs)
    if int(lags) == 0 and n > 1:
        return float(stats.t.ppf((1 + level) / 2, n - 1) * np.sqrt(n / (n - 1)))
    q = _q(1, n, round(m, 6))
    alpha = 1.0 - level
    z = float(stats.norm.ppf(1 - alpha / 2))
    hi = z
    while np.mean(stats.chi2.sf(hi * hi * q, 1)) > alpha:
        hi *= 2
    return float(optimize.brentq(lambda c: np.mean(stats.chi2.sf(c * c * q, 1)) - alpha, 0.0, hi, xtol=1e-10))
