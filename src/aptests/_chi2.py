"""Tail probabilities of weighted sums of chi-square variables."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import integrate, optimize, stats

from ._base import Array
from ._inputs import as_numbers


def _ruben_cdf(x: float, w: Array, terms: int = 400) -> float | None:
    r"""\(P(\sum_i w_i Z_i^2 \le x)\) by Ruben's (1962) series of \(\chi^2\) distribution functions,
    or ``None`` if it has not converged to 1e-15 after ``terms`` terms."""
    beta, n = float(w.min()), w.size
    q = 1.0 - beta / w
    g = np.array([0.5 * float(np.sum(q**j)) for j in range(terms)])
    coef = np.empty(terms)
    coef[0] = float(np.prod(np.sqrt(beta / w)))
    total, mass = coef[0] * float(stats.chi2.cdf(x / beta, n)), coef[0]
    for k in range(1, terms):
        coef[k] = float(g[k:0:-1] @ coef[:k]) / k
        mass += coef[k]
        cdf_k = float(stats.chi2.cdf(x / beta, n + 2 * k))
        total += coef[k] * cdf_k
        if (1.0 - mass) * cdf_k < 1e-15:  # the remaining terms weigh 1 - mass, each below cdf_k
            return float(total)
    return None


def _far_tail(x: float, w: Array) -> float:
    """P(sum of w_i chi2(1) > x) for x above the mean, or P(sum < x) for x below it, to about ten digits
    where it is small (the largest weight is 1).

    The inversion integral of the moment generating function is taken along a parabola through its saddle
    point, on which the integrand falls like a normal density, so an even sum converges to the last digits;
    Imhof's integral along the imaginary axis has an absolute error of about 1e-15 instead."""
    ends = (1e-9 / x, 0.5 * (1.0 - 1e-15)) if x > w.sum() else (-(0.5 * w.size + 2.0) / x, -1e-9 / x)
    c = optimize.brentq(lambda s: float((w / (1.0 - 2.0 * w * s)).sum()) - 1.0 / s - x, *ends)
    scale = 1.0 / np.sqrt(np.sum(2.0 * w**2 / (1.0 - 2.0 * w * c) ** 2) + 1.0 / c**2)
    step = 0.05
    t = step * np.arange(180)
    s = c + 1j * scale * t + t**2 / x
    y = np.exp(-s * x - 0.5 * np.log(1.0 - 2.0 * w[:, None] * s).sum(axis=0)) / s * (1j * scale + 2.0 * t / x)
    return abs(float(step * (y.imag.sum() - 0.5 * y.imag[0]) / np.pi))


def _imhof(x: float, w: Array) -> float | None:
    """Imhof's inversion integral by Gauss-Legendre quadrature in pieces of at most one oscillation and half a
    unit (the largest weight is 1), up to where the integrand is below 1e-16: near rounding error with many
    weights. ``None`` with few, whose integrand falls too slowly."""

    def fall(u: float) -> float:
        return 0.25 * float(np.log1p((w * u) ** 2).sum()) - 37.0

    per_unit = max(x / (2.0 * np.pi), 2.0)
    most = 20_000 / per_unit
    if fall(most) < 0:
        return None
    top = float(optimize.brentq(fall, 0.0, most))
    edges = np.linspace(0.0, top, int(np.ceil(top * per_unit)) + 33)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    half, total = 0.5 * (edges[1] - edges[0]), 0.0
    for left in np.array_split(edges[:-1], 1 + 16 * len(edges) * w.size // 2_000_000):  # to save memory
        u = (left[:, None] + half * (1.0 + nodes)).ravel()
        wu = np.outer(u, w)
        y = np.sin(0.5 * np.arctan(wu).sum(axis=1) - 0.5 * x * u) / u
        y *= np.exp(-0.25 * np.log1p(wu * wu).sum(axis=1))
        total += half * float((y.reshape(-1, 16) @ weights).sum())
    return 0.5 + total / np.pi


def weighted_chi2_sf(x: float, weights: ArrayLike) -> float:
    r"""Survival function of a weighted sum of independent \(\chi^2_1\) variables (Imhof 1961).

    Returns \(P\left(\sum_i w_i Z_i^2 > x\right)\) for independent standard normal \(Z_i\) and
    weights \(w_i \ge 0\): exactly for equal weights, by Ruben's (1962) series or Imhof's (1961) inversion
    in the middle, and where the probability on either side is below 1% by a sum along a contour through
    the saddle point, which keeps its relative accuracy however small that probability is.

    ```pycon
    >>> import aptests as apt
    >>> print(round(apt.weighted_chi2_sf(5.0, [1.0, 0.5, 0.25]), 4))
    0.0479
    ```
    """
    if np.asarray(weights).dtype.kind in "SU":  # "12" would be one weight
        raise TypeError("weights must be numbers, not text")
    w = as_numbers(weights, "weights").ravel()
    if w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be a non-empty array of non-negative numbers")
    if np.ndim(x) != 0 or np.asarray(x).dtype.kind not in "biuf" or not np.isfinite(x):
        raise ValueError("x must be a finite number")
    w = w[w > 0.0]
    if w.size == 0:
        return float(x < 0.0)
    if x <= 0.0:
        return 1.0
    x, w = float(x) / float(w.max()), w / w.max()  # the quadrature below has absolute tolerances
    if stats.chi2.cdf(x, 1) <= np.finfo(float).eps / 4.0:
        return 1.0
    w = w[w > 0.0]  # a weight 1e-324 of the largest is now zero
    if w.max() - w.min() <= 1e-12 * w.max():  # equal weights: a scaled chi-square, exactly
        return float(stats.chi2.sf(x / w.mean(), w.size))
    if stats.chi2.sf(x, w.size) == 0.0:  # an upper bound, as no weight is above 1
        return 0.0
    lower = _ruben_cdf(x, w)
    if lower is not None and lower < 0.5:  # small x, where Imhof's integral converges slowly
        return 1.0 - lower
    if x != w.sum():
        tail = _far_tail(x, w)
        if tail < 0.01:  # where its error is below 1e-8 of the probability
            return tail if x > w.sum() else 1.0 - tail

    value = _imhof(x, w)
    if value is not None:
        return float(min(1.0, max(0.0, value)))

    # sin(theta(u)) with theta = a(u) - x u / 2 and a(u) = sum(arctan(w u)) / 2, which is smooth.
    def a(u: float) -> float:
        return 0.5 * float(np.arctan(w * u).sum())

    def decay(u: float) -> float:  # by logarithms, as the product overflows with hundreds of weights
        return float(np.exp(-0.25 * np.log1p((w * u) ** 2).sum())) / u

    def full(u: float) -> float:
        if u == 0.0:
            return 0.5 * (float(w.sum()) - x)
        return float(np.sin(a(u) - 0.5 * x * u)) * decay(u)

    # Head by plain quadrature over a few oscillations; the tail is a Fourier integral
    # (QUADPACK QAWF) of the smooth factors sin(a) and cos(a) times the decay.
    split = 8.0 * np.pi / x
    head = integrate.quad(full, 0.0, split, limit=500, epsabs=1e-13, epsrel=1e-11)[0]
    tail_cos = integrate.quad(
        lambda u: np.sin(a(u)) * decay(u), split, np.inf, epsabs=1e-13, weight="cos", wvar=0.5 * x
    )[0]
    tail_sin = integrate.quad(
        lambda u: np.cos(a(u)) * decay(u), split, np.inf, epsabs=1e-13, weight="sin", wvar=0.5 * x
    )[0]
    value = 0.5 + (head + tail_cos - tail_sin) / np.pi
    return float(min(1.0, max(0.0, value)))
