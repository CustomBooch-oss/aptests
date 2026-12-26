"""Least squares and the determinants of residual covariances."""

from __future__ import annotations

import numpy as np
from scipy import stats

from ._base import Array


def ols(f: Array, r: Array) -> tuple[Array, Array, Array]:
    """Intercepts (N), slopes (N x K) and residuals (T x N) of regressions of the columns of ``r`` on
    ``[1, f]``, on centred factors: a mean that is large beside the variation would cost digits."""
    mu, rbar = f.mean(axis=0), r.mean(axis=0)
    coef, *_ = np.linalg.lstsq(f - mu, r - rbar, rcond=None)
    b: Array = coef.T
    return rbar - b @ mu, b, r - rbar - (f - mu) @ coef


def common_components(e: Array, k: int) -> tuple[int, float]:
    """How many components that stand out the residuals ``e`` (T x N) of regressions on a constant and ``k``
    factors share, and the part of their variation in the largest one.

    It takes the eigenvalues of the residuals' correlation matrix, so loadings of both signs do not cancel
    as they do in ``pesaran_cd``. Two conditions: the largest eigenvalue is significant at 5% (Johnstone
    2001, with Chiani's 2014 gamma approximation of the Tracy-Widom distribution), and one of the eight
    largest is over 1.5 times the next; the last one that is gives the number. The second keeps out
    autocorrelation, which raises them all together, and dividing each period by its size keeps out
    volatility that moves in common."""
    e = e[:, (e * e).mean(axis=0) > 1e-20 * (e * e).mean()]  # an asset that is itself a factor has none
    t, n = e.shape
    df = t - k - 1
    if min(n, df) < 3:
        return 0, float("nan")
    z = e / np.sqrt((e * e).mean(axis=0))
    size = np.sqrt((z * z).mean(axis=1))
    z = z[size > 0] / size[size > 0, None]
    z = z / np.sqrt((z * z).sum(axis=0) / df)
    values = np.linalg.eigvalsh(z.T @ z if n <= t else z @ z.T)[::-1]
    a, b = np.sqrt(df - 0.5), np.sqrt(n - 0.5)
    scaled = (values[0] - (a + b) ** 2) / ((a + b) * (1 / a + 1 / b) ** (1 / 3))
    top = max(1, min(8, (min(n, df) - 1) // 2))
    apart = np.flatnonzero(values[:top] > 1.5 * values[1 : top + 1])
    significant = stats.gamma.sf(scaled + 9.84801, 46.446, scale=0.186054) < 0.05
    return int(apart[-1]) + 1 if significant and len(apart) else 0, float(values[0] / values.sum())


def residual_cov(y: Array, x: Array | None) -> Array:
    """MLE (divide by T) covariance of the residuals of an OLS of ``y`` on ``x`` (``None``: no regressors)."""
    if x is None:
        e = y
    elif np.all(x[:, 0] == 1):
        # Centre the other regressors: the same residuals, without the cancellation between the
        # constant and regressors whose mean is large relative to their variation.
        z, e = x[:, 1:] - x[:, 1:].mean(axis=0), y - y.mean(axis=0)
        if z.shape[1]:
            coef, *_ = np.linalg.lstsq(z, e, rcond=None)
            e = e - z @ coef
    else:
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        e = y - x @ coef
    out: Array = (e.T @ e) / y.shape[0]
    return out


def logdet(a: Array) -> float:
    sign, value = np.linalg.slogdet(a)
    if sign <= 0:
        raise ValueError("covariance matrix is not positive definite (collinear returns?)")
    return float(value)
