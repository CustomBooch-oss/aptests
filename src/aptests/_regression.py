"""Least squares and the determinants of residual covariances."""

from __future__ import annotations

import numpy as np
from scipy import linalg, stats

from ._base import Array


def ols(f: Array, r: Array) -> tuple[Array, Array, Array]:
    """Intercepts (N), slopes (N x K) and residuals (T x N) of regressions of the columns of ``r`` on
    ``[1, f]``, on centred factors: a mean that is large beside the variation would cost digits."""
    mu, rbar = f.mean(axis=0), r.mean(axis=0)
    coef, *_ = np.linalg.lstsq(f - mu, r - rbar, rcond=None)
    b: Array = coef.T
    return rbar - b @ mu, b, r - rbar - (f - mu) @ coef


def thin_svd(a: Array) -> tuple[Array, Array, Array]:
    """``np.linalg.svd(a, full_matrices=False)``, or the slower algorithm where that does not converge:
    OpenBLAS 0.3.34 failed on one ordinary matrix of residuals in thousands."""
    try:
        u, s, vt = np.linalg.svd(a, full_matrices=False)
    except np.linalg.LinAlgError:
        u, s, vt = linalg.svd(a, full_matrices=False, lapack_driver="gesvd")
    return u, s, vt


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


def masked_ols(x: Array, y: Array, w: Array, penalty: Array | float = 0.0) -> Array:
    """Slopes (N x k) of each column of ``y`` (T x N) on ``x`` (T x k), over the rows where ``w`` is 1. Values
    of ``y`` elsewhere must be finite and do not count. ``penalty`` (k x k) shrinks the slopes, as in ridge
    regression."""
    k = x.shape[1]
    pairs = (x[:, :, None] * x[:, None, :]).reshape(len(x), k * k)
    moments = (w.T @ pairs).reshape(-1, k, k) + penalty
    out: Array = np.linalg.solve(moments, ((y * w).T @ x)[:, :, None])[:, :, 0]
    return out


def masked_components(
    x: Array, y: Array, w: Array, p: int, time: Array | float = 1.0
) -> tuple[Array, Array, Array]:
    """Regressions of ``y`` (T x N, seen where ``w`` is 1) on ``x``, which has a constant, and ``p`` unknown
    components: the components (T x p; uncorrelated with ``x``, variance one, the largest first), all the
    slopes (N x (k + p)) and the residuals (0 where ``w`` is). ``time`` (T x 1) weights the periods.

    Without gaps the components are the principal components of the residuals. With gaps there is no formula,
    and loadings and components take turns. Both are shrunk on the way, by the residual variance over their
    own, so that a component does not bend to fit a few returns; without gaps that changes nothing, and it
    changes little for a component that many assets load on. The slopes returned are not shrunk."""
    t, k = x.shape
    weights = w * time
    b = masked_ols(x, y, weights)
    e = (y - x @ b.T) * w
    if p == 0:
        return np.empty((t, 0)), b, e
    loadings = thin_svd(e * np.sqrt(time) / np.sqrt(w.mean(axis=0)))[2][:p].T
    if w.all():
        v = e @ loadings
    else:
        loadings = e.T @ np.linalg.qr(e @ loadings)[0] / np.sqrt(t)
        fitted, noise = np.zeros_like(y), float((e * e * time).sum() / w.sum())
        size, penalty = np.sqrt(noise), np.zeros((k + p, k + p))
        for _ in range(1_000):  # a few dozen do, unless a component is noise: then it hardly matters which
            v = masked_ols(loadings, (y - x @ b.T).T, w.T, noise * np.eye(p))
            v = _uncorrelated(v, x)
            both = np.hstack([x, v])
            spread = loadings.T @ loadings / len(loadings) + noise / t * np.eye(p)
            penalty[k:, k:] = noise * np.linalg.inv(spread)
            slopes = masked_ols(both, y, weights, penalty)
            b, loadings = slopes[:, :k], slopes[:, k:]
            before, fitted = fitted, both @ slopes.T
            noise = float((((y - fitted) * w) ** 2 * time).sum() / w.sum())
            if np.abs(fitted - before).max() <= 1e-8 * size:
                break
    v = _uncorrelated(v, x)
    v = v @ thin_svd(masked_ols(np.hstack([x, v]), y, weights)[:, k:])[2].T
    both = np.hstack([x, v])
    slopes = masked_ols(both, y, weights)
    return v, slopes, (y - both @ slopes.T) * w


def _uncorrelated(v: Array, x: Array) -> Array:
    """The columns of ``v`` made uncorrelated with ``x``, which has a constant, and each other."""
    out: Array = np.linalg.qr(v - x @ np.linalg.lstsq(x, v, rcond=None)[0])[0] * np.sqrt(len(v))
    return out


def weighted_components(x: Array, y: Array, w: Array, p: int) -> tuple[Array, Array, Array, Array]:
    """``masked_components`` by weighted least squares, and the weights of the periods (T x 1, mean one).

    Neither volatile assets nor turbulent periods should decide what the components are. Assets are divided
    by their residual volatility without components, or by its median if that is larger: a component would
    bend to a very quiet asset. Periods count by the inverse of their average squared residual after that."""
    v, slopes, e = masked_components(x, y, w, 0)
    if p == 0:
        return v, slopes, e, np.ones((len(y), 1))
    size = np.sqrt((e * e).sum(axis=0) / (w.sum(axis=0) - x.shape[1]))
    size = np.maximum(size, np.median(size))
    time = w.sum(axis=1, keepdims=True) / np.maximum(((e / size) ** 2).sum(axis=1, keepdims=True), 1e-3)
    time = time / time.mean()
    v, slopes, e = masked_components(x, y / size, w, p, time)
    return v, slopes * size[:, None], e * size, time


def _masked_eigenvalues(e: Array, w: Array) -> Array:
    """Eigenvalues, the largest first, of the correlation matrix of residuals with gaps set to zero, after
    dividing each period by its size as ``common_components`` does."""
    z = e / np.sqrt((e * e).sum(axis=0) / w.sum(axis=0))
    z = z / np.sqrt(np.maximum((z * z).sum(axis=1), 1e-300) / w.sum(axis=1))[:, None]
    z = z / np.sqrt((z * z).sum(axis=0))
    out: Array = np.linalg.eigvalsh(z.T @ z if z.shape[1] <= len(z) else z @ z.T)[::-1]
    return out


def masked_common_components(x: Array, y: Array, w: Array, most: int) -> int:
    """``common_components`` for data with gaps. Gaps spread one component over several eigenvalues, so they
    are filled in with ``p`` components, from none upwards, until no more than ``p`` stand out. The largest
    eigenvalue must exceed those of 19 samples of noise with the same gaps, always the same ones."""
    rng = np.random.default_rng(0)
    noise = max(_masked_eigenvalues(rng.standard_normal(y.shape) * w, w)[0] for _ in range(19))
    for p in range(most):
        v, slopes, e = masked_components(x, y, w, p)
        full = np.ones_like(w) if p else w
        values = _masked_eigenvalues(e + v @ slopes[:, x.shape[1] :].T, full)
        top = max(1, min(8, (len(values) - 1) // 2))
        apart = np.flatnonzero(values[:top] > 1.5 * values[1 : top + 1])
        if values[0] <= noise or not len(apart) or apart[-1] + 1 <= p:
            return p
    return most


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
