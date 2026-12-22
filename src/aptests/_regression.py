"""Least squares and the determinants of residual covariances."""

from __future__ import annotations

import numpy as np

from ._base import Array


def ols(f: Array, r: Array) -> tuple[Array, Array, Array]:
    """Intercepts (N), slopes (N x K) and residuals (T x N) of regressions of the columns of ``r`` on
    ``[1, f]``, on centred factors: a mean that is large beside the variation would cost digits."""
    mu, rbar = f.mean(axis=0), r.mean(axis=0)
    coef, *_ = np.linalg.lstsq(f - mu, r - rbar, rcond=None)
    b: Array = coef.T
    return rbar - b @ mu, b, r - rbar - (f - mu) @ coef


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
