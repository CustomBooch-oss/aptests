"""Shared input handling and result types."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class TestResult:
    """Outcome of a hypothesis test.

    ``df`` holds the degrees of freedom of the reference distribution (``(d1, d2)`` for an F test,
    ``(d,)`` for a chi-square test, ``()`` for a standard normal reference).
    """

    __test__ = False  # not a pytest test class

    name: str
    statistic: float
    pvalue: float
    distribution: str
    df: tuple[float, ...]
    null: str


def as_matrix(x: ArrayLike, name: str) -> Array:
    """Return ``x`` as a finite 2-D float array with observations in rows (1-D becomes one column)."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got {a.ndim} dimensions")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinite values; drop or fill them first")
    return a


def paired(r1: ArrayLike, r2: ArrayLike, n1: str, n2: str) -> tuple[Array, Array]:
    """Coerce two return panels that must share their time dimension."""
    a, b = as_matrix(r1, n1), as_matrix(r2, n2)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"{n1} and {n2} need the same number of periods: {a.shape[0]} != {b.shape[0]}")
    return a, b


def residual_cov(y: Array, x: Array | None) -> Array:
    """MLE (divide by T) covariance of the residuals of an OLS of ``y`` on ``x`` (``None``: no regressors)."""
    if x is None:
        e = y
    else:
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        e = y - x @ coef
    out: Array = (e.T @ e) / y.shape[0]
    return out


def logdet(a: Array) -> float:
    sign, value = np.linalg.slogdet(a)
    if sign <= 0:
        raise np.linalg.LinAlgError("covariance matrix is not positive definite (collinear returns?)")
    return float(value)
