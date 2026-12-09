"""Shared input handling and result types."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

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

    def __str__(self) -> str:
        dist = self.distribution
        if self.df:
            dist += "(" + ", ".join(f"{d:g}" for d in self.df) + ")"
        return f"{self.name}: {self.statistic:.4g} ~ {dist}, p = {self.pvalue:.3g} (null: {self.null})"


def pandas_module() -> Any:
    try:
        return importlib.import_module("pandas")
    except ImportError as exc:
        raise ImportError("to_frame needs pandas: pip install pandas") from exc


def _two_d(x: ArrayLike, name: str) -> Array:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got {a.ndim} dimensions")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} is empty")
    return a


def _check_finite(a: Array, name: str) -> Array:
    if not np.all(np.isfinite(a)):
        raise ValueError(
            f"{name} contains NaN or infinite values; drop or fill them first, or pass dropna=True"
        )
    return a


def as_matrix(x: ArrayLike, name: str) -> Array:
    """Return ``x`` as a finite 2-D float array with observations in rows (1-D becomes one column)."""
    return _check_finite(_two_d(x, name), name)


def paired(r1: ArrayLike, r2: ArrayLike, n1: str, n2: str, dropna: bool = False) -> tuple[Array, Array]:
    """Coerce two return panels that must share their time dimension.

    With ``dropna``, periods where either panel has a missing or infinite value are dropped.
    """
    a, b = _two_d(r1, n1), _two_d(r2, n2)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"{n1} and {n2} need the same number of periods: {a.shape[0]} != {b.shape[0]}")
    if dropna:
        keep = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        if not keep.any():
            raise ValueError(f"no period has complete data in both {n1} and {n2}")
        a, b = a[keep], b[keep]
    return _check_finite(a, n1), _check_finite(b, n2)


def column_names(x: object, n: int, prefix: str) -> list[str]:
    """Column names of a pandas or Polars frame (or a named series); ``prefix_i`` otherwise."""
    cols = getattr(x, "columns", None)
    if cols is not None and len(cols) == n:
        return [str(c) for c in cols]
    name = getattr(x, "name", None)
    if n == 1 and isinstance(name, str | int) and name != "":
        return [str(name)]
    return [f"{prefix}_{i}" for i in range(n)]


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
