"""Shared input handling and result types."""

from __future__ import annotations

import importlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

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


def pandas_module(what: str = "to_frame") -> Any:
    try:
        return importlib.import_module("pandas")
    except ImportError as exc:
        raise ImportError(f"{what} needs pandas: pip install pandas") from exc


def _non_numeric_columns(x: object) -> list[str]:
    """Names of the date, time or text columns of a Polars or pandas frame. Polars turns a date
    column into a number of days, so it would otherwise be read as a return series."""
    schema: Any = getattr(x, "schema", None)
    if schema is not None and hasattr(schema, "items"):  # Polars
        return [str(n) for n, t in schema.items() if not (t.is_numeric() or str(t) == "Boolean")]
    dtypes: Any = getattr(x, "dtypes", None)
    if dtypes is not None and hasattr(dtypes, "items"):  # pandas
        return [str(n) for n, t in dtypes.items() if getattr(t, "kind", "O") not in "biuf"]
    return []


def _floats(x: Any) -> Array:
    """``x`` as a float array, the missing values of masked arrays and nullable pandas columns as NaN."""
    if isinstance(x, np.ma.MaskedArray):
        filled: Array = np.ma.filled(x.astype(np.float64), np.nan)
        return filled
    try:
        return np.asarray(x, dtype=np.float64)
    except TypeError:
        if not hasattr(x, "iloc"):
            raise
        out: Array = x.to_numpy(dtype=np.float64, na_value=np.nan)
        return out


def as_panel(x: ArrayLike, name: str) -> Array:
    """``x`` as a 2-D float array with observations in rows, missing values included."""
    bad = _non_numeric_columns(x)
    if bad:
        raise TypeError(
            f"{name} has columns that are not numbers: {', '.join(bad)}. Drop them (rows are paired "
            "by position); aptests.align matches panels by a date column or index"
        )
    if np.iscomplexobj(x):
        raise TypeError(f"{name} must be real numbers, got complex values")
    dtype: Any = getattr(x, "dtype", None)
    if getattr(dtype, "kind", "f") in "mM" or (hasattr(dtype, "is_temporal") and dtype.is_temporal()):
        raise TypeError(f"{name} must be numbers, got dates or times")
    a = _floats(x)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got {a.ndim} dimensions")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} is empty")
    return a


def _listed(items: list[str]) -> str:
    """``items`` as "a, b and c", the first five when there are more than six."""
    if len(items) > 6:
        return ", ".join(items[:5]) + f" and {len(items) - 5} more"
    return " and ".join([", ".join(items[:-1]), items[-1]]) if len(items) > 1 else items[0]


def _columns(source: object, n: int, which: Iterable[int]) -> list[str]:
    """The columns ``which`` of an ``n``-column panel for an error message: quoted names when
    ``source``, the panel the caller gave, has them, and numbers otherwise."""
    names = column_names(source, n, "")
    return [str(j) if names[j] == f"_{j}" else repr(names[j]) for j in which]


def _check_finite(a: Array, name: str, source: object = None) -> Array:
    bad = (~np.isfinite(a)).sum(axis=0)
    if bad.any():
        cols = np.flatnonzero(bad)
        labels = _columns(source, a.shape[1], cols)
        where = _listed([f"{c} ({k} of {len(a)})" for c, k in zip(labels, bad[cols], strict=True)])
        raise ValueError(
            f"{name} contains NaN or infinite values in column{'s' * (len(cols) > 1)} {where}; drop or "
            "fill them first, or pass dropna=True"
        )
    return a


def as_matrix(x: ArrayLike, name: str) -> Array:
    """Return ``x`` as a finite 2-D float array with observations in rows (1-D becomes one column)."""
    return _check_finite(as_panel(x, name), name, x)


def check_same_index(x1: object, x2: object, n1: str, n2: str) -> None:
    """Raise if two pandas objects carry different row indexes: rows are paired by position."""
    i1: Any = getattr(x1, "index", None)
    i2: Any = getattr(x2, "index", None)
    if hasattr(i1, "equals") and hasattr(i2, "equals") and not i1.equals(i2):
        raise ValueError(
            f"{n1} and {n2} have different indexes; rows are paired by position, so match them by "
            "date first with aptests.align"
        )


def same_periods(r1: ArrayLike, r2: ArrayLike, n1: str, n2: str) -> tuple[Array, Array]:
    """Two panels as arrays, missing values included, that must have the same index and length."""
    check_same_index(r1, r2, n1, n2)
    a, b = as_panel(r1, n1), as_panel(r2, n2)
    if a.shape[0] != b.shape[0]:
        raise ValueError(f"{n1} and {n2} need the same number of periods: {a.shape[0]} != {b.shape[0]}")
    return a, b


def paired(r1: ArrayLike, r2: ArrayLike, n1: str, n2: str, dropna: bool = False) -> tuple[Array, Array]:
    """Coerce two return panels that must share their time dimension.

    Pandas inputs must have equal indexes. With ``dropna``, periods where either panel has a
    missing or infinite value are dropped.
    """
    a, b = same_periods(r1, r2, n1, n2)
    if dropna:
        keep = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
        if not keep.any():
            raise ValueError(f"no period has complete data in both {n1} and {n2}")
        a, b = a[keep], b[keep]
    return _check_finite(a, n1, r1), _check_finite(b, n2, r2)


def _collinear(z: Array) -> list[int] | None:
    """``None``, or the columns of ``z`` that are collinear or so nearly that results lose accuracy: a
    condition number above 1e5 (stress tests lost three digits at about 1e6). The list is empty when
    there are more columns than periods, so that no column in particular is at fault."""
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    if len(s) < z.shape[1]:
        return []
    if s[-1] > 1e-5 * s[0]:
        return None
    weights = np.abs(vt[-1])  # of the combination that (nearly) vanishes
    return [int(j) for j in np.flatnonzero(weights > 1e-3 * weights.max())]


def _collinear_message(name: str, columns: list[int], n: int, source: object, rest: str) -> str:
    if not columns:
        return f"{name} are collinear: {n} columns are more than the number of periods"
    which = _listed(_columns(source, n, columns))
    return f"{name} are collinear (or nearly): {rest} (columns involved: {which})"


def check_regressors(f: Array, name: str, source: object = None) -> None:
    """Raise if a column of ``f`` is constant or the columns are collinear (with the intercept).
    ``source``, here and below, is the panel the caller gave, for its column names."""
    if f.shape[0] < 2:
        raise ValueError(f"{name} has {f.shape[0]} period; at least 2 are needed")
    n, sd = f.shape[1], f.std(axis=0)
    for c in _columns(source, n, np.flatnonzero(sd <= 1e-12 * np.abs(f).max(axis=0))):
        raise ValueError(f"{name} column {c} is constant, so it is collinear with the intercept")
    bad = _collinear((f - f.mean(axis=0)) / sd)
    if bad is not None:
        rest = "a column is a linear combination of the others"
        raise ValueError(_collinear_message(name, bad, n, source, rest))


def check_assets(
    f: Array, r: Array, name: str, regressors: str, source: object = None, joint: bool = True
) -> None:
    """Raise if a test asset is constant or exactly spanned by ``[1, f]`` or, with ``joint``, if the
    residuals of the test assets are collinear (a test asset is a combination of others and ``f``)."""
    x = np.hstack([np.ones((r.shape[0], 1)), f])
    coef, *_ = np.linalg.lstsq(x, r, rcond=None)
    e = r - x @ coef
    n, sd_e = r.shape[1], e.std(axis=0)
    spanned = np.flatnonzero(sd_e <= 1e-8 * r.std(axis=0) + 1e-12 * np.abs(r).max(axis=0))
    for c in _columns(source, n, spanned):
        raise ValueError(f"{name} column {c} is constant or an exact combination of the {regressors}")
    bad = _collinear(e / sd_e) if joint and n > 1 else None
    if bad is not None:
        rest = f"a column is a combination of the others and the {regressors}"
        raise ValueError(_collinear_message(name, bad, n, source, rest))


def check_returns(r: Array, name: str, source: object = None, joint: bool = True) -> None:
    """Raise if a column of ``r`` is constant or, with ``joint``, if the columns are collinear (as
    they always are with more columns than periods)."""
    n, sd = r.shape[1], r.std(axis=0)
    for c in _columns(source, n, np.flatnonzero(sd <= 1e-12 * np.abs(r).max(axis=0))):
        raise ValueError(f"{name} column {c} is constant")
    bad = _collinear((r - r.mean(axis=0)) / sd) if joint and n > 1 else None
    if bad is not None:
        rest = "a column is a linear combination of the others"
        raise ValueError(_collinear_message(name, bad, n, source, rest))


Lags = int | Literal["auto"]


def check_lags(lags: Lags) -> None:
    if lags == "auto":
        return
    if isinstance(lags, bool) or not isinstance(lags, int | np.integer):
        raise TypeError(f"lags must be an integer or 'auto', got {type(lags).__name__}")
    if lags < 0:
        raise ValueError("lags must be non-negative")


def check_level(level: float) -> None:
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")


class Result:
    """A result whose ``print`` output is its ``summary()``."""

    def summary(self) -> str:
        raise NotImplementedError

    def __str__(self) -> str:
        return self.summary()


class Estimates(Result):
    """``std_errors``, ``tstats``, ``pvalues`` and ``conf_int`` from a result's ``cov`` dictionary."""

    names: list[str]
    cov: dict[str, Array]
    _default_kind: ClassVar[str] = "misspecification_robust"
    _label: ClassVar[str] = "params"

    def _estimates(self) -> Array:
        raise NotImplementedError

    def std_errors(self, kind: str | None = None) -> Array:
        """Standard errors of the estimates for one of the covariance types in ``cov`` (by default
        ``"misspecification_robust"``, ``"ols"`` for ``AlphaResult``, or the only one there is)."""
        kind = kind or self._default_kind
        if kind not in self.cov:
            raise ValueError(f"unknown standard-error type {kind!r}; use one of {', '.join(self.cov)}")
        return np.sqrt(np.diag(self.cov[kind]))

    def tstats(self, kind: str | None = None) -> Array:
        """t-statistics: the estimates divided by ``std_errors(kind)``."""
        return self._estimates() / self.std_errors(kind)

    def pvalues(self, kind: str | None = None) -> Array:
        """Two-sided normal p-values of ``tstats(kind)``."""
        return 2 * stats.norm.sf(np.abs(self.tstats(kind)))

    def conf_int(self, kind: str | None = None, confidence_level: float = 0.95) -> Array:
        """Normal confidence intervals, shape (P, 2): the estimates -/+ z ``std_errors(kind)``."""
        check_level(confidence_level)
        z = stats.norm.ppf(0.5 + confidence_level / 2)
        est, se = self._estimates(), self.std_errors(kind)
        return np.column_stack((est - z * se, est + z * se))

    def to_frame(self) -> Any:
        """The estimates as a pandas DataFrame, then ``std_errors_<kind>`` and ``tstats_<kind>`` for
        every standard-error type in ``cov``, one row per name in ``names`` (needs pandas)."""
        pd = pandas_module()
        data: dict[str, Array] = {self._label: self._estimates()}
        for kind in self.cov:
            data[f"std_errors_{kind}"] = self.std_errors(kind)
            data[f"tstats_{kind}"] = self.tstats(kind)
        return pd.DataFrame(data, index=self.names)

    def _table(self) -> str:
        """Estimates, standard errors, t-statistics and p-values of the default kind, one per line."""
        width = max(len(n) for n in self.names) + 2
        lines = [f"{'':{width}s}{'estimate':>12s}{'std_error':>12s}{'tstat':>8s}{'pvalue':>10s}"]
        columns = (self._estimates(), self.std_errors(), self.tstats(), self.pvalues())
        for name, b, se, t, p in zip(self.names, *columns, strict=True):
            lines.append(f"{name:{width}s}{b:12.4g}{se:12.4g}{t:8.2f}{p:10.3g}")
        return "\n".join(lines)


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
        raise np.linalg.LinAlgError("covariance matrix is not positive definite (collinear returns?)")
    return float(value)
