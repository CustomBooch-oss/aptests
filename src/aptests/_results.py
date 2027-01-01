"""The result classes: a test's outcome, and estimates with their covariances."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from functools import wraps
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

import numpy as np
from scipy import stats

from . import _fixed_b
from ._base import Array, check_flag, check_level, pandas_module, visible


class _Shown:
    """Shows what ``print`` does where IPython displays a value, as at the end of a notebook cell.
    ``repr`` keeps every field."""

    def __init_subclass__(cls, **options: Any) -> None:
        super().__init_subclass__(**options)
        # IPython prefers a class's own __repr__, which dataclasses have, to an inherited _repr_pretty_
        cls._repr_pretty_ = _Shown._repr_pretty_  # type: ignore[method-assign]

    def _repr_pretty_(self, printer: Any, cycle: bool) -> None:
        for i, line in enumerate(str(self).split("\n")):
            if i:
                printer.break_()  # keeps the indent inside a list or dict
            printer.text(line)

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            hint = (
                "; its p-values are in .pvalues"
                if name == "pvalue" and hasattr(type(self), "pvalues")
                else ""
            )
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}{hint}")


@dataclass(frozen=True)
class TestResult(_Shown):
    """Outcome of a hypothesis test.

    ``df`` holds the degrees of freedom of the reference distribution (``(d1, d2)`` for an F test,
    ``(d,)`` for a chi-square test, also less its mean and
    over its standard deviation (``"standardized chi2"``), ``()`` for a standard normal reference, and ``(p,
    b)`` for the ``"fixed-b"`` reference (see ``fixed_b`` in the tests that have it): ``p`` restrictions and
    the bandwidth ``b = (lags + 1) / T``).

    ``nobs`` is the number of periods the test used and ``n_dropped`` the number that ``dropna=True``
    left out. ``lags`` are the Newey-West lags used: with ``lags="auto"`` or ``"llsw"`` the number chosen,
    ``"andrews"`` for that option, whose kernel has no number of lags, and ``None`` for a function without
    that option.
    """

    __test__ = False  # not a pytest test class

    name: str
    statistic: float
    pvalue: float
    distribution: str
    df: tuple[float, ...]
    null: str
    nobs: int | None = None
    n_dropped: int = 0
    lags: int | str | None = None

    def __post_init__(self) -> None:
        # Plain numbers, so the repr reads statistic=1.23 rather than statistic=np.float64(1.23)
        object.__setattr__(self, "statistic", float(self.statistic))
        object.__setattr__(self, "pvalue", float(self.pvalue))
        if self.nobs is not None:
            object.__setattr__(self, "nobs", int(self.nobs))

    def __str__(self) -> str:
        return self._line(f"; {self.n_dropped} of {(self.nobs or 0) + self.n_dropped} periods dropped")

    def _line(self, note: str = "") -> str:
        """The result on one line. The result it belongs to leaves out the note on dropped periods."""
        dist = self.distribution
        if self.df:
            dist += "(" + ", ".join(f"{d:g}" for d in self.df) + ")"
        # a simulated p-value can be 0
        exact = self.distribution in ("F", "chi2", "normal", "weighted chi2", "standardized chi2")
        p = "p < 1e-300" if exact and self.pvalue == 0 else f"p = {self.pvalue:.3g}"
        if self.distribution == "fixed-b" and self.pvalue == _fixed_b.LEAST:
            p = f"p < {_fixed_b.LEAST:.0e}"
        return visible(
            f"{self.name}: {self.statistic:.4g} ~ {dist}, {p} "
            f"(null: {self.null}{note * (self.n_dropped > 0)})"
        )


class BetaTests(_Shown, tuple[TestResult, ...]):
    """The results of ``beta_test``: a tuple of ``TestResult``, one per factor in the order of the columns,
    that prints one line for each and gives the names, statistics and p-values of all together."""

    @property
    def names(self) -> list[str]:
        """The factors."""
        return [t.name.split(", ", 1)[1] for t in self]

    @property
    def statistics(self) -> Array:
        return np.array([t.statistic for t in self])

    @property
    def pvalues(self) -> Array:
        return np.array([t.pvalue for t in self])

    def to_frame(self) -> Any:
        """A pandas DataFrame with a row per factor and the fields of ``TestResult`` (needs pandas)."""
        rows = [{k: v for k, v in vars(t).items() if k != "name"} for t in self]
        return pandas_module().DataFrame(rows, index=self.names)

    def __str__(self) -> str:
        return "\n".join(map(str, self))


def fixed_b_test(test: TestResult, lags: Any, nobs: int, factors: int = 0) -> TestResult:
    """``test``, a chi-square Wald or normal t statistic with a Newey-West covariance of ``lags`` lags
    from ``nobs`` periods, with its p-value from the fixed-b distribution (Kiefer and Vogelsang 2005), for
    residuals from a regression on ``factors`` factors."""
    _fixed_b.bandwidth(lags, nobs)  # refuses lags without a number
    normal = test.distribution == "normal"
    p = 1 if normal else int(test.df[0])
    stat = test.statistic**2 if normal else test.statistic
    b = (int(lags) + 1) / nobs
    pvalue = _fixed_b.pvalue(stat, p, lags, nobs, factors)
    return replace(test, pvalue=pvalue, distribution="fixed-b", df=(float(p), b))


class Result(_Shown):
    """A result whose ``print`` output is its ``summary()``. Two results are equal when all their
    fields are, arrays included (NaN equals NaN). The arrays cannot be written to: copy one to change it."""

    def __init_subclass__(cls, **options: Any) -> None:
        super().__init_subclass__(**options)
        if "summary" in vars(cls):  # names from the data must not act on the terminal
            summary = vars(cls)["summary"]
            cls.summary = wraps(summary)(lambda self: visible(summary(self)))  # type: ignore[method-assign]

    def __post_init__(self) -> None:
        for f in fields(self):  # type: ignore[arg-type]
            object.__setattr__(self, f.name, _read_only(getattr(self, f.name)))

    def summary(self) -> str:
        raise NotImplementedError

    def __str__(self) -> str:
        return self.summary()

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return all(_same(getattr(self, f.name), getattr(other, f.name)) for f in fields(self))  # type: ignore[arg-type]

    __hash__ = None  # type: ignore[assignment]  # the fields hold arrays

    def _periods(self) -> str:
        """The number of periods for a summary, with those dropped."""
        nobs: int = getattr(self, "nobs", 0)
        dropped: int = getattr(self, "n_dropped", 0)
        return f"{nobs}" + f" ({dropped} of {nobs + dropped} periods dropped)" * (dropped > 0)


def _read_only(x: Any) -> Any:
    """``x`` with every array in it, also inside a dict, as a view that cannot be written to."""
    if type(x) is np.ndarray:
        x = x.view()
        x.setflags(write=False)
        return x
    if type(x) is dict:
        return {k: _read_only(v) for k, v in x.items()}
    return x


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b, equal_nan=True)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple) and type(a) is type(b):
        return len(a) == len(b) and all(map(_same, a, b))
    if hasattr(a, "equals"):  # a pandas or Polars object
        return type(a) is type(b) and bool(a.equals(b))
    return bool(a == b or (a != a and b != b))


class Estimates(Result):
    """``std_errors``, ``tstats``, ``pvalues`` and ``conf_int`` from a result's ``cov`` dictionary."""

    names: list[str]
    cov: dict[str, Array]
    _default_kind: ClassVar[str] = "misspecification_robust"
    _label: ClassVar[str] = "params"

    def _estimates(self) -> Array:
        raise NotImplementedError

    def _kind(self, kind: str | None) -> str:
        if kind is not None and not isinstance(kind, str):
            raise TypeError(
                f"kind is the name of a type of standard error ({', '.join(self.cov)}), got {kind!r}"
                + "; give a confidence level as confidence_level=..." * isinstance(kind, float)
            )
        return kind or (next(iter(self.cov)) if len(self.cov) == 1 else self._default_kind)

    def std_errors(self, kind: str | None = None) -> Array:
        """Standard errors of the estimates for one of the covariance types in ``cov`` (by default
        ``"misspecification_robust"``, ``"ols"`` for ``AlphaResult``, or the only one there is), an
        array in the order of ``names``; ``to_frame()`` labels them."""
        kind = self._kind(kind)
        if kind not in self.cov:
            raise ValueError(
                f"unknown standard-error type {kind!r}; use one of {', '.join(self.cov)}"
                + "; 'bootstrap' needs a fit with bootstrap=999 or another number of draws"
                * (kind == "bootstrap" and hasattr(self, "bootstrap_draws"))
            )
        return np.sqrt(np.diag(self.cov[kind]))

    def tstats(self, kind: str | None = None) -> Array:
        """t-statistics: the estimates divided by ``std_errors(kind)``."""
        return self._estimates() / self.std_errors(kind)

    def pvalues(self, kind: str | None = None, *, fixed_b: bool = False) -> Array:
        """Two-sided normal p-values of ``tstats(kind)``, or with ``fixed_b=True`` from the fixed-b
        distribution of Kiefer and Vogelsang (2005) for the Newey-West lags used (see ``fixed_b`` in the
        guide to choosing lags)."""
        check_flag(fixed_b, "fixed_b")
        t = self.tstats(kind)
        if not fixed_b:
            return 2 * stats.norm.sf(np.abs(t))
        lags, nobs = self._fixed_b(kind)
        k = self._regressors()
        return np.array([_fixed_b.pvalue(x * x, 1, g, n, k) for x, g, n in zip(t, lags, nobs, strict=True)])

    def conf_int(
        self, kind: str | None = None, *, confidence_level: float = 0.95, fixed_b: bool = False
    ) -> Array:
        """Confidence intervals, shape (P, 2): normal (the estimates -/+ z ``std_errors(kind)``), or
        bootstrap percentile intervals for ``kind="bootstrap"`` when the result holds ``bootstrap_draws``.
        With ``fixed_b=True`` the critical value is from the fixed-b distribution (Kiefer and Vogelsang
        2005) instead of the normal."""
        check_level(confidence_level)
        check_flag(fixed_b, "fixed_b")
        draws = getattr(self, "bootstrap_draws", None)
        if kind == "bootstrap" and draws is not None and not fixed_b:
            tail = (1.0 - confidence_level) / 2
            out: Array = np.quantile(draws, [tail, 1.0 - tail], axis=0).T
            return out
        est, se = self._estimates(), self.std_errors(kind)
        if fixed_b:
            lags, nobs = self._fixed_b(kind)
            k = self._regressors()
            z: Any = np.array(
                [_fixed_b.t_critical(confidence_level, g, n, k) for g, n in zip(lags, nobs, strict=True)]
            )
        else:
            z = stats.norm.ppf(0.5 + confidence_level / 2)
        return np.column_stack((est - z * se, est + z * se))

    def _fixed_b_kinds(self) -> tuple[str, ...]:
        """The types in ``cov`` that are a Newey-West long-run covariance and nothing else, so that the
        fixed-b distribution applies."""
        return ()

    def _regressors(self) -> int:
        """The factors in the regression whose residuals the fixed-b covariance is from."""
        return 0

    def _fixed_b(self, kind: str | None) -> tuple[list[Any], list[Any]]:
        """The lags and periods behind each estimate, for fixed-b p-values with ``cov[kind]``."""
        kind = self._kind(kind)
        self.std_errors(kind)  # validates kind
        if kind not in self._fixed_b_kinds():
            allowed = self._fixed_b_kinds()
            raise ValueError(
                f"fixed_b=True applies to a Newey-West covariance alone; {type(self).__name__}'s {kind!r} "
                + (f"is not one (use {', '.join(map(repr, allowed))})" if allowed else "is not one")
            )
        p = len(self._estimates())
        lags, nobs = getattr(self, "lags", None), getattr(self, "nobs", None)
        return (
            list(lags) if isinstance(lags, np.ndarray) else [lags] * p,
            list(nobs) if isinstance(nobs, np.ndarray) else [nobs] * p,
        )

    def to_frame(self, kind: str | None = None, *, confidence_level: float | None = None) -> Any:
        """The estimates as a pandas DataFrame, then ``std_errors_<kind>`` and ``tstats_<kind>`` for
        every standard-error type in ``cov``, one row per name in ``names`` (needs pandas).

        With ``kind`` or ``confidence_level`` the columns are instead the estimates, ``std_errors``,
        ``tstats``, ``pvalues`` and the confidence bounds ``lower`` and ``upper`` for one type of
        standard error (by default as in ``std_errors``) and one level (by default 0.95)."""
        if kind is not None or confidence_level is not None:
            return self._one_kind(kind, confidence_level)
        pd = pandas_module()
        data: dict[str, Array] = {self._label: self._estimates()}
        for kind in self.cov:
            data[f"std_errors_{kind}"] = self.std_errors(kind)
            data[f"tstats_{kind}"] = self.tstats(kind)
        return pd.DataFrame(data, index=self.names)

    def _one_kind(self, kind: str | None, confidence_level: float | None) -> Any:
        ci = self.conf_int(kind, confidence_level=0.95 if confidence_level is None else confidence_level)
        data = {
            self._label: self._estimates(),
            "std_errors": self.std_errors(kind),
            "tstats": self.tstats(kind),
            "pvalues": self.pvalues(kind),
            "lower": ci[:, 0],
            "upper": ci[:, 1],
        }
        return pandas_module().DataFrame(data, index=self.names)

    def _table(self) -> str:
        """Estimates, standard errors, t-statistics and p-values of the default kind, one per line."""
        width = max(len(n) for n in self.names) + 2
        lines = [f"{'':{width}s}{'estimate':>12s}{'std_error':>12s}{'tstat':>8s}{'pvalue':>10s}"]
        columns = (self._estimates(), self.std_errors(), self.tstats(), self.pvalues())
        for name, b, se, t, p in zip(self.names, *columns, strict=True):
            lines.append(f"{name:{width}s}{b:12.4g}{se:12.4g}{t:8.2f}{p:10.3g}")
        return "\n".join(lines)


def shortened(rows: list[str], size: Array, most: int = 40) -> list[str]:
    """The lines of a table, or of one with more than ``most`` the 20 with the largest ``size``."""
    if len(rows) <= most:
        return rows
    keep = np.sort(np.argsort(-size, kind="stable")[:20])
    return [*(rows[i] for i in keep), f"... and {len(rows) - 20} smaller t-statistics (to_frame() has all)"]


R = TypeVar("R")


def value_or_reason(fn: Callable[[], R]) -> R | str:
    try:
        return fn()
    except (ValueError, np.linalg.LinAlgError) as exc:
        return str(exc)
