"""What a public function records in its results: periods used, periods dropped and lags chosen."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from functools import wraps
from inspect import signature
from typing import Any, ParamSpec, TypeVar

import numpy as np

from ._base import check_flag, check_rng
from ._results import Result, TestResult, fixed_b_test

P = ParamSpec("P")
T = TypeVar("T")


@dataclass
class _Record:
    """What the shared helpers saw during one call of a public function."""

    periods: list[int] = field(default_factory=list)  # rows of the panels before and
    kept: list[int] = field(default_factory=list)  # after dropping missing values
    lags: list[int] = field(default_factory=list)  # chosen by lags="auto" or "llsw"


_RECORD: ContextVar[_Record | None] = ContextVar("aptests_record", default=None)


def record_lag(lag: int) -> int:
    """Note a lag that ``lags="auto"`` or ``"llsw"`` chose, for the result's ``lags``."""
    record = _RECORD.get()
    if record is not None:
        record.lags.append(lag)
    return lag


def with_sample(function: Callable[P, T]) -> Callable[P, T]:
    """Fill in ``nobs``, ``n_dropped`` and ``lags`` of the results a public function returns, from
    what ``paired`` and the automatic lag selection saw while it ran. The functions themselves then
    need not pass these on at every ``return``."""
    parameters = signature(function).parameters
    has_lags = "lags" in parameters
    flags = [name for name, p in parameters.items() if isinstance(p.default, bool)]

    @wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        for name in flags:
            check_flag(kwargs.get(name), name)
        check_rng(kwargs.get("rng"))
        if kwargs.get("fixed_b") and kwargs.get("lags") == "andrews":
            raise ValueError(
                "fixed_b=True needs a number of Newey-West lags (an integer or 'auto'); lags='andrews' uses "
                "another kernel and prewhitening"
            )
        outer, record = _RECORD.get(), _Record()
        token = _RECORD.set(record)
        try:
            out = function(*args, **kwargs)
        except ValueError as error:
            text = str(error)
            if (
                "unbalanced" in flags
                and text.startswith("test_assets contains NaN")
                and "dropna=True" in text
            ):
                raise ValueError(f"{text}, or keep them with unbalanced=True") from None
            raise
        finally:
            _RECORD.reset(token)
        if outer is not None:  # called by another public function, whose result needs them too
            outer.periods += record.periods
            outer.kept += record.kept
            outer.lags += record.lags
        lags: Any = kwargs.get("lags", 0) if has_lags else None
        if lags in ("auto", "llsw"):
            if kwargs.get("fixed_b") and len(set(record.lags)) > 1:
                chosen = ", ".join(map(str, sorted(set(record.lags))))
                raise ValueError(
                    f"fixed_b=True needs one bandwidth, but lags={lags!r} chose different lags for the "
                    f"covariances in this test ({chosen}); give lags as an integer"
                )
            lags = max(record.lags, default=0)  # the largest, when several covariances chose their own
        if isinstance(lags, np.integer):
            lags = int(lags)
        filled: T = _fill(out, max(record.periods), record.kept[0], lags)
        if kwargs.get("fixed_b"):
            filled = _fixed_b_all(filled, lags, record.kept[0])
        return filled

    return wrapper


def _fixed_b_all(x: Any, lags: Any, nobs: int) -> Any:
    """``fixed_b_test`` on every chi-square or normal ``TestResult`` in ``x``; the public functions with a
    ``fixed_b`` option refuse the statistics it does not apply to before they get here."""
    if isinstance(x, tuple):
        return tuple(_fixed_b_all(v, lags, nobs) for v in x)
    if isinstance(x, TestResult) and x.distribution in ("chi2", "normal"):
        return fixed_b_test(x, lags, nobs)
    return x


def _fill(x: Any, periods: int, nobs: int, lags: int | str | None) -> Any:
    if isinstance(x, tuple):
        return tuple(_fill(v, periods, nobs, lags) for v in x)
    if isinstance(x, dict):
        return {k: _fill(v, periods, nobs, lags) for k, v in x.items()}
    if isinstance(x, TestResult) and x.nobs is not None:  # filled by an inner call, on cleaned data
        return replace(x, n_dropped=periods - nobs) if x.nobs == nobs else x
    if not isinstance(x, TestResult | Result):
        return x
    nobs = getattr(x, "nobs", None) or nobs
    changes: dict[str, Any] = {"nobs": nobs, "n_dropped": periods - nobs}
    if getattr(x, "lags", 0) is None:
        changes["lags"] = lags
    for f in fields(x):  # type: ignore[arg-type]
        value = getattr(x, f.name)
        if isinstance(value, TestResult | Result | tuple | dict):
            changes.setdefault(f.name, _fill(value, periods, nobs, lags))
    return replace(x, **changes)  # type: ignore[type-var]
