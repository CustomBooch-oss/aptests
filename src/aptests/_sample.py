"""What a public function records in its results: periods used, periods dropped and lags chosen."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from functools import wraps
from inspect import signature
from typing import Any, ParamSpec, TypeVar

import numpy as np

from ._base import check_flag, check_rng
from ._results import BetaTests, Result, TestResult, fixed_b_test

P = ParamSpec("P")
T = TypeVar("T")


@dataclass
class _Record:
    """What the shared helpers saw during one call of a public function."""

    periods: list[int] = field(default_factory=list)  # rows of the panels before and
    kept: list[int] = field(default_factory=list)  # after dropping missing values
    lags: list[int] = field(default_factory=list)  # chosen by lags="auto" or "llsw"
    factors: int = 0  # in the regression whose residuals the fixed-b covariance is from


_RECORD: ContextVar[_Record | None] = ContextVar("aptests_record", default=None)


def record_lag(lag: int) -> int:
    """Note a lag that ``lags="auto"`` or ``"llsw"`` chose, for the result's ``lags``."""
    record = _RECORD.get()
    if record is not None:
        record.lags.append(lag)
    return lag


def record_factors(k: int) -> None:
    """Note that the test's covariance is from residuals of a regression on ``k`` factors, which leave it
    fewer degrees of freedom, for its fixed-b p-value."""
    record = _RECORD.get()
    if record is not None:
        record.factors = k


def common_lags(lags: int | str, fits: Iterable[Any]) -> int | str:
    """The number of lags that all ``fits`` used, or ``lags`` as given when ``"auto"`` chose several. A fit
    that could not run is a text, the reason."""
    used = {fit.lags for fit in fits if not isinstance(fit, str)}
    return used.pop() if len(used) == 1 else lags


_INSIDE: ContextVar[bool] = ContextVar("aptests_inside", default=False)
_FACTORS = ("factors", "factors1", "factors2", "controls", "models")


def named_risk_free(names: Iterable[Any]) -> list[Any]:
    """Those of the column names that say risk-free rate, such as RF in Kenneth French's files."""
    return [c for c in names if str(c).strip().lower().replace("-", "_") in {"rf", "risk_free", "riskfree"}]


def warns_of_risk_free(function: Callable[P, T], warn: bool = True) -> Callable[P, T]:
    """Warn if a column of the factors is named like the risk-free rate, once for each call by the user and
    not for the functions that ``function`` calls. ``warn=False`` only keeps those quiet. Warn likewise if
    ``lags="andrews"`` left a joint test without its fixed-b p-value."""
    parameters = signature(function).parameters
    names = list(parameters)
    corrects = "fixed_b" in parameters and parameters["fixed_b"].default is None

    @wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        if warn and not _INSIDE.get():
            given = {**dict(zip(names, args, strict=False)), **kwargs}
            panels = [given.get(name) for name in _FACTORS]
            panels += [x for panel in panels if isinstance(panel, Mapping) for x in panel.values()]
            for panel in panels:
                columns = getattr(panel, "columns", None)
                found = named_risk_free([getattr(panel, "name", "")] if columns is None else columns)
                if found:
                    warnings.warn(
                        f"the factors include a column {found[0]!r}, which looks like the risk-free rate and "
                        "is used as a factor. Leave it out, after subtracting it from the test assets if "
                        "they are not excess returns yet; if it is a factor, rename it",
                        stacklevel=2,
                    )
                    break
        token = _INSIDE.set(True)
        try:
            out = function(*args, **kwargs)
        finally:
            _INSIDE.reset(token)
        if (
            corrects
            and not _INSIDE.get()
            and kwargs.get("lags") == "andrews"
            and kwargs.get("fixed_b") is None
        ):
            if "confidence_level" in parameters:  # a set of premia, each tested on the N assets
                tests = np.asarray(args[0] if args else kwargs["test_assets"]).shape
                assets = tests[1] if len(tests) > 1 else 1
                periods, joint = tests[0], assets if kwargs.get("method", "ar") == "ar" else 1
            else:
                periods, joint = _chi_square(out)
            if joint > 1 and periods < 50 * joint:
                warnings.warn(
                    f"lags='andrews' has no fixed-b p-value, and the chi-square one used here rejects a true "
                    f"null too often in a joint test of {joint} restrictions with {periods} periods: use "
                    "lags='llsw', or pass fixed_b=False if the chi-square is what you want",
                    stacklevel=2,
                )
        return out

    return wrapper


def _chi_square(x: Any) -> tuple[int, int]:
    """The periods and the most degrees of freedom of the chi-square tests in ``x``, else zeros."""
    if isinstance(x, tuple):
        return max(map(_chi_square, x), key=lambda found: found[1], default=(0, 0))
    test = getattr(x, "test", x)
    if isinstance(test, TestResult) and test.distribution == "chi2":
        return test.nobs or 0, int(test.df[0])
    return 0, 0


def with_sample(function: Callable[P, T]) -> Callable[P, T]:
    """Fill in ``nobs``, ``n_dropped`` and ``lags`` of the results a public function returns, from
    what ``paired`` and the automatic lag selection saw while it ran. The functions themselves then
    need not pass these on at every ``return``."""
    parameters = signature(function).parameters
    has_lags = "lags" in parameters
    flags = [name for name, p in parameters.items() if isinstance(p.default, bool) or name == "fixed_b"]
    # fixed_b=None: the fixed-b distribution unless the lags have no number
    corrects = "fixed_b" in parameters and parameters["fixed_b"].default is None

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
            # premia_interval, the one with a confidence level, takes each premium's own lag
            if kwargs.get("fixed_b") and "confidence_level" not in parameters and len(set(record.lags)) > 1:
                chosen = ", ".join(map(str, sorted(set(record.lags))))
                raise ValueError(
                    f"fixed_b=True needs one bandwidth, but lags={lags!r} chose different lags for the "
                    f"covariances in this test ({chosen}); give lags as an integer"
                )
            lags = max(record.lags, default=0)  # the largest, when several covariances chose their own
        if isinstance(lags, np.integer):
            lags = int(lags)
        filled: T = _fill(out, max(record.periods), record.kept[0], lags)
        fixed_b = kwargs.get("fixed_b")
        if fixed_b is None and corrects:
            # of premia_test's methods "ar" is a Wald test; several automatic lags leave no one bandwidth
            fixed_b = lags != "andrews" and kwargs.get("method", "ar") == "ar" and len(set(record.lags)) < 2
        if fixed_b:
            filled = _fixed_b_all(filled, lags, record.kept[0], record.factors)
        return filled

    return warns_of_risk_free(wrapper)


def _fixed_b_all(x: Any, lags: Any, nobs: int, factors: int) -> Any:
    """``fixed_b_test`` on every chi-square or normal ``TestResult`` in ``x``; the public functions with a
    ``fixed_b`` option refuse the statistics it does not apply to before they get here."""
    if isinstance(x, tuple):
        return _like(x, (_fixed_b_all(v, lags, nobs, factors) for v in x))
    if isinstance(x, TestResult) and x.distribution in ("chi2", "normal"):
        return fixed_b_test(x, lags, nobs, factors)
    if isinstance(x, Result) and hasattr(x, "test"):
        return replace(x, test=_fixed_b_all(x.test, lags, nobs, factors))  # type: ignore[type-var]
    return x


def _like(x: tuple[Any, ...], values: Iterable[Any]) -> tuple[Any, ...]:
    return BetaTests(values) if isinstance(x, BetaTests) else tuple(values)


def _fill(x: Any, periods: int, nobs: int, lags: int | str | None) -> Any:
    if isinstance(x, tuple):
        return _like(x, (_fill(v, periods, nobs, lags) for v in x))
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
