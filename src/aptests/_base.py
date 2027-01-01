"""Types, options and the optional import shared by every module."""

from __future__ import annotations

import importlib
import re
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def pandas_module(what: str = "to_frame") -> Any:
    try:
        return importlib.import_module("pandas")
    except ImportError as exc:
        raise ImportError(f"{what} needs pandas: pip install pandas") from exc


def visible(text: str) -> str:
    """``text`` with its control characters written out, such as ``\\x1b``, except tabs and line breaks: a
    terminal acts on them, and the name of a column can hold any."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", lambda m: f"\\x{ord(m.group()):02x}", text)


def check_flag(value: object, name: str) -> None:
    """Raise unless ``value`` is true or false: a string such as "no" would count as true."""
    if value is not None and not (isinstance(value, int | float | np.number | np.bool_) and value in (0, 1)):
        raise TypeError(f"{name} must be True or False, got {value!r}")


def check_rng(rng: Any) -> None:
    """Raise unless ``numpy.random.default_rng`` takes ``rng``; its own message does not name the option."""
    try:
        np.random.default_rng(rng)
    except (TypeError, ValueError) as err:
        raise type(err)(
            f"rng must be a non-negative integer, a numpy Generator or None, got {rng!r}"
        ) from err


Lags = int | Literal["auto", "andrews", "llsw"]


def check_lags(lags: Lags) -> None:
    if isinstance(lags, str) and lags in ("auto", "andrews", "llsw"):
        return
    if isinstance(lags, bool) or not isinstance(lags, int | np.integer):
        raise TypeError(f"lags must be an integer, 'auto', 'andrews' or 'llsw', got {lags!r}")
    if lags < 0:
        raise ValueError("lags must be non-negative")


def check_lags_below(lags: Lags, t: int) -> None:
    """Refuse an integer ``lags`` of ``t`` periods or more, before a function that reports errors as
    text runs the tests one by one."""
    if not isinstance(lags, str) and lags >= t:
        raise ValueError(f"lags must be less than the number of periods; got lags={lags}, T={t}")


def check_level(level: float, name: str = "confidence_level") -> None:
    if isinstance(level, bool) or not isinstance(level, int | float | np.number):
        raise TypeError(f"{name} must be a number between 0 and 1, got {type(level).__name__}")
    if not 0 < level < 1:
        raise ValueError(f"{name} must be between 0 and 1; got {level}")


def check_integer(value: object, name: str, low: int, high: int | None = None) -> int:
    """``value`` as an int, which must be a whole number from ``low`` to ``high``."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < low or (high is not None and value > high):
        limits = f"at least {low}" if high is None else f"between {low} and {high}"
        raise ValueError(f"{name} must be {limits}, got {value}")
    return int(value)
