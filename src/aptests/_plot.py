"""Black-and-white diagnostic figures for results (needs matplotlib: pip install aptests[plot])."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from ._base import Array

# Journal style: serif text (on new figures), marks in the text's colour (black, or white in a dark
# style), no top or right spines, no title (captions belong to the paper).
STYLE = {"font.family": "serif", "axes.spines.top": False, "axes.spines.right": False}


def _pyplot() -> Any:
    try:
        return importlib.import_module("matplotlib.pyplot")
    except ImportError as exc:
        raise ImportError("plot needs matplotlib: pip install aptests[plot]") from exc


def fitted_vs_realised(fitted: Array, realised: Array, ax: Any) -> Any:
    """Realised against fitted mean returns, with the 45-degree line."""
    plt = _pyplot()
    with plt.rc_context(STYLE):
        if ax is None:
            ax = plt.figure(figsize=(4.5, 4.5), layout="constrained").add_subplot()
        ink = plt.rcParams["text.color"]
        lo, hi = min(fitted.min(), realised.min()), max(fitted.max(), realised.max())
        pad = 0.05 * (hi - lo or 1.0)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=ink, linestyle="--", linewidth=0.8)
        ax.scatter(fitted, realised, facecolors="none", edgecolors=ink, s=24)
        ax.set_xlabel("Fitted mean return")
        ax.set_ylabel("Realised mean return")
        ax.spines[["top", "right"]].set_visible(False)
    return ax


def dots(values: Array, names: list[str], xlabel: str, ax: Any, half_width: Array | None = None) -> Any:
    """One row per name: the value, with an interval of +/- ``half_width``, and a line at zero."""
    plt = _pyplot()
    with plt.rc_context(STYLE):
        if ax is None:
            wide = min(0.08 * max(0, max(map(len, names)) - 25), 6.0)  # room for long names
            size = (4.5 + wide, 1.0 + 0.22 * len(values))
            ax = plt.figure(figsize=size, layout="constrained").add_subplot()
        ink = plt.rcParams["text.color"]
        y = np.arange(len(values))[::-1]
        ax.axvline(0.0, color=ink, linewidth=0.8)
        if half_width is not None:
            ax.errorbar(values, y, xerr=half_width, fmt="none", ecolor=ink, elinewidth=0.8, capsize=2)
        ax.plot(values, y, "o", color=ink, markersize=4)
        ax.set_yticks(y, names)
        ax.set_xlabel(xlabel)
        ax.spines[["top", "right"]].set_visible(False)
    return ax
