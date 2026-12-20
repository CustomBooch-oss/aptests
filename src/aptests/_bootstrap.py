"""Shared pieces of the bootstrap p-values."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ._common import Array, Lags


def check_draws(bootstrap: int) -> None:
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, int | np.integer):
        raise TypeError(f"bootstrap must be an integer number of draws, got {type(bootstrap).__name__}")
    if bootstrap < 0:
        raise ValueError("bootstrap must be a non-negative number of draws")
    if 0 < bootstrap < 99:
        raise ValueError(
            f"bootstrap needs at least 99 draws, or 0 for none; got {bootstrap}. With fewer, a test at "
            "the 1% level can never reject (Davidson and MacKinnon 2000) and bootstrap "
            "intervals are too short; 999 is a common choice"
        )
    if bootstrap > 1_000_000:
        raise ValueError("bootstrap is the number of draws, at most 1,000,000; 999 is a common choice")


def _block(t: int, lags: Lags) -> int:
    """The block length ``lags + 1``. One block of all the periods would give the same resample each
    time, and so a standard error of zero."""
    if not isinstance(lags, int | np.integer):
        raise ValueError(f"the bootstrap needs an integer number of lags (its block length), not {lags!r}")
    if lags and 2 * (lags + 1) > t:
        raise ValueError(
            f"the bootstrap resamples blocks of lags + 1 periods and needs at least two; "
            f"got lags={lags}, T={t}"
        )
    return int(lags) + 1


def sign_weights(t: int, draws: int, lags: Lags, rng: np.random.Generator) -> Array:
    """Rademacher signs for a wild bootstrap, one per block of ``lags + 1`` periods (``draws x t``).

    The same sign multiplies every asset in a period, which keeps the cross-sectional dependence
    of the residuals; blocks keep their autocorrelation up to ``lags``.
    """
    block = _block(t, lags)
    n_blocks = -(-t // block)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(draws, n_blocks))
    out: Array = np.repeat(signs, block, axis=1)[:, :t]
    return out


def block_indices(t: int, draws: int, lags: Lags, rng: np.random.Generator, need: int) -> np.ndarray:
    """Period indices for a circular block bootstrap with blocks of ``lags + 1`` (i.i.d. for 0).

    Raises if a resample holds fewer than ``need`` different periods: the matrix the caller inverts is
    then singular, and its inverse rounding error.
    """
    block = _block(t, lags)
    n_blocks = -(-t // block)
    starts = rng.integers(0, t, size=(draws, n_blocks))
    out: np.ndarray = ((starts[:, :, None] + np.arange(block)) % t).reshape(draws, -1)[:, :t]
    fewest = min((len(np.unique(ix)) for ix in out), default=t)
    if fewest < need:
        raise ValueError(
            f"too few periods for the bootstrap: a resample of the {t} periods holds only {fewest} different "
            f"ones, and at least {need} are needed; use more periods or leave out the bootstrap"
        )
    return out


def resample(rows: np.ndarray, estimate: Callable[[np.ndarray], Any]) -> Array:
    """``estimate(ix)`` for each resample of the periods in ``rows``, as an array. A resample that leaves
    the data degenerate raises one ValueError rather than the estimator's own error, which would
    blame data that pass without the bootstrap."""
    try:
        return np.array([estimate(ix) for ix in rows])
    except (np.linalg.LinAlgError, ValueError) as err:
        raise ValueError(
            "a bootstrap resample of the periods left the data degenerate (collinear factors or a singular "
            "matrix: is a factor or test asset non-zero in only a few periods?); use more periods or leave "
            "out the bootstrap"
        ) from err


def pvalue(stat: float, draws: Array) -> float:
    """Share of bootstrap statistics at least as large as ``stat``, counting ``stat`` itself."""
    return float((1 + np.sum(draws >= stat)) / (len(draws) + 1))


def label(kind: str, draws: int) -> str:
    return f"{kind} bootstrap, {draws} draws"
