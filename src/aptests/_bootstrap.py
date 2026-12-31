"""Shared pieces of the bootstrap p-values."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np

from ._base import Array, Lags
from ._hac import llsw_lags
from ._sample import record_lag


def default_draws(bootstrap: int | None, lags: Lags) -> int:
    """The draws of a test that takes its p-value from the bootstrap unless told otherwise: 999 for ``None``,
    but none with ``lags="andrews"``, which has no number of lags for the length of the blocks."""
    if bootstrap is None:
        return 0 if lags == "andrews" else 999
    check_draws(bootstrap)
    return bootstrap


def check_draws(bootstrap: int, bootstrap_test: str = "") -> None:
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, int | np.integer):
        raise TypeError(f"bootstrap must be an integer number of draws, got {type(bootstrap).__name__}")
    if bootstrap < 0:
        raise ValueError("bootstrap must be a non-negative number of draws")
    if 0 < bootstrap < 99:
        none = "" if bootstrap_test else ", or 0 for none"
        raise ValueError(
            f"bootstrap needs at least 99 draws{none}; got {bootstrap}. With fewer, a test at the 1% level "
            "can never reject (Davidson and MacKinnon 2000) and bootstrap intervals are too "
            "short; 999 is a common choice"
        )
    if bootstrap > 1_000_000:
        raise ValueError("bootstrap is the number of draws, at most 1,000,000; 999 is a common choice")
    if bootstrap_test and bootstrap == 0:
        raise ValueError(f"{bootstrap_test} is a bootstrap test and needs at least 99 draws; 999 is common")


def block_lags(x: Array) -> int:
    r"""Lags (block length less one) for a circular block bootstrap of the columns of ``x``, by Politis and
    White (2004) with the correction of Patton, Politis and White (2009): the largest over the columns.

    As in R's ``np::b.star`` (Patton's own code truncates the sample for each lag and does not round):
    \(\hat m\) is the first lag that starts
    \(K_T = \max(5, \lceil\log_{10} T\rceil)\) autocorrelations in a row below
    \(1.96\sqrt{\log_{10} T / T}\), looking up to \(\lceil\sqrt T\rceil + K_T\) lags (else the last
    significant lag, else 1); with \(M = 2\hat m\) at most that many lags, the flat-top weights
    \(\lambda\) and the autocovariances \(R_k\), \(G = \sum_{|k| \le M} \lambda(k/M)|k|R_k\),
    \(D = \tfrac43 \big(\sum_{|k| \le M} \lambda(k/M) R_k\big)^2\), and the block length is
    \((2G^2/D)^{1/3} T^{1/3}\), at most \(\lceil\min(3\sqrt T, T/3)\rceil\), rounded, and at least 1.
    """
    t = x.shape[0]
    kn = max(5, int(np.ceil(np.log10(t))))
    m_max = min(int(np.ceil(np.sqrt(t))) + kn, t - 1)
    b_max = np.ceil(min(3 * np.sqrt(t), t / 3))
    bound = 1.959964 * np.sqrt(np.log10(t) / t)
    out = 1
    for col in np.atleast_2d(x.T):
        c = col - col.mean()
        acov = np.array([c[: t - k] @ c[k:] / t for k in range(m_max + 1)])
        if acov[0] <= 0:
            continue
        rho = np.abs(acov[1:] / acov[0])  # lag k at index k - 1
        big = rho > bound
        runs = np.convolve(rho < bound, np.ones(kn, dtype=int), "valid") == kn  # lags j .. j + kn - 1 small
        if runs.any():
            m = int(np.argmax(runs)) + 1
        else:  # the last significant lag, if any
            m = int(np.flatnonzero(big)[-1]) + 1 if big.any() else 1
        big_m = min(2 * m, m_max)
        k = np.arange(1, big_m + 1)
        lam = np.clip(2 * (1 - k / big_m), 0, 1)
        g = 2 * float(lam * k @ acov[1 : big_m + 1])
        d = 4 / 3 * (acov[0] + 2 * float(lam @ acov[1 : big_m + 1])) ** 2
        if g:
            length = (2 * g * g / d) ** (1 / 3) * t ** (1 / 3) if d > 0 else b_max
            out = max(out, int(np.round(min(length, b_max))))
    return out - 1


def auto_lags(lags: Lags, bootstrap: int, x: Array) -> Lags:
    """With ``bootstrap`` and ``lags="auto"``, the Politis-White lags of the series ``x`` that the bootstrap
    resamples (``block_lags``), noted for the result's ``lags``; with "llsw" that number; otherwise ``lags``
    unchanged."""
    if bootstrap and lags == "llsw":
        return llsw_lags(len(x))
    return record_lag(block_lags(x)) if bootstrap and lags == "auto" else lags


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


def sign_weights(t: int, draws: int, lags: Lags, rng: np.random.Generator) -> np.ndarray:
    """Rademacher signs for a wild bootstrap, one per block of ``lags + 1`` periods (``draws x t``).

    The same sign multiplies every asset in a period, which keeps the cross-sectional dependence
    of the residuals; blocks keep their autocorrelation up to ``lags``. One byte a sign: as floats, those of
    999 draws of 15,000 days would take 120 MB.
    """
    block = _block(t, lags)
    n_blocks = -(-t // block)
    signs = np.empty((draws, n_blocks), dtype=np.int8)
    size = max(1, 1_000_000 // n_blocks)  # drawn in parts, which gives the same numbers in less memory
    for i in range(0, draws, size):
        signs[i : i + size] = 2 * rng.integers(0, 2, (min(size, draws - i), n_blocks)) - 1
    return np.repeat(signs, block, axis=1)[:, :t] if lags else signs


class Resamples:
    """The resamples of a circular block bootstrap with blocks of ``lags + 1`` periods (i.i.d. for 0).

    They are drawn while they are used, since the periods of 999 resamples of 15,000 days would take 120 MB;
    every pass gives the same ones. A pass raises if a resample holds fewer than ``need`` different periods:
    the matrix the caller inverts is then singular, and its inverse rounding error.
    """

    def __init__(self, t: int, draws: int, lags: Lags, rng: np.random.Generator, need: int) -> None:
        self.t, self.block, self.draws, self.rng, self.need = t, _block(t, lags), draws, rng, need

    def __len__(self) -> int:
        return self.draws

    def _starts(self, size: int) -> Iterator[np.ndarray]:
        """The first period of every block (resamples x blocks), for ``size`` resamples at a time."""
        rng, self.rng = self.rng, copy.deepcopy(self.rng)  # the copy repeats these draws in the next pass
        for i in range(0, self.draws, size):
            starts = rng.integers(0, self.t, (min(size, self.draws - i), -(-self.t // self.block)))
            # the first few blocks nearly always hold enough different periods
            few = np.sort(starts[:, : 4 * self.need], axis=1)
            if (1 + np.count_nonzero(np.diff(few, axis=1), axis=1)).min() < self.need:
                fewest = min(len(np.unique(self._periods(start))) for start in starts)
                if fewest < self.need:
                    raise ValueError(
                        f"too few periods for the bootstrap: a resample of the {self.t} periods holds only "
                        f"{fewest} different ones, and at least {self.need} are needed; use more periods "
                        "or, where the function allows it, bootstrap=0 for none"
                    )
            yield starts

    def _periods(self, start: np.ndarray) -> np.ndarray:
        return ((start[:, None] + np.arange(self.block)) % self.t).ravel()[: self.t]

    def __iter__(self) -> Iterator[np.ndarray]:
        """The period indices of one resample after the other."""
        for starts in self._starts(max(1, 125_000 // self.t)):
            yield from map(self._periods, starts)

    def counts(self, size: int = 0) -> Iterator[Array]:
        """How often each period is in each resample (draws x T), for ``size`` resamples at a time (by default
        as many as fit in 8 MB). Every part is written into the same array: use it before the next."""
        t, block = self.t, self.block
        size, room = size or max(1, 1_000_000 // t), np.empty((0, t))
        cut = np.arange((t - 1) % block + 1, block)  # the periods of the last block that are left out
        for starts in self._starts(size):
            if len(room) < len(starts):
                room = np.empty((len(starts), t))
            out = room[: len(starts)]
            for count, start in zip(out, starts, strict=True):
                count[:] = np.bincount(start, minlength=t)
                if block > 1:  # a period is in the blocks that begin at it or up to block - 1 periods before
                    total = np.cumsum(np.concatenate([[0], count[1 - block :], count]))
                    count[:] = total[block:] - total[:-block]
                    count[(start[-1] + cut) % t] -= 1
            yield out

    def means(self, x: Array) -> Array:
        """The mean of each column of ``x`` in each resample."""
        return np.concatenate([c @ x for c in self.counts(max(1, 60_000 // self.t))]) / self.t


DEGENERATE = (
    "a bootstrap resample of the periods left the data degenerate (collinear factors or a singular "
    "matrix: is a factor or test asset non-zero in only a few periods?); use more periods, or, "
    "where the function allows it, bootstrap=0 for none"
)


def _each(estimate: Callable[[Any], Any], parts: Iterable[Any]) -> list[Any]:
    """``estimate`` of every part. A resample that leaves the data degenerate raises one ValueError rather
    than the estimator's own error, which would blame data that pass without the bootstrap."""
    out = []
    for part in parts:
        try:
            out.append(estimate(part))
        except (np.linalg.LinAlgError, ValueError) as err:
            raise ValueError(DEGENERATE) from err
    return out


def resample(rows: Resamples, estimate: Callable[[np.ndarray], Any]) -> Array:
    """``estimate(ix)`` for each resample of the periods in ``rows``, as an array."""
    return np.array(_each(estimate, rows))


def reweight(rows: Resamples, estimate: Callable[[Array], Array]) -> Array:
    """``resample`` for an estimate that needs only averages over the periods: ``estimate(w)`` gives one row
    for each row of ``w``, the share of every period in a resample."""
    return np.concatenate(_each(lambda c: estimate(np.divide(c, rows.t, out=c)), rows.counts()))


def pvalue(stat: float, draws: Array) -> float:
    """Share of bootstrap statistics at least as large as ``stat``, counting ``stat`` itself. In a short
    sample a draw can equal ``stat``, also when that is 0, which rounding must not decide."""
    size = max(abs(stat), float(np.median(np.abs(draws))))
    return float((1 + np.sum(draws >= stat - 1e-12 * size)) / (len(draws) + 1))


def label(kind: str, draws: int) -> str:
    return f"{kind} bootstrap, {draws} draws"
