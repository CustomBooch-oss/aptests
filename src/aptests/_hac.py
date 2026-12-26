"""Long-run covariances (Newey-West, Andrews) and the automatic choice of lags."""

from __future__ import annotations

import numpy as np
from scipy import linalg

from ._base import Array, Lags
from ._sample import record_lag


def _sizes(h: Array) -> Array:
    """The root mean square of each column of ``h``, or 1 for a column of zeros or rounding error."""
    return or_one(np.sqrt((h * h).mean(axis=0)))


def or_one(size: Array) -> Array:
    return np.where(size > 1e-12 * size.max(initial=0.0), size, 1.0)


def nw_bandwidth(h: Array) -> int:
    r"""Newey and West (1994) automatic lag for the Bartlett kernel, from the mean-zero rows of ``h``.

    With \(\hat\sigma_j\) the autocovariances of the sum of the columns, each divided by its root mean
    square so that their units do not matter, up to
    \(n = \lfloor 4 (T/100)^{2/9} \rfloor\), \(s_0 = \hat\sigma_0 + 2\sum_j \hat\sigma_j\),
    \(s_1 = 2\sum_j j\hat\sigma_j\) and the lag is \(\lfloor 1.1447\,|s_1/s_0|^{2/3}\,T^{1/3}\rfloor\),
    the bandwidth R's ``sandwich::bwNeweyWest`` computes without prewhitening.
    """
    t = h.shape[0]
    x = (h / _sizes(h)).sum(axis=1)
    return nw_lag(np.array([x[: t - j] @ x[j:] / t for j in range(nw_pilot(t) + 1)]), t)


def nw_pilot(t: int) -> int:
    """The highest autocovariance that ``nw_bandwidth`` uses."""
    return int(4 * (t / 100) ** (2 / 9))


def nw_lag(sig: Array, t: int) -> int:
    """The lag of ``nw_bandwidth`` from the autocovariances ``sig`` of the sum of the columns."""
    s0 = sig[0] + 2 * sig[1:].sum()
    if not s0 > 0:  # also NaN, when the means do not differ
        return 0
    s1 = 2 * float(np.arange(1, len(sig)) @ sig[1:])
    return record_lag(int(min(1.1447 * abs(s1 / s0) ** (2 / 3) * t ** (1 / 3), t - 1)))


def llsw_lags(t: int) -> int:
    r"""Lags for ``lags="llsw"``: the Newey-West truncation \(S = 1.3\sqrt T\) that Lazarus, Lewis, Stock
    and Watson (2018) recommend with fixed-b critical values; the weights are \(1 - j/S\), so lags
    \(S - 1\), rounded."""
    return record_lag(int(min(max(round(1.3 * np.sqrt(t)) - 1, 0), t - 1)))


def _andrews(h: Array) -> Array:
    r"""Andrews and Monahan (1992) long-run covariance of the mean-zero rows of ``h``: a VAR(1) fitted
    by OLS removes most of the autocorrelation (prewhitening), the quadratic-spectral kernel with the
    automatic bandwidth of Andrews (1991) is applied to its residuals, and the VAR is put back.

    The bandwidth is \(1.3221\,(\hat\alpha_2 n)^{1/5}\) with \(\hat\alpha_2\) from an AR(1) for each
    column, all with weight 1 after dividing each by its root mean square, so that their units do not
    matter. The result is that of R's ``sandwich::lrvar(x, type = "Andrews", adjust = FALSE)`` for
    columns so divided, which also leaves the VAR unrestricted.
    """
    if not np.isfinite(h).all():  # an undefined R-squared
        return np.full((h.shape[1],) * 2, np.nan)
    t, p = h.shape
    if t - 1 <= 2 * p:  # p to fit it and p residual degrees of freedom to estimate their covariance
        raise ValueError(
            f"lags='andrews' fits a VAR(1) to the {p} moments of this test and needs more than {2 * p + 1} "
            f"periods; got T={t}. Use fewer test assets, or lags='auto' or a number"
        )
    size = _sizes(h)
    h = h / size
    # Moments can be combinations of others (the pricing errors of sdf_gmm): what rounding leaves of these
    # directions, more on some machines than on others, is not fitted.
    var = np.linalg.lstsq(h[:-1], h[1:], rcond=1e-10)[0].T
    if np.abs(np.linalg.eigvals(var)).max() >= 1:
        raise ValueError(
            "lags='andrews': the VAR(1) fitted to the moments of this test is not stationary (persistent "
            "data, or many test assets for the number of periods); use lags='auto' or a number"
        )
    u = h[1:] - h[:-1] @ var.T
    x, y = u[:-1] - u[:-1].mean(axis=0), u[1:] - u[1:].mean(axis=0)
    sxx = (x * x).sum(axis=0)
    rho = np.divide((x * y).sum(axis=0), sxx, out=np.zeros(p), where=sxx > 0)
    s4 = ((y - rho * x) ** 2).sum(axis=0) ** 2
    scale = float((s4 / (1 - rho) ** 4).sum())
    weights = np.zeros(t - 1)
    weights[0] = 1.0
    if scale > 0:
        alpha = float((4 * rho**2 * s4 / (1 - rho) ** 8).sum()) / scale
        bandwidth = 1.3221 * (alpha * (t - 1)) ** 0.2
        z = 1.2 * np.pi * np.arange(1, t - 1) / max(bandwidth, 1e-8)
        weights[1:] = 3 / z**2 * (np.sin(z) / z - np.cos(z))
    s = u.T @ linalg.matmul_toeplitz(weights, u)
    d = np.linalg.inv(np.eye(p) - var)
    out: Array = d @ (s + s.T) @ d.T / (2 * t) * np.outer(size, size)
    return out


def long_run(h: Array, lags: Lags) -> Array:
    """Newey-West long-run covariance of the mean-zero rows of ``h`` (``lags = 0``: plain;
    ``"auto"``: the Newey-West 1994 lag of ``h``; ``"llsw"``: ``llsw_lags``; ``"andrews"``: ``_andrews``)."""
    t = h.shape[0]
    if lags == "andrews":
        return _andrews(h)
    if lags == "auto":
        lags = nw_bandwidth(h)
    if lags == "llsw":
        lags = llsw_lags(t)
    if lags >= t:
        raise ValueError(f"lags must be less than the number of periods; got lags={lags}, T={t}")
    s: Array = h.T @ h / t
    for lag in range(1, lags + 1):
        g = h[lag:].T @ h[:-lag] / t
        s += (1.0 - lag / (lags + 1.0)) * (g + g.T)
    return s


def shared_inflation(h: Array, w: Array, lags: int) -> tuple[Array, Array]:
    r"""How autocorrelation changes the variance of the sum of each column of ``h``, zero where ``w`` is, and
    the factor by which it lowers the degrees of freedom of a variance estimated from the column.

    A Newey-West sum of one short series is too noisy for the small p-values of many tests. So each column is
    an AR(``lags``), given by its partial autocorrelations, each shrunk towards its average over the columns
    as far as the spread between them is noise (variance (1 - x^2) / T). The variance ratio is
    \(1 + 2\sum_j \rho_j n_j / n\) with \(n_j\) the pairs of observations \(j\) apart, and the degrees of
    freedom fall by \(1 + 2\sum_j \rho_j^2 n_j / n\) (Bartlett).
    """
    t, own = len(h), w.sum(axis=0)
    h = h - h.sum(axis=0) / own * w
    c, pairs = (np.fft.irfft(np.abs(np.fft.rfft(x, 2 * t, axis=0)) ** 2, 2 * t, axis=0)[:t] for x in (h, w))
    pairs = np.round(pairs)
    raw = c[: lags + 1] / c[0] * own / np.maximum(pairs[: lags + 1], 1)
    known = np.maximum(np.minimum.accumulate(pairs[: lags + 1]), 1)
    ratio = np.ones(h.shape[1])
    for _ in range(3):  # taking out the mean lowered every autocovariance by its variance
        rho = _ar_autocorrelations(_shrunk_partials((raw + ratio / own) / (1 + ratio / own), known), t)
        ratio = 1 + 2 * (rho[1:] * pairs[1:]).sum(axis=0) / own
    return ratio, 1 + 2 * (rho[1:] ** 2 * pairs[1:]).sum(axis=0) / own


def _shrunk_partials(r: Array, known: Array) -> Array:
    """Partial autocorrelations from the autocorrelations ``r`` (lag 0 first), estimated from ``known`` pairs,
    shrunk towards their averages over the columns."""
    out, phi, left = np.empty((len(r) - 1, r.shape[1])), r[:0], 1.0
    for j in range(1, len(r)):
        x = np.clip((r[j] - (phi * r[1:j][::-1]).sum(axis=0)) / left, -0.95, 0.95)
        noise = (1 - x**2) / known[j]
        mean = np.average(x, weights=1 / noise)
        spread = max(0.0, np.average((x - mean) ** 2 - noise, weights=1 / noise))
        out[j - 1] = mean + spread / (spread + noise) * (x - mean)
        phi, left = np.vstack([phi - x * phi[::-1], x]), left * (1 - x**2)
    return out


def _ar_autocorrelations(partial: Array, t: int) -> Array:
    """Autocorrelations 0 to ``t - 1`` of autoregressions with these partial autocorrelations (Levinson)."""
    lags = len(partial)
    r, phi, left = np.ones((t, partial.shape[1])), partial[:0], 1.0
    for j in range(1, t):
        r[j] = (phi * r[max(0, j - lags) : j][::-1][: len(phi)]).sum(axis=0)
        if j <= lags:
            x = partial[j - 1]
            r[j] += x * left
            phi, left = np.vstack([phi - x * phi[::-1], x]), left * (1 - x**2)
    return r
