"""Hansen-Jagannathan distance of a linear stochastic discount factor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import integrate

from . import _bootstrap
from ._common import (
    Array,
    Estimates,
    Lags,
    TestResult,
    as_matrix,
    check_lags,
    check_regressors,
    column_names,
    paired,
)
from .two_pass import _long_run

__all__ = ["HJResult", "hj_distance", "weighted_chi2_sf"]


def weighted_chi2_sf(x: float, weights: ArrayLike) -> float:
    r"""Survival function of a weighted sum of independent \(\chi^2_1\) variables (Imhof 1961).

    Returns \(P\left(\sum_i w_i Z_i^2 > x\right)\) for independent standard normal \(Z_i\) and
    weights \(w_i \ge 0\).
    """
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be a non-empty array of non-negative numbers")
    if not np.isfinite(x):
        raise ValueError("x must be a finite number")
    w = w[w > 0.0]
    if w.size == 0:
        return float(x < 0.0)
    if x <= 0.0:
        return 1.0

    # sin(theta(u)) with theta = a(u) - x u / 2 and a(u) = sum(arctan(w u)) / 2, which is smooth.
    def a(u: float) -> float:
        return 0.5 * float(np.arctan(w * u).sum())

    def rho_u(u: float) -> float:
        return u * float(np.prod((1.0 + (w * u) ** 2) ** 0.25))

    def full(u: float) -> float:
        if u == 0.0:
            return 0.5 * (float(w.sum()) - x)
        return float(np.sin(a(u) - 0.5 * x * u)) / rho_u(u)

    # Head by plain quadrature over a few oscillations; the tail is a Fourier integral
    # (QUADPACK QAWF) of the smooth factors sin(a)/(u rho) and cos(a)/(u rho).
    split = 8.0 * np.pi / x
    head = integrate.quad(full, 0.0, split, limit=500, epsabs=1e-13, epsrel=1e-11)[0]
    tail_cos = integrate.quad(lambda u: np.sin(a(u)) / rho_u(u), split, np.inf, weight="cos", wvar=0.5 * x)[0]
    tail_sin = integrate.quad(lambda u: np.cos(a(u)) / rho_u(u), split, np.inf, weight="sin", wvar=0.5 * x)[0]
    value = head + tail_cos - tail_sin
    return float(min(1.0, max(0.0, 0.5 + value / np.pi)))


@dataclass(frozen=True)
class HJResult(Estimates):
    r"""Hansen-Jagannathan distance \(\delta\) of \(m_t = \lambda'[1, f_t']'\) and its specification test.

    ``cov`` maps ``"robust"`` (heteroskedasticity- and, with ``lags``, autocorrelation-robust,
    for a correctly specified SDF) and ``"misspecification_robust"`` (also valid when
    \(\delta > 0\), Kan and Robotti 2009; Gospodinov, Kan and Robotti 2014) to the covariance of
    ``params``; ``std_errors(kind)``, ``tstats``, ``pvalues`` and ``conf_int`` use it.

    ``weights`` are the eigenvalues \(\xi_i\) in the Jagannathan-Wang limit
    \(T\hat\delta^2 \to \sum_i \xi_i \chi^2_{1,i}\).
    """

    distance: float
    params: Array
    test: TestResult
    weights: Array
    nobs: int
    names: list[str]
    cov: dict[str, Array]

    def _estimates(self) -> Array:
        return self.params

    def summary(self) -> str:
        """A text summary: the distance, the SDF coefficients and the specification test."""
        se = self.std_errors()
        coefs = "  ".join(
            f"{n} = {v:.4g} (se {s:.3g})" for n, v, s in zip(self.names, self.params, se, strict=True)
        )
        return (
            f"Hansen-Jagannathan distance = {self.distance:.4f} (T = {self.nobs})\n"
            f"SDF coefficients: {coefs}\n{self.test}"
        )


def hj_distance(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    prices: ArrayLike | None = None,
    lags: Lags = 0,
    dropna: bool = False,
    bootstrap: int = 0,
    rng: int | np.random.Generator | None = None,
) -> HJResult:
    r"""Hansen and Jagannathan (1997) distance of the linear SDF \(m_t = \lambda_0 + \lambda_1' f_t\).

    \[ \delta^2 = \min_\lambda\, g(\lambda)' G^{-1} g(\lambda), \qquad g(\lambda) = E[R_t m_t] - q,
    \qquad G = E[R_t R_t'], \]

    where \(G\) is the second-moment matrix of the returns and \(q\) are the prices (1 for gross
    returns, the default). \(\delta\) is the largest pricing error the SDF makes on any portfolio of
    the assets with unit second moment, so models with different factors can be compared on the same
    assets.

    The test of \(\delta = 0\) uses the Jagannathan and Wang (1996) limit: \(T\hat\delta^2\) is a
    weighted sum of \(N - K - 1\) independent \(\chi^2_1\) variables, with weights the non-zero
    eigenvalues of

    \[ S^{1/2} G^{-1/2} \left(I - G^{-1/2} D (D' G^{-1} D)^{-1} D' G^{-1/2}\right) G^{-1/2} S^{1/2}, \]

    where \(D = E[R_t Y_t']\) with \(Y_t = [1, f_t']'\), and \(S\) is the covariance of
    \(R_t m_t - q\) (Newey-West with ``lags``). The p-value comes from Imhof's (1961) inversion.

    The test over-rejects somewhat in small samples. ``bootstrap`` replaces its p-value with one
    from ``bootstrap`` resamples of the periods (in circular blocks of ``lags + 1``), with the
    pricing errors recentred at their sample values so that the null holds in the resamples
    (Hall and Horowitz 1996).
    """
    check_lags(lags)
    _bootstrap.check_draws(bootstrap)
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k = f.shape
    n = r.shape[1]
    if n <= k + 1:
        raise ValueError(f"hj_distance needs N > K + 1 test assets; got N={n}, K={k}")
    q = np.ones(n) if prices is None else as_matrix(prices, "prices").ravel()
    if q.shape != (n,):
        raise ValueError(f"prices must have one entry per asset ({n})")
    if not np.any(q):
        raise ValueError(
            "prices are all zero, so the SDF m = 0 prices the assets trivially; use gross returns, prices 1"
        )
    check_regressors(f, "factors")
    y = np.hstack([np.ones((t, 1)), f])
    d = r.T @ y / t
    g = r.T @ r / t
    evals, evecs = np.linalg.eigh(g)
    if evals[0] <= 1e-12 * evals[-1]:
        raise ValueError(
            "the second-moment matrix of test_assets is singular: a column is a combination of the "
            "others, or N >= T"
        )
    g_inv = np.linalg.inv(g)
    dgd_inv = np.linalg.inv(d.T @ g_inv @ d)
    lam = dgd_inv @ d.T @ g_inv @ q
    err = d @ lam - q
    delta2 = max(float(err @ g_inv @ err), 0.0)

    m = y @ lam
    e_t = r * m[:, None] - q
    s = _long_run(e_t - e_t.mean(axis=0), lags)
    g_isqrt = evecs @ np.diag(evals**-0.5) @ evecs.T
    proj = np.eye(n) - g_isqrt @ d @ dgd_inv @ d.T @ g_isqrt
    s_vals, s_vecs = np.linalg.eigh(s)
    s_sqrt = s_vecs @ np.diag(np.sqrt(np.clip(s_vals, 0.0, None))) @ s_vecs.T
    mat = s_sqrt @ g_isqrt @ proj @ g_isqrt @ s_sqrt
    weights = np.clip(np.sort(np.linalg.eigvalsh(0.5 * (mat + mat.T)))[::-1][: n - k - 1], 0.0, None)

    stat = t * delta2
    df: tuple[float, ...]
    if bootstrap:
        target = d @ lam  # recentring: the resampled pricing errors are measured from q + err
        draws = np.empty(bootstrap)
        for i, ix in enumerate(_bootstrap.block_indices(t, bootstrap, lags, np.random.default_rng(rng))):
            rb, yb = r[ix], y[ix]
            db = rb.T @ yb / t
            a = db.T @ np.linalg.inv(rb.T @ rb / t)
            eb = db @ np.linalg.solve(a @ db, a @ target) - target
            draws[i] = t * eb @ np.linalg.solve(rb.T @ rb / t, eb)
        pval, dist, df = _bootstrap.pvalue(stat, draws), _bootstrap.label("block", bootstrap), ()
    else:
        pval, dist, df = weighted_chi2_sf(stat, weights), "weighted chi2", (n - k - 1,)
    # Influence functions of lambda (first-order condition D'G^-1(D lambda - q) = 0, perturbing D
    # and G). Correctly specified: -H D'G^-1 (e_t - e). Misspecified: adds the terms in xi = G^-1 e.
    xi = g_inv @ err
    psi_rob = -(e_t - err) @ g_inv @ d @ dgd_inv
    psi_mis = (r @ (dgd_inv @ d.T @ g_inv).T) * m[:, None] + (y @ dgd_inv - r @ g_inv @ d @ dgd_inv) * (
        r @ xi
    )[:, None]
    cov = {
        "robust": _long_run(psi_rob - psi_rob.mean(axis=0), lags) / t,
        "misspecification_robust": _long_run(psi_mis - psi_mis.mean(axis=0), lags) / t,
    }
    test = TestResult("Jagannathan-Wang HJ", stat, pval, dist, df, "delta = 0")
    return HJResult(
        float(np.sqrt(delta2)), lam, test, weights, t, ["const", *column_names(factors, k, "factor")], cov
    )
