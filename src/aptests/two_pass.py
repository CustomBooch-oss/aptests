"""Two-pass cross-sectional regressions (Fama-MacBeth) with Shanken and misspecification-robust errors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ._common import (
    Array,
    check_lags,
    check_level,
    check_regressors,
    check_returns,
    column_names,
    paired,
    pandas_module,
)

__all__ = ["TwoPassResult", "fama_macbeth"]

SE_TYPES = ("fama_macbeth", "shanken", "robust", "misspecification_robust")


@dataclass(frozen=True)
class TwoPassResult:
    r"""Estimates of a two-pass cross-sectional regression \(E[R] = \gamma_0 + B\gamma_1\).

    ``names`` labels ``risk_premia``: ``"const"`` first when an intercept is fitted, then the factors'
    column names (``factor_0``, ... for unnamed input). ``asset_names`` labels the rows of ``betas``
    and ``pricing_errors``. ``cov`` maps each standard-error type to the \(P \times P\) covariance
    matrix of ``risk_premia``:

    - ``"fama_macbeth"``: time-series variance of the per-period estimates; ignores that \(B\) is
      estimated.
    - ``"shanken"``: Shanken (1992) errors-in-variables correction, for i.i.d. homoskedastic
      residuals and a correctly specified model.
    - ``"robust"``: influence-function variance accounting for the estimated betas (and the estimated
      GLS weight matrix), heteroskedasticity and, with ``lags``, autocorrelation; assumes the model
      is correctly specified.
    - ``"misspecification_robust"``: as ``"robust"`` plus the terms that remain when the model
      misprices the assets, following Kan, Robotti and Shanken (2013).
    """

    names: list[str]
    risk_premia: Array
    cov: dict[str, Array]
    betas: Array
    pricing_errors: Array
    rsquared: float
    weighting: str
    nobs: int
    asset_names: list[str]

    def std_errors(self, kind: str = "misspecification_robust") -> Array:
        """Standard errors of ``risk_premia`` for one of the covariance types in ``SE_TYPES``."""
        if kind not in self.cov:
            raise ValueError(f"unknown standard-error type {kind!r}; use one of {', '.join(SE_TYPES)}")
        return np.sqrt(np.diag(self.cov[kind]))

    def tstats(self, kind: str = "misspecification_robust") -> Array:
        """t-statistics ``risk_premia / std_errors(kind)`` for one of the covariance types in ``SE_TYPES``."""
        return self.risk_premia / self.std_errors(kind)

    def pvalues(self, kind: str = "misspecification_robust") -> Array:
        """Two-sided normal p-values for ``risk_premia`` using ``tstats(kind)``."""
        t = self.tstats(kind)
        return 2 * stats.norm.sf(np.abs(t))

    def conf_int(self, kind: str = "misspecification_robust", confidence_level: float = 0.95) -> Array:
        """Confidence intervals for ``risk_premia``.

        Returns an array of shape (P, 2) with lower and upper bounds
        ``risk_premia -/+ z * std_errors(kind)`` where
        ``z = stats.norm.ppf(0.5 + confidence_level / 2)``.
        """
        check_level(confidence_level)
        z = stats.norm.ppf(0.5 + confidence_level / 2)
        se = self.std_errors(kind)
        lower = self.risk_premia - z * se
        upper = self.risk_premia + z * se
        return np.column_stack((lower, upper))

    def to_frame(self) -> Any:
        """The estimates as a pandas DataFrame: ``risk_premia``, then ``std_errors_<kind>`` and
        ``tstats_<kind>`` for every standard-error type, one row per name in ``names``."""
        pd = pandas_module()
        data: dict[str, Array] = {"risk_premia": self.risk_premia}
        for kind in SE_TYPES:
            data[f"std_errors_{kind}"] = self.std_errors(kind)
            data[f"tstats_{kind}"] = self.tstats(kind)
        return pd.DataFrame(data, index=self.names)

    def summary(self) -> str:
        """A text table of the estimates and their t-statistics under each standard-error type."""
        width = max(len(n) for n in self.names) + 2
        lines = [
            f"Two-pass cross-sectional regression ({self.weighting.upper()} weights), "
            f"T = {self.nobs}, N = {len(self.asset_names)}, cross-sectional R^2 = {self.rsquared:.3f}",
            "t-statistics by standard-error type:",
            f"{'':{width}s}{'risk_premia':>12s}" + "".join(f"{k:>24s}" for k in SE_TYPES),
        ]
        for i, name in enumerate(self.names):
            ts = "".join(f"{self.tstats(k)[i]:24.2f}" for k in SE_TYPES)
            lines.append(f"{name:{width}s}{self.risk_premia[i]:12.4g}{ts}")
        return "\n".join(lines)


def _long_run(h: Array, lags: int) -> Array:
    """Newey-West long-run covariance of the mean-zero rows of ``h`` (``lags = 0``: plain)."""
    t = h.shape[0]
    s: Array = h.T @ h / t
    for lag in range(1, min(lags, t - 1) + 1):
        g = h[lag:].T @ h[:-lag] / t
        s += (1.0 - lag / (lags + 1.0)) * (g + g.T)
    return s


def fama_macbeth(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    weighting: Literal["ols", "gls"] = "ols",
    intercept: bool = True,
    lags: int = 0,
    dropna: bool = False,
) -> TwoPassResult:
    r"""Two-pass cross-sectional regression of mean returns on full-sample betas.

    First pass: time-series OLS betas \(\hat B\) of the \(N\) test assets on the \(K\) factors.
    Second pass:

    \[ \hat\gamma = (X' W X)^{-1} X' W \bar R, \]

    with \(X = [\mathbf 1, \hat B]\) (\(X = \hat B\) without an intercept) and \(W = I\) (``"ols"``) or
    \(W = \hat V_R^{-1}\) (``"gls"``, the inverse sample covariance of the returns). Running the
    cross-sectional regression every period and averaging, as Fama and MacBeth (1973) do, gives the
    same \(\hat\gamma\) because \(\hat B\) and \(W\) are fixed.

    All moments are sample moments that divide by \(T\). ``lags`` sets Newey-West lags for the two
    robust covariances. Without an intercept the returns should be excess returns.

    The misspecification-robust covariance is the variance of the influence function of
    \(\hat\gamma\) as a smooth function of sample moments (estimated betas, pricing errors and, for
    GLS, the estimated weight matrix), which is the asymptotic variance of Kan, Robotti and Shanken
    (2013) and remains valid when the model does not price the assets exactly.
    """
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k = f.shape
    n = r.shape[1]
    p = k + int(intercept)
    if weighting not in ("ols", "gls"):
        raise ValueError("weighting must be 'ols' or 'gls'")
    if n < p:
        raise ValueError(f"fama_macbeth needs at least as many test assets as parameters: N={n} < {p}")
    if t <= k + 1:
        raise ValueError(f"fama_macbeth needs T > K + 1; got T={t}, K={k}")
    check_lags(lags)
    check_regressors(f, "factors")
    if weighting == "gls":
        if t <= n:
            raise ValueError(f"GLS weights need T > N to invert the return covariance; got T={t}, N={n}")
        check_returns(r, "test_assets")

    mu_r, mu_f = r.mean(axis=0), f.mean(axis=0)
    rc, fc = r - mu_r, f - mu_f
    v_f = fc.T @ fc / t
    v_f_inv = np.linalg.inv(v_f)
    betas = (rc.T @ fc / t) @ v_f_inv  # (N, K)
    eps = rc - fc @ betas.T  # first-pass residuals
    sigma = eps.T @ eps / t

    x = np.hstack([np.ones((n, 1)), betas]) if intercept else betas
    w = np.linalg.inv(rc.T @ rc / t) if weighting == "gls" else np.eye(n)
    if np.linalg.matrix_rank(x) < p:
        raise ValueError(
            "the betas are collinear"
            + (" with the intercept" if intercept else "")
            + ", so the risk premia are not identified (see rank_test)"
        )
    xwx_inv = np.linalg.inv(x.T @ w @ x)
    a = xwx_inv @ x.T @ w  # (P, N), gamma = A mean(R)
    gamma = a @ mu_r
    e = mu_r - x @ gamma
    gamma1 = gamma[1:] if intercept else gamma

    # Fama-MacBeth: the per-period estimates are A R_t.
    g_t = rc @ a.T
    cov_fm = g_t.T @ g_t / t / t

    # Shanken (1992): (1 + c) A Sigma A' / T + V_f* / T with c = gamma_1' V_f^-1 gamma_1.
    c = float(gamma1 @ v_f_inv @ gamma1)
    vf_star = np.zeros((p, p))
    vf_star[p - k :, p - k :] = v_f
    cov_sh = ((1.0 + c) * a @ sigma @ a.T + vf_star) / t

    # Influence function of gamma. With w_t = gamma_1' V_f^-1 (f_t - mu_f) and u_t = e' W (R_t - mu_R):
    #   A (R_t - mu_R) - A eps_t w_t                       mean returns and estimated betas
    #   + (X'WX)^-1 [0; V_f^-1 (f_t - mu_f)] u_t           misspecification (dB' W e)
    #   - A (R_t - mu_R) u_t                               GLS only: estimated W
    w_t = fc @ (v_f_inv @ gamma1)
    h_robust = g_t - (eps @ a.T) * w_t[:, None]
    u_t = rc @ (w @ e)
    z = np.zeros((t, p))
    z[:, p - k :] = fc @ v_f_inv
    h_mis = h_robust + (z @ xwx_inv.T) * u_t[:, None]
    if weighting == "gls":
        h_mis = h_mis - g_t * u_t[:, None]
    cov_rob = _long_run(h_robust, lags) / t
    cov_mis = _long_run(h_mis, lags) / t

    # Cross-sectional R^2 (Kan, Robotti and Shanken 2013): 1 - e'We / e0'We0, e0 from a constant only
    # (from zero when there is no intercept).
    if intercept:
        ones = np.ones(n)
        e0 = mu_r - ones * float(ones @ w @ mu_r) / float(ones @ w @ ones)
    else:
        e0 = mu_r
    r2 = 1.0 - float(e @ w @ e) / float(e0 @ w @ e0)

    names = (["const"] if intercept else []) + column_names(factors, k, "factor")
    covs = {"fama_macbeth": cov_fm, "shanken": cov_sh, "robust": cov_rob, "misspecification_robust": cov_mis}
    return TwoPassResult(
        names, gamma, covs, betas, e, r2, weighting, t, column_names(test_assets, n, "asset")
    )
