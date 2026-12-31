"""Risk premia robust to omitted factors: the three-pass estimator of Giglio and Xiu (2021)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike

from ._base import Array, Lags, check_lags, pandas_module
from ._hac import long_run
from ._inputs import check_regressors, check_returns, column_names, paired, with_intercept
from ._regression import thin_svd
from ._results import Estimates
from ._sample import with_sample
from .two_pass import means_are_flat

__all__ = ["ThreePassResult", "giglio_xiu"]


@dataclass(frozen=True, eq=False)
class ThreePassResult(Estimates):
    r"""Risk premia of observable factors from the three-pass regression of Giglio and Xiu (2021).

    ``risk_premia`` are the zero-beta rate (``"const"``) and the premia of the observable
    factors, labelled by ``names``. ``cov["robust"]`` is their asymptotic covariance (Giglio and
    Xiu 2021, Theorem 4, with ``lags`` Newey-West lags); the covariance between the zero-beta rate
    and the premia is not estimated and is set to zero. ``n_components`` is the number of latent
    factors (principal components), ``pricing_errors`` the test assets' pricing errors and
    ``rsquared`` the cross-sectional R-squared on the latent loadings (NaN when the mean returns do
    not differ across assets).
    """

    names: list[str]
    risk_premia: Array
    cov: dict[str, Array]
    n_components: int
    pricing_errors: Array
    rsquared: float
    nobs: int
    asset_names: list[str]
    n_dropped: int = 0
    lags: int | str | None = None
    _default_kind: ClassVar[str] = "robust"
    _label: ClassVar[str] = "risk_premia"

    def _estimates(self) -> Array:
        return self.risk_premia

    def asset_frame(self) -> Any:
        """The pricing error of each test asset as a pandas DataFrame, one row per asset (needs pandas)."""
        return pandas_module().DataFrame({"pricing_errors": self.pricing_errors}, index=self.asset_names)

    def summary(self) -> str:
        """A text table of the estimates, standard errors, t-statistics and p-values."""
        return (
            f"Giglio-Xiu three-pass risk premia, {self.n_components} latent factors, "
            f"T = {self._periods()}, N = {len(self.asset_names)}, cross-sectional R^2 = {self.rsquared:.3f}\n"
            f"{self._table()}"
        )


@with_sample
def giglio_xiu(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    n_components: int | None = None,
    lags: Lags = 0,
    dropna: bool = False,
) -> ThreePassResult:
    r"""Three-pass risk premia of observable factors, robust to omitted factors (Giglio and Xiu 2021).

    A factor's premium from a two-pass regression is biased when the model omits factors that the
    test assets load on. Giglio and Xiu (2021) recover it from a large cross-section of test assets:

    1. the first ``n_components`` principal components \(\hat v_t\) of the demeaned test-asset
       returns, with loadings \(\hat\beta = T^{-1}\sum_t \bar r_t \hat v_t'\);
    2. a cross-sectional regression of the mean returns on \([1, \hat\beta]\), giving the zero-beta
       rate and the latent factors' premia \(\hat\gamma\);
    3. a time-series regression of the demeaned observable factors on \(\hat v_t\), with
       coefficients \(\hat\eta\); the observable factors' premia are \(\hat\eta\hat\gamma\).

    The observable factors need not be traded and may be measured with noise; only their
    projection on the latent factors is priced. ``n_components=None`` chooses the number of latent
    factors by Giglio and Xiu's criterion, the argmin over \(j \ge 1\) of
    \(\lambda_{j+1} + j\,\phi(N, T)\) over at most 20 components, with \(\lambda_j\) the eigenvalues of
    \(\bar R'\bar R / (NT)\) and \(\phi = \tfrac12 \mathrm{median}(\lambda)(\log N + \log T)
    (N^{-1/2} + T^{-1/2})\), the median over the 20 largest. The
    asymptotics need many test assets: use hundreds, such as several of Kenneth French's portfolio sets
    together. In short samples the zero-beta rate comes out somewhat too high and its test rejects too
    often: 7% of the time at the 5% level with 100 assets and T = 120.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 50)) + 0.02 * rng.standard_normal((240, 50))
    >>> print(apt.giglio_xiu(portfolios, factors[:, :1]))  # leaves out two of the three factors
    Giglio-Xiu three-pass risk premia, 3 latent factors, T = 240, N = 50, cross-sectional R^2 = 0.794
                  estimate   std_error   tstat    pvalue
    const       -0.0006646     0.00119   -0.56     0.576
    factor_0       0.00182    0.002647    0.69     0.492
    ```
    """
    check_lags(lags)
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k = f.shape
    n = r.shape[1]
    if n < 20 or t < 20:
        raise ValueError(f"giglio_xiu needs at least 20 test assets and 20 periods; got N={n}, T={t}")
    check_regressors(f, "factors", factors)
    check_returns(r, "test_assets", test_assets, joint=False)
    rc, fc = r - r.mean(axis=0), f - f.mean(axis=0)
    _, sing, vt = thin_svd(rc.T / np.sqrt(n * t))
    eig = sing**2
    distinct = int((sing > 1e-10 * sing[0]).sum())  # fewer when assets are copies or portfolios of others
    # with one component fewer than assets the zero-beta rate and the premia fit the mean returns exactly
    most = min(np.unique(r, axis=1).shape[1] - 2, t - 1) if distinct >= min(n, t - 1) else distinct - 2
    if most < 1:
        raise ValueError(f"giglio_xiu needs at least 3 test assets that are not combinations; got {distinct}")
    if n_components is None:
        jmax = min(20, len(eig))
        phi = 0.5 * np.median(eig[:jmax]) * (np.log(n) + np.log(t)) * (n**-0.5 + t**-0.5)
        p = min(int(np.argmin(eig[1:jmax] + np.arange(1, jmax) * phi)) + 1, most)
    else:
        if isinstance(n_components, bool) or not isinstance(n_components, int | np.integer):
            raise TypeError(f"n_components must be an integer, got {type(n_components).__name__}")
        if not 1 <= n_components <= most:
            raise ValueError(
                f"n_components must be between 1 and {most}: at most T - 1 and N - 2, "
                "counting only test assets that are not combinations of others"
            )
        p = int(n_components)
    v = np.sqrt(t) * vt[:p]  # (p, T), v v' / T = I
    beta = rc.T @ v.T / t  # (N, p)
    bbar, size = beta.mean(axis=0), np.sqrt((beta**2).sum(axis=0))
    demeaned = r.mean(axis=0) - r.mean()
    # The SVD of the demeaned loadings, as their normal equations lose the premia when loadings hardly differ.
    left, spread, right = thin_svd((beta - bbar) / size)
    if spread[-1] < 1e-10:
        raise ValueError(
            "the test assets have the same loadings on a latent factor, so its premium cannot be told from "
            "the zero-beta rate; add test assets with other loadings or use fewer n_components"
        )
    inverse = right.T / spread / size[:, None]  # times left.T, the pseudo-inverse of the demeaned loadings
    slopes = inverse @ (left.T @ demeaned)
    gamma = np.concatenate([[r.mean() - bbar @ slopes], slopes])
    alpha = demeaned - (beta - bbar) @ slopes
    eta = (v @ fc).T / t  # (K, p); v v' / T = I
    w = fc.T - eta @ v  # (K, T), residuals of the factors on the latent factors
    premia = eta @ gamma[1:]
    explained = float(((left.T @ demeaned) ** 2).sum())
    rsq = np.nan if means_are_flat(demeaned, r) else explained / float(demeaned @ demeaned)

    # Theorem 4: the time-series part is the long-run variance of w_t v_t' Sigma_v^-1 gamma + eta v_t;
    # the cross-sectional part comes from the dispersion of the pricing errors.
    s2 = float(np.var(alpha, ddof=1))
    h = (w * (v.T @ gamma[1:])).T + v.T @ eta.T
    cs = n * inverse @ inverse.T
    cov = np.zeros((k + 1, k + 1))
    cov[0, 0] = s2 / n * (1.0 + float(bbar @ cs @ bbar))
    cov[1:, 1:] = long_run(h, lags) / t + s2 * eta @ cs @ eta.T / n
    return ThreePassResult(
        with_intercept(column_names(factors, k, "factor")),
        np.concatenate([[gamma[0]], premia]),
        {"robust": cov},
        p,
        alpha,
        rsq,
        t,
        column_names(test_assets, n, "asset"),
    )
