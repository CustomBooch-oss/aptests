"""Bayesian test of zero alphas (Barillas and Shanken 2018, Proposition 1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit

from ._common import Result, check_assets, check_regressors, paired, with_sample

__all__ = ["BayesAlphaResult", "bayes_alpha_test"]


@dataclass(frozen=True)
class BayesAlphaResult(Result):
    r"""Bayes factor and posterior probability for \(\alpha = 0\) (or \(\alpha\) small, with ``k0 > 0``).

    ``bayes_factor`` is \(\mathrm{ML}(\text{null}) / \mathrm{ML}(\text{alternative})\): above 1 the data
    favour the null. ``posterior_null`` is the posterior probability of the null given ``prior_null``.
    """

    bayes_factor: float
    posterior_null: float
    k: float
    k0: float
    max_sharpe: float
    factor_sharpe: float
    wald: float
    nobs: int
    n_dropped: int = 0

    def summary(self) -> str:
        """A text summary of the Bayes factor, the posterior probability and the prior."""
        return (
            f"Barillas-Shanken Bayesian alpha test (T = {self._periods()})\n"
            f"Bayes factor (null / alternative) = {self.bayes_factor:.4g}, "
            f"posterior probability of the null = {self.posterior_null:.3f}\n"
            f"prior: k = {self.k:.4g} (k0 = {self.k0:.4g}), factor Sharpe ratio = {self.factor_sharpe:.3f}, "
            f"prior maximum Sharpe ratio = {self.max_sharpe:.3f}"
        )


def _log_ml(wald: float, t: int, k_factors: int, n: int, a: float, k: float) -> float:
    """Log marginal likelihood, up to a constant shared by all values of ``k``.

    With diffuse priors on the betas and the residual covariance and ``alpha | Sigma ~ N(0, k Sigma)``,
    integrating out the betas, ``alpha`` and ``Sigma`` gives
    ``(a / (a + k))^(N/2) (1 + (W/T) a / (a + k))^(-(T-K)/2)`` times terms that do not depend on ``k``,
    where ``a = (1 + Sh^2(F)) / T`` is the variance multiplier of the intercept estimate.
    """
    ratio = a / (a + k)
    return float(0.5 * n * np.log(ratio) - 0.5 * (t - k_factors) * np.log1p(wald / t * ratio))


@with_sample
def bayes_alpha_test(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    sharpe_multiple: float = 1.25,
    k: float | None = None,
    k0: float = 0.0,
    prior_null: float = 0.5,
    dropna: bool = False,
) -> BayesAlphaResult:
    r"""Barillas and Shanken (2018) Bayesian test that the factors price the test assets.

    Priors: Jeffreys \(p(B, \Sigma) \propto |\Sigma|^{-(N+1)/2}\) for the betas and residual
    covariance, and \(\alpha \mid \Sigma \sim N(0, k\Sigma)\) under the alternative
    (\(N(0, k_0\Sigma)\) under the null; \(k_0 = 0\) is the exact null). The Bayes factor depends on the
    data only through the GRS Wald statistic

    \[ W = \frac{T\, \hat\alpha' \hat\Sigma^{-1} \hat\alpha}{1 + Sh^2(F)} \]

    (MLE \(\hat\Sigma\)) and the factors' maximum squared Sharpe ratio \(Sh^2(F)\).

    ``k`` is the prior expected increase in the maximum squared Sharpe ratio per test asset. Unless
    given, it comes from a prior maximum Sharpe ratio \(Sh_{\max} = m \cdot Sh(F)\), with \(m\) =
    ``sharpe_multiple``, as

    \[ k = \frac{Sh_{\max}^2 - Sh^2(F)}{N} \]

    (their eq. 1.7).

    To compare nested models, as in their CAPM versus FF3 example, pass the extra factors as
    ``test_assets`` and the smaller model's factors as ``factors``: the test assets themselves cancel out of
    such a comparison.

    The model probabilities over many non-nested models in their Section 3 are not offered: Chib,
    Zeng and Zhao (2020) show that those comparisons are not well defined under these priors.
    """
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, kf = f.shape
    n = r.shape[1]
    if t - n - kf < 1:
        raise ValueError(f"bayes_alpha_test needs T - N - K >= 1; got T={t}, K={kf}, N={n}")
    if not 0.0 < prior_null < 1.0:
        raise ValueError("prior_null must lie strictly between 0 and 1")
    if any(x is not None and not np.isfinite(x) for x in (sharpe_multiple, k, k0)):
        raise ValueError("sharpe_multiple, k and k0 must be finite")
    if not k0 >= 0.0:
        raise ValueError("k0 must be non-negative")
    check_regressors(f, "factors", factors)
    check_assets(f, r, "test_assets", "factors", test_assets)

    mu = f.mean(axis=0)
    fc = f - mu
    sh2 = float(mu @ np.linalg.solve(fc.T @ fc / t, mu))
    x = np.hstack([np.ones((t, 1)), f])
    coef, *_ = np.linalg.lstsq(x, r, rcond=None)
    e = r - x @ coef
    alpha = coef[0]
    wald = t * float(alpha @ np.linalg.solve(e.T @ e / t, alpha)) / (1.0 + sh2)

    if k is None:
        if not sharpe_multiple > 1.0:
            raise ValueError("sharpe_multiple must exceed 1 (the prior maximum Sharpe ratio exceeds Sh(F))")
        if sh2 < 1e-16:
            raise ValueError("the factors have zero mean, so sharpe_multiple sets no prior; pass k instead")
        with np.errstate(over="ignore"):
            max_sharpe = float(sharpe_multiple * np.sqrt(sh2))
            k = (max_sharpe * max_sharpe - sh2) / n  # ** would raise on overflow
        if not np.isfinite(k):
            raise ValueError(
                f"sharpe_multiple = {sharpe_multiple:g} is too large: the prior variance overflows"
            )
    else:
        if not k > 0.0:
            raise ValueError("k must be positive")
        max_sharpe = float(np.sqrt(sh2 + n * k))
    if k0 >= k:
        raise ValueError("k0 must be smaller than k")

    a = (1.0 + sh2) / t
    log_bf = _log_ml(wald, t, kf, n, a, k0) - _log_ml(wald, t, kf, n, a, k)
    with np.errstate(over="ignore"):
        bf = float(np.exp(log_bf))
    posterior = float(expit(log_bf + np.log(prior_null / (1.0 - prior_null))))
    return BayesAlphaResult(
        bf, posterior, float(k), float(k0), float(max_sharpe), float(np.sqrt(sh2)), wald, t
    )
