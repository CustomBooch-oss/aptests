"""Bayesian test of zero alphas (Barillas and Shanken 2018, Proposition 1) and Bayesian factor selection
(Bryzgalova, Huang and Julliard 2023)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_triangular
from scipy.special import expit

from ._base import Array, check_flag, check_integer, check_level
from ._inputs import check_assets, check_regressors, column_names, paired
from ._regression import ols
from ._results import Result
from ._sample import with_sample

__all__ = [
    "BayesAlphaResult",
    "BryzgalovaHuangJulliardResult",
    "bayes_alpha_test",
    "bryzgalova_huang_julliard",
]


@dataclass(frozen=True)
class BayesAlphaResult(Result):
    r"""Bayes factor and posterior probability for \(\alpha = 0\) (or \(\alpha\) small, with ``k0 > 0``).

    ``bayes_factor`` is \(\mathrm{ML}(\text{null}) / \mathrm{ML}(\text{alternative})\), ``inf`` when it
    is above 1.8e308: above 1 the data
    favour the null. ``posterior_null`` is the posterior probability of the null given ``prior_null``.
    ``k`` and ``k0`` are the prior variances used, ``max_sharpe`` the prior maximum Sharpe ratio that ``k``
    implies, ``factor_sharpe`` the factors' sample maximum Sharpe ratio (both per period) and ``wald`` the
    statistic \(W\) that the Bayes factor depends on.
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

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.bayes_alpha_test(portfolios, factors))
    Barillas-Shanken Bayesian alpha test (T = 240)
    Bayes factor (null / alternative) = 1.884, posterior probability of the null = 0.653
    prior: k = 0.0024 (k0 = 0), factor Sharpe ratio = 0.207, prior maximum Sharpe ratio = 0.258
    ```
    """
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, kf = f.shape
    n = r.shape[1]
    if t - n - kf < 1:
        raise ValueError(
            f"bayes_alpha_test needs T - N - K >= 1; got T={t}, K={kf}, N={n}: use fewer test assets or "
            "more periods"
        )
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
    alpha, _, e = ols(f, r)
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


@dataclass(frozen=True, eq=False)
class BryzgalovaHuangJulliardResult(Result):
    r"""Posterior of ``bryzgalova_huang_julliard``: how probable each factor is, and its price of risk.

    ``probabilities`` are the posterior probabilities that each factor is in the SDF (the posterior means
    of \(\gamma_j\); the prior is ``prior_inclusion[0] / sum(prior_inclusion)``). ``risk_prices`` are the
    posterior means of the factors' prices of risk averaged over models, per standard deviation of the
    factor, and ``risk_price_draws`` and ``inclusion_draws`` the draws they average. ``sdf`` is the
    model-averaged SDF, one value per period, with mean 1. ``prior_sharpe`` is the Sharpe ratio per period
    that the prior expects the factors to reach, given ``psi`` and the test assets' sample Sharpe ratio.
    ``psi``, ``weighting``, ``spike``, ``prior_inclusion`` and ``intercept`` are the options used.
    """

    names: list[str]
    probabilities: Array
    risk_prices: Array
    risk_price_draws: Array
    inclusion_draws: NDArray[np.bool_]
    sdf: Array
    psi: float
    prior_sharpe: float
    weighting: str
    spike: float
    prior_inclusion: tuple[float, float]
    intercept: bool
    nobs: int | None = None
    n_dropped: int = 0

    def conf_int(self, *, confidence_level: float = 0.95) -> Array:
        """Equal-tailed posterior intervals of the prices of risk, one row ``[lower, upper]`` per factor."""
        check_level(confidence_level)
        tail = (1 - confidence_level) / 2
        out: Array = np.quantile(self.risk_price_draws, [tail, 1 - tail], axis=0).T
        return out

    def summary(self) -> str:
        """A text summary: each factor's posterior probability, price of risk and 95% interval."""
        width = max(8, *map(len, self.names))
        lines = [
            f"Bryzgalova-Huang-Julliard Bayesian factor selection ({self.weighting.upper()}, "
            f"{len(self.inclusion_draws)} draws), T = {self._periods()}",
            f"psi = {self.psi:.4g}, prior Sharpe ratio of the factors = {self.prior_sharpe:.3f}",
            f"{'factor':<{width}}  probability  risk price  95% interval",
        ]
        ci = self.conf_int()
        for name, p, lam, (lo, hi) in zip(self.names, self.probabilities, self.risk_prices, ci, strict=True):
            lines.append(f"{name:<{width}}  {p:11.3f}  {lam:10.4f}  [{lo:.4f}, {hi:.4f}]")
        return "\n".join(lines)


def _inverse_wishart(df: int, root: Array, gen: np.random.Generator) -> Array:
    """A draw of an inverse Wishart matrix with scale ``root @ root.T``, by the Bartlett decomposition.
    scipy's own draws from the same generator differ between its versions."""
    p = len(root)
    a = np.zeros((p, p))
    a[np.tri(p, k=-1, dtype=bool)] = gen.standard_normal(p * (p - 1) // 2)
    a[np.diag_indices(p)] = np.sqrt(gen.chisquare(df - np.arange(p)))
    # (L A^-T)(L A^-T)' with A A' a standard Wishart matrix
    half = solve_triangular(a, root.T, lower=True, check_finite=False)
    out: Array = half.T @ half
    return out


@with_sample
def bryzgalova_huang_julliard(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    psi: float = 1.0,
    spike: float = 0.001,
    prior_inclusion: tuple[float, float] = (1.0, 1.0),
    weighting: Literal["ols", "gls"] = "ols",
    intercept: bool = True,
    draws: int = 10_000,
    dropna: bool = False,
    rng: int | np.random.Generator | None = None,
) -> BryzgalovaHuangJulliardResult:
    r"""Bryzgalova, Huang and Julliard (2023) Bayesian selection of SDF factors, robust to weak factors.

    The Gibbs sampler of their Propositions 3 (``weighting="ols"``) and 4 (``"gls"``). Each draw takes the
    mean and covariance of the factors and test assets from their posterior under a diffuse prior,
    \(\Sigma_Y \sim W^{-1}(T - 1, \sum_t (Y_t - \bar Y)(Y_t - \bar Y)')\) and
    \(\mu_Y \sim N(\bar Y, \Sigma_Y / T)\), and from them the test assets' Sharpe ratios \(\mu_R\) and their
    correlations \(C\) with the factors (with a column of ones when ``intercept=True``). The SDF prices
    are \(\mu_R = C\lambda + \alpha\), with \(\alpha\) of variance \(\sigma^2\) per asset (OLS) or
    \(\sigma^2\) times the correlation matrix of the test assets (GLS), and the prior

    \[ \lambda_j \mid \gamma_j, \sigma^2 \sim N(0, r(\gamma_j)\psi_j\sigma^2), \quad
    P(\gamma_j = 1 \mid \omega_j) = \omega_j, \quad \omega_j \sim \mathrm{Beta}(a_\omega, b_\omega),
    \quad \pi(\sigma^2) \propto \sigma^{-2}, \]

    with \(r(1) = 1\), \(r(0) = \) ``spike``, \((a_\omega, b_\omega) = \) ``prior_inclusion`` and
    \(\psi_j = \psi\,\tilde\rho_j'\tilde\rho_j\), where \(\tilde\rho_j\) are the sample correlations of
    factor \(j\) with the test assets, demeaned across assets when ``intercept=True``. A weak factor, barely
    correlated with the assets, has a small \(\psi_j\) and so a price of risk shrunk to zero: unlike the
    two-pass estimates, the posterior does not credit it with a large premium. The intercept's prior
    is flat (precision \(10^{-5}\)).

    As in the authors' code, each draw of the mean and covariance is followed by one draw of every other
    quantity, starting from the last ones. The probabilities can therefore differ from the posterior
    probabilities averaged over the draws of the mean and covariance (0.15 against 0.26 for one factor in
    an example with ``prior_inclusion=(1, 9)``, ``psi=20`` and T = 3,000); the two approach each other as T
    grows.

    ``psi`` sets how much of the test assets' squared Sharpe ratio the prior expects the factors to explain;
    the result reports the Sharpe ratio as ``prior_sharpe``, \(\sqrt{S^2 \psi\eta / (1 + \psi\eta)}\), where
    \(S^2\) is the highest squared Sharpe ratio of the test assets in the sample and
    \(\eta = \frac{a_\omega}{a_\omega + b_\omega} \sum_j \tilde\rho_j'\tilde\rho_j / N\). The authors use
    ``psi`` from 1 to 10 and ``spike`` 0.001; ``prior_inclusion=(1, 1)`` gives each factor a prior
    probability of 1/2, and ``(1, 9)`` favours sparse models. ``draws`` is the length of the chain; the first
    draw starts from the sample estimates. ``rng`` seeds it. With many factors the posterior probabilities
    settle more slowly: compare two seeds.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.01 + 0.04 * rng.standard_normal((600, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((600, 10))
    >>> factors[:, 2] = 0.04 * rng.standard_normal(600)  # a factor the portfolios do not load on
    >>> print(apt.bryzgalova_huang_julliard(portfolios, factors, rng=0))
    Bryzgalova-Huang-Julliard Bayesian factor selection (OLS, 10000 draws), T = 600
    psi = 1, prior Sharpe ratio of the factors = 0.056
    factor    probability  risk price  95% interval
    factor_0        0.525     -0.0017  [-0.0258, 0.0196]
    factor_1        0.489      0.0018  [-0.0161, 0.0238]
    factor_2        0.479     -0.0000  [-0.0025, 0.0024]
    ```
    """
    check_flag(intercept, "intercept")
    if isinstance(psi, bool) or not isinstance(psi, int | float | np.number):
        raise TypeError(f"psi must be a number, got {type(psi).__name__}")
    if not (np.isfinite(psi) and psi > 0):
        raise ValueError(f"psi must be a positive number; got {psi!r}")
    if isinstance(spike, bool) or not isinstance(spike, int | float | np.number):
        raise TypeError(f"spike must be a number, got {type(spike).__name__}")
    if not 0 < spike < 1:
        raise ValueError(f"spike must be between 0 and 1; got {spike!r}")
    if (
        np.ndim(prior_inclusion) != 1
        or len(prior_inclusion) != 2
        or not all(
            isinstance(v, int | float | np.number) and not isinstance(v, bool) and np.isfinite(v) and v > 0
            for v in prior_inclusion
        )
    ):
        raise ValueError(f"prior_inclusion must be two positive numbers (a, b); got {prior_inclusion!r}")
    if weighting not in ("ols", "gls"):
        raise ValueError(f"weighting must be 'ols' or 'gls'; got {weighting!r}")
    check_integer(draws, "draws", 100, 10_000_000)
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    check_regressors(f, "factors", factors)
    check_assets(f, r, "test_assets", "factors", test_assets)
    t, k = f.shape
    n = r.shape[1]
    p = k + n
    if t <= p + 1:
        raise ValueError(
            f"bryzgalova_huang_julliard needs more periods than factors and test assets together plus one "
            f"({p + 1}); got T={t}"
        )
    if intercept and n < 2:
        raise ValueError("bryzgalova_huang_julliard with intercept=True needs at least two test assets")
    gen = np.random.default_rng(rng)
    y = np.hstack([f, r])
    mean = y.mean(axis=0)
    scatter = (y - mean).T @ (y - mean)
    rho = np.asarray(np.corrcoef(y, rowvar=False))[k:, :k]
    if intercept:
        rho = rho - rho.mean(axis=0)
    psi_j = psi * (rho**2).sum(axis=0)
    if np.any(psi_j <= 1e-12):
        bad = column_names(factors, k, "factor")[int(np.argmin(psi_j))]
        raise ValueError(
            f"factor {bad} has the same correlation with every test asset, so its price of risk is not "
            "identified"
        )
    sample = scatter / (t - 1)
    max_sr2 = float(mean[k:] @ np.linalg.solve(sample[k:, k:], mean[k:]))
    eta = prior_inclusion[0] / sum(prior_inclusion) * psi_j.sum() / psi / n
    prior_sharpe = float(np.sqrt(max_sr2 * psi * eta / (1 + psi * eta)))
    a_w, b_w = prior_inclusion
    ones = np.ones((n, 1))
    first = [1e-5] if intercept else []

    # starting values: the sample Sharpe ratios and correlations
    sd = np.sqrt(np.diag(sample))
    c = np.asarray(np.corrcoef(y, rowvar=False))
    beta = np.hstack([ones, c[k:, :k]]) if intercept else c[k:, :k]
    a = mean[k:] / sd[k:]
    lam = np.linalg.lstsq(beta, a, rcond=None)[0]
    sigma2 = max(float(np.mean((a - beta @ lam) ** 2)), 1e-8)  # an exact fit leaves rounding error
    omega = np.full(k, 0.5)
    gamma = gen.random(k) < 0.5
    sd_f = f.std(axis=0, ddof=1)
    fc = f - f.mean(axis=0)
    gamma_path = np.zeros((draws, k), dtype=bool)
    lambda_path = np.zeros((draws, k))
    sdf = np.zeros(t)
    shape = (n + k + intercept) / 2
    root = np.linalg.cholesky(scatter)
    for i in range(draws):
        cov = _inverse_wishart(t - 1, root, gen)
        try:
            mu = mean + np.linalg.cholesky(cov / t) @ gen.standard_normal(p)
        except np.linalg.LinAlgError as err:
            raise ValueError(
                "a test asset is nearly a combination of the factors and the other test assets, so their "
                "covariance matrix cannot be inverted; leave it out"
            ) from err
        sd = np.sqrt(np.diag(cov))
        corr_rf = cov[k:, :k] / np.outer(sd[k:], sd[:k])
        beta = np.hstack([ones, corr_rf]) if intercept else corr_rf
        a = mu[k:] / sd[k:]
        w = np.linalg.inv(cov[k:, k:] / np.outer(sd[k:], sd[k:])) if weighting == "gls" else None
        bw = beta.T if w is None else beta.T @ w
        d = np.array(first + list(1 / (np.where(gamma, 1.0, spike) * psi_j)))
        precision = bw @ beta + np.diag(d)
        chol = np.linalg.cholesky(precision)
        lam_hat = np.linalg.solve(precision, bw @ a)
        lam = lam_hat + np.sqrt(sigma2) * np.linalg.solve(chol.T, gen.standard_normal(len(d)))
        lam_f = lam[1:] if intercept else lam
        log_odds = (
            np.log(omega / (1 - omega))
            + 0.5 * np.log(spike)
            + 0.5 * lam_f**2 * (1 / spike - 1) / (sigma2 * psi_j)
        )
        gamma = gen.random(k) < expit(log_odds)
        # a draw of exactly 0 or 1 (small a, b) would make the log-odds infinite and warn
        omega = np.clip(gen.beta(a_w + gamma, b_w + 1 - gamma), 1e-300, 1 - 1e-16)
        d = np.array(first + list(1 / (np.where(gamma, 1.0, spike) * psi_j)))
        e = a - beta @ lam
        ssr = float(e @ e if w is None else e @ w @ e)
        sigma2 = (ssr + float(lam @ (d * lam))) / 2 / gen.gamma(shape)
        gamma_path[i], lambda_path[i] = gamma, lam_f
        sdf -= fc @ (lam_f / sd_f)
    names = column_names(factors, k, "factor")
    return BryzgalovaHuangJulliardResult(
        names=names,
        probabilities=gamma_path.mean(axis=0),
        risk_prices=lambda_path.mean(axis=0),
        risk_price_draws=lambda_path,
        inclusion_draws=gamma_path,
        sdf=1 + sdf / draws,
        psi=float(psi),
        prior_sharpe=prior_sharpe,
        weighting=weighting,
        spike=float(spike),
        prior_inclusion=(float(a_w), float(b_w)),
        intercept=bool(intercept),
    )
