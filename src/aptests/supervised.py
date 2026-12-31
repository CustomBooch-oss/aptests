"""Supervised principal components for weak factors (Giglio, Xiu and Zhang 2025)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import linalg

from ._base import Array, Lags, check_integer, check_lags, pandas_module
from ._hac import long_run
from ._inputs import check_regressors, check_returns, column_labels, column_names, paired
from ._results import Estimates, Result, TestResult
from ._sample import with_sample
from .sharpe import sharpe_test

__all__ = ["OmittedFactorResult", "SupervisedPCAResult", "omitted_factor_check", "supervised_pca"]

_FOLDS = 3
_MAX_COMPONENTS = 10
_SHARES = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)  # of the test assets, tried by cross-validation


class _Fit(NamedTuple):
    """The components extracted one by one from N assets (rows) over T periods."""

    weights: Array  # (N, p): each component's weights on its selected assets' deflated returns
    betas: Array  # (N, p): loadings of all (deflated) assets
    latent: Array  # (p, T): the components, orthogonal, with unit variance
    gamma: Array  # (p,): their premia
    eta: Array  # (K, p): loadings of the observable factors


def _components(r: Array, g: Array, p: int, q: int) -> _Fit:
    """Algorithm 3 of Giglio, Xiu and Zhang (2025): ``p`` rounds of selecting the ``q`` assets most
    correlated with the factors, taking their first component and projecting it out of everything."""
    n, t = r.shape[1], r.shape[0]
    mean = r.mean(axis=0)
    x, gc = (r - mean).T, (g - g.mean(axis=0)).T
    left_over = gc  # the factors with the components so far projected out
    weights, betas = np.zeros((n, p)), np.zeros((n, p))
    latent, gamma = np.zeros((p, t)), np.zeros(p)
    # what the components span exactly is left as rounding error, which must not be correlated
    square = np.empty_like(x)  # for the squares and the products taken out of ``x``: no new array each round
    floor, floor_g = (1e-10 * np.sqrt((y**2).sum(axis=1)) for y in (x, gc))
    for k in range(p):
        sd = np.sqrt(np.square(x, out=square).sum(axis=1))
        sd_g = np.sqrt((left_over**2).sum(axis=1))
        corr = np.abs(x @ (left_over.T / np.where(sd_g > floor_g, sd_g, np.inf))).max(axis=1)
        corr = corr / np.where(sd > floor, sd, np.inf)
        pick = np.sort(np.argsort(-corr, kind="stable")[:q])
        xs = x[pick]
        small = xs @ xs.T if q <= t else xs.T @ xs
        vec = linalg.eigh(small, subset_by_index=[len(small) - 1] * 2)[1][:, 0]
        left = vec if q <= t else xs @ vec
        left = left * np.sign(left[np.argmax(np.abs(left))])  # the sign of a component is arbitrary
        v = left @ xs
        scale = np.sqrt(v @ v / t)
        if scale * np.sqrt(t) <= floor[pick].max():
            raise ValueError(f"test_assets are collinear: they have only {k} components")
        weights[pick, k], latent[k] = left / scale, v / scale
        betas[:, k] = x @ latent[k] / t
        gamma[k] = betas[pick, k] @ mean[pick] / (betas[pick, k] @ betas[pick, k])
        x -= np.multiply.outer(betas[:, k], latent[k], out=square)  # ``x`` is ours, not the caller's
        mean = mean - betas[:, k] * gamma[k]
        left_over = left_over - np.outer(left_over @ latent[k] / t, latent[k])
    return _Fit(weights, betas, latent, gamma, gc @ latent.T / t)


def _tune(r: Array, g: Array, components: list[int], sizes: list[int], source: ArrayLike) -> tuple[int, int]:
    """The number of components and of selected assets, by the three-fold cross-validated R-squared
    of the factors' hedging portfolios, averaged over the factors, as the authors do (a factor that
    hardly moves in one fold then dominates the average). The R-squared is flat beyond the
    true number of components, so its maximum adds spurious ones: take the fewest components within
    one standard error (over the folds, of the difference) of the maximum."""
    t = len(r)
    fits = np.zeros((_FOLDS, len(sizes), len(components)))
    for a, fold in enumerate(np.array_split(np.arange(t), _FOLDS)):
        train = np.setdiff1d(np.arange(t), fold)
        gm = g[train].mean(axis=0)
        sst = ((g[fold] - gm) ** 2).sum(axis=0)
        if (flat := np.flatnonzero(sst <= 1e-20 * ((g - g.mean(axis=0)) ** 2).sum(axis=0))).size:
            label = column_labels(source, g.shape[1], flat)[0]
            raise ValueError(
                f"the cross-validation is not defined: factors column {label} stays at its mean of the other "
                f"periods in periods {fold[0] + 1} to {fold[-1] + 1}; "
                "give n_components and n_selected"
            )
        for i, q in enumerate(sizes):
            fit = _components(r[train], g[train], max(components), q)
            x, err = (r[fold] - r[train].mean(axis=0)).T, (g[fold] - gm).T
            for k in range(max(components)):
                v = fit.weights[:, k] @ x
                x = x - np.outer(fit.betas[:, k], v)
                err = err - np.outer(fit.eta[:, k], v)
                if k + 1 in components:
                    fits[a, i, components.index(k + 1)] = 1.0 - np.mean((err**2).sum(axis=1) / sst)
    mean = fits.mean(axis=0)
    size = mean.argmax(axis=0)  # the best size for each number of components
    top = fits[:, size, np.arange(len(components))]  # (folds, components)
    short = top[:, [int(top.mean(axis=0).argmax())]] - top
    close = short.mean(axis=0) <= short.std(axis=0, ddof=1) / np.sqrt(_FOLDS)
    j = int(np.argmax(close))
    return components[j], sizes[int(size[j])]


def _checked(
    factors: ArrayLike, test_assets: ArrayLike, dropna: bool, name: str, min_t: int
) -> tuple[Array, Array]:
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, n = r.shape
    if n < 20 or t < min_t:
        raise ValueError(f"{name} needs at least 20 test assets and {min_t} periods; got N={n}, T={t}")
    check_regressors(f, "factors", factors)
    check_returns(r, "test_assets", test_assets, joint=False)
    return f, r


def _choose(
    r: Array, f: Array, n_components: int | None, n_selected: int | None, source: ArrayLike
) -> tuple[int, int]:
    t, n = r.shape
    limit = min(n, t * (_FOLDS - 1) // _FOLDS) // 2
    ps = (
        list(range(1, min(_MAX_COMPONENTS, limit) + 1))
        if n_components is None
        else [check_integer(n_components, "n_components", 1, limit)]
    )
    qs = (
        sorted({max(round(s * n), min(10, n)) for s in _SHARES})
        if n_selected is None
        else [check_integer(n_selected, "n_selected", 2, n)]
    )
    return (ps[0], qs[0]) if len(ps) == len(qs) == 1 else _tune(r, f, ps, qs, source)


@dataclass(frozen=True, eq=False)
class SupervisedPCAResult(Estimates):
    r"""Risk premia of observable factors from supervised principal components.

    ``risk_premia`` are the premia of the observable factors, labelled by ``names``, and
    ``cov["robust"]`` their asymptotic covariance (Giglio, Xiu and Zhang 2025, Theorem 2, with
    ``lags`` Newey-West lags). ``n_components`` latent factors were extracted, each from
    ``n_selected`` test assets; ``latent_factors`` (T x p) holds them, with unit variance,
    ``factor_loadings`` (K x p) the observable factors' loadings on them and ``latent_premia`` their
    premia. ``rsquared`` is each observable factor's share of variance that the latent factors
    explain: a low value means the test assets barely hedge the factor. ``sdf_weights`` (one per
    test asset) are \(b\) in the SDF \(m_t = 1 - b'(r_t - E r_t)\), whose portfolio \(b'r_t\) has the
    highest Sharpe ratio the latent factors attain.
    """

    names: list[str]
    risk_premia: Array
    cov: dict[str, Array]
    n_components: int
    n_selected: int
    latent_factors: Array
    latent_premia: Array
    factor_loadings: Array
    rsquared: Array
    sdf_weights: Array
    nobs: int
    asset_names: list[str]
    n_dropped: int = 0
    lags: int | str | None = None
    _default_kind: ClassVar[str] = "robust"
    _label: ClassVar[str] = "risk_premia"

    def _estimates(self) -> Array:
        return self.risk_premia

    def _fixed_b_kinds(self) -> tuple[str, ...]:
        return ("robust",)

    def asset_frame(self) -> Any:
        """The SDF weight of each test asset as a pandas DataFrame, one row per asset (needs pandas)."""
        return pandas_module().DataFrame({"sdf_weights": self.sdf_weights}, index=self.asset_names)

    def summary(self) -> str:
        """A text table of the estimates, and how much of each factor the latent factors explain."""
        rsq = "  ".join(f"{n} = {v:.3f}" for n, v in zip(self.names, self.rsquared, strict=True))
        return (
            f"Supervised PCA risk premia, {self.n_components} latent factors from {self.n_selected} "
            f"selected assets each, T = {self._periods()}, N = {len(self.asset_names)}\n{self._table()}\n"
            f"R^2 of each factor on the latent factors: {rsq}"
        )


def _sdf_weights(r: Array, weights: Array) -> Array:
    """Equation (19): mean-variance weights on the components' portfolios."""
    port = (r - r.mean(axis=0)) @ weights
    out: Array = weights @ np.linalg.solve(port.T @ port / len(r), weights.T @ r.mean(axis=0))
    return out


@with_sample
def supervised_pca(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    n_components: int | None = None,
    n_selected: int | None = None,
    lags: Lags = 0,
    dropna: bool = False,
) -> SupervisedPCAResult:
    r"""Risk premia of observable factors when some factors are weak (Giglio, Xiu and Zhang 2025).

    A factor is weak when few test assets load on it. Principal components of all the assets, as in
    ``giglio_xiu``, then miss it and its premium is biased. Supervised PCA extracts the latent
    factors one at a time. In each of ``n_components`` rounds it

    1. selects the ``n_selected`` test assets most correlated (in absolute value) with any of the
       observable factors;
    2. takes the first principal component \(\hat v_{k}\) of the selected assets, its premium
       \(\hat\gamma_{k}\) (the slope of their mean returns on their loadings, without a zero-beta
       rate) and the observable factors' loadings \(\hat\eta_{k}\) on it;
    3. removes that component from all the returns, mean returns and factors.

    The premia are \(\sum_k \hat\eta_k \hat\gamma_k\). ``test_assets`` are excess returns. The
    factors need not be traded, may be measured with noise, and the model may omit others.

    The settings left at ``None`` are chosen together by three-fold cross-validation (three
    consecutive blocks of periods) among 1 to 10 components and 5% to 100% of the assets, by the
    out-of-fold R-squared of the portfolios that hedge the observable factors, averaged over the
    factors: the fewest components within one standard error of the highest R-squared, and the best
    number of assets for them. The choice involves no random numbers.

    The standard errors hold for many test assets, ``n_selected`` large relative to \(\sqrt T\), and
    factors that between them load on every latent factor; they ignore the choice of the settings.
    The premia of weak factors keep a small bias in finite samples, and their t-tests over-reject
    somewhat (validation page).

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 50)) + 0.02 * rng.standard_normal((240, 50))
    >>> print(apt.supervised_pca(portfolios, factors[:, :1]))  # leaves out two of the three factors
    Supervised PCA risk premia, 3 latent factors from 50 selected assets each, T = 240, N = 50
                  estimate   std_error   tstat    pvalue
    factor_0      0.001616    0.002584    0.63     0.532
    R^2 of each factor on the latent factors: factor_0 = 0.970
    ```
    """
    check_lags(lags)
    f, r = _checked(factors, test_assets, dropna, "supervised_pca", 30)
    t, k = f.shape
    p, q = _choose(r, f, n_components, n_selected, factors)
    fit = _components(r, f, p, q)
    fc = f - f.mean(axis=0)
    w = fc - (fit.eta @ fit.latent).T  # the factors' residuals on the latent factors
    h = w * (fit.gamma @ fit.latent)[:, None] + (fit.eta @ fit.latent).T
    return SupervisedPCAResult(
        column_names(factors, k, "factor"),
        fit.eta @ fit.gamma,
        {"robust": long_run(h, lags) / t},
        p,
        q,
        fit.latent.T,
        fit.gamma,
        fit.eta,
        1.0 - (w**2).sum(axis=0) / (fc**2).sum(axis=0),
        _sdf_weights(r, fit.weights),
        t,
        column_names(test_assets, r.shape[1], "asset"),
    )


@dataclass(frozen=True, eq=False)
class OmittedFactorResult(Result):
    """Out-of-sample Sharpe ratios of a model's factors and of the latent factors they lead to.

    ``model_sharpe`` and ``latent_sharpe`` are the Sharpe ratios (per period) over the second half
    of the sample of the two optimal portfolios formed in the first half, of the ``nobs_train``
    periods used to form them and ``nobs`` in all. ``n_components`` latent factors were extracted,
    each from ``n_selected`` test assets. ``test`` is the Ledoit-Wolf test that the two Sharpe ratios
    are equal (positive statistic: the latent factors' is higher).
    """

    model_sharpe: float
    latent_sharpe: float
    test: TestResult
    n_components: int
    n_selected: int
    nobs_train: int
    nobs: int
    n_dropped: int = 0
    lags: int | str | None = None

    def summary(self) -> str:
        """The two Sharpe ratios, the test that they are equal and how to read them."""
        return (
            f"Giglio-Xiu-Zhang omitted-factor check, Sharpe ratios over the last "
            f"{self.nobs - self.nobs_train} periods of T = {self._periods()}\n"
            f"Model's factors: {self.model_sharpe:.4f}\n"
            f"Latent factors:  {self.latent_sharpe:.4f} ({self.n_components} from {self.n_selected} "
            f"selected assets each)\n{self.test._line()}\n"
            "Latent higher: the test assets hold a premium that the model misses, or chance (see the test).\n"
            "Model higher: the test assets barely load on one of its factors, or estimation noise."
        )


@with_sample
def omitted_factor_check(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    n_components: int | None = None,
    n_selected: int | None = None,
    lags: Lags = 0,
    dropna: bool = False,
) -> OmittedFactorResult:
    r"""Does a model of traded factors miss a priced factor? (Giglio, Xiu and Zhang 2025).

    If the factors span the SDF, no portfolio of the test assets has a higher Sharpe ratio than the
    factors' own optimal portfolio. In the first half of the sample, ``supervised_pca`` extracts
    the latent factors behind the test assets, guided by the model's factors; the second half
    compares the Sharpe ratios of the two optimal portfolios formed in the first:

    - a higher ratio for the latent factors suggests that the model misses a priced factor;
    - a higher ratio for the model means that the test assets have too little exposure to some of
      its factors, so a richer set of test assets is needed, or that the latent factors are
      estimated with noise, which lowers their ratio even when the model is right.

    An alpha test such as ``grs`` says whether a model fails; this helps to say why. The factors
    must be traded excess returns, and so must the test assets. ``n_components`` and ``n_selected``
    are chosen by cross-validation within the first half when ``None``, as in
    ``supervised_pca``. Giglio, Xiu and Zhang compare the two ratios by eye; ``test`` adds the
    ``sharpe_test`` of their difference (with ``lags``), because ratios from half a sample are
    noisy. It takes the portfolios formed in the first half as given. A model with few factors
    guides the extraction little, so it can hide the weak factors that it misses.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 50)) + 0.02 * rng.standard_normal((240, 50))
    >>> print(apt.omitted_factor_check(portfolios, factors[:, :1]))  # leaves out two of the three factors
    Giglio-Xiu-Zhang omitted-factor check, Sharpe ratios over the last 120 periods of T = 240
    Model's factors: 0.0249
    Latent factors:  0.2118 (3 from 50 selected assets each)
    Ledoit-Wolf Sharpe ratio test: 1.52 ~ fixed-b(1, 0.00833333), p = 0.133 (null: SR_1 = SR_2)
    Latent higher: the test assets hold a premium that the model misses, or chance (see the test).
    Model higher: the test assets barely load on one of its factors, or estimation noise.
    ```
    """
    check_lags(lags)
    f, r = _checked(factors, test_assets, dropna, "omitted_factor_check", 60)
    half = len(r) // 2
    f1, r1 = f[:half], r[:half]
    check_regressors(f1, "in the first half of the sample, factors", factors)
    p, q = _choose(r1, f1, n_components, n_selected, factors)
    latent = r[half:] @ _sdf_weights(r1, _components(r1, f1, p, q).weights)
    fc = f1 - f1.mean(axis=0)
    model = f[half:] @ np.linalg.solve(fc.T @ fc / half, f1.mean(axis=0))
    test = sharpe_test(latent, model, lags=lags)  # first: it refuses constant portfolios
    return OmittedFactorResult(
        float(model.mean() / model.std()),
        float(latent.mean() / latent.std()),
        test,
        p,
        q,
        half,
        len(r),
    )
