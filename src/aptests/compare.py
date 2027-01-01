"""Comparing factor models on the same test assets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from ._base import Array, Lags, check_lags, check_lags_below, pandas_module
from ._hac import long_run
from ._inputs import (
    as_matrix,
    as_panel,
    check_regressors,
    check_same_index,
    check_same_indexes,
    check_unique,
    paired,
    risk_free_column,
    same_periods,
    select_rows,
    takes_gross,
)
from ._regression import ols
from ._results import Result, TestResult, value_or_reason
from ._sample import common_lags, with_sample
from .sdf import HJResult, hj_distance
from .spanning import AlphaResult, alphas, grs
from .two_pass import FLAT_MEANS, TwoPassResult, fama_macbeth, rsquared_influence, two_pass_estimates

__all__ = [
    "ModelComparisonResult",
    "compare_models",
    "hj_distance_test",
    "rsquared_test",
    "sharpe_model_test",
]


def _sharpe_influence(f: Array) -> tuple[float, Array]:
    """Maximum squared Sharpe ratio of traded factors and its influence function (BKRS 2020)."""
    t = f.shape[0]
    mu = f.mean(axis=0)
    fc = f - mu
    theta2 = float(mu @ np.linalg.solve(fc.T @ fc / t, mu))
    u = fc @ np.linalg.solve(fc.T @ fc / t, mu)
    return theta2, 2.0 * u - u**2 + theta2


def _hj_influence(r: Array, f: Array, q: Array, lam: Array) -> tuple[float, Array]:
    """Squared HJ distance and its influence function (Kan and Robotti 2009); lambda's error drops out."""
    t = r.shape[0]
    y = np.hstack([np.ones((t, 1)), f])
    m = y @ lam
    e_t = r * m[:, None] - q
    e = e_t.mean(axis=0)
    xi = np.linalg.solve(r.T @ r / t, e)
    delta2 = float(e @ xi)
    return delta2, 2.0 * (e_t - e) @ xi - ((r @ xi) ** 2 - delta2)


def _common_periods(test_assets: Any, factors1: Any, factors2: Any, dropna: bool) -> tuple[Any, Any, Any]:
    """With ``dropna``, the three panels without the periods missing in any of them, so that both models
    are fitted on the same periods; the panels unchanged otherwise."""
    check_same_index(factors1, factors2, "factors1", "factors2")
    if not dropna:
        return test_assets, factors1, factors2
    both = np.hstack(
        [
            same_periods(f, test_assets, n, "test_assets")[0]
            for f, n in ((factors1, "factors1"), (factors2, "factors2"))
        ]
    )
    paired(both, test_assets, "factors1 and factors2", "test_assets", dropna)  # counts the periods dropped
    keep = np.isfinite(np.hstack([both, as_panel(test_assets, "test_assets")])).all(axis=1)
    return select_rows(test_assets, keep), select_rows(factors1, keep), select_rows(factors2, keep)


def _pair_models(
    test_assets: ArrayLike, factors1: ArrayLike, factors2: ArrayLike, lags: Lags, dropna: bool
) -> tuple[Array, Array, Array]:
    """The two models' factors and the test assets, after ``_common_periods``."""
    f1, r = paired(factors1, test_assets, "factors1", "test_assets", dropna)
    f2, _ = paired(factors2, test_assets, "factors2", "test_assets", dropna)
    check_lags(lags)
    return f1, f2, r


def _nesting(f1: Array, f2: Array, same: str, shifts: bool = True) -> tuple[int, NDArray[np.bool_]]:
    """Which model is larger (1 or 2; 0 if not nested) and the mask of its extra columns.

    Raises when the two factor sets span the same space (``same`` names what would then be equal), up to
    constants with ``shifts``.
    """
    both = np.hstack([f1, f2])
    both = (both - both.mean(axis=0) * shifts) / np.where(both.std(axis=0) > 0, both.std(axis=0), 1.0)
    rank, rank1, rank2 = map(np.linalg.matrix_rank, (both, both[:, : f1.shape[1]], both[:, f1.shape[1] :]))
    if rank == rank1 == rank2:
        raise ValueError(
            f"factors1 and factors2 are collinear: they span the same factors and have the same {same}"
        )
    in2 = [any(np.array_equal(a, b) for b in f2.T) for a in f1.T]
    in1 = [any(np.array_equal(b, a) for a in f1.T) for b in f2.T]
    if all(in2):
        return 2, ~np.asarray(in1)
    if all(in1):
        return 1, ~np.asarray(in2)
    if rank in (rank1, rank2):  # the difference is not normal, as for models nested by columns
        small, large = ("factors1", "factors2") if rank == rank2 else ("factors2", "factors1")
        raise ValueError(
            f"{small} are combinations of {large} (or the same factors in other units), so the models are "
            f"nested; put the columns of {small} themselves in {large}, so that the nested test applies"
        )
    return 0, np.zeros(0, dtype=bool)


def _wald(est: Array, cov: Array, name: str, null: str) -> TestResult:
    stat = float(est @ np.linalg.solve(cov, est))
    return TestResult(name, stat, float(stats.chi2.sf(stat, len(est))), "chi2", (float(len(est)),), null)


def _z(v1: float, v2: float, h1: Array, h2: Array, lags: Lags, name: str, null: str, flat: str) -> TestResult:
    se = float(np.sqrt(long_run((h1 - h2)[:, None], lags)[0, 0] / len(h1)))
    if se <= 1e-12 * max(1.0, abs(v1), abs(v2)):
        raise ValueError(f"the difference has no sampling variation: {flat}")
    z = (v1 - v2) / se
    return TestResult(name, z, float(2.0 * stats.norm.sf(abs(z))), "normal", (), null)


@with_sample
def rsquared_test(
    test_assets: ArrayLike,
    factors1: ArrayLike,
    factors2: ArrayLike,
    *,
    weighting: Literal["ols", "gls"] = "ols",
    intercept: bool = True,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> TestResult:
    r"""Test whether two factor models have the same cross-sectional \(R^2\) (Kan, Robotti and Shanken 2013).

    Both models are fitted by ``fama_macbeth`` with the same ``weighting`` and ``intercept``.

    **Nested models** (every column of one factor set is a column of the other): the two
    population \(R^2\) are equal exactly when the extra factors have zero prices of covariance risk
    \(\lambda = V_f^{-1}\gamma\), with \(\gamma\) the risk premia. The test is the Wald test of those
    prices with their misspecification-robust covariance, \(\chi^2\) with one degree of freedom per
    extra factor. A zero premium is something else when the factors are correlated: a factor can have
    one and still raise the \(R^2\), or have a premium and not raise it.

    **Non-nested models**: \(z = (\hat\rho^2_1 - \hat\rho^2_2) / \mathrm{se}\), where the standard
    error comes from the influence functions of the two sample \(R^2\) (estimated betas, mean returns
    and, for GLS, the weight matrix), with ``lags`` Newey-West lags. \(z\) is standard normal when
    the \(R^2\) are equal and at least one model is misspecified. If both models price the assets
    exactly, or the factors they do not share have zero prices in both, the statistic's
    distribution is not normal; Kan, Robotti and Shanken test those cases first.

    **False alarms.** With ``weighting="ols"`` the non-nested test rejects equal \(R^2\) too often: at the 5%
    level 10% to 13% of the time with 60 to 240 periods, 9% with 600 and 7% with 1,200, in simulations with
    12 assets. Do not rest a conclusion on a p-value a little below 0.05. With ``weighting="gls"`` it
    rejects 1% to 5% of the time, too seldom in short samples.

    In both cases the p-value is from the fixed-b distribution of Kiefer and Vogelsang (2005) for the
    Newey-West lags used, which over-rejects less than the limit; ``fixed_b=False`` gives the limit.

    A positive statistic in the non-nested case means the first model has the higher \(R^2\).

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> test = apt.rsquared_test(portfolios, factors[:, :1], factors)  # one factor against all three
    >>> print(f"{test.statistic:.2f}, p = {test.pvalue:.3f}")
    4.58, p = 0.105
    ```
    """
    test_assets, factors1, factors2 = _common_periods(test_assets, factors1, factors2, dropna)
    f1, f2, r = _pair_models(test_assets, factors1, factors2, lags, dropna)
    for f, name, given in ((f1, "factors1", factors1), (f2, "factors2", factors2)):
        check_regressors(f, name, given)
    larger, extra = _nesting(f1, f2, "R-squared")
    if larger:
        big = (factors1, factors2)[larger - 1]
        res, f, _, _, h = two_pass_estimates(test_assets, big, weighting, intercept, 0, dropna)
        fc = f - f.mean(axis=0)
        v = fc.T @ fc / len(f)
        prices = np.linalg.solve(v, res.risk_premia[int(intercept) :])
        # influence of V^-1 gamma: that of gamma, less that of V times the prices
        h = np.linalg.solve(v, (h[:, int(intercept) :] - fc * (fc @ prices)[:, None] + v @ prices).T).T
        return _wald(
            prices[extra],
            long_run(h[:, extra], lags) / len(f),
            "Nested R-squared test",
            "the extra factors have zero prices of covariance risk: the models have the same "
            "cross-sectional R-squared",
        )
    for factors in (factors1, factors2):  # fama_macbeth's input checks (identification, GLS needs T > N)
        fama_macbeth(test_assets, factors, weighting=weighting, intercept=intercept, dropna=dropna)
    (v1, h1), (v2, h2) = (rsquared_influence(f, r, weighting, intercept) for f in (f1, f2))
    if np.isnan(v1):
        raise ValueError(FLAT_MEANS)
    return _z(
        v1,
        v2,
        h1,
        h2,
        lags,
        "Non-nested R-squared test",
        "the two models have the same cross-sectional R-squared",
        "both models price the assets exactly",
    )


@with_sample
def sharpe_model_test(
    factors1: ArrayLike,
    factors2: ArrayLike,
    *,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> TestResult:
    r"""Test whether two models of traded factors have the same maximum squared Sharpe ratio (BKRS 2020).

    Barillas, Kan, Robotti and Shanken (2020) compare models by the highest squared Sharpe ratio
    their factors attain, \(\theta^2 = \mu'V^{-1}\mu\) (sample mean and covariance of the factors,
    which must be excess returns). No test assets are needed.

    **Nested models**: \(\theta^2\) are equal exactly when the extra factors have zero alpha on the
    smaller model's factors. The test is the Wald test of those alphas with a heteroskedasticity-
    (and, with ``lags``, autocorrelation-) robust covariance, \(\chi^2\) with one degree of freedom per
    extra factor. Under normal i.i.d. returns ``grs(extra, smaller)`` is its exact version.

    **Non-nested models**: \(z = (\hat\theta^2_1 - \hat\theta^2_2) / \mathrm{se}\) with the influence
    function \(\phi_t = 2u_t - u_t^2 + \theta^2\), \(u_t = \mu'V^{-1}(f_t - \mu)\), and ``lags``
    Newey-West lags. \(z\) is standard normal under the null unless the models overlap and the
    factors they do not share add nothing to the shared ones in either model (BKRS test that case
    first; this function does not). With small Sharpe ratios and a few hundred periods the test is
    conservative. A positive statistic means the first model has the higher Sharpe ratio.
    The p-value is from the fixed-b distribution of Kiefer and Vogelsang (2005) for the Newey-West lags used,
    which over-rejects less than the limit; ``fixed_b=False`` gives the limit.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> test = apt.sharpe_model_test(factors[:, :1], factors)  # one factor against all three
    >>> print(f"{test.statistic:.2f}, p = {test.pvalue:.3f}")
    9.79, p = 0.009
    ```
    """
    check_same_index(factors1, factors2, "factors1", "factors2")
    f1, f2 = paired(factors1, factors2, "factors1", "factors2", dropna)
    check_lags(lags)
    check_regressors(f1, "factors1", factors1)
    check_regressors(f2, "factors2", factors2)
    larger, extra = _nesting(f1, f2, "Sharpe ratio", shifts=False)  # a constant changes the Sharpe ratio
    if larger:
        big, small = (f2, f1) if larger == 2 else (f1, f2)
        t = small.shape[0]
        alpha, _, eps = ols(small, big[:, extra])
        fc = small - small.mean(axis=0)
        w = 1.0 - fc @ np.linalg.solve(fc.T @ fc / t, small.mean(axis=0))  # row 1 of (X'X/T)^-1 x_t
        h = eps * w[:, None]
        return _wald(
            alpha,
            long_run(h, lags) / t,
            "Nested Sharpe ratio test",
            "the extra factors have zero alpha: the models have the same maximum squared Sharpe ratio",
        )
    fewest = max(f1.shape[1], f2.shape[1]) + 2  # with fewer the factors fit the sample exactly
    if len(f1) < fewest:
        raise ValueError(
            f"sharpe_model_test needs at least {fewest} periods for these models; got T={len(f1)}"
        )
    (v1, h1), (v2, h2) = _sharpe_influence(f1), _sharpe_influence(f2)
    return _z(
        v1,
        v2,
        h1,
        h2,
        lags,
        "Non-nested Sharpe ratio test",
        "the two models have the same maximum squared Sharpe ratio",
        "the factors' Sharpe ratios are both zero",
    )


@with_sample
@takes_gross
def hj_distance_test(
    test_assets: ArrayLike,
    factors1: ArrayLike,
    factors2: ArrayLike,
    *,
    prices: ArrayLike | None = None,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> TestResult:
    r"""Test whether two linear SDF models have the same Hansen-Jagannathan distance (Kan and Robotti 2009).

    Both SDFs \(m_t = \lambda'[1, f_t']'\) are fitted by ``hj_distance`` on the same test assets
    (gross returns, or payoffs with ``prices``).

    **Nested models**: the distances are equal exactly when the SDF coefficients of the extra factors
    are zero. The test is the Wald test of those coefficients with their misspecification-robust
    covariance (``HJResult.cov``), \(\chi^2\) with one degree of freedom per extra factor.

    **Non-nested models**: \(z = (\hat\delta^2_1 - \hat\delta^2_2) / \mathrm{se}\) with the influence
    function \(\phi_t = 2\xi'(e_t - e) - ((\xi'R_t)^2 - \delta^2)\), where \(e_t = R_t m_t - q\), \(e\)
    its mean and \(\xi = G^{-1}e\), and ``lags`` Newey-West lags. \(z\) is standard normal when at least
    one model is misspecified and the models do not overlap with equal distances (Kan and Robotti test
    those cases first; this function does not). A positive statistic means the first model has the
    larger distance, that is, prices the assets worse.
    The p-value is from the fixed-b distribution of Kiefer and Vogelsang (2005) for the Newey-West lags used,
    which over-rejects less than the limit; ``fixed_b=False`` gives the limit.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> test = apt.hj_distance_test(1 + portfolios, factors[:, :1], factors)  # gross returns
    >>> print(f"{test.statistic:.2f}, p = {test.pvalue:.3f}")
    4.48, p = 0.111
    ```
    """
    test_assets, factors1, factors2 = _common_periods(test_assets, factors1, factors2, dropna)
    f1, f2, r = _pair_models(test_assets, factors1, factors2, lags, dropna)
    larger, extra = _nesting(f1, f2, "HJ distance")
    fits = [  # lags only where a covariance is used: the weights and estimates do not depend on them
        hj_distance(
            test_assets, f, prices=prices, lags=lags if larger == i else 0, dropna=dropna, bootstrap=0
        )
        for i, f in enumerate((factors1, factors2), 1)
    ]
    if larger:
        res = fits[larger - 1]
        idx = np.flatnonzero(extra) + 1
        return _wald(
            res.params[idx],
            res.cov["misspecification_robust"][np.ix_(idx, idx)],
            "Nested HJ distance test",
            "the extra factors have zero SDF coefficients: the models have the same HJ distance",
        )
    q = np.ones(r.shape[1]) if prices is None else as_matrix(np.asarray(prices), "prices").ravel()
    (v1, h1), (v2, h2) = (_hj_influence(r, f, q, fit.params) for f, fit in zip((f1, f2), fits, strict=True))
    return _z(
        v1,
        v2,
        h1,
        h2,
        lags,
        "Non-nested HJ distance test",
        "the two models have the same HJ distance",
        "both SDFs price the assets exactly",
    )


@dataclass(frozen=True, eq=False)
class ModelComparisonResult(Result):
    """Several factor models evaluated on the same test assets and periods.

    ``names`` are the models, ``n_factors`` their numbers of factors and ``n_assets`` the number of test
    assets. ``alphas``, ``grs``, ``fama_macbeth`` and ``hj_distance`` hold each model's result of the
    function of that name, by model name, or the reason as text when it could not run; ``hj_distance`` is
    empty without ``risk_free``.
    ``sharpe_ratios`` are the highest Sharpe ratios per period that each model's factors attain in
    the sample. ``to_frame()`` gives the statistics side by side. ``lags`` is ``"auto"`` when that option
    chose different numbers for the results, each of which holds its own.
    """

    names: list[str]
    n_factors: list[int]
    n_assets: int
    alphas: dict[str, AlphaResult | str]
    grs: dict[str, TestResult | str]
    fama_macbeth: dict[str, TwoPassResult | str]
    hj_distance: dict[str, HJResult | str]
    sharpe_ratios: Array
    nobs: int | None = None
    n_dropped: int = 0
    lags: int | str | None = None

    def _columns(self) -> dict[str, list[float]]:
        def column(results: dict[str, Any], attribute: str) -> list[float]:
            values = (getattr(results[n], attribute, None) for n in self.names)  # None: text, or undefined
            return [np.nan if v is None else float(v) for v in values]

        out = {
            "grs": column(self.grs, "statistic"),
            "grs_pvalue": column(self.grs, "pvalue"),
            "mean_absolute_alpha": column(self.alphas, "mean_absolute_alpha"),
            "relative_mean_absolute_alpha": column(self.alphas, "relative_mean_absolute_alpha"),
            "unexplained_share": column(self.alphas, "unexplained_share"),
            "mean_rsquared": column(self.alphas, "mean_rsquared"),
            "sharpe_ratio": [float(v) for v in self.sharpe_ratios],
            "rsquared": column(self.fama_macbeth, "rsquared"),
        }
        if self.hj_distance:
            out["hj_distance"] = column(self.hj_distance, "distance")
        return out

    def to_frame(self) -> Any:
        """One row per model as a pandas DataFrame (needs pandas): ``n_factors``, the GRS statistic and
        p-value, the Fama-French statistics of ``AlphaResult``, the factors' highest Sharpe ratio, the
        cross-sectional R-squared of ``fama_macbeth`` (``rsquared``) and, with ``risk_free``, the HJ
        distance. A statistic that could not be computed is NaN."""
        return pandas_module().DataFrame({"n_factors": self.n_factors, **self._columns()}, index=self.names)

    def summary(self) -> str:
        """A text table with one row per model."""
        heads = ["GRS", "p", "A|a|", "A|a|/A|r|", "unexpl.", "TS R^2", "Sharpe", "CS R^2", "HJ dist."]
        columns = list(self._columns().values())
        width = max(len(n) for n in [*self.names, "model"]) + 2
        lines = [
            f"Factor models on the same {self.n_assets} test assets, T = {self._periods()}",
            f"{'model':{width}s}{'K':>3s}" + "".join(f"{h:>11s}" for h in heads[: len(columns)]),
        ]
        for i, (name, k) in enumerate(zip(self.names, self.n_factors, strict=True)):
            cells = ("n/a" if np.isnan(c[i]) else f"{c[i]:.4g}" for c in columns)
            lines.append(f"{name:{width}s}{k:3d}" + "".join(f"{c:>11s}" for c in cells))
        lines.append(
            "A|a|: mean absolute alpha; A|r|: that of the mean returns less their average;\n"
            "unexpl.: share of their variance unexplained, less sampling error (can be outside 0 to 1);\n"
            "Sharpe: the highest any mix of the factors attains, per period"
        )
        return "\n".join(lines)


@with_sample
def compare_models(
    test_assets: ArrayLike,
    models: Mapping[str, ArrayLike],
    *,
    risk_free: ArrayLike | None = None,
    lags: Lags = 0,
    dropna: bool = False,
) -> ModelComparisonResult:
    """Evaluate several factor models side by side on the same test assets and periods.

    ``models`` maps a name to the factors of that model, for example
    ``{"CAPM": f[["Mkt-RF"]], "FF3": f[["Mkt-RF", "SMB", "HML"]]}``. For each model the result holds
    ``alphas``, ``grs`` and ``fama_macbeth`` (OLS weights) and, given ``risk_free``, ``hj_distance`` with
    gross returns formed as in ``evaluate``. Returns are excess returns. ``lags`` applies to the
    standard errors. With ``dropna`` a period missing in any model is dropped for all of them, so the
    statistics are comparable.

    The table describes the models; it does not test which is better. A larger model has the higher
    Sharpe ratio and R-squared in any sample. To test a difference use ``sharpe_model_test``,
    ``rsquared_test`` or ``hj_distance_test`` on two models.

    The alphas, GRS and Sharpe ratios judge a model of traded factors (excess returns) only: with a
    factor that is not a return, such as consumption growth, the model does not imply zero intercepts,
    so compare such models by ``fama_macbeth`` and ``hj_distance``.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> models = {"CAPM": factors[:, :1], "three factors": factors}
    >>> print(apt.compare_models(portfolios, models))
    Factor models on the same 10 test assets, T = 240
    model            K        GRS          p       A|a|  A|a|/A|r|    unexpl.     TS R^2     Sharpe     CS R^2
    CAPM             1      1.474     0.1502    0.01127      5.804      33.42     0.2887    0.03985     0.2759
    three factors    3     0.8694     0.5627  0.0009635     0.4962   -0.09714     0.9204     0.2066     0.8628
    A|a|: mean absolute alpha; A|r|: that of the mean returns less their average;
    unexpl.: share of their variance unexplained, less sampling error (can be outside 0 to 1);
    Sharpe: the highest any mix of the factors attains, per period
    ```
    """
    if not isinstance(models, Mapping):
        raise TypeError("models must map a name to the factors of each model, as in {'CAPM': market}")
    if not models:
        raise ValueError("models is empty")
    check_lags(lags)
    names = [str(n) for n in models]
    check_unique(names, "models")
    panels: list[Any] = list(models.values())
    labels = [f"factors of {n!r}" for n in names]
    arrays = [same_periods(f, test_assets, n, "test_assets")[0] for f, n in zip(panels, labels, strict=True)]
    check_same_indexes([*zip(panels, labels, strict=True), (risk_free, "risk_free")])
    rf = None if risk_free is None else risk_free_column(risk_free, test_assets, panels[0])
    every = np.hstack([*arrays, *([] if rf is None else [rf])])
    assets: Any = test_assets
    if dropna:
        paired(every, test_assets, "the factors (and risk_free)", "test_assets", dropna)
        keep = np.isfinite(np.hstack([every, as_panel(test_assets, "test_assets")])).all(axis=1)
        assets, panels = select_rows(assets, keep), [select_rows(f, keep) for f in panels]
        rf = None if rf is None else rf[keep]
    elif rf is not None:
        as_matrix(rf, "risk_free")
    check_lags_below(lags, as_panel(assets, "test_assets").shape[0])
    sharpe = []
    for f, label in zip(panels, labels, strict=True):
        x, _ = paired(f, assets, label, "test_assets")
        check_regressors(x, label, f)
        sharpe.append(float(np.sqrt(_sharpe_influence(x)[0])))
    gross = None if rf is None else 1.0 + as_panel(assets, "test_assets") + rf
    by_name = dict(zip(names, panels, strict=True))
    series = {n: value_or_reason(partial(alphas, assets, f, lags=lags)) for n, f in by_name.items()}
    two_pass = {n: value_or_reason(partial(fama_macbeth, assets, f, lags=lags)) for n, f in by_name.items()}
    distances = {}
    if gross is not None:  # seeded, for the same table each time
        distances = {
            n: value_or_reason(partial(hj_distance, gross, f, lags=lags, rng=0)) for n, f in by_name.items()
        }
    return ModelComparisonResult(
        names=names,
        n_factors=[a.shape[1] for a in arrays],
        n_assets=as_panel(assets, "test_assets").shape[1],
        alphas=series,
        grs={n: value_or_reason(partial(grs, assets, f)) for n, f in by_name.items()},
        fama_macbeth=two_pass,
        hj_distance=distances,
        sharpe_ratios=np.array(sharpe),
        lags=common_lags(lags, [*series.values(), *two_pass.values(), *distances.values()]),
    )
