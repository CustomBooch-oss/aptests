"""Adjusting p-values for testing many factors or strategies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from . import _bootstrap
from ._base import Array, Lags, check_flag, check_integer, check_lags, check_level, pandas_module
from ._hac import shared_inflation
from ._inputs import (
    as_numbers,
    check_assets,
    check_regressors,
    check_returns,
    check_unique,
    column_labels,
    column_names,
    paired,
    unbalanced_panels,
)
from ._regression import (
    common_components,
    masked_common_components,
    masked_components,
    ols,
    thin_svd,
    weighted_components,
)
from ._results import Result, TestResult, shortened
from ._sample import with_sample

__all__ = [
    "GiglioLiaoXiuResult",
    "RomanoWolfResult",
    "adjust_pvalues",
    "giglio_liao_xiu",
    "romano_wolf",
    "tests_frame",
]


def adjust_pvalues(
    pvalues: ArrayLike,
    *,
    method: Literal["bonferroni", "holm", "bh", "by"] = "holm",
    n_tests: int | None = None,
) -> Array:
    r"""Adjust p-values for multiple testing; reject where the adjusted p-value is below the level.

    - ``"bonferroni"``: \(\min(1, M p_i)\). Controls the family-wise error rate (the chance of
      any false rejection).
    - ``"holm"``: Holm (1979) step-down. Controls the family-wise error rate like Bonferroni and
      rejects at least as often, so prefer it.
    - ``"bh"``: Benjamini and Hochberg (1995). Controls the false discovery rate (the expected
      share of false rejections among rejections) for independent or positively dependent tests.
    - ``"by"``: Benjamini and Yekutieli (2001). Controls the false discovery rate under any
      dependence, at the cost of power. Harvey, Liu and Zhu (2016) use it for the factor zoo.

    ``pvalues`` can have any shape; the adjustment treats all of its entries as one family.
    ``n_tests`` is the number of tests that were run when ``pvalues`` holds only the best of them: a signal
    kept after 200 were tried needs ``n_tests=200``. The adjusted p-values are those of the full family
    when every test left out has a larger p-value than those given (for ``"bh"`` and ``"by"``, at most too
    large).

    ```pycon
    >>> import aptests as apt
    >>> pvalues = [0.001, 0.012, 0.03, 0.2]
    >>> print(apt.adjust_pvalues(pvalues).round(3))
    [0.004 0.036 0.06  0.2  ]
    >>> print(apt.adjust_pvalues(pvalues, n_tests=20).round(3))  # the best 4 of 20 tests
    [0.02  0.228 0.54  1.   ]
    ```
    """
    if any(isinstance(x, TestResult) for x in np.atleast_1d(np.asarray(pvalues, dtype=object)).ravel()):
        raise TypeError(
            "pvalues must be numbers; for test results use tests_frame(*results, method=...) or .pvalue"
        )
    p = as_numbers(pvalues, "pvalues")
    if p.size and np.isnan(p).any():
        raise ValueError(f"pvalues has {int(np.isnan(p).sum())} NaN values; drop them first")
    if p.size == 0 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("pvalues must be a non-empty array of numbers between 0 and 1")
    flat, m = p.ravel(), p.size
    if n_tests is not None:
        if check_integer(n_tests, "n_tests", 1) < m:
            raise ValueError(f"n_tests must be at least the {m} p-values given; got {n_tests}")
        m = int(n_tests)
    order = np.argsort(flat)
    s, rank = flat[order], np.arange(1, p.size + 1)
    if method == "bonferroni":
        adj = m * s
    elif method == "holm":
        adj = np.maximum.accumulate((m - rank + 1) * s)
    elif method in ("bh", "by"):
        c = np.sum(1.0 / np.arange(1, m + 1)) if method == "by" else 1.0
        adj = np.minimum.accumulate((c * m / rank * s)[::-1])[::-1]
    else:
        raise ValueError(f"unknown method {method!r}; use 'bonferroni', 'holm', 'bh' or 'by'")
    out = np.empty(p.size)
    out[order] = np.minimum(adj, 1.0)
    return out.reshape(p.shape)


def tests_frame(
    *results: TestResult | tuple[TestResult, ...],
    names: Sequence[str] | None = None,
    method: Literal["bonferroni", "holm", "bh", "by"] | None = None,
) -> Any:
    """Several test results as one pandas DataFrame, a row per test (needs pandas).

    Give ``TestResult`` objects and the tuples that functions such as ``beta_test`` and ``step_down``
    return. The columns are the fields of ``TestResult``. With ``method`` the column
    ``adjusted_pvalues`` is added: ``adjust_pvalues`` applied to all the tests in the table as one
    family. ``names``, one per test, become the row labels, as for the same test on several models.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> tests = apt.grs(portfolios, factors), apt.pesaran_cd(portfolios, factors, rng=0)
    >>> table = apt.tests_frame(*tests, method="holm")
    >>> print(table[["name", "pvalue", "adjusted_pvalues"]].round(3))
                    name  pvalue  adjusted_pvalues
    0                GRS   0.563               1.0
    1  Robust Pesaran CD   0.967               1.0
    ```
    """
    tests = [t for res in results for t in (res if isinstance(res, tuple) else (res,))]
    if not tests or not all(isinstance(t, TestResult) for t in tests):
        hint = (
            " as separate arguments: tests_frame(*results)"
            if any(isinstance(x, list) for x in results)
            else "; this result has its own table, to_frame()"
            if any(hasattr(x, "to_frame") for x in results)
            else ""
        )
        raise TypeError(f"tests_frame takes TestResult objects and tuples of them{hint}")
    if names is not None and (isinstance(names, str) or len(names) != len(tests)):
        raise ValueError(f"names must hold one label for each of the {len(tests)} tests")
    frame = pandas_module("tests_frame").DataFrame([vars(t) for t in tests], index=names)
    if method is not None:
        frame.insert(3, "adjusted_pvalues", adjust_pvalues(frame["pvalue"], method=method))
    return frame


@dataclass(frozen=True, eq=False)
class RomanoWolfResult(Result):
    """Alphas with p-values that allow for testing all of them (``romano_wolf``).

    ``pvalues`` are the step-down p-values: reject where they are at most 0.05 and the chance of one or
    more false rejections in the whole family is at most 5%. ``single_pvalues`` are the bootstrap p-values
    of each alpha on its own. ``tstats`` uses the classical standard errors.
    """

    names: list[str]
    alphas: Array
    tstats: Array
    pvalues: Array
    single_pvalues: Array
    alternative: str
    n_draws: int
    nobs: int | None = None
    n_dropped: int = 0
    lags: int | str | None = None

    def rejected(self, confidence_level: float = 0.95) -> list[str]:
        """The names whose alpha differs from zero at this family-wise level."""
        check_level(confidence_level)
        # 1 - 0.9 is a little below 0.1
        return [n for n, p in zip(self.names, self.pvalues, strict=True) if p <= 1 - confidence_level + 1e-12]

    def to_frame(self) -> Any:
        """One row per test asset as a pandas DataFrame (needs pandas)."""
        columns = ("alphas", "tstats", "single_pvalues", "pvalues")
        return pandas_module().DataFrame({c: getattr(self, c) for c in columns}, index=self.names)

    def summary(self) -> str:
        """A text table of the alphas; of many, those with the smallest p-values."""
        width = max(len(n) for n in self.names) + 2
        rows = [
            f"{n:{width}s}{a:12.4g}{t:8.2f}{p1:12.3g}{p:12.3g}"
            for n, a, t, p1, p in zip(
                self.names, self.alphas, self.tstats, self.single_pvalues, self.pvalues, strict=True
            )
        ]
        size = np.abs(self.tstats) if self.alternative == "two-sided" else self.tstats
        return "\n".join(
            [
                f"Romano-Wolf step-down test of {len(self.names)} alphas ({self.alternative}, "
                f"{self.n_draws} draws), T = {self._periods()}",
                f"{'':{width}s}{'alpha':>12s}{'t':>8s}{'single p':>12s}{'p':>12s}",
                *shortened(rows, size),
                f"{len(self.rejected())} rejected with a family-wise error rate of 5%",
            ]
        )


@with_sample
def romano_wolf(
    test_assets: ArrayLike,
    factors: ArrayLike | None,
    *,
    alternative: Literal["two-sided", "greater"] = "two-sided",
    lags: Lags = 0,
    dropna: bool = False,
    bootstrap: int = 999,
    rng: int | np.random.Generator | None = None,
) -> RomanoWolfResult:
    r"""Which of many alphas differ from zero, allowing for testing them all (Romano and Wolf 2005).

    The test assets can be the long-short portfolios of hundreds of signals; ``factors=None`` tests their
    means instead of their alphas. The best of many t-statistics is large by chance. The test compares
    each with the bootstrap distribution of the largest among those not yet rejected, so that the chance
    of one or more false rejections stays near the level whatever the correlation between the test
    assets. It therefore finds more than Holm's adjustment (``adjust_pvalues``) when they are correlated.

    The bootstrap resamples periods of returns and factors together, in circular blocks of ``lags + 1``
    (``"auto"``: the length by Politis and White 2004 for the regressions' residuals), and compares
    \(t_i = \hat\alpha_i / s_i\) with \(t^*_i = (\hat\alpha^*_i - \hat\alpha_i) / s^*_i\). With the
    statistics in descending order, the p-value of the j-th is the share of draws in which the largest
    \(t^*\) from the j-th on reaches it, and at least that of the one before (Romano and Wolf 2016).
    ``alternative="greater"`` looks for positive alphas only, which suits strategies.

    Without ``lags`` the periods count as independent, so set them when the residuals are autocorrelated. With
    an autocorrelation of 0.1, 0.2 and 0.3, a true model gave one or more false rejections 12%, 21% and 33%
    of the time at the 5% level (T = 240, 10 assets), and 8%, 8% and 9% with ``lags="auto"``.

    The p-values cover the test assets given. Signals that were tried and left out count as well: include
    them all, or use ``adjust_pvalues(..., n_tests=...)``. No p-value is below 1 / (``bootstrap`` + 1), so
    1% needs at least 99 draws whatever the number of test assets.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> portfolios[:, 0] += 0.01  # one portfolio is mispriced by 1% a month
    >>> print(apt.romano_wolf(portfolios, factors, rng=0))
    Romano-Wolf step-down test of 10 alphas (two-sided, 999 draws), T = 240
                    alpha       t    single p           p
    asset_0      0.009558    6.84       0.001       0.001
    asset_1    -0.0003024   -0.23       0.816       0.991
    asset_2    -0.0002725   -0.21       0.833       0.991
    asset_3     -0.002271   -1.74       0.099       0.589
    asset_4     -0.000765   -0.55       0.599       0.988
    asset_5     -0.001245   -0.88       0.439        0.95
    asset_6     -0.001904   -1.50        0.14        0.73
    asset_7      0.001509    1.20       0.219       0.852
    asset_8     0.0006888    0.52       0.609       0.988
    asset_9     -0.000235   -0.19       0.844       0.991
    1 rejected with a family-wise error rate of 5%
    ```
    """
    _bootstrap.check_draws(bootstrap, "romano_wolf")
    if alternative not in ("two-sided", "greater"):
        raise ValueError(f"alternative must be 'two-sided' or 'greater', got {alternative!r}")
    check_lags(lags)
    given = np.zeros((len(as_numbers(test_assets, "test_assets")), 1)) if factors is None else factors
    f, r = paired(given, test_assets, "factors", "test_assets", dropna)
    f = f[:, :0] if factors is None else f
    t, k, n = len(f), f.shape[1], r.shape[1]
    names = column_names(test_assets, n, "asset")
    check_unique(names, "test_assets")
    if t < k + 3:
        raise ValueError(f"romano_wolf needs T >= K + 3 periods; got T={t}, K={k}")
    if k:
        check_regressors(f, "factors", factors)
        check_assets(f, r, "test_assets", "factors", test_assets, joint=False)
    else:
        check_returns(r, "test_assets", test_assets, joint=False)
    alpha, _, e = ols(f, r)
    fc = f - f.mean(axis=0)
    x = np.column_stack([np.ones(t), fc / fc.std(axis=0)])
    size = e.std(axis=0)
    e = e / size
    # the intercept at factors of zero, not at their means
    at = np.concatenate([[1.0], -f.mean(axis=0) / fc.std(axis=0)])

    def tstats(w: Array, shift: Array) -> Array:
        """t-statistics of the intercepts of ``shift + e`` in each resample (draws x N), in which period ``s``
        is ``w[:, s]`` times."""
        xx = np.einsum("bt,ti,tj->bij", w, x, x, optimize=True)
        if (np.linalg.eigvalsh(xx)[:, 0] <= 1e-10 * t).any():
            raise ValueError(_bootstrap.DEGENERATE)
        xe = np.stack([w @ (x[:, [i]] * e) for i in range(k + 1)], axis=1)  # draws x (K + 1) x N
        inverse = np.linalg.inv(xx)
        b = inverse @ xe
        rss = w @ (e * e) - (xe * b).sum(axis=1)
        if (rss <= 1e-10 * t).any():
            raise ValueError(_bootstrap.DEGENERATE)
        variance = rss / (t - k - 1) * (at @ inverse @ at)[:, None]
        out: Array = (shift + at @ b) / np.sqrt(variance)
        return out

    lags = _bootstrap.auto_lags(lags, bootstrap, e)
    real = tstats(np.ones((1, t)), alpha / size)[0]
    rows = _bootstrap.Resamples(t, bootstrap, lags, np.random.default_rng(rng), k + 3)
    draws = np.vstack([tstats(w, np.zeros(n)) for w in rows.counts()])
    stat, draws = (np.abs(real), np.abs(draws)) if alternative == "two-sided" else (real, draws)
    order = np.argsort(-stat, kind="stable")
    reach = stat - 1e-12 * np.maximum(np.abs(stat), 1.0)  # rounding must not decide a tie
    largest = np.maximum.accumulate(draws[:, order[::-1]], axis=1)[:, ::-1]  # among the j-th and those after
    p = np.empty(n)
    p[order] = np.maximum.accumulate((1 + (largest >= reach[order]).sum(axis=0)) / (len(draws) + 1))
    single = (1 + (draws >= reach).sum(axis=0)) / (len(draws) + 1)
    return RomanoWolfResult(names, alpha, real, p, single, alternative, bootstrap)


@dataclass(frozen=True, eq=False)
class GiglioLiaoXiuResult(Result):
    r"""Positive alphas among many, with hidden factors allowed for (``giglio_liao_xiu``).

    ``pvalues`` allow for testing all the alphas: on the list of those at most 0.05, the expected share of
    alphas that are not positive is at most about 5% (the false discovery rate). An alpha far below zero is
    screened out beforehand and has a p-value of 1; ``n_tested`` counts the others. ``single_pvalues`` are
    those of each alpha on its own, one-sided. ``components`` holds the hidden factors, one column each,
    with mean zero and variance one, the largest first; the sign is that which makes the largest loading
    positive, and means nothing. Compare them with series you know to find out what they are.
    """

    names: list[str]
    alphas: Array
    tstats: Array
    pvalues: Array
    single_pvalues: Array
    n_tested: int
    components: Array
    nobs: int | None = None
    n_dropped: int = 0
    lags: int | None = None

    @property
    def n_components(self) -> int:
        """The number of hidden factors."""
        return int(self.components.shape[1])

    def rejected(self, confidence_level: float = 0.95) -> list[str]:
        """The names with a positive alpha at this level of the false discovery rate."""
        check_level(confidence_level)
        return [n for n, p in zip(self.names, self.pvalues, strict=True) if p <= 1 - confidence_level + 1e-12]

    def to_frame(self) -> Any:
        """One row per test asset as a pandas DataFrame (needs pandas)."""
        columns = ("alphas", "tstats", "single_pvalues", "pvalues")
        return pandas_module().DataFrame({c: getattr(self, c) for c in columns}, index=self.names)

    def summary(self) -> str:
        """A text table of the alphas; of many, those with the largest t-statistics."""
        width = max(len(n) for n in self.names) + 2
        rows = [
            f"{n:{width}s}{a:12.4g}{t:8.2f}{p1:12.3g}{p:12.3g}"
            for n, a, t, p1, p in zip(
                self.names, self.alphas, self.tstats, self.single_pvalues, self.pvalues, strict=True
            )
        ]
        found, hidden = len(self.rejected()), self.n_components
        return "\n".join(
            [
                f"Giglio-Liao-Xiu test for positive alphas, {len(self.names)} test assets, "
                f"{hidden} hidden factor{'s' * (hidden != 1)}, T = {self._periods()}"
                + (f", autocorrelation of {self.lags} lags" if self.lags else ""),
                f"{'':{width}s}{'alpha':>12s}{'t':>8s}{'single p':>12s}{'p':>12s}",
                *shortened(rows, self.tstats),
                f"{found} positive alpha{'s' * (found != 1)} with a false discovery rate of 5%",
            ]
        )


@with_sample
def giglio_liao_xiu(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    n_components: int | None = None,
    traded: bool = True,
    unbalanced: bool = False,
    small_sample: bool = True,
    lags: int = 0,
    dropna: bool = False,
) -> GiglioLiaoXiuResult:
    r"""Which of many alphas are positive, when factors may be missing (Giglio, Liao and Xiu 2021).

    For example, which of 500 funds have skill. If the model leaves out a priced factor, every fund that
    loads on it seems to have an alpha, and no adjustment for multiple testing helps. The test finds such
    hidden factors in the funds themselves (their Algorithms 2, 5 and 7):

    1. the ``n_components`` largest principal components of the residuals of time-series regressions on the
       factors are the hidden factors; regressions on both give the loadings \(\hat\beta_o\) and
       \(\hat\beta_l\);
    2. a cross-sectional regression of the mean returns on a constant and the loadings gives the premia
       \(\hat\lambda\). With ``traded=True`` the premia of ``factors``, excess returns, are their means, and
       only those of the hidden factors are estimated;
    3. \(\hat\alpha_i = \bar r_i - \hat\beta_i'\hat\lambda\), so a common alpha of all the assets stays in;
    4. one-sided p-values; alphas with \(t_i \le -\log(\log T)\sqrt{\log N}\) are screened out, and the
       others are adjusted by Benjamini and Hochberg (1995).

    ``small_sample=False`` gives the test as the paper prints it (its Algorithms 5, 7 and 2), apart from the
    choice of ``n_components``, for returns without gaps. By default three things differ. The variance of an
    alpha is the paper's equation 18, with both terms, the first with the degrees of freedom
    \(T - K - p - 1\), whose t-distribution gives the p-value; the paper's test (equation 20) has the first
    term only, divides by T and takes the normal distribution, for large samples. With 60 periods and 200
    assets it selected 9% to 10% wrong names in simulations at a level of 5%, and the default 4% to 5%.
    ``n_components=None`` takes the number of hidden factors that stand out in the residuals, at most
    eight and possibly none (the rule behind the ``missing_factor`` of ``fama_macbeth``), and raises if more
    stand out than so many test assets allow; the paper reads it off a plot of the eigenvalues. Third,
    with hidden factors, funds more volatile than the median and turbulent periods count less in the
    search for hidden factors and in the regressions (weights of one
    over the residual variance). The loadings are estimates, too, and their noise makes premia look smaller
    than they are, as in any regression on a variable measured with error: the variance of that noise is
    subtracted, by at most half of the loadings' own variance. With 120 periods, volatilities from 0.3% to 6%
    a month and hidden factors of moderate size, 11% to 29% of the names were wrong with the paper's test and
    5% by default.

    **Autocorrelated returns**, as hedge funds with illiquid holdings often have, need ``lags``: 4 for
    monthly data. Without it, at a level of 5%, 8% of the names were wrong with residuals of autocorrelation
    0.1, 14% with 0.2 and 30% with 0.4; with it 4% to 6%, from 60 months on (7% with 0.6 and 60 months).
    ``lags`` is aptests' own addition and not a Newey-West bandwidth: what is left of each asset's returns
    is an autoregression with so many lags and a common decay after them, whose partial autocorrelations are
    shrunk towards their averages over the assets. Newey-West errors, one asset at a time, are too noisy for
    so many tests: they left 8% to 15% wrong. If the funds smooth their returns, last month's factors also
    move this month's returns: add the lagged factors to ``factors``. Even then 5% to 9% were wrong. Do not
    set more lags than needed: with few funds or short histories each adds noise.

    Try one hidden factor more: if the list changes much, do not rely on it. One too few is worse than one
    too many. A hidden factor that only a few assets load on, or that is weak and held by a fifth of them,
    may not be found, and its premium still looks like an alpha: in such designs 9% to 23% of the names
    were wrong.

    **Skill that goes with a style.** If the skilled funds also hold more of a hidden factor than the others,
    nothing in the returns tells their skill from its premium. With 10% skilled funds that loaded 0.8 more on
    it, 15% of the names were wrong and 63% of the skilled funds were found; with 30%, 21% and 46%. Given
    the factor it was 4% to 5% and over 95%: put an index of the style in ``factors``. The test needs excess
    returns of many test assets (at least 20, preferably hundreds).

    ``unbalanced=True`` is for funds that open late, close early or have gaps, marked by NaN; ``dropna`` then
    concerns the factors only. Each fund is tested on its own periods, of which it needs K + 20. Hidden
    factors and loadings come from least squares over the returns there are, in place of the paper's
    matrix completion and correction (its Algorithm 6), with a small shrinkage while the factors are
    estimated. Every period needs 20 funds, and with hidden factors 20 funds must have returns before and
    after every date. Without missing returns the result is the ordinary one. With thousands of funds, one
    hidden factor too many can take minutes. Keep the funds that closed: a list of survivors looks more
    skilled than it was.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(1)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> hidden = 0.006 + 0.03 * rng.standard_normal((240, 1))
    >>> funds = factors @ rng.uniform(0, 1, (3, 300)) + 0.015 * rng.standard_normal((240, 300))
    >>> funds += hidden @ rng.normal(0, 0.5, (1, 300))  # a priced factor that the model leaves out
    >>> funds[:, :6] += 0.006  # six funds have skill, one of which is missed
    >>> result = apt.giglio_liao_xiu(funds, factors)
    >>> print(result.n_components, result.rejected())
    1 ['asset_0', 'asset_2', 'asset_3', 'asset_4', 'asset_5']
    ```
    """
    check_flag(traded, "traded")
    if unbalanced:
        f, r, _ = unbalanced_panels(test_assets, factors, dropna)
        if np.isinf(r).any():
            raise ValueError("test_assets contains infinite values; only NaN marks a missing return")
    else:
        f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    (t, k), n = f.shape, r.shape[1]
    lags = check_integer(lags, "lags", 0, t // 4)
    if not small_sample and (lags or np.isnan(r).any()):
        raise ValueError(
            "small_sample=False is the paper's test, which has no lags; its matrix completion for missing "
            "returns is not available here"
        )
    names = column_names(test_assets, n, "asset")
    check_unique(names, "test_assets")
    if n < 20 or t < k + 20:
        raise ValueError(
            f"giglio_liao_xiu needs at least 20 test assets and K + 20 periods; got N={n}, T={t}, K={k}"
        )
    check_regressors(f, "factors", factors)
    if np.isnan(r).any():
        return _screened(names, *_alphas_with_gaps(f, r, n_components, traded, lags, test_assets))
    check_assets(f, r, "test_assets", "factors", test_assets, joint=False)
    e = ols(f, r)[2]
    sing = thin_svd(e)[1]
    distinct = int((sing > 1e-8 * sing[0]).sum())
    most = max(0, min(t - k - 11, n // 2 - k, distinct - 1))
    if n_components is None:
        p = common_components(e, k)[0]
    else:
        p = check_integer(n_components, "n_components", 0)
    if p > most:
        raise ValueError(
            f"n_components must be at most {most} here{_FOUND if n_components is None else ''}: N / 2 - K, "
            "T - K - 11 and one less than the test assets that are not combinations of others"
        )
    return _screened(names, *_alphas(f, r, np.ones(r.shape), p, traded, lags, small_sample))


_FOUND = ", and more hidden factors stand out in the residuals (use more test assets, or give n_components)"


def _alphas_with_gaps(
    f: Array, r: Array, n_components: int | None, traded: bool, lags: int, source: object
) -> tuple[Array, Array, float | Array, Array]:
    """Alphas, t-statistics, their degrees of freedom and the hidden factors when returns are missing."""
    (t, k), n = f.shape, r.shape[1]
    w = np.isfinite(r).astype(float)
    y, own, here = np.where(w > 0, r, 0.0), w.sum(axis=0), w.sum(axis=1)
    short = np.flatnonzero(own < k + 20)
    if len(short):
        first = next(iter(column_labels(source, n, short)))
        raise ValueError(
            f"{len(short)} of the {n} test assets have fewer than K + 20 = {k + 20} periods with a return, "
            f"the first is column {first}: leave them out"
        )
    if here.min() < 20:
        raise ValueError(
            f"period {int(here.argmin())} (counted from 0) has returns for {int(here.min())} test assets; at "
            "least 20 are needed in every period, so leave out the periods with fewer"
        )
    mu, sd = f.mean(axis=0), f.std(axis=0)
    x = np.hstack([np.ones((t, 1)), (f - mu) / sd])
    for i, label in enumerate(column_labels(source, n, range(n))):
        mine = w[:, i] > 0
        if np.linalg.cond(x[mine]) > 1e6:
            raise ValueError(
                f"the factors are collinear in the periods with a return of test_assets column {label}"
            )
    y = y - (y.sum(axis=0) / own) * w  # digits, if a mean is large
    mean = np.nanmean(r, axis=0)
    e = masked_components(x, y, w, 0)[2]
    spanned = (e * e).sum(axis=0) <= 1e-16 * (y * y).sum(axis=0) + 1e-24 * own * mean**2
    for label in column_labels(source, n, np.flatnonzero(spanned)):
        raise ValueError(f"test_assets column {label} is constant or an exact combination of the factors")
    most = max(0, min(int(own.min()) - k - 11, int(here.min()) // 2, n // 2 - k))
    if n_components is None:
        p = masked_common_components(x, y, w, min(most + 1, 8))
    else:
        p = check_integer(n_components, "n_components", 0)
    if p > most:
        raise ValueError(
            f"n_components must be at most {most} here{_FOUND if n_components is None else ''}: N / 2 - K, "
            "the shortest history less K + 11, and half the test assets in the period with the fewest"
        )
    before, since = w.cumsum(axis=0)[:-1], np.arange(1, t)
    need = np.minimum(np.ceil(np.minimum(since, t - since) / 3), 10)[:, None]  # fewer near the two ends
    linked = ((before >= need) & (own - before >= need)).sum(axis=1)
    if p and linked.min() < 20:
        at = int(linked.argmin())
        raise ValueError(
            f"only {int(linked[at])} test assets have {int(need[at, 0])} returns both up to period {at} "
            f"(counted from 0) and after it; at least 20 are needed to follow the hidden factors through the "
            "sample, so test the two parts separately"
        )
    least = np.full(n, t)  # pairs at the scarcest distance so far, as shared_inflation counts them
    for j in range(1, lags + 1):
        least = np.minimum(least, (w[j:] * w[:-j]).sum(axis=0))
        enough = int((least >= 10).sum())
        if enough < 20:
            apart = "1" if j == 1 else f"each of 1 to {j}"
            raise ValueError(
                f"only {enough} test assets have 10 pairs of returns {apart} apart in time, and lags={lags} "
                "needs 20: use fewer lags or, if the funds report every few periods, returns over those"
            )
    return _alphas(f, r, w, p, traded, lags)


def _alphas(
    f: Array, r: Array, w: Array, p: int, traded: bool, lags: int, small_sample: bool = True
) -> tuple[Array, Array, float | Array, Array]:
    """Alphas with ``p`` hidden factors, t-statistics, their degrees of freedom and the hidden factors;
    ``w`` is 1 where ``r`` is not missing."""
    (t, k), n = f.shape, r.shape[1]
    own, mu, sd = w.sum(axis=0), f.mean(axis=0), f.std(axis=0)
    mean = np.where(w > 0, r, 0.0).sum(axis=0) / own
    y = np.where(w > 0, r - mean, 0.0)  # digits, if a mean is large
    x = np.hstack([np.ones((t, 1)), (f - mu) / sd])
    if small_sample:
        v, slopes, u, time = weighted_components(x, y, w, p)
    else:
        (v, slopes, u), time = masked_components(x, y, w, p), np.ones((t, 1))
    sign = np.sign(slopes[np.abs(slopes[:, k + 1 :]).argmax(axis=0), np.arange(k + 1, k + 1 + p)])
    v, slopes[:, k + 1 :] = v * sign, slopes[:, k + 1 :] * sign  # else it depends on the machine
    both, df = np.hstack([x, v]), own - k - p - 1
    # the mean return if every factor had its mean over all the periods, not over the asset's own
    centre = w.T @ both / own[:, None]
    level = mean - (slopes[:, 1:] * centre[:, 1:]).sum(axis=1)
    first = k + 1 if traded else 1  # of the slopes whose premia are estimated
    b = slopes[:, first:]
    fixed = level - slopes[:, 1:first] @ (mu / sd)[: first - 1]
    design, centred = np.hstack([np.ones((n, 1)), b]), b - b.mean(axis=0)
    if b.shape[1] and np.linalg.matrix_rank(design / np.linalg.norm(design, axis=0), tol=1e-8) <= b.shape[1]:
        raise ValueError(
            "the loadings are collinear with a constant or each other, so the premia are not identified"
        )
    pairs = (both[:, :, None] * both[:, None, :]).reshape(t, -1)
    square = (n, k + p + 1, k + p + 1)
    inverse = np.linalg.inv(((w * time).T @ pairs).reshape(square))
    prices, spread = (mu / sd)[: first - 1], np.zeros((0, 0))
    alpha = fixed
    if b.shape[1]:
        # Loadings are estimated, and their noise pulls the premia towards zero: it is taken out of their
        # second moments, up to half of any combination of them.
        noise = inverse @ (((u * time) ** 2).T @ pairs).reshape(square) @ inverse
        noise = (noise * (own / df)[:, None, None]).mean(axis=0)[first:, first:]
        moment = centred.T @ centred / n
        part = float(np.linalg.eigvals(np.linalg.solve(moment, noise)).real.max())
        left = np.linalg.inv(moment - noise * min(1.0, 0.5 / part) * small_sample)
        premia, spread = left @ (centred.T @ fixed) / n, left @ moment @ left
        alpha, prices = fixed - b @ premia, np.concatenate([prices, premia])
    # alpha_i is asset i's mean less its slopes times known numbers, so a weighted sum of its returns
    known = centre + np.concatenate([[0.0], prices])
    known[:, 0] = 0.0
    weight = 1.0 / own - time * (both @ np.einsum("ijk,ik->ij", inverse, known).T)
    score = u * weight
    variance = (score**2).sum(axis=0) * own / df
    if (variance <= 1e-20 * (y * y).mean(axis=0)).any():
        raise ValueError(f"with {p} hidden factors a test asset has no residual variation left")
    if not small_sample:  # their equation 20, with the normal distribution
        return alpha, alpha / np.sqrt((score**2).sum(axis=0)), np.inf, v
    if lags:
        ratio, loss = shared_inflation(score, w, lags, df)
        variance, df = variance * ratio, df / loss
    if b.shape[1]:  # the premia are estimated from N assets
        variance = variance + alpha.var() / n * np.einsum("ij,jk,ik->i", b, spread, b)
    return alpha, alpha / np.sqrt(variance), df, v


def _screened(
    names: list[str], alpha: Array, tstats: Array, df: float | Array, v: Array
) -> GiglioLiaoXiuResult:
    """One-sided p-values, without the clearly negative alphas and adjusted for the number of the others."""
    t, n = len(v), len(alpha)
    single: Array = np.asarray(stats.t.sf(tstats, df))
    tested = tstats > -np.log(np.log(t)) * np.sqrt(np.log(n))
    pvalues = np.ones(n)
    if tested.any():
        pvalues[tested] = adjust_pvalues(single[tested], method="bh")
    return GiglioLiaoXiuResult(names, alpha, tstats, pvalues, single, int(tested.sum()), v)
