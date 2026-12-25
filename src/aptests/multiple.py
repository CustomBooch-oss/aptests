"""Adjusting p-values for testing many factors or strategies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from . import _bootstrap
from ._base import Array, Lags, check_integer, check_lags, check_level, pandas_module
from ._inputs import (
    as_numbers,
    check_assets,
    check_regressors,
    check_returns,
    check_unique,
    column_names,
    paired,
)
from ._regression import ols
from ._results import Result, TestResult, shortened
from ._sample import with_sample

__all__ = ["RomanoWolfResult", "adjust_pvalues", "romano_wolf", "tests_frame"]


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
    >>> tests = apt.grs(portfolios, factors), apt.pesaran_cd(portfolios, factors)
    >>> table = apt.tests_frame(*tests, method="holm")
    >>> print(table[["name", "pvalue", "adjusted_pvalues"]].round(3))
             name  pvalue  adjusted_pvalues
    0         GRS   0.563               1.0
    1  Pesaran CD   0.964               1.0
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
    (``"auto"``: the length by Politis and White 2004), and compares \(t_i = \hat\alpha_i / s_i\) with
    \(t^*_i = (\hat\alpha^*_i - \hat\alpha_i) / s^*_i\). With the statistics in descending order, the p-value
    of the j-th is the share of draws in which the largest \(t^*\) from the j-th on reaches it, and at least
    that of the one before (Romano and Wolf 2016). ``alternative="greater"`` looks for positive alphas
    only, which suits strategies.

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
    _bootstrap.check_draws(bootstrap)
    if bootstrap == 0:
        raise ValueError("romano_wolf is a bootstrap test and needs at least 99 draws; 999 is common")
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
    rows = _bootstrap.block_indices(t, bootstrap, lags, np.random.default_rng(rng), k + 3)
    draws = np.vstack([tstats(w, np.zeros(n)) for w in rows.counts()])
    stat, draws = (np.abs(real), np.abs(draws)) if alternative == "two-sided" else (real, draws)
    order = np.argsort(-stat, kind="stable")
    largest = np.maximum.accumulate(draws[:, order[::-1]], axis=1)[:, ::-1]  # among the j-th and those after
    p = np.empty(n)
    p[order] = np.maximum.accumulate((1 + (largest >= stat[order]).sum(axis=0)) / (bootstrap + 1))
    single = (1 + (draws >= stat).sum(axis=0)) / (bootstrap + 1)
    return RomanoWolfResult(names, alpha, real, p, single, alternative, bootstrap)
