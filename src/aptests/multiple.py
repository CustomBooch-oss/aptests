"""Adjusting p-values for testing many factors or strategies."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._common import Array, TestResult, as_numbers, pandas_module

__all__ = ["adjust_pvalues", "tests_frame"]


def adjust_pvalues(
    pvalues: ArrayLike, *, method: Literal["bonferroni", "holm", "bh", "by"] = "holm"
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
    order = np.argsort(flat)
    s, rank = flat[order], np.arange(1, m + 1)
    if method == "bonferroni":
        adj = m * s
    elif method == "holm":
        adj = np.maximum.accumulate((m - rank + 1) * s)
    elif method in ("bh", "by"):
        c = np.sum(1.0 / rank) if method == "by" else 1.0
        adj = np.minimum.accumulate((c * m / rank * s)[::-1])[::-1]
    else:
        raise ValueError(f"unknown method {method!r}; use 'bonferroni', 'holm', 'bh' or 'by'")
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out.reshape(p.shape)


def tests_frame(
    *results: TestResult | tuple[TestResult, ...],
    method: Literal["bonferroni", "holm", "bh", "by"] | None = None,
) -> Any:
    """Several test results as one pandas DataFrame, a row per test (needs pandas).

    Give ``TestResult`` objects and the tuples that functions such as ``beta_test`` and ``step_down``
    return. The columns are the fields of ``TestResult``. With ``method`` the column
    ``adjusted_pvalues`` is added: ``adjust_pvalues`` applied to all the tests in the table as one
    family.
    """
    tests = [t for res in results for t in (res if isinstance(res, tuple) else (res,))]
    if not tests or not all(isinstance(t, TestResult) for t in tests):
        hint = (
            " as separate arguments: tests_frame(*results)"
            if any(isinstance(x, list) for x in results)
            else ""
        )
        raise TypeError(f"tests_frame takes TestResult objects and tuples of them{hint}")
    frame = pandas_module("tests_frame").DataFrame([vars(t) for t in tests])
    if method is not None:
        frame.insert(3, "adjusted_pvalues", adjust_pvalues(frame["pvalue"], method=method))
    return frame
