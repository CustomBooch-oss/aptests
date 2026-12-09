"""One call that runs the standard checks of a factor model and collects them in one report."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from numpy.typing import ArrayLike

from ._common import TestResult, paired
from .bayes import BayesAlphaResult, bayes_alpha_test
from .identification import beta_test, rank_test
from .sdf import HJResult, hj_distance
from .spanning import grs, pesaran_yamagata
from .two_pass import TwoPassResult, fama_macbeth

__all__ = ["Evaluation", "evaluate"]

R = TypeVar("R")


@dataclass(frozen=True)
class Evaluation:
    """Results of ``evaluate``. A test that could not run on these data holds the reason as a string."""

    nobs: int
    n_factors: int
    n_assets: int
    grs: TestResult | str
    pesaran_yamagata: TestResult | str
    bayes: BayesAlphaResult | str
    beta_tests: tuple[TestResult, ...] | str
    rank_test: TestResult | str
    fama_macbeth: TwoPassResult | str
    hj: HJResult | str

    def summary(self) -> str:
        """A text report of every test."""

        def show(x: object, test: str) -> str:
            return f"  {test} not run: {x}" if isinstance(x, str) else f"  {x}"

        b = self.bayes
        bayes = (
            show(b, "Barillas-Shanken")
            if isinstance(b, str)
            else f"  Barillas-Shanken: P(alpha = 0) = {b.posterior_null:.3g}, BF = {b.bayes_factor:.3g}"
        )
        lines = [
            f"Model evaluation: {self.n_factors} factors, {self.n_assets} test assets, {self.nobs} periods",
            "",
            "Do the factors price the test assets (alpha = 0)?",
            show(self.grs, "GRS"),
            show(self.pesaran_yamagata, "Pesaran-Yamagata"),
            bayes,
            "",
            "Are the risk premia identified?",
        ]
        betas = self.beta_tests
        lines += [show(betas, "beta test")] if isinstance(betas, str) else [f"  {b}" for b in betas]
        lines += [
            show(self.rank_test, "rank test"),
            "",
            "Risk premia (Fama-MacBeth; t-statistics by standard error type)",
        ]
        fm = self.fama_macbeth
        lines += (
            [show(fm, "Fama-MacBeth")]
            if isinstance(fm, str)
            else ["  " + line for line in fm.summary().splitlines()]
        )
        lines += ["", "Hansen-Jagannathan distance"]
        hj = self.hj
        lines += (
            [show(hj, "HJ distance")]
            if isinstance(hj, str)
            else ["  " + line for line in hj.summary().splitlines()]
        )
        return "\n".join(lines)


def _run(fn: Callable[[], R]) -> R | str:
    try:
        return fn()
    except (ValueError, np.linalg.LinAlgError) as exc:
        return str(exc)


def evaluate(
    factors: ArrayLike,
    test_assets: ArrayLike,
    risk_free: ArrayLike | None = None,
    lags: int = 0,
    bootstrap: int = 0,
    seed: int | None = None,
    dropna: bool = False,
) -> Evaluation:
    """Run the standard checks of a factor model on a set of test assets, and report them together.

    ``factors`` and ``test_assets`` are excess returns (non-traded factors work, but then the alpha
    tests do not test the model). The report holds:

    - alpha tests: ``grs``, ``pesaran_yamagata`` and ``bayes_alpha_test`` with its default prior;
    - identification: ``beta_test`` for each factor and ``rank_test``;
    - ``fama_macbeth`` risk premia with every standard error type;
    - ``hj_distance``, only if ``risk_free`` (the per-period risk-free rate, in the same units) is
      given, since it needs gross returns: ``1 + test_assets + risk_free``.

    ``lags`` goes to the tests with Newey-West errors (``rank_test``, ``fama_macbeth``,
    ``hj_distance``), and ``bootstrap`` and ``seed`` to ``rank_test`` and ``hj_distance``. A test
    that cannot run on these data (for example GRS with more assets than periods) is reported with
    the reason instead of a result. Call ``summary()`` on the result for a text report.
    """
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    if risk_free is None:
        hj: HJResult | str = "pass risk_free, as it needs gross returns"
    else:
        rf = np.asarray(risk_free, dtype=np.float64).reshape(-1, 1)
        gross = 1.0 + np.asarray(test_assets, dtype=np.float64).reshape(rf.shape[0], -1) + rf
        hj = _run(
            lambda: hj_distance(factors, gross, lags=lags, dropna=dropna, bootstrap=bootstrap, seed=seed)
        )
    return Evaluation(
        nobs=f.shape[0],
        n_factors=f.shape[1],
        n_assets=r.shape[1],
        grs=_run(lambda: grs(factors, test_assets, dropna=dropna)),
        pesaran_yamagata=_run(lambda: pesaran_yamagata(factors, test_assets, dropna=dropna)),
        bayes=_run(lambda: bayes_alpha_test(factors, test_assets, dropna=dropna)),
        beta_tests=_run(lambda: beta_test(factors, test_assets, dropna=dropna)),
        rank_test=_run(
            lambda: rank_test(factors, test_assets, lags=lags, dropna=dropna, bootstrap=bootstrap, seed=seed)
        ),
        fama_macbeth=_run(lambda: fama_macbeth(factors, test_assets, lags=lags, dropna=dropna)),
        hj=hj,
    )
