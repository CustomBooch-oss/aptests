"""One call that runs the standard checks of a factor model and collects them in one report."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from . import _bootstrap
from ._common import Lags, TestResult, check_lags, check_regressors, check_same_index, paired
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
    bayes_alpha_test: BayesAlphaResult | str
    beta_test: tuple[TestResult, ...] | str
    rank_test: TestResult | str
    fama_macbeth: TwoPassResult | str
    hj_distance: HJResult | str

    def summary(self) -> str:
        """A text report of every test."""

        def show(x: object, test: str) -> str:
            return f"  {test} not run: {x}" if isinstance(x, str) else f"  {x}"

        b = self.bayes_alpha_test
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
        betas = self.beta_test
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
        hj = self.hj_distance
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
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    risk_free: ArrayLike | None = None,
    lags: Lags = 0,
    dropna: bool = False,
    bootstrap: int = 0,
    rng: int | Generator | None = None,
) -> Evaluation:
    """Run the standard checks of a factor model on a set of test assets, and report them together.

    ``test_assets`` and ``factors`` are excess returns (non-traded factors work, but then the alpha
    tests do not test the model). The report holds:

    - alpha tests: ``grs``, ``pesaran_yamagata`` and ``bayes_alpha_test`` with its default prior;
    - identification: ``beta_test`` for each factor and ``rank_test``;
    - ``fama_macbeth`` risk premia with every standard error type;
    - ``hj_distance``, only if ``risk_free`` (the per-period risk-free rate, in the same units) is
      given, since it needs gross returns: ``1 + test_assets + risk_free``.

    ``lags`` goes to the tests with Newey-West errors (``rank_test``, ``fama_macbeth``,
    ``hj_distance``), and ``bootstrap`` and ``rng`` to ``rank_test`` and ``hj_distance``. A test
    that cannot run on these data (for example GRS with more assets than periods) is reported with
    the reason instead of a result. Call ``summary()`` on the result for a text report.
    """
    check_lags(lags)
    _bootstrap.check_draws(bootstrap)
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    check_regressors(f, "factors")
    if risk_free is None:
        hj: HJResult | str = "pass risk_free, as it needs gross returns"
    else:
        check_same_index(test_assets, risk_free, "test_assets", "risk_free")
        rf = np.asarray(risk_free, dtype=np.float64)
        excess = np.asarray(test_assets, dtype=np.float64)
        if rf.size != excess.shape[0] or (rf.ndim == 2 and 1 not in rf.shape) or rf.ndim > 2:
            raise ValueError(
                f"risk_free must be one rate per period ({excess.shape[0]}); got shape {rf.shape}"
            )
        gross = 1.0 + excess.reshape(excess.shape[0], -1) + rf.reshape(-1, 1)
        hj = _run(lambda: hj_distance(gross, factors, lags=lags, dropna=dropna, bootstrap=bootstrap, rng=rng))
    return Evaluation(
        nobs=f.shape[0],
        n_factors=f.shape[1],
        n_assets=r.shape[1],
        grs=_run(lambda: grs(test_assets, factors, dropna=dropna)),
        pesaran_yamagata=_run(lambda: pesaran_yamagata(test_assets, factors, dropna=dropna)),
        bayes_alpha_test=_run(lambda: bayes_alpha_test(test_assets, factors, dropna=dropna)),
        beta_test=_run(lambda: beta_test(test_assets, factors, dropna=dropna)),
        rank_test=_run(
            lambda: rank_test(test_assets, factors, lags=lags, dropna=dropna, bootstrap=bootstrap, rng=rng)
        ),
        fama_macbeth=_run(lambda: fama_macbeth(test_assets, factors, lags=lags, dropna=dropna)),
        hj_distance=hj,
    )
