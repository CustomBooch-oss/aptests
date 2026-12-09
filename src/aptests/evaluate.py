"""One call that runs the standard checks of a factor model and collects them in one report."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from . import _bootstrap, report
from ._common import Lags, TestResult, check_lags, check_regressors, check_same_index, paired
from .bayes import BayesAlphaResult, bayes_alpha_test
from .identification import beta_test, rank_test
from .sdf import HJResult, hj_distance
from .spanning import grs, pesaran_yamagata
from .two_pass import SE_TYPES, TwoPassResult, csrt, fama_macbeth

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
    csrt: TestResult | str
    bayes_alpha_test: BayesAlphaResult | str
    beta_test: tuple[TestResult, ...] | str
    rank_test: TestResult | str
    fama_macbeth: TwoPassResult | str
    hj_distance: HJResult | str

    def _tables(self) -> list[report.Table]:
        alpha = report.results_table(
            "Do the factors price the test assets?",
            [
                ("GRS", self.grs),
                ("Pesaran-Yamagata", self.pesaran_yamagata),
                ("Shanken CSRT", self.csrt),
            ],
        )
        b = self.bayes_alpha_test
        alpha.notes.insert(
            -1,
            f"Barillas-Shanken not run: {b}"
            if isinstance(b, str)
            else f"Barillas-Shanken Bayes factor (alpha = 0 / alpha free) = {b.bayes_factor:.3g}, "
            f"posterior P(alpha = 0) = {b.posterior_null:.3g}",
        )
        betas = self.beta_test
        ident = report.results_table(
            "Are the risk premia identified?",
            ([("Beta test", betas)] if isinstance(betas, str) else [(x.name, x) for x in betas])
            + [("Kleibergen-Paap rank test", self.rank_test)],
        )
        fm = self.fama_macbeth
        if isinstance(fm, str):
            premia = report.Table("Risk premia (Fama-MacBeth)", notes=[f"Fama-MacBeth not run: {fm}"])
        else:
            premia = report.Table(
                "Risk premia (Fama-MacBeth)",
                ("Name", "Estimate", *(f"t {k}" for k in SE_TYPES)),
                [
                    (n, f"{fm.risk_premia[i]:.4g}", *(f"{fm.tstats(k)[i]:.2f}" for k in SE_TYPES))
                    for i, n in enumerate(fm.names)
                ],
                [
                    f"{fm.weighting.upper()} weights; cross-sectional R^2 = {fm.rsquared:.3f} "
                    f"(std. error {fm.rsquared_std_error:.3f}). t-statistics by standard-error type; "
                    "report misspecification_robust unless the model is believed exact."
                ],
            )
        hj = self.hj_distance
        if isinstance(hj, str):
            sdf = [report.Table("Hansen-Jagannathan distance", notes=[f"HJ distance not run: {hj}"])]
        else:
            se = hj.std_errors()
            sdf = [
                report.results_table(f"Hansen-Jagannathan distance = {hj.distance:.4f}", [("", hj.test)]),
                report.Table(
                    "SDF coefficients",
                    ("Name", "Estimate", "Std. error", "t misspecification_robust"),
                    [
                        (n, f"{v:.4g}", f"{e:.3g}", f"{v / e:.2f}")
                        for n, v, e in zip(hj.names, hj.params, se, strict=True)
                    ],
                ),
            ]
        return [alpha, ident, premia, *sdf]

    @property
    def _title(self) -> str:
        return f"Model evaluation: {self.n_factors} factors, {self.n_assets} test assets, {self.nobs} periods"

    def summary(self) -> str:
        """A text report of every test, as aligned tables."""
        return report.to_text(self._title, self._tables())

    def to_markdown(self) -> str:
        """The report as Markdown, one section per table."""
        return report.to_markdown(self._title, self._tables())

    def to_html(self) -> str:
        """The report as a standalone HTML page."""
        return report.to_html(self._title, self._tables())

    def show(self, *, color: bool | None = None) -> None:
        """Print the report; significant results are highlighted when the output is a terminal.

        ``color=None`` highlights only when standard output is a terminal and the ``NO_COLOR``
        environment variable is not set.
        """
        if color is None:
            color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        print(report.to_text(self._title, self._tables(), color=color))

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the report to ``path``: HTML for ``.html``/``.htm``, Markdown for ``.md``, text otherwise."""
        suffix = Path(path).suffix.lower()
        text = (
            self.to_html()
            if suffix in {".html", ".htm"}
            else self.to_markdown()
            if suffix == ".md"
            else self.summary() + "\n"
        )
        Path(path).write_text(text, encoding="utf-8")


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

    - alpha tests: ``grs``, ``pesaran_yamagata``, ``csrt`` and ``bayes_alpha_test`` with its default prior;
    - identification: ``beta_test`` for each factor and ``rank_test``;
    - ``fama_macbeth`` risk premia with every standard error type;
    - ``hj_distance``, only if ``risk_free`` (the per-period risk-free rate, in the same units) is
      given, since it needs gross returns: ``1 + test_assets + risk_free``.

    ``lags`` goes to the tests with Newey-West errors (``rank_test``, ``fama_macbeth``,
    ``hj_distance``), and ``bootstrap`` and ``rng`` to ``rank_test`` and ``hj_distance``. A test
    that cannot run on these data (for example GRS with more assets than periods) is reported with
    the reason instead of a result. ``show()`` prints the report, ``summary()``, ``to_markdown()``
    and ``to_html()`` return it, and ``save(path)`` writes it to a file.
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
        csrt=_run(lambda: csrt(test_assets, factors, dropna=dropna)),
        bayes_alpha_test=_run(lambda: bayes_alpha_test(test_assets, factors, dropna=dropna)),
        beta_test=_run(lambda: beta_test(test_assets, factors, dropna=dropna)),
        rank_test=_run(
            lambda: rank_test(test_assets, factors, lags=lags, dropna=dropna, bootstrap=bootstrap, rng=rng)
        ),
        fama_macbeth=_run(lambda: fama_macbeth(test_assets, factors, lags=lags, dropna=dropna)),
        hj_distance=hj,
    )
