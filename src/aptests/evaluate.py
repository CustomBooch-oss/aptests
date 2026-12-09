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
from .sdf import HJResult, SDFResult, hj_distance, sdf_gmm
from .spanning import AlphaResult, alphas, grs, pesaran_yamagata
from .two_pass import TwoPassResult, csrt, fama_macbeth, rsquared_value_test, traded_premia_test

__all__ = ["Evaluation", "evaluate"]

R = TypeVar("R")

_SE_LABELS = {
    "fama_macbeth": "FM",
    "shanken": "Shanken",
    "robust": "Robust",
    "misspecification_robust": "Misspec.-robust",
    "bootstrap": "Bootstrap",
}
NOT_RUN = "not computed"


@dataclass(frozen=True)
class Evaluation:
    """Results of ``evaluate``. A test that could not run on these data holds the reason as a string."""

    nobs: int
    n_factors: int
    n_assets: int
    alphas: AlphaResult | str
    grs: TestResult | str
    pesaran_yamagata: TestResult | str
    csrt: TestResult | str
    bayes_alpha_test: BayesAlphaResult | str
    beta_test: tuple[TestResult, ...] | str
    rank_test: TestResult | str
    fama_macbeth: TwoPassResult | str
    hj_distance: HJResult | str
    equal_beta_test: tuple[TestResult, ...] | str = NOT_RUN
    rsquared_value_test: tuple[TestResult, ...] | str = NOT_RUN
    traded_premia_test: tuple[TestResult, ...] | str = NOT_RUN
    sdf_gmm: SDFResult | str = NOT_RUN

    def _alpha_table(self) -> report.Table:
        a = self.alphas
        title = "Time-series regression intercepts"
        if isinstance(a, str):
            return report.Table(title, notes=[f"Could not be computed: {a}."])
        t_ols, t_rob = a.tstats("ols"), a.tstats("robust")
        rel, share = a.relative_mean_absolute_alpha, a.unexplained_share
        stats_note = f"A|a_i| = {100 * a.mean_absolute_alpha:.3f}%"
        if rel is not None:
            stats_note += f"; A|a_i|/A|r_i| = {rel:.2f}"
        if share is not None:
            stats_note += f"; A(a_i^2)/A(r_i^2), corrected for sampling error = {share:.2f}"
        return report.Table(
            title,
            ("", "Alpha (%)", "OLS", "Robust", "R^2"),
            [
                (
                    n,
                    f"{100 * a.alphas[i]:.3f}",
                    f"({t_ols[i]:.2f})",
                    f"({t_rob[i]:.2f})",
                    f"{a.rsquared[i]:.3f}",
                )
                for i, n in enumerate(a.names)
            ],
            [
                "Regressions of each test asset's excess return on the factors. Alphas in percent per "
                "period; t-statistics in parentheses from OLS and heteroskedasticity-robust standard errors. "
                f"{stats_note}; average R^2 = {a.mean_rsquared:.3f} (statistics of Fama and French 2015; "
                "r_i is asset i's mean return minus the average of the mean returns)."
            ],
            group=("t-statistic", 2, 2),
        )

    def _tables(self) -> list[report.Table]:
        rsq = self.rsquared_value_test
        rsq_one, rsq_zero = (rsq, rsq) if isinstance(rsq, str) else rsq
        alpha = report.results_table(
            "Tests of zero pricing errors",
            [
                ("GRS", self.grs),
                ("Pesaran-Yamagata", self.pesaran_yamagata),
                ("Shanken CSRT", self.csrt),
                ("KRS R^2 = 1", rsq_one),
            ],
        )
        b = self.bayes_alpha_test
        alpha.notes.insert(
            -1,
            f"Barillas-Shanken Bayesian test could not be computed: {b}."
            if isinstance(b, str)
            else f"Barillas-Shanken (2018) Bayes factor for alpha = 0 against unrestricted alphas: "
            f"{b.bayes_factor:.3g}; posterior probability of alpha = 0: {b.posterior_null:.3g}.",
        )
        betas, equal = self.beta_test, self.equal_beta_test
        ident = report.results_table(
            "Tests of identification",
            ([("Beta test", betas)] if isinstance(betas, str) else [(x.name, x) for x in betas])
            + ([("Equal-beta test", equal)] if isinstance(equal, str) else [(x.name, x) for x in equal])
            + [("Kleibergen-Paap rank test", self.rank_test)],
        )
        rank = self.rank_test
        weak = [] if isinstance(betas, str) else [x.name.split(", ", 1)[1] for x in betas if x.pvalue > 0.05]
        unranked = not isinstance(rank, str) and rank.pvalue > 0.05
        if weak or unranked:
            which = f"the beta test for {', '.join(weak)}" if weak else ""
            which += " and " if weak and unranked else ""
            which += "the rank test" if unranked else ""
            verb = "do" if weak and unranked else "does"
            ident.notes.insert(
                -1,
                f"At the 5% level, {which} {verb} not reject: the risk premia may not be identified, and "
                "their Fama-MacBeth t-statistics can then look significant far more often than they "
                "should (Kan and Zhang 1999; Gospodinov, Kan and Robotti 2014). premia_test and "
                "premia_confidence_set remain valid without identification.",
            )
        if not isinstance(rank, str) and rank.distribution == "chi2" and self.n_assets >= 25:
            ident.notes.insert(
                -1,
                "The rank test's chi-square p-value over-rejects with many test assets (10% to 17% at "
                "the 5% level with 25 assets and T = 720 in simulations), so a p-value near 5% is in "
                "doubt; evaluate(..., bootstrap=999) gives wild-bootstrap p-values.",
            )
        fm = self.fama_macbeth
        traded = self.traded_premia_test
        premia_tests = report.results_table(
            "Tests of the risk premia",
            [
                ("Wald, all premia zero", fm if isinstance(fm, str) else fm.wald_test()),
                ("KRS R^2 = 0", rsq_zero),
            ]
            + (
                [("Traded-factor premium test", traded)]
                if isinstance(traded, str)
                else [(x.name, x) for x in traded]
            ),
        )
        premia_tests.notes.insert(
            -1,
            "The Wald test uses misspecification-robust standard errors. The traded-factor test "
            "(Lewellen, Nagel and Shanken 2010) compares each premium with the factor's mean excess "
            "return; it applies only to traded factors.",
        )
        if isinstance(fm, str):
            premia = report.Table("Fama-MacBeth risk premia", notes=[f"Could not be computed: {fm}."])
        else:
            kinds = list(fm.cov)
            x = np.column_stack([np.ones(len(fm.betas)), fm.betas]) if fm.names[0] == "const" else fm.betas
            fitted = x @ fm.risk_premia
            premia = report.Table(
                "Fama-MacBeth risk premia",
                ("", "Estimate", *(_SE_LABELS[k] for k in kinds)),
                [
                    (
                        "Constant" if n == "const" else n,
                        f"{fm.risk_premia[i]:.4f}",
                        *(f"({fm.tstats(k)[i]:.2f})" for k in kinds),
                    )
                    for i, n in enumerate(fm.names)
                ],
                [
                    f"Two-pass cross-sectional regression with {fm.weighting.upper()} weights on "
                    f"{len(fm.asset_names)} test assets. t-statistics in parentheses, by type of standard "
                    "error: Fama-MacBeth (1973), Shanken (1992), heteroskedasticity-robust (GMM), and "
                    "misspecification-robust (Kan, Robotti and Shanken 2013)"
                    + (", and from the bootstrap of Burnside (2011)" if "bootstrap" in kinds else "")
                    + f". Cross-sectional R^2 = {fm.rsquared:.3f} "
                    f"(standard error {fm.rsquared_std_error:.3f})."
                ],
                group=("t-statistic", 2, len(kinds)),
                figure=report.scatter_svg(fitted, fitted + fm.pricing_errors, fm.asset_names),
                caption="Realised against fitted mean excess returns of the test assets. Fitted values "
                "are from the two-pass regression in Table 4; the dashed line is the 45-degree line, and "
                "the vertical distance from it is the pricing error. The three largest pricing errors "
                "are labelled.",
            )
        hj = self.hj_distance
        if isinstance(hj, str):
            sdf = [report.Table("Hansen-Jagannathan distance", notes=[f"Could not be computed: {hj}."])]
        else:
            se = hj.std_errors()
            hj_table = report.results_table("Hansen-Jagannathan distance", [("", hj.test)])
            hj_table.notes.insert(0, f"Sample distance: {hj.distance:.4f}.")
            sdf = [
                hj_table,
                report.Table(
                    "Stochastic discount factor coefficients",
                    ("", "Estimate", "Standard error", "t-statistic"),
                    [
                        ("Constant" if n == "const" else n, f"{v:.4f}", f"{e:.4f}", f"{v / e:.2f}")
                        for n, v, e in zip(hj.names, hj.params, se, strict=True)
                    ],
                    [
                        "Linear SDF m = b0 + b'f estimated by minimising the HJ distance; "
                        "misspecification-robust standard errors (Kan and Robotti 2009)."
                    ],
                ),
            ]
        g = self.sdf_gmm
        if isinstance(g, str):
            gmm = report.Table("GMM stochastic discount factor", notes=[f"Could not be computed: {g}."])
        else:
            t_mis, t_rob = g.tstats(), g.tstats("robust")
            gmm = report.Table(
                "GMM stochastic discount factor",
                ("", "Estimate", "Misspec.-robust", "Robust"),
                [
                    ("Common pricing error" if n == "alpha" else n, f"{v:.4f}", f"({a:.2f})", f"({b:.2f})")
                    for n, v, a, b in zip(g.names, g.params, t_mis, t_rob, strict=True)
                ],
                [
                    "SDF m = 1 - b'(f - Ef) estimated by GMM on the excess returns with identity weights "
                    "and a common pricing error (Cochrane 2005; Burnside 2011). t-statistics in parentheses, "
                    "from misspecification-robust (Gospodinov, Kan and Robotti 2014) and robust standard "
                    f"errors. {g.test}.",
                ],
                group=("t-statistic", 2, 2),
            )
        return [self._alpha_table(), alpha, ident, premia, premia_tests, gmm, *sdf]

    def _meta(self) -> list[str]:
        fm = self.fama_macbeth
        names = "" if isinstance(fm, str) else ": " + ", ".join(n for n in fm.names if n != "const")
        k = self.n_factors
        return [
            f"{k} factor{'s' if k != 1 else ''}{names}",
            f"{self.n_assets} test assets",
            f"T = {self.nobs}",
        ]

    def _render(self, fmt: str, color: bool = False) -> str:
        title, tables, meta = "Evaluation of a linear factor model", self._tables(), self._meta()
        if fmt == "html":
            return report.to_html(title, tables, meta=meta)
        if fmt == "markdown":
            return report.to_markdown(title, tables, meta=meta)
        return report.to_text(title, tables, meta=meta, color=color)

    def summary(self) -> str:
        """A text report: every test as numbered tables with notes."""
        return self._render("text")

    def to_markdown(self) -> str:
        """The report as Markdown, one section per table."""
        return self._render("markdown")

    def to_html(self) -> str:
        """The report as a standalone HTML page laid out like a journal article: numbered tables
        and a figure of realised against fitted mean returns. It needs no outside resources."""
        return self._render("html")

    def show(self, *, color: bool | None = None) -> None:
        """Print the report; significant statistics are shown in bold when the output is a terminal.

        ``color=None`` uses bold only when standard output is a terminal and the ``NO_COLOR``
        environment variable is not set.
        """
        if color is None:
            color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        print(self._render("text", color))

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the report to ``path``: HTML for ``.html``/``.htm``, Markdown for ``.md``, text otherwise."""
        if Path(path).is_dir():
            raise IsADirectoryError(f"{path} is a directory; give a file name such as report.html")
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

    - ``alphas``: each test asset's alpha, with the Fama and French (2015) summary statistics;
    - alpha tests: ``grs``, ``pesaran_yamagata``, ``csrt`` and ``bayes_alpha_test`` with its default prior;
    - identification: ``beta_test`` for each factor and ``rank_test``;
    - ``fama_macbeth`` risk premia with every standard error type, the Wald test that they are
      zero, ``rsquared_value_test`` (R-squared 1 and 0) and ``traded_premia_test``;
    - ``beta_test`` with ``null="equal"`` among the identification tests;
    - ``sdf_gmm``, the GMM estimate of the SDF;
    - ``hj_distance``, only if ``risk_free`` (the per-period risk-free rate, in the same units) is
      given, since it needs gross returns: ``1 + test_assets + risk_free``.

    ``lags`` goes to the tests with Newey-West errors (``alphas``, ``rank_test``, ``fama_macbeth``,
    ``hj_distance``, ``sdf_gmm``, the R-squared and traded-factor tests), and ``bootstrap`` and
    ``rng`` to ``rank_test``, ``hj_distance`` and ``fama_macbeth``. A test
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
        alphas=_run(lambda: alphas(test_assets, factors, lags=lags, dropna=dropna)),
        grs=_run(lambda: grs(test_assets, factors, dropna=dropna)),
        pesaran_yamagata=_run(lambda: pesaran_yamagata(test_assets, factors, dropna=dropna)),
        csrt=_run(lambda: csrt(test_assets, factors, dropna=dropna)),
        bayes_alpha_test=_run(lambda: bayes_alpha_test(test_assets, factors, dropna=dropna)),
        beta_test=_run(lambda: beta_test(test_assets, factors, dropna=dropna)),
        rank_test=_run(
            lambda: rank_test(test_assets, factors, lags=lags, dropna=dropna, bootstrap=bootstrap, rng=rng)
        ),
        fama_macbeth=_run(
            lambda: fama_macbeth(test_assets, factors, lags=lags, dropna=dropna, bootstrap=bootstrap, rng=rng)
        ),
        hj_distance=hj,
        equal_beta_test=_run(lambda: beta_test(test_assets, factors, null="equal", dropna=dropna)),
        rsquared_value_test=_run(
            lambda: tuple(
                rsquared_value_test(test_assets, factors, null=null, lags=lags, dropna=dropna)
                for null in ("one", "zero")
            )
        ),
        traded_premia_test=_run(lambda: traded_premia_test(test_assets, factors, lags=lags, dropna=dropna)),
        sdf_gmm=_run(lambda: sdf_gmm(test_assets, factors, lags=lags, dropna=dropna)),
    )
