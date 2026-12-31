"""One call that runs the standard checks of a factor model and collects them in one report."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from . import _bootstrap, report
from ._base import Array, Lags, check_lags, check_lags_below
from ._inputs import (
    as_panel,
    check_regressors,
    column_labels,
    column_names,
    in_percent,
    paired,
    risk_free_column,
    select_rows,
    with_intercept,
)
from ._results import Result, TestResult, value_or_reason
from ._sample import with_sample
from .advise import AdviceResult, advise
from .bayes import BayesAlphaResult, bayes_alpha_test
from .identification import beta_test, rank_test
from .sdf import HJResult, SDFResult, hj_distance, sdf_gmm
from .spanning import AlphaResult, alphas, grs, pesaran_yamagata
from .two_pass import TwoPassResult, csrt, fama_macbeth, rsquared_value_test, traded_premia_test

__all__ = ["Evaluation", "evaluate"]

_SE_LABELS = {
    "fama_macbeth": "FM",
    "shanken": "Shanken",
    "robust": "Robust",
    "misspecification_robust": "Misspec.-robust",
    "bootstrap": "Bootstrap",
}
NOT_RUN = "not computed"
NOT_CHOSEN = "not chosen by advise"
# The tests of the report that advise can recommend.
_CHOOSABLE = (
    "alphas",
    "grs",
    "pesaran_yamagata",
    "beta_test",
    "rank_test",
    "fama_macbeth",
    "traded_premia_test",
)


_MANY_ASSETS = (
    "The {} over-rejects unless T is many times N: with 25 test assets priced exactly it rejected {} "
    "(T = 120) to {} (T = 600) of the time at the 5% level in simulations, where GRS kept 5%."
)


@dataclass(frozen=True, eq=False)
class Evaluation(Result):
    """Results of ``evaluate``. Each test's result is under the name of its function (``grs``,
    ``fama_macbeth``, ...; ``equal_beta_test`` is ``beta_test(null="equal")``); a test that could not run
    on these data holds the reason as a string. With ``choose=True``, ``advice`` is what ``advise`` found
    and ``chosen`` holds the result of every test it recommends, by function name."""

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
    lags: Lags = 0
    n_dropped: int = 0
    advice: AdviceResult | None = None
    chosen: dict[str, Any] | None = None

    def _alpha_table(self) -> report.Table:
        a = self.alphas
        title = "Time-series regression intercepts"
        if isinstance(a, str):
            return report.Table(title, notes=["The alphas " + report.why_missing(a)])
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
                "Alphas in percent per period, t-statistics in parentheses. "
                f"{stats_note}; average R^2 = {a.mean_rsquared:.3f} (Fama and French 2015; r_i is asset i's "
                "mean return minus the average over assets). The intercepts and their joint tests (GRS, "
                "Pesaran-Yamagata) test the model only if every factor is a traded excess return."
            ],
            group=("t-statistic", 2, 2),
        )

    def _tables(self) -> list[report.Table]:
        return [
            self._alpha_table(),
            self._pricing_error_table(),
            self._identification_table(),
            self._premia_table(),
            self._premia_tests_table(),
            self._gmm_table(),
            *self._hj_tables(),
        ]

    def _pricing_error_table(self) -> report.Table:
        rsq = self.rsquared_value_test
        table = report.results_table(
            "Tests of zero pricing errors",
            [
                ("GRS", self.grs),
                ("Pesaran-Yamagata", self.pesaran_yamagata),
                ("Shanken CSRT", self.csrt),
                ("KRS R^2 = 1", rsq if isinstance(rsq, str) else rsq[0]),
            ],
        )
        b = self.bayes_alpha_test
        if b != NOT_CHOSEN:
            table.notes.append(
                f"Barillas-Shanken Bayesian test could not be computed: {b}."
                if isinstance(b, str)
                else f"Barillas-Shanken (2018) Bayes factor for alpha = 0: {b.bayes_factor:.3g} "
                f"(posterior probability {b.posterior_null:.3g})."
            )
        iid = (
            ("GRS", self.grs),
            ("Pesaran-Yamagata", self.pesaran_yamagata),
            ("CSRT", self.csrt),
            ("Bayesian", b),
        )
        names = [
            n for n, x in iid if not isinstance(x, str) and not getattr(x, "name", "").startswith("Robust")
        ]
        if names:
            table.notes.append(f"Tests that assume errors i.i.d. over time: {', '.join(names)}.")
        return table

    def _identification_table(self) -> report.Table:
        betas, equal = self.beta_test, self.equal_beta_test
        table = report.results_table(
            "Tests of identification",
            ([("Beta test", betas)] if isinstance(betas, str) else [(x.name, x) for x in betas])
            + ([("Equal-beta test", equal)] if isinstance(equal, str) else [(x.name, x) for x in equal])
            + [("Kleibergen-Paap rank test", self.rank_test)],
        )
        if any(not isinstance(x, str) and not x[0].name.startswith("Robust") for x in (betas, equal)):
            table.notes.append("The beta tests assume errors i.i.d. over time.")
        rank = self.rank_test
        weak = [] if isinstance(betas, str) else [x.name.split(", ", 1)[1] for x in betas if x.pvalue > 0.05]
        unranked = not isinstance(rank, str) and rank.pvalue > 0.05
        if weak or unranked:
            which = f"the beta test for {', '.join(weak)}" if weak else ""
            which += " and " if weak and unranked else ""
            which += "the rank test" if unranked else ""
            verb = "do" if weak and unranked else "does"
            table.notes.append(
                f"At the 5% level, {which} {verb} not reject: the risk premia may not be identified, and "
                "their t-statistics may be far too large (Kan and Zhang 1999; Gospodinov, Kan and Robotti "
                "2014). premia_test and premia_confidence_set remain valid."
            )
        if not isinstance(rank, str) and rank.distribution == "chi2" and self.n_assets >= 25:  # "andrews"
            table.notes.append(
                "The rank test's chi-square p-value over-rejects with many test assets (12% at the "
                "5% level in simulations with 25 assets, T = 720); lags as a number give a bootstrap p-value."
            )
        return table

    def _premia_tests_table(self) -> report.Table:
        rsq = self.rsquared_value_test
        fm = self.fama_macbeth
        traded = self.traded_premia_test
        table = report.results_table(
            "Tests of the risk premia",
            [
                ("Wald, all premia zero", fm if isinstance(fm, str) else fm.wald_test()),
                ("KRS R^2 = 0", rsq if isinstance(rsq, str) else rsq[1]),
            ]
            + (
                [("Traded-factor premium test", traded)]
                if isinstance(traded, str)
                else [(x.name, x) for x in traded]
            ),
        )
        table.notes.append(
            "The Wald test uses misspecification-robust standard errors. The traded-factor test "
            "(Lewellen, Nagel and Shanken 2010) applies only to traded factors."
        )
        return table

    def _premia_table(self) -> report.Table:
        fm = self.fama_macbeth
        if isinstance(fm, str):
            return report.Table(
                "Fama-MacBeth risk premia", notes=["The regression " + report.why_missing(fm)]
            )
        kinds = list(fm.cov)
        x = np.column_stack([np.ones(len(fm.betas)), fm.betas])
        fitted = x @ fm.risk_premia
        return report.Table(
            "Fama-MacBeth risk premia",
            ("", "Estimate", *(_SE_LABELS[k] for k in kinds)),
            [
                (
                    n,
                    f"{fm.risk_premia[i]:.4f}",
                    *(f"({fm.tstats(k)[i]:.2f})" for k in kinds),
                )
                for i, n in enumerate(fm.names)
            ],
            [
                f"{fm.weighting.upper()} weights. t-statistics in parentheses, by type of standard "
                "error: Fama-MacBeth (1973) and Shanken (1992), which ignore the lags, robust, and "
                "misspecification-robust (Kan, Robotti and Shanken 2013)"
                + (", and bootstrap (Burnside 2011)" if "bootstrap" in kinds else "")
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

    def _hj_tables(self) -> list[report.Table]:
        hj = self.hj_distance
        if isinstance(hj, str):
            return [
                report.Table("Hansen-Jagannathan distance", notes=["The distance " + report.why_missing(hj)])
            ]
        se = hj.std_errors()
        hj_table = report.results_table("Hansen-Jagannathan distance", [("", hj.test)])
        hj_table.notes.insert(0, f"Sample distance: {hj.distance:.4f}.")
        if hj.test.distribution == "weighted chi2" and self.nobs < 25 * self.n_assets:  # not bootstrap
            hj_table.notes.append(_MANY_ASSETS.format("HJ test", "25%", "7.5%"))
        return [
            hj_table,
            report.Table(
                "Stochastic discount factor coefficients",
                ("", "Estimate", "Standard error", "t-statistic"),
                [
                    (n, f"{v:.4f}", f"{e:.4f}", f"{v / e:.2f}")
                    for n, v, e in zip(hj.names, hj.params, se, strict=True)
                ],
                [
                    "m = const + b'f, minimising the HJ distance; misspecification-robust standard "
                    "errors (Kan and Robotti 2009)."
                ],
            ),
        ]

    def _gmm_table(self) -> report.Table:
        g = self.sdf_gmm
        if isinstance(g, str):
            return report.Table(
                "GMM stochastic discount factor", notes=["The estimate " + report.why_missing(g)]
            )
        t_mis, t_rob = g.tstats(), g.tstats("robust")
        return report.Table(
            "GMM stochastic discount factor",
            ("", "Estimate", "Misspec.-robust", "Robust"),
            [
                (n, f"{v:.4f}", f"({a:.2f})", f"({b:.2f})")
                for n, v, a, b in zip(g.names, g.params, t_mis, t_rob, strict=True)
            ],
            [
                "m = 1 - b'(f - Ef), by GMM with identity weights; alpha is the common pricing error "
                f"(Burnside 2011). t-statistics in parentheses. {g.test._line()}.",
                *(
                    [_MANY_ASSETS.format("J test", "27%", "8%")]
                    if g.test.distribution == "chi2" and self.nobs < 25 * self.n_assets  # "andrews"
                    else []
                ),
            ],
            group=("t-statistic", 2, 2),
        )

    def _meta(self) -> list[str]:
        fm = self.fama_macbeth
        names = "" if isinstance(fm, str) else ": " + ", ".join(fm.names[-self.n_factors :])
        k = self.n_factors
        return [
            f"{k} factor{'s' if k != 1 else ''}{names}",
            f"{self.n_assets} test asset{'s' if self.n_assets != 1 else ''}",
            f"T = {self._periods()}",
            f"Newey-West lags: {self._lags_used()}",
            *(["tests chosen by advise; see the reasons below"] if self.advice is not None else []),
            report.STARS_NOTE,
        ]

    def _lags_used(self) -> str:
        """``lags``, and with ``"auto"`` or ``"llsw"`` (or tests chosen by ``advise``) the number each test
        used; tests without lags are left out."""
        if isinstance(self.lags, int | np.integer) and self.advice is None:
            return str(self.lags)
        used = {}
        for field in fields(self):
            value = getattr(self, field.name)
            first = value[0] if isinstance(value, tuple) and value else value
            if field.name != "lags" and isinstance(getattr(first, "lags", None), int):
                used[field.name] = first.lags
        return f"{self.lags}" + (" (" + ", ".join(f"{k} {v}" for k, v in used.items()) + ")" if used else "")

    def _render(self, fmt: str, color: bool = False) -> str:
        title, tables, meta = "Evaluation of a linear factor model", self._tables(), self._meta()
        texts = []
        if self.advice is not None:
            chosen = (self.chosen or {}).items()
            texts = [self.advice.summary(), *(f"{k}:\n{res}" for k, res in chosen if k not in _CHOOSABLE)]
        if fmt == "html":
            return report.to_html(title, tables, meta=meta, texts=texts)
        if fmt == "markdown":
            return report.to_markdown(title, tables, meta=meta, texts=texts)
        return report.to_text(title, tables, meta=meta, texts=texts, color=color)

    def summary(self) -> str:
        """A text report: every test as numbered tables with notes (with ``choose=True``, then the advice
        and the chosen tests the tables do not show)."""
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
        """Write the report to ``path``: HTML (``.html``, ``.htm``), Markdown (``.md``) or text (``.txt``)."""
        if Path(path).is_dir():
            raise IsADirectoryError(f"{path} is a directory; give a file name such as report.html")
        suffix = Path(path).suffix.lower()
        if suffix not in {".html", ".htm", ".md", ".txt"}:
            raise ValueError(f"{path}: use a name ending in .html, .md or .txt")
        text = (
            self.to_html()
            if suffix in {".html", ".htm"}
            else self.to_markdown()
            if suffix == ".md"
            else self.summary() + "\n"
        )
        Path(path).write_text(text, encoding="utf-8")


def _refuse_percent(x: Array, name: str, source: object = None) -> None:
    for c, label in zip(x.T, column_labels(source, x.shape[1], range(x.shape[1])), strict=True):
        c = c[np.isfinite(c)]
        if c.size and in_percent(c):
            raise ValueError(
                f"{name} column {label} looks like returns in percent (a typical value of "
                f"{np.median(np.abs(c)):.2g}); evaluate needs decimals, as it reports alphas in percent and "
                "adds 1 for gross returns: divide by 100 (basis points: by 10,000)"
            )


@with_sample
def evaluate(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    risk_free: ArrayLike | None = None,
    choose: bool = False,
    lags: Lags = 0,
    dropna: bool = False,
    bootstrap: int = 0,
    rng: int | Generator | None = None,
) -> Evaluation:
    """Run the standard checks of a factor model on a set of test assets, and report them together.

    ``test_assets`` and ``factors`` are excess returns in decimals (non-traded factors work, but then
    the alpha tests do not test the model); test assets in percent are refused, as
    the report gives alphas in percent and adds 1 for gross returns (quiet ones, typically below 0.2, cannot
    be told from decimals), and so is a risk-free rate that exceeds
    0.3 in some period (a lower one in percent cannot be told from decimals). The report holds:

    - ``alphas``: each test asset's alpha, with the Fama and French (2015) summary statistics;
    - alpha tests: ``grs``, ``pesaran_yamagata``, ``csrt`` and ``bayes_alpha_test`` with its default prior;
    - identification: ``beta_test`` for each factor and ``rank_test``;
    - ``fama_macbeth`` risk premia with every standard error type, the Wald test that they are
      zero, ``rsquared_value_test`` (R-squared 1 and 0) and ``traded_premia_test``;
    - ``beta_test`` with ``null="equal"`` among the identification tests;
    - ``sdf_gmm``, the GMM estimate of the SDF;
    - ``hj_distance``, only if ``risk_free`` (the per-period risk-free rate, in the same units) is
      given, since it needs gross returns: ``1 + test_assets + risk_free``. With ``dropna``, periods
      with a missing risk-free rate are dropped from every test.

    ``lags`` goes to the tests with Newey-West errors (``alphas``, ``rank_test``, ``fama_macbeth``,
    ``hj_distance``, ``sdf_gmm``, the R-squared and traded-factor tests), and ``bootstrap`` and ``rng`` to
    ``rank_test``, ``hj_distance`` and ``fama_macbeth`` (an integer seeds each of them anew, a Generator
    is shared and drawn on in turn). Without ``bootstrap``, ``rank_test`` and ``hj_distance`` still take their
    p-values from their default 999 draws, seeded with 0, also with ``bootstrap=0``; ``lags="andrews"`` gives
    the large-sample p-values. A test that cannot run on these data (for example
    GRS with more assets than periods) is reported with the reason instead of a result. ``show()`` prints the
    report, ``summary()``, ``to_markdown()`` and ``to_html()`` return it, and ``save(path)`` writes it to a
    file.

    With ``choose=True`` the tests and their options come from ``advise`` instead: the report holds the
    tests it recommends (the others read "not chosen by advise"), ``advice`` holds its findings and
    reasons, and ``chosen`` every recommended result, including those outside the tables (such as
    ``giglio_xiu`` when a factor seems missing). ``lags``, ``bootstrap`` and ``rng`` are then left to it.
    It takes the factors as traded; for others call ``advise(..., traded=False)``.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> report = apt.evaluate(portfolios, factors)  # print(report) shows seven tables
    >>> print(report.grs)
    GRS: 0.8694 ~ F(10, 227), p = 0.563 (null: alpha = 0)
    >>> print(report.fama_macbeth.risk_premia.round(4))
    [0.0013 0.0018 0.0058 0.0034]
    ```
    """
    check_lags(lags)
    names = column_names(factors, as_panel(factors, "factors").shape[1], "factor")
    for label in ("const", "alpha"):  # the intercepts of the premia and of the SDF
        with_intercept(names, label)
    # rank_test and hj_distance use the bootstrap in any case; the same report each time unless rng is given
    draws, seed = bootstrap or None, 0 if rng is None and not bootstrap else rng
    if choose:
        if lags != 0 or bootstrap or rng is not None or risk_free is not None:
            raise ValueError(
                "choose=True picks the tests and options itself; leave out lags, bootstrap, rng and risk_free"
            )
        advice = advise(test_assets, factors, traded=True, dropna=dropna)
        _refuse_percent(
            paired(factors, test_assets, "factors", "test_assets", dropna)[1], "test_assets", test_assets
        )
        ran = advice.run()
        return Evaluation(
            nobs=advice.nobs or 0,
            n_factors=as_panel(factors, "factors").shape[1],
            n_assets=as_panel(test_assets, "test_assets").shape[1],
            **{name: ran.get(name, NOT_CHOSEN) for name in _CHOOSABLE},
            csrt=NOT_CHOSEN,
            bayes_alpha_test=NOT_CHOSEN,
            hj_distance=NOT_CHOSEN,
            equal_beta_test=NOT_CHOSEN,
            rsquared_value_test=NOT_CHOSEN,
            sdf_gmm=NOT_CHOSEN,
            lags=advice.chosen_lags,
            n_dropped=advice.n_dropped,
            advice=advice,
            chosen=ran,
        )
    _bootstrap.check_draws(bootstrap)
    rf = None
    if risk_free is not None:
        rf = risk_free_column(risk_free, test_assets, factors)
        known = np.isfinite(rf[:, 0])
        if dropna and not known.all():  # so that every test uses the same periods
            paired(factors, test_assets, "factors", "test_assets", dropna)  # refuse mismatches first
            if not known.any():
                raise ValueError("risk_free is missing in every period; give its values or leave it out")
            test_assets, factors, rf = select_rows(test_assets, known), select_rows(factors, known), rf[known]
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    check_regressors(f, "factors", factors)
    check_lags_below(lags, f.shape[0])
    _refuse_percent(r, "test_assets", test_assets)
    if rf is None:
        hj: HJResult | str = "pass risk_free, as it needs gross returns"
    else:
        gross = 1.0 + as_panel(test_assets, "test_assets") + rf
        hj = (
            value_or_reason(
                lambda: hj_distance(gross, factors, lags=lags, dropna=dropna, bootstrap=draws, rng=seed)
            )
            if np.isfinite(rf).all()
            else "risk_free contains NaN or infinite values"
        )
    return Evaluation(
        nobs=f.shape[0],
        n_factors=f.shape[1],
        n_assets=r.shape[1],
        alphas=value_or_reason(lambda: alphas(test_assets, factors, lags=lags, dropna=dropna)),
        grs=value_or_reason(lambda: grs(test_assets, factors, dropna=dropna)),
        pesaran_yamagata=value_or_reason(lambda: pesaran_yamagata(test_assets, factors, dropna=dropna)),
        csrt=value_or_reason(lambda: csrt(test_assets, factors, dropna=dropna)),
        bayes_alpha_test=value_or_reason(lambda: bayes_alpha_test(test_assets, factors, dropna=dropna)),
        beta_test=value_or_reason(lambda: beta_test(test_assets, factors, dropna=dropna)),
        rank_test=value_or_reason(
            lambda: rank_test(test_assets, factors, lags=lags, dropna=dropna, bootstrap=draws, rng=seed)
        ),
        fama_macbeth=value_or_reason(
            lambda: fama_macbeth(test_assets, factors, lags=lags, dropna=dropna, bootstrap=bootstrap, rng=rng)
        ),
        hj_distance=hj,
        equal_beta_test=value_or_reason(lambda: beta_test(test_assets, factors, null="equal", dropna=dropna)),
        rsquared_value_test=value_or_reason(
            lambda: tuple(
                rsquared_value_test(test_assets, factors, null=null, lags=lags, dropna=dropna)
                for null in ("one", "zero")
            )
        ),
        traded_premia_test=value_or_reason(
            lambda: traded_premia_test(test_assets, factors, lags=lags, dropna=dropna)
        ),
        sdf_gmm=value_or_reason(lambda: sdf_gmm(test_assets, factors, lags=lags, dropna=dropna)),
        lags=lags,
    )
