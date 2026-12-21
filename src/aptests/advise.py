"""Which tests suit a panel, and with which options: rules from the papers and the validation page."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ._common import Lags, Result, as_panel, check_assets, check_flag, check_regressors, column_names, paired

__all__ = ["AdviceResult", "Recommendation", "advise"]


class Recommendation(NamedTuple):
    """One test to run: ``function`` (a name in aptests), its ``options`` and the ``reason`` for it."""

    function: str
    options: dict[str, Any]
    reason: str


@dataclass(frozen=True, eq=False)
class AdviceResult(Result):
    """What ``advise`` found in the data and the tests it recommends.

    ``findings`` describe the panel in words, each with the number behind it. ``recommendations`` list
    the tests to run, each a ``Recommendation`` of a function name, options and a reason; ``run()`` runs
    them on the data and returns their results by function name (a test that cannot run gives its
    reason as a string). ``chosen_lags`` is the Newey-West choice the recommendations use.
    """

    findings: list[str]
    recommendations: list[Recommendation]
    chosen_lags: Lags
    test_assets: Any
    factors: Any
    nobs: int | None = None
    n_dropped: int = 0

    def run(self) -> dict[str, Any]:
        """Run every recommended test on the data, in order; returns ``{function: result}``."""
        import aptests

        out: dict[str, Any] = {}
        for rec in self.recommendations:
            try:
                out[rec.function] = getattr(aptests, rec.function)(
                    self.test_assets, self.factors, **rec.options
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                out[rec.function] = str(exc)
        return out

    def summary(self) -> str:
        """The findings, then each recommended call with its reason."""
        lines = [f"Advice for {self._periods()} periods", "Findings:"]
        lines += [f"  - {f}" for f in self.findings]
        lines.append("Recommended tests:")
        for rec in self.recommendations:
            options = ", ".join(f"{k}={v!r}" for k, v in rec.options.items())
            lines.append(f"  - {rec.function}(test_assets, factors{', ' + options if options else ''})")
            lines.append(f"      {rec.reason}")
        return "\n".join(lines)


def _autocorrelated(x: Any, tests: int) -> tuple[bool, float]:
    """Whether any column's first-order autocorrelation is significant at 5% after a Bonferroni
    correction over ``tests`` series (Bartlett's standard error 1/sqrt(T)), and the largest in size."""
    c = x - x.mean(axis=0)
    rho = (c[1:] * c[:-1]).sum(axis=0) / (c * c).sum(axis=0)
    crit = stats.norm.ppf(1 - 0.025 / tests) / np.sqrt(len(x))
    return bool((np.abs(rho) > crit).any()), float(rho[np.argmax(np.abs(rho))])


def advise(
    test_assets: ArrayLike, factors: ArrayLike, *, traded: bool = True, dropna: bool = False
) -> AdviceResult:
    """Diagnose a panel and recommend the tests to run on it, with their options and the reasons.

    ``traded=True`` says the factors are excess returns. The diagnostics, and what follows from them:

    - **T against N**: ``grs`` (exact with normal i.i.d. errors, 4.8% to 5.0% size on the validation
      page) needs T > N + K; otherwise ``pesaran_yamagata``, which allows N above T. ``fan_liao_yao``
      is added for many assets (N >= T) with T >= 300, where its size was checked.
    - **Autocorrelation**: the first-order autocorrelation of each asset's residuals and of each factor,
      significant at 5% after a Bonferroni correction over all of them. If any is, the tests take
      ``lags="auto"`` and the alpha t-tests ``lags="llsw"`` (read them with ``pvalues(fixed_b=True)``),
      as Lazarus, Lewis, Stock and Watson (2018) recommend (5.9% size with AR(1) residuals of 0.5 on the
      validation page), and the i.i.d. tests are flagged.
    - **Useless factors**: ``beta_test`` for each factor (with autocorrelation robust, with 199 wild
      bootstrap draws, as its chi-square p-values over-reject with many assets; still about 25% at the
      5% level with N = 25 and T = 120). A factor without significant betas has no
      identified premium (Kan and Zhang 1999): ``rank_test`` is added and, with one factor,
      ``premia_interval``, which stays valid when betas are weak.
    - **Correlated residuals**: ``pesaran_cd``. If significant, a factor is likely missing:
      ``omitted_factor_check`` and ``giglio_xiu``.
    - Always ``alphas`` and ``fama_macbeth`` (report its misspecification-robust standard errors: Kan,
      Robotti and Shanken 2013) and, with traded factors, ``traded_premia_test`` (Lewellen, Nagel and
      Shanken 2010: a traded factor's premium must equal its mean).

    The thresholds are tests at the 5% level, so with clean data a diagnostic fires by chance about 5%
    of the time. ``run()`` on the result runs the recommended tests.
    """
    from .spanning import pesaran_cd

    check_flag(traded, "traded")
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    check_regressors(f, "factors", factors)
    check_assets(f, r, "test_assets", "factors", test_assets, joint=False)
    t, n, k = r.shape[0], r.shape[1], f.shape[1]
    dropped = as_panel(test_assets, "test_assets").shape[0] - t
    x = np.column_stack([np.ones(t), f])
    resid = r - x @ np.linalg.lstsq(x, r, rcond=None)[0]
    findings = [f"T = {t} periods, N = {n} test assets, K = {k} factors"]
    if dropped:
        findings.append(f"{dropped} periods with missing values dropped (dropna=True)")
    auto_e, rho_e = _autocorrelated(resid, n + k)  # one 5% test over the residuals and the factors
    auto_f, rho_f = _autocorrelated(f, n + k)
    auto = auto_e or auto_f
    lags: Lags = "auto" if auto else 0
    findings.append(
        f"residual autocorrelation: {'significant' if auto_e else 'not significant'} (largest {rho_e:.2f}); "
        f"factor autocorrelation: {'significant' if auto_f else 'not significant'} (largest {rho_f:.2f})"
    )
    base: dict[str, Any] = {"dropna": True} if dropna else {}
    nw: dict[str, Any] = {"lags": lags, **base} if auto else dict(base)  # Newey-West only where needed
    recs = [
        Recommendation(
            "alphas",
            {"lags": "llsw", **base} if auto else dict(base),
            "each asset's alpha with the Fama and French (2015) summary statistics"
            + ("; Newey-West with the LLSW (2018) bandwidth for the autocorrelation" if auto else ""),
        )
    ]
    if t > n + k:
        recs.append(
            Recommendation(
                "grs",
                {"robust": True, "lags": "llsw", "fixed_b": True, **base} if auto else dict(base),
                "joint test of zero alphas, T > N + K"
                + (
                    "; robust with fixed-b p-values, as the errors are autocorrelated (it still over-rejects "
                    "unless T is many times N: validation page)"
                    if auto
                    else "; exact F with normal i.i.d. errors"
                ),
            )
        )
    else:
        recs.append(
            Recommendation(
                "pesaran_yamagata",
                dict(base),
                f"GRS needs T > N + K ({t} <= {n + k}); this test allows N > T",
            )
        )
    if n >= t and t >= 300:
        recs.append(
            Recommendation(
                "fan_liao_yao",
                dict(base),
                "many assets: it adds power when a few alphas are large (T >= 300)",
            )
        )
    if n < 2:
        findings.append("cross-sectional dependence of the residuals: not checked, it needs 2 test assets")
    else:
        cd = pesaran_cd(r, f)
        findings.append(f"cross-sectional dependence of the residuals: Pesaran CD p = {cd.pvalue:.3g}")
        if cd.pvalue < 0.05 and n < 20:
            findings.append("a factor may be missing, but omitted_factor_check and giglio_xiu need N >= 20")
        elif cd.pvalue < 0.05:
            reason = "the residuals move together (Pesaran CD p < 0.05): a factor may be missing"
            recs.append(Recommendation("omitted_factor_check", dict(nw), reason))
            recs.append(Recommendation("giglio_xiu", dict(nw), reason + "; premia robust to it"))
    from .identification import beta_test

    if t <= n + k + 1:
        findings.append(f"beta_test needs T > N + K + 1 ({t} <= {n + k + 1}): the betas are not checked")
        weak: list[str] = []
    else:
        # with autocorrelation the chi-square Wald over-rejects badly with many assets (77% at N = 25,
        # T = 400, AR(0.5)); the wild bootstrap of the same statistic stays near 8%
        wild: dict[str, Any] = {"bootstrap": 199, "rng": 0} if auto else {}
        betas = beta_test(r, f, robust=auto, lags=lags, **wild)
        weak = [
            name for name, b in zip(column_names(factors, k, "factor"), betas, strict=True) if b.pvalue > 0.05
        ]
        findings.append(
            "factors without significant betas (beta_test p > 0.05): " + (", ".join(weak) if weak else "none")
        )
        recs.append(
            Recommendation(
                "beta_test",
                {"robust": True, **nw, **wild} if auto else dict(nw),
                "does each factor have betas? A useless factor's premium is not identified "
                "(Kan and Zhang 1999)",
            )
        )
    if weak:
        recs.append(Recommendation("rank_test", dict(nw), "some factors have weak betas"))
        if k == 1:
            recs.append(
                Recommendation(
                    "premia_interval",
                    dict(nw),
                    "the premium's confidence set stays valid when the betas are weak",
                )
            )
    if n <= k:
        findings.append(f"fama_macbeth and traded_premia_test need more test assets than factors (N = {n})")
    else:
        recs.append(
            Recommendation(
                "fama_macbeth",
                dict(nw),
                "risk premia; report the misspecification-robust standard errors "
                "(Kan, Robotti and Shanken 2013)",
            )
        )
    if traded and n > k:
        recs.append(
            Recommendation(
                "traded_premia_test",
                dict(nw),
                "a traded factor's premium must equal its mean (Lewellen, Nagel and Shanken 2010)",
            )
        )
    return AdviceResult(findings, recs, lags, test_assets, factors, t, dropped)
