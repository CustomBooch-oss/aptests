"""Which tests suit a panel, and with which options: rules from the papers and the validation page."""

from __future__ import annotations

import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from ._base import Lags, check_flag
from ._inputs import as_panel, check_assets, check_regressors, column_names, paired
from ._regression import common_components, ols
from ._results import Result, value_or_reason
from ._sample import warns_of_risk_free
from .identification import beta_test
from .spanning import pesaran_cd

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
    reason as a string). ``chosen_lags`` is 0, or ``"auto"`` with
    autocorrelated data, where some recommendations use ``"llsw"`` instead (see their options).
    """

    findings: list[str]
    recommendations: list[Recommendation]
    chosen_lags: Lags
    test_assets: Any = field(repr=False)
    factors: Any = field(repr=False)
    nobs: int | None = None
    n_dropped: int = 0

    @warns_of_risk_free  # advise has warned
    def run(self) -> dict[str, Any]:
        """Run every recommended test on the data, in order; returns ``{function: result}``."""
        import aptests

        return {
            rec.function: value_or_reason(
                partial(getattr(aptests, rec.function), self.test_assets, self.factors, **rec.options)
            )
            for rec in self.recommendations
        }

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


@warns_of_risk_free
def advise(
    test_assets: ArrayLike, factors: ArrayLike, *, traded: bool | None = None, dropna: bool = False
) -> AdviceResult:
    """Diagnose a panel and recommend the tests to run on it, with their options and the reasons.

    ``traded=True`` says the factors are excess returns, ``traded=False`` that some are not, such as
    inflation or consumption growth. Say which: the tests differ, and without it ``advise`` takes them as
    excess returns and warns. The diagnostics, and what follows from them:

    - **Autocorrelation**: the first-order autocorrelation of each asset's residuals and of each factor,
      significant at 5% after a Bonferroni correction over all of them (it fires more often when
      volatility changes over time). If any is, the tests take Newey-West lags, and those that reject far
      too often with autocorrelated data and many assets are left out.
    - **Pricing, traded factors**: ``alphas`` and, with T > N + K, ``grs`` (exact with normal i.i.d.
      errors). With autocorrelation both use the bandwidth and fixed-b p-values that Lazarus, Lewis, Stock
      and Watson (2018) recommend. With fewer periods ``pesaran_yamagata``, which allows N above T, and
      ``fan_liao_yao`` for many assets (N >= T) with T >= 120, where its size was checked; both assume
      errors independent over time, so with autocorrelation neither is recommended.
    - **Pricing, other factors** (``traded=False``): an alpha says nothing about the model, so ``csrt``, or
      with autocorrelation or T <= N ``rsquared_value_test``, whose size holds up there.
    - **Useless factors**: ``beta_test`` for each factor, robust, with 199 wild bootstrap draws, as its F
      and chi-square p-values over-reject when volatility moves in common, with autocorrelation and with
      many assets. A factor without significant betas has no identified premium (Kan and Zhang 1999):
      ``rank_test`` is added, also bootstrapped, and with one factor and no autocorrelation
      ``premia_interval``, which stays valid when betas are weak.
    - **Correlated residuals**: ``pesaran_cd``, robust to volatility that moves in common, and whether one
      component of the residuals stands out (the ``missing_factor`` of ``fama_macbeth``), which also finds a
      factor whose loadings have both signs. If either fires, a factor is likely missing: ``giglio_xiu``
      and, with traded factors, ``omitted_factor_check`` and, if a component stands out,
      ``giglio_liao_xiu``, with 4 lags if there is autocorrelation. The premia of ``fama_macbeth`` and the alphas of single assets may then reflect that
      factor.
    - With more assets than factors ``fama_macbeth`` (report its misspecification-robust standard errors:
      Kan, Robotti and Shanken 2013) and, with traded factors, ``traded_premia_test`` (Lewellen, Nagel and
      Shanken 2010: a traded factor's premium must equal its mean).

    The thresholds are tests at the 5% level, so with clean data a diagnostic fires by chance about 5%
    of the time. The bootstrap ``beta_test`` finds betas for a useless factor about 10% of the time when N
    is close to T, and with AR(1) data of 0.5 and N = 25 13% of the time at T = 240 and 23% at T = 120.
    The advice comes from the same returns as the tests, and their p-values do not allow for that.
    ``run()`` on the result runs the recommended tests. Constant or collinear test assets are refused.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> advice = apt.advise(portfolios, factors, traded=True)
    >>> print(advice)
    Advice for 240 periods
    Findings:
      - T = 240 periods, N = 10 test assets, K = 3 factors
      - residual autocorrelation: not significant (largest 0.07); factor autocorrelation: not significant (largest -0.07)
      - cross-sectional dependence of the residuals: Pesaran CD p = 0.967; no component stands out
      - factors without significant betas (beta_test p > 0.05): none
    Recommended tests:
      - alphas(test_assets, factors)
          each asset's alpha with the Fama and French (2015) summary statistics
      - grs(test_assets, factors)
          joint test of zero alphas, T > N + K; exact F with normal i.i.d. errors
      - beta_test(test_assets, factors, robust=True, bootstrap=199, rng=0)
          does each factor have betas? A useless factor's premium is not identified (Kan and Zhang 1999)
      - fama_macbeth(test_assets, factors)
          risk premia; report the misspecification-robust standard errors (Kan, Robotti and Shanken 2013)
      - traded_premia_test(test_assets, factors)
          a traded factor's premium must equal its mean (Lewellen, Nagel and Shanken 2010)
    >>> results = advice.run()  # runs them; one entry per test
    ```
    """  # noqa: E501
    check_flag(traded, "traded")
    if traded is None:
        warnings.warn(
            "advise takes the factors as traded, that is as excess returns. Pass traded=True if they are, or "
            "traded=False if some are not, such as inflation; a later major version will require it",
            FutureWarning,
            stacklevel=3,
        )
        traded = True
    check_flag(dropna, "dropna")
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    check_regressors(f, "factors", factors)
    check_assets(f, r, "test_assets", "factors", test_assets, joint=False)
    t, n, k = r.shape[0], r.shape[1], f.shape[1]
    dropped = as_panel(test_assets, "test_assets").shape[0] - t
    resid = ols(f, r)[2]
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
    # without it their chi-square p-values over-reject badly with many assets
    wild: dict[str, Any] = {**nw, "bootstrap": 199, "rng": 0}
    recs: list[Recommendation] = []

    def recommend(function: str, options: dict[str, Any], reason: str) -> None:
        recs.append(Recommendation(function, dict(options), reason))

    if traded:
        recommend(
            "alphas",
            {"lags": "llsw", **base} if auto else base,
            "each asset's alpha with the Fama and French (2015) summary statistics"
            + (
                "; Newey-West with the LLSW (2018) bandwidth for the autocorrelation: read the p-values "
                "with .pvalues('robust', fixed_b=True)"
                if auto
                else ""
            ),
        )
        if t > n + k:
            recommend(
                "grs",
                {"robust": True, "lags": "llsw", "fixed_b": True, **base} if auto else base,
                "joint test of zero alphas, T > N + K"
                + (
                    "; robust with fixed-b p-values, as the errors are autocorrelated. It still rejects too "
                    "often unless T is many times N (at 5%, 16% with N = 12, T = 240 and 27% with N = 25, "
                    "T = 400): confirm a rejection with adjust_pvalues on the p-values of alphas"
                    if auto
                    else "; exact F with normal i.i.d. errors"
                ),
            )
        elif auto:
            findings.append(
                f"no joint test of zero alphas suits these data: grs needs T > N + K ({t} <= {n + k}), and "
                "pesaran_yamagata and fan_liao_yao reject far too often with autocorrelated data; use "
                "adjust_pvalues on the p-values of alphas"
            )
        else:
            if t - k - 1 > 4:
                recommend(
                    "pesaran_yamagata",
                    base,
                    f"grs needs T > N + K ({t} <= {n + k}); this test allows N > T",
                )
            if n >= t and t >= 120:
                recommend(
                    "fan_liao_yao",
                    base,
                    "many assets: it adds power when a few alphas are large (T >= 120)",
                )
    elif n <= k + 1:
        findings.append(f"no test of the model's pricing: csrt needs more than K + 1 = {k + 1} test assets")
    else:
        if auto or t <= n:
            recommend(
                "rsquared_value_test",
                {"null": "one", **({"lags": "llsw"} if auto else {}), **base},
                "does the model price the assets exactly? The factors are not traded, so alphas do not say",
            )
        else:
            recommend(
                "csrt",
                base,
                "does the model price the assets exactly? The factors are not traded, so alphas do not say",
            )
    missing = False
    if n < 2:
        findings.append("cross-sectional dependence of the residuals: not checked, it needs 2 test assets")
    elif t <= k + 2:
        findings.append(f"cross-sectional dependence of the residuals: not checked, it needs {k + 3} periods")
    else:
        cd = pesaran_cd(r, f, rng=0)
        doubt = " (too small, as the residuals are autocorrelated)" if auto_e else ""
        hidden, share = common_components(resid, k)
        shared = hidden > 0
        findings.append(
            f"cross-sectional dependence of the residuals: Pesaran CD p = {cd.pvalue:.3g}{doubt}; "
            + (
                f"one component stands out, {share:.0%} of their variation"
                if shared
                else "whether a component stands out needs more test assets or periods"
                if np.isnan(share)
                else "no component stands out"
            )
        )
        missing = shared or cd.pvalue < 0.05
        if missing:
            why = "they share a component that stands out" if shared else f"Pesaran CD p < 0.05{doubt}"
            reason = f"the residuals move together ({why}): a factor may be missing"
            if any(rec.function == "fan_liao_yao" for rec in recs):
                recs = [rec for rec in recs if rec.function != "fan_liao_yao"]
                findings.append(
                    "fan_liao_yao is left out: with a factor missing it rejects true models too often"
                )
            if traded:
                findings.append(
                    "if that factor is priced, an asset's alpha may be its premium, not mispricing"
                )
            if traded and shared and n >= 20 and t >= k + 20:
                recommend(
                    "giglio_liao_xiu",
                    {"lags": 4, **base} if auto else base,
                    "which alphas are positive, with the missing factor allowed for",
                )
            if traded and n >= 20 and t >= 60:
                recommend("omitted_factor_check", nw, reason)
            if n >= 20 and t >= 20:
                recommend("giglio_xiu", nw, reason + "; premia robust to it")
            else:
                findings.append("a factor may be missing, but giglio_xiu needs N >= 20 and T >= 20")
    weak: list[str] = []
    if t <= n + k + 1:
        findings.append(f"beta_test needs T > N + K + 1 ({t} <= {n + k + 1}): the betas are not checked")
    else:
        betas = beta_test(r, f, robust=True, lags=lags, bootstrap=199, rng=0)
        weak = [
            name for name, b in zip(column_names(factors, k, "factor"), betas, strict=True) if b.pvalue > 0.05
        ]
        findings.append(
            "factors without significant betas (beta_test p > 0.05): " + (", ".join(weak) if weak else "none")
        )
        recommend(
            "beta_test",
            {"robust": True, **wild},
            "does each factor have betas? A useless factor's premium is not identified (Kan and Zhang 1999)",
        )
    if n <= k:
        findings.append(f"the tests of the risk premia need more test assets than factors (N = {n})")
        return AdviceResult(findings, recs, lags, *deepcopy((test_assets, factors)), t, dropped)
    if weak:
        recommend("rank_test", wild, "some factors have weak betas")
        if k == 1 and auto:
            findings.append(
                "premia_interval, valid with weak betas, is not recommended: with autocorrelated data its "
                "set is too narrow, often empty, unless T is many times N"
            )
        elif k == 1:
            recommend(
                "premia_interval", base, "the premium's confidence set stays valid when the betas are weak"
            )
    recommend(
        "fama_macbeth",
        nw,
        "risk premia; report the misspecification-robust standard errors (Kan, Robotti and Shanken 2013)"
        + ("; biased if the missing factor is priced, so prefer giglio_xiu" if missing else ""),
    )
    if traded:
        recommend(
            "traded_premia_test",
            nw,
            "a traded factor's premium must equal its mean (Lewellen, Nagel and Shanken 2010)",
        )
    return AdviceResult(findings, recs, lags, *deepcopy((test_assets, factors)), t, dropped)
