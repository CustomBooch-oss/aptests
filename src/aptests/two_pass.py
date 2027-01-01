"""Two-pass cross-sectional regressions (Fama-MacBeth) with Shanken and misspecification-robust errors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import linalg, stats

from . import _bootstrap
from ._base import Array, Lags, check_flag, check_lags, pandas_module
from ._chi2 import weighted_chi2_sf
from ._hac import long_run, nw_bandwidth
from ._inputs import (
    check_order,
    check_regressors,
    check_returns,
    check_unique,
    column_labels,
    column_names,
    numbered,
    paired,
    unbalanced_panels,
    with_intercept,
)
from ._regression import common_components, residual_cov
from ._results import Estimates, Result, TestResult, fixed_b_test
from ._sample import record_factors, with_sample

__all__ = [
    "FourSplitResult",
    "LeaveOutResult",
    "ResidualFactorResult",
    "TwoPassResult",
    "csrt",
    "fama_macbeth",
    "four_split",
    "leave_out",
    "residual_factor_check",
    "rsquared_value_test",
    "traded_premia_test",
]

FLAT_MEANS = (
    "the mean returns of test_assets do not differ, so the cross-sectional R-squared is not defined "
    "(were the returns demeaned?)"
)
SE_TYPES = ("fama_macbeth", "shanken", "robust", "misspecification_robust")


@dataclass(frozen=True, eq=False)
class TwoPassResult(Estimates):
    r"""Estimates of a two-pass cross-sectional regression \(E[R] = \gamma_0 + B\gamma_1\).

    ``names`` labels ``risk_premia``: ``"const"`` first when an intercept is fitted, then the factors' column
    names (``factor_0``, ... for unnamed input). ``asset_names`` labels the rows of ``betas`` and
    ``pricing_errors``. ``rsquared_std_error`` is the standard error of ``rsquared`` (Kan, Robotti and
    Shanken 2013; valid when the model is misspecified, with ``lags`` Newey-West lags; too small when the
    true R-squared is 1 or close to it, which ``rsquared_value_test`` tests); both are NaN when the mean
    returns do not differ across assets (or, without an intercept, are zero). ``cov`` maps each
    standard-error type to the \(P \times P\) covariance matrix of ``risk_premia``:

    - ``"fama_macbeth"``: time-series variance of the per-period estimates; ignores that \(B\) is
      estimated.
    - ``"shanken"``: Shanken (1992) errors-in-variables correction, for i.i.d. homoskedastic
      residuals and a correctly specified model.
    - ``"robust"``: influence-function variance accounting for the estimated betas (and the estimated
      GLS weight matrix), heteroskedasticity and, with ``lags``, autocorrelation; assumes the model
      is correctly specified.
    - ``"misspecification_robust"``: as ``"robust"`` plus the terms that remain when the model
      misprices the assets, following Kan, Robotti and Shanken (2013).
    - ``"bootstrap"`` (only with ``bootstrap`` draws): the covariance of the estimates over resamples
      of the periods (Burnside 2011). ``bootstrap_draws`` holds the draws, and
      ``conf_int("bootstrap")`` gives percentile intervals.

    ``missing_factor`` says whether the first-pass residuals share a component that stands out (``None``
    where it is not checked: with ``unbalanced=True``, or too few test assets or periods): the model then
    leaves a factor out, and if that factor is priced the premia are biased, whichever standard errors are
    used. The printed result says so.
    """

    names: list[str]
    risk_premia: Array
    cov: dict[str, Array]
    betas: Array
    pricing_errors: Array
    rsquared: float
    rsquared_std_error: float
    weighting: str
    nobs: int
    asset_names: list[str]
    bootstrap_draws: Array | None = None
    n_dropped: int = 0
    lags: int | str | None = None
    missing_factor: bool | None = None
    _label: ClassVar[str] = "risk_premia"

    def _estimates(self) -> Array:
        return self.risk_premia

    def _fixed_b_kinds(self) -> tuple[str, ...]:
        if set(self.cov) == {"fama_macbeth"}:  # unbalanced: Newey-West on the per-period premia
            return ("fama_macbeth",)
        return ("robust", "misspecification_robust")

    def summary(self) -> str:
        """A text table of the estimates and their t-statistics under each standard-error type."""
        width = max(len(n) for n in self.names) + 2
        se = "" if np.isnan(self.rsquared_std_error) else f" (se {self.rsquared_std_error:.3f})"
        lines = [
            f"Two-pass cross-sectional regression ({self.weighting.upper()} weights), "
            f"T = {self._periods()}, N = {len(self.asset_names)}, "
            f"cross-sectional R^2 = {self.rsquared:.3f}{se}",
            "t-statistics by standard-error type:",
            f"{'':{width}s}{'estimate':>12s}" + "".join(f"  {k:>6s}" for k in self.cov),
        ]
        for i, name in enumerate(self.names):
            ts = "".join(f"  {self.tstats(k)[i]:{max(len(k), 6)}.2f}" for k in self.cov)
            lines.append(f"{name:{width}s}{self.risk_premia[i]:12.4g}{ts}")
        if len(self.asset_names) == len(self.names):
            lines.append(
                "With as many test assets as premia the fit is exact, whatever the data: ignore the R^2."
            )
        if self.missing_factor:
            lines += [
                "The residuals share a factor that the model leaves out. If it is priced, these premia are",
                "biased, and no standard error above corrects that: compare them with giglio_xiu.",
            ]
        return "\n".join(lines)

    def plot(self, ax: Any = None) -> Any:
        """Realised against fitted mean returns, one point per test asset, with the 45-degree line;
        returns the matplotlib Axes (drawn on ``ax`` if given; needs ``pip install aptests[plot]``)."""
        from ._plot import fitted_vs_realised

        fitted = self._fitted()
        return fitted_vs_realised(fitted, fitted + self.pricing_errors, ax)

    def _fitted(self) -> Array:
        """The mean returns the model implies: the intercept, if any, plus betas times premia."""
        k = self.betas.shape[1]
        fitted: Array = self.betas @ self.risk_premia[-k:] + self.risk_premia[:-k].sum()
        return fitted

    def asset_frame(self) -> Any:
        """One row per test asset as a pandas DataFrame (needs pandas): its mean return, the mean the
        model implies (``fitted``), their difference (``pricing_errors``) and ``beta_<factor>``."""
        fitted, k = self._fitted(), self.betas.shape[1]
        check_unique(self.names, "factors")
        check_unique(self.asset_names, "test_assets")
        data = {
            "mean_returns": fitted + self.pricing_errors,
            "fitted": fitted,
            "pricing_errors": self.pricing_errors,
        }
        data |= {f"beta_{name}": self.betas[:, j] for j, name in enumerate(self.names[-k:])}
        return pandas_module().DataFrame(data, index=self.asset_names)

    def wald_test(self, kind: str | None = None, *, fixed_b: bool = False) -> TestResult:
        r"""Wald test that all factor risk premia are zero, \(\gamma_1 = 0\), with the covariance
        ``cov[kind]`` (by default ``"misspecification_robust"``):
        \(\hat\gamma_1' \hat V^{-1} \hat\gamma_1 \sim \chi^2_K\). The intercept, if any, is left out.
        ``fixed_b=True`` takes the p-value from the fixed-b distribution for the lags used."""
        check_flag(fixed_b, "fixed_b")
        kind = self._kind(kind)
        self.std_errors(kind)  # validates kind
        if fixed_b:
            self._fixed_b(kind)  # refuses a covariance that is not Newey-West alone
        j = slice(len(self.names) - self.betas.shape[1], None)
        g, v = self.risk_premia[j], self.cov[kind][j, j]
        k = len(g)
        if kind == "bootstrap" and self.bootstrap_draws is not None and len(self.bootstrap_draws) <= k:
            raise ValueError(f"the bootstrap Wald test of {k} premia needs more than {k} draws")
        stat = float(g @ np.linalg.solve(v, g))
        result = TestResult(
            "Wald test of the risk premia",
            stat,
            float(stats.chi2.sf(stat, k)),
            "chi2",
            (k,),
            "all factor premia = 0",
            self.nobs,
            self.n_dropped,
            self.lags,
        )
        return fixed_b_test(result, self.lags, self.nobs) if fixed_b else result


def means_are_flat(e0: Array, r: Array) -> bool:
    """Whether the mean returns do not differ (``e0``, their deviations, are rounding error), so that
    there is nothing for a cross-sectional R^2 to explain."""
    return bool(np.abs(e0).max() <= 1e-10 * r.std())


def rsquared_influence(f: Array, r: Array, weighting: str, intercept: bool) -> tuple[float, Array]:
    """Cross-sectional R^2 of a two-pass regression and its influence function, one row per period
    (NaN if the mean returns do not differ)."""
    t, n = r.shape
    mu_r = r.mean(axis=0)
    rc, fc = r - mu_r, f - f.mean(axis=0)
    v_f_inv = np.linalg.inv(fc.T @ fc / t)
    betas = (rc.T @ fc / t) @ v_f_inv
    eps = rc - fc @ betas.T
    gls = weighting == "gls"
    w = np.linalg.inv(rc.T @ rc / t) if gls else np.eye(n)
    x = np.hstack([np.ones((n, 1)), betas]) if intercept else betas
    gamma = np.linalg.solve(x.T @ w @ x, x.T @ w @ mu_r)
    e = mu_r - x @ gamma
    ones = np.ones(n)
    e0 = mu_r - ones * float(ones @ w @ mu_r) / float(ones @ w @ ones) if intercept else mu_r

    # Envelope theorem: Q = e'We moves with the mean returns, the betas and (GLS) the estimated W.
    def influence(err: Array, slopes: Array | None) -> tuple[float, Array]:
        q = float(err @ w @ err)
        u = rc @ (w @ err)
        h = 2.0 * u
        if slopes is not None:
            h = h - 2.0 * (eps @ (w @ err)) * (fc @ (v_f_inv @ slopes))
        if gls:
            h = h - (u**2 - q)
        return q, h

    if means_are_flat(e0, r):
        return np.nan, np.full(t, np.nan)
    q, h_q = influence(e, gamma[1:] if intercept else gamma)
    q0, h_q0 = influence(e0, None)
    return 1.0 - q / q0, -h_q / q0 + q * h_q0 / q0**2


@with_sample
def fama_macbeth(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    weighting: Literal["ols", "gls"] = "ols",
    intercept: bool = True,
    unbalanced: bool = False,
    lags: Lags = 0,
    dropna: bool = False,
    bootstrap: int = 0,
    rng: int | np.random.Generator | None = None,
) -> TwoPassResult:
    r"""Two-pass cross-sectional regression of mean returns on full-sample betas.

    First pass: time-series OLS betas \(\hat B\) of the \(N\) test assets on the \(K\) factors.
    Second pass:

    \[ \hat\gamma = (X' W X)^{-1} X' W \bar R, \]

    with \(X = [\mathbf 1, \hat B]\) (\(X = \hat B\) without an intercept) and \(W = I\) (``"ols"``) or
    \(W = \hat V_R^{-1}\) (``"gls"``, the inverse sample covariance of the returns). Running the
    cross-sectional regression every period and averaging, as Fama and MacBeth (1973) do, gives the
    same \(\hat\gamma\) because \(\hat B\) and \(W\) are fixed.

    **If the model may leave out a factor**, use ``giglio_xiu``. A missing priced factor whose loadings are
    related to the betas biases the premia themselves. The misspecification-robust standard errors do not
    repair that: they are valid for the premia of the model as given, not for those of the true one. The
    printed result warns when the residuals share a factor that stands out (``missing_factor``); no
    warning is no proof, above all with fewer than 25 test assets.

    All moments are sample moments that divide by \(T\). ``lags`` sets Newey-West lags for the two
    robust covariances and the standard error of the R-squared; ``lags="auto"`` chooses one number from
    the moments of the misspecification-robust covariance and uses it for all three. Without an
    intercept the returns should be excess returns.

    The factors are taken as measured without error. Noise in a factor shrinks its betas, so its premium
    comes out too far from zero (by half with noise of 0.7 times the factor's standard deviation), and
    ``traded_premia_test`` then rejects; ``giglio_xiu`` allows for such noise.

    The misspecification-robust covariance is the variance of the influence function of
    \(\hat\gamma\) as a smooth function of sample moments (estimated betas, pricing errors and, for
    GLS, the estimated weight matrix), which is the asymptotic variance of Kan, Robotti and Shanken
    (2013) and remains valid when the model does not price the assets exactly.

    With GLS weights, \(W\) inverts a covariance of \(N\) returns estimated from \(T\) periods, and
    the standard errors are asymptotic: in simulations with 25 test assets and three factors, where the
    model holds, 95% intervals covered the true premia 84% to 86% of the time at \(T = 30\), 91% to 93%
    at 40, 94% at 60 and 95% at 120 (10,000 samples). With \(T\) not several times \(N\), use OLS weights.

    ``bootstrap`` re-estimates \(\hat\gamma\) on that many resamples of the periods (returns and
    factors together, in circular blocks of ``lags + 1``), as in Burnside (2011), and adds the
    ``"bootstrap"`` covariance and percentile intervals to the result. It needs at least 99 draws:
    with 9, 19 and 49, 95% intervals covered the true premia 77%, 87% and 91% of the time in
    simulations (93% with 99 and 95% with 999, 10,000 samples); 999 is a common choice.

    ``unbalanced=True`` is for test assets that start late, end early or have gaps. Missing returns stay
    missing: each beta comes from the asset's own periods, each period's cross-sectional regression
    uses the assets present, and \(\hat\gamma\) is the average of the per-period estimates. A period
    with too few assets to identify them is left out and counted in ``n_dropped``. The only standard
    error is ``"fama_macbeth"``, with ``lags`` if given (counted in periods used, also across one that was
    left out); it ignores that the betas are estimated, and the
    other types are not derived for this case. ``pricing_errors`` are each asset's mean return less its
    fitted value, and ``rsquared`` compares them with the spread of the mean returns, so it can be
    negative. ``dropna`` then concerns the factors only. Without missing returns the estimates and the
    Fama-MacBeth covariance (with ``lags=0``) equal the ordinary ones.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> result = apt.fama_macbeth(portfolios, factors)
    >>> print(result)
    Two-pass cross-sectional regression (OLS weights), T = 240, N = 10, cross-sectional R^2 = 0.863 (se 0.143)
    t-statistics by standard-error type:
                  estimate  fama_macbeth  shanken  robust  misspecification_robust
    const         0.001318          0.62     0.61    0.61                     0.61
    factor_0       0.00181          0.61     0.61    0.61                     0.60
    factor_1      0.005763          1.84     1.83    1.84                     1.86
    factor_2      0.003431          1.22     1.22    1.22                     1.21
    >>> print(result.std_errors("shanken").round(4))
    [0.0022 0.003  0.0031 0.0028]
    ```
    """
    _bootstrap.check_draws(bootstrap)
    if unbalanced:
        if weighting != "ols" or bootstrap:
            raise ValueError("unbalanced=True works with weighting='ols' and without bootstrap")
        return _unbalanced(test_assets, factors, intercept, lags, dropna)
    if bootstrap and lags in ("auto", "llsw"):
        lags = _bootstrap.auto_lags(
            lags, bootstrap, np.hstack(paired(factors, test_assets, "factors", "test_assets", dropna))
        )
    res, f, r, _, _ = two_pass_estimates(test_assets, factors, weighting, intercept, lags, dropna)
    resid = r - r.mean(axis=0) - (f - f.mean(axis=0)) @ res.betas.T
    count, share = common_components(resid, f.shape[1])
    res = replace(res, missing_factor=None if np.isnan(share) else count > 0)
    if not bootstrap:
        return res
    need = 1 + max(f.shape[1] + 1, r.shape[1] if weighting == "gls" else 0)
    rows = _bootstrap.Resamples(len(r), bootstrap, lags, np.random.default_rng(rng), need)
    if weighting == "gls":
        _bootstrap.reweight(rows, lambda w: _refuse_constant(f, r, w))
        draws = _bootstrap.resample(rows, lambda ix: _estimates(f[ix], r[ix], weighting, intercept)[-1])
    else:
        draws = _bootstrap.reweight(rows, lambda w: _ols_premia(f, r, w, intercept))
    p = len(res.risk_premia)
    covs = {**res.cov, "bootstrap": np.cov(draws.T, ddof=1).reshape(p, p)}
    return replace(res, cov=covs, bootstrap_draws=draws)


def _refuse_collinear(v_f: Array, squares: Array) -> None:
    """Raise if factors are collinear in a resample, from their covariances (draws x K x K) and mean squares.
    One that is constant there, or a combination of others, leaves rounding error, not zero."""
    size = np.sqrt(np.maximum(squares, np.finfo(float).tiny))
    if np.linalg.eigvalsh(v_f / (size[:, :, None] * size[:, None, :]))[:, 0].min(initial=1.0) <= 1e-12:
        raise ValueError("the factors are collinear")  # the bootstrap gives the reason


def _refuse_constant(f: Array, r: Array, w: Array) -> Array:
    """Raise if the factors are collinear or a test asset is constant in one of the resamples ``w`` (as in
    ``_ols_premia``), whose GLS premia would be made of rounding error; else return no columns."""
    f, r = f - f.mean(axis=0), r - r.mean(axis=0)
    f_bar, squares = w @ f, w @ r**2
    products = np.stack([(w * x) @ f for x in f.T], axis=1)
    _refuse_collinear(products - f_bar[:, :, None] * f_bar[:, None, :], w @ f**2)
    if (squares - (w @ r) ** 2 <= 1e-12 * squares).any():
        raise ValueError("a test asset is constant")
    return w[:, :0]


def _ols_premia(f: Array, r: Array, w: Array, intercept: bool) -> Array:
    """The OLS premia of ``_estimates`` for each resample, in which period t has the share ``w[:, t]`` of the
    draws (draws x T), from weighted averages instead of copies of the rows."""
    mean = r.mean(axis=0)
    f, r = f - f.mean(axis=0), r - mean  # their averages in a resample are then small beside their spread
    f_bar, r_bar = w @ f, w @ r
    cross = [w * f[:, i] for i in range(f.shape[1])]
    v_f = np.stack([c @ f for c in cross], axis=1) - f_bar[:, :, None] * f_bar[:, None, :]
    v_rf = np.stack([c @ r for c in cross], axis=2) - r_bar[:, :, None] * f_bar[:, None, :]
    _refuse_collinear(v_f, w @ f**2)
    x = v_rf @ np.linalg.inv(v_f)
    if intercept:
        x = np.concatenate([np.ones((*x.shape[:2], 1)), x], axis=2)
    if not all(map(_full_rank, x)):
        raise ValueError("the betas are collinear")
    xt = np.swapaxes(x, 1, 2)
    premia: Array = np.linalg.solve(xt @ x, xt @ (r_bar + mean)[:, :, None])[:, :, 0]
    return premia


def _unbalanced(
    test_assets: ArrayLike, factors: ArrayLike, intercept: bool, lags: Lags, dropna: bool
) -> TwoPassResult:
    """``fama_macbeth`` when test assets have missing returns."""
    check_lags(lags)
    f, r, _ = unbalanced_panels(test_assets, factors, dropna)
    check_regressors(f, "factors", factors)
    if np.isinf(r).any():
        raise ValueError("test_assets contains infinite values; only NaN marks a missing return")
    present = np.isfinite(r)
    (t, n), k = r.shape, f.shape[1]
    p = k + int(intercept)
    betas = np.empty((n, k))
    for i, label in enumerate(column_labels(test_assets, n, range(n))):
        own = present[:, i]
        x = f[own] - f[own].mean(axis=0) if own.sum() > k + 1 else np.zeros((1, k))
        betas[i], _, rank, _ = np.linalg.lstsq(x, r[own, i] if len(x) > 1 else np.zeros(1), rcond=None)
        if rank < k or _constant(f[own]).any():
            raise ValueError(
                f"test_assets column {label} has {own.sum()} periods with a return, too few to estimate "
                f"its {k} betas (more than {k + 1} are needed, in which the factors are not collinear)"
            )
    x = np.hstack([np.ones((n, 1)), betas]) if intercept else betas
    gammas = np.full((t, p), np.nan)
    for s in range(t):
        here = present[s]
        if here.sum() >= p:
            gamma, _, rank, _ = np.linalg.lstsq(x[here], r[s, here], rcond=None)
            if rank == p:
                gammas[s] = gamma
    used = np.isfinite(gammas[:, 0])
    if used.sum() < 2:
        raise ValueError(f"fewer than 2 periods have the {p} test assets with a return that the premia need")
    gammas, nobs = gammas[used], int(used.sum())
    gamma = gammas.mean(axis=0)
    cov = long_run(gammas - gamma, lags) / nobs
    means = np.nanmean(np.where(present, r, np.nan), axis=0)
    e = means - x @ gamma
    e0 = means - means.mean() if intercept else means
    r2 = np.nan if means_are_flat(e0, np.where(present, r, 0.0)) else 1.0 - float(e @ e) / float(e0 @ e0)
    names = column_names(factors, k, "factor")
    names = with_intercept(names) if intercept else names
    assets = column_names(test_assets, n, "asset")
    return TwoPassResult(names, gamma, {"fama_macbeth": cov}, betas, e, r2, np.nan, "ols", nobs, assets)


def _estimates(f: Array, r: Array, weighting: str, intercept: bool) -> tuple[Array, ...]:
    """Both passes: mean returns, centred returns and factors, V_f, its inverse, betas, first-pass
    residuals, X, W, (X'WX)^-1, A and the premia gamma = A mean(R)."""
    t, n = r.shape
    mu_r = r.mean(axis=0)
    rc, fc = r - mu_r, f - f.mean(axis=0)
    v_f = fc.T @ fc / t
    v_f_inv = np.linalg.inv(v_f)
    betas = (rc.T @ fc / t) @ v_f_inv  # (N, K)
    eps = rc - fc @ betas.T  # first-pass residuals
    x = np.hstack([np.ones((n, 1)), betas]) if intercept else betas
    w = np.linalg.inv(rc.T @ rc / t) if weighting == "gls" else np.eye(n)
    if not _full_rank(x):
        raise ValueError(
            "the betas are collinear"
            + (" with the intercept" if intercept else "")
            + ", so the risk premia are not identified (see rank_test)"
        )
    xwx_inv = np.linalg.inv(x.T @ w @ x)
    a = xwx_inv @ x.T @ w  # (P, N), gamma = A mean(R)
    return mu_r, rc, fc, v_f, v_f_inv, betas, eps, x, w, xwx_inv, a, a @ mu_r


def two_pass_estimates(
    test_assets: ArrayLike, factors: ArrayLike, weighting: str, intercept: bool, lags: Lags, dropna: bool
) -> tuple[TwoPassResult, Array, Array, Lags, Array]:
    """``fama_macbeth`` without the bootstrap; also returns the data, the lags used (``"auto"`` resolved
    to one number) and the misspecification-robust influence function of the premia (rows)."""
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k = f.shape
    n = r.shape[1]
    p = k + int(intercept)
    if weighting not in ("ols", "gls"):
        raise ValueError(f"weighting must be 'ols' or 'gls', got {weighting!r}")
    if n < p:
        raise ValueError(
            f"fama_macbeth needs at least as many test assets as parameters: N={n} < {p} (the test assets "
            "come first, then the factors)"
        )
    if t <= k + 1:
        raise ValueError(f"fama_macbeth needs T > K + 1; got T={t}, K={k}")
    check_lags(lags)
    check_regressors(f, "factors", factors)
    if weighting == "gls":
        if t <= n:
            raise ValueError(f"GLS weights need T > N to invert the return covariance; got T={t}, N={n}")
        check_returns(r, "test_assets", test_assets)
    else:
        check_returns(r, "test_assets", test_assets, joint=False)

    mu_r, rc, fc, v_f, v_f_inv, betas, eps, x, w, xwx_inv, a, gamma = _estimates(f, r, weighting, intercept)
    e = mu_r - x @ gamma
    gamma1 = gamma[1:] if intercept else gamma

    # Fama-MacBeth: the per-period estimates are A R_t.
    g_t = rc @ a.T
    cov_fm = g_t.T @ g_t / t / t

    # Shanken (1992): (1 + c) A Sigma A' / T + V_f* / T with c = gamma_1' V_f^-1 gamma_1.
    # Compute A Sigma A' via eps @ A' so rounding cannot make a zero variance negative.
    c = float(gamma1 @ v_f_inv @ gamma1)
    vf_star = np.zeros((p, p))
    vf_star[p - k :, p - k :] = v_f
    ea = eps @ a.T
    cov_sh = ((1.0 + c) * (ea.T @ ea / t) + vf_star) / t

    # Influence function of gamma. With w_t = gamma_1' V_f^-1 (f_t - mu_f) and u_t = e' W (R_t - mu_R):
    #   A (R_t - mu_R) - A eps_t w_t                       mean returns and estimated betas
    #   + (X'WX)^-1 [0; V_f^-1 (f_t - mu_f)] u_t           misspecification (dB' W e)
    #   - A (R_t - mu_R) u_t                               GLS only: estimated W
    w_t = fc @ (v_f_inv @ gamma1)
    h_robust = g_t - ea * w_t[:, None]
    u_t = rc @ (w @ e)
    z = np.zeros((t, p))
    z[:, p - k :] = fc @ v_f_inv
    h_mis = h_robust + (z @ xwx_inv.T) * u_t[:, None]
    if weighting == "gls":
        h_mis = h_mis - g_t * u_t[:, None]
    if lags == "auto":  # one lag for every covariance, so that fixed-b p-values use the lag behind each
        lags = nw_bandwidth(h_mis / np.append(np.full(p - k, r.std(axis=0).mean()), f.std(axis=0)))
    cov_rob = long_run(h_robust, lags) / t
    cov_mis = long_run(h_mis, lags) / t

    # Cross-sectional R^2 (Kan, Robotti and Shanken 2013): 1 - e'We / e0'We0, e0 from a constant only
    # (from zero when there is no intercept).
    if intercept:
        ones = np.ones(n)
        e0 = mu_r - ones * float(ones @ w @ mu_r) / float(ones @ w @ ones)
    else:
        e0 = mu_r
    r2 = np.nan if means_are_flat(e0, r) else 1.0 - float(e @ w @ e) / float(e0 @ w @ e0)
    _, h_r2 = rsquared_influence(f, r, weighting, intercept)
    r2_se = float(np.sqrt(long_run(h_r2[:, None], lags)[0, 0] / t))

    names = column_names(factors, k, "factor")
    names = with_intercept(names) if intercept else names
    covs = {"fama_macbeth": cov_fm, "shanken": cov_sh, "robust": cov_rob, "misspecification_robust": cov_mis}
    res = TwoPassResult(
        names, gamma, covs, betas, e, r2, r2_se, weighting, t, column_names(test_assets, n, "asset")
    )
    return res, f, r, lags, h_mis


@dataclass(frozen=True, eq=False)
class LeaveOutResult(Result):
    """``fama_macbeth`` repeated without each test asset or group of test assets.

    ``full`` is the result with every test asset and ``left_out`` maps each asset or group to the
    result without it, so every statistic of those is available.
    """

    full: TwoPassResult
    left_out: dict[str, TwoPassResult]
    nobs: int | None = None
    n_dropped: int = 0
    lags: int | str | None = None

    def _rows(self) -> dict[str, TwoPassResult]:
        return {"all test assets": self.full, **{f"without {n}": res for n, res in self.left_out.items()}}

    def to_frame(self, kind: str | None = None) -> Any:
        """One row per regression as a pandas DataFrame, all test assets first (needs pandas): the
        number of test assets, the premia, ``tstats_<name>`` for one type of standard error (by default
        ``"misspecification_robust"``) and ``rsquared``."""
        rows = self._rows()
        check_unique(self.full.names, "factors")
        data: dict[str, list[Any]] = {"n_assets": [len(res.asset_names) for res in rows.values()]}
        data |= {n: [res.risk_premia[j] for res in rows.values()] for j, n in enumerate(self.full.names)}
        for j, n in enumerate(self.full.names):
            data[f"tstats_{n}"] = [res.tstats(kind)[j] for res in rows.values()]
        data["rsquared"] = [res.rsquared for res in rows.values()]
        if len(data) < 2 * len(self.full.names) + 2:  # one column replaced another of the same name
            raise ValueError(
                f"one of the names {', '.join(self.full.names)} is also another column of the frame "
                "(n_assets, rsquared or tstats_<factor>); rename the factor"
            )
        return pandas_module().DataFrame(data, index=list(rows))

    def summary(self) -> str:
        """A text table: the premia, with misspecification-robust t-statistics, and the R-squared."""
        rows = self._rows()
        width = max(map(len, rows)) + 2
        wide = max(20, *(len(n) + 2 for n in self.full.names))
        lines = [
            f"Two-pass regression without each test asset or group, T = {self._periods()}",
            "premia (misspecification-robust t-statistics in parentheses):",
            f"{'':{width}s}{'N':>5s}" + "".join(f"{n:>{wide}s}" for n in self.full.names) + f"{'R^2':>8s}",
        ]
        for label, res in rows.items():
            cells = (f"{g:.4g} ({t:.2f})" for g, t in zip(res.risk_premia, res.tstats(), strict=True))
            lines.append(
                f"{label:{width}s}{len(res.asset_names):5d}"
                + "".join(f"{c:>{wide}s}" for c in cells)
                + f"{res.rsquared:8.3f}"
            )
        return "\n".join(lines)


@with_sample
def leave_out(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    groups: Mapping[str, Sequence[str | int]] | None = None,
    weighting: Literal["ols", "gls"] = "ols",
    intercept: bool = True,
    lags: Lags = 0,
    dropna: bool = False,
) -> LeaveOutResult:
    """Repeat ``fama_macbeth`` without each test asset or group of test assets.

    It shows whether the premia or the R-squared rest on a few assets.

    ``groups`` maps a name to the columns of ``test_assets`` in that group, by name or by number, for
    example ``{"small": ["SMALL LoBM", "ME1 BM2"]}``. Groups may overlap and need not cover all the
    assets. By default each test asset is left out in turn. The other options are those of
    ``fama_macbeth``, and every regression uses the same periods and number of lags: ``lags="auto"`` chooses
    it with all the test assets.

    This is a description, not a test: choosing the assets to leave out after looking at this table
    invalidates the standard errors of what remains.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.leave_out(portfolios, factors, groups={"low": range(5), "high": range(5, 10)}))
    Two-pass regression without each test asset or group, T = 240
    premia (misspecification-robust t-statistics in parentheses):
                         N               const            factor_0            factor_1            factor_2     R^2
    all test assets     10     0.001318 (0.61)      0.00181 (0.60)     0.005763 (1.86)     0.003431 (1.21)   0.863
    without low          5      0.00246 (0.76)     0.006682 (0.89)   -0.003092 (-0.23)     0.005733 (1.39)   0.867
    without high         5     0.002127 (0.52)    0.0009669 (0.24)     0.005921 (1.80)     0.003087 (0.99)   0.943
    ```
    """  # noqa: E501
    if groups is not None and not isinstance(groups, Mapping):
        raise TypeError("groups must map a name to the columns of each group, as in {'small': ['A', 'B']}")
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    names = column_names(test_assets, r.shape[1], "asset")
    check_unique(names, "test_assets")
    if groups is None:
        out = {name: [j] for j, name in enumerate(names)}
    else:
        check_unique([str(g) for g in groups], "groups")
        out = {
            str(g): [_position(c, names, str(g)) for c in ([cs] if isinstance(cs, str) else cs)]
            for g, cs in groups.items()
        }
        if not out or not all(out.values()):
            raise ValueError("groups is empty, or has a group without columns")
    options: dict[str, Any] = {"weighting": weighting, "intercept": intercept, "lags": lags}
    full = fama_macbeth(test_assets, factors, dropna=dropna, **options)
    options["lags"] = full.lags  # so that only the test assets differ
    left_out = {}
    for label, columns in out.items():
        keep = [j for j in range(len(names)) if j not in columns]
        if not keep:
            raise ValueError(f"group {label!r} holds every test asset")
        try:
            res = fama_macbeth(r[:, keep], f, **options)
        except ValueError as exc:
            raise ValueError(f"without {label}: {exc}") from exc
        left_out[label] = replace(res, names=full.names, asset_names=[names[j] for j in keep])
    return LeaveOutResult(full, left_out)


def _position(column: str | int, names: list[str], group: str) -> int:
    if str(column) in names:
        return names.index(str(column))
    if not numbered(names) and isinstance(column, int | np.integer) and 0 <= column < len(names):
        return int(column)
    raise ValueError(f"group {group!r}: test_assets has no column {column!r}")


def _orthogonal(x: Array, r: Array) -> Array:
    """An orthonormal basis (N x (N - P)) of the portfolios orthogonal to the columns of ``x``. It is the
    one in which their returns are uncorrelated, so it does not depend on the order of the assets."""
    basis = linalg.null_space((x / np.linalg.norm(x, axis=0)).T)
    out: Array = basis @ np.linalg.eigh(np.atleast_2d(np.cov(r @ basis, rowvar=False)))[1]
    return out


@with_sample
def csrt(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    intercept: bool = True,
    robust: bool = False,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> TestResult:
    r"""Shanken's (1985) cross-sectional regression test that the model prices the test assets exactly.

    The OLS two-pass pricing errors \(\hat e = \bar R - X\hat\gamma\) (\(X = [\mathbf 1, \hat B]\), or
    \(\hat B\) without an intercept) lie in the \(N - P\) dimensions orthogonal to \(X\). With \(P_\perp\)
    a basis of those dimensions,

    \[ Q = \hat e' P_\perp \hat S^{-1} P_\perp' \hat e, \qquad
        \hat S = (1 + \hat c)\, P_\perp' \hat\Sigma P_\perp, \quad
        \hat c = \hat\gamma_1' \hat V_f^{-1} \hat\gamma_1, \]

    with \(\hat\Sigma\) the covariance of the time-series residuals and \(1 + \hat c\) Shanken's correction
    for the estimated betas. The p-value is from his finite-sample approximation
    \(Q (T - N + 1)/(N - P) \sim F(N - P,\ T - N + 1)\) for i.i.d. normal errors (\(T - N\) in place of
    \(T - N + 1\) without an intercept). It rejected a true model 4.3% to 5.8% of the time at 5% with 12 to
    600 periods and 10 or 25 assets (5.1% with T = 27, N = 25).

    With ``robust=True`` it is the test of Kan, Robotti and Shanken (2013): \(TQ\) with \(\hat S\) the
    long-run covariance of \(P_\perp' R_t\, (1 - \hat\gamma_1' \hat V_f^{-1}(f_t - \bar f))\), robust to
    heteroskedasticity and (with ``lags``) autocorrelation, and its p-value from the fixed-b distribution
    (see ``grs``). ``fixed_b=False`` gives the limit, \(\chi^2(N - P)\), which rejected a true model 25% of
    the time at 5% with T = 120, N = 25.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.csrt(portfolios, factors))
    CSRT: 0.9109 ~ F(6, 231), p = 0.488 (null: pricing errors = 0)
    ```
    """
    check_lags(lags)
    if (lags or fixed_b) and not robust:
        raise ValueError("lags and fixed_b apply only with robust=True")
    res = fama_macbeth(test_assets, factors, intercept=intercept, dropna=dropna)
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, n = r.shape
    x = np.hstack([np.ones((n, 1)), res.betas]) if intercept else res.betas
    df = n - x.shape[1]
    if df < 1:
        raise ValueError(f"csrt needs more test assets than parameters: N={n}, P={x.shape[1]}")
    df2 = t - n + int(intercept)
    if not robust and df2 < 1:
        need = "T >= N" if intercept else "T > N without an intercept"
        raise ValueError(f"the finite-sample csrt needs {need}; got T={t}, N={n}")
    if robust and t <= n:  # its chi-square limit is no guide with fewer periods than test assets
        raise ValueError(f"the robust csrt needs T > N; got T={t}, N={n}")
    check_returns(r, "test_assets", test_assets, joint=t > n)  # T <= N: the returns are collinear anyway
    p_perp = _orthogonal(x, r)
    fc = f - f.mean(axis=0)
    gamma1 = res.risk_premia[1:] if intercept else res.risk_premia
    lam = np.linalg.solve(fc.T @ fc / t, gamma1)
    e1 = p_perp.T @ res.pricing_errors
    if not robust:
        u = (r - r.mean(axis=0) - fc @ res.betas.T) @ p_perp
        q = float(e1 @ np.linalg.solve(u.T @ u / t, e1)) / (1.0 + float(gamma1 @ lam))
        stat = q * df2 / df
        p = float(stats.f.sf(stat, df, df2))
        return TestResult("CSRT", stat, p, "F", (float(df), float(df2)), "pricing errors = 0")
    record_factors(f.shape[1])
    g = (r @ p_perp) * (1.0 - fc @ lam)[:, None]
    g = g - g.mean(axis=0)
    if lags == "auto":  # from the moments' sum weighted by the errors, the same in every basis
        lags = nw_bandwidth((g @ e1)[:, None])
    q = float(e1 @ np.linalg.solve(long_run(g, lags), e1))
    return TestResult(
        "Robust CSRT", t * q, float(stats.chi2.sf(t * q, df)), "chi2", (float(df),), "pricing errors = 0"
    )


@with_sample
def rsquared_value_test(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    null: Literal["one", "zero"] = "one",
    lags: Lags = 0,
    dropna: bool = False,
) -> TestResult:
    r"""Kan, Robotti and Shanken's (2013) tests that the OLS cross-sectional R-squared is 1 or 0.

    The model is the OLS two-pass regression with an intercept, as in ``fama_macbeth``, and
    \(\hat Q_0 = \hat e_0'\hat e_0\) is the dispersion of the mean returns around their average.

    ``null="one"``: the model prices the assets exactly. \(T(1 - \hat R^2) = T\hat e'\hat e /
    \hat Q_0\) converges to \(\sum_i \xi_i \chi^2_{1,i}\), where \(\xi_i\) are the eigenvalues of
    \(\hat S / \hat Q_0\) and \(\hat S\) is the covariance of the moments of ``csrt(robust=True)``. It is the
    specification test in the OLS metric, where ``csrt`` weights by \(\hat S^{-1}\).

    ``null="zero"``: the factors explain none of the cross-section of mean returns
    (\(\gamma_1 = 0\)). \(T\hat R^2\) converges to \(\sum_i \xi_i \chi^2_{1,i}\), where \(\xi_i\)
    are the eigenvalues of \(H_{22}^{-1} \hat V_{22} / \hat Q_0\); \(H_{22}\) is the factor block of
    \((X'X)^{-1}\) and \(\hat V_{22}\) the misspecification-robust asymptotic covariance of
    \(\hat\gamma_1\), at the estimated \(\hat\gamma_1\) except in the term for the estimated betas, which is
    zero under the null.

    Both are robust to heteroskedasticity and, with ``lags``, autocorrelation; the p-values come
    from ``weighted_chi2_sf``.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.rsquared_value_test(portfolios, factors))  # is the model right?
    Kan-Robotti-Shanken R-squared test: 32.92 ~ weighted chi2(6), p = 0.471 (null: R^2 = 1)
    >>> print(apt.rsquared_value_test(portfolios, factors, null="zero"))  # does it explain anything?
    Kan-Robotti-Shanken R-squared test: 207.1 ~ weighted chi2(3), p = 0.0709 (null: R^2 = 0)
    ```
    """
    if null not in ("one", "zero"):
        raise ValueError(f"null must be 'one' or 'zero', got {null!r}")
    check_lags(lags)
    res = fama_macbeth(test_assets, factors, dropna=dropna)
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, n = r.shape
    k = f.shape[1]
    if n <= k + 1:
        raise ValueError(f"rsquared_value_test needs N > K + 1 test assets; got N={n}, K={k}")
    if np.isnan(res.rsquared):
        raise ValueError(FLAT_MEANS)
    x = np.hstack([np.ones((n, 1)), res.betas])
    rc, fc = r - r.mean(axis=0), f - f.mean(axis=0)
    e0 = r.mean(axis=0) - r.mean()
    q0 = float(e0 @ e0)
    if null == "one":
        p_perp = _orthogonal(x, r)
        y = 1.0 - fc @ np.linalg.solve(fc.T @ fc / t, res.risk_premia[1:])
        g = (r @ p_perp) * y[:, None]
        g = g - g.mean(axis=0)
        if lags == "auto":  # as in csrt
            lags = nw_bandwidth((g @ (p_perp.T @ res.pricing_errors))[:, None])
        mat = long_run(g, lags) / q0
        stat, hypothesis = t * float(res.pricing_errors @ res.pricing_errors) / q0, "R^2 = 1"
    else:
        xx_inv = np.linalg.inv(x.T @ x)
        z = np.hstack([np.zeros((t, 1)), np.linalg.solve(fc.T @ fc / t, fc.T).T])
        h = rc @ (xx_inv @ x.T).T + (z @ xx_inv) * (rc @ res.pricing_errors)[:, None]
        v = long_run(h - h.mean(axis=0), lags)[1:, 1:]
        root = np.linalg.cholesky(np.linalg.inv(xx_inv[1:, 1:]))
        mat = root.T @ v @ root / q0
        stat, hypothesis = t * res.rsquared, "R^2 = 0"
    weights = np.clip(np.linalg.eigvalsh(0.5 * (mat + mat.T)), 0.0, None)
    return TestResult(
        "Kan-Robotti-Shanken R-squared test",
        float(stat),
        weighted_chi2_sf(float(stat), weights),
        "weighted chi2",
        (len(weights),),
        hypothesis,
    )


@with_sample
def traded_premia_test(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    weighting: Literal["ols", "gls"] = "ols",
    intercept: bool = True,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> tuple[TestResult, ...]:
    r"""Test, factor by factor, that a traded factor's risk premium equals its mean excess return.

    A traded factor prices itself, so its two-pass premium \(\gamma_k\) should equal
    \(E[f_k]\) (Lewellen, Nagel and Shanken 2010, prescription 1; Kan, Robotti and Shanken 2013).
    The statistic is

    \[ W_k = \frac{(\hat\gamma_k - \bar f_k)^2}{\widehat{\mathrm{Var}}(\hat\gamma_k - \bar f_k)}, \]

    with the misspecification-robust variance of ``fama_macbeth`` extended to \(\bar f_k\)
    (Newey-West with ``lags``). Only the results for traded factors (excess returns) are
    meaningful; Lewellen, Nagel and Shanken also recommend including the factors among the test
    assets. With GLS weights and no intercept a factor among the test assets has a premium equal to its
    mean by construction, as has every factor with T - 1 test assets; its statistic is then 0 and its
    p-value 1, also when the test asset differs from the factor by less than about 1e-7 of its standard
    deviation. The p-value is from the fixed-b distribution of Kiefer and Vogelsang (2005) for the Newey-West
    lags used, which over-rejects less than the limit \(\chi^2_1\); ``fixed_b=False`` gives the limit.

    Returns one result per factor, in the order of the columns of ``factors``.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> for test in apt.traded_premia_test(portfolios, factors):
    ...     print(test)
    ...
    Traded-factor premium test, factor_0: 0.01723 ~ fixed-b(1, 0.00416667), p = 0.896 (null: gamma_k = E[f_k])
    Traded-factor premium test, factor_1: 0.2536 ~ fixed-b(1, 0.00416667), p = 0.616 (null: gamma_k = E[f_k])
    Traded-factor premium test, factor_2: 0.5658 ~ fixed-b(1, 0.00416667), p = 0.454 (null: gamma_k = E[f_k])
    ```
    """
    res, f, _, lags, h_mis = two_pass_estimates(test_assets, factors, weighting, intercept, lags, dropna)
    t, k = f.shape
    out = []
    for j, name in enumerate(column_names(factors, k, "factor")):
        i = j + int(intercept)
        h = h_mis[:, i] - (f[:, j] - f[:, j].mean())
        if np.abs(h).max() <= 1e-7 * f[:, j].std():
            h = np.zeros(t)  # the factor is priced by construction: what is left is rounding error
        d = float(res.risk_premia[i] - f[:, j].mean())
        if not h.any() and abs(d) > 1e-7 * f[:, j].std():
            raise ValueError(
                f"the premium of {name} differs from its mean by a fixed amount, so the test has no standard "
                "error: is a test asset the factor plus a constant?"
            )
        stat = d * d / (long_run(h[:, None] - h.mean(), lags)[0, 0] / t) if h.any() else 0.0
        out.append(
            TestResult(
                f"Traded-factor premium test, {name}",
                stat,
                float(stats.chi2.sf(stat, 1)),
                "chi2",
                (1,),
                "gamma_k = E[f_k]",
            )
        )
    return tuple(out)


@dataclass(frozen=True, eq=False)
class ResidualFactorResult(Result):
    r"""How much factor structure the factors leave in the test assets' first-pass residuals.

    ``share`` is the fraction of the residual variation (the trace of the residual covariance)
    explained by its largest ``n_components`` eigenvalues, the FACCHECK of Kleibergen and Zhan
    (2015); ``raw_share`` is the same fraction for the demeaned returns themselves. ``eigenvalues``
    are those of the residual covariance (over T), in descending order.
    """

    share: float
    raw_share: float
    eigenvalues: Array
    n_components: int
    nobs: int
    n_dropped: int = 0

    def summary(self) -> str:
        """The two shares, with the Kleibergen-Zhan reading."""
        return (
            f"Kleibergen-Zhan residual factor check, {self.n_components} components, T = {self._periods()}, "
            f"N = {len(self.eigenvalues)}\n"
            f"Share of variation in the largest components: residuals {self.share:.1%}, "
            f"returns {self.raw_share:.1%}\n"
            "If the two shares are close, a high second-pass R^2 is no evidence for the model."
        )


@with_sample
def residual_factor_check(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    n_components: int = 3,
    dropna: bool = False,
) -> ResidualFactorResult:
    r"""Kleibergen-Zhan (2015) check for factor structure left in the first-pass residuals.

    The test assets are regressed on a constant and the factors, and

    \[ \text{share} = \frac{\lambda_1 + \dots + \lambda_k}{\lambda_1 + \dots + \lambda_N} \]

    with \(\lambda_1 \ge \dots \ge \lambda_N\) the eigenvalues of the residual covariance and
    \(k\) = ``n_components``. Kleibergen and Zhan (2015) show that when the factors are only weakly
    correlated with the true factors, the factor structure the factors miss stays in the residuals
    and the OLS second-pass R-squared converges to a random variable that can be large even for
    useless factors. A large ``share``, near the returns' own ``raw_share``, warns that a high
    R-squared says little; for 25 portfolios they suggest that values of about 0.5-0.6 or less let
    the R-squared be read at face value. The share is a descriptive statistic, not a test.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.residual_factor_check(portfolios, factors))
    Kleibergen-Zhan residual factor check, 3 components, T = 240, N = 10
    Share of variation in the largest components: residuals 38.3%, returns 95.4%
    If the two shares are close, a high second-pass R^2 is no evidence for the model.
    >>> print(apt.residual_factor_check(portfolios, factors[:, :1]))  # leaves out two of the three factors
    Kleibergen-Zhan residual factor check, 3 components, T = 240, N = 10
    Share of variation in the largest components: residuals 93.8%, returns 95.4%
    If the two shares are close, a high second-pass R^2 is no evidence for the model.
    ```
    """
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    check_regressors(f, "factors", factors)
    check_returns(r, "test_assets", test_assets, joint=False)
    t, n = r.shape
    if isinstance(n_components, bool) or not isinstance(n_components, int | np.integer):
        raise TypeError(f"n_components must be an integer, got {type(n_components).__name__}")
    if not 1 <= n_components < n:
        raise ValueError(f"n_components must be at least 1 and less than the {n} test assets")
    ones = np.ones((t, 1))
    raw, res = (np.linalg.eigvalsh(residual_cov(r, x))[::-1] for x in (ones, np.hstack([ones, f])))
    k = int(n_components)
    if res.sum() <= 1e-16 * raw.sum():
        raise ValueError("the factors fit the test assets exactly, so there are no residuals to check")
    return ResidualFactorResult(float(res[:k].sum() / res.sum()), float(raw[:k].sum() / raw.sum()), res, k, t)


@dataclass(frozen=True, eq=False)
class FourSplitResult(Estimates):
    r"""Risk premia from the four-split estimator of Anatolyev and Mikusheva (2022).

    ``risk_premia`` are the factors' premia, labelled by ``names``; ``cov["robust"]`` is their
    covariance \(\hat\Sigma_{4S}\) (their section 5.2). ``block_premia`` holds the four estimates
    \(\hat\lambda^{(j)}\) whose mean is ``risk_premia``, one row each. ``factor_means`` are the
    factors' sample means. With ``bootstrap`` draws, ``cov["bootstrap"]`` is the covariance of the
    premia over the resamples of the periods, ``bootstrap_draws`` holds them and
    ``bootstrap_factor_means`` the factor means of the same resamples; ``traded_premia_test`` uses both.
    """

    names: list[str]
    risk_premia: Array
    cov: dict[str, Array]
    block_premia: Array
    factor_means: Array
    n_missing: int
    n_assets: int
    nobs: int
    bootstrap_draws: Array | None = None
    bootstrap_factor_means: Array | None = None
    n_dropped: int = 0
    lags: int | str | None = None
    _default_kind: ClassVar[str] = "robust"
    _label: ClassVar[str] = "risk_premia"

    def _estimates(self) -> Array:
        return self.risk_premia

    def traded_premia_test(self) -> tuple[TestResult, ...]:
        r"""Test, factor by factor, that a traded factor's premium equals its mean: \(d_k^2 /
        \widehat{\mathrm{Var}}(d_k) \sim \chi^2_1\) with \(d_k\) the premium minus the factor's mean
        and its variance over the bootstrap resamples of the periods, so fit ``four_split`` with
        ``bootstrap`` draws (999 is a common choice). The paper's Wald test with the first term of
        \(\hat\Sigma_{4S}\) is not offered: it rejected true premia 24% to 62% of the time at the 5%
        level in simulations with a missing factor, this test 2% to 5% (validation page). One rotation
        in ``block_premia`` far from the others signals weak instruments for the proxy (as when
        nothing is missing): the test can then reject while the standard errors are wide, so compare
        ``n_missing=0``. Returns one result per factor, in the order of the columns of ``factors``."""
        if self.bootstrap_draws is None or self.bootstrap_factor_means is None:
            raise ValueError(
                "traded_premia_test needs four_split(..., bootstrap=999) or another number of draws"
            )
        d = self.risk_premia - self.factor_means
        var = (self.bootstrap_draws - self.bootstrap_factor_means).var(axis=0, ddof=1)
        out = []
        for name, dk, vk in zip(self.names, d, var, strict=True):
            stat = float(dk * dk / vk)
            out.append(
                TestResult(
                    f"Four-split traded-factor premium test, {name}",
                    stat,
                    float(stats.chi2.sf(stat, 1)),
                    "chi2",
                    (1,),
                    "lambda_k = E[f_k]",
                    self.nobs,
                    self.n_dropped,
                    self.lags,
                )
            )
        return tuple(out)

    def summary(self) -> str:
        """A text table of the estimates, standard errors, t-statistics and p-values."""
        return (
            f"Anatolyev-Mikusheva four-split risk premia, {self.n_missing} missing factor"
            f"{'s' * (self.n_missing != 1)}, T = {self._periods()}, N = {self.n_assets}\n{self._table()}"
        )


def _full_rank(m: Array) -> bool:
    """Whether the columns of ``m`` are linearly independent, judged with each scaled to length 1, so
    that factors of very different sizes do not look collinear."""
    size = np.linalg.norm(m, axis=0)
    if not (size > 0).all():
        return False
    # The equations solved next square the condition number: closer than 1e-7, the answer is rounding error.
    return bool(np.linalg.matrix_rank(m / size, tol=1e-7 * np.linalg.norm(m / size, 2)) == m.shape[1])


@with_sample
def four_split(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    n_missing: int = 1,
    proxy_weights: ArrayLike | None = None,
    lags: Lags = 0,
    dropna: bool = False,
    bootstrap: int = 0,
    rng: int | np.random.Generator | None = None,
) -> FourSplitResult:
    r"""Risk premia robust to weak and missing factors: the four-split estimator (Anatolyev-Mikusheva 2022).

    The returns must be excess returns: the regression has no zero-beta rate, and one that is not zero
    goes into the premia.

    A two-pass regression is inconsistent when the errors share factors that the model leaves out or
    when a factor is weak. The four-split estimator (their section 5.2) splits the periods into four
    consecutive blocks (sizes differing by at most one period) and estimates the betas
    \(\hat\beta_i^{(j)}\) in each, by OLS with a constant. It then regresses the mean returns
    \(\bar r_i\) on \(\hat\beta_i^{(1)}\) and \(A(\hat\beta_i^{(1)} - \hat\beta_i^{(2)})\), a proxy
    for the loadings on the missing factors, by two-stage least squares across assets with the
    instruments \(\hat\beta_i^{(3)}\) and \(\hat\beta_i^{(3)} - \hat\beta_i^{(4)}\); it repeats
    this with the blocks rotated and averages the four estimates of the premia.

    The proxy removes the missing factor's movements but not a large premium of its own. In simulations the
    95% intervals covered the true premium 96% to 97% of the time when the missing factor earned no premium,
    88% to 93% when the t-statistic of its premium (Sharpe ratio times \(\sqrt T\)) was 2.4, 79% to 89% at
    4.9 and 73% to 85% at 11, with a bias; ``giglio_xiu`` covered 95% to 96% throughout. Use it when a
    missing factor may be priced.

    ``n_missing`` is the number \(k_v\) of missing factors, at most the number of factors (0: no
    proxy); the paper takes it as known. ``proxy_weights`` is \(A\), \(k_v \times k_F\) of full
    rank, by default the first \(k_v\) rows of the identity: the proxy is then made from the first
    \(k_v\) factors, and the estimates depend on the order of the factors. The covariance
    \(\hat\Sigma_{4S} = N^{-1} R' G^{-1} \hat\Sigma_0 G^{-1} R + T^{-1} \hat\Omega_F\) adds the
    factors' long-run variance \(\hat\Omega_F\), with ``lags``, and needs no knowledge of which
    factors are strong. The estimate is the premium plus the factors' sampling error, \(\lambda +
    \bar F - E F\), as in their Theorem 2; t-statistics are standard normal as \(N\) and \(T\)
    grow. Each beta uses a quarter of the periods, so intervals are wider than those of
    ``fama_macbeth`` when nothing is missing. With ``n_missing`` equal to the number of factors
    the estimator is exactly identified (as many instruments as regressors), so its estimates
    have heavy tails, and some samples give standard errors a hundred times the usual.

    ``bootstrap`` re-estimates the premia on that many resamples of the periods (returns and factors
    together, in circular blocks of ``lags + 1``), adds the ``"bootstrap"`` covariance and percentile
    intervals (``conf_int("bootstrap")``) and enables ``traded_premia_test``. A resample holds about
    63% of the periods once, so the bootstrap needs about 1.6 times the \(4(K + 2)\) periods the
    estimator itself needs.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.four_split(portfolios, factors))
    Anatolyev-Mikusheva four-split risk premia, 1 missing factor, T = 240, N = 10
                  estimate   std_error   tstat    pvalue
    factor_0      0.002288    0.002751    0.83     0.406
    factor_1      0.005407    0.002677    2.02    0.0434
    factor_2      0.004426    0.002627    1.69     0.092
    ```
    """
    _bootstrap.check_draws(bootstrap)
    check_lags(lags)
    if isinstance(n_missing, bool) or not isinstance(n_missing, int | np.integer):
        raise TypeError(f"n_missing must be an integer, got {type(n_missing).__name__}")
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k = f.shape
    n = r.shape[1]
    kv = int(n_missing)
    if not 0 <= kv <= k:
        raise ValueError(f"n_missing must be between 0 and the number of factors, {k}; got {kv}")
    if t < 4 * (k + 2):
        raise ValueError(f"four_split needs at least {4 * (k + 2)} periods, {k + 2} in each block; got {t}")
    if n <= 2 * k:
        raise ValueError(f"four_split needs more test assets than 2K = {2 * k} instruments; got {n}")
    check_regressors(f, "factors", factors)
    check_returns(r, "test_assets", test_assets, joint=False)
    if proxy_weights is None:
        a = np.eye(kv, k)
    else:
        a = np.atleast_2d(np.asarray(proxy_weights, dtype=float))
        if a.shape != (kv, k) or not np.isfinite(a).all() or (kv > 0 and np.linalg.matrix_rank(a) < kv):
            raise ValueError(f"proxy_weights must be a finite {kv} x {k} matrix of rank {kv}")
        if hasattr(proxy_weights, "columns"):
            given, names = column_names(proxy_weights, k, "factor"), column_names(factors, k, "factor")
            if given != names and sorted(given) == sorted(names):
                raise ValueError(
                    "proxy_weights is not in the order of the factors: use proxy_weights[factors.columns]"
                )
        else:
            check_order(proxy_weights, "proxy_weights", column_names(factors, k, "factor"), "factors")
    lags = _bootstrap.auto_lags(lags, bootstrap, np.hstack([f, r]))
    premia, blocks, cross = _four_split(f, r, a, column_names(factors, k, "factor"))
    cov = {"robust": cross + long_run(f - f.mean(axis=0), lags) / t}
    draws = means = None
    if bootstrap:
        rows = _bootstrap.Resamples(t, bootstrap, lags, np.random.default_rng(rng), 4 * (k + 2))
        draws = _bootstrap.resample(rows, lambda ix: _four_split(f[ix], r[ix], a)[0])
        means = rows.means(f)
        cov["bootstrap"] = np.cov(draws.T, ddof=1).reshape(k, k)
    return FourSplitResult(
        column_names(factors, k, "factor"),
        premia,
        cov,
        blocks,
        f.mean(axis=0),
        kv,
        n,
        t,
        bootstrap_draws=draws,
        bootstrap_factor_means=means,
    )


def _constant(f: Array) -> Any:
    """Which columns are constant: demeaning one that is not zero leaves rounding error."""
    return f.std(axis=0) <= 1e-12 * np.abs(f).max(axis=0)


def _four_split(f: Array, r: Array, a: Array, names: list[str] | None = None) -> tuple[Array, Array, Array]:
    """The four-split premia, the four block estimates and the first term of the covariance."""
    t, k = f.shape
    n, kv = r.shape[1], a.shape[0]
    betas = []
    for block, rows in enumerate(np.array_split(np.arange(t), 4), 1):
        fc, rc = f[rows] - f[rows].mean(axis=0), r[rows] - r[rows].mean(axis=0)
        flat = [int(j) for j in np.flatnonzero(_constant(f[rows]))]
        if flat or not _full_rank(fc):
            which = flat or list(range(k))
            labels = ", ".join((names or [f"factor_{j}" for j in range(k)])[j] for j in which)
            what = "constant" if flat else "collinear"
            raise ValueError(
                f"factors are {what} within block {block} of 4 (periods {rows[0] + 1} to {rows[-1] + 1}): "
                f"{labels}; four_split estimates the betas in each quarter of the sample"
            )
        betas.append(np.linalg.solve(fc.T @ fc, fc.T @ rc).T)  # (N, K)
    rbar = r.mean(axis=0)
    width = k + kv
    blocks, g, h = [], np.zeros((4 * width, 4 * width)), []
    for j in range(4):
        b1, b2, b3, b4 = (betas[(j + i) % 4] for i in range(4))
        x = np.hstack([b1, (b1 - b2) @ a.T])
        z = np.hstack([b3, b3 - b4])
        if not _full_rank(z):
            raise ValueError("the betas of the four blocks are collinear; the premia are not identified")
        zt = z @ np.linalg.solve(z.T @ z, z.T @ x)  # projection of X on the instruments
        gj = x.T @ zt / n  # = zt' zt / n
        if not _full_rank(zt):
            raise ValueError("the betas of the four blocks are collinear; the premia are not identified")
        theta = np.linalg.solve(zt.T @ x, zt.T @ rbar)
        blocks.append(theta[:k])
        g[j * width : (j + 1) * width, j * width : (j + 1) * width] = gj
        h.append(zt * (rbar - x @ theta)[:, None])
    hs = np.hstack(h)
    sigma0 = hs.T @ hs / n
    rmat = np.kron(np.ones((4, 1)), np.vstack([np.eye(k) / 4, np.zeros((kv, k))]))
    gr = np.linalg.solve(g, rmat)
    cross = gr.T @ sigma0 @ gr / n
    cross = (cross + cross.T) / 2
    return np.mean(blocks, axis=0), np.array(blocks), cross
