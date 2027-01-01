"""Linear stochastic discount factors: the Hansen-Jagannathan distance and GMM estimation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from . import _bootstrap
from ._base import Array, Lags, check_flag, check_lags, check_level, pandas_module
from ._chi2 import weighted_chi2_sf
from ._hac import long_run, nw_bandwidth
from ._inputs import (
    _check_finite,
    as_matrix,
    as_numbers,
    as_panel,
    check_order,
    check_regressors,
    check_returns,
    check_values,
    column_labels,
    column_names,
    paired,
    takes_gross,
    with_intercept,
)
from ._lasso import lars_path
from ._results import Estimates, Result, TestResult
from ._sample import common_lags, record_factors, with_sample

__all__ = [
    "FactorSelectionResult",
    "HJResult",
    "KozakNagelSantoshResult",
    "SDFResult",
    "hj_distance",
    "hj_factor_selection",
    "kozak_nagel_santosh",
    "sdf_gmm",
]


@dataclass(frozen=True, eq=False)
class HJResult(Estimates):
    r"""Hansen-Jagannathan distance \(\delta\) of \(m_t = \lambda'[1, f_t']'\) and its specification test.

    ``cov`` maps ``"robust"`` (heteroskedasticity- and, with ``lags``, autocorrelation-robust,
    for a correctly specified SDF) and ``"misspecification_robust"`` (also valid when
    \(\delta > 0\), Kan and Robotti 2009; Gospodinov, Kan and Robotti 2014) to the covariance of
    ``params``; ``std_errors(kind)``, ``tstats``, ``pvalues`` and ``conf_int`` use it.

    ``weights`` are the eigenvalues \(\xi_i\) in the Jagannathan-Wang limit
    \(T\hat\delta^2 \to \sum_i \xi_i \chi^2_{1,i}\).
    """

    distance: float
    params: Array
    test: TestResult
    weights: Array
    nobs: int
    names: list[str]
    cov: dict[str, Array]
    n_dropped: int = 0
    lags: int | str | None = None

    def _estimates(self) -> Array:
        return self.params

    def _fixed_b_kinds(self) -> tuple[str, ...]:
        return ("robust", "misspecification_robust")

    def summary(self) -> str:
        """A text summary: the distance, the SDF coefficients and the specification test."""
        return (
            f"Hansen-Jagannathan distance = {self.distance:.4f} (T = {self._periods()})\n"
            f"{self.test._line()}\n"
            f"SDF coefficients, misspecification-robust standard errors:\n{self._table()}"
        )


@with_sample
@takes_gross
def hj_distance(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    prices: ArrayLike | None = None,
    lags: Lags = 0,
    dropna: bool = False,
    bootstrap: int | None = None,
    rng: int | np.random.Generator | None = None,
) -> HJResult:
    r"""Hansen and Jagannathan (1997) distance of the linear SDF \(m_t = \lambda_0 + \lambda_1' f_t\).

    \[ \delta^2 = \min_\lambda\, g(\lambda)' G^{-1} g(\lambda), \qquad g(\lambda) = E[R_t m_t] - q,
    \qquad G = E[R_t R_t'], \]

    where \(G\) is the second-moment matrix of the returns and \(q\) are the prices (1 for gross
    returns, the default). \(\delta\) is the largest pricing error the SDF makes on any portfolio of
    the assets with unit second moment, so models with different factors can be compared on the same
    assets.

    The p-value of the test of \(\delta = 0\) comes from ``bootstrap`` (999) resamples of the periods, in
    circular blocks of ``lags + 1``, with the pricing errors recentred at their sample values so that the
    null holds in the resamples (Hall and Horowitz 1996). ``rng`` seeds them: without it the p-value
    differs a little from call to call.

    ``bootstrap=0`` (and ``lags="andrews"``, which has no number of lags) uses the Jagannathan and Wang
    (1996) limit instead: \(T\hat\delta^2\) is a
    weighted sum of \(N - K - 1\) independent \(\chi^2_1\) variables, with weights the non-zero
    eigenvalues of

    \[ S^{1/2} G^{-1/2} \left(I - G^{-1/2} D (D' G^{-1} D)^{-1} D' G^{-1/2}\right) G^{-1/2} S^{1/2}, \]

    where \(D = E[R_t Y_t']\) with \(Y_t = [1, f_t']'\), and \(S\) is the covariance of
    \(R_t m_t - q\) (Newey-West with ``lags``). The p-value comes from Imhof's (1961) inversion.
    ``lags="auto"`` chooses one number, by the rule for bootstrap blocks from the returns and factors or,
    with ``bootstrap=0``, from \(R_t m_t - q\), and uses it for the covariances too.

    With the limit the test over-rejects unless T is many times N: with 25 test assets priced exactly by one
    factor it rejected 25% of the time at the 5% level with T = 120, 13% with T = 240 and 7.5% with T = 600
    (10,000 samples). The bootstrap rejected 2%, 4% and 4% (2,000 samples): with few periods it is cautious.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.hj_distance(1 + portfolios, factors, rng=0))  # gross returns
    Hansen-Jagannathan distance = 0.1559 (T = 240)
    Jagannathan-Wang HJ: 5.831 ~ block bootstrap, 999 draws, p = 0.53 (null: HJ distance = 0)
    SDF coefficients, misspecification-robust standard errors:
                  estimate   std_error   tstat    pvalue
    const            1.033     0.02671   38.69         0
    factor_0        -0.885       1.816   -0.49     0.626
    factor_1        -3.559           2   -1.78    0.0751
    factor_2         -2.22       1.964   -1.13     0.258
    ```
    """
    check_lags(lags)
    bootstrap = _bootstrap.default_draws(bootstrap, lags)
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k = f.shape
    n = r.shape[1]
    if n <= k + 1:
        raise ValueError(f"hj_distance needs N > K + 1 test assets; got N={n}, K={k}")
    q = np.ones(n) if prices is None else as_matrix(np.asarray(prices), "prices").ravel()
    check_order(prices, "prices", column_names(test_assets, n, "asset"), "test_assets")
    if q.shape != (n,):
        raise ValueError(f"prices must have one entry per asset ({n})")
    if not np.any(q):
        raise ValueError(
            "prices are all zero, so the SDF m = 0 prices the assets trivially; use gross returns, prices 1"
        )
    check_regressors(f, "factors", factors)
    med = np.median(r, axis=0)
    # an option that expires worthless returns 0; a price or a net return is seldom in these bounds
    low = r.min(axis=0)
    off = np.flatnonzero((low < 0) | ((low > 0) & (med < 0.1)) | (med > 5))
    if prices is None and off.size:
        raise ValueError(
            f"test_assets column {column_labels(test_assets, n, off[:1])[0]} does not look like gross "
            "returns (not negative, around 1), but with prices left out hj_distance prices every asset at 1, "
            "as gross returns: pass 1 + r (excess returns: 1 + r + risk_free, in percent: 1 + r / 100)"
        )
    centre = f.mean(axis=0)  # fitted on centred factors: a large mean would make the matrices singular
    y = np.hstack([np.ones((t, 1)), f - centre])
    d = r.T @ y / t
    g = r.T @ r / t
    evals, evecs = np.linalg.eigh(g)
    if evals[0] <= 1e-12 * evals[-1]:
        raise ValueError(
            "the second-moment matrix of test_assets is singular: a column is a combination of the "
            "others, or N >= T"
        )
    g_inv = np.linalg.inv(g)
    dgd_inv = np.linalg.inv(d.T @ g_inv @ d)
    lam = dgd_inv @ d.T @ g_inv @ q
    err = d @ lam - q
    delta2 = max(float(err @ g_inv @ err), 0.0)

    m = y @ lam
    e_t = r * m[:, None] - q
    lags = _bootstrap.auto_lags(lags, bootstrap, np.hstack([r, f]))
    if lags == "auto":  # one lag for the test and both covariances
        lags = nw_bandwidth(e_t - e_t.mean(axis=0))
    s = long_run(e_t - e_t.mean(axis=0), lags)
    g_isqrt = evecs @ np.diag(evals**-0.5) @ evecs.T
    proj = np.eye(n) - g_isqrt @ d @ dgd_inv @ d.T @ g_isqrt
    s_vals, s_vecs = np.linalg.eigh(s)
    s_sqrt = s_vecs @ np.diag(np.sqrt(np.clip(s_vals, 0.0, None))) @ s_vecs.T
    mat = s_sqrt @ g_isqrt @ proj @ g_isqrt @ s_sqrt
    weights = np.clip(np.sort(np.linalg.eigvalsh(0.5 * (mat + mat.T)))[::-1][: n - k - 1], 0.0, None)

    stat = t * delta2
    df: tuple[float, ...]
    if bootstrap:
        part = max(1, 50_000 // n)  # periods at a time that fit in the processor's cache: twice as fast
        target = d @ lam  # recentring: the resampled pricing errors are measured from q + err

        def draw(ix: np.ndarray) -> float:
            db, gb = np.zeros((n, k + 1)), np.zeros((n, n))
            for i in range(0, t, part):
                rb = r[ix[i : i + part]]
                db += rb.T @ y[ix[i : i + part]] / t
                gb += rb.T @ rb / t
            a = db.T @ np.linalg.inv(gb)
            eb = db @ np.linalg.solve(a @ db, a @ target) - target
            return float(t * eb @ np.linalg.solve(gb, eb))

        draws = _bootstrap.resample(
            _bootstrap.Resamples(t, bootstrap, lags, np.random.default_rng(rng), n + 1), draw
        )
        pval, dist, df = _bootstrap.pvalue(stat, draws), _bootstrap.label("block", bootstrap), ()
    else:
        pval, dist, df = weighted_chi2_sf(stat, weights), "weighted chi2", (n - k - 1,)
    # Influence functions of lambda (first-order condition D'G^-1(D lambda - q) = 0, perturbing D
    # and G). Correctly specified: -H D'G^-1 (e_t - e). Misspecified: adds the terms in xi = G^-1 e.
    xi = g_inv @ err
    psi_rob = -(e_t - err) @ g_inv @ d @ dgd_inv
    psi_mis = (r @ (dgd_inv @ d.T @ g_inv).T) * m[:, None] + (y @ dgd_inv - r @ g_inv @ d @ dgd_inv) * (
        r @ xi
    )[:, None]
    back = np.eye(k + 1)  # the constant of the SDF in the factors as given
    back[0, 1:] = -centre
    lam, psi_rob, psi_mis = back @ lam, psi_rob @ back.T, psi_mis @ back.T
    cov = {
        "robust": long_run(psi_rob - psi_rob.mean(axis=0), lags) / t,
        "misspecification_robust": long_run(psi_mis - psi_mis.mean(axis=0), lags) / t,
    }
    test = TestResult("Jagannathan-Wang HJ", stat, pval, dist, df, "HJ distance = 0")
    return HJResult(
        float(np.sqrt(delta2)), lam, test, weights, t, with_intercept(column_names(factors, k, "factor")), cov
    )


@dataclass(frozen=True, eq=False)
class SDFResult(Estimates):
    r"""GMM estimate of the SDF \(m_t = 1 - b'(f_t - E f_t)\) for excess returns.

    ``params`` are \(b\), preceded by the common pricing error \(\alpha\) when ``intercept=True``.
    ``cov`` maps ``"robust"`` (correctly specified SDF; heteroskedasticity- and, with ``lags``,
    autocorrelation-robust) and ``"misspecification_robust"`` (also valid when the model misprices
    the assets, Gospodinov, Kan and Robotti 2014) to the covariance of ``params``. ``risk_premia``
    are the implied factor risk premia \(\lambda = \Sigma_f b\), and ``pricing_errors`` are
    \(\bar R - \hat d\,\hat b\) (with \(\hat\alpha\) included). ``test`` is the test of the
    over-identifying restrictions.
    """

    params: Array
    risk_premia: Array
    pricing_errors: Array
    test: TestResult
    nobs: int
    names: list[str]
    cov: dict[str, Array]
    asset_names: list[str]
    n_dropped: int = 0
    lags: int | str | None = None

    def _estimates(self) -> Array:
        return self.params

    def _fixed_b_kinds(self) -> tuple[str, ...]:
        return ("robust", "misspecification_robust")

    def plot(self, ax: Any = None) -> Any:
        """The pricing errors, one row per test asset; returns the matplotlib Axes (drawn on ``ax``
        if given; needs ``pip install aptests[plot]``)."""
        from ._plot import dots

        return dots(self.pricing_errors, self.asset_names, "Pricing error", ax)

    def asset_frame(self) -> Any:
        """The pricing error of each test asset as a pandas DataFrame, one row per asset (needs pandas)."""
        return pandas_module().DataFrame({"pricing_errors": self.pricing_errors}, index=self.asset_names)

    def summary(self) -> str:
        """A text summary: the SDF coefficients, the implied risk premia and the test."""
        names = self.names[len(self.names) - len(self.risk_premia) :]
        premia = "  ".join(f"{n} = {v:.4g}" for n, v in zip(names, self.risk_premia, strict=True))
        return (
            f"GMM SDF, m = 1 - b'(f - Ef) (T = {self._periods()})\n{self.test._line()}\n"
            f"SDF coefficients, misspecification-robust standard errors:\n{self._table()}\n"
            f"Implied risk premia: {premia}"
        )


@dataclass(frozen=True, eq=False)
class FactorSelectionResult(Result):
    r"""The factors kept by the Gospodinov, Kan and Robotti (2014) sequential selection, the factors
    dropped (in the order they were dropped), each step's misspecification-robust t-statistics of
    the SDF coefficients (``steps``: one ``{factor: t}`` dictionary per estimated model, the
    constant left out) and the final model's ``hj_distance`` (``None`` when every factor is dropped).
    ``lags`` is ``"auto"`` when that option chose different numbers for the models.
    """

    kept: list[str]
    dropped: list[str]
    steps: list[dict[str, float]]
    threshold: float
    hj_distance: HJResult | None
    names: list[str]
    nobs: int | None = None
    n_dropped: int = 0
    lags: int | str | None = None

    def summary(self) -> str:
        """A text summary: the factors kept, the factors dropped and the Bonferroni level."""
        kept = ", ".join(self.kept) or "none"
        dropped = ", ".join(self.dropped) or "none"
        return (
            f"Gospodinov-Kan-Robotti factor selection (each |t| compared at p <= {self.threshold:.4g}), "
            f"T = {self._periods()}\n"
            f"Kept: {kept}\nDropped, in order: {dropped}"
        )

    def to_frame(self) -> Any:
        """One row per factor: whether it was kept, the step at which it was dropped and its last
        misspecification-robust t-statistic (a pandas DataFrame; needs pandas)."""
        pd = pandas_module()
        rows = []
        for name in self.names:
            seen = [i for i, step in enumerate(self.steps) if name in step]
            rows.append(
                {
                    "kept": name in self.kept,
                    "dropped_at_step": None if name in self.kept else seen[-1] + 1,
                    "tstat": self.steps[seen[-1]][name],
                }
            )
        return pd.DataFrame(rows, index=self.names)


@with_sample
@takes_gross
def hj_factor_selection(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    confidence_level: float = 0.95,
    prices: ArrayLike | None = None,
    lags: Lags = 0,
    dropna: bool = False,
) -> FactorSelectionResult:
    r"""Gospodinov, Kan and Robotti (2014) sequential selection of the factors of the HJ-distance SDF.

    In a misspecified model, a useless factor (one uncorrelated with the returns) makes the usual
    t-test of its SDF coefficient reject far too often, so the factor looks priced, and it makes the
    inference on the other coefficients unreliable. The misspecification-robust t-statistic
    (``hj_distance(...).tstats("misspecification_robust")``) stays valid, conservatively when a
    useless factor is present. The procedure fits ``hj_distance`` with all K factors, drops the
    factor with the smallest \(|t|\) among those not significant at the Bonferroni level
    \((1 - \text{confidence\_level}) / K\), refits, and stops when every remaining factor is
    significant or none is left. The constant is always kept. Dropping one factor at a time keeps
    the others when only a combination of them is useless.

    A factor is dropped when its coefficient is not significant, whether it is useless or useful
    but unpriced; ``rank_test`` asks the separate question of whether the betas identify the
    premia. ``lags`` and ``prices`` are as in ``hj_distance``, and ``lags="auto"`` chooses a number for each
    model. The p-value of the distance itself, in the
    result's ``hj_distance``, is from the long-sample limit (``bootstrap=0`` there).

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.01 + 0.04 * rng.standard_normal((600, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((600, 10))
    >>> factors[:, 2] = 0.04 * rng.standard_normal(600)  # a factor the portfolios do not load on
    >>> print(apt.hj_factor_selection(1 + portfolios, factors))  # gross returns
    Gospodinov-Kan-Robotti factor selection (each |t| compared at p <= 0.01667), T = 600
    Kept: factor_0, factor_1
    Dropped, in order: factor_2
    ```
    """
    check_level(confidence_level)
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    check_order(prices, "prices", column_names(test_assets, r.shape[1], "asset"), "test_assets")
    names = column_names(factors, f.shape[1], "factor")
    if len(set(names)) < len(names):
        raise ValueError(f"the factors need distinct names to be told apart; got {', '.join(names)}")
    threshold = (1.0 - confidence_level) / len(names)
    keep, dropped, steps, fits = list(range(len(names))), [], [], []
    res: HJResult | None = None
    while keep:
        res = hj_distance(r, f[:, keep], prices=prices, lags=lags, bootstrap=0)
        fits.append(res)
        tstats = res.tstats("misspecification_robust")[1:]
        steps.append({names[j]: float(v) for j, v in zip(keep, tstats, strict=True)})
        weak = [i for i, v in enumerate(tstats) if 2 * stats.norm.sf(abs(v)) > threshold]
        if not weak:
            break
        dropped.append(names[keep.pop(min(weak, key=lambda i: abs(tstats[i])))])
        res = None
    if res is not None:
        res = replace(res, names=with_intercept([names[j] for j in keep]))
    return FactorSelectionResult(
        [names[j] for j in keep], dropped, steps, threshold, res, names, lags=common_lags(lags, fits)
    )


@with_sample
def sdf_gmm(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    weighting: Literal["ols", "gls"] = "ols",
    intercept: bool = True,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> SDFResult:
    r"""GMM estimate of the linear SDF \(m_t = 1 - b'(f_t - \mu)\) on excess returns (Cochrane 2005, ch. 13).

    The moments are \(E[R_t m_t] = \alpha\,1_N\) and \(E[f_t] = \mu\). With \(\hat\mu = \bar f\)
    the estimate is a cross-sectional regression of mean returns on the covariances
    \(\hat d = \widehat{\mathrm{cov}}(R_t, f_t)\):

    \[ [\hat\alpha, \hat b']' = (X' W X)^{-1} X' W \bar R, \qquad X = [1_N, \hat d], \]

    where \(\alpha\), the common pricing error of Burnside (2011), is left out with
    ``intercept=False``. ``weighting="ols"`` uses \(W = I\) and ``"gls"`` uses
    \(W = \hat V_R^{-1}\), the inverse covariance of the returns, as in Gospodinov, Kan and
    Robotti (2014). The implied risk premia are \(\lambda = \Sigma_f b\).

    Standard errors come from the influence functions of the estimates, which account for the
    estimation of \(\mu\), \(d\) and (for GLS) \(W\). The ``"misspecification_robust"`` ones add
    the terms that vanish only when the model prices the assets exactly (Gospodinov, Kan and
    Robotti 2014). The test of the over-identifying restrictions is

    \[ J = T\,\hat e' \hat\Omega^{+} \hat e, \]

    where \(\hat e\) are the pricing errors, \(\hat\Omega\) their asymptotic covariance and
    \(P\) the number of parameters (Cochrane 2005, ch. 11). Its p-value is from the
    fixed-b distribution (see ``grs``), which allows for the estimation of \(\hat\Omega\).
    ``fixed_b=False`` gives the usual limit, \(\chi^2_{N - P}\), which over-rejects unless T is many times
    N: with 25 test assets priced exactly by one factor 27% of the time at the 5% level with T = 120, 14%
    with T = 240 and 8% with T = 600 (10,000 samples). With several factors and few periods the default does
    too: with 25 test assets and six factors 15% of the time with T = 60, 9% with 120 and 6% with 240.
    ``lags="auto"`` chooses one number of Newey-West lags from the moments of the
    misspecification-robust covariance and uses it throughout.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.sdf_gmm(portfolios, factors))
    GMM SDF, m = 1 - b'(f - Ef) (T = 240)
    GMM J test: 5.532 ~ fixed-b(6, 0.00416667), p = 0.505 (null: E[R m] = alpha)
    SDF coefficients, misspecification-robust standard errors:
                  estimate   std_error   tstat    pvalue
    alpha         0.001318    0.002166    0.61     0.543
    factor_0         1.129       1.823    0.62     0.536
    factor_1         3.561       2.011    1.77    0.0766
    factor_2         2.374       1.979    1.20      0.23
    Implied risk premia: factor_0 = 0.00181  factor_1 = 0.005763  factor_2 = 0.003431
    ```
    """
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k = f.shape
    n = r.shape[1]
    p = k + int(intercept)
    record_factors(k)
    if weighting not in ("ols", "gls"):
        raise ValueError(f"weighting must be 'ols' or 'gls', got {weighting!r}")
    if n <= p:
        raise ValueError(f"sdf_gmm needs more test assets than parameters: N={n} <= {p}")
    check_lags(lags)
    if t <= n:
        # The pricing errors' covariance has rank T - K - 1 at most and the J test N - P degrees of freedom.
        raise ValueError(f"sdf_gmm needs T > N for its J test; got T={t}, N={n}")
    check_regressors(f, "factors", factors)
    rc, fc = r - r.mean(axis=0), f - f.mean(axis=0)
    d = rc.T @ fc / t
    x = np.hstack([np.ones((n, 1)), d]) if intercept else d
    size = np.abs(x).max(axis=0)
    if size.min() == 0 or np.linalg.matrix_rank(x / size) < p:
        raise ValueError(
            "the covariances of the test assets with the factors are collinear"
            + (" with the intercept" if intercept else "")
            + ", so b is not identified (see rank_test)"
        )
    check_returns(r, "test_assets", test_assets)  # a copy would count in the J test's degrees of freedom
    w = np.linalg.inv(rc.T @ rc / t) if weighting == "gls" else np.eye(n)
    h_inv = np.linalg.inv(x.T @ w @ x)
    params = h_inv @ x.T @ w @ r.mean(axis=0)
    b = params[int(intercept) :]
    err = r.mean(axis=0) - x @ params

    # Influence functions (rows) of the estimates: perturbing the mean returns and d gives
    # rc_t m_t + d b; the misspecification terms come from d (and, for GLS, W) times W e.
    core = rc * (1.0 - fc @ b)[:, None] + d @ b
    psi = core @ w @ x @ h_inv
    u = rc @ (w @ err)
    extra = fc @ h_inv[int(intercept) :] - (rc @ w @ x @ h_inv if weighting == "gls" else 0.0)
    psi_mis = psi + extra * u[:, None]
    if lags == "auto":  # one lag for both covariances and the J test
        unit = np.append(np.full(p - k, r.std(axis=0).mean()), 1 / f.std(axis=0))
        lags = nw_bandwidth((psi_mis - psi_mis.mean(axis=0)) / unit)
    cov = {
        "robust": long_run(psi - psi.mean(axis=0), lags) / t,
        "misspecification_robust": long_run(psi_mis - psi_mis.mean(axis=0), lags) / t,
    }
    phi = core - psi @ x.T  # influence functions of the pricing errors
    unit = rc.std(axis=0)  # as the pseudo-inverse drops directions by their size
    omega = long_run((phi - phi.mean(axis=0)) / unit, lags)
    stat = float(t * (err / unit) @ np.linalg.pinv(omega, rcond=1e-10, hermitian=True) @ (err / unit))
    null = "E[R m] = alpha" if intercept else "E[R m] = 0"
    test = TestResult("GMM J test", stat, float(stats.chi2.sf(stat, n - p)), "chi2", (n - p,), null)
    names = column_names(factors, k, "factor")
    return SDFResult(
        params,
        fc.T @ fc / t @ b,
        err,
        test,
        t,
        with_intercept(names, "alpha") if intercept else names,
        cov,
        column_names(test_assets, n, "asset"),
    )


_KAPPAS = np.logspace(-3, 1, 100)  # root expected maximum squared Sharpe ratios per period tried


@dataclass(frozen=True, eq=False)
class KozakNagelSantoshResult(Estimates):
    r"""The shrinkage SDF of ``kozak_nagel_santosh``.

    ``params`` are the SDF coefficients \(b\) of the portfolios (of their principal components,
    named ``PC1``, ``PC2``, ... in order of variance, with ``pcs=True``), so that the SDF is
    \(M_t = 1 - b'(F_t - \bar F)\); ``sdf`` holds it, one value per period. ``kappa`` is the root
    expected maximum squared Sharpe ratio per period of the prior, the L2 penalty
    \(\gamma = \operatorname{tr}\Sigma / (\kappa^2 T)\) its translation. ``kappa_grid`` holds the values
    tried and ``cross_validated_rsquared`` their cross-validated out-of-sample R-squared (both ``None``
    when ``kappa`` was given as one number); ``rsquared`` is the in-sample cross-sectional R-squared of
    the means. ``n_factors`` is the number of nonzero coefficients asked for (``None``: L2 penalty
    alone). ``cov`` holds the posterior covariance of the coefficients, \((\Sigma + \gamma I)^{-1}/T\),
    under ``"posterior"``, with the L2 penalty alone; the sparse estimator
    has none.
    """

    names: list[str]
    params: Array
    cov: dict[str, Array]
    sdf: Array
    kappa: float
    gamma: float
    n_factors: int | None
    kappa_grid: Array | None
    cross_validated_rsquared: Array | None
    rsquared: float
    nobs: int | None = None
    n_dropped: int = 0

    def _estimates(self) -> Array:
        return self.params

    def _kind(self, kind: str | None) -> str:
        if not self.cov:
            raise ValueError(
                "the sparse estimator (n_factors) has no standard errors; they need n_factors=None"
            )
        return super()._kind(kind)

    def summary(self) -> str:
        """A text summary: the penalty, the R-squared and the nonzero coefficients."""
        sparse = (
            f", {np.count_nonzero(self.params)} nonzero coefficients" if self.n_factors is not None else ""
        )
        lines = [
            f"Kozak-Nagel-Santosh shrinkage SDF, T = {self._periods()}{sparse}",
            f"kappa = {self.kappa:.4g} (gamma = {self.gamma:.4g}), in-sample R2 = {self.rsquared:.3f}"
            + (
                f", cross-validated R2 = {np.max(self.cross_validated_rsquared):.3f}"
                if self.cross_validated_rsquared is not None
                else ""
            ),
        ]
        width = max(8, *map(len, self.names))
        se = self.std_errors() if self.cov else None
        lines.append(f"{'name':<{width}}  coefficient" + "  std. error" * (se is not None))
        for i, (name, b) in enumerate(zip(self.names, self.params, strict=True)):
            if b != 0:
                lines.append(f"{name:<{width}}  {b:11.4f}" + (f"  {se[i]:10.4f}" if se is not None else ""))
        return "\n".join(lines)


def _moments(x: Array) -> tuple[Array, Array]:
    return x.mean(axis=0), np.cov(x, rowvar=False).reshape(x.shape[1], x.shape[1])


def _kns_fit(mu: Array, sigma: Array, gamma: float, n_factors: int | None) -> Array:
    """Eq. 22 of Kozak, Nagel and Santosh (2020) or, with ``n_factors``, eq. 28 at the last step
    of the L1 path where that many coefficients are nonzero: a LASSO on Sigma^(1/2) and
    Sigma^(-1/2) mu, stacked on sqrt(gamma) I and zeros for the L2 penalty (Zou and Hastie 2005),
    solved by LARS."""
    h = len(mu)
    if n_factors is None:
        out: Array = np.linalg.solve(sigma + gamma * np.eye(h), mu)
        return out
    d, q = np.linalg.eigh(sigma)
    root = (q * np.sqrt(d)) @ q.T
    x = np.vstack([root, np.sqrt(gamma) * np.eye(h)])
    y = np.concatenate([q @ ((q.T @ mu) / np.sqrt(d)), np.zeros(h)])
    _, coefs = lars_path(x, y)
    counts = (coefs != 0).sum(axis=1)
    at = np.flatnonzero(counts == n_factors)
    # a column can leave the path and return: the last step with that many is the weakest penalty
    b: Array = coefs[at[-1]] if at.size else coefs[np.flatnonzero(counts <= n_factors)[-1]]
    return b


def _r2(mu: Array, sigma: Array, b: Array) -> float:
    """Eq. 30: the cross-sectional R-squared of the means ``mu`` priced by ``sigma @ b``."""
    e = mu - sigma @ b
    return float(1 - e @ e / (mu @ mu))


def kozak_nagel_santosh(
    returns: ArrayLike,
    *,
    kappa: float | ArrayLike | None = None,
    n_factors: int | None = None,
    pcs: bool = False,
    folds: int = 3,
    dropna: bool = False,
) -> KozakNagelSantoshResult:
    r"""Kozak, Nagel and Santosh (2020) shrinkage SDF on many portfolios, the penalty chosen out of sample.

    ``returns`` are the excess returns of many portfolios, such as ``characteristic_portfolios``; they
    are the assets the SDF prices and its candidate factors at once. The SDF is
    \(M_t = 1 - b'(F_t - \bar F)\) with

    \[ \hat b = (\Sigma + \gamma I)^{-1} \bar\mu, \qquad
       \gamma = \frac{\operatorname{tr}\Sigma}{\kappa^2 T}, \]

    the posterior mean under their prior \(b \sim N(0, \kappa^2 I/\operatorname{tr}\Sigma)\), in which
    \(\kappa\) is the root expected maximum squared Sharpe ratio per period: it shrinks most the
    coefficients of the principal components of low variance. With ``n_factors``, an L1 penalty is added
    (their eq. 28, \(\min_b (\bar\mu - \Sigma b)'\Sigma^{-1}(\bar\mu - \Sigma b) + \gamma b'b +
    \gamma_1 \sum_j |b_j|\)) at the last step of the LASSO path (the weakest penalty) with ``n_factors``
    coefficients nonzero, or in the rare case that no step has that many, the last with fewer; with
    ``pcs=True`` the portfolios are first rotated into their principal components (of the whole
    sample), on which sparsity works best in the paper.

    ``kappa=None`` chooses \(\kappa\) among 100 values from 0.001 to 10 by ``folds``-fold
    cross-validation: the periods are cut into ``folds`` consecutive blocks, \(b\) is estimated without
    each block in turn, and each \(\kappa\) is scored by the R-squared of the held-out means \(1 -
    (\bar\mu_2 - \Sigma_2\hat b)'(\bar\mu_2 - \Sigma_2\hat b) / \bar\mu_2'\bar\mu_2\) (their eq. 30),
    averaged over the blocks. An array of values is a grid to choose from, one number is used as given.
    \(\Sigma\) is the sample covariance, over T - 1. The paper uses three folds. The chosen penalty's
    cross-validated R-squared is biased upwards: judge the SDF on later data.

    The paper first removes from each portfolio its exposure to the market (regress each on the market
    return and subtract its beta times that return); do so before the call to follow it. Needs more periods
    in each estimation sample than portfolios.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.kozak_nagel_santosh(portfolios))
    Kozak-Nagel-Santosh shrinkage SDF, T = 240
    kappa = 0.3199 (gamma = 0.002444), in-sample R2 = 0.993, cross-validated R2 = 0.946
    name         coefficient  std. error
    portfolio_0      -0.0762      1.0982
    portfolio_1       0.1678      1.1852
    portfolio_2       0.4559      1.0884
    portfolio_3      -0.2141      1.1260
    portfolio_4       0.6852      1.0643
    portfolio_5      -0.0363      1.1692
    portfolio_6      -0.3322      1.1035
    portfolio_7       0.6536      1.1128
    portfolio_8       0.8049      1.0833
    portfolio_9       0.4023      1.1314
    ```
    """
    check_flag(pcs, "pcs")
    check_flag(dropna, "dropna")
    if isinstance(folds, bool) or not isinstance(folds, int | np.integer) or folds < 2:
        raise ValueError(f"folds must be an integer of at least 2, got {folds!r}")
    raw = as_panel(returns, "returns")
    x = raw[np.isfinite(raw).all(axis=1)] if dropna else raw
    if x.shape[0] == 0:
        raise ValueError("no period has complete data in returns")
    x = _check_finite(x, "returns", returns)
    check_values(x, "returns", returns)
    check_returns(x, "returns", returns)
    t, h = x.shape
    names = column_names(returns, h, "portfolio")
    if n_factors is not None and (
        isinstance(n_factors, bool) or not isinstance(n_factors, int | np.integer) or not 1 <= n_factors <= h
    ):
        raise ValueError(f"n_factors must be an integer from 1 to the {h} portfolios, got {n_factors!r}")
    grid = _KAPPAS if kappa is None else as_numbers(kappa, "kappa").ravel()
    if grid.size == 0 or not (np.isfinite(grid).all() and (grid > 0).all()):
        raise ValueError("kappa must be positive numbers")
    blocks = np.array_split(np.arange(t), folds)
    if len(blocks[-1]) < 2:  # a held-out block of one period has no covariance
        raise ValueError(f"folds must leave at least 2 periods in each block; got folds={folds}, T={t}")
    if t - max(map(len, blocks)) <= h + 1:
        raise ValueError(
            f"kozak_nagel_santosh needs more periods in each estimation sample than portfolios: with {folds} "
            f"folds of {t} periods the shortest has {t - max(map(len, blocks))}, for {h} portfolios"
        )
    if pcs:
        _, q = np.linalg.eigh(np.atleast_2d(np.cov(x, rowvar=False)))
        q = q * np.where(q.sum(axis=0) < 0, -1.0, 1.0)  # the signs LAPACK gives differ between machines
        x = x @ q[:, ::-1]
        names = [f"PC{j + 1}" for j in range(h)]

    def gamma(sigma: Array, n: int, k: float) -> float:
        return float(np.trace(sigma) / (k * k * n))

    cv = None
    if grid.size > 1:
        cv = np.zeros(grid.size)
        for block in blocks:
            out = np.ones(t, dtype=bool)
            out[block] = False
            (m1, s1), (m2, s2) = _moments(x[out]), _moments(x[block])
            if np.abs(m2).max() <= 1e-12 * np.abs(x[block]).max():
                raise ValueError(
                    f"every mean return is zero in periods {block[0]} to {block[-1]} (counted from 0), a "
                    "block held out to choose kappa, so its R-squared is undefined; leave those periods out "
                    "or give kappa"
                )
            cv += [_r2(m2, s2, _kns_fit(m1, s1, gamma(s1, int(out.sum()), k), n_factors)) for k in grid]
        cv /= folds
    k = float(grid[int(np.argmax(cv))] if cv is not None else grid[0])
    mu, sigma = _moments(x)
    g = gamma(sigma, t, k)
    b = _kns_fit(mu, sigma, g, n_factors)
    cov = {} if n_factors is not None else {"posterior": np.linalg.inv(sigma + g * np.eye(h)) / t}
    sdf = 1 - (x - mu) @ b
    return KozakNagelSantoshResult(
        names,
        b,
        cov,
        sdf,
        k,
        g,
        n_factors,
        grid if cv is not None else None,
        cv,
        _r2(mu, sigma, b),
        t,
        raw.shape[0] - t,
    )
