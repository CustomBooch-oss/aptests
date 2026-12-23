"""Linear stochastic discount factors: the Hansen-Jagannathan distance and GMM estimation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import integrate, optimize, stats

from . import _bootstrap
from ._common import (
    Array,
    Estimates,
    Lags,
    Result,
    TestResult,
    _columns,
    as_matrix,
    as_numbers,
    check_lags,
    check_level,
    check_order,
    check_regressors,
    check_returns,
    column_names,
    paired,
    pandas_module,
    takes_gross,
    with_sample,
)
from .two_pass import _long_run, nw_bandwidth

__all__ = [
    "FactorSelectionResult",
    "HJResult",
    "SDFResult",
    "hj_distance",
    "hj_factor_selection",
    "sdf_gmm",
    "weighted_chi2_sf",
]


def _ruben_cdf(x: float, w: Array, terms: int = 400) -> float | None:
    r"""\(P(\sum_i w_i Z_i^2 \le x)\) by Ruben's (1962) series of \(\chi^2\) distribution functions,
    or ``None`` if it has not converged to 1e-15 after ``terms`` terms."""
    beta, n = float(w.min()), w.size
    q = 1.0 - beta / w
    g = np.array([0.5 * float(np.sum(q**j)) for j in range(terms)])
    coef = np.empty(terms)
    coef[0] = float(np.prod(np.sqrt(beta / w)))
    total, mass = coef[0] * float(stats.chi2.cdf(x / beta, n)), coef[0]
    for k in range(1, terms):
        coef[k] = float(g[k:0:-1] @ coef[:k]) / k
        mass += coef[k]
        cdf_k = float(stats.chi2.cdf(x / beta, n + 2 * k))
        total += coef[k] * cdf_k
        if (1.0 - mass) * cdf_k < 1e-15:  # the remaining terms weigh 1 - mass, each below cdf_k
            return float(total)
    return None


def _far_tail(x: float, w: Array) -> float:
    """P(sum of w_i chi2(1) > x) for x above the mean, or P(sum < x) for x below it, to about ten digits
    where it is small (the largest weight is 1).

    The inversion integral of the moment generating function is taken along a parabola through its saddle
    point, on which the integrand falls like a normal density, so an even sum converges to the last digits;
    Imhof's integral along the imaginary axis has an absolute error of about 1e-15 instead."""
    ends = (1e-9 / x, 0.5 * (1.0 - 1e-15)) if x > w.sum() else (-(0.5 * w.size + 2.0) / x, -1e-9 / x)
    c = optimize.brentq(lambda s: float((w / (1.0 - 2.0 * w * s)).sum()) - 1.0 / s - x, *ends)
    scale = 1.0 / np.sqrt(np.sum(2.0 * w**2 / (1.0 - 2.0 * w * c) ** 2) + 1.0 / c**2)
    step = 0.05
    t = step * np.arange(180)
    s = c + 1j * scale * t + t**2 / x
    y = np.exp(-s * x - 0.5 * np.log(1.0 - 2.0 * w[:, None] * s).sum(axis=0)) / s * (1j * scale + 2.0 * t / x)
    return abs(float(step * (y.imag.sum() - 0.5 * y.imag[0]) / np.pi))


def _imhof(x: float, w: Array) -> float | None:
    """Imhof's inversion integral by Gauss-Legendre quadrature in pieces of at most one oscillation and half a
    unit (the largest weight is 1), up to where the integrand is below 1e-16: near rounding error with many
    weights. ``None`` with few, whose integrand falls too slowly."""

    def fall(u: float) -> float:
        return 0.25 * float(np.log1p((w * u) ** 2).sum()) - 37.0

    per_unit = max(x / (2.0 * np.pi), 2.0)
    most = 20_000 / per_unit
    if fall(most) < 0:
        return None
    top = float(optimize.brentq(fall, 0.0, most))
    edges = np.linspace(0.0, top, int(np.ceil(top * per_unit)) + 33)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    half, total = 0.5 * (edges[1] - edges[0]), 0.0
    for left in np.array_split(edges[:-1], 1 + 16 * len(edges) * w.size // 2_000_000):  # to save memory
        u = (left[:, None] + half * (1.0 + nodes)).ravel()
        wu = np.outer(u, w)
        y = np.sin(0.5 * np.arctan(wu).sum(axis=1) - 0.5 * x * u) / u
        y *= np.exp(-0.25 * np.log1p(wu * wu).sum(axis=1))
        total += half * float((y.reshape(-1, 16) @ weights).sum())
    return 0.5 + total / np.pi


def weighted_chi2_sf(x: float, weights: ArrayLike) -> float:
    r"""Survival function of a weighted sum of independent \(\chi^2_1\) variables (Imhof 1961).

    Returns \(P\left(\sum_i w_i Z_i^2 > x\right)\) for independent standard normal \(Z_i\) and
    weights \(w_i \ge 0\): exactly for equal weights, by Ruben's (1962) series or Imhof's (1961) inversion
    in the middle, and where the probability on either side is below 1% by a sum along a contour through
    the saddle point, which keeps its relative accuracy however small that probability is.
    """
    w = as_numbers(weights, "weights").ravel()
    if w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be a non-empty array of non-negative numbers")
    if not np.isfinite(x):
        raise ValueError("x must be a finite number")
    w = w[w > 0.0]
    if w.size == 0:
        return float(x < 0.0)
    if x <= 0.0:
        return 1.0
    x, w = x / w.max(), w / w.max()  # the quadrature below has absolute tolerances
    if w.max() - w.min() <= 1e-12 * w.max():  # equal weights: a scaled chi-square, exactly
        return float(stats.chi2.sf(x / w.mean(), w.size))
    lower = _ruben_cdf(x, w)
    if lower is not None and lower < 0.5:  # small x, where Imhof's integral converges slowly
        return 1.0 - lower
    if stats.chi2.sf(x, w.size) == 0.0:  # an upper bound, as no weight is above 1
        return 0.0
    if x != w.sum():
        tail = _far_tail(x, w)
        if tail < 0.01:  # where its error is below 1e-8 of the probability
            return tail if x > w.sum() else 1.0 - tail

    value = _imhof(x, w)
    if value is not None:
        return float(min(1.0, max(0.0, value)))

    # sin(theta(u)) with theta = a(u) - x u / 2 and a(u) = sum(arctan(w u)) / 2, which is smooth.
    def a(u: float) -> float:
        return 0.5 * float(np.arctan(w * u).sum())

    def decay(u: float) -> float:  # by logarithms, as the product overflows with hundreds of weights
        return float(np.exp(-0.25 * np.log1p((w * u) ** 2).sum())) / u

    def full(u: float) -> float:
        if u == 0.0:
            return 0.5 * (float(w.sum()) - x)
        return float(np.sin(a(u) - 0.5 * x * u)) * decay(u)

    # Head by plain quadrature over a few oscillations; the tail is a Fourier integral
    # (QUADPACK QAWF) of the smooth factors sin(a) and cos(a) times the decay.
    split = 8.0 * np.pi / x
    head = integrate.quad(full, 0.0, split, limit=500, epsabs=1e-13, epsrel=1e-11)[0]
    tail_cos = integrate.quad(
        lambda u: np.sin(a(u)) * decay(u), split, np.inf, epsabs=1e-13, weight="cos", wvar=0.5 * x
    )[0]
    tail_sin = integrate.quad(
        lambda u: np.cos(a(u)) * decay(u), split, np.inf, epsabs=1e-13, weight="sin", wvar=0.5 * x
    )[0]
    value = 0.5 + (head + tail_cos - tail_sin) / np.pi
    return float(min(1.0, max(0.0, value)))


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
    bootstrap: int = 0,
    rng: int | np.random.Generator | None = None,
) -> HJResult:
    r"""Hansen and Jagannathan (1997) distance of the linear SDF \(m_t = \lambda_0 + \lambda_1' f_t\).

    \[ \delta^2 = \min_\lambda\, g(\lambda)' G^{-1} g(\lambda), \qquad g(\lambda) = E[R_t m_t] - q,
    \qquad G = E[R_t R_t'], \]

    where \(G\) is the second-moment matrix of the returns and \(q\) are the prices (1 for gross
    returns, the default). \(\delta\) is the largest pricing error the SDF makes on any portfolio of
    the assets with unit second moment, so models with different factors can be compared on the same
    assets.

    The test of \(\delta = 0\) uses the Jagannathan and Wang (1996) limit: \(T\hat\delta^2\) is a
    weighted sum of \(N - K - 1\) independent \(\chi^2_1\) variables, with weights the non-zero
    eigenvalues of

    \[ S^{1/2} G^{-1/2} \left(I - G^{-1/2} D (D' G^{-1} D)^{-1} D' G^{-1/2}\right) G^{-1/2} S^{1/2}, \]

    where \(D = E[R_t Y_t']\) with \(Y_t = [1, f_t']'\), and \(S\) is the covariance of
    \(R_t m_t - q\) (Newey-West with ``lags``). The p-value comes from Imhof's (1961) inversion.
    ``lags="auto"`` chooses one number from \(R_t m_t - q\) and uses it for the covariances too.

    The test over-rejects unless T is many times N: with 25 test assets priced exactly by one factor it
    rejected 25% of the time at the 5% level with T = 120, 13% with T = 240 and 7% with T = 600
    (10,000 samples). ``bootstrap`` replaces its p-value with one
    from ``bootstrap`` resamples of the periods (in circular blocks of ``lags + 1``), with the
    pricing errors recentred at their sample values so that the null holds in the resamples
    (Hall and Horowitz 1996).
    """
    check_lags(lags)
    _bootstrap.check_draws(bootstrap)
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
    off = np.flatnonzero((r.min(axis=0) <= 0) | (med < 0.5) | (med > 2))
    if prices is None and off.size:
        raise ValueError(
            f"test_assets column {_columns(test_assets, n, off[:1])[0]} does not look like gross returns "
            "(positive, around 1), but with prices left out hj_distance prices every asset at 1, as gross "
            "returns: pass 1 + r (excess returns: 1 + r + risk_free, returns in percent: 1 + r / 100)"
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
    if lags == "auto" and not bootstrap:  # one lag for the test and both covariances
        lags = nw_bandwidth(e_t - e_t.mean(axis=0))
    s = _long_run(e_t - e_t.mean(axis=0), lags)
    g_isqrt = evecs @ np.diag(evals**-0.5) @ evecs.T
    proj = np.eye(n) - g_isqrt @ d @ dgd_inv @ d.T @ g_isqrt
    s_vals, s_vecs = np.linalg.eigh(s)
    s_sqrt = s_vecs @ np.diag(np.sqrt(np.clip(s_vals, 0.0, None))) @ s_vecs.T
    mat = s_sqrt @ g_isqrt @ proj @ g_isqrt @ s_sqrt
    weights = np.clip(np.sort(np.linalg.eigvalsh(0.5 * (mat + mat.T)))[::-1][: n - k - 1], 0.0, None)

    stat = t * delta2
    df: tuple[float, ...]
    if bootstrap:
        target = d @ lam  # recentring: the resampled pricing errors are measured from q + err

        def draw(ix: np.ndarray) -> float:
            rb, yb = r[ix], y[ix]
            db = rb.T @ yb / t
            a = db.T @ np.linalg.inv(rb.T @ rb / t)
            eb = db @ np.linalg.solve(a @ db, a @ target) - target
            return float(t * eb @ np.linalg.solve(rb.T @ rb / t, eb))

        draws = _bootstrap.resample(
            _bootstrap.block_indices(t, bootstrap, lags, np.random.default_rng(rng), n + 1), draw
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
        "robust": _long_run(psi_rob - psi_rob.mean(axis=0), lags) / t,
        "misspecification_robust": _long_run(psi_mis - psi_mis.mean(axis=0), lags) / t,
    }
    test = TestResult("Jagannathan-Wang HJ", stat, pval, dist, df, "HJ distance = 0")
    return HJResult(
        float(np.sqrt(delta2)), lam, test, weights, t, ["const", *column_names(factors, k, "factor")], cov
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
    premia. ``lags`` and ``prices`` are as in ``hj_distance``.
    """
    check_level(confidence_level)
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    check_order(prices, "prices", column_names(test_assets, r.shape[1], "asset"), "test_assets")
    names = column_names(factors, f.shape[1], "factor")
    if len(set(names)) < len(names):
        raise ValueError(f"the factors need distinct names to be told apart; got {', '.join(names)}")
    threshold = (1.0 - confidence_level) / len(names)
    keep, dropped, steps = list(range(len(names))), [], []
    res: HJResult | None = None
    while keep:
        res = hj_distance(r, f[:, keep], prices=prices, lags=lags)
        tstats = res.tstats("misspecification_robust")[1:]
        steps.append({names[j]: float(v) for j, v in zip(keep, tstats, strict=True)})
        weak = [i for i, v in enumerate(tstats) if 2 * stats.norm.sf(abs(v)) > threshold]
        if not weak:
            break
        dropped.append(names[keep.pop(min(weak, key=lambda i: abs(tstats[i])))])
        res = None
    if res is not None:
        res = replace(res, names=["const", *(names[j] for j in keep)])
    return FactorSelectionResult([names[j] for j in keep], dropped, steps, threshold, res, names)


@with_sample
def sdf_gmm(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    weighting: Literal["ols", "gls"] = "ols",
    intercept: bool = True,
    lags: Lags = 0,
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

    \[ J = T\,\hat e' \hat\Omega^{+} \hat e \sim \chi^2_{N - P}, \]

    where \(\hat e\) are the pricing errors, \(\hat\Omega\) their asymptotic covariance and
    \(P\) the number of parameters (Cochrane 2005, ch. 11). It over-rejects unless T is many times N:
    with 25 test assets priced exactly by one factor it rejected 27% of the time at the 5% level with
    T = 120, 14% with T = 240 and 8% with T = 600, where the exact GRS test kept 5% (10,000 samples).
    ``lags="auto"`` chooses one number of Newey-West lags from the moments of the
    misspecification-robust covariance and uses it throughout.
    """
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    t, k = f.shape
    n = r.shape[1]
    p = k + int(intercept)
    if weighting not in ("ols", "gls"):
        raise ValueError("weighting must be 'ols' or 'gls'")
    if n <= p:
        raise ValueError(f"sdf_gmm needs more test assets than parameters: N={n} <= {p}")
    check_lags(lags)
    if t <= n - p:
        # The pricing errors' covariance then has rank T - 1 < N - P, the J test's degrees of freedom.
        raise ValueError(f"sdf_gmm needs T > N - P for its J test; got T={t}, N={n}, P={p}")
    check_regressors(f, "factors", factors)
    rc, fc = r - r.mean(axis=0), f - f.mean(axis=0)
    if weighting == "gls":
        if t <= n:
            raise ValueError(f"GLS weights need T > N to invert the return covariance; got T={t}, N={n}")
    d = rc.T @ fc / t
    x = np.hstack([np.ones((n, 1)), d]) if intercept else d
    size = np.abs(x).max(axis=0)
    if size.min() == 0 or np.linalg.matrix_rank(x / size) < p:
        raise ValueError(
            "the covariances of the test assets with the factors are collinear"
            + (" with the intercept" if intercept else "")
            + ", so b is not identified (see rank_test)"
        )
    if t > n:  # a copy of an asset would count in the degrees of freedom of the J test
        check_returns(r, "test_assets", test_assets)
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
        lags = nw_bandwidth(psi_mis - psi_mis.mean(axis=0))
    cov = {
        "robust": _long_run(psi - psi.mean(axis=0), lags) / t,
        "misspecification_robust": _long_run(psi_mis - psi_mis.mean(axis=0), lags) / t,
    }
    phi = core - psi @ x.T  # influence functions of the pricing errors
    omega = _long_run(phi - phi.mean(axis=0), lags)
    stat = float(t * err @ np.linalg.pinv(omega, rcond=1e-10, hermitian=True) @ err)
    null = "E[R m] = alpha" if intercept else "E[R m] = 0"
    test = TestResult("GMM J test", stat, float(stats.chi2.sf(stat, n - p)), "chi2", (n - p,), null)
    names = column_names(factors, k, "factor")
    return SDFResult(
        params,
        fc.T @ fc / t @ b,
        err,
        test,
        t,
        (["alpha"] if intercept else []) + names,
        cov,
        column_names(test_assets, n, "asset"),
    )
