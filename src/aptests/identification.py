"""Tests for useless factors and for identification of a beta-pricing model."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace
from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy import integrate, optimize, special, stats

from . import _bootstrap, _fixed_b
from ._base import Array, Lags, check_flag, check_lags, check_level
from ._hac import llsw_lags, long_run, nw_bandwidth, nw_lag, nw_pilot, or_one
from ._inputs import (
    as_numbers,
    check_assets,
    check_order,
    check_regressors,
    check_returns,
    column_names,
    paired,
)
from ._regression import logdet, residual_cov
from ._results import BetaTests, Result, TestResult
from ._sample import record_factors, warns_of_risk_free, with_sample

__all__ = [
    "PremiaIntervalResult",
    "beta_test",
    "premia_confidence_set",
    "premia_interval",
    "premia_test",
    "rank_test",
]


def _sym_power(a: Array, power: float) -> Array:
    vals, vecs = np.linalg.eigh(0.5 * (a + a.T))
    if vals.min() <= 0:
        raise ValueError("covariance matrix is not positive definite (collinear returns?)")
    out: Array = (vecs * vals**power) @ vecs.T
    return out


def _less_average(d: Array) -> Array:
    """The assets less their average, up to the sign, from their differences ``d`` to one of them: the same
    whichever asset that is, and so are automatic lags chosen from them. Two assets keep their one
    difference, the same in either order: less their average they would cancel in ``nw_bandwidth``, which
    adds up the columns."""
    if d.shape[1] == 1:
        return d
    x = np.column_stack([d, np.zeros(len(d))])
    out: Array = x - x.mean(axis=1, keepdims=True)
    return out


def _betas(f: Array, r: Array) -> tuple[Array, Array, Array, Array]:
    """OLS betas ``B`` (N x K), residuals ``e``, factor covariance and ``a = (f_t - f_bar)' V_f^-1``
    (T x K). ``sqrt(T) vec(B_hat - B)`` (column-stacked) has the long-run covariance of
    the rows ``kron(a_t, e_t)``; callers take only the blocks or projections they need, which is
    linear in those rows."""
    t = f.shape[0]
    fc = f - f.mean(axis=0)
    rc = r - r.mean(axis=0)
    v_f = fc.T @ fc / t
    v_f_inv = np.linalg.inv(v_f)
    b = (rc.T @ fc / t) @ v_f_inv
    e = rc - fc @ b.T
    a = fc @ v_f_inv  # T x K
    return b, e, v_f, a


def _beta_lags(f: Array, r: Array, lags: Lags, bootstrap: int, differenced: bool) -> Lags:
    """``lags`` for a test of the betas, with ``"auto"`` resolved: the Newey-West 1994 lag of the rows
    ``kron(a_t, e_t)`` of ``_betas`` or, with ``bootstrap``, the lags for blocks of the residuals.
    ``differenced``: ``r`` holds differences of the test assets."""
    if lags != "auto":
        return _bootstrap.auto_lags(lags, bootstrap, f)
    _, e, _, a = _betas(f, r)
    if differenced:
        e = _less_average(e)
    if bootstrap:
        return _bootstrap.auto_lags(lags, bootstrap, e)
    return nw_bandwidth(((a * f.std(axis=0))[:, :, None] * e[:, None, :]).reshape(len(f), -1))


def _check(t: int, k: int, n: int, test: str, differenced: bool = False) -> None:
    """Refuse T <= n + k + 1, stated in the caller's N: ``n`` is one less when the test works on the
    differences of the test assets."""
    if t <= n + k + 1:
        rule = "T > N + K" if differenced else "T > N + K + 1"
        raise ValueError(f"{test} needs {rule}; got T={t}, K={k}, N={n + int(differenced)}")


def _wald(f: Array, r: Array, lags: Lags) -> tuple[Array, Array, Array]:
    """Robust Wald statistics of ``beta_k = 0`` for every factor, with the betas and residuals."""
    t = r.shape[0]
    b, e, _, a = _betas(f, r)
    out = np.empty(f.shape[1])
    for j in range(f.shape[1]):
        s = long_run(a[:, j : j + 1] * e, lags)  # block j of the long-run covariance
        out[j] = t * b[:, j] @ np.linalg.solve(s, b[:, j])
    return out, b, e


def _windows(x: Array, block: int) -> tuple[Array, Array]:
    """The sums of ``x`` over the ``block`` periods up to each period, split at the edge of its block: the
    part inside the block and the part in the block before (blocks x ``block`` x columns, one block of
    zeros after the last)."""
    count = -(-len(x) // block) + 1
    padded = np.zeros((count * block, x.shape[1]))
    padded[: len(x)] = x
    head: Array = np.cumsum(padded.reshape(count, block, -1), axis=1)
    tail = np.zeros_like(head)
    tail[1:] = head[:-1, -1:] - head[:-1]
    return head, tail


def _cross(a: Array, b: Array) -> Array:
    """``a' b`` summed over the first two axes: blocks, and the periods in them."""
    out: Array = a.reshape(-1, a.shape[2]).T @ b.reshape(-1, b.shape[2])
    return out


def _wald_draws(e: Array, a: Array, z: Array, j: int, signs: np.ndarray, lags: int) -> Array:
    """``_wald`` of factor ``j`` for each row ``w`` of wild-bootstrap ``signs`` (draws x T), which are
    constant over blocks of ``lags + 1`` periods.

    With the factors fixed and column ``j`` of the null betas zero, the bootstrap betas of factor ``j``
    are ``(a_j e)' w / T`` and the residuals ``w e - Z X``, with ``Z`` an orthonormal basis of
    ``[1, f - f_bar]`` and ``X = Z'(w e)``. The Newey-West covariance of ``m_t`` is ``C'C / (T (lags + 1))``,
    ``C`` the sums of ``m`` over every window of ``lags + 1`` periods. A window touches two blocks at most,
    so with ``H`` and ``P`` the two parts (``_windows``) of ``a_j e`` and ``R`` the windows of ``a_j Z``,
    ``C = v_b H + v_(b-1) P - R X``, ``v`` the signs of the blocks. All products of ``H``, ``P`` and ``R`` are
    formed once, block by block: no regression is rerun.
    """
    t, n = e.shape
    m, block = z.shape[1], lags + 1
    ae = a[:, j : j + 1] * e
    head, tail = _windows(ae, block)
    r = np.add(*_windows(a[:, j : j + 1] * z, block))
    fixed, rr = _cross(head, head) + _cross(tail, tail), _cross(r, r)
    hr = np.swapaxes(head, 1, 2)[:-1] @ r[:-1] + np.swapaxes(tail, 1, 2)[1:] @ r[1:]
    starts = np.arange(0, t, block)
    ze = np.add.reduceat((z[:, :, None] * e[:, None, :]).reshape(t, m * n), starts)
    beta = np.add.reduceat(ae, starts) / t
    v = signs[:, ::block]
    out = np.empty(len(signs))
    # draws, and blocks, at a time: each takes an N x N matrix, and a draw its signs
    size = max(1, 2_000_000 // max(n**2, v.shape[1]))
    for i in range(0, len(signs), size):
        w = v[i : i + size].astype(float)
        x = (w @ ze).reshape(-1, m, n)
        half = np.swapaxes(x, 1, 2) @ (rr / 2) @ x - (w @ hr.reshape(-1, n * m)).reshape(-1, n, m) @ x
        for q in range(1, len(starts) if lags else 0, size):
            stop = min(q + size, len(starts))
            pairs = np.swapaxes(head[q:stop], 1, 2) @ tail[q:stop]
            half += ((w[:, q:stop] * w[:, q - 1 : stop - 1]) @ pairs.reshape(-1, n * n)).reshape(-1, n, n)
        s = (fixed + half + np.swapaxes(half, 1, 2)) / (t * block)
        b = w @ beta
        out[i : i + size] = t * np.sum(b * np.linalg.solve(s, b[:, :, None])[:, :, 0], axis=1)
    return out


@with_sample
def beta_test(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    null: Literal["zero", "equal"] = "zero",
    robust: bool = False,
    lags: Lags = 0,
    fixed_b: bool = False,
    dropna: bool = False,
    bootstrap: int | None = None,
    rng: int | np.random.Generator | None = None,
) -> BetaTests:
    r"""Test, factor by factor, that all test assets have zero beta on it (a useless factor), or equal betas.

    Kan and Zhang (1999) show that a factor whose betas are all zero can still look priced in
    two-pass regressions. A factor whose betas are not significantly different from zero should
    not be trusted, whatever its risk-premium t-statistic.

    By default the test of \(\beta_{1k} = \dots = \beta_{Nk} = 0\) for factor \(k\) is the exact
    F test

    \[ F_k = \frac{T - K - N}{N}\left(\frac{|\hat\Sigma_{-k}|}{|\hat\Sigma|} - 1\right)
    \sim F(N,\ T - K - N), \]

    where \(\hat\Sigma\) and \(\hat\Sigma_{-k}\) are the MLE residual covariances of the regressions
    of the test assets on a constant and all factors, and on a constant and all factors but
    \(k\). It is exact under i.i.d. normal residuals.

    With ``robust=True`` it is instead the Wald test

    \[ W_k = T\, \hat\beta_k' \hat S_{kk}^{-1} \hat\beta_k, \]

    where \(\hat S_{kk}\) is the heteroskedasticity-robust (Newey-West with ``lags``) asymptotic
    covariance of \(\sqrt T \hat\beta_k\). Use it when the residual variance moves with the factor
    being tested. Its p-values are from a wild bootstrap: ``bootstrap`` (999) samples generated with factor
    \(k\)'s betas set to zero and the residuals multiplied by random signs (shared across assets in a period,
    and over blocks of ``lags + 1`` periods). ``rng`` seeds them: without it the p-values differ a little from
    call to call. ``bootstrap=0`` (and ``lags="andrews"``, which has no number of lags) gives the limit,
    \(\chi^2_N\), which rejects a useless factor far too often: with 25 assets 71% of the time at the 5%
    level at T = 120 and 12% at T = 720, against 6% and 5% for the bootstrap.

    With ``null="equal"`` the null is instead \(\beta_{1k} = \dots = \beta_{Nk}\): a factor on
    which every asset loads alike cannot explain why their mean returns differ, so its premium is
    not identified from the cross-section with an intercept (Burnside 2016). The tests are the
    ones above applied to the \(N - 1\) differences \(R_{1t} - R_{it}\), whose betas are all
    zero exactly when the betas are equal; with ``robust=False`` the statistic is
    \(F(N - 1,\ T - K - N + 1)\) and does not depend on which asset is subtracted.

    ``fixed_b=True`` (with ``robust=True``) takes the p-values from the fixed-b distribution of Kiefer and
    Vogelsang (2005) for the Newey-West lags used instead. With many assets that is not enough here: 38%
    with 25 assets at T = 120.

    Returns a tuple with one result per factor, in the order of the columns of ``factors``, which also has
    their ``names``, ``statistics`` and ``pvalues`` as a whole and ``to_frame()``.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> factors[:, 2] = 0.04 * rng.standard_normal(240)  # a factor the portfolios do not load on
    >>> tests = apt.beta_test(portfolios, factors)
    >>> print(tests)
    Beta test, factor_0: 186.2 ~ F(10, 227), p = 1.87e-103 (null: beta = 0)
    Beta test, factor_1: 126.6 ~ F(10, 227), p = 5.68e-87 (null: beta = 0)
    Beta test, factor_2: 0.9925 ~ F(10, 227), p = 0.451 (null: beta = 0)
    >>> print(tests.pvalues.round(3))
    [0.    0.    0.451]
    ```
    """
    if null not in ("zero", "equal"):
        raise ValueError(f"null must be 'zero' or 'equal', got {null!r}")
    check_lags(lags)
    bootstrap = _bootstrap.default_draws(bootstrap if robust and not fixed_b else bootstrap or 0, lags)
    if (lags or bootstrap or fixed_b) and not robust:
        raise ValueError("lags, fixed_b and bootstrap apply only with robust=True")
    if fixed_b and bootstrap:
        raise ValueError("fixed_b=True replaces the p-values of the bootstrap; choose one")
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    if null == "equal":
        if r.shape[1] < 2:
            raise ValueError("beta_test with null='equal' needs at least 2 test assets")
        scale = np.abs(r).max()
        r = r[:, :1] - r[:, 1:]
        for i in np.flatnonzero(r.std(axis=0) <= 1e-12 * scale):
            raise ValueError(f"test_assets columns 0 and {i + 1} are the same, up to a constant")
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    _check(t, k, n, "beta_test", null == "equal")
    check_regressors(f, "factors", factors)
    if null == "equal":  # the test runs on the differences, so they must not be spanned
        given = [c[1:] if c == f"_{i}" else c for i, c in enumerate(column_names(test_assets, n + 1, ""))]
        pairs = SimpleNamespace(columns=[f"{given[0]} - {c}" for c in given[1:]])
        check_assets(f, r, "differences of test_assets", "factors", pairs)
    else:
        check_assets(f, r, "test_assets", "factors", test_assets)
    names = column_names(factors, k, "factor")
    label, hypothesis = (
        ("beta test", "beta = 0") if null == "zero" else ("equal-beta test", "beta_1 = ... = beta_N")
    )
    out = []
    if robust:
        record_factors(k)
        lags = _beta_lags(f, r, lags, bootstrap, null == "equal")
        wald, _, e = _wald(f, r, lags)
        df: tuple[float, ...]
        if bootstrap:
            rng = np.random.default_rng(rng)
            fc = f - f.mean(axis=0)
            a = _betas(f, r)[3]
            z = np.linalg.qr(np.column_stack([np.ones(t), fc]))[0]
            pvals = []
            for j in range(k):
                draws = _wald_draws(e, a, z, j, _bootstrap.sign_weights(t, bootstrap, lags, rng), int(lags))
                pvals.append(_bootstrap.pvalue(float(wald[j]), draws))
            dist, df = _bootstrap.label("wild", bootstrap), ()
        else:
            pvals = [float(stats.chi2.sf(w, n)) for w in wald]
            dist, df = "chi2", (n,)
        for j in range(k):
            out.append(
                TestResult(f"Robust {label}, {names[j]}", float(wald[j]), pvals[j], dist, df, hypothesis)
            )
        return BetaTests(out)
    x = np.hstack([np.ones((t, 1)), f])
    full = logdet(residual_cov(r, x))
    d2 = t - k - n
    for j in range(k):
        dropped = logdet(residual_cov(r, np.delete(x, j + 1, axis=1)))
        stat = float(d2 / n * np.expm1(dropped - full))
        out.append(
            TestResult(
                f"{label.capitalize()}, {names[j]}",
                stat,
                float(stats.f.sf(stat, n, d2)),
                "F",
                (n, d2),
                hypothesis,
            )
        )
    return BetaTests(out)


def _kp(f: Array, r: Array, lags: Lags, closest: bool = True) -> tuple[float, Array | None, Array]:
    """Kleibergen-Paap statistic of ``rank(B) = K - 1``, the closest reduced-rank betas (in the
    metric of the statistic; ``None`` unless ``closest``, which saves two eigendecompositions) and the
    residuals."""
    t, k = f.shape
    b, e, v_f, a = _betas(f, r)
    sigma = e.T @ e / t
    left, right = _sym_power(sigma, -0.5), _sym_power(v_f, 0.5)
    theta = left @ b @ right
    u, sv, vt = np.linalg.svd(theta, full_matrices=True)
    u2, v_k = u[:, k - 1 :], vt[-1]
    lam = u2.T @ theta @ v_k
    # vec(left B right) = (right kron left) vec(B), so kron(v_k', u2') vec(.) of the rows
    # kron(a_t, e_t) is (a_t' right v_k) u2' left e_t
    omega = long_run((a @ (right @ v_k))[:, None] * (e @ (u2.T @ left).T), lags)
    stat = float(t * lam @ np.linalg.solve(omega, lam))
    if not closest:
        return stat, None, e
    b_null = b - sv[k - 1] * _sym_power(sigma, 0.5) @ np.outer(u[:, k - 1], v_k) @ _sym_power(v_f, -0.5)
    return stat, b_null, e


def _kp_draws(f: Array, e: Array, b_null: Array, signs: np.ndarray) -> Array:
    """``_kp`` (without lags) of ``f`` and the sample ``f b_null' + w e`` for each row ``w`` of ``signs``
    (draws x T, of signs), without forming the sample: only ``w`` changes between draws, and the moments
    that depend on it are linear in ``w`` or need ``X = Z'(w e)`` only, with ``Z`` an orthonormal basis of
    ``[1, f - f_bar]``. The residuals of the regression on ``[1, f]`` are ``e* = w e - Z X``, so with
    ``w`` of signs (``w^2 = 1``) the betas are ``b_null + X' Z'a / T``, their residual covariance
    ``(e'e - X'X) / T`` and the covariance of the moments, with ``s = a c`` for the combination ``c`` of
    the factors' weights the statistic takes, ``sum_t s_t^2 e*_t e*_t'`` = ``M(c) - Y'X - X'Y + X' R X``,
    ``M = sum_t s_t^2 e_t e_t'`` and ``R = sum_t s_t^2 z_t z_t'`` (quadratic in ``c``, so formed from the
    ``K (K+1) / 2`` products of the columns of ``a``) and ``Y = sum_t s_t^2 w_t z_t e_t'``."""
    t, k = f.shape
    fc = f - f.mean(axis=0)
    v_f = fc.T @ fc / t
    a = fc @ np.linalg.inv(v_f)
    right = _sym_power(v_f, 0.5)
    z = np.linalg.qr(np.column_stack([np.ones(t), fc]))[0]
    ee, za = e.T @ e, z.T @ a / t
    pairs = [(i, j) for i in range(k) for j in range(i + 1)]
    m_ij, r_ij = ([x.T @ (a[:, [i]] * a[:, [j]] * x) for i, j in pairs] for x in (e, z))
    out = np.empty(len(signs))
    for d, sign in enumerate(signs):
        w = sign.astype(float)
        x = (z.T * w) @ e
        b = b_null + x.T @ za
        left = _sym_power((ee - x.T @ x) / t, -0.5)
        theta = left @ b @ right
        u, _, vt = np.linalg.svd(theta, full_matrices=True)
        u2, v_k = u[:, k - 1 :], vt[-1]
        lam = u2.T @ theta @ v_k
        c = right @ v_k
        cc = [c[i] * c[j] * (1 + (i != j)) for i, j in pairs]
        m, rr = (sum(q * p for q, p in zip(cc, parts, strict=True)) for parts in (m_ij, r_ij))
        yx = ((z.T * ((a @ c) ** 2 * w)) @ e).T @ x
        sigma = m - yx - yx.T + x.T @ rr @ x
        q = u2.T @ left
        out[d] = t * lam @ np.linalg.solve(q @ sigma @ q.T / t, lam)
    return out


@with_sample
def rank_test(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    intercept: bool = True,
    lags: Lags = 0,
    dropna: bool = False,
    bootstrap: int | None = None,
    rng: int | np.random.Generator | None = None,
) -> TestResult:
    r"""Test that the betas have reduced rank, so the risk premia are not identified.

    The beta-pricing model \(E[R] = \gamma_0 \mathbf 1_N + B\gamma_1\) identifies the premia only if
    \([\mathbf 1_N, B]\) has full column rank \(K + 1\) (with ``intercept=False``, if \(B\) has rank
    \(K\)). A useless factor, a factor whose betas are the same for every asset, or factors whose
    betas are linear combinations of each other all break this, and then two-pass estimates and
    their t-statistics are unreliable (Kan and Zhang 1999; Gospodinov, Kan and Robotti 2017).
    Rejecting the null of reduced rank is evidence that the model is identified.

    The statistic is the Kleibergen and Paap (2006) rank test of \(B\) (N x K, ``intercept=False``)
    or of the betas of \(N - 1\) return differences, which removes the \(\mathbf 1_N\) column
    (``intercept=True``; \(N\) then stands for \(N - 1\) from here on). With
    \(\Theta = \hat\Sigma^{-1/2} \hat B \hat V_f^{1/2}\) and its singular value decomposition
    \(U S V'\), let \(U_2\) hold the last \(N - K + 1\) left singular vectors and
    \(v_K\) the last right singular vector. Then

    \[ \text{KP} = T\, \lambda' \hat\Omega^{-1} \lambda, \qquad
    \lambda = U_2' \Theta v_K, \]

    where \(\hat\Omega\) is the robust (Newey-West with ``lags``) asymptotic covariance of
    \(\sqrt T \lambda\). Under homoskedastic errors it reduces to the Cragg and Donald (1997)
    statistic \(T s_K^2\), with \(s_K\) the smallest singular value of \(\Theta\). For one factor
    it equals the statistic of ``beta_test(robust=True)``, with ``null="equal"`` if ``intercept=True``.

    The p-value is from a wild bootstrap: ``bootstrap`` (999) samples are generated from the
    closest reduced-rank betas (\(\Theta\) with its smallest singular value set to zero) and the
    residuals multiplied by random signs, shared across assets in a period and over blocks of
    ``lags + 1`` periods. ``rng`` seeds them: without it the p-value differs a little from call to call.
    ``bootstrap=0`` (and ``lags="andrews"``, which has no number of lags) gives the limit,
    \(\chi^2_{N-K+1}\), as in the paper. It rejects a true null far too often with many assets, so that a
    model looks identified when it is not: with 25 assets 68% of the time at the 5% level at T = 120 and
    12% at T = 720, against 6% and 4% for the bootstrap. The bootstrap too rejects too often when the assets
    are nearly as many as the periods: 12% with 100 assets at T = 120, against 6% at T = 240.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.rank_test(portfolios, factors, rng=0))
    Kleibergen-Paap rank test: 423.3 ~ wild bootstrap, 999 draws, p = 0.001 (null: rank([1, B]) = K)
    >>> factors[:, 2] = 0.04 * rng.standard_normal(240)  # a factor the portfolios do not load on
    >>> print(apt.rank_test(portfolios, factors, rng=0))
    Kleibergen-Paap rank test: 4.598 ~ wild bootstrap, 999 draws, p = 0.759 (null: rank([1, B]) = K)
    ```
    """
    check_lags(lags)
    bootstrap = _bootstrap.default_draws(bootstrap, lags)
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    check_regressors(f, "factors", factors)
    if r.shape[0] > r.shape[1] + f.shape[1]:  # fewer periods are refused below
        check_assets(f, r, "test_assets", "factors", test_assets)
    if intercept:
        if r.shape[1] < 2:
            raise ValueError("rank_test with intercept=True needs at least two test assets")
        r = r[:, :-1] - r[:, -1:]
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    if n < k:
        raise ValueError(f"rank_test needs at least K test assets ({k}){' plus one' if intercept else ''}")
    _check(t, k, n, "rank_test", intercept)
    lags = _beta_lags(f, r, lags, bootstrap, intercept)
    stat, b_null, e = _kp(f, r, lags, closest=bool(bootstrap))
    df = n - k + 1
    null = "rank([1, B]) = K" if intercept else "rank(B) = K - 1"
    if not bootstrap:
        return TestResult(
            "Kleibergen-Paap rank test", stat, float(stats.chi2.sf(stat, df)), "chi2", (df,), null
        )
    assert b_null is not None
    base = (f - f.mean(axis=0)) @ b_null.T
    signs = _bootstrap.sign_weights(t, bootstrap, lags, np.random.default_rng(rng))
    if lags == 0:
        draws = _kp_draws(f, e, b_null, signs)
    else:
        draws = np.array([_kp(f, base + e * w[:, None], lags, closest=False)[0] for w in signs])
    p = _bootstrap.pvalue(stat, draws)
    return TestResult("Kleibergen-Paap rank test", stat, p, _bootstrap.label("wild", bootstrap), (), null)


def _ar(f: Array, r: Array, gamma: Array, lags: Lags, differenced: bool = False) -> float:
    """Anderson-Rubin statistic. ``differenced``: ``r`` holds differences of the test assets."""
    t = f.shape[0]
    b, e, v_f, _ = _betas(f, r)
    err = r.mean(axis=0) - b @ gamma
    w = (f - f.mean(axis=0)) @ np.linalg.solve(v_f, gamma)
    h = (r - r.mean(axis=0)) - e * w[:, None]  # influence of R_bar - B_hat gamma
    if lags == "auto":
        lags = nw_bandwidth(_less_average(h) if differenced else h)
    return float(t * err @ np.linalg.solve(long_run(h, lags), err))


def _ar_curve(
    f: Array, r: Array, lags: int | Literal["auto", "llsw"], differenced: bool = False
) -> Callable[[float], tuple[float, int]]:
    """``_ar`` of one factor, and its lags, as a function of its premium, without another pass over the
    periods.

    The influence ``h`` in ``_ar`` is ``u - c v`` with ``u = r - r_bar``, ``v = e (f - f_bar)`` and
    ``c = gamma / var(f)``, so its autocovariances are quadratic in ``c``. Their three parts are computed
    once for each lag, and the automatic lag needs no more than the autocovariances.
    """
    t = len(r)
    b, e, v_f, _ = _betas(f, r)
    mean = r.mean(axis=0)
    u, v = r - mean, e * (f - f.mean(axis=0))
    if lags == "llsw":
        lags = llsw_lags(t)

    def parts(lag: int, u: Array = u, v: Array = v) -> Array:
        n, m = u.shape[1], np.hstack([u, v])
        g = m[lag:].T @ m[: t - lag] / t
        return np.array([g[:n, :n], -g[:n, n:] - g[n:, :n], g[n:, n:]])

    @cache
    def total(last: int) -> Array:
        """The Newey-West sum of the parts: the long-run covariance is this times ``(1, c, c^2)``."""
        half = parts(0) / 2
        for lag in range(1, last + 1):
            half = half + (1 - lag / (last + 1)) * parts(lag)
        out: Array = half + np.swapaxes(half, 1, 2)
        return out

    pilot = np.empty(0)
    if lags == "auto":
        uv = (_less_average(u), _less_average(v)) if differenced else (u, v)
        pilot = np.array([parts(lag, *uv) for lag in range(nw_pilot(t) + 1)])

    def statistic(gamma: float) -> tuple[float, int]:
        c = gamma / float(v_f[0, 0])
        powers = np.array([1.0, c, c * c])
        last = lags
        if last == "auto":
            variances = powers @ np.diagonal(pilot[0], axis1=1, axis2=2)
            weight = 1 / or_one(np.sqrt(np.maximum(variances, 0.0)))
            last = nw_lag((pilot @ weight) @ weight @ powers, t)
        err = mean - b[:, 0] * gamma
        stat = float(t * err @ np.linalg.solve(np.tensordot(powers, total(int(last)), axes=1), err))
        return stat, int(last)

    return statistic


PremiaMethod = Literal["ar", "grs_far", "gls_lm", "jgls", "fm_lm", "jfm", "clr"]
_NAMES = {
    "ar": "Anderson-Rubin premia test",
    "grs_far": "Kleibergen-Zhan GRS-FAR test",
    "gls_lm": "Kleibergen GLS-LM test",
    "jgls": "Kleibergen JGLS test",
    "fm_lm": "Kleibergen FM-LM test",
    "jfm": "Kleibergen JFM test",
    "clr": "Kleibergen CLR test",
}


class _Moments(NamedTuple):
    """What the statistics of ``_kleibergen`` need of the data, whatever the premia."""

    t: int
    mean: Array  # of the returns
    q: Array  # covariance of the factors, over T
    cross: Array  # covariances of the returns with the factors, over T
    sigma: Array  # residual covariance, over T - K - 1


def _moments(f: Array, r: Array) -> _Moments:
    t, k = f.shape
    mean = r.mean(axis=0)
    fd, rd = f - f.mean(axis=0), r - mean
    q = fd.T @ fd / t
    cross = rd.T @ fd / t
    resid = rd - fd @ np.linalg.solve(q, cross.T)
    return _Moments(t, mean, q, cross, resid.T @ resid / (t - k - 1))


def _kleibergen(data: _Moments, gamma: Array, estimated: bool = False) -> dict[str, Any]:
    """FAR and its parts at ``gamma``, i.i.d. errors (Kleibergen 2009; Kleibergen, Kong and Zhan 2023).

    ``estimated``: the covariance of ``sqrt(T) e`` adds the sampling error of the factor means,
    ``c^2 B Q B'`` with ``c = 1 / (1 + gamma' Q^-1 gamma)``, to the fixed-factor ``c Sigma``.
    """
    t, mean, q, cross, sigma = data
    k = len(gamma)
    # Under H0, R_t = B z_t + U_t with z_t = F_t - F_bar + gamma: restricted least squares, no intercept. As
    # F_t - F_bar sums to zero, z'z / T = Q + gamma gamma' and R'z / T = cov(R, F) + R_bar gamma'.
    b_til = np.linalg.solve(q + np.outer(gamma, gamma), (cross + np.outer(mean, gamma)).T).T
    scale = t * (1.0 + gamma @ np.linalg.solve(q, gamma))  # T / (1 - gamma' Q(gamma)^-1 gamma)
    e = mean - b_til @ gamma
    if estimated:  # e also carries B (F_bar - mu_F) c, along B
        c = t / scale
        omega = c * sigma + c**2 * b_til @ q @ b_til.T
        oi_e, oi_b = np.linalg.solve(omega, e), np.linalg.solve(omega, b_til)
        g, h = b_til.T @ oi_e, b_til.T @ e
        return {
            "far": t * e @ oi_e,
            "gls_lm": t * g @ np.linalg.solve(b_til.T @ oi_b, g) if len(e) >= k else np.nan,
            "fm_lm": t * h @ np.linalg.solve(b_til.T @ omega @ b_til, h) if len(e) >= k else np.nan,
            "rank": np.nan,
        }
    si_e, si_b = np.linalg.solve(sigma, e), np.linalg.solve(sigma, b_til)
    far = scale * e @ si_e
    if len(e) < k:  # the betas span every direction, so FAR does not split into LM and J parts
        return {"far": far, "gls_lm": np.nan, "fm_lm": np.nan, "rank": np.nan}
    g = b_til.T @ si_e
    gls_lm = scale * g @ np.linalg.solve(b_til.T @ si_b, g)
    h = b_til.T @ e
    fm_lm = scale * h @ np.linalg.solve(b_til.T @ sigma @ b_til, h)
    rank = t * float(np.squeeze(b_til.T @ si_b)) * (q[0, 0] + gamma[0] ** 2) if k == 1 else np.nan
    return {"far": far, "gls_lm": gls_lm, "fm_lm": fm_lm, "rank": rank}


def _clr_pvalue(clr: float, rank: float, n: int) -> float:
    """P(CLR > clr | rank) from Kleibergen's (2009) limit with one factor: chi2(1) and chi2(n - 1) parts."""
    if clr <= 0:
        return 1.0
    top = clr + rank  # beyond it the chi2(n - 1) part alone exceeds clr
    tail = stats.chi2.sf(top, n - 1)
    upper = min(top, float(stats.chi2.isf(1e-17, n - 1)))  # past it the chi2(n - 1) density is negligible
    half = (n - 1) / 2
    log_norm = special.gammaln(half) + half * np.log(2.0)

    def integrand(
        b: float,
    ) -> float:  # chi2(n - 1) density times chi2(1) survival; scipy.special is ~20x faster
        return float(
            np.exp(special.xlogy(half - 1, b) - b / 2 - log_norm) * special.chdtrc(1, clr * (top - b) / top)
        )

    body, _ = integrate.quad(integrand, 0.0, upper, limit=200)
    return float(min(1.0, body + tail))


def _premia(
    f: Array,
    r: Array,
    gamma: Array,
    method: str,
    lags: Lags,
    factor_means: str = "fixed",
    data: _Moments | None = None,
    differenced: bool = False,
) -> tuple[float, float, str, tuple[int, ...]]:
    """Statistic, p-value, distribution and degrees of freedom of ``method`` at ``gamma``. ``data``: the
    ``_moments`` of ``f`` and ``r``, for a caller that asks for many premia. ``differenced``: ``r`` holds
    differences of the test assets."""
    t, k = f.shape
    n = r.shape[1]
    if method == "ar":
        stat = _ar(f, r, gamma, lags, differenced)
        return stat, float(stats.chi2.sf(stat, n)), "chi2", (n,)
    if lags != 0:
        raise ValueError(f"method={method!r} assumes errors independent over time; it takes no lags")
    if method in {"jgls", "jfm", "clr"} and n <= k:
        raise ValueError(f"method={method!r} needs more test assets than factors (after intercept); got {n}")
    if method in {"gls_lm", "fm_lm"} and n < k:
        raise ValueError(
            f"method={method!r} needs at least as many assets as factors (after intercept); got {n}"
        )
    if method == "clr" and k != 1:
        raise ValueError("method='clr' handles one-factor models")
    if factor_means == "estimated" and method in {"jfm", "clr"}:
        raise ValueError(
            f"factor_means='estimated' is available for 'ar', 'grs_far', 'gls_lm', 'jgls' and 'fm_lm', "
            f"not method={method!r}"
        )
    # With estimated factor means the F distributions below are approximations (they are exact for
    # fixed factors); simulations keep their size where the chi-square versions over-reject.
    s = _kleibergen(data or _moments(f, r), gamma, estimated=factor_means == "estimated")
    if method == "grs_far":  # Kleibergen, Kong and Zhan (2023), Theorem 2
        stat = (t - k - n) / ((t - k - 1) * n) * s["far"]
        return stat, float(stats.f.sf(stat, n, t - k - n)), "F", (n, t - k - n)
    if method == "gls_lm":
        return s["gls_lm"], float(stats.chi2.sf(s["gls_lm"], k)), "chi2", (k,)
    if method == "jgls":  # Theorem 4
        stat = (t - n) / ((t - k - 1) * (n - k)) * (s["far"] - s["gls_lm"])
        return stat, float(stats.f.sf(stat, n - k, t - n)), "F", (n - k, t - n)
    if method == "fm_lm":  # Theorem 6
        stat = (t - 2 * k) / ((t - k - 1) * k) * s["fm_lm"]
        return stat, float(stats.f.sf(stat, k, t - 2 * k)), "F", (k, t - 2 * k)
    if method == "jfm":
        stat = s["far"] - s["fm_lm"]
        return stat, float(stats.chi2.sf(stat, n - k)), "chi2", (n - k,)
    if method == "clr":
        far, rank = s["far"], s["rank"]
        root = np.sqrt(max((far + rank) ** 2 - 4 * rank * (far - s["gls_lm"]), 0.0))  # >= 0 up to rounding
        stat = 0.5 * (far - rank + root)
        return float(stat), _clr_pvalue(float(stat), rank, n), "conditional", ()
    raise ValueError(f"method must be one of {', '.join(map(repr, _NAMES))}; got {method!r}")


def _pvalue_curve(
    f: Array,
    r: Array,
    method: str,
    lags: Lags,
    factor_means: str,
    fixed_b: bool | None,
    differenced: bool,
) -> Callable[[float], float]:
    """The p-value of ``_premia`` for one factor as a function of its premium, fast to call many times."""
    t, n = r.shape
    if method == "ar" and lags != "andrews" and (isinstance(lags, str) or lags < t):
        statistic = _ar_curve(f, r, lags, differenced)
        if fixed_b is False:
            return lambda gamma: float(stats.chi2.sf(statistic(gamma)[0], n))

        def pvalue(gamma: float) -> float:
            stat, last = statistic(gamma)
            return _fixed_b.sf(stat, n, last, t)

        return pvalue
    data = None if method == "ar" else _moments(f, r)
    return lambda gamma: _premia(f, r, np.array([gamma]), method, lags, factor_means, data, differenced)[1]


def _check_fixed_b(fixed_b: bool | None, method: str) -> None:
    if fixed_b and method != "ar":
        raise ValueError(
            f"fixed_b=True applies to method='ar', whose statistic is a Wald statistic; got {method!r}"
        )


def _check_factor_means(factor_means: str | None, method: str, level: int = 5) -> str:
    """The factor means to use: ``None`` is "estimated" where the method has it, else
    "fixed" with a warning."""
    if factor_means is None:
        if method not in {"jfm", "clr"}:
            return "estimated"
        warnings.warn(
            f"method={method!r} takes the factor means as fixed. For a traded factor it then rejects the "
            "true premium too often, up to 25% of the time at the 5% level in simulations: use 'ar', "
            "'gls_lm' or 'jgls', or pass factor_means='fixed' if that is what you want to test",
            stacklevel=level,
        )
        return "fixed"
    if factor_means not in ("fixed", "estimated"):
        raise ValueError(f"factor_means must be 'fixed', 'estimated' or None; got {factor_means!r}")
    return factor_means


def _premia_inputs(
    factors: ArrayLike, test_assets: ArrayLike, intercept: bool, dropna: bool, method: str
) -> tuple[Array, Array, int]:
    f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
    check_regressors(f, "factors", factors)
    if r.shape[0] > r.shape[1]:
        check_returns(r, "test_assets", test_assets)
    if intercept:
        if r.shape[1] < 2:
            raise ValueError("premia tests with intercept=True need at least two test assets")
        r = r[:, :-1] - r[:, -1:]
    t, k, n = f.shape[0], f.shape[1], r.shape[1]
    _check(t, k, n, "premia_test", intercept)
    if method != "ar":  # they invert the residual covariance, which is singular for spanned assets
        try:
            check_assets(f, r, "test_assets", "factors", test_assets)
        except ValueError as exc:
            raise ValueError(
                f"method={method!r} cannot use test assets that the factors span, such as the factors "
                "themselves; leave them out or use method='ar'"
            ) from exc
    return f, r, n


@with_sample
def premia_test(
    test_assets: ArrayLike,
    factors: ArrayLike,
    risk_premia: ArrayLike,
    *,
    method: PremiaMethod = "ar",
    factor_means: Literal["fixed", "estimated"] | None = None,
    intercept: bool = True,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> TestResult:
    r"""Test that the factor risk premia equal ``risk_premia``, valid even when they are weakly identified.

    In \(E[R] = \gamma_0 \mathbf 1_N + B\gamma_1\), the Anderson-Rubin-type statistic for
    \(H_0: \gamma_1 = \gamma\) (the approach of Kleibergen 2009) is

    \[ \text{AR}(\gamma) = T\, \hat e(\gamma)' \hat\Omega(\gamma)^{-1} \hat e(\gamma),
    \qquad \hat e(\gamma) = \bar R - \hat B \gamma, \]

    where \(\hat\Omega(\gamma)\) is the robust (Newey-West with ``lags``) asymptotic covariance of
    \(\sqrt T \hat e(\gamma)\), which accounts for the estimated betas. With ``intercept=True`` the
    zero-beta rate \(\gamma_0\) is removed by using \(N - 1\) return differences, and the
    statistic has \(N - 1\) degrees of freedom. Its p-value is from the fixed-b distribution of Kiefer and
    Vogelsang (2005) for the lags used (see ``grs``), which allows for the estimation of
    \(\hat\Omega\). ``fixed_b=False`` gives the limit, \(\chi^2\), which over-rejects when N is large
    relative to T.

    Unlike a t-test on Fama-MacBeth estimates, its distribution under the null does not depend on
    how strongly the betas identify the premia, so it keeps its size when a factor is weak or
    useless. Inverting it (``premia_confidence_set``) gives confidence sets that are unbounded
    when the data cannot pin a premium down. It also rejects when the model misprices the assets
    at every \(\gamma\), so an empty confidence set is evidence of misspecification.

    ``method`` chooses the statistic. ``"ar"`` (the default) is the one above, robust to
    heteroskedasticity and, with ``lags``, autocorrelation. The others assume errors that are
    independent over time with constant covariance (no ``lags``), as in Kleibergen (2009), and use
    the finite-sample distributions under normality of Kleibergen, Kong and Zhan (2023) where they
    exist. They divide the residual covariance by \(T - K - 1\):

    - ``"grs_far"``: the same factor Anderson-Rubin statistic with its exact F distribution
      (Kleibergen and Zhan 2020), which keeps its size when T is not much larger than N;
    - ``"gls_lm"`` and ``"fm_lm"``: Lagrange-multiplier statistics with K degrees of freedom instead
      of N, so more powerful when the premia are identified (FM-LM with an exact F distribution);
    - ``"jgls"`` and ``"jfm"``: the rest of the AR statistic, which tests whether the model prices
      the assets at ``risk_premia`` (JGLS with an exact F distribution);
    - ``"clr"``: the conditional likelihood ratio test for one factor, which is as powerful as GLS-LM
      when the factor is strong and as robust as AR when it is weak; its p-value is conditional on
      the strength of the betas.

    FM-LM and JFM weight the assets equally, so with ``intercept=True`` they change, sometimes much, with
    the asset that comes last, which is subtracted from the others; the other methods do not.

    ``factor_means`` says what the methods other than ``"ar"`` condition on. The default ``None`` is
    ``"estimated"`` for every method that has it and ``"fixed"``, with a warning, for ``"jfm"`` and ``"clr"``.
    With ``"fixed"`` they treat the factors as fixed (Kleibergen, Kong and Zhan 2023, Assumption 2) and test
    the premia given the factors drawn: they leave out the sampling error of the factor means, so
    with betas that are large relative to the residual noise, as those of traded factors, GLS-LM, CLR,
    JFM, FM-LM and GRS-FAR over-reject a true premium (GLS-LM and CLR 25%, the others 9% to 19% at the
    5% level in the simulations of the identification guide, and more with ``intercept=False``); JGLS is
    unaffected. With
    ``"estimated"`` the covariance of the pricing errors adds that sampling error, so the test is of
    the unconditional expected returns, as a traded factor's premium (its mean) needs. GRS-FAR,
    GLS-LM, JGLS and FM-LM keep their distributions, which are then approximations (the exact
    results assume fixed factors) that keep their size in the simulations of the validation page;
    JFM and CLR are not available. ``"ar"`` always accounts for the factor means, so the option does
    not change it.

    Set ``lags`` when the residuals are autocorrelated. Without them ``"ar"`` rejected true premia 5.6% of the
    time at the 5% level with independent residuals, 11.5% with an autocorrelation of 0.1 and 30% with 0.3
    (T = 240, 10 assets, three factors). In short samples ``lags`` helps only in part: with 0.3 it was 11%
    with ``lags="auto"`` and 8% with ``"llsw"``.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.premia_test(portfolios, factors, factors.mean(axis=0)))
    Anderson-Rubin premia test: 5.624 ~ fixed-b(9, 0.00416667), p = 0.795 (null: gamma_1 = (0.00162084, 0.00667552, 0.00442096))
    >>> print(apt.premia_test(portfolios, factors, [0.03, 0.03, 0.03]))
    Anderson-Rubin premia test: 251.6 ~ fixed-b(9, 0.00416667), p = 1.64e-31 (null: gamma_1 = (0.03, 0.03, 0.03))
    ```
    """  # noqa: E501
    check_lags(lags)
    _check_fixed_b(fixed_b, method)
    means = _check_factor_means(factor_means, method)
    f, r, _ = _premia_inputs(factors, test_assets, intercept, dropna, method)
    g = np.atleast_1d(as_numbers(risk_premia, "risk_premia"))
    check_order(risk_premia, "risk_premia", column_names(factors, f.shape[1], "factor"), "factors")
    if g.shape != (f.shape[1],):
        raise ValueError(f"risk_premia needs one premium per factor ({f.shape[1]}); got shape {g.shape}")
    if not np.all(np.isfinite(g)):
        raise ValueError("risk_premia contains NaN or infinite values")
    if np.abs(g).max() > 1e8:
        raise ValueError("risk_premia must be at most 1e8 in size, in the units of the factors")
    if method not in _NAMES:
        raise ValueError(f"method must be one of {', '.join(map(repr, _NAMES))}; got {method!r}")
    stat, p, dist, df = _premia(f, r, g, method, lags, means, differenced=intercept)
    value = ", ".join(f"{v:g}" for v in g)
    value = f"({value})" if len(g) > 1 else value
    null = f"E[R] = B gamma_1 at gamma_1 = {value}" if method in {"jgls", "jfm"} else f"gamma_1 = {value}"
    return TestResult(_NAMES[method], stat, p, dist, df, null)


@warns_of_risk_free
def premia_confidence_set(
    test_assets: ArrayLike,
    factors: ArrayLike,
    grid: ArrayLike,
    *,
    confidence_level: float = 0.95,
    method: Literal["ar", "grs_far", "gls_lm", "fm_lm", "clr"] = "ar",
    factor_means: Literal["fixed", "estimated"] | None = None,
    intercept: bool = True,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> Array:
    r"""Confidence set for the risk premium of a one-factor model, by inverting ``premia_test``.

    Returns the values in ``grid`` that ``premia_test`` does not reject at ``1 - confidence_level``. The set
    has the stated coverage whether or not the factor is weak; it can be unbounded (the whole grid)
    when the factor's betas are too small to identify its premium, and empty when no premium makes
    the model price the assets. Choose a ``grid`` wide enough to show which, or use ``premia_interval``,
    which needs no grid. ``method`` is as in
    ``premia_test``; a set from ``"gls_lm"`` or ``"fm_lm"`` also contains the points where the model
    fits worst, since their statistics are zero wherever the AR statistic is flat. ``factor_means`` is as
    in ``premia_test``; its default suits a traded factor. So is ``fixed_b``.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> market = 0.005 + 0.04 * rng.standard_normal(240)
    >>> portfolios = np.outer(market, np.linspace(0.5, 1.5, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> grid = np.linspace(-0.01, 0.03, 9)
    >>> print(apt.premia_confidence_set(portfolios, market, grid))  # the premia of the grid not rejected
    [0.    0.005 0.01 ]
    ```
    """
    check_level(confidence_level)
    check_lags(lags)
    check_flag(fixed_b, "fixed_b")
    means = _check_factor_means(factor_means, method, level=4)
    check_flag(intercept, "intercept")
    check_flag(dropna, "dropna")
    values = as_numbers(grid, "grid").ravel()
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("grid must be a non-empty array of finite values")
    if np.abs(values).max() > 1e8:
        raise ValueError("grid values must be at most 1e8 in size, in the units of the factor")
    f, r, _ = _premia_inputs(factors, test_assets, intercept, dropna, method)
    if f.shape[1] != 1:
        raise ValueError("premia_confidence_set handles one-factor models; use premia_test for more")
    if method not in {"ar", "grs_far", "gls_lm", "fm_lm", "clr"}:
        raise ValueError(f"method must be 'ar', 'grs_far', 'gls_lm', 'fm_lm' or 'clr'; got {method!r}")
    _check_fixed_b(fixed_b, method)
    if fixed_b:
        _fixed_b.bandwidth(lags if lags == "andrews" else 0, len(f))  # refuses lags without a number
    pvalue = _pvalue_curve(f, r, method, lags, means, fixed_b, intercept)
    keep = np.array([pvalue(float(v)) >= 1 - confidence_level for v in values], dtype=bool)
    out: Array = values[keep]
    return out


@dataclass(frozen=True, eq=False)
class PremiaIntervalResult(Result):
    """Confidence set for the risk premium of a one-factor model, as intervals.

    ``intervals`` has one row per interval, its lower and upper end, in increasing order. An end is
    infinite where the set is unbounded, and there is no row when the set is empty. ``name`` is the
    factor and ``method`` the test that was inverted (see ``premia_test``). With ``lags="auto"`` the
    test chooses its lags at each premium, and ``lags`` is the largest number it used.
    """

    name: str
    intervals: Array
    confidence_level: float
    method: str
    nobs: int | None = None
    n_dropped: int = 0
    lags: int | str | None = None

    def summary(self) -> str:
        """The set on one line, and what it means when it is empty or unbounded."""
        title = (
            f"{100 * self.confidence_level:g}% confidence set for the premium of {self.name} "
            f"({_NAMES[self.method]}, T = {self._periods()}):"
        )
        if len(self.intervals) == 0:
            return f"{title} empty\nNo premium makes the model price the test assets."
        text = " and ".join(f"[{a:.4g}, {b:.4g}]" for a, b in self.intervals)
        text = text.replace("[-inf", "(-inf").replace("inf]", "inf)")
        if not np.isfinite(self.intervals).all():
            text += "\nThe set is unbounded: the betas are too weak to identify the premium."
        return f"{title} {text}"


def _crossings(accept: Callable[[float], float], points: Array) -> list[float]:
    """Roots of ``accept`` between neighbours of ``points`` (sorted), and around a peak or a dip that
    changes sign between them."""
    values = [accept(x) for x in points]
    xs, vs = [points[0]], [values[0]]
    for i in range(1, len(points) - 1):
        sign = 1.0 if values[i] < 0 else -1.0  # a peak below zero, or a dip above it, may reach zero
        drops = [sign * (values[i] - v) for v in (values[i - 1], values[i + 1])]
        if min(drops) >= 0 and max(drops) > 1e-9:
            best = optimize.minimize_scalar(
                lambda x, sign=sign: -sign * accept(x),
                bounds=(points[i - 1], points[i + 1]),
                method="bounded",
                options={"xatol": 1e-6 * (points[i + 1] - points[i - 1])},
            )
            if sign * accept(best.x) > 0:
                xs.append(float(best.x))
                vs.append(accept(best.x))
        xs.append(points[i])
        vs.append(values[i])
    xs.append(points[-1])
    vs.append(values[-1])
    order = np.argsort(xs)
    x, v = np.array(xs)[order], np.array(vs)[order]
    return [
        float(optimize.brentq(accept, x[i], x[i + 1], xtol=1e-14, rtol=1e-13))
        for i in np.flatnonzero((v[:-1] < 0) != (v[1:] < 0))
    ]


@with_sample
def premia_interval(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    confidence_level: float = 0.95,
    method: Literal["ar", "grs_far", "gls_lm", "fm_lm", "clr"] = "ar",
    factor_means: Literal["fixed", "estimated"] | None = None,
    intercept: bool = True,
    lags: Lags = 0,
    fixed_b: bool | None = None,
    dropna: bool = False,
) -> PremiaIntervalResult:
    r"""Confidence set for the risk premium of a one-factor model as intervals, without a grid.

    The set is the one of ``premia_confidence_set``, the premia that ``premia_test`` does not reject
    at ``1 - confidence_level``, with the same options. Its ends are found by root-finding over the
    whole real line, so it cannot be missed or cut off by the choice of a grid. The set covers the
    true premium with the stated probability whether or not the factor is weak. With
    autocorrelated data and many test assets it is too narrow, also with ``lags``, unless T is many times N.
    It can be

    - one interval, the usual case;
    - unbounded, when the factor's betas are too small to identify the premium: the whole line, or
      everything outside an interval;
    - empty, when no premium makes the model price the test assets;
    - more than one interval with ``"gls_lm"`` and ``"fm_lm"``, whose statistics are also zero
      where the model fits worst (rarely with ``lags="auto"``, as the lags jump).

    ``factor_means`` and ``fixed_b`` are as in ``premia_test``; the defaults suit a traded factor.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> market = 0.005 + 0.04 * rng.standard_normal(240)
    >>> portfolios = np.outer(market, np.linspace(0.5, 1.5, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.premia_interval(portfolios, market))
    95% confidence set for the premium of factor_0 (Anderson-Rubin premia test, T = 240): [-0.001432, 0.01277]
    ```
    """
    check_level(confidence_level)
    check_lags(lags)
    means = _check_factor_means(factor_means, method)
    f, r, _ = _premia_inputs(factors, test_assets, intercept, dropna, method)
    if f.shape[1] != 1:
        raise ValueError("premia_interval handles one-factor models; use premia_test for more")
    if method not in {"ar", "grs_far", "gls_lm", "fm_lm", "clr"}:
        raise ValueError(f"method must be 'ar', 'grs_far', 'gls_lm', 'fm_lm' or 'clr'; got {method!r}")
    _check_fixed_b(fixed_b, method)
    pvalue = _pvalue_curve(f, r, method, lags, means, fixed_b, intercept)

    def accept(gamma: float) -> float:
        return pvalue(float(gamma)) - (1 - confidence_level)

    # The statistics are smooth in the angle arctan(gamma / sd), so an even grid of angles covers the
    # line. Sets much narrower than the factor's standard deviation lie around the least-squares
    # premium and, where the model fits worst, around its mirror image -sd^2 / premium.
    t, sd = f.shape[0], float(f.std())
    fc = (f - f.mean())[:, 0]
    betas = fc @ r / (fc @ fc)
    noise = (r - r.mean(axis=0) - np.outer(fc, betas)).std(axis=0)
    noise = np.maximum(noise, 1e-8 * r.std(axis=0))  # zero when the factor is one of the test assets
    centre = float(betas / noise**2 @ r.mean(axis=0) / (betas / noise**2 @ betas))
    width = 1.0 / np.sqrt(t * (betas / noise) @ (betas / noise)) + sd / np.sqrt(t)
    angles = np.linspace(-np.pi / 2, np.pi / 2, 402)[1:-1]
    near = centre + width * np.tan(angles[::2])
    far = -(sd**2) / near[near != 0]
    top = 1e6 * max(sd, abs(centre))  # the statistics have settled on their limits
    # The LM statistics are zero where a quadratic is, with chi2 p-values of 1: exact, as their part of
    # the set around the premium that fits worst can be too narrow for any grid.
    exact = []
    if r.shape[1] > 1:
        cross, mean, resid = fc @ r / t, r.mean(axis=0), r - r.mean(axis=0) - np.outer(fc, betas)
        for w in (np.linalg.inv(resid.T @ resid / t), np.eye(len(mean))) if method != "ar" else ():
            a, b = cross @ w @ mean, sd**2 * (mean @ w @ mean) - cross @ w @ cross
            exact.append(np.roots([-a, b, sd**2 * a]).real)
    points = np.unique(np.concatenate([[-top, centre, top], sd * np.tan(angles), near, far, *exact]))
    points = points[np.abs(points) <= top]
    ends = _crossings(accept, points)
    if accept(points[0]) >= 0:
        ends.insert(0, -np.inf)
    if len(ends) % 2:
        ends.append(np.inf)
    name = column_names(factors, 1, "factor")[0]
    return PremiaIntervalResult(name, np.array(ends).reshape(-1, 2), confidence_level, method)
