"""The methods of aptests written a second time, from the papers' formulas and without reading aptests' code.

``test_independent.py`` compares the two. Keep it that way: when they differ, find out from the paper
which side is wrong, and do not copy code from ``src`` to here. Clarity comes before speed. Many standard
errors are found by another route than in aptests: the delta method on the sample moments, with
derivatives by complex steps.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy import linalg, stats


def panel(seed: int, t: int, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Test assets and factors with normal, heteroskedastic, AR(1) or t(4) errors, by ``seed % 4``."""
    rng = np.random.default_rng(seed)
    kind = seed % 4
    draw = (lambda s: rng.standard_t(4, s) / np.sqrt(2)) if kind == 3 else rng.standard_normal
    f, e = 0.005 + 0.04 * draw((t, k)), 0.03 * draw((t, n)) * rng.uniform(0.5, 1.5, n)
    if kind == 1:
        e = e * np.exp(0.5 * f[:, :1] / 0.04)
    if kind == 2:
        for i in range(1, t):
            e[i] += 0.4 * e[i - 1]
            f[i] += 0.3 * f[i - 1]
    return 0.003 + f @ rng.normal(1.0, 0.5, (k, n)) + e, f


def ols(y: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.column_stack([np.ones(len(f)), f])
    coef = np.linalg.solve(x.T @ x, x.T @ y)
    return x, coef, y - x @ coef


def bartlett(h: np.ndarray, lags: int) -> np.ndarray:
    """Newey and West (1987) long-run covariance of the rows of ``h``, centred."""
    h = h - h.mean(axis=0)
    out = h.T @ h / len(h)
    for j in range(1, lags + 1):
        g = h[j:].T @ h[:-j] / len(h)
        out = out + (1 - j / (lags + 1)) * (g + g.T)
    return out


def newey_west_1994(h: np.ndarray) -> int:
    t = len(h)
    u = (h / np.sqrt(np.mean(h**2, axis=0))).sum(axis=1)
    cov = np.array([u[j:] @ u[: t - j] / t for j in range(int(4 * (t / 100) ** (2 / 9)) + 1)])
    s0, s1 = cov[0] + 2 * cov[1:].sum(), 2 * np.arange(len(cov)) @ cov
    if s0 <= 0:
        return 0
    return int(1.1447 * ((s1 / s0) ** 2) ** (1 / 3) * t ** (1 / 3))


def andrews(h: np.ndarray) -> np.ndarray:
    """Andrews and Monahan (1992): a VAR(1), the quadratic-spectral kernel on its residuals, recoloured; each
    column first divided by its root mean square."""
    t, p = h.shape
    size = np.sqrt(np.mean(h**2, axis=0))
    h = h / size
    a = np.linalg.lstsq(h[:-1], h[1:], rcond=None)[0].T
    e = h[1:] - h[:-1] @ a.T
    top = bottom = 0.0
    for x in e.T:
        x0, x1 = x[:-1] - x[:-1].mean(), x[1:] - x[1:].mean()
        rho = x0 @ x1 / (x0 @ x0)
        s2 = np.mean((x1 - rho * x0) ** 2)
        top += 4 * rho**2 * s2**2 / (1 - rho) ** 8
        bottom += s2**2 / (1 - rho) ** 4
    bandwidth = 1.3221 * (top / bottom * len(e)) ** 0.2
    s = e.T @ e / t
    for j in range(1, len(e)):
        z = 6 * np.pi * j / bandwidth / 5
        g = e[j:].T @ e[:-j] / t
        s = s + 3 / z**2 * (np.sin(z) / z - np.cos(z)) * (g + g.T)
    inverse = np.linalg.inv(np.eye(p) - a)
    return np.diag(size) @ inverse @ s @ inverse.T @ np.diag(size)


def long_run(h: np.ndarray, lags: int | str) -> np.ndarray:
    return andrews(h) if lags == "andrews" else bartlett(h, int(lags))


# ---- time-series tests


def alpha_influence(r: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Each period's influence on the alphas: the residuals times the first row of (X'X/T)^-1 x_t."""
    x, _, e = ols(r, f)
    return e * (x @ np.linalg.inv(x.T @ x / len(x))[:, :1])


def grs(r: np.ndarray, f: np.ndarray) -> tuple[float, float]:
    """Gibbons, Ross and Shanken (1989)."""
    (t, n), k = r.shape, f.shape[1]
    _, coef, e = ols(r, f)
    mean, omega = f.mean(axis=0), np.cov(f.T, bias=True).reshape(k, k)
    w = coef[0] @ np.linalg.solve(e.T @ e / t, coef[0]) / (1 + mean @ np.linalg.solve(omega, mean))
    stat = (t - n - k) / n * w
    return stat, stats.f.sf(stat, n, t - n - k)


def grs_robust(r: np.ndarray, f: np.ndarray, lags: int | str) -> tuple[float, float]:
    alpha = ols(r, f)[1][0]
    stat = len(r) * alpha @ np.linalg.solve(long_run(alpha_influence(r, f), lags), alpha)
    return stat, stats.chi2.sf(stat, len(alpha))


def pesaran_yamagata(r: np.ndarray, f: np.ndarray, threshold_p: float | None = 0.05) -> tuple[float, float]:
    """Pesaran and Yamagata (2024), the J-alpha test."""
    (t, n), k = r.shape, f.shape[1]
    v = t - k - 1
    x, coef, e = ols(r, f)
    tstat = coef[0] / np.sqrt((e**2).sum(axis=0) / v * np.linalg.inv(x.T @ x)[0, 0])
    rho2 = np.corrcoef(e.T)[np.triu_indices(n, 1)] ** 2
    if threshold_p is not None:
        rho2 = np.where(v * rho2 < stats.norm.isf(threshold_p / (2 * (n - 1))) ** 2, 0.0, rho2)
    c = v / (v - 2)
    spread = c * np.sqrt(2 * (v - 1) / (v - 4) * (1 + (n - 1) * rho2.mean()))
    stat = np.sum(tstat**2 - c) / np.sqrt(n) / spread
    return stat, stats.norm.sf(stat)


def fan_liao_yao(
    r: np.ndarray, f: np.ndarray, c: float = 1.5, small_sample: bool = True
) -> tuple[float, float]:
    """Fan, Liao and Yao (2015) with soft thresholding of the residual correlations; ``small_sample`` with
    the mean and variance of squared t(v) statistics and a screen that 1% of true models pass."""
    t, n = r.shape
    _, coef, e = ols(r, f)
    alpha, mean = coef[0], f.mean(axis=0)
    a = t * (1 - mean @ np.linalg.solve(f.T @ f / t, mean))
    v = t - f.shape[1] - 1
    s = e.T @ e / (v if small_sample else t)
    sd = np.sqrt(np.diag(s))
    corr = s / np.outer(sd, sd)
    kept = np.sign(corr) * np.maximum(np.abs(corr) - c * np.sqrt(np.log(n) / t), 0)
    np.fill_diagonal(kept, 1.0)
    centre, spread = stats.f(1, v).stats("mv") if small_sample else (1, 2)
    wald = (a * alpha @ np.linalg.solve(kept * np.outer(sd, sd), alpha) - n * centre) / np.sqrt(n * spread)
    var = np.diag(s) / a
    level = np.log(np.log(t)) * np.sqrt(np.log(n))
    if small_sample:
        level = max(level, stats.t(v).ppf(1 - 0.01 / (2 * n)))
    large = np.abs(alpha) > np.sqrt(var) * level
    stat = wald + np.sqrt(n) * np.sum(alpha[large] ** 2 / var[large])
    return stat, stats.norm.sf(stat)


def pesaran_cd(r: np.ndarray, f: np.ndarray) -> tuple[float, float]:
    t, n = r.shape
    rho = np.corrcoef(ols(r, f)[2].T)[np.triu_indices(n, 1)]
    stat = np.sqrt(2 * t / (n * (n - 1))) * rho.sum()
    return stat, 2 * stats.norm.sf(abs(stat))


def spanning(r: np.ndarray, f: np.ndarray) -> dict[str, tuple[float, float]]:
    """Kan and Zhou (2012) F1 and F2, Huberman and Kandel (1987), and Kempf and Memmel (2006), all from the
    determinants of residual covariances with and without alpha = 0 and delta = 0."""
    (t, n), k = r.shape, f.shape[1]

    def logdet(y: np.ndarray, x: np.ndarray) -> float:
        e = y - x @ np.linalg.lstsq(x, y, rcond=None)[0] if x.shape[1] else y
        return float(np.linalg.slogdet(e.T @ e / t)[1])

    one, y, z = np.ones((t, 1)), r - f[:, -1:], f[:, :-1] - f[:, -1:]
    free, no_alpha = logdet(r, np.hstack([one, f])), logdet(r, f)
    neither, no_delta = logdet(y, z), logdet(y, np.hstack([one, z]))
    f1 = (t - k - n) / n * np.expm1(no_alpha - free)
    f2 = (t - k - n + 1) / n * np.expm1(neither - no_alpha)
    km = (t - k - n) / n * np.expm1(no_delta - free)
    ratio = np.exp(neither - free)
    hk = (t - k - n) / n * (np.sqrt(ratio) - 1) if n > 1 else (t - k - 1) / 2 * (ratio - 1)
    df = (2 * n, 2 * (t - k - n)) if n > 1 else (2, t - k - 1)
    return {
        "kan_zhou_f1": (f1, stats.f.sf(f1, n, t - k - n)),
        "kan_zhou_f2": (f2, stats.f.sf(f2, n, t - k - n + 1)),
        "kempf_memmel": (km, stats.f.sf(km, n, t - k - n)),
        "huberman_kandel": (hk, stats.f.sf(hk, *df)),
    }


def sharpe_difference(x: np.ndarray, y: np.ndarray, lags: int) -> tuple[float, float]:
    """Ledoit and Wolf (2008), by the delta method on the first two moments."""
    m = np.column_stack([x, y, x**2, y**2])

    def difference(mu: np.ndarray) -> np.ndarray:
        return np.atleast_1d(mu[0] / np.sqrt(mu[2] - mu[0] ** 2) - mu[1] / np.sqrt(mu[3] - mu[1] ** 2))

    d, v = delta_method(difference, m, lags)
    stat = d[0] / np.sqrt(v[0, 0])
    return stat, 2 * stats.norm.sf(abs(stat))


def bayes_factor(r: np.ndarray, f: np.ndarray, multiple: float = 1.25) -> float:
    """Barillas and Shanken (2018): ML(alpha = 0) / ML(alpha != 0)."""
    (t, n), k = r.shape, f.shape[1]
    _, coef, e = ols(r, f)
    mean = f.mean(axis=0)
    sh2 = mean @ np.linalg.solve(np.cov(f.T, bias=True).reshape(k, k), mean)
    c, prior = (1 + sh2) / t, (multiple**2 - 1) * sh2 / n
    q = coef[0] @ np.linalg.solve(e.T @ e, coef[0])
    against = (c / (c + prior)) ** (n / 2) * ((1 + q / c) / (1 + q / (c + prior))) ** ((t - k) / 2)
    return float(1 / against)


# ---- the delta method on sample moments


def delta_method(function, moments: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """``function`` of the mean moments and its covariance; the derivatives are exact, by complex steps."""
    mean = moments.mean(axis=0)
    columns = []
    for j in range(len(mean)):
        z = mean.astype(complex)
        z[j] += 1e-30j
        columns.append(np.atleast_1d(function(z)).imag / 1e-30)
    jacobian = np.array(columns).T
    return np.atleast_1d(function(mean)), jacobian @ bartlett(moments, lags) @ jacobian.T / len(moments)


def _products(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)


def _two_pass_moments(r: np.ndarray, f: np.ndarray) -> np.ndarray:
    return np.hstack([r, f, _products(r, f), _products(f, f), _products(r, r)])


def _two_pass(m: np.ndarray, n: int, k: int, use: list[int], gls: bool, intercept: bool):
    """Premia, R-squared and factor means of the model with the factors ``use``, from the moments."""
    cut = np.cumsum([n, k, n * k, k * k])
    mr, mf, rf, ff, rr = np.split(m, cut)
    mf, rf = mf[use], rf.reshape(n, k)[:, use]
    ff, rr = ff.reshape(k, k)[np.ix_(use, use)], rr.reshape(n, n)
    b = np.linalg.solve(ff - np.outer(mf, mf), (rf - np.outer(mr, mf)).T).T
    x = np.hstack([np.ones((n, 1)), b]) if intercept else b
    w = np.linalg.inv(rr - np.outer(mr, mr)) if gls else np.eye(n)
    gamma = np.linalg.solve(x.T @ w @ x, x.T @ w @ mr)
    one = np.ones(n)
    e, e0 = mr - x @ gamma, mr - (one @ w @ mr) / (one @ w @ one) if intercept else mr
    return gamma, 1 - (e @ w @ e) / (e0 @ w @ e0), mf


# ---- cross-sectional regressions


def fama_macbeth(r: np.ndarray, f: np.ndarray, weighting: str, intercept: bool, lags: int) -> dict:
    """Fama and MacBeth (1973), Shanken (1992) and Kan, Robotti and Shanken (2013)."""
    (t, n), k = r.shape, f.shape[1]
    gls, first = weighting == "gls", int(intercept)

    def estimates(m: np.ndarray) -> np.ndarray:
        gamma, rsquared, _ = _two_pass(m, n, k, list(range(k)), gls, intercept)
        return np.append(gamma, rsquared)

    est, v = delta_method(estimates, _two_pass_moments(r, f), lags)
    gamma = est[:-1]
    _, coef, e = ols(r, f)
    fc, s = f - f.mean(axis=0), np.cov(f.T, bias=True).reshape(k, k)
    x = np.hstack([np.ones((n, 1)), coef[1:].T]) if intercept else coef[1:].T
    w = np.linalg.inv(np.cov(r.T, bias=True)) if gls else np.eye(n)
    a = np.linalg.solve(x.T @ w @ x, x.T @ w)
    price = np.linalg.solve(s, gamma[first:])
    shanken = (1 + gamma[first:] @ price) * a @ (e.T @ e / t) @ a.T
    shanken[first:, first:] += s
    h = (e * (1 - fc @ price)[:, None]) @ a.T
    h[:, first:] += fc
    return {
        "risk_premia": gamma,
        "rsquared": est[-1],
        "rsquared_std_error": np.sqrt(v[-1, -1]),
        "fama_macbeth": bartlett(r @ a.T, 0) / t,
        "shanken": shanken / t,
        "robust": bartlett(h, lags) / t,
        "misspecification_robust": v[:-1, :-1],
    }


def traded_premia(r, f, weighting: str, intercept: bool, lags: int) -> tuple[np.ndarray, np.ndarray]:
    n, k = r.shape[1], f.shape[1]

    def gap(m: np.ndarray) -> np.ndarray:
        gamma, _, mean = _two_pass(m, n, k, list(range(k)), weighting == "gls", intercept)
        return gamma[int(intercept) :] - mean

    d, v = delta_method(gap, _two_pass_moments(r, f), lags)
    stat = d**2 / np.diag(v)
    return stat, stats.chi2.sf(stat, 1)


def rsquared_difference(r, f1, f2, weighting: str, intercept: bool, lags: int) -> tuple[float, float]:
    """Kan, Robotti and Shanken (2013), models that do not nest."""
    n, k1, k = r.shape[1], f1.shape[1], f1.shape[1] + f2.shape[1]
    options = (weighting == "gls", intercept)

    def difference(m: np.ndarray) -> np.ndarray:
        one = _two_pass(m, n, k, list(range(k1)), *options)[1]
        return np.atleast_1d(one - _two_pass(m, n, k, list(range(k1, k)), *options)[1])

    d, v = delta_method(difference, _two_pass_moments(r, np.hstack([f1, f2])), lags)
    stat = d[0] / np.sqrt(v[0, 0])
    return stat, 2 * stats.norm.sf(abs(stat))


def specification(r: np.ndarray, f: np.ndarray, lags: int) -> dict[str, tuple[float, float]]:
    """The robust CSRT and the test of R-squared = 1 of Kan, Robotti and Shanken (2013)."""
    (t, n), k = r.shape, f.shape[1]
    _, coef, _ = ols(r, f)
    x, mean = np.hstack([np.ones((n, 1)), coef[1:].T]), r.mean(axis=0)
    gamma = np.linalg.lstsq(x, mean, rcond=None)[0]
    e, e0 = mean - x @ gamma, mean - mean.mean()
    perp = np.linalg.qr(x, mode="complete")[0][:, k + 1 :]
    price = np.linalg.solve(np.cov(f.T, bias=True).reshape(k, k), gamma[1:])
    s = bartlett((r @ perp) * (1 - (f - f.mean(axis=0)) @ price)[:, None], lags)
    csrt = t * (perp.T @ e) @ np.linalg.solve(s, perp.T @ e)
    fit = t * (e @ e) / (e0 @ e0)
    return {
        "csrt": (csrt, stats.chi2.sf(csrt, n - k - 1)),
        "rsquared": (fit, weighted_chi2(fit, np.linalg.eigvalsh(s) / (e0 @ e0))),
    }


def weighted_chi2(x: float, weights: np.ndarray, points: int = 600_000) -> float:
    """P(sum of w_i chi2(1) > x) by Davies' (1980) summation of the characteristic function."""
    w = np.asarray(weights) / x
    step = 2 * np.pi / (60 * w.sum() + 20)  # short enough that no mass lies a period away
    u = (np.arange(points) + 0.5) * step
    angle, size = -u, np.ones(points)
    for v in w:
        angle += 0.5 * np.arctan(2 * v * u)
        size *= (1 + (2 * v * u) ** 2) ** -0.25
    return float(0.5 + np.sum(np.sin(angle) * size / (np.arange(points) + 0.5)) / np.pi)


def four_split(r: np.ndarray, f: np.ndarray, n_missing: int) -> np.ndarray:
    """Anatolyev and Mikusheva (2022), section 5.2: the premia."""
    k = f.shape[1]
    betas = [ols(r[i], f[i])[1][1:].T for i in np.array_split(np.arange(len(r)), 4)]
    out = []
    for j in range(4):
        b1, b2, b3, b4 = (betas[(j + i) % 4] for i in range(4))
        x, z = np.hstack([b1, (b1 - b2)[:, :n_missing]]), np.hstack([b3, b3 - b4])
        fitted = z @ np.linalg.lstsq(z, x, rcond=None)[0]
        out.append(np.linalg.solve(fitted.T @ x, fitted.T @ r.mean(axis=0))[:k])
    return np.mean(out, axis=0)


def giglio_xiu(r: np.ndarray, f: np.ndarray, p: int) -> np.ndarray:
    """Giglio and Xiu (2021): the zero-beta rate and the premia with ``p`` principal components."""
    rc, fc = r - r.mean(axis=0), f - f.mean(axis=0)
    v = np.linalg.svd(rc, full_matrices=False)[0][:, :p] * np.sqrt(len(r))
    x = np.column_stack([np.ones(r.shape[1]), rc.T @ v / len(r)])
    gamma = np.linalg.lstsq(x, r.mean(axis=0), rcond=None)[0]
    return np.append(gamma[0], np.linalg.lstsq(v, fc, rcond=None)[0].T @ gamma[1:])


def supervised_pca(r: np.ndarray, f: np.ndarray, p: int, q: int) -> np.ndarray:
    """Giglio, Xiu and Zhang (2025): the premia with ``p`` components from ``q`` assets each."""
    rc, fc, mean = r - r.mean(axis=0), f - f.mean(axis=0), r.mean(axis=0)
    total = np.zeros(f.shape[1])
    for _ in range(p):
        corr = np.abs(np.corrcoef(rc.T, fc.T)[: r.shape[1], r.shape[1] :]).max(axis=1)
        pick = np.argsort(-corr)[:q]
        v = np.linalg.svd(rc[:, pick], full_matrices=False)[0][:, 0] * np.sqrt(len(r))
        b, eta = rc.T @ v / len(r), fc.T @ v / len(r)
        gamma = b[pick] @ mean[pick] / (b[pick] @ b[pick])
        total += eta * gamma
        rc, fc, mean = rc - np.outer(v, b), fc - np.outer(v, eta), mean - b * gamma
    return total


# ---- identification


def robust_beta(r: np.ndarray, f: np.ndarray, j: int, lags: int) -> tuple[float, float]:
    x, coef, e = ols(r, f)
    h = e * (x @ np.linalg.inv(x.T @ x / len(x))[:, j + 1])[:, None]
    stat = len(r) * coef[j + 1] @ np.linalg.solve(bartlett(h, lags), coef[j + 1])
    return stat, stats.chi2.sf(stat, r.shape[1])


def _power(a: np.ndarray, p: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(a)
    return (vectors * values**p) @ vectors.T


def rank(r: np.ndarray, f: np.ndarray, lags: int) -> tuple[float, float]:
    """Kleibergen and Paap (2006) that the betas, of returns less the first asset's, have rank K - 1."""
    y, k = r[:, 1:] - r[:, :1], f.shape[1]
    x, coef, e = ols(y, f)
    s, v = _power(e.T @ e / len(y), -0.5), _power(np.cov(f.T, bias=True).reshape(k, k), 0.5)
    theta = s @ coef[1:].T @ v
    left, _, right = np.linalg.svd(theta)
    left, last = left[:, k - 1 :], right[-1]
    u = x @ np.linalg.inv(x.T @ x / len(x))[:, 1:] @ v @ last
    lam = left.T @ theta @ last
    stat = len(y) * lam @ np.linalg.solve(bartlett((e @ s @ left) * u[:, None], lags), lam)
    return stat, stats.chi2.sf(stat, y.shape[1] - k + 1)


def anderson_rubin(r: np.ndarray, f: np.ndarray, gamma: np.ndarray, lags: int) -> tuple[float, float]:
    y = r[:, 1:] - r[:, :1]
    x, coef, e = ols(y, f)
    u = x @ np.linalg.inv(x.T @ x / len(x))[:, 1:] @ gamma
    error = y.mean(axis=0) - gamma @ coef[1:]
    stat = len(y) * error @ np.linalg.solve(bartlett(y - e * u[:, None], lags), error)
    return stat, stats.chi2.sf(stat, y.shape[1])


def kleibergen(r: np.ndarray, f: np.ndarray, gamma: np.ndarray) -> dict[str, float]:
    """The F statistics of Kleibergen, Kong and Zhan (2023) with fixed factors."""
    y = r[:, :-1] - r[:, -1:]
    (t, n), k = y.shape, f.shape[1]
    _, coef, e = ols(y, f)
    b, s = coef[1:].T, e.T @ e / t
    price = np.linalg.solve(np.cov(f.T, bias=True).reshape(k, k), gamma)
    c, error = 1 + gamma @ price, y.mean(axis=0) - b @ gamma
    slope = b + np.outer(error, price) / c
    s_inv = np.linalg.inv(s)
    far = t * error @ s_inv @ error / c
    h = slope.T @ s_inv @ error
    gls_lm = t * h @ np.linalg.solve(slope.T @ s_inv @ slope, h) / c
    g = slope.T @ error
    fm_lm = t * g @ np.linalg.solve(slope.T @ s @ slope, g) / c
    return {
        "grs_far": (t - k - n) / n * far / t,
        "jgls": (t - n) / (n - k) * (far - gls_lm) / t,
        "fm_lm": (t - 2 * k) / k * fm_lm / t,
    }


# ---- stochastic discount factors


def hj_distance(gross: np.ndarray, f: np.ndarray, prices: np.ndarray, lags: int) -> dict:
    """Hansen and Jagannathan (1997), Jagannathan and Wang (1996) and Kan and Robotti (2009)."""
    (t, n), k = gross.shape, f.shape[1]
    y = np.column_stack([np.ones(t), f])
    d, g_inv = gross.T @ y / t, np.linalg.inv(gross.T @ gross / t)
    h = np.linalg.inv(d.T @ g_inv @ d)
    params = h @ d.T @ g_inv @ prices
    errors = gross * (y @ params)[:, None] - prices
    e = d @ params - prices
    half = _power(gross.T @ gross / t, -0.5)
    s = _power(bartlett(errors, lags), 0.5)
    middle = s @ half @ (np.eye(n) - half @ d @ h @ d.T @ half) @ half @ s
    weights = np.sort(np.linalg.eigvalsh((middle + middle.T) / 2))[::-1][: n - k - 1]
    psi = -(errors @ g_inv @ d) @ h
    psi_mis = -((y - gross @ g_inv @ d) * (gross @ g_inv @ e)[:, None] + (errors - e) @ g_inv @ d) @ h
    return {
        "params": params,
        "distance": np.sqrt(e @ g_inv @ e),
        "pvalue": weighted_chi2(t * e @ g_inv @ e, weights),
        "robust": bartlett(psi, lags) / t,
        "misspecification_robust": bartlett(psi_mis, lags) / t,
        "influence": 2 * (errors - e) @ g_inv @ e - (gross @ g_inv @ e) ** 2,
    }


def sdf_gmm(r: np.ndarray, f: np.ndarray, weighting: str, intercept: bool, lags: int) -> dict:
    """b of m = 1 - b'(f - Ef) by the delta method on the moments (Kan and Robotti; Burnside 2011)."""
    n, k = r.shape[1], f.shape[1]

    def estimates(m: np.ndarray) -> np.ndarray:
        mr, mf, rf, _, rr = np.split(m, np.cumsum([n, k, n * k, k * k]))
        d = rf.reshape(n, k) - np.outer(mr, mf)
        x = np.hstack([np.ones((n, 1)), d]) if intercept else d
        w = np.linalg.inv(rr.reshape(n, n) - np.outer(mr, mr)) if weighting == "gls" else np.eye(n)
        return np.linalg.solve(x.T @ w @ x, x.T @ w @ mr)

    params, v = delta_method(estimates, _two_pass_moments(r, f), lags)
    return {"params": params, "misspecification_robust": v}


def out_of_sample(r: np.ndarray, f: np.ndarray, window: int, expanding: bool) -> dict[str, float]:
    tangency, errors, forecasts = [], [], []
    for s in range(window, len(r)):
        past = slice(0 if expanding else s - window, s)
        b = ols(r[past], f[past])[1][1:].T
        mean, cov = f[past].mean(axis=0), np.cov(f[past].T, bias=True).reshape(f.shape[1], -1)
        tangency.append(f[s] @ np.linalg.solve(cov, mean))
        errors.append(r[s] - b @ f[s])
        forecasts.append(r[s] - b @ mean)
    total = np.sum(r[window:] ** 2)
    return {
        "sharpe_ratios": np.mean(tangency) / np.std(tangency, ddof=1),
        "rms_alphas": np.sqrt(np.mean(np.mean(errors, axis=0) ** 2)),
        "total_rsquared": 1 - np.sum(np.square(errors)) / total,
        "predictive_rsquared": 1 - np.sum(np.square(forecasts)) / total,
    }


def shrinkage_sdf(x: np.ndarray, kappa: float) -> np.ndarray:
    """Kozak, Nagel and Santosh (2020), equation 22."""
    s = np.cov(x.T)
    return np.linalg.solve(s + np.trace(s) / (kappa**2 * len(x)) * np.eye(len(s)), x.mean(axis=0))


def shrinkage_scores(x: np.ndarray, grid: np.ndarray, folds: int) -> np.ndarray:
    """The cross-validated R-squared of each kappa (equation 30)."""
    scores = np.zeros(len(grid))
    for held in np.array_split(np.arange(len(x)), folds):
        fit = np.delete(x, held, axis=0)
        mean, cov = x[held].mean(axis=0), np.cov(x[held].T)
        for i, kappa in enumerate(grid):
            e = mean - cov @ shrinkage_sdf(fit, kappa)
            scores[i] += (1 - e @ e / (mean @ mean)) / folds
    return scores


def sorted_portfolios(returns, characteristic, n, values=None, marked=None):
    """Portfolio returns by a loop over stocks; NYSE breakpoints with ``marked``. The breakpoints are exact
    fractions, without rounding."""
    t_max, stocks = returns.shape
    out = np.full((t_max - 1, n), np.nan)
    for t in range(t_max - 1):
        c = characteristic[t]
        base = [c[i] for i in range(stocks) if np.isfinite(c[i]) and (marked is None or marked[t, i])]
        base = sorted(Fraction(float(x)) for x in base)
        cuts = []
        for k in range(1, n):
            place = Fraction(k * (len(base) - 1), n)
            low, high = base[math.floor(place)], base[math.ceil(place)]
            cuts.append(low + (high - low) * (place - math.floor(place)))
        members = [[] for _ in range(n)]
        for i in range(stocks):
            if np.isfinite(c[i]) and np.isfinite(returns[t + 1, i]):
                weight = 1.0 if values is None else values[t, i]
                if weight > 0:
                    members[sum(1 for cut in cuts if cut < Fraction(float(c[i])))].append(
                        (weight, returns[t + 1, i])
                    )
        for j, held in enumerate(members):
            if held:
                out[t, j] = sum(w * r for w, r in held) / sum(w for w, _ in held)
    return out


def monotonicity(x, rows, conservative):
    """The studentised statistic for a rise at every step and its p-value: Patton and Timmermann (2010), or
    the largest p-value over the steps when all the others are steep (Romano and Wolf 2013, eq. 3.6)."""
    d = np.column_stack([x[:, i + 1] - x[:, i] for i in range(x.shape[1] - 1)])
    centred = np.array([d[ix].mean(axis=0) - d.mean(axis=0) for ix in rows])
    s = np.sqrt(((centred - centred.mean(axis=0)) ** 2).mean(axis=0))
    stat, p = (d.mean(axis=0) / s).min(), []
    for flat in range(d.shape[1]) if conservative else [slice(None)]:
        others = np.full(d.shape[1], 1e6 if conservative else 0.0)
        others[flat] = 0.0
        p.append((1 + np.sum((centred / s + others).min(axis=1) >= stat)) / (len(rows) + 1))
    return stat, max(p)


def characteristic_regressions(returns, characteristics, lags):
    """Fama and MacBeth's (1973) regressions of returns on characteristics of the period before."""
    slopes, fits = [], []
    for t in range(len(returns) - 1):
        ok = np.isfinite(returns[t + 1]) & np.isfinite(characteristics[t]).all(axis=1)
        y = returns[t + 1, ok]
        _, b, e = ols(y, characteristics[t][ok])
        slopes.append(b)
        fits.append(1 - e.var() / y.var())
    slopes = np.array(slopes)
    return {
        "premia": slopes.mean(axis=0),
        "cov": bartlett(slopes, lags) / len(slopes),
        "rsquared": np.mean(fits),
    }


def step_down(r, f, rows, two_sided):
    """Romano and Wolf's (2005, 2016) adjusted p-values, by regressions in every resample."""
    t, n = r.shape

    def alphas(r, f):
        x = np.ones((t, 1)) if f is None else np.column_stack([np.ones(t), f])
        inverse = np.linalg.inv(x.T @ x)
        b = inverse @ x.T @ r
        e = r - x @ b
        return b[0], np.sqrt((e**2).sum(axis=0) / (t - x.shape[1]) * inverse[0, 0])

    a, se = alphas(r, f)
    size = np.abs if two_sided else np.asarray
    stat, draws = size(a / se), []
    for ix in rows:
        b, sb = alphas(r[ix], None if f is None else f[ix])
        draws.append(size((b - a) / sb))
    draws, order, p, last = np.array(draws), np.argsort(-stat), np.empty(n), 0.0
    for j in range(n):
        largest = draws[:, order[j:]].max(axis=1)
        last = max(last, (1 + np.sum(largest >= stat[order[j]])) / (len(rows) + 1))
        p[order[j]] = last
    return a / se, p


def deflated_sharpe(x, trials, variance):
    """Bailey and López de Prado (2014): the expected best of ``trials`` and the probability above it."""
    t, m, s = len(x), x.mean(), x.std()
    ratio, skew, kurt = m / s, ((x - m) ** 3).mean() / s**3, ((x - m) ** 4).mean() / s**4
    g = 0.5772156649015329
    z = stats.norm.ppf([1 - 1 / trials, 1 - np.exp(-1) / trials])
    best = np.sqrt(variance) * ((1 - g) * z[0] + g * z[1])
    return best, stats.norm.cdf(
        (ratio - best) * np.sqrt(t - 1) / np.sqrt(1 - skew * ratio + (kurt - 1) / 4 * ratio**2)
    )


def giglio_liao_xiu(
    r: np.ndarray, f: np.ndarray, p: int, traded: bool, small_sample: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Giglio, Liao and Xiu (2021), Algorithms 5, 7 and 2, asset by asset: alphas, t-statistics and adjusted
    p-values. ``small_sample`` with the variance of their equation 18 and T - K - p - 1 degrees of freedom."""
    (t, n), k = r.shape, f.shape[1]
    _, coef, z = ols(r, f)
    values, vectors = np.linalg.eigh(z.T @ z / t)  # the N x N covariance of the residuals
    beta_l = vectors[:, np.argsort(-values)[:p]] * np.sqrt(n)
    v_l = z @ beta_l / n
    beta = np.column_stack([coef[1:].T, beta_l])
    v = np.column_stack([f - f.mean(axis=0), v_l])
    if traded:  # the premia of the factors are their means
        known = r.mean(axis=0) - coef[1:].T @ f.mean(axis=0)
        x = np.column_stack([np.ones(n), beta_l])
        lam = np.concatenate([f.mean(axis=0), (np.linalg.pinv(x) @ known)[1:]])
        s = beta_l
    else:
        x = np.column_stack([np.ones(n), beta])
        lam, s = (np.linalg.pinv(x) @ r.mean(axis=0))[1:], beta
    alpha = r.mean(axis=0) - beta @ lam
    sigma_f = np.cov(v.T, bias=True).reshape(k + p, k + p)
    tstat = np.empty(n)
    for i in range(n):
        u = r[:, i] - r[:, i].mean() - v @ beta[i]
        first = np.mean((u * (1 - v @ np.linalg.inv(sigma_f) @ lam)) ** 2) / (t - k - p - 1)
        spread = np.cov(s.T, bias=True).reshape(s.shape[1], s.shape[1])
        second = np.var(alpha) / n * (s[i] @ np.linalg.inv(spread) @ s[i]) if s.shape[1] else 0.0
        if not small_sample:  # their equation 20
            first, second = first * (t - k - p - 1) / t, 0.0
        tstat[i] = alpha[i] / np.sqrt(first + second)
    single = stats.t.sf(tstat, t - k - p - 1) if small_sample else stats.norm.sf(tstat)
    keep = [i for i in range(n) if tstat[i] > -np.log(np.log(t)) * np.sqrt(np.log(n))]
    adjusted = np.ones(n)
    for i in keep:  # the smallest level at which Benjamini and Hochberg reject i
        adjusted[i] = min(
            len(keep) * single[j] / sum(single[m] <= single[j] for m in keep)
            for j in keep
            if single[j] >= single[i]
        )
    return alpha, tstat, np.minimum(adjusted, 1)


def hidden_factors(r: np.ndarray, f: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """The hidden factors of ``giglio_liao_xiu`` without missing returns, up to sign, and the weights of the
    periods, by weighted regressions fund by fund and the eigenvectors of a weighted covariance."""
    (t, n), k = r.shape, f.shape[1]
    x = np.column_stack([np.ones(t), f])
    e = np.column_stack([r[:, i] - x @ np.linalg.pinv(x) @ r[:, i] for i in range(n)])
    size = np.array([np.sqrt(e[:, i] @ e[:, i] / (t - k - 1)) for i in range(n)])
    size = np.array([max(one, np.median(size)) for one in size])
    time = np.array([1 / np.mean((e[s] / size) ** 2) for s in range(t)])
    time /= time.mean()
    root = np.sqrt(time)[:, None]
    z = r / size
    z = z - x @ np.linalg.lstsq(root * x, root * z, rcond=None)[0]
    values, vectors = np.linalg.eigh(z.T @ np.diag(time) @ z)
    v = z @ vectors[:, np.argsort(-values)[:p]]
    v = np.linalg.qr(v - x @ np.linalg.pinv(x) @ v)[0] * np.sqrt(t)
    coef = np.linalg.lstsq(root * np.column_stack([x, v]), root * r / size, rcond=None)[0]
    order, turn = np.linalg.eigh(coef[k + 1 :] @ coef[k + 1 :].T)
    return v @ turn[:, np.argsort(-order)], time


def giglio_liao_xiu_weighted(
    r: np.ndarray, f: np.ndarray, v: np.ndarray, time: np.ndarray, traded: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The alphas and t-statistics of ``giglio_liao_xiu``, one weighted regression per fund on the periods it
    has, given the hidden factors ``v`` and the weights of the periods. The variance of an alpha takes the
    derivative of the alpha with respect to each of its returns, with the premia held fixed."""
    n, k, p = r.shape[1], f.shape[1], v.shape[1]
    x = np.column_stack([f - f.mean(axis=0), v])
    own = [np.flatnonzero(np.isfinite(r[:, i])) for i in range(n)]
    maps, coef, e, noise = [], np.empty((n, k + p)), [], np.zeros((k + p, k + p))
    for i in range(n):
        root = np.sqrt(time[own[i]])[:, None]
        here = np.column_stack([np.ones(len(own[i])), x[own[i]]])
        maps.append((np.linalg.pinv(root * here) * root.T)[1:])  # the slopes are this matrix times returns
        coef[i] = maps[i] @ r[own[i], i]
        rest = r[own[i], i] - x[own[i]] @ coef[i]
        e.append(rest - np.average(rest, weights=time[own[i]]))
        adjust = len(own[i]) / (len(own[i]) - k - p - 1)
        noise += maps[i] @ np.diag(e[i] ** 2) @ maps[i].T * adjust / n
    level = np.array([np.mean(r[own[i], i] - x[own[i]] @ coef[i]) for i in range(n)])
    first = k if traded else 0
    y, b = level - coef[:, :first] @ f.mean(axis=0)[:first], coef[:, first:]
    prices, middle = f.mean(axis=0)[:first], np.zeros((0, 0))
    alpha = y
    if b.shape[1]:
        moment = np.cov(b.T, bias=True).reshape(b.shape[1], b.shape[1])
        noise = noise[first:, first:]
        part = max(np.linalg.eigvals(np.linalg.inv(moment) @ noise).real)
        inverse = np.linalg.inv(moment - noise * min(1, 0.5 / part))
        premia = inverse @ np.array([np.cov(b[:, j], y, bias=True)[0, 1] for j in range(b.shape[1])])
        alpha, prices, middle = y - b @ premia, np.r_[prices, premia], inverse @ moment @ inverse
    tstat = np.empty(n)
    for i in range(n):
        m = len(own[i])
        weight = np.ones(m) / m - (x[own[i]].mean(axis=0) + prices) @ maps[i]
        first_part = np.sum((weight * e[i]) ** 2) * m / (m - k - p - 1)
        tstat[i] = alpha[i] / np.sqrt(first_part + np.var(alpha) / n * (b[i] @ middle @ b[i]))
    return alpha, tstat


def shared_inflation(
    h: np.ndarray, w: np.ndarray, lags: int, df: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The variance ratios and losses of degrees of freedom of ``_hac.shared_inflation``, column by column:
    partial autocorrelations from forecast errors, autocorrelations from the companion matrix, and the
    variance of each sum as a quadratic form in the T x T autocorrelation matrix."""
    t, n = h.shape
    far = min(3 * lags, t - 2)
    own = [np.flatnonzero(w[:, i]) for i in range(n)]
    h = np.column_stack([np.where(w[:, i] > 0, h[:, i] - h[own[i], i].mean(), 0.0) for i in range(n)])
    pairs = np.array([[w[j:, i] @ w[: t - j, i] for i in range(n)] for j in range(far + 1)])
    known = np.array([[max(1, pairs[: j + 1, i].min()) for i in range(n)] for j in range(lags + 1)])
    ratio, loss, full = np.ones(n), np.ones(n), np.zeros((n, t))
    for _ in range(3):
        partial, r = np.empty((lags, n)), np.empty((far + 1, n))
        for i in range(n):
            m, size = len(own[i]), h[:, i] @ h[:, i] / len(own[i])
            for j in range(far + 1):
                raw = h[j:, i] @ h[: t - j, i] / max(1, pairs[j, i]) / size
                r[j, i] = (raw + (ratio[i] + 2 * full[i, j]) / m) / (1 + ratio[i] / m)
            r[0, i] = 1.0
            phi, error = (
                np.zeros(0),
                1.0,
            )  # the best forecast from the last j - 1 values and its error variance
            for j in range(1, lags + 1):
                forecast = sum(phi[k] * r[j - 1 - k, i] for k in range(j - 1))
                x = (r[j, i] - forecast) / error + (1 / known[j, i] if j % 2 == 0 else 0)
                partial[j - 1, i] = x
                phi, error = np.append(phi - x * phi[::-1], x), error * (1 - x**2)
        average = [r[j].mean() for j in range(1, far + 1)]
        top = sum(a * b for a, b in zip(average[1:], average[:-1], strict=True))
        decay = min(0.95, max(0.0, top / sum(a * a for a in average[:-1])))
        for j in range(lags):
            noise = (1 - partial[j] ** 2) / known[j + 1]
            mean = sum(partial[j] / noise) / sum(1 / noise)
            spread = max(0.0, sum(((partial[j] - mean) ** 2 - noise) / noise) / sum(1 / noise))
            partial[j] = (partial[j] * spread + mean * noise) / (spread + noise)
            if j == 0:
                first_variance = spread * noise / (spread + noise)
        for i in range(n):
            phi = np.zeros(0)
            for x in partial[:, i]:
                phi = np.append(phi - x * phi[::-1], x)
            companion = np.vstack([phi, np.eye(lags)[:-1]])
            shock = np.zeros((lags, lags))
            shock[0, 0] = 1.0
            start = linalg.solve_discrete_lyapunov(companion, shock)
            state, rho = start, [1.0]
            for _ in range(t - 1):
                state = companion @ state
                rho.append(state[0, 0] / start[0, 0])
            falling = [*rho[: lags + 1], *(rho[lags] * decay**j for j in range(1, t - lags))]
            sums = [w[:, i] @ linalg.toeplitz(x) @ w[:, i] for x in (rho, falling)]
            full[i] = falling if sums[1] > sums[0] else rho
            ratio[i] = max(sums) / len(own[i])
            loss[i] = w[:, i] @ linalg.toeplitz(full[i]) ** 2 @ w[:, i] / len(own[i])
    x = partial[0]
    slope, bend = 2 / (1 - x) ** 2, 4 / (1 - x) ** 3  # derivatives of (1 + x) / (1 - x)
    plain = (1 + x) / (1 - x)
    loss = loss + df * (slope / plain) ** 2 * first_variance / 2
    return ratio * (1 + bend * first_variance / 2 / plain), loss
