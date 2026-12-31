"""Out-of-sample evaluation of factor models, and the model confidence set."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _bootstrap
from ._base import Array, Lags, check_flag, check_lags, check_level, check_rng, pandas_module
from ._inputs import (
    _check_finite,
    as_panel,
    check_regressors,
    check_same_indexes,
    check_unique,
    check_values,
    column_names,
    same_periods,
)
from ._results import Result
from ._sample import warns_of_risk_free

__all__ = ["ModelConfidenceSetResult", "OutOfSampleResult", "model_confidence_set", "out_of_sample"]


@dataclass(frozen=True, eq=False)
class OutOfSampleResult(Result):
    r"""What ``out_of_sample`` measured, one entry per model in the order of ``names``.

    ``sharpe_ratios`` are the out-of-sample Sharpe ratios per period of each model's tangency portfolio,
    ``rms_alphas`` the root mean square of the test assets' out-of-sample alphas, and
    ``total_rsquared`` and ``predictive_rsquared`` the shares of the test assets' squared returns that
    \(\hat\beta' f_t\) and \(\hat\beta'\hat\lambda\) explain. ``returns`` holds the tangency portfolios'
    returns and ``losses`` each period's mean squared predictive pricing error across the test assets,
    one row per out-of-sample period and one column per model: the losses for
    ``model_confidence_set``, which the method of that name runs with the models' names. ``window`` is
    the length of the estimation window (the first one, when ``expanding``).
    """

    names: list[str]
    sharpe_ratios: Array
    rms_alphas: Array
    total_rsquared: Array
    predictive_rsquared: Array
    returns: Array
    losses: Array
    window: int
    expanding: bool
    nobs: int | None = None
    n_dropped: int = 0

    def summary(self) -> str:
        """A text summary: one row of out-of-sample measures per model."""
        kind = "expanding" if self.expanding else "rolling"
        width = max(8, *map(len, self.names))
        lines = [
            f"Out-of-sample evaluation, {kind} window of {self.window} periods, "
            f"{len(self.losses)} periods out of sample, T = {self._periods()}",
            f"{'model':<{width}}  Sharpe ratio  RMS alpha  total R2  predictive R2",
        ]
        for i, name in enumerate(self.names):
            lines.append(
                f"{name:<{width}}  {self.sharpe_ratios[i]:12.3f}  {self.rms_alphas[i]:9.4f}  "
                f"{self.total_rsquared[i]:8.3f}  {self.predictive_rsquared[i]:13.3f}"
            )
        lines.append(
            "Sharpe ratio: of the factors' tangency portfolio, per period; predictive R2: of the betas times "
            "the mean factors.\nmodel_confidence_set() tests which models are the best."
        )
        return "\n".join(lines)

    def model_confidence_set(self, **options: Any) -> ModelConfidenceSetResult:
        """``model_confidence_set`` on ``losses``, with the models' names; ``options`` are its options."""
        res = model_confidence_set(self.losses, **options)
        name = dict(zip(res.names, self.names, strict=True))
        return replace(
            res,
            names=self.names,
            included=[name[n] for n in res.included],
            eliminated=[name[n] for n in res.eliminated],
        )

    def to_frame(self) -> Any:
        """One row per model as a pandas DataFrame (needs pandas)."""
        return pandas_module().DataFrame(
            {
                "sharpe_ratios": self.sharpe_ratios,
                "rms_alphas": self.rms_alphas,
                "total_rsquared": self.total_rsquared,
                "predictive_rsquared": self.predictive_rsquared,
            },
            index=self.names,
        )


def _fit(x: Array, y: Array) -> tuple[Array, Array, Array]:
    """The factors' means, the slopes of ``y`` on ``[1, x]`` and the tangency weights in one window."""
    lam = x.mean(axis=0)
    xc = x - lam
    q, upper = np.linalg.qr(xc)  # slopes of the regression with intercept, as xc is centred
    return lam, np.linalg.solve(upper, q.T @ y), np.linalg.solve(xc.T @ xc / len(x), lam)


def _moving_sums(x: Array, y: Array, first: int, expanding: bool) -> tuple[Array, ...]:
    """The sums of ``x``, ``y``, ``x x'``, ``x y'`` and ``y^2`` over the first ``first`` periods and over each
    window after it, which ends one period later and, unless ``expanding``, starts one later too."""

    def products(rows: slice) -> tuple[Array, ...]:
        a, b = x[rows], y[rows]
        return a, b, a[:, :, None] * a[:, None, :], a[:, :, None] * b[:, None, :], b * b

    changes = products(slice(first, None))
    if not expanding:
        left = products(slice(0, len(x) - first))
        changes = tuple(entered - gone for entered, gone in zip(changes, left, strict=True))
    a, b = x[:first], y[:first]
    start = a.sum(axis=0), b.sum(axis=0), a.T @ a, a.T @ b, (b * b).sum(axis=0)
    return tuple(
        np.cumsum(np.concatenate([whole[None], change]), axis=0)
        for whole, change in zip(start, changes, strict=True)
    )


def _spread_enough(variance: Array, largest: Array) -> NDArray[np.bool_]:
    """In which windows (rows) the variances from ``_moving_sums`` are accurate for every column: none far
    below that of the first window, whose rounding error the sums keep, nor tiny beside the ``largest``
    value of the group, which may enter a window and leave again."""
    out: NDArray[np.bool_] = (variance >= np.maximum(0.01 * variance[0], (1e-4 * largest) ** 2)).all(axis=1)
    return out


def _moving_fits(
    f: Array, r: Array, window: int, expanding: bool
) -> Iterator[tuple[slice, Array, Array, Array, NDArray[np.bool_]]]:
    """``_fit`` for every window, many windows at a time: neighbours share all periods but one or two, so
    their sums and cross-products come from the first of the group by adding what enters and taking off
    what leaves. Yields the windows, their fits and which of them are accurate.

    The sums are taken about the means of the group's first window and start afresh with every group, so
    rounding does not build up. Cross-products square the condition number, so a window only counts as
    accurate when the factors are far from collinear in it and every column varies enough
    (``_spread_enough``); ``_fit`` does the others.
    """
    t, k, n = len(f), f.shape[1], r.shape[1]
    size = max(20, min(500, 2_000_000 // (k * n)))
    for start in range(0, t - window, size):
        ends = np.arange(window + start, min(window + start + size, t))
        rows = slice(0 if expanding else start, ends[-1])
        first = int(ends[0]) - rows.start  # periods in the first window
        f_mean = f[rows][:first].mean(axis=0)
        x, y = f[rows] - f_mean, r[rows] - r[rows][:first].mean(axis=0)
        sum_x, sum_y, sum_xx, sum_xy, sum_yy = _moving_sums(x, y, first, expanding)

        count = (ends if expanding else np.full(len(ends), window))[:, None]
        cross_xx = sum_xx - sum_x[:, :, None] * sum_x[:, None, :] / count[:, :, None]
        cross_xy = sum_xy - sum_x[:, :, None] * sum_y[:, None, :] / count[:, :, None]
        var_x = np.diagonal(cross_xx, axis1=1, axis2=2) / count
        var_y = sum_yy / count - (sum_y / count) ** 2
        good = (var_x > 0).all(axis=1)
        good &= _spread_enough(var_x, np.abs(f[rows]).max(axis=0))
        good &= _spread_enough(var_y, np.abs(r[rows]).max(axis=0))

        # Regressions on the factors over their standard deviations; the windows left to _fit get an identity.
        sd = np.sqrt(np.where(good[:, None], var_x * count, 1.0))
        corr = np.where(good[:, None, None], cross_xx / (sd[:, :, None] * sd[:, None, :]), np.eye(k))
        good &= np.linalg.eigvalsh(corr)[:, 0] > 1e-3
        corr = np.where(good[:, None, None], corr, np.eye(k))
        lam = f_mean + sum_x / count
        beta = np.linalg.solve(corr, cross_xy / sd[:, :, None]) / sd[:, :, None]
        weights = np.linalg.solve(corr, (lam / sd)[:, :, None])[:, :, 0] / sd * count
        yield slice(start, start + len(ends)), lam, beta, weights, good


@warns_of_risk_free
def out_of_sample(
    test_assets: ArrayLike,
    models: Mapping[str, ArrayLike],
    *,
    window: int | None = None,
    expanding: bool = False,
    dropna: bool = False,
) -> OutOfSampleResult:
    r"""Out-of-sample performance of factor models, re-estimated on a rolling or expanding window.

    ``models`` maps a name to that model's factors, which must be traded (excess returns), as in
    ``compare_models``. Each period \(t\) after the first ``window`` periods, each model is estimated on
    the ``window`` periods before \(t\) (all of them with ``expanding=True``): the betas
    \(\hat\beta\) of the test assets (time-series regressions with an intercept), the factor premia
    \(\hat\lambda\) (the factors' means) and the tangency weights \(\hat w = \hat\Sigma_f^{-1}\hat\lambda\),
    with \(\hat\Sigma_f\) the factors' covariance over the number of periods in the window.
    In period \(t\) it is then judged on data it has not seen:

    - ``sharpe_ratios``: the Sharpe ratio of the tangency portfolio's returns \(\hat w' f_t\), as in
      Kozak, Nagel and Santosh (2020) and Lettau and Pelger (2020), with the sample variance over
      \(n - 1\) for \(n\) periods (``sharpe_ratio`` divides by \(n\));
    - ``rms_alphas``: \(\sqrt{\tfrac1N\sum_i \bar\alpha_i^2}\), with \(\bar\alpha_i\) the mean of
      \(r_{it} - \hat\beta_i' f_t\) over the out-of-sample periods (Lettau and Pelger 2020);
    - ``total_rsquared``: \(1 - \sum_{i,t}(r_{it} - \hat\beta_i' f_t)^2 / \sum_{i,t} r_{it}^2\), and
      ``predictive_rsquared``: \(1 - \sum_{i,t}(r_{it} - \hat\beta_i'\hat\lambda)^2 / \sum_{i,t} r_{it}^2\)
      (Kelly, Pruitt and Su 2019).

    ``losses`` holds each period's \(\tfrac1N\sum_i (r_{it} - \hat\beta_i'\hat\lambda)^2\) per model; pass
    it to ``model_confidence_set``, or call ``.model_confidence_set()`` on the result, to find the
    models that predict expected returns best. ``window``
    defaults to half the periods, or to the shortest window the largest model allows if that is longer.
    With ``dropna`` a period missing in any panel is dropped for every model.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> models = {"one factor": factors[:, :1], "three factors": factors}
    >>> print(apt.out_of_sample(portfolios, models, window=120))
    Out-of-sample evaluation, rolling window of 120 periods, 120 periods out of sample, T = 240
    model          Sharpe ratio  RMS alpha  total R2  predictive R2
    one factor           -0.017     0.0141     0.201          0.010
    three factors         0.146     0.0017     0.929          0.026
    Sharpe ratio: of the factors' tangency portfolio, per period; predictive R2: of the betas times the mean factors.
    model_confidence_set() tests which models are the best.
    ```
    """  # noqa: E501
    check_flag(expanding, "expanding")
    check_flag(dropna, "dropna")
    if not isinstance(models, Mapping):
        raise TypeError("models must map a name to the factors of each model, as in {'CAPM': market}")
    if not models:
        raise ValueError("models is empty")
    names_in = list(models)
    names = [str(n) for n in names_in]
    check_unique(names, "models")
    labels = [f"factors of {n!r}" for n in names]
    check_same_indexes(zip(models.values(), labels, strict=True))
    panels = [
        same_periods(f, test_assets, n, "test_assets")[0]
        for f, n in zip(models.values(), labels, strict=True)
    ]
    r = as_panel(test_assets, "test_assets")
    periods = r.shape[0]
    if dropna:
        keep = np.isfinite(np.hstack([r, *panels])).all(axis=1)
        if not keep.any():
            raise ValueError("no period has complete data in test_assets and every model's factors")
        r, panels = r[keep], [f[keep] for f in panels]
    r = _check_finite(r, "test_assets", test_assets)
    check_values(r, "test_assets", test_assets)
    for f, label, source in zip(panels, labels, models.values(), strict=True):
        _check_finite(f, label, source)
        check_values(f, label, source)
        check_regressors(f, label, source)
    t, n = r.shape
    widest = max(f.shape[1] for f in panels)
    if window is None:
        window = max(t // 2, widest + 2)
    if isinstance(window, bool) or not isinstance(window, int | np.integer):
        raise TypeError(f"window must be an integer number of periods, got {window!r}")
    if not widest + 2 <= window <= t - 2:
        raise ValueError(
            f"window must be from {widest + 2} periods (the largest model's factors plus two) to {t - 2} "
            f"(two periods out of sample), got {window}"
        )
    rows = t - window
    size = float(np.sum(r[window:] ** 2))
    if size == 0:
        raise ValueError(
            f"test_assets are zero in all {rows} out-of-sample periods, so no R-squared is defined"
        )
    returns, losses = np.empty((rows, len(panels))), np.empty((rows, len(panels)))
    sharpe, rms, total, predictive = (np.empty(len(panels)) for _ in range(4))
    for m, f in enumerate(panels):
        fitted, predicted = np.empty((rows, n)), np.empty((rows, n))
        for these, lam, beta, weights, good in _moving_fits(f, r, window, expanding):
            for i in np.flatnonzero(~good):
                end = window + these.start + int(i)
                x, y = (a[0 if expanding else end - window : end] for a in (f, r))
                check_regressors(x, f"{labels[m]} in the window ending at period {end}", models[names_in[m]])
                lam[i], beta[i], weights[i] = _fit(x, y)
            now = f[window:][these]
            returns[these, m] = (now * weights).sum(axis=1)
            fitted[these] = np.einsum("sk,skn->sn", now, beta)
            predicted[these] = np.einsum("sk,skn->sn", lam, beta)
        if returns[:, m].std() <= 1e-12 * np.abs(returns[:, m]).max():
            raise ValueError(
                f"model {names[m]!r}: the returns of its portfolio do not vary over the {len(returns)} "
                "out-of-sample periods (its factors are constant there, or their means in the windows are "
                "zero), so its Sharpe ratio is not defined; use a shorter window or other factors"
            )
        out = r[window:]
        alpha = (out - fitted).mean(axis=0)
        losses[:, m] = ((out - predicted) ** 2).mean(axis=1)
        sharpe[m] = returns[:, m].mean() / returns[:, m].std(ddof=1)
        rms[m] = np.sqrt(np.mean(alpha**2))
        total[m] = 1 - np.sum((out - fitted) ** 2) / size
        predictive[m] = 1 - np.sum((out - predicted) ** 2) / size
    return OutOfSampleResult(
        names, sharpe, rms, total, predictive, returns, losses, int(window), bool(expanding), t, periods - t
    )


@dataclass(frozen=True, eq=False)
class ModelConfidenceSetResult(Result):
    """The model confidence set of ``model_confidence_set``.

    ``pvalues`` are the MCS p-values of the models in the order of ``names``: a model is in the set at
    confidence level \\(1 - a\\) when its p-value is above \\(a\\). ``included`` lists the models in the set
    at ``confidence_level``, ``eliminated`` the others in the order they were dropped (worst first).
    ``mean_losses`` are the models' average losses, ``lags`` the bootstrap's block length less one.
    """

    names: list[str]
    pvalues: Array
    included: list[str]
    eliminated: list[str]
    mean_losses: Array
    confidence_level: float
    method: str
    n_draws: int
    lags: int
    nobs: int | None = None
    n_dropped: int = 0

    def summary(self) -> str:
        """A text summary: each model's mean loss and MCS p-value, and the set."""
        width = max(8, *map(len, self.names))
        statistic = "T_R" if self.method == "range" else "T_max"
        lines = [
            f"Model confidence set (Hansen, Lunde and Nason 2011), {statistic} statistic, "
            f"{self.n_draws} block-bootstrap draws (blocks of {self.lags + 1}), T = {self._periods()}",
            f"{'model':<{width}}  mean loss  MCS p-value  in the {100 * self.confidence_level:g}% set",
        ]
        for name, loss, p in zip(self.names, self.mean_losses, self.pvalues, strict=True):
            lines.append(
                f"{name:<{width}}  {loss:9.4g}  {p:11.3f}  {'yes' if name in self.included else 'no'}"
            )
        return "\n".join(lines)


def model_confidence_set(
    losses: ArrayLike,
    *,
    confidence_level: float = 0.95,
    method: Literal["range", "max"] = "range",
    lags: Lags = "auto",
    dropna: bool = False,
    bootstrap: int = 999,
    rng: int | np.random.Generator | None = None,
) -> ModelConfidenceSetResult:
    r"""The model confidence set of Hansen, Lunde and Nason (2011): the models not worse than the best.

    The set holds the models whose losses are not significantly worse than the best's.

    ``losses`` has one row per period and one column per model, such as ``out_of_sample(...).losses``
    or squared forecast errors; lower is better. Starting from all models, each step tests that the
    remaining ones have equal expected losses and, if rejected, drops the worst; the set is what is left
    when the test no longer rejects at \(1 -\) ``confidence_level``. With ``method="range"`` the statistic
    is \(T_R = \max_{i,j} |\bar d_{ij}| / \widehat{\mathrm{se}}(\bar d_{ij})\) over the pairwise loss
    differences and the model dropped is the one with the largest standardised difference against
    another; with ``"max"`` it is \(T_{\max} = \max_i \bar d_{i\cdot} / \widehat{\mathrm{se}}(\bar
    d_{i\cdot})\), each model's loss against the average of the remaining ones. Standard errors and the
    null distribution come from a circular block bootstrap of the periods with ``bootstrap`` draws and
    blocks of ``lags + 1`` periods; ``lags="auto"`` chooses them by Politis and White (2004) on the losses.
    A model's MCS p-value is the largest p-value of the tests up to its elimination (1 for the last
    model), so the models in the set are those with a p-value above \(1 -\) ``confidence_level``.
    Hansen, Lunde and Nason report 90% and 75% sets; the p-values serve any level.

    It gives the same p-values as ``MCS(losses, size, method, bootstrap="circular")`` of the arch package
    given the same bootstrap draws.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> losses = rng.standard_normal((240, 3)) ** 2  # squared forecast errors, one column per model
    >>> losses[:, 2] += 1  # the third model is worse
    >>> print(apt.model_confidence_set(losses, rng=0))
    Model confidence set (Hansen, Lunde and Nason 2011), T_R statistic, 999 block-bootstrap draws (blocks of 2), T = 240
    model     mean loss  MCS p-value  in the 95% set
    model_0       1.041        0.787  yes
    model_1       1.004        1.000  yes
    model_2        1.93        0.000  no
    ```
    """  # noqa: E501
    check_level(confidence_level)
    check_lags(lags)
    check_flag(dropna, "dropna")
    check_rng(rng)
    if method not in ("range", "max"):
        raise ValueError(f"method must be 'range' or 'max', got {method!r}")
    _bootstrap.check_draws(bootstrap, "model_confidence_set")
    raw = as_panel(losses, "losses")
    keep = np.isfinite(raw).all(axis=1) if dropna else np.ones(raw.shape[0], dtype=bool)
    if not keep.any():
        raise ValueError("no period has complete data in losses")
    x = _check_finite(raw[keep], "losses", losses)
    t, k = x.shape
    if k < 2:
        raise ValueError("the model confidence set needs the losses of at least two models")
    names = column_names(losses, k, "model")
    check_unique(names, "losses")
    if lags == "auto":
        lags = _bootstrap.block_lags(x)
    if lags in ("andrews", "llsw"):
        raise ValueError(f"the bootstrap needs a block length: lags an integer or 'auto', not {lags!r}")
    gen = np.random.default_rng(rng)
    rows = _bootstrap.Resamples(t, bootstrap, lags, gen, 2)
    means = x.mean(axis=0)
    floor = 1e-12 * np.abs(means).max()  # differences of copied models are rounding error
    # bootstrap means of each model's loss, centred at the sample mean
    draws = rows.means(x - means)
    included = np.ones(k, dtype=bool)
    order: list[tuple[int, float]] = []
    while included.sum() > 1:
        idx = np.flatnonzero(included)
        if method == "max":
            d = means[idx] - means[idx].mean()
            dd = draws[:, idx] - draws[:, idx].mean(axis=1, keepdims=True)
            se = np.sqrt((dd**2).mean(axis=0))
            if (se <= floor).any():
                raise ValueError(
                    "a model's loss differs from the average over the models by the same amount in every "
                    "period; drop copies and averages of other models"
                )
            stat, sim = d / se, (dd / se).max(axis=1)
            worst = int(np.argmax(stat))
            high = float(stat[worst])
        else:
            d = means[idx, None] - means[None, idx]
            dd = draws[:, idx, None] - draws[:, None, idx]
            se = np.sqrt((dd**2).mean(axis=0))
            if (se[~np.eye(len(idx), dtype=bool)] <= floor).any():
                raise ValueError(
                    "the losses of two models differ by the same amount in every period; drop one"
                )
            se += np.eye(len(idx))  # the diagonal, a model against itself, is zero
            z = d / se
            sim = (dd / se).max(axis=(1, 2))
            worst = int(np.unravel_index(np.argmax(z), z.shape)[0])
            high = float(z.max())
        # draws equal to the statistic are left out, as arch does; rounding must not decide
        p = float(np.mean(sim > high + 1e-12 * max(high, 1.0)))
        order.append((int(idx[worst]), p))
        included[idx[worst]] = False
    order.append((int(np.flatnonzero(included)[0]), 1.0))
    pvalues = np.empty(k)
    running = 0.0
    for model, p in order:
        running = max(running, p)
        pvalues[model] = running
    alpha = round(1 - confidence_level, 12)  # 1 - 0.9 is below 0.1
    dropped = [names[m] for m, _ in order if pvalues[m] <= alpha]
    return ModelConfidenceSetResult(
        names,
        pvalues,
        [nm for nm, p in zip(names, pvalues, strict=True) if p > alpha],
        dropped,
        means,
        float(confidence_level),
        method,
        int(bootstrap),
        int(lags),
        t,
        raw.shape[0] - t,
    )
