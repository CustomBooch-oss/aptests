"""Factor selection with many candidate factors: Harvey and Liu (2021); Feng, Giglio and Xiu (2020)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar, Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from . import _bootstrap
from ._base import Array, Lags, check_integer, check_lags, check_lags_below, check_level, pandas_module
from ._hac import long_run, nw_bandwidth
from ._inputs import (
    check_regressors,
    check_returns,
    check_same_index,
    check_unique,
    column_labels,
    column_names,
    numbered,
    paired,
    refuse_level,
    same_periods,
    unbalanced_panels,
)
from ._lasso import Lasso, covariance_folds, cross_validated_lasso, series_folds
from ._results import Estimates, Result
from ._sample import with_sample

__all__ = ["FengGiglioXiuResult", "HarveyLiuResult", "feng_giglio_xiu", "harvey_liu"]


@dataclass(frozen=True, eq=False)
class HarveyLiuResult(Result):
    r"""The factors ``harvey_liu`` selected, in the order selected, and every step's statistics.

    ``steps`` holds one ``{factor: SI}`` dictionary per step, the scaled-intercept statistic of each
    candidate added to the model selected so far (negative: the candidate shrinks the pricing errors).
    ``single_pvalues`` holds each candidate's own bootstrap p-value at each step, and ``pvalues`` the
    p-value of each step's best candidate after the multiple-testing adjustment (the bootstrap
    distribution of the minimum over the candidates), on which the selection stops.
    """

    selected: list[str]
    baseline: list[str]
    steps: list[dict[str, float]]
    single_pvalues: list[dict[str, float]]
    pvalues: list[float]
    threshold: float
    method: str
    names: list[str]
    n_draws: int
    nobs: int | None = None
    n_dropped: int = 0
    lags: int | str | None = None

    def summary(self) -> str:
        """A text summary: the factors selected and, per step, the best candidate and its p-value."""
        lines = [
            f"Harvey-Liu bootstrap factor selection ({self.method} scaled intercepts, {self.n_draws} draws, "
            f"select at p <= {self.threshold:.4g}), T = {self._periods()}",
            f"Baseline: {', '.join(self.baseline) or 'none'}",
        ]
        for i, (step, p) in enumerate(zip(self.steps, self.pvalues, strict=True)):
            best = min(step, key=step.__getitem__)
            verdict = "selected" if i < len(self.selected) else "not selected"
            lines.append(
                f"Step {i + 1}: {best}, SI = {step[best]:.4f}, multiple-test p = {p:.4f} ({verdict})"
            )
        lines.append(f"Selected: {', '.join(self.selected) or 'none'}")
        return "\n".join(lines)

    def to_frame(self) -> Any:
        """One row per step and candidate: the statistic, its single-test p-value, and whether the
        candidate was selected at that step (a pandas DataFrame; needs pandas)."""
        pd = pandas_module()
        rows = [
            {
                "step": i + 1,
                "factor": name,
                "statistic": value,
                "single_pvalue": self.single_pvalues[i][name],
                "selected": i < len(self.selected) and self.selected[i] == name,
            }
            for i, step in enumerate(self.steps)
            for name, value in step.items()
        ]
        return pd.DataFrame(rows)


class _Sums(NamedTuple):
    """The sums over the periods that a block of resamples' statistics need, for ``f1 = [1, factors]``.
    ``mult`` holds each resample's count of every period (resamples x T); sums run over the periods
    with a return, weighted by the counts."""

    yf: Array  # resamples x assets x columns of f1: sum of mult * y * f1
    yy: Array  # resamples x assets: sum of mult * y^2
    n_obs: Array  # resamples x assets: sum of mult
    distinct: Array  # resamples x assets: the periods with mult > 0
    ff: Array  # resamples x (assets or 1) x pairs of columns (see _pairs): sum of mult * f1_i * f1_j
    value: Array | None  # resamples x assets: sum of mult * market value


def _pairs(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pairs of ``k`` columns, each once: their first and second column, and the place of every pair."""
    i, j = np.triu_indices(k)
    at = np.empty((k, k), dtype=int)
    at[i, j] = at[j, i] = np.arange(len(i))
    return i, j, at


def _sums(mult: Array, y: Array, present: Array, f1: Array, value: Array | None = None) -> _Sums:
    """The sums of a block of resamples. They are linear in ``mult``, so matrix products form them for the
    whole block. Every model and candidate set is made of columns of ``f1``, so the same sums serve every
    step of the search: a statistic then takes algebra of the size of the model and the assets, with no
    pass over the periods."""

    def each(columns: Array, a: Array) -> Array:
        """The sum over the periods of ``mult * a[:, i] * columns[:, c]`` (resamples x assets i x c)."""
        return np.stack([(mult * c) @ a for c in columns.T], axis=2)

    i, j, _ = _pairs(f1.shape[1])
    products = f1[:, i] * f1[:, j]
    return _Sums(
        each(f1, y),
        mult @ (y * y),
        mult @ present,
        (mult > 0) @ present,
        (mult @ products)[:, None] if present.all() else each(products, present),
        None if value is None else mult @ value,
    )


def _fit(
    sums: _Sums, model: np.ndarray, cand: np.ndarray, ok: np.ndarray, shift: Array | None
) -> tuple[Array, Array, Array, np.ndarray]:
    """Intercepts for every resample of ``sums`` at once (a leading axis), the regressors being the
    columns ``model`` of f1 and the candidates its columns ``cand``."""
    xy, yc, yy, counts = sums.yf[:, :, model], sums.yf[:, :, cand], sums.yy, sums.n_obs
    ok = ok.copy()
    # The products of the regressors have one entry on the asset axis when every asset has the same periods,
    # and are then factorised once for all assets.
    ff = sums.ff
    alike, k, at = ff.shape[1] == 1, len(model), _pairs(sums.yf.shape[2])[2]
    xx = ff[:, :, at[model[:, None], model]]  # cross-products of the regressors, with the candidates
    xc = ff[:, :, at[model[:, None], cand]]
    cc = ff[:, :, at[cand, cand]]  # and the candidates' sums of squares
    xx[~ok[:, :1] if alike else ~ok] = np.eye(k)  # placeholders, left out of the statistic
    # a regressor constant in a resample leaves rounding error in the solutions, not a singular matrix
    size = np.sqrt(np.diagonal(xx, axis1=2, axis2=3))
    if k > 1 and not np.linalg.eigvalsh(xx / (size[..., None] * size[..., None, :]))[..., 0].min() > 1e-12:
        raise np.linalg.LinAlgError("Singular matrix")
    if alike:
        coef = np.swapaxes(np.linalg.solve(xx[:, 0], np.swapaxes(xy, 1, 2)), 1, 2)
        explained = coef @ xc[:, 0]
    else:
        coef = np.linalg.solve(xx, xy[..., None])[..., 0]
        explained = (coef[:, :, None, :] @ xc)[:, :, 0, :]
    resid = np.maximum(yy - (coef * xy).sum(axis=-1), 0.0)
    # One solution gives the first column of the inverse, for the intercept's standard error, and the
    # candidates' slopes on the baseline regressors.
    first = np.zeros((*xx.shape[:2], k, 1))
    first[:, :, 0] = 1.0
    solved = np.linalg.solve(xx, np.concatenate([first, xc], axis=3))
    inv00, proj = solved[:, :, 0, 0], solved[:, :, :, 1:]
    se = np.sqrt(resid / np.maximum(counts - k, 1) * inv00)
    # The augmented fits by partitioned regression: the candidate's slope is its cross-product with y
    # over its sum of squares, both after the baseline regressors.
    rest = cc - (xc * proj).sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (yc - explained) / rest
    plus = coef[..., :1] - proj[:, :, 0, :] * slope
    if not (np.isfinite(plus) & (rest > 1e-12 * cc))[ok].all():
        raise np.linalg.LinAlgError("Singular matrix")  # a candidate spanned by the baseline regressors
    if shift is not None:
        plus = plus + slope * shift
    ok &= resid > 1e-12 * yy  # not constant or spanned: its fit is exact up to rounding
    return coef[..., 0], se, plus, ok


def _null_shift(base: Array, cand: Array) -> Array:
    """The intercept of each candidate's regression on ``[1, base]`` over all periods. Subtracting it gives
    the pseudo-factor of Harvey and Liu (2021). As in their code, one for all assets also when returns are
    missing, so that an asset with gaps can have another intercept beside it."""
    x = np.column_stack([np.ones(len(base)), base])
    out: Array = np.linalg.solve(x.T @ x, x.T @ cand)[0]
    return out


def _statistics(a: Array, s: Array, plus: Array, ok: np.ndarray, weights: Array | None, method: str) -> Array:
    """The scaled-intercept statistic SI of each candidate (one per column of ``plus``)."""
    base, aug = np.abs(a[ok]) / s[ok], np.abs(plus[ok]) / s[ok, None]
    w = np.ones(int(ok.sum())) if weights is None else weights[ok]
    size = np.median(base) if method == "median" else w @ base / w.sum()
    if size <= 1e-10:  # rounding error: the intercepts are in units of their standard errors
        raise ValueError(
            "the mean returns of the test assets (their alphas, with factors in the model) are zero, so "
            "there is nothing for a factor to explain; were the means taken out?"
        )
    if method == "median":
        out: Array = (np.median(aug, axis=0) - size) / size
        return out
    return np.asarray((w @ (aug - base[:, None])) / (w @ base), dtype=float)


@with_sample
def harvey_liu(
    test_assets: ArrayLike,
    factors: ArrayLike,
    *,
    baseline: str | int | Sequence[str | int] = (),
    method: Literal["mean", "median"] = "mean",
    market_values: ArrayLike | None = None,
    confidence_level: float = 0.95,
    unbalanced: bool = False,
    lags: Lags = 0,
    dropna: bool = False,
    bootstrap: int = 999,
    rng: int | np.random.Generator | None = None,
) -> HarveyLiuResult:
    r"""Harvey and Liu (2021) bootstrap selection of factors from many candidates ("lucky factors").

    Each test asset's time-series regression on the model selected so far gives its intercept
    \(a_i\) and the intercept's standard error \(s_i\); adding a candidate factor gives
    \(a_i^+\). A candidate is judged by how much it shrinks the scaled intercepts,

    \[ SI = \frac{\tfrac1N \sum_i (|a_i^+| - |a_i|)/s_i}{\tfrac1N \sum_i |a_i|/s_i}, \]

    (``method="mean"``) or, with ``method="median"``, robust to outliers with individual stocks, the
    median of \(|a_i^+|/s_i\) less that of \(|a_i|/s_i\), over the latter. With ``market_values`` (periods
    by assets) the sums are weighted by each asset's share of the total market value, averaged over the
    periods (their value-weighted statistic). Both models' intercepts are scaled by the baseline model's
    \(s_i\).

    Under the null that a candidate adds nothing, it is replaced by itself less the intercept of its
    regression on the selected factors (with no factor selected yet, the candidate demeaned), so that they
    explain its mean. The pseudo-factor leaves every intercept unchanged in the sample, except those of
    assets with missing returns: it is the same for all assets, as in the authors' code. Resampling the
    periods (with ``bootstrap`` draws, in blocks of ``lags + 1`` periods, whose length ``lags="auto"``
    chooses from ``factors``) gives each candidate's null distribution, and the minimum over the candidates
    in each draw gives the multiple-testing adjusted p-value of the best one (White 2000). The best candidate
    is selected when that p-value is at most \(1 - \text{confidence\_level}\), and the search repeats with it
    added to the model; it stops at the first step where the best candidate is not significant.

    ``factors`` holds every candidate, and ``baseline`` names (or numbers) those of its columns
    that are in the model from the start. ``unbalanced=True`` allows missing returns, as with
    individual stocks: each asset's regressions use the periods where it has a return, and an asset
    enters a sample's statistic (the data's or a draw's) when it has at least four more different
    periods than the augmented model has coefficients.

    The test is conservative when useless candidates have mean 0 but rejects too often when their
    means are far from 0, since the null removes the mean: with three useless candidates of mean
    0.5% a month (sd 3%), 25 assets and T = 240, one was selected 20.5% of the time at the 5% level
    (2.7% with mean 0; validation page).

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
    >>> print(apt.harvey_liu(portfolios, factors, rng=0))
    Harvey-Liu bootstrap factor selection (mean scaled intercepts, 999 draws, select at p <= 0.05), T = 240
    Baseline: none
    Step 1: factor_1, SI = -0.5439, multiple-test p = 0.0020 (selected)
    Step 2: factor_2, SI = -0.7623, multiple-test p = 0.0030 (selected)
    Step 3: factor_0, SI = -0.2638, multiple-test p = 0.4630 (not selected)
    Selected: factor_1, factor_2
    ```
    """
    check_level(confidence_level)
    _bootstrap.check_draws(bootstrap, "harvey_liu")
    if method not in ("mean", "median"):
        raise ValueError(f"method must be 'mean' or 'median', got {method!r}")
    if method == "median" and market_values is not None:
        raise ValueError("market_values apply to method='mean' (Harvey and Liu's value-weighted statistic)")
    check_lags(lags)
    if lags in ("andrews", "llsw"):
        raise ValueError(
            "harvey_liu resamples blocks of lags + 1 periods, so lags must be an integer or 'auto'; "
            f"got {lags!r}"
        )
    if unbalanced:
        f, r, rows = unbalanced_panels(test_assets, factors, dropna)
        empty = ~np.isfinite(r).any(axis=0)
        if empty.any():
            bad = column_labels(test_assets, r.shape[1], np.flatnonzero(empty))
            raise ValueError(f"test_assets column {bad[0]} has no return in any period")
    else:
        f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
        rows = None
    check_same_index(factors, market_values, "factors", "market_values")
    t = r.shape[0]
    names = column_names(factors, f.shape[1], "factor")
    if len(set(names)) < len(names):
        raise ValueError(f"the factors need distinct names to be told apart; got {', '.join(names)}")
    check_regressors(f, "factors", factors)
    refuse_level(f, "factors", factors)
    base = [
        _position(b, names)
        for b in ([baseline] if isinstance(baseline, str | int | np.integer) else baseline)
    ]
    if len(set(base)) < len(base):
        raise ValueError("baseline names a factor twice")
    candidates = [j for j in range(len(names)) if j not in base]
    if not candidates:
        raise ValueError("every factor is in baseline; harvey_liu needs at least one candidate")
    present = np.isfinite(r).astype(float)
    if unbalanced:
        _varies(f, present, names, test_assets)
    else:
        check_returns(r, "test_assets", test_assets, joint=False)
    y = np.where(present > 0, r, 0.0)
    if market_values is not None and dropna and not unbalanced:
        raise ValueError(
            "market_values with dropna=True: use unbalanced=True instead, which keeps the periods aligned"
        )
    w = _weights(market_values, test_assets, r, rows, present) if market_values is not None else None
    most = len(names) + 1  # coefficients of the largest augmented model
    if t < most + 4:
        raise ValueError(f"harvey_liu needs at least {most + 4} periods for {len(names)} factors; got T={t}")
    lags = _bootstrap.auto_lags(lags, bootstrap, f)  # the factors: returns may be missing
    draws = _bootstrap.Resamples(t, bootstrap, lags, np.random.default_rng(rng), most + 4)

    f1 = np.column_stack([np.ones(t), f])
    # numbers in the sums of one resample, and the resamples taken at a time
    pairs = f1.shape[1] * (f1.shape[1] + 1) // 2
    size = y.shape[1] * (f1.shape[1] + 4) + (1 if present.all() else y.shape[1]) * pairs
    block = max(1, min(500_000 // t, 1_000_000 // size))

    def draw_sums() -> Iterator[_Sums]:
        for counts in draws.counts(block):
            yield _sums(counts, y, present, f1, w)

    def stats(sums: _Sums, model: list[int], cand: list[int], shift: Array | None = None) -> Array:
        enough, value = sums.distinct >= len(model) + 6, sums.value
        cols = np.array([0, *(1 + np.array(model, dtype=int))])
        a, s, plus, ok = _fit(sums, cols, 1 + np.array(cand), enough, shift)
        if (ok.sum(axis=1) < 2).any():
            raise ValueError(
                "too few test assets have enough periods with a return for the scaled intercepts"
            )
        return np.array(
            [
                _statistics(a[i], s[i], plus[i], ok[i], None if value is None else value[i], method)
                for i in range(len(a))
            ]
        )

    whole = _sums(np.ones((1, t)), y, present, f1, w)
    # The sums of all the draws are kept for the next steps if under 100 MB, else formed again at each step.
    kept = list(draw_sums()) if 8 * bootstrap * size < 1e8 else None

    model, steps, singles, pvalues, selected = list(base), [], [], [], []
    threshold = round(1.0 - confidence_level, 12)  # 1 - 0.9 is below 0.1
    while candidates:
        cand = f[:, candidates]
        null = _null_shift(f[:, model], cand)
        real = stats(whole, model, candidates)[0]
        try:
            boot = np.concatenate([stats(sums, model, candidates, null) for sums in kept or draw_sums()])
        except (np.linalg.LinAlgError, ValueError) as err:
            raise ValueError(_bootstrap.DEGENERATE) from err
        steps.append({names[j]: float(v) for j, v in zip(candidates, real, strict=True)})
        singles.append({names[j]: _bootstrap.pvalue(-real[i], -boot[:, i]) for i, j in enumerate(candidates)})
        best = int(np.argmin(real))
        pvalues.append(_bootstrap.pvalue(-real[best], -boot.min(axis=1)))
        if pvalues[-1] > threshold:
            break
        model.append(candidates.pop(best))
        selected.append(names[model[-1]])
    return HarveyLiuResult(
        selected, [names[j] for j in base], steps, singles, pvalues, threshold, method, names, bootstrap
    )


def _position(b: str | int, names: list[str]) -> int:
    if isinstance(b, str) or numbered(names):
        if str(b) not in names:
            raise ValueError(f"baseline factor {b!r} is not a column of factors ({', '.join(names)})")
        return names.index(str(b))
    if isinstance(b, bool) or not isinstance(b, int | np.integer) or not 0 <= b < len(names):
        raise ValueError(f"baseline holds factor names or column numbers 0 to {len(names) - 1}; got {b!r}")
    return int(b)


def _varies(f: Array, present: Array, names: list[str], test_assets: ArrayLike) -> None:
    """Raise if a factor is constant, or the factors are collinear, over the periods of a test asset long
    enough to enter the statistic: the asset's intercept beside them is not identified."""
    enough = present.sum(axis=0) >= 6
    for j, name in enumerate(names):
        x = np.where(present > 0, f[:, j : j + 1], np.nan)[:, enough]
        flat = np.nanmax(x, axis=0) - np.nanmin(x, axis=0) <= 1e-12 * np.abs(f[:, j]).max()
        for c in column_labels(test_assets, present.shape[1], np.flatnonzero(enough)[flat]):
            raise ValueError(
                f"factor {name!r} is constant over the periods of test_assets column {c}, so that asset "
                "cannot tell it from the intercept; leave out the asset or the factor"
            )

    for i in np.flatnonzero(enough & (present.sum(axis=0) < len(present))):
        own = f[present[:, i] > 0]
        own = (own - own.mean(axis=0)) / own.std(axis=0)
        if np.linalg.matrix_rank(own) < min(own.shape[1], len(own) - 1):
            label = column_labels(test_assets, present.shape[1], [int(i)])[0]
            raise ValueError(
                f"the factors are collinear over the periods of test_assets column {label}; leave out the "
                "asset or one of the factors"
            )


def _weights(
    market_values: ArrayLike, test_assets: ArrayLike, r: Array, rows: Array | None, present: Array
) -> Array:
    """Each asset's share of the market value in each period (0 where it has no return)."""
    _, v = same_periods(test_assets, market_values, "test_assets", "market_values")
    given = column_names(market_values, v.shape[1], "asset")
    labels = column_names(test_assets, r.shape[1], "asset")
    mine, theirs = (list(getattr(x, "columns", [])) for x in (market_values, test_assets))
    swapped = mine != theirs and set(mine) == set(theirs)  # 101.0 names the same asset as 101
    if swapped or (given != labels and sorted(given) == sorted(labels)):
        raise ValueError("market_values has the columns of test_assets in another order: reorder them")
    if rows is not None:
        v = v[np.asarray(rows, dtype=int)]
    if v.shape != r.shape:
        raise ValueError(f"market_values must have the shape of test_assets {r.shape}; got {v.shape}")
    v = np.where(present > 0, v, 0.0)
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("market_values must be non-negative, and given wherever a test asset has a return")
    total = v.sum(axis=1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("market_values must have a positive total in every period")
    return np.asarray(v / total)


@dataclass(frozen=True, eq=False)
class FengGiglioXiuResult(Estimates):
    r"""SDF loadings of the tested factors, controlling for a selected subset of many factors.

    ``params`` are \(\lambda_g\), the SDF loadings of the tested factors (labelled by ``names``), from
    the cross-sectional regression of mean returns on the covariances of the returns with the tested
    factors and with the selected controls (Feng, Giglio and Xiu 2020, equation 9). ``cov["robust"]``
    is their covariance (Theorem 2 and, by default, the noise of the assets' own returns, with ``lags``
    Newey-West lags). ``selected`` are the controls
    used: the union of ``selected_first`` (the controls that explain mean returns, equation 7) and
    ``selected_second`` (those whose covariances track the tested factors', equation 8).
    ``params_single`` are the single-selection estimates, with ``selected_first`` alone, whose
    inference the paper shows is biased. ``penalties`` are the LASSO penalties of the first, second
    and variance (equation 10) selections; with several tested factors the last two are averages (in logs)
    over the factors, each of which has its own, so passing them as ``penalty`` can select other
    controls. ``selection_frequency`` is how often each control was
    selected (in either step) at the penalties chosen by each random split of the cross-validation:
    how stable the selection is. ``folds`` and ``repeats`` are those of the cross-validation (``None`` with
    given penalties).
    """

    params: Array
    cov: dict[str, Array]
    names: list[str]
    selected: list[str]
    selected_first: list[str]
    selected_second: list[str]
    params_single: Array
    penalties: tuple[float, float, float]
    selection_frequency: dict[str, float]
    control_names: list[str]
    folds: int | None = None
    repeats: int | None = None
    nobs: int | None = None
    n_dropped: int = 0
    lags: int | str | None = None
    _default_kind: ClassVar[str] = "robust"

    def _estimates(self) -> Array:
        return self.params

    def summary(self) -> str:
        """A text table of the SDF loadings and the controls selected."""
        return (
            f"Feng-Giglio-Xiu double-selection SDF loadings, T = {self._periods()}, "
            f"{len(self.control_names)} candidate controls\n{self._table()}\n"
            f"Controls selected ({len(self.selected)}): {', '.join(self.selected) or 'none'}\n"
            f"Single-selection estimates: "
            + "  ".join(f"{n} = {v:.4g}" for n, v in zip(self.names, self.params_single, strict=True))
        )


@with_sample
def feng_giglio_xiu(
    test_assets: ArrayLike,
    factors: ArrayLike,
    controls: ArrayLike,
    *,
    penalty: tuple[float, float, float] | None = None,
    folds: int = 10,
    repeats: int = 20,
    small_sample: bool = True,
    lags: Lags = 0,
    dropna: bool = False,
    rng: int | np.random.Generator | None = None,
) -> FengGiglioXiuResult:
    r"""Feng, Giglio and Xiu (2020) test of new factors against a zoo of existing ones.

    The SDF is \(m_t \propto 1 - \lambda_g' g_t - \lambda_h' h_t\), with \(g_t\) the ``factors`` to
    test and \(h_t\) the ``controls``, possibly more of them than test assets. A factor helps price
    the assets beyond the controls if its SDF loading \(\lambda_g\) is not zero. Mean returns are
    linear in the covariances \(C_g, C_h\) of the returns with the factors:
    \(E r = \iota\gamma_0 + C_g\lambda_g + C_h\lambda_h\). With many controls this regression is
    infeasible or noisy, and choosing the controls by LASSO alone omits some that matter and biases
    \(\hat\lambda_g\). The double selection (Belloni, Chernozhukov and Hansen 2014):

    1. a LASSO of the mean returns on \(C_h\) selects the controls that explain mean returns;
    2. for each tested factor, a LASSO of its covariances \(C_g\) on \(C_h\) selects the controls
       whose exposures are correlated with the factor's, which would bias \(\hat\lambda_g\) if left out;
    3. an OLS regression of the mean returns on \(C_g\) and the union of both selections gives
       \(\hat\lambda_g\), with a normal t-test (Theorem 2 and, by default, the noise described
       below, Newey-West with ``lags``). The terms of
       the variance are centred at their mean, as in the proof of Theorem 1; without that, as Theorem 2
       is printed, each lag adds \(\hat\lambda_g\hat\lambda_g'\) and the standard error is too large
       for a priced factor.

    Each LASSO has an unpenalised intercept, standardised regressors and the paper's penalty weights,
    \(1 / \sqrt{\sum_i \hat\beta_{ij}^2}\) for control \(j\), with the sum over the test assets of its
    squared univariate betas, scaled to average 1 (so give the controls in the same units: one in percent
    beside others in decimals is penalised 100 times more). The paper's equations do not standardise, and the
    authors' code uses weights inversely proportional to the mean squared beta, so both can select other
    controls than this function. The penalties are chosen by ``folds``-fold cross-validation with folds of
    periods drawn at random (the LASSO is fitted to the training periods' mean returns and covariances and
    scored on the held-out periods'), averaged in logs over ``repeats`` random splits, as the paper averages
    over 200. ``penalty`` gives the three penalties (first selection, second selection, and the time-series
    selection of equation 10 for the standard errors) instead, on the scale of
    \(\tfrac{1}{2n}\lVert y - Xb\rVert^2 + \alpha\sum_j w_j|b_j|\) with standardised \(X\).

    In the validation design with T = 480 the t-test rejected a true loading 2% to 4% of the time at the
    5% level, with 50 controls and 200 assets and with 100 of each. The paper's version did so 14% of the
    time with 100 of each, where its standard error was about a quarter too small.

    Theorem 2 lets the number of test assets grow and leaves out the noise of their own returns in the
    mean returns. By default the standard error adds it. With 25 assets, 5 controls, factors of 4% and
    residuals of 2% a month the test then rejected a true loading of zero 4% to 5% of the time where the
    paper's version (``small_sample=False``) did so 7% to 20%, and called a factor of pure noise
    significant 2% of the time instead of 70%. With 200 assets the two differ little, except for such noise.
    Check first, with ``beta_test``, that the assets move with the factor: otherwise a result that is not
    significant says nothing.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> controls = 0.005 + 0.04 * rng.standard_normal((240, 12))
    >>> new = 0.005 + 0.04 * rng.standard_normal((240, 1))
    >>> factors = np.hstack([new, controls])
    >>> portfolios = factors @ rng.uniform(0, 1, (13, 50)) + 0.02 * rng.standard_normal((240, 50))
    >>> print(apt.feng_giglio_xiu(portfolios, new, controls, rng=0))
    Feng-Giglio-Xiu double-selection SDF loadings, T = 240, 12 candidate controls
                  estimate   std_error   tstat    pvalue
    factor_0        0.7698       1.817    0.42     0.672
    Controls selected (5): control_0, control_1, control_4, control_7, control_10
    Single-selection estimates: factor_0 = -0.02887
    ```
    """
    if penalty is None:
        check_integer(folds, "folds", 2, 100)
        check_integer(repeats, "repeats", 1, 1000)
    else:
        if (
            not isinstance(penalty, tuple)
            or len(penalty) != 3
            or not all(
                isinstance(a, int | float | np.number)
                and not isinstance(a, bool)
                and np.isfinite(a)
                and a > 0
                for a in penalty
            )
        ):
            raise ValueError(f"penalty must be a tuple of three positive numbers; got {penalty!r}")
    check_lags(lags)
    _, _ = same_periods(factors, test_assets, "factors", "test_assets")
    g0, h0 = same_periods(factors, controls, "factors", "controls")
    check_same_index(controls, test_assets, "controls", "test_assets")
    d = g0.shape[1]
    both, r = paired(np.column_stack([g0, h0]), test_assets, "factors and controls", "test_assets", dropna)
    t, n = r.shape
    g, h = both[:, :d], both[:, d:]
    names = column_names(factors, d, "factor")
    control_names = column_names(controls, h.shape[1], "control")
    check_unique(control_names, "controls")
    check_regressors(g, "factors", factors)
    flat = h.std(axis=0) <= 1e-12 * np.abs(h).max(axis=0)
    if flat.any():
        raise ValueError(f"controls column {control_names[int(np.argmax(flat))]} is constant")
    if penalty is None and t < 2 * folds:
        raise ValueError(f"cross-validation with {folds} folds needs at least {2 * folds} periods; got T={t}")
    for j, name in enumerate(names):  # a tested factor that is also a control has nothing left to test
        both_ways = np.flatnonzero(np.abs(np.corrcoef(g[:, j], h, rowvar=False)[0, 1:]) > 1 - 1e-12)
        if both_ways.size:
            raise ValueError(
                f"factor {name!r} is also among the controls (collinear with "
                f"{control_names[both_ways[0]]!r}); drop it there"
            )
    if n < 4 + d:
        raise ValueError(f"feng_giglio_xiu needs at least {4 + d} test assets; got N={n}")
    gen = np.random.default_rng(rng)

    def cov(a: Array, rows: np.ndarray) -> Array:
        w = np.zeros(a.shape)  # its rows sum to zero, so r need not be centred, nor its rows copied
        w[rows] = a[rows] - a[rows].mean(axis=0)
        out: Array = r.T @ w / len(rows)
        return out

    betas = cov(h, np.arange(t)) / h.var(axis=0)
    weights = 1.0 / np.linalg.norm(betas, axis=0)
    weights /= weights.mean()
    hc, gc = h - h.mean(axis=0), g - g.mean(axis=0)

    def means(rows: np.ndarray) -> tuple[Array, Array]:  # equation (7)
        return cov(h, rows), r[rows].mean(axis=0)

    def tracks(rows: np.ndarray, j: int) -> tuple[Array, Array]:  # equation (8)
        return cov(h, rows), cov(g[:, j : j + 1], rows)[:, 0]

    def projects(rows: np.ndarray, j: int) -> tuple[Array, Array]:  # equation (10)
        return hc[rows], gc[rows, j]

    # With few periods beside the controls a training covariance matrix is nearly rank deficient, and
    # rounding decides the path: those keep to the rows, whose arithmetic the published results have.
    fast = t >= 20 * h.shape[1]
    designs: list[tuple[Any, Any]] = [
        (means, partial(covariance_folds, r, hc, None)),
        *((partial(tracks, j=j), partial(covariance_folds, r, hc, gc[:, j])) for j in range(d)),
    ]
    series = [(partial(projects, j=j), partial(series_folds, hc, gc[:, j])) for j in range(d)]
    ones = np.ones(h.shape[1])

    def chosen(design: Any, shortcut: Any, w: Array, which: int) -> tuple[list[int], np.ndarray]:
        """The controls a LASSO selects, and the selections at each split's penalty."""
        x, y = design(np.arange(t))
        fit = Lasso.fit(x, y, w)
        if penalty is not None:
            alphas = np.array([penalty[which]])
            pick = alphas
        else:
            mean, each = cross_validated_lasso(design, t, w, folds, repeats, gen, shortcut if fast else None)
            alphas, pick = np.array([mean]), each
            used.append(mean)
        up = 1 + 1e-10  # at the penalty where a control enters, rounding error would decide whether it is in
        nonzero = np.abs(fit.beta(pick * up)) > 0
        return [int(j) for j in np.flatnonzero(np.abs(fit.beta(alphas * up)[0]) > 0)], nonzero

    used: list[float] = []
    first, freq = chosen(*designs[0], weights, 0)
    second: list[int] = []
    for tracked in designs[1:]:
        sel, more = chosen(*tracked, weights, 1)
        second += sel
        freq = freq | more
    variance: list[int] = []
    for projected in series:
        variance += chosen(*projected, ones, 2)[0]
    selected = sorted(set(first) | set(second))
    mean_r = r.mean(axis=0)
    cg, ch = cov(g, np.arange(t)), cov(h, np.arange(t))

    def ols(columns: list[int]) -> Array:
        x = np.column_stack([np.ones(n), cg, ch[:, columns]])
        if x.shape[1] >= n or np.linalg.matrix_rank(x) < x.shape[1]:
            raise ValueError(
                f"the post-selection regression has {x.shape[1]} coefficients for {n} test assets, or "
                "covariances that are collinear or, with data in very small units, nearly zero; use more "
                "test assets or larger penalties, and returns in decimals or percent"
            )
        out: Array = np.linalg.lstsq(x, mean_r, rcond=None)[0]
        return out

    coef = ols(selected)
    single = ols(sorted(first))[1 : 1 + d]
    lam = coef[1:]
    v = np.column_stack([gc, hc[:, selected]])
    keep = sorted(set(variance))
    z = gc - hc[:, keep] @ np.linalg.lstsq(hc[:, keep], gc, rcond=None)[0]
    sz = z.T @ z / t
    u = (1.0 - v @ lam)[:, None] * np.linalg.solve(sz, z.T).T
    check_lags_below(lags, t)
    parts = [u]
    if small_sample:  # the assets' own noise in the mean returns, carried to the loadings by the OLS weights
        x = np.column_stack([np.ones(n), cg, ch[:, selected]])
        z1 = np.column_stack([np.ones(t), v])
        noise = r - z1 @ np.linalg.lstsq(z1, r, rcond=None)[0]
        parts.append((noise * (1.0 - v @ lam)[:, None]) @ np.linalg.pinv(x).T[:, 1 : 1 + d])
    parts = [part - part.mean(axis=0) for part in parts]
    if lags == "auto":  # one lag for both parts
        lags = max(map(nw_bandwidth, parts))
    cov_g = np.sum([long_run(part, lags) for part in parts], axis=0) / t
    penalties = penalty
    if penalties is None:  # one penalty per LASSO; those of the tested factors averaged in logs
        logs = np.log(used)
        penalties = (used[0], float(np.exp(logs[1 : 1 + d].mean())), float(np.exp(logs[1 + d :].mean())))
    frequency = {control_names[j]: float(freq[:, j].mean()) for j in range(h.shape[1])}
    return FengGiglioXiuResult(
        coef[1 : 1 + d],
        {"robust": cov_g},
        names,
        [control_names[j] for j in selected],
        [control_names[j] for j in first],
        [control_names[j] for j in sorted(set(second))],
        single,
        penalties,
        frequency,
        control_names,
        None if penalty is not None else int(folds),
        None if penalty is not None else int(repeats),
    )
