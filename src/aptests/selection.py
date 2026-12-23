"""Factor selection with many candidate factors: Harvey and Liu (2021); Feng, Giglio and Xiu (2020)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar, Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from . import _bootstrap
from ._common import (
    Array,
    Estimates,
    Lags,
    Result,
    _columns,
    _repeated_periods,
    check_lags,
    check_lags_below,
    check_level,
    check_regressors,
    check_returns,
    check_size,
    check_unique,
    check_values,
    column_names,
    numbered,
    paired,
    pandas_module,
    refuse_level,
    same_periods,
    with_sample,
)
from .supervised import _integer
from .two_pass import _long_run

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


def _intercepts(
    y: Array, present: Array, base: Array, cand: Array, ok: np.ndarray, shift: Array | None = None
) -> tuple[Array, Array, Array, np.ndarray]:
    """Each asset's intercept and its standard error in the baseline model ``[1, base]``, its
    intercepts in each augmented model ``[1, base, cand_j - shift_ij]``, and the assets that enter
    the statistic: those in ``ok`` with a positive standard error. ``y`` holds 0 where ``present``
    is 0. Shifting a regressor by a constant moves only the intercept, by the slope times the shift."""
    t, k = base.shape[0], base.shape[1] + 1
    x = np.hstack([np.ones((t, 1)), base])
    n = y.shape[1]
    counts = present.sum(axis=0)
    xx = (present.T @ (x[:, :, None] * x[:, None, :]).reshape(t, -1)).reshape(n, k, k)
    xy = y.T @ x
    ok = ok.copy()
    xx[~ok] = np.eye(k)  # placeholders, left out of the statistic
    coef = np.linalg.solve(xx, xy[:, :, None])[:, :, 0]
    resid = np.maximum((y**2).sum(axis=0) - (coef * xy).sum(axis=1), 0.0)
    inv00 = np.linalg.solve(xx, np.broadcast_to(np.eye(k)[:, :1], (n, k, 1)))[:, 0, 0]
    se = np.sqrt(resid / np.maximum(counts - k, 1) * inv00)
    j = cand.shape[1]
    xc = (present.T @ (x[:, :, None] * cand[:, None, :]).reshape(t, -1)).reshape(n, k, j)
    big = np.empty((n, j, k + 1, k + 1))
    big[:, :, :k, :k] = xx[:, None]
    big[:, :, :k, k] = xc.transpose(0, 2, 1)
    big[:, :, k, :k] = xc.transpose(0, 2, 1)
    big[:, :, k, k] = present.T @ cand**2
    rhs = np.empty((n, j, k + 1))
    rhs[:, :, :k] = xy[:, None, :]
    rhs[:, :, k] = y.T @ cand
    big[~ok] = np.eye(k + 1)
    coefs = np.linalg.solve(big, rhs[..., None])[..., 0]
    plus = coefs[:, :, 0] if shift is None else coefs[:, :, 0] + coefs[:, :, k] * shift
    ok &= resid > 1e-12 * (y**2).sum(axis=0)  # not constant or spanned: its fit is exact up to rounding
    return coef[:, 0], se, plus, ok


def _null_shift(present: Array, base: Array, cand: Array) -> Array:
    """The intercept of each candidate's regression on ``[1, base]`` over each asset's periods with a
    return (assets x candidates). Subtracting it gives the pseudo-factor of Harvey and Liu (2021),
    which leaves every asset's intercept unchanged in the sample; with missing returns it is
    computed asset by asset, so that this holds for each asset over its own periods."""
    t, k = base.shape[0], base.shape[1] + 1
    x = np.hstack([np.ones((t, 1)), base])
    n, j = present.shape[1], cand.shape[1]
    xx = (present.T @ (x[:, :, None] * x[:, None, :]).reshape(t, -1)).reshape(n, k, k)
    xc = (present.T @ (x[:, :, None] * cand[:, None, :]).reshape(t, -1)).reshape(n, k, j)
    few = present.sum(axis=0) < k + 1
    xx[few] = np.eye(k)  # assets too short ever to enter the statistic
    out: Array = np.linalg.solve(xx, xc)[:, 0, :]
    return out


def _statistics(a: Array, s: Array, plus: Array, ok: np.ndarray, weights: Array | None, method: str) -> Array:
    """The scaled-intercept statistic SI of each candidate (one per column of ``plus``)."""
    base, aug = np.abs(a[ok]) / s[ok], np.abs(plus[ok]) / s[ok, None]
    if method == "median":
        mid = np.median(base)
        out: Array = (np.median(aug, axis=0) - mid) / mid
        return out
    w = np.ones(int(ok.sum())) if weights is None else weights[ok]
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
    regression on the selected factors (with no factor selected yet, the candidate demeaned), so that
    they explain its mean. The pseudo-factor leaves every intercept unchanged in the sample.
    Resampling the periods (with ``bootstrap`` draws, in blocks of ``lags + 1`` periods) gives each
    candidate's null distribution, and the minimum over the candidates in each draw gives the
    multiple-testing adjusted p-value of the best one (White 2000). The best candidate is selected
    when that p-value is at most \(1 - \text{confidence\_level}\), and the search repeats with it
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
    """
    check_level(confidence_level)
    _bootstrap.check_draws(bootstrap)
    if bootstrap == 0:
        raise ValueError("harvey_liu is a bootstrap test and needs at least 99 draws; 999 is a common choice")
    if method not in ("mean", "median"):
        raise ValueError(f"method must be 'mean' or 'median', got {method!r}")
    if method == "median" and market_values is not None:
        raise ValueError("market_values apply to method='mean' (Harvey and Liu's value-weighted statistic)")
    check_lags(lags)
    if isinstance(lags, str):
        raise ValueError(
            f"harvey_liu resamples blocks of lags + 1 periods, so lags must be an integer; got {lags!r}"
        )
    if unbalanced:
        f, r, rows = _unbalanced_panels(test_assets, factors, dropna)
    else:
        f, r = paired(factors, test_assets, "factors", "test_assets", dropna)
        rows = None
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
    draws = _bootstrap.block_indices(t, bootstrap, lags, np.random.default_rng(rng), most + 4)

    def stats(ix: np.ndarray | None, model: list[int], cand: Array, shift: Array | None = None) -> Array:
        rows_ = slice(None) if ix is None else ix
        distinct = present[np.unique(ix)] if ix is not None else present
        enough = distinct.sum(axis=0) >= len(model) + 6
        a, s, plus, ok = _intercepts(y[rows_], present[rows_], f[rows_][:, model], cand[rows_], enough, shift)
        if ok.sum() < 2:
            raise ValueError(
                "too few test assets have enough periods with a return for the scaled intercepts"
            )
        weight = None if w is None else w[rows_].sum(axis=0)
        return _statistics(a, s, plus, ok, weight, method)

    model, steps, singles, pvalues, selected = list(base), [], [], [], []
    threshold = round(1.0 - confidence_level, 12)  # 1 - 0.9 is below 0.1
    while candidates:
        cand = f[:, candidates]
        real = stats(None, model, cand)
        null = _null_shift(present, f[:, model], cand)
        boot = _bootstrap.resample(draws, partial(stats, model=list(model), cand=cand, shift=null))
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


def _unbalanced_panels(
    test_assets: ArrayLike, factors: ArrayLike, dropna: bool
) -> tuple[Array, Array, Array]:
    """Factors without missing values and test assets that may have them, as in ``fama_macbeth``."""
    _, r = same_periods(factors, test_assets, "factors", "test_assets")
    f, rows = paired(factors, np.arange(len(r)), "factors", "test_assets", dropna, values=False)
    keep = rows[:, 0].astype(int)
    r = r[keep]
    check_size(f, "factors", factors)
    check_values(f, "factors", factors)
    check_size(r, "test_assets", test_assets)
    check_values(r, "test_assets", test_assets)
    _repeated_periods(f, r, "factors", "test_assets")
    empty = ~np.isfinite(r).any(axis=0)
    if empty.any():
        bad = _columns(test_assets, r.shape[1], np.flatnonzero(empty))
        raise ValueError(f"test_assets column {bad[0]} has no return in any period")
    return f, r, keep


def _varies(f: Array, present: Array, names: list[str], test_assets: ArrayLike) -> None:
    """Raise if a factor is constant, or the factors are collinear, over the periods of a test asset long
    enough to enter the statistic: the asset's intercept beside them is not identified."""
    enough = present.sum(axis=0) >= 6
    for j, name in enumerate(names):
        x = np.where(present > 0, f[:, j : j + 1], np.nan)[:, enough]
        flat = np.nanmax(x, axis=0) - np.nanmin(x, axis=0) <= 1e-12 * np.abs(f[:, j]).max()
        for c in _columns(test_assets, present.shape[1], np.flatnonzero(enough)[flat]):
            raise ValueError(
                f"factor {name!r} is constant over the periods of test_assets column {c}, so that asset "
                "cannot tell it from the intercept; leave out the asset or the factor"
            )

    for i in np.flatnonzero(enough & (present.sum(axis=0) < len(present))):
        own = f[present[:, i] > 0]
        own = (own - own.mean(axis=0)) / own.std(axis=0)
        if np.linalg.matrix_rank(own) < min(own.shape[1], len(own) - 1):
            label = _columns(test_assets, present.shape[1], [int(i)])[0]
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
    if given != labels and sorted(given) == sorted(labels):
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


# ---- Feng, Giglio and Xiu (2020) -------------------------------------------------------------


def _lars_path(x: Array, y: Array) -> tuple[Array, Array]:
    r"""The knots of the LASSO path of \(\min_b \tfrac{1}{2n}\lVert y - xb\rVert^2 + \alpha\lVert b\rVert_1\)
    for centred ``x`` and ``y`` (LARS with the LASSO modification, Efron, Hastie, Johnstone and
    Tibshirani 2004): the penalties, decreasing, and the coefficients at each (knots x p). Between
    knots the coefficients are linear in the penalty."""
    n, p = x.shape
    beta = np.zeros(p)
    corr = x.T @ y
    top = float(np.max(np.abs(corr), initial=0.0))
    alphas, coefs = [top / n], [beta.copy()]
    if top <= 0.0:
        return np.array(alphas), np.array(coefs)
    tiny = 1e-12 * top
    active: list[int] = []
    inv = np.zeros((0, 0))  # inverse Gram of the active columns
    excluded: set[int] = set()  # combinations of the active columns, which cannot enter
    dropped = -1
    norms = np.sqrt((x * x).sum(axis=0))

    def copy_of_dropped(j: int) -> bool:  # it would enter in the place of the column that just left
        return dropped >= 0 and abs(x[:, j] @ x[:, dropped]) >= (1 - 1e-12) * norms[j] * norms[dropped]

    def add(j: int) -> bool:  # the inverse Gram with column j, by the partitioned inverse
        nonlocal inv
        b = x[:, active].T @ x[:, j]
        ib = inv @ b
        schur = x[:, j] @ x[:, j] - b @ ib
        if schur <= 1e-12 * (x[:, j] @ x[:, j]):
            excluded.add(j)
            return False
        inv = np.block(
            [[inv + np.outer(ib, ib) / schur, -ib[:, None] / schur], [-ib[None, :] / schur, 1 / schur]]
        )
        active.append(j)
        return True

    for _ in range(8 * min(n, p) + 8):
        corr = x.T @ (y - x @ beta)
        c = float(np.max(np.abs(corr[active]))) if active else top
        if c <= tiny or any(abs(corr[j]) > c * (1 + 1e-8) for j in excluded):
            break  # the end, or a column left out as collinear would now enter: the path is not exact
        for j in np.flatnonzero(
            np.abs(corr) >= c * (1 - 1e-10)
        ):  # columns tied with the active ones enter together
            free = j not in active and j not in excluded and j != dropped and not copy_of_dropped(int(j))
            if free and len(active) < min(n - 1, p):
                add(int(j))
        signs = np.sign(corr[active])
        g1 = signs * (inv @ signs)
        if not np.all(np.isfinite(g1)) or g1.sum() <= 0:
            break
        aa = 1.0 / np.sqrt(g1.sum())
        w = aa * g1
        a = x.T @ (x[:, active] @ (w * signs))
        gamma, enter, drop = c / aa, -1, -1
        inactive = np.setdiff1d(np.arange(p), active + sorted(excluded))
        if inactive.size and len(active) < min(n - 1, p):
            # The column that just left is still tied, up to rounding: that is no reason to enter again.
            left = np.array([j == dropped or copy_of_dropped(int(j)) for j in inactive])
            for num, den in ((c - corr[inactive], aa - a[inactive]), (c + corr[inactive], aa + a[inactive])):
                with np.errstate(divide="ignore", invalid="ignore"):
                    g = np.where(np.abs(den) > 1e-15, num / den, np.inf)
                g[(g <= tiny / top) | (left & (num <= 1e-6 * c))] = np.inf
                k = int(np.argmin(g))
                if g[k] < gamma:
                    gamma, enter = float(g[k]), int(inactive[k])
        d = w * signs
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(d != 0, -beta[active] / d, np.inf)
        z[z <= 1e-15] = np.inf
        k = int(np.argmin(z))
        if z[k] < gamma:
            gamma, drop, enter = float(z[k]), k, -1
        beta[active] += gamma * d
        dropped = -1
        if drop >= 0:
            dropped = active.pop(drop)
            beta[dropped] = 0.0
            xa = x[:, active]  # recomputed, not downdated: drops are rare and downdates lose accuracy
            inv = np.linalg.inv(xa.T @ xa)
            excluded.clear()  # with a column gone, they may enter again
        elif enter >= 0 and not add(enter):
            break  # the new column is a combination of the active ones
        alphas.append(max(c - gamma * aa, 0.0) / n)
        coefs.append(beta.copy())
        if drop < 0 and enter < 0:  # the least-squares fit on the active set
            break
    return np.array(alphas), np.array(coefs)


def _lasso_at(alphas: Array, coefs: Array, grid: Array) -> Array:
    """The LASSO coefficients at each penalty in ``grid`` (len(grid) x p), by linear interpolation
    between the knots of the path."""
    if alphas.min() > 1e-9 * alphas.max() and grid.min() < alphas.min() * (1 - 1e-9):  # it ends at zero
        raise ValueError(
            "some controls are exact combinations of others, so the LASSO is not defined at small penalties: "
            "leave one of them out"
        )
    order = np.argsort(alphas, kind="stable")
    xs, ys = alphas[order], coefs[order]
    out = np.empty((len(grid), coefs.shape[1]))
    for j in range(coefs.shape[1]):
        out[:, j] = np.interp(grid, xs, ys[:, j])
    return out


class _Lasso(NamedTuple):
    """A LASSO fitted to (x, y) with an unpenalised intercept and standardised columns of x, the
    penalty of column j multiplied by ``weights[j]``, as glmnet's ``penalty.factor`` does."""

    alphas: Array
    coefs: Array  # on the standardised and weighted scale
    scale: Array  # coefficient on x_j = coef_j / scale_j
    x_mean: Array
    y_mean: float

    def lowest(self) -> float:
        """The smallest penalty the path reaches, 0 when it ends at least squares."""
        least = float(self.alphas.min())
        return least * (1 - 1e-9) if least > 1e-9 * self.alphas.max() else 0.0

    @classmethod
    def fit(cls, x: Array, y: Array, weights: Array) -> _Lasso:
        sd = x.std(axis=0)
        sd[sd == 0] = 1.0
        scale = sd * weights
        xm, ym = x.mean(axis=0), float(y.mean())
        alphas, coefs = _lars_path((x - xm) / scale, y - ym)
        return cls(alphas, coefs, scale, xm, ym)

    def beta(self, grid: Array) -> Array:
        """Coefficients on the original x at each penalty (len(grid) x p)."""
        out: Array = _lasso_at(self.alphas, self.coefs, grid) / self.scale
        return out

    def predict(self, x: Array, grid: Array) -> Array:
        """Predictions for the rows of x at each penalty (len(grid) x rows)."""
        b = self.beta(grid)
        out: Array = self.y_mean + (x - self.x_mean) @ b.T
        return out.T


_GRID = np.logspace(0, -3, 100)  # penalties tried, as shares of the smallest that selects nothing


def _cross_validated(
    design: Any, t: int, weights: Array, folds: int, repeats: int, rng: np.random.Generator
) -> tuple[float, Array]:
    """The penalty chosen by ``folds``-fold cross-validation over the periods, averaged in logs
    over ``repeats`` random splits as in Feng, Giglio and Xiu (2020), and each split's choice.
    ``design(rows)`` gives the regressors and the target estimated from those periods."""
    x, y = design(np.arange(t))
    full = _Lasso.fit(x, y, weights)
    grid = full.alphas[0] * _GRID
    best = np.empty(repeats)
    for i in range(repeats):
        groups = np.array_split(rng.permutation(t), folds)
        err = np.zeros(len(grid))
        for test in groups:
            train = np.setdiff1d(np.arange(t), test)
            xa, ya = design(train)
            xb, yb = design(test)
            fold = _Lasso.fit(xa, ya, weights)
            on = grid >= fold.lowest()  # with collinear controls the path stops short of small penalties
            if on.any():
                err[on] += ((fold.predict(xb, grid[on]) - yb) ** 2).mean(axis=1)
            err[~on] = np.inf
        # the largest of equally good penalties, such as those that keep no control, equal up to rounding
        best[i] = grid[int(np.argmax(err <= err.min() * (1 + 1e-10)))]
    return float(np.exp(np.log(best).mean())), best


@dataclass(frozen=True, eq=False)
class FengGiglioXiuResult(Estimates):
    r"""SDF loadings of the tested factors, controlling for a selected subset of many factors.

    ``params`` are \(\lambda_g\), the SDF loadings of the tested factors (labelled by ``names``), from
    the cross-sectional regression of mean returns on the covariances of the returns with the tested
    factors and with the selected controls (Feng, Giglio and Xiu 2020, equation 9). ``cov["robust"]``
    is their covariance (Theorem 2, with ``lags`` Newey-West lags). ``selected`` are the controls
    used: the union of ``selected_first`` (the controls that explain mean returns, equation 7) and
    ``selected_second`` (those whose covariances track the tested factors', equation 8).
    ``params_single`` are the single-selection estimates, with ``selected_first`` alone, whose
    inference the paper shows is biased. ``penalties`` are the LASSO penalties of the first, second
    and variance (equation 10) selections, and ``selection_frequency`` how often each control was
    selected (in either step) at the penalties chosen by each random split of the cross-validation:
    how stable the selection is.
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
       \(\hat\lambda_g\), with a normal t-test (Theorem 2, Newey-West with ``lags``).

    Each LASSO has an unpenalised intercept, standardised regressors and the paper's penalty
    weights, inversely proportional to the size of each control's univariate betas (so give the controls
    in the same units: one in percent beside others in decimals is penalised 100 times more). The penalties
    are chosen by ``folds``-fold cross-validation with folds of periods drawn at random (the LASSO
    is fitted to the training periods' mean returns and covariances and scored on the held-out
    periods'), averaged in logs over ``repeats`` random splits, as the paper averages over 200.
    ``penalty`` gives the three penalties (first selection, second selection, and the time-series
    selection of equation 10 for the standard errors) instead, on the scale of
    \(\tfrac{1}{2n}\lVert y - Xb\rVert^2 + \alpha\sum_j w_j|b_j|\) with standardised \(X\).

    The t-test needs many fewer controls than test assets. In the validation design with T = 480 it
    rejected a true loading 5% to 6% of the time at the 5% level with 50 controls and 200 assets, but
    13% with 100 controls and 100 assets, where its standard error was about a quarter too small.

    It also needs many test assets, or betas that differ a lot: Theorem 2 lets their number grow, and the
    standard error leaves out the noise of the assets' own returns in the mean returns. With 5 controls,
    factors of 4% and residuals of 2% a month, it rejected a true loading of zero 7% of the time with 25
    assets whose betas have a standard deviation of 0.3 across assets, 20% with one of 0.1, and 5% with
    200 assets in both cases.
    """
    if penalty is None:
        _integer(folds, "folds", 2, 100)
        _integer(repeats, "repeats", 1, 1000)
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
    d = g0.shape[1] if g0.ndim == 2 else 1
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
        rr = r[rows] - r[rows].mean(axis=0)
        out: Array = rr.T @ (a[rows] - a[rows].mean(axis=0)) / len(rows)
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

    designs: list[Any] = [means, *(partial(tracks, j=j) for j in range(d))]
    series: list[Any] = [partial(projects, j=j) for j in range(d)]
    ones = np.ones(h.shape[1])

    def chosen(design: Any, w: Array, which: int) -> tuple[list[int], np.ndarray]:
        """The controls a LASSO selects, and the selections at each split's penalty."""
        x, y = design(np.arange(t))
        fit = _Lasso.fit(x, y, w)
        if penalty is not None:
            alphas = np.array([penalty[which]])
            pick = alphas
        else:
            mean, each = _cross_validated(design, t, w, folds, repeats, gen)
            alphas, pick = np.array([mean]), each
            used.append(mean)
        up = 1 + 1e-10  # at the penalty where a control enters, rounding error would decide whether it is in
        nonzero = np.abs(fit.beta(pick * up)) > 0
        return [int(j) for j in np.flatnonzero(np.abs(fit.beta(alphas * up)[0]) > 0)], nonzero

    used: list[float] = []
    first, freq = chosen(designs[0], weights, 0)
    second: list[int] = []
    for design in designs[1:]:
        sel, more = chosen(design, weights, 1)
        second += sel
        freq = freq | more
    variance: list[int] = []
    for design in series:
        variance += chosen(design, ones, 2)[0]
    selected = sorted(set(first) | set(second))
    mean_r = r.mean(axis=0)
    cg, ch = cov(g, np.arange(t)), cov(h, np.arange(t))

    def ols(columns: list[int]) -> Array:
        x = np.column_stack([np.ones(n), cg, ch[:, columns]])
        if x.shape[1] >= n or np.linalg.matrix_rank(x) < x.shape[1]:
            raise ValueError(
                f"the post-selection regression has {x.shape[1]} coefficients for {n} test assets, or "
                "collinear covariances; use more test assets or larger penalties"
            )
        out: Array = np.linalg.lstsq(x, mean_r, rcond=None)[0]
        return out

    coef = ols(selected)
    single = ols(sorted(first))[1 : 1 + d]
    lam = coef[1:]
    v = np.column_stack([gc, hc[:, selected]])
    keep = sorted(set(variance))
    z = gc - hc[:, keep] @ np.linalg.lstsq(hc[:, keep], gc, rcond=None)[0] if keep else gc
    sz = z.T @ z / t
    u = (1.0 - v @ lam)[:, None] * np.linalg.solve(sz, z.T).T
    check_lags_below(lags, t)
    cov_g = _long_run(u, lags) / t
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
    )
