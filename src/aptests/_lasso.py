"""The LASSO path by least-angle regression, and its cross-validation."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np
from scipy import optimize

from ._base import Array

# ---- Feng, Giglio and Xiu (2020) -------------------------------------------------------------


def lars_path(x: Array, y: Array) -> tuple[Array, Array]:
    r"""The knots of the LASSO path of \(\min_b \tfrac{1}{2n}\lVert y - xb\rVert^2 + \alpha\lVert b\rVert_1\)
    for centred ``x`` and ``y`` (LARS with the LASSO modification, Efron, Hastie, Johnstone and
    Tibshirani 2004): the penalties, decreasing, and the coefficients at each (knots x p). Between
    knots the coefficients are linear in the penalty."""
    n, p = x.shape
    beta = np.zeros(p)
    corr = x.T @ y
    top = float(np.max(np.abs(corr), initial=0.0))
    alphas, coefs = [top / n], [beta.copy()]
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
        m = len(active)
        new = np.empty((m + 1, m + 1))
        new[:m, :m] = inv + np.outer(ib, ib) / schur
        new[:m, m] = new[m, :m] = -ib / schur
        new[m, m] = 1 / schur
        inv = new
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
        aside: list[int] = []
        new = [i for i, j in enumerate(active) if beta[j] == 0]
        if len(new) > 1 and np.isfinite(g1).all() and (g1[new] <= 0).any():
            # Of columns that tie, those that would move against their sign stay out: the optimality
            # conditions of the direction, a non-negative least-squares problem in the new columns.
            own = np.linalg.inv(inv[np.ix_(new, new)] * np.outer(signs[new], signs[new]))
            root = np.linalg.cholesky(own).T
            step, _ = optimize.nnls(root, root @ g1[new])
            aside = [active[i] for i, s in zip(new, step, strict=True) if s <= 1e-12 * step.max()]
            active = [j for j in active if j not in aside]
            xa = x[:, active]
            inv = np.linalg.inv(xa.T @ xa)
            excluded.clear()
            signs = np.sign(corr[active])
            g1 = signs * (inv @ signs)
        if not np.all(np.isfinite(g1)) or g1.sum() <= 0:
            break
        aa = 1.0 / np.sqrt(g1.sum())
        w = aa * g1
        a = x.T @ (x[:, active] @ (w * signs))
        gamma, enter, drop = c / aa, -1, -1
        free_cols = np.ones(p, dtype=bool)
        free_cols[active + list(excluded)] = False
        inactive = np.flatnonzero(free_cols)
        if inactive.size and len(active) < min(n - 1, p):
            # The column that just left is still tied, up to rounding: that is no reason to enter again.
            left = np.isin(inactive, aside)
            if dropped >= 0:
                left |= np.array([j == dropped or copy_of_dropped(int(j)) for j in inactive])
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


def lasso_at(alphas: Array, coefs: Array, grid: Array) -> Array:
    """The LASSO coefficients at each penalty in ``grid`` (len(grid) x p), by linear interpolation
    between the knots of the path."""
    if alphas.min() > 1e-9 * alphas.max() and grid.min() < alphas.min() * (1 - 1e-9):  # it ends at zero
        raise ValueError(
            "the LASSO is not defined at a penalty this small: some controls are combinations of others, "
            "or as many are selected as there are test assets; use a larger penalty or fewer controls"
        )
    order = np.argsort(alphas, kind="stable")
    xs, ys = alphas[order], coefs[order]
    out = np.empty((len(grid), coefs.shape[1]))
    for j in range(coefs.shape[1]):
        out[:, j] = np.interp(grid, xs, ys[:, j])
    return out


class Lasso(NamedTuple):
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
    def fit(cls, x: Array, y: Array, weights: Array) -> Lasso:
        xm, ym = x.mean(axis=0), float(y.mean())
        return cls.centred(x - xm, y - ym, xm, ym, weights)

    @classmethod
    def centred(cls, x: Array, y: Array, x_mean: Array, y_mean: float, weights: Array) -> Lasso:
        """``fit`` for regressors and a target whose means are taken off."""
        sd = np.sqrt((x * x).mean(axis=0))
        sd[sd == 0] = 1.0
        scale = sd * weights
        alphas, coefs = lars_path(x / scale, y)
        return cls(alphas, coefs, scale, x_mean, y_mean)

    def beta(self, grid: Array) -> Array:
        """Coefficients on the original x at each penalty (len(grid) x p)."""
        out: Array = lasso_at(self.alphas, self.coefs, grid) / self.scale
        return out

    def predict(self, x: Array, grid: Array) -> Array:
        """Predictions for the rows of x at each penalty (len(grid) x rows)."""
        b = self.beta(grid)
        out: Array = self.y_mean + (x - self.x_mean) @ b.T
        return out.T


_GRID = np.logspace(0, -3, 100)  # penalties tried, as shares of the smallest that selects nothing


# For each group of periods held out: the LASSO of the others, and its mean squared error on the group at
# every penalty.
Fold = tuple[Lasso, Callable[[Array], Array]]


def _fold(train: tuple[Array, Array], test: tuple[Array, Array], weights: Array) -> Fold:
    fit = Lasso.fit(*train, weights)
    return fit, lambda grid: ((fit.predict(test[0], grid) - test[1]) ** 2).mean(axis=1)


def covariance_folds(
    r: Array, x: Array, y: Array | None, groups: list[np.ndarray], weights: Array
) -> Iterator[Fold]:
    """Folds of the LASSO of ``cov(r, y)``, or of the mean of ``r`` for ``y = None``, on ``cov(r, x)``, both
    over the periods of the fold (assets are the observations). The sums of a group are formed once and
    those of the other periods are the totals less them. ``x`` and ``y`` are centred over all periods,
    and ``r`` here, so that this loses no digits."""
    a = x if y is None else np.column_stack([x, y])
    mean = r.mean(axis=0)
    r = r - mean
    parts = [(r[g].T @ a[g], r[g].sum(axis=0), a[g].sum(axis=0), (a[g] ** 2).sum(axis=0)) for g in groups]
    total = [sum(part[i] for part in parts) for i in range(4)]
    t = len(r)

    def design(sums: Sequence[Array], n: int) -> tuple[Array, Array]:
        cross, sum_r, sum_a, squares = sums
        cov = cross / n - np.outer(sum_r, sum_a) / n**2
        # A series that is constant in these periods, such as a dummy for others, leaves the rounding error
        # of the totals, not zero, which the LASSO would scale up.
        cov[:, squares - sum_a**2 / n <= 1e-13 * total[3]] = 0.0
        return (cov, mean + sum_r / n) if y is None else (cov[:, :-1], cov[:, -1])

    for g, part in zip(groups, parts, strict=True):
        rest = [whole - own for whole, own in zip(total, part, strict=True)]
        yield _fold(design(rest, t - len(g)), design(part, len(g)), weights)


def series_folds(x: Array, y: Array, groups: list[np.ndarray], weights: Array) -> Iterator[Fold]:
    """Folds of the LASSO of ``y`` on ``x`` over the periods. The LASSO needs the periods only through inner
    products, which the triangle of a QR decomposition of ``[1, x, y]`` keeps: each group is reduced to
    its triangle once, and the training data are the triangles of the other groups. With the column of
    ones first, a triangle's first row holds the means and the others the centred data."""
    p = x.shape[1]
    data = np.column_stack([np.ones(len(x)), x, y])
    triangles = [np.linalg.qr(data[g], mode="r") for g in groups]
    for i, g in enumerate(groups):
        n = len(x) - len(g)
        train = np.linalg.qr(np.vstack([q for k, q in enumerate(triangles) if k != i]), mode="r")
        means, rest = train[0, 1:] / train[0, 0], train[1:, 1:]
        # A series that is constant in these periods, such as a dummy for others, leaves rounding error.
        rest[:, np.abs(rest).max(axis=0) <= 1e-12 * np.abs(train[:, 1:]).max(axis=0)] = 0.0
        rest = rest * np.sqrt(len(rest) / n)  # so that means over its rows are means over the periods
        fit = Lasso.centred(rest[:, :p], rest[:, p], means[:p], float(means[p]), weights)

        def error(grid: Array, fit: Lasso = fit, test: Array = triangles[i], n: int = len(g)) -> Array:
            b = fit.beta(grid)
            miss = np.outer(test[:, 0], fit.y_mean - b @ fit.x_mean) + test[:, 1:-1] @ b.T - test[:, -1:]
            out: Array = (miss**2).sum(axis=0) / n
            return out

        yield fit, error


def cross_validated_lasso(
    design: Any,
    t: int,
    weights: Array,
    folds: int,
    repeats: int,
    rng: np.random.Generator,
    fast: Callable[[list[np.ndarray], Array], Iterator[Fold]] | None = None,
) -> tuple[float, Array]:
    """The penalty chosen by ``folds``-fold cross-validation over the periods, averaged in logs
    over ``repeats`` random splits as in Feng, Giglio and Xiu (2020), and each split's choice.
    ``design(rows)`` gives the regressors and the target estimated from those periods; ``fast``, if given,
    the same folds (``covariance_folds`` or ``series_folds``) without a pass over the periods for each."""
    x, y = design(np.arange(t))
    full = Lasso.fit(x, y, weights)

    def by_rows(groups: list[np.ndarray], weights: Array) -> Iterator[Fold]:
        for test in groups:
            yield _fold(design(np.setdiff1d(np.arange(t), test)), design(test), weights)

    grid = full.alphas[0] * _GRID
    best = np.empty(repeats)
    for i in range(repeats):
        groups = np.array_split(rng.permutation(t), folds)
        err = np.zeros(len(grid))
        for fold, error in (fast or by_rows)(groups, weights):
            on = grid >= fold.lowest()  # with collinear controls the path stops short of small penalties
            if on.any():
                err[on] += error(grid[on])
            err[~on] = np.inf
        if not np.isfinite(err).any():
            raise ValueError(
                f"with {t} periods cross-validation cannot compare any penalties: the LASSO of the training "
                "periods stops before all of them; use more periods, or give penalty"
            )
        # the largest of equally good penalties, such as those that keep no control, equal up to rounding
        best[i] = grid[int(np.argmax(err <= err.min() * (1 + 1e-10)))]
    return float(np.exp(np.log(best).mean())), best
