"""Looking for problems in the data before any test is run: ``check_data``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ._base import Array, pandas_module
from ._dates import day_label, has_dates
from ._inputs import (
    check_assets,
    check_regressors,
    column_kinds,
    column_labels,
    column_names,
    listed,
    refuse_lazy,
    same_periods,
    typical_size,
)
from ._results import Result
from ._sample import named_risk_free, warns_of_risk_free
from .bayes import bayes_alpha_test, bryzgalova_huang_julliard
from .data import all_by_date, match_dates
from .identification import beta_test, premia_test, rank_test
from .multiple import giglio_liao_xiu
from .sdf import hj_distance, hj_factor_selection, sdf_gmm
from .spanning import (
    alphas,
    fan_liao_yao,
    grs,
    huberman_kandel,
    kempf_memmel,
    pesaran_cd,
    pesaran_yamagata,
    step_down,
)
from .supervised import omitted_factor_check, supervised_pca
from .three_pass import giglio_xiu
from .two_pass import (
    csrt,
    fama_macbeth,
    four_split,
    residual_factor_check,
    rsquared_value_test,
    traded_premia_test,
)

__all__ = ["DataCheckResult", "check_data"]


# What check_data tries: every function that needs only test assets and factors.
_FUNCTIONS: dict[str, Callable[[Any, Any], object]] = {
    "alphas": lambda r, f: alphas(r, f, dropna=True),
    "grs": lambda r, f: grs(r, f, dropna=True),
    "csrt": lambda r, f: csrt(r, f, dropna=True),
    "pesaran_yamagata": lambda r, f: pesaran_yamagata(r, f, dropna=True),
    "fan_liao_yao": lambda r, f: fan_liao_yao(r, f, dropna=True),
    "pesaran_cd": lambda r, f: pesaran_cd(r, f, dropna=True, bootstrap=0),
    "bayes_alpha_test": lambda r, f: bayes_alpha_test(r, f, dropna=True),
    "bryzgalova_huang_julliard": lambda r, f: bryzgalova_huang_julliard(r, f, draws=200, dropna=True, rng=0),
    "step_down": lambda r, f: step_down(r, f, dropna=True),
    "huberman_kandel": lambda r, f: huberman_kandel(r, f, dropna=True),
    "kempf_memmel": lambda r, f: kempf_memmel(r, f, dropna=True),
    "beta_test": lambda r, f: beta_test(r, f, dropna=True),
    "rank_test": lambda r, f: rank_test(r, f, dropna=True, bootstrap=0),
    "premia_test": lambda r, f: premia_test(r, f, np.zeros(f.shape[1]), dropna=True),
    "fama_macbeth": lambda r, f: fama_macbeth(r, f, dropna=True),
    "four_split": lambda r, f: four_split(r, f, dropna=True),
    "rsquared_value_test": lambda r, f: rsquared_value_test(r, f, dropna=True),
    "traded_premia_test": lambda r, f: traded_premia_test(r, f, dropna=True),
    "residual_factor_check": lambda r, f: residual_factor_check(r, f, dropna=True),
    "giglio_liao_xiu": lambda r, f: giglio_liao_xiu(r, f, dropna=True),
    "giglio_xiu": lambda r, f: giglio_xiu(r, f, dropna=True),
    "supervised_pca": lambda r, f: supervised_pca(r, f, dropna=True),
    "omitted_factor_check": lambda r, f: omitted_factor_check(r, f, dropna=True),
    "sdf_gmm": lambda r, f: sdf_gmm(r, f, dropna=True),
    "hj_distance": lambda r, f: hj_distance(r + 1, f, dropna=True, rng=0),
    "hj_factor_selection": lambda r, f: hj_factor_selection(r + 1, f, dropna=True),
}


@dataclass(frozen=True, eq=False)
class DataCheckResult(Result):
    """What ``check_data`` found.

    ``issues`` lists the problems in words and is empty when there are none (``ok`` is then true).
    ``refused`` maps the name of each function that cannot run on these data, with its default
    options, to its reason, such as too few periods for the number of test assets.

    ``nobs`` counts the periods in both panels and ``n_complete`` those without a missing value, the
    ones ``dropna=True`` would keep. ``start`` and ``end`` are the first and last date (``None`` for
    data without dates). The arrays have one entry per column, the test assets and then the factors,
    in the order of ``names``: ``missing`` values, ``missing_alone`` (the periods in which no other
    column is missing, so the periods to be gained by leaving the column out), ``means`` and
    ``volatilities`` (standard deviations) of the values present.
    """

    nobs: int
    n_complete: int
    n_assets: int
    n_factors: int
    start: str | None
    end: str | None
    names: list[str]
    missing: Array
    missing_alone: Array
    means: Array
    volatilities: Array
    issues: tuple[str, ...]
    refused: dict[str, str]

    @property
    def ok(self) -> bool:
        """Whether no problem was found."""
        return not self.issues

    def to_frame(self) -> Any:
        """One row per column of the data as a pandas DataFrame (needs pandas)."""
        return pandas_module().DataFrame(
            {
                "panel": ["test_assets"] * self.n_assets + ["factors"] * self.n_factors,
                "means": self.means,
                "volatilities": self.volatilities,
                "missing": self.missing,
                "missing_alone": self.missing_alone,
            },
            index=self.names,
        )

    def summary(self) -> str:
        """The size of the sample, the issues and the functions that cannot run, as text."""
        dates = f", {self.start} to {self.end}" if self.start else ""
        lines = [
            f"{self.n_assets} test asset{'s' * (self.n_assets != 1)}, {self.n_factors} "
            f"factor{'s' * (self.n_factors != 1)}, {self.nobs} periods{dates}; "
            f"{self.n_complete} without missing values",
            "Issues:" if self.issues else "No issues found.",
            *(f"- {issue}" for issue in self.issues),
            "Check yourself that the test assets are excess returns, which the numbers do not show.",
        ]
        if self.refused:
            lines.append("Functions that cannot run on these data:")
            reasons = dict.fromkeys(self.refused.values())
            lines += [
                f"- {', '.join(n for n, why in self.refused.items() if why == reason)}: {reason}"
                for reason in reasons
            ]
        return "\n".join(lines)


def _unit_issues(x: Array, name: str, source: Any) -> list[str]:
    """Columns that look like something other than returns in decimals (``column_kinds``)."""
    kinds = column_kinds(x)
    coded, dates, prices, gross, percent = (
        kinds[k] for k in ("coded", "dates", "prices", "gross", "percent")
    )
    prices = sorted(prices + kinds["levels"])
    rows = kinds["rows"]
    out = []
    for cols, what in [
        (
            coded,
            "data with codes for missing returns, such as -99.99, -999 or -99 or a hundredth; make them NaN",
        ),
        (dates, "dates, not returns; leave them out or put them in the index"),
        (rows, "row numbers (whole numbers in equal steps), not returns; leave them out"),
        (
            prices,
            "prices, index levels or cumulative returns, not returns; use their changes (from gross "
            "returns in percent, such as 101.3, subtract 100)",
        ),
        (gross, "gross returns (around 1); only hj_distance and its relatives take those, as test assets"),
        (
            percent,
            "percent, not decimals (median absolute value above 0.2); divide returns by 100 "
            "(basis points: by 10,000)",
        ),
    ]:
        if cols:
            label = (
                "every column looks"
                if len(cols) == x.shape[1]
                else (
                    f"column{'s' * (len(cols) > 1)} {listed(column_labels(source, x.shape[1], cols))} "
                    f"look{'s' * (len(cols) == 1)}"
                )
            )
            out.append(f"{name}: {label} like {what}")
    # in percent a stock can lose 99%, so that value is refused in decimals only
    odd = np.isin(x, (-99.9, -99.0, -88.0, -77.0, -66.0, 9999.0, 99999.0)).any(axis=0)
    seen = kinds["coded"] + kinds["dates"] + kinds["rows"]
    if cols := [int(j) for j in np.flatnonzero(odd) if j not in seen]:
        out.append(
            f"{name}: column{'s' * (len(cols) > 1)} {listed(column_labels(source, x.shape[1], cols))} "
            f"{'have' if len(cols) > 1 else 'has'} a value such as -99, a code for missing data in many files"
        )
    return out


def _value_issues(x: Array, name: str, source: Any) -> list[str]:
    """Columns in decimals with impossible or enormous values, a change of units or a long stretch of one
    value. In Kenneth French's portfolios the largest return is 3 (300% in a month), and the typical size
    of a column over ten parts of the sample changes far less than the tenfold looked for here."""
    t, n = x.shape
    kinds = column_kinds(x)
    seen = {j for cols in kinds.values() for j in cols}
    coded = {j for kind in ("coded", "dates", "prices", "levels", "rows") for j in kinds[kind]}
    large, units, flat = [], [], []
    spikes: list[tuple[float, int, int]] = []
    for j in range(n):
        v = x[np.isfinite(x[:, j]), j]
        if len(v) < 2 or v.min() == v.max():
            continue
        # calm daily returns in percent are not among ``kinds``, but typically above 0.1
        if j not in seen and typical_size(v) < 0.1 and (v.min() < -1.0001 or v.max() > 10):
            large.append(j)
        away = np.abs(x[:, j] - np.median(v))
        typical = float(np.median(away[np.isfinite(away)]))
        worst = int(np.where(np.isfinite(away), away, -1.0).argmax())
        if name == "test_assets" and j not in coded and 0 < 60 * typical < away[worst]:
            spikes.append((away[worst] / typical, worst, j))
        size = np.abs(v[v != 0])
        parts = np.array_split(size, min(10, len(size) // 12)) if len(size) >= 24 else []
        med = np.array([np.median(p) for p in parts])
        # the part in which the units change is on neither side
        for k, skip in ((k, skip) for k in range(1, len(med)) for skip in (0, 1) if k + skip < len(med)):
            a, b = med[:k], med[k + skip :]
            if a.min() > 10 * b.max() or b.min() > 10 * a.max():
                units.append(j)
                break
        run = int(np.diff(np.flatnonzero(np.r_[True, v[1:] != v[:-1], True])).max())
        if name == "test_assets" and run >= max(12, 0.05 * t):  # a risk-free rate can stand still for years
            flat.append(j)
    out = []
    for cols, what in (
        (units, "that are over ten times as large in one part of the sample; is that part in percent?"),
        (
            [j for j in large if j not in units],
            "below -1 or above 10 (a loss of over 100% or a gain of over 1000%)",
        ),
        (flat, "that stand still for 12 periods or more, as when missing values are filled in"),
    ):
        if cols:
            label = listed(column_labels(source, n, cols))
            has = "s {} have" if len(cols) > 1 else " {} has"
            out.append(f"{name}: column{has.format(label)} values {what}")
    spikes = [s for s in spikes if s[2] not in units + large]
    if spikes:
        ratio, row, j = max(spikes)
        label = column_labels(source, n, [j])[0]
        more = f", and {len(spikes) - 1} more column{'s' * (len(spikes) > 2)} with such a value"
        out.append(
            f"{name}: column {label} has the value {x[row, j]:.4g} in row {row} (counted from 0), "
            f"{ratio:.0f} times the column's usual distance from its median"
            f"{more * (len(spikes) > 1)}; a typing error?"
        )
    return out


def _barely_moves(x: Array, j: int) -> bool:
    """Whether column j varies less than a fifth as much as the typical other column, as a risk-free rate does
    beside stocks or portfolios."""
    spread = [np.std(v[np.isfinite(v)]) if np.isfinite(v).any() else 0.0 for v in x.T]
    others = spread[:j] + spread[j + 1 :]
    return not others or bool(spread[j] < 0.2 * np.median(others))


def _date_issues(index: Any) -> list[str]:
    """Dates out of order, repeated or with gaps in a DatetimeIndex."""
    out = []
    if not index.is_monotonic_increasing:
        out.append("the dates are not in order, which Newey-West lags and block bootstraps need; sort them")
    if index.has_duplicates:
        out.append(f"date {day_label(index[index.duplicated()][0])} appears more than once")
    days = np.diff(index.unique().sort_values().to_numpy()) / np.timedelta64(1, "D")
    if len(days) > 1:
        gaps = np.flatnonzero((days > 1.5 * np.median(days)) & (days > 10))
        if len(gaps):
            first = day_label(index.unique().sort_values()[gaps[0]])
            out.append(f"{len(gaps)} gap{'s' * (len(gaps) > 1)} in the dates, the first after {first}")
    return out


@partial(warns_of_risk_free, warn=False)  # it is one of the issues
def check_data(test_assets: ArrayLike, factors: ArrayLike) -> DataCheckResult:
    """Look for common problems in the data before any test is run.

    The check covers dates that differ, repeat or have gaps, missing values and what they would cost with
    ``dropna=True``, returns that look like percent or gross returns, that change units within the sample,
    are impossibly large, stand still or have a value far from all the others (over 60 times the usual
    distance from the median, such as 412 typed for 4.12), constant or collinear columns, a column named
    like the risk-free rate (``RF``), and the functions that cannot run, for example because there
    are too few periods for the number of test assets. The functions are tried on the data, so their own
    checks decide, but their results are not shown. Nothing is changed, and no problem in panels that can
    be paired raises an error or a warning: read ``issues`` and ``refused``, or print the result.

    Panels with dates (see ``align``) are matched by date first, and a difference between their
    dates is an issue. Panels that cannot be paired, with no common date, with a date that repeats in one
    of them only or with different numbers of rows and no dates, raise an error.

    An issue is something to look at, not always a mistake: a macroeconomic factor, for example,
    need not be a return in decimals.

    ```pycon
    >>> import numpy as np
    >>> import aptests as apt
    >>> rng = np.random.default_rng(0)
    >>> factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
    >>> portfolios = factors @ rng.uniform(0.5, 1.5, (3, 25)) + 0.02 * rng.standard_normal((240, 25))
    >>> portfolios[5, 0] = np.nan
    >>> print(apt.check_data(portfolios, factors))
    25 test assets, 3 factors, 240 periods; 239 without missing values
    Issues:
    - missing values: dropna=True would keep 239 of 240 periods
    Check yourself that the test assets are excess returns, which the numbers do not show.
    ```
    """
    r_in: Any = test_assets
    f_in: Any = factors
    refuse_lazy(r_in, "test_assets")
    refuse_lazy(f_in, "factors")
    issues: list[str] = []
    start = end = None
    if has_dates(r_in) and has_dates(f_in):
        pd = pandas_module("check_data with dated panels")
        names = ("test_assets", "factors")
        dated = all_by_date(pd, (r_in, f_in), names)
        if dated[0].index.equals(dated[1].index):
            issues += _date_issues(dated[0].index)
            r_in, f_in = (x.sort_index(kind="stable") for x in dated)
            given: tuple[Any, Any] = (test_assets, factors)
            ways = [type(x.index).__name__ if hasattr(x, "iloc") else "" for x in given]
            if all(ways) and ways[0] != ways[1]:
                issues.append(
                    f"the dates of test_assets and factors are of different types ({ways[0]} and {ways[1]}), "
                    "which the tests refuse; call align(test_assets, factors) first"
                )
        else:
            r_in, f_in = match_dates(pd, dated, names)
            lost = [len(x) - len(r_in) for x in dated]
            how = "match, but are in another order or of another type, which the tests refuse"
            if any(lost):
                how = (
                    f"differ ({lost[0]} of {len(dated[0])} in test_assets and {lost[1]} of "
                    f"{len(dated[1])} in factors are not in both)"
                )
            issues.append(f"the dates {how}; call align(test_assets, factors) first")
            index = r_in.index
            issues += _date_issues(index.to_timestamp() if hasattr(index, "to_timestamp") else index)
        start, end = day_label(min(r_in.index)), day_label(max(r_in.index))
        r_in, f_in = (x.reset_index(drop=True) for x in (r_in, f_in))  # repeated dates are an issue, no error
    r, f = same_periods(r_in, f_in, "test_assets", "factors")
    (t, n), k = r.shape, f.shape[1]
    # Frames keep their column names for the messages; anything else is tried as an array.
    r_in, f_in = (x.to_frame() if hasattr(x, "to_frame") else x for x in (r_in, f_in))
    r_in, f_in = (x if hasattr(x, "columns") else a for x, a in ((r_in, r), (f_in, f)))

    x = np.hstack([r, f])
    bad = ~np.isfinite(x)
    missing = bad.sum(axis=0)
    alone = (bad & (bad.sum(axis=1) == 1)[:, None]).sum(axis=0)
    complete = ~bad.any(axis=1)
    kept = int(complete.sum())
    if kept < t:
        text = f"missing values: dropna=True would keep {kept} of {t} periods"
        if kept < t / 2 and missing[:n].any():
            text += " (fama_macbeth, harvey_liu and giglio_liao_xiu keep them all with unbalanced=True)"
        worst = int(np.argmax(alone))
        if alone[worst] > 1:
            panel, source, j = ("test_assets", r_in, worst) if worst < n else ("factors", f_in, worst - n)
            label = column_labels(source, n if worst < n else k, [j])[0]
            text += f"; {kept + int(alone[worst])} without {panel} column {label}"
        issues.append(text)
    if kept < 2:
        issues.append(f"no test can run on {kept} complete period{'s' * (kept != 1)}")
    for a, panel, source in ((r, "test_assets", r_in), (f, "factors", f_in)):
        issues += _unit_issues(a, panel, source) + _value_issues(a, panel, source)
    asset_names, factor_names = column_names(r_in, n, "asset"), column_names(f_in, k, "factor")
    issues += [
        f"test_assets: column {c!r} looks like the risk-free rate, which every test would use as an "
        "asset; leave it out, after subtracting it from the others if they are not excess returns yet"
        for c in named_risk_free(asset_names)
        if _barely_moves(r, asset_names.index(c))  # RF is also the ticker of a stock, Regions Financial
    ]
    issues += [
        f"factors: column {c!r} looks like the risk-free rate, which every test would use as a factor; leave "
        "it out, after subtracting it from the test assets if they are not excess returns yet"
        for c in named_risk_free(factor_names)
    ]

    refused: dict[str, str] = {}
    if kept > 1:
        rc, fc = r[complete], f[complete]
        checks: list[Callable[[], None]] = [lambda: check_regressors(fc, "factors", f_in)]
        if kept > k + 2:  # otherwise the factors fit any series exactly
            joint = kept > n + k + 1
            checks.append(lambda: check_assets(fc, rc, "test_assets", "factors", r_in, joint=joint))
        for check in checks:
            try:
                check()
            except ValueError as exc:
                issues.append(str(exc))
        for name, function in _FUNCTIONS.items():
            try:
                function(r_in, f_in)
            except ValueError as exc:
                refused[name] = str(exc)
    values = [x[~bad[:, j], j] for j in range(n + k)]
    return DataCheckResult(
        nobs=t,
        n_complete=kept,
        n_assets=n,
        n_factors=k,
        start=start,
        end=end,
        names=[*asset_names, *factor_names],
        missing=missing,
        missing_alone=alone,
        means=np.array([v.mean() if len(v) else np.nan for v in values]),
        volatilities=np.array([v.std(ddof=1) if len(v) > 1 else np.nan for v in values]),
        issues=tuple(issues),
        refused=refused,
    )
