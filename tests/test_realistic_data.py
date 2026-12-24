"""Data as people have them: every ordinary dataset is taken, every common mistake is refused.

The checks on what the data look like (units, codes, levels) are rules of thumb, and tuning one for a case has
broken another. ``CLASSES`` are crossed with frequencies and units, on which nothing may be refused;
``MISTAKES`` are slips that change results, each of which must be. APTESTS_REALISTIC sets the datasets of each
kind (default 3).
"""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np
import pytest

import aptests as apt

PERIODS = {"daily": (1500, 252), "weekly": (600, 52), "monthly": (360, 12), "annual": (60, 1)}
# mean and volatility a year in decimals, and the share of periods without a trade
CLASSES = {
    "stocks": (0.08, 0.35, 0.0),
    "microcaps": (0.12, 0.8, 0.0),
    "thinly traded": (0.05, 0.5, 0.7),
    "portfolios": (0.07, 0.18, 0.0),
    "bonds": (0.02, 0.06, 0.0),
    "short bonds": (0.01, 0.015, 0.0),
    "currencies": (0.0, 0.09, 0.0),
    "crypto": (0.4, 0.9, 0.0),
    "levered funds": (0.15, 0.55, 0.0),
    "rounded": (0.07, 0.2, 0.0),
}


def _market(rng: np.random.Generator, t: int, year: int) -> np.ndarray:
    return 0.06 / year + 0.16 / np.sqrt(year) * rng.standard_t(5, (t, 1)) / np.sqrt(5 / 3)


def _assets(rng: np.random.Generator, kind: str, market: np.ndarray, year: int, n: int = 6) -> np.ndarray:
    """Total returns of ``n`` assets of a class, none below -100%."""
    mean, volatility, idle = CLASSES[kind]
    own = volatility / np.sqrt(year) * rng.standard_t(5, (len(market), n)) / np.sqrt(5 / 3)
    x = mean / year + rng.uniform(0.1, 1.0, n) * volatility / 0.32 * market + 0.8 * own
    x[rng.random(x.shape) < idle] = 0.0
    return np.maximum(np.round(x, 4) if kind == "rounded" else x, -0.97)


def _bill(rng: np.random.Generator, t: int, year: int) -> np.ndarray:
    """A Treasury bill's return: positive, small and slow-moving."""
    x = np.empty(t)
    x[0] = 0.04
    for i in range(1, t):
        x[i] = abs(x[i - 1] + 0.1 / year * (0.04 - x[i - 1]) + 0.012 / np.sqrt(year) * rng.standard_normal())
    return x[:, None] / year


@pytest.mark.parametrize("unit", [1, 100], ids=["decimals", "percent"])
@pytest.mark.parametrize("frequency", PERIODS)
@pytest.mark.parametrize("kind", CLASSES)
def test_ordinary_returns_are_taken_in_either_unit(kind: str, frequency: str, unit: int) -> None:
    t, year = PERIODS[frequency]
    for seed in range(int(os.environ.get("APTESTS_REALISTIC", "3"))):
        rng = np.random.default_rng([seed, len(kind), t])
        market = _market(rng, t, year)
        x = _assets(rng, kind, market, year)
        factors = np.column_stack([market, _assets(rng, "portfolios", market, year, 2)])
        bill = _bill(rng, t, year)
        apt.grs(unit * x, unit * factors)
        apt.fama_macbeth(unit * x, unit * factors)
        apt.sharpe_ratio(unit * x)
        apt.huberman_kandel(unit * x, unit * factors)
        apt.huberman_kandel(unit * x, unit * np.column_stack([factors, bill]))
        apt.hj_distance(1 + x + bill, factors)
        if (kind, frequency) == ("short bonds", "annual"):
            continue  # yearly bill rates are many times their returns, like prices or another unit
        apt.kempf_memmel(unit * np.column_stack([x, bill]), unit * factors)
        apt.compare_models(unit * x, {"one": unit * factors[:, :1]}, risk_free=unit * bill)
        if unit == 1:
            apt.evaluate(x, factors, risk_free=bill)


@pytest.mark.parametrize(
    "name", ["log size", "book to market", "momentum", "earnings", "dummy", "rank", "price"]
)
def test_ordinary_characteristics_are_taken(name: str) -> None:
    rng = np.random.default_rng(len(name))
    t, n = 40, 150
    r = 0.01 + 0.1 * rng.standard_normal((t, n))
    base = rng.standard_normal((t, n))
    c = {
        "log size": 12 + 2 * base,
        "book to market": np.exp(0.8 * base - 0.5),
        "momentum": 100 * np.maximum(0.1 + 0.5 * base, -0.99),
        "earnings": np.round(800 * base**3),
        "dummy": (base > 1).astype(float),
        "rank": base.argsort(axis=1).argsort(axis=1) / (n - 1) - 0.5,
        "price": np.round(np.exp(3 + base), 2),
    }[name]
    c[rng.random((t, n)) < 0.1] = np.nan
    assert np.isfinite(apt.characteristic_portfolios(r, c[:, :, None])).all()
    assert np.isfinite(apt.characteristic_premia(r, c[:, :, None]).premia).all()


def test_options_that_expire_worthless_are_returns() -> None:
    """A return of -100% is a gross return of 0, and a whole basket can have it on many days."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        market = _market(rng, 1000, 252)
        pay = (
            np.maximum(market - rng.uniform(0.0, 0.004, 6), 0.0)
            / 0.004
            * np.exp(0.2 * rng.standard_normal((1000, 6)))
        )
        options = pay - 1
        assert (options == -1).all(axis=1).mean() > 0.2
        apt.sharpe_ratio(options)
        apt.grs(options, market)
        apt.hj_distance(1 + options, market)


def test_treasury_bills_of_1980_in_percent_and_counts_are_taken() -> None:
    rng = np.random.default_rng(0)
    market = 100 * _market(rng, 72, 12)
    bills = 0.85 + 0.12 * np.sin(np.arange(72) / 9)[:, None] + 0.02 * rng.standard_normal((72, 1))
    stocks = market + 3 * rng.standard_normal((72, 4))
    assert np.isfinite(apt.kempf_memmel(np.column_stack([stocks, bills]), market).statistic)
    assert np.isfinite(apt.grs(np.column_stack([stocks, bills]), market).statistic)
    shuffled = rng.permutation([100.0 * y + m for y in range(2000, 2003) for m in range(1, 13)])[:30, None]
    with pytest.raises(ValueError, match="looks like dates"):
        apt.alphas(0.05 * rng.standard_normal((30, 2)), shuffled)
    claims = np.round(205_000 + 4_000 * rng.standard_normal((30, 1)))  # not the months 204903 to 206208
    assert np.isfinite(apt.alphas(stocks[:30], claims).alphas).all()


def _data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    market = _market(rng, 360, 12)
    return _assets(rng, "portfolios", market, 12), market, _bill(rng, 360, 12)


def _with(x: np.ndarray, value: float) -> np.ndarray:
    x = x.copy()
    x[17, 2] = value
    return x


MISTAKES: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], object]] = {
    "a code of -99.99": lambda r, f, b: apt.grs(_with(r, -99.99), f),
    "a code of -999 in percent": lambda r, f, b: apt.grs(_with(100 * r, -999.0), 100 * f),
    "a code of -9999": lambda r, f, b: apt.grs(_with(r, -9999.0), f),
    "a code of -99": lambda r, f, b: apt.grs(_with(r, -99.0), f),
    "prices": lambda r, f, b: apt.grs(100 * np.cumprod(1 + r, axis=0), f),
    "log prices": lambda r, f, b: apt.grs(np.log(100 * np.cumprod(1 + r, axis=0)), f),
    "gross returns": lambda r, f, b: apt.grs(1 + r, f),
    "gross factors": lambda r, f, b: apt.grs(r, 1 + f),
    "net returns in the HJ distance": lambda r, f, b: apt.hj_distance(r, f),
    "a column of dates": lambda r, f, b: apt.grs(
        np.column_stack([[100 * y + m for y in range(1990, 2020) for m in range(1, 13)], r]), f
    ),
    "a column of row numbers": lambda r, f, b: apt.grs(np.column_stack([np.arange(360), r]), f),
    "the data twice": lambda r, f, b: apt.grs(np.vstack([r, r]), np.vstack([f, f])),
    "percent beside decimals": lambda r, f, b: apt.huberman_kandel(100 * r, f),
    "quiet assets in percent beside decimals": lambda r, f, b: apt.huberman_kandel(
        100 * _assets(np.random.default_rng(3), "bonds", f, 12), np.column_stack([f, r[:, :1]])
    ),
    "basis points beside decimals": lambda r, f, b: apt.huberman_kandel(10_000 * r, f),
    "decimals beside percent": lambda r, f, b: apt.kempf_memmel(r, 100 * f),
    "percent in evaluate": lambda r, f, b: apt.evaluate(100 * r, 100 * f),
    "a rate in percent": lambda r, f, b: apt.evaluate(r, f, risk_free=100 * b),
    "a rate in percent beside models": lambda r, f, b: apt.compare_models(r, {"one": f}, risk_free=100 * b),
    "a copied asset": lambda r, f, b: apt.grs(np.column_stack([r, r[:, 0]]), f),
    "a transposed panel": lambda r, f, b: apt.grs(r.T, f),
    "a missing value": lambda r, f, b: apt.grs(_with(r, np.nan), f),
}


@pytest.mark.parametrize("mistake", MISTAKES)
def test_common_mistakes_are_refused(mistake: str) -> None:
    with pytest.raises(ValueError):
        MISTAKES[mistake](*_data())
