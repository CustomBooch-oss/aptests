"""Random valid calls of every public function that takes returns, with options drawn from its signature.

Whatever the call, it must give a finite result that is the same for arrays and data frames, on a second call
and in any order of the assets, and leave the data as they were; or it must refuse with a ValueError. A new
function is covered without a change here, unless its data differ. APTESTS_RANDOM_CALLS sets the calls per
function: a few in the test suite, hundreds in the weekly workflow. A failure names its function and seed.
"""

from __future__ import annotations

import dataclasses
import inspect
import os
import pickle
import typing
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import aptests as apt

CALLS = int(os.environ.get("APTESTS_RANDOM_CALLS", "4"))

# How a function takes the data, where that is not test assets and factors.
DATA: dict[str, Callable[[Any, Any], tuple[Any, ...]]] = {
    "hj_distance": lambda r, f: (1 + r, f),
    "hj_factor_selection": lambda r, f: (1 + r, f),
    "hj_distance_test": lambda r, f: (1 + r, _some(f, 0, 1), f),
    "rsquared_test": lambda r, f: (r, _some(f, 0, 1), f),
    "compare_models": lambda r, f: (r, {"one": _some(f, 0, 1), "all": f}),
    "out_of_sample": lambda r, f: (r, {"one": _some(f, 0, 1), "all": f}),
    "sharpe_model_test": lambda r, f: (_some(f, 0, 1), f),
    "sharpe_test": lambda r, f: (_some(r, 0, 1), _some(f, 0, 1)),
    "sharpe_ratio": lambda r, f: (r,),
    "kozak_nagel_santosh": lambda r, f: (r,),
    "model_confidence_set": lambda r, f: (r * r,),
    "premia_test": lambda r, f: (r, f, [0.004] * f.shape[1]),
    "premia_interval": lambda r, f: (r, _some(f, 0, 1)),
    "premia_confidence_set": lambda r, f: (r, _some(f, 0, 1), np.linspace(-0.02, 0.03, 11)),
    "feng_giglio_xiu": lambda r, f: (r, _some(f, 0, 1), _some(f, 1, f.shape[1])),
}
OTHER_DATA = {  # files, p-values and stock panels: tested on their own
    "adjust_pvalues",
    "align",
    "characteristic_portfolios",
    "check_data",
    "read_returns",
    "tests_frame",
    "weighted_chi2_sf",
}
NAMES = [
    n for n in apt.__all__ if inspect.isfunction(getattr(apt, n)) and n not in OTHER_DATA
]  # the result classes and SE_TYPES come from these
VALUES: dict[str, list[Any]] = {
    "lags": [0, 0, 1, 3, "auto", "llsw", "andrews"],
    "bootstrap": [0, 0, 99],
    "rng": [0],
    "confidence_level": [0.9, 0.95],
    "n_components": [None, 1, 2],
    "n_missing": [0, 1],
    "folds": [3],
    "repeats": [1],
    "draws": [200],
    "threshold_p": [0.05, None],
}
BOOTSTRAPS = {"harvey_liu", "model_confidence_set"}  # always
# Statistics that depend on which asset comes last or first, as their docstrings say, or on random draws.
ORDER_MATTERS = {"fm_lm", "jfm"}
RANDOM = {
    "harvey_liu",
    "model_confidence_set",
    "bryzgalova_huang_julliard",
    "feng_giglio_xiu",
    "advise",
    "evaluate",
}
ONE_BY_ONE = {"sharpe_test", "sharpe_ratio"}  # results per series, not of the whole panel
MAY_BE_INFINITE = {"bayes_factor", "intervals"}
MAY_BE_NAN = {"rsquared_std_error", "rsquared"}  # undefined with one asset or without the covariance


def _some(x: Any, first: int, last: int) -> Any:
    return x.iloc[:, first:last] if hasattr(x, "iloc") else x[:, first:last]


def _panel(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    t = int(rng.choice([12, 30, 60, 120, 300]))
    n, k = int(rng.choice([1, 2, 5, 10, 25, 40])), int(rng.integers(2, 5))
    kind = rng.choice(
        ["normal", "fat tails", "autocorrelated", "common volatility", "useless", "rounded", "sparse"]
    )
    draw = (lambda s: rng.standard_t(3, s) / 2) if kind == "fat tails" else rng.standard_normal
    f, e = 0.005 + 0.04 * draw((t, k)), 0.02 * draw((t, n))
    if kind == "autocorrelated":
        for i in range(1, t):
            f[i], e[i] = f[i] + 0.5 * f[i - 1], e[i] + 0.5 * e[i - 1]
    if kind == "common volatility":
        h = np.exp(0.5 * rng.standard_normal((t, 1)))
        f, e = f * h, e * h
    r = f @ rng.uniform(0.5, 1.5, (k, n)) + e
    if kind == "useless":
        f[:, -1] = 0.04 * rng.standard_normal(t)
    if kind == "sparse":
        f[:, -1] = rng.random(t) < 0.1
    if kind == "rounded":
        r, f = np.round(r, 3), np.round(f, 3)
    return r, f


def _options(name: str, rng: np.random.Generator) -> dict[str, Any]:
    function = getattr(apt, name)
    hints = typing.get_type_hints(inspect.unwrap(function))
    out: dict[str, Any] = {}
    for p in inspect.signature(function).parameters.values():
        if p.kind is not p.KEYWORD_ONLY or p.name == "dropna":
            continue
        choices = VALUES.get(p.name)
        if choices and type(None) not in typing.get_args(hints[p.name]):
            choices = [c for c in choices if c is not None]
        if choices is None and hints[p.name] is bool:
            choices = [False, True]
        if choices is None:
            literals = [
                x
                for x in (hints[p.name], *typing.get_args(hints[p.name]))
                if typing.get_origin(x) is typing.Literal
            ]
            choices = [v for x in literals for v in typing.get_args(x)]
        if p.name == "bootstrap" and name in BOOTSTRAPS:
            choices = [99]
        if choices and (p.name in ("rng", "bootstrap", "draws", "repeats", "folds") or rng.random() < 0.6):
            out[p.name] = choices[int(rng.integers(len(choices)))]
    return out


def _call(name: str, r: Any, f: Any, options: dict[str, Any]) -> Any:
    return getattr(apt, name)(*DATA.get(name, lambda r, f: (r, f))(r, f), **options)


def _numbers(x: Any, path: str = "") -> list[tuple[str, np.ndarray]]:
    """Every number in a result with the name of the field that holds it."""
    if dataclasses.is_dataclass(x):
        fields = [
            f.name
            for f in dataclasses.fields(x)
            if f.name not in ("test_assets", "factors", "recommendations")
        ]
        return [y for f in fields for y in _numbers(getattr(x, f), f)]
    if isinstance(x, dict):
        return [y for k, v in x.items() for y in _numbers(v, path or str(k))]
    if isinstance(x, list | tuple):
        return [y for v in x for y in _numbers(v, path)]
    if isinstance(x, float | int | np.number | np.ndarray) and np.asarray(x).dtype.kind in "fiub":
        return [(path, np.asarray(x, dtype=float))]
    return []


def _pvalues(x: Any) -> np.ndarray:
    return np.array([float(v) for name, value in _numbers(x) if name == "pvalue" for v in value.ravel()])


@pytest.mark.parametrize("seed", range(CALLS))
@pytest.mark.parametrize("name", NAMES)
def test_a_random_call_gives_a_sound_result_or_a_clear_refusal(name: str, seed: int) -> None:
    rng = np.random.default_rng([seed, *name.encode()])
    r, f = _panel(rng)
    options = _options(name, rng)
    before = r.copy(), f.copy()
    try:
        result = _call(name, r, f, options)
    except ValueError as error:
        assert not isinstance(error, np.linalg.LinAlgError) and len(str(error)) > 15, options
        return
    finally:
        np.testing.assert_array_equal(r, before[0])
        np.testing.assert_array_equal(f, before[1])

    for field, values in _numbers(result):
        assert field in MAY_BE_NAN or not np.isnan(values).any(), (field, r.shape, options)
        assert field in MAY_BE_NAN | MAY_BE_INFINITE or np.isfinite(values).all(), (field, r.shape, options)
        if field in ("pvalue", "pvalues", "probabilities"):
            assert ((values >= 0) & (values <= 1)).all(), (field, options)
    assert str(result)
    if not isinstance(result, np.ndarray):
        assert result == _call(name, r, f, options) == pickle.loads(pickle.dumps(result))

    frames = pd.DataFrame(r, columns=[f"a{i}" for i in range(r.shape[1])]), pd.DataFrame(f).add_prefix("f")
    for (field, a), (_, b) in zip(_numbers(result), _numbers(_call(name, *frames, options)), strict=True):
        np.testing.assert_array_equal(b, a, err_msg=f"{field} from frames, {options}")

    drawn = options.get("bootstrap") or name in RANDOM or options.get("method") in ORDER_MATTERS
    if not drawn and name not in ONE_BY_ONE and options.get("lags", 0) not in ("auto", "andrews"):
        shuffled = _call(name, r[:, rng.permutation(r.shape[1])], f, options)
        np.testing.assert_allclose(
            _pvalues(shuffled), _pvalues(result), rtol=1e-4, atol=1e-7, err_msg=str(options)
        )


@pytest.mark.parametrize("name", NAMES)
def test_dropna_equals_dropping_the_periods_by_hand(name: str) -> None:
    if "dropna" not in inspect.signature(getattr(apt, name)).parameters:
        pytest.skip("takes no dropna")
    rng = np.random.default_rng(list(name.encode()))
    f = 0.005 + 0.04 * rng.standard_normal((160, 3))
    r = f @ rng.uniform(0.5, 1.5, (3, 25)) + 0.02 * rng.standard_normal((160, 25))
    gone = [5, 60, 61]
    r[5, 0] = f[60, 0] = f[61, 0] = np.nan
    if name in ("sharpe_ratio", "kozak_nagel_santosh", "model_confidence_set"):
        r[gone] = np.nan  # one panel: every series misses the same periods
    if name == "sharpe_model_test":
        f[gone] = np.nan
    options = {k: 0 for k in ("rng",) if k in inspect.signature(getattr(apt, name)).parameters}
    got = _call(name, r, f, {**options, "dropna": True})
    expected = _call(name, np.delete(r, gone, axis=0), np.delete(f, gone, axis=0), options)
    for (field, a), (_, b) in zip(_numbers(got), _numbers(expected), strict=True):
        if field != "n_dropped":
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12, err_msg=field)
