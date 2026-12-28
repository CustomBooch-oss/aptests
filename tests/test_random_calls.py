"""Random valid calls of every public function that takes returns, with options drawn from its signature.

Whatever the call, it must give a finite result that is the same for arrays and data frames, on a second call
and in any order of the assets, and leave the data as they were; or it must refuse with a ValueError. A new
function is covered without a change here, unless its data differ. APTESTS_RANDOM_CALLS sets the calls per
function (a few in the test suite, 1,000 in the weekly workflow) and APTESTS_RANDOM_FIRST the first seed. A
failure names its function and seed.

The numbers of other calls are kept in data/numbers.json, so a change that moves any of them is noticed. After
one that should, ``APTESTS_WRITE_NUMBERS=1 pytest tests/test_random_calls.py -k kept`` writes them again.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import pathlib
import pickle
import typing
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest

import aptests as apt

CALLS = int(os.environ.get("APTESTS_RANDOM_CALLS", "4"))
FIRST = int(os.environ.get("APTESTS_RANDOM_FIRST", "0"))
pytestmark = pytest.mark.filterwarnings("ignore:lags='andrews' has no fixed-b")

# How a function takes the data, where that is not test assets and factors.
DATA: dict[str, Callable[[Any, Any], tuple[Any, ...]]] = {
    "hj_distance": lambda r, f: (1 + r, f),
    "hj_factor_selection": lambda r, f: (1 + r, f),
    "hj_distance_test": lambda r, f: (1 + r, _some(f, 0, 1), _larger(r, f)),
    "rsquared_test": lambda r, f: (r, _some(f, 0, 1), _larger(r, f)),
    "compare_models": lambda r, f: (r, {"one": _some(f, 0, 1), "all": f}),
    "out_of_sample": lambda r, f: (r, {"one": _some(f, 0, 1), "all": f}),
    "sharpe_model_test": lambda r, f: (_some(f, 0, 1), _larger(r, f)),
    "sharpe_test": lambda r, f: (_some(r, 0, 1), _some(f, 0, 1)),
    "sharpe_ratio": lambda r, f: (r,),
    "kozak_nagel_santosh": lambda r, f: (r,),
    "deflated_sharpe": lambda r, f: (r, 20),
    "monotonicity_test": lambda r, f: (r,),
    "model_confidence_set": lambda r, f: (r * r,),
    "premia_test": lambda r, f: (r, g := _some(f, 0, 1 if r.shape[1] % 2 else 4), [0.004] * g.shape[1]),
    "premia_interval": lambda r, f: (r, _some(f, 0, 1)),
    "premia_confidence_set": lambda r, f: (r, _some(f, 0, 1), np.linspace(-0.02, 0.03, 11)),
    "feng_giglio_xiu": lambda r, f: (r, _some(f, 0, 1), _some(f, 1, f.shape[1])),
}
OTHER_DATA = {  # files, p-values and stock panels: tested on their own
    "adjust_pvalues",
    "align",
    "characteristic_portfolios",
    "characteristic_premia",
    "check_data",
    "grs_power",
    "read_returns",
    "sort_portfolios",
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
    "traded": [True, False],
    "fixed_b": [None, False, True],
    "spike": [0.001, 0.2],
}
BOOTSTRAPS = {"harvey_liu", "model_confidence_set", "monotonicity_test", "romano_wolf"}  # always
# Statistics that depend on which asset comes last or first, as their docstrings say, or on random draws.
ORDER_MATTERS = {"fm_lm", "jfm"}
RANDOM = {
    "harvey_liu",
    "model_confidence_set",
    "monotonicity_test",
    "romano_wolf",
    "bryzgalova_huang_julliard",
    "feng_giglio_xiu",
    "advise",
    "evaluate",
}
ONE_BY_ONE = {"sharpe_test", "sharpe_ratio", "deflated_sharpe"}  # results per series, not of the whole panel
MAY_BE_INFINITE = {"bayes_factor", "intervals", "minimum_periods"}
MAY_BE_NAN = {"rsquared_std_error", "rsquared"}  # undefined with one asset or without the covariance


def _larger(r: Any, f: Any) -> Any:
    """The second model: with an even number of assets every factor, otherwise all but the first model's."""
    return _some(f, r.shape[1] % 2, f.shape[1])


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


def _choices(name: str) -> dict[str, list[Any]]:
    """The values to try for each option of a function."""
    function = getattr(apt, name)
    hints = typing.get_type_hints(inspect.unwrap(function))
    out: dict[str, list[Any]] = {}
    for p in inspect.signature(function).parameters.values():
        if p.kind is not p.KEYWORD_ONLY or p.name == "dropna":
            continue
        choices = VALUES.get(p.name)
        if choices and type(None) not in typing.get_args(hints[p.name]):
            choices = [c for c in choices if c is not None]
        if choices and hints[p.name] is int:  # the lags of giglio_liao_xiu
            choices = [c for c in choices if isinstance(c, int)]
        if choices is None and hints[p.name] is bool:
            choices = [False, True]
        if choices is None:
            types = (hints[p.name], *typing.get_args(hints[p.name]))
            literals = [x for x in types if typing.get_origin(x) is typing.Literal]
            choices = [v for x in literals for v in typing.get_args(x)]
        if p.name == "bootstrap" and name in BOOTSTRAPS:
            choices = [99]
        if choices:
            out[p.name] = choices
    return out


def _options(name: str, rng: np.random.Generator) -> dict[str, Any]:
    always = ("rng", "traded", "bootstrap", "draws", "repeats", "folds")
    return {
        option: choices[int(rng.integers(len(choices)))]
        for option, choices in _choices(name).items()
        if option in always or rng.random() < 0.6
    }


def _call(name: str, r: Any, f: Any, options: dict[str, Any]) -> Any:
    if options.get("method") in ("jfm", "clr"):  # which otherwise warn
        options = {"factor_means": "fixed", **options}
    if name == "advise":
        options = {"traded": True, **options}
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


def _reasons(x: Any) -> list[str]:
    """The text in a result, with the reasons why a test inside it could not run."""
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict | list | tuple):
        return [y for v in (x.values() if isinstance(x, dict) else x) for y in _reasons(v)]
    return (
        [y for f in dataclasses.fields(x) for y in _reasons(getattr(x, f.name))]
        if dataclasses.is_dataclass(x)
        else []
    )


def _pvalues(x: Any) -> np.ndarray:
    return np.array([float(v) for name, value in _numbers(x) if name == "pvalue" for v in value.ravel()])


@pytest.mark.parametrize("seed", range(FIRST, FIRST + CALLS))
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

    for reason in _reasons(result):  # an error of numpy's is a fault in aptests, not in the data
        assert not any(w in reason for w in ("broadcast", "not aligned", "Singular", "shapes")), reason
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
    if name in (
        "sharpe_ratio",
        "deflated_sharpe",
        "monotonicity_test",
        "kozak_nagel_santosh",
        "model_confidence_set",
    ):
        r[gone] = np.nan  # one panel: every series misses the same periods
    if name == "sharpe_model_test":
        f[gone] = np.nan
    options = {k: 0 for k in ("rng",) if k in inspect.signature(getattr(apt, name)).parameters}
    got = _call(name, r, f, {**options, "dropna": True})
    expected = _call(name, np.delete(r, gone, axis=0), np.delete(f, gone, axis=0), options)
    for (field, a), (_, b) in zip(_numbers(got), _numbers(expected), strict=True):
        if field != "n_dropped":
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12, err_msg=field)


KEPT = pathlib.Path(__file__).parent / "data" / "numbers.json"


def _digest(result: Any) -> dict[str, tuple[float, float]]:
    """A weighted sum of the values in each field of a result, and the size of its terms."""
    out: dict[str, tuple[float, float]] = {}
    numbers = _numbers(result)
    if hasattr(result, "to_frame"):
        frame = result.to_frame()
        numbers += [
            (f"to_frame {c}", frame[c].to_numpy(dtype=float)) for c in frame if frame[c].dtype.kind in "fiub"
        ]
    if getattr(result, "cov", None):
        numbers += [("conf_int", result.conf_int()), ("std_errors", result.std_errors())]
    if isinstance(result, apt.AdviceResult):
        out["recommends " + ", ".join(rec.function for rec in result.recommendations)] = (0.0, 0.0)
    for i, (field, values) in enumerate(numbers):
        v = np.nan_to_num(values.ravel(), nan=7.0, posinf=8.0, neginf=9.0)
        terms = v * np.cos(np.arange(v.size))
        out[f"{i} {field}"] = (float(terms.sum()), float(np.abs(terms).sum()))
    return out


def _kept_calls(name: str) -> Iterator[tuple[str, Any, Any, dict[str, Any]]]:
    """Each option on its own in five ordinary panels, then random calls."""
    fixed = {k: v[0] for k, v in _choices(name).items() if k in ("rng", "draws", "repeats", "folds")}
    fixed |= {"bootstrap": 99} if name in BOOTSTRAPS else {}
    for t, n, k in ((120, 7, 2), (90, 30, 3), (240, 25, 2), (60, 20, 2), (120, 2, 2)):
        rng = np.random.default_rng([t, n, k])
        f = 0.005 + 0.04 * rng.standard_normal((t, k))
        r = 0.001 + f @ rng.uniform(0.5, 1.5, (k, n)) + 0.02 * rng.standard_normal((t, n))
        yield f"{t} {n} defaults", r, f, fixed
        for option, choices in _choices(name).items():
            for value in dict.fromkeys(choices):
                yield f"{t} {n} {option}={value}", r, f, {**fixed, option: value}
    for seed in range(30):
        rng = np.random.default_rng([seed, 2026, *name.encode()])
        yield str(seed), *_panel(rng), _options(name, rng)


@pytest.mark.parametrize("name", NAMES)
def test_the_numbers_of_a_function_are_the_ones_kept(name: str) -> None:
    now: dict[str, dict[str, tuple[float, float]]] = {}
    for label, r, f, options in _kept_calls(name):
        try:
            now[label] = _digest(_call(name, r, f, options))
        except ValueError:
            pass
    kept = json.loads(KEPT.read_text(encoding="utf-8")) if KEPT.exists() else {}
    if os.environ.get("APTESTS_WRITE_NUMBERS"):
        kept[name] = {s: {k: float(f"{v:.9g}") for k, (v, _) in d.items()} for s, d in now.items()}
        KEPT.write_text(
            json.dumps(dict(sorted(kept.items())), separators=(",", ":")) + "\n", encoding="utf-8"
        )
    assert {s: list(d) for s, d in now.items()} == {s: list(d) for s, d in kept[name].items()}
    for s, digest in now.items():
        for field, (value, size) in digest.items():
            assert abs(value - kept[name][s][field]) <= 1e-5 * size + 3e-9, (s, field)


# The fewest periods each function takes with 25 test assets and 2 factors, and the fewest test assets with
# 120 periods (the premia tests and the comparisons have one factor when the assets are odd in number, and
# sharpe_model_test takes no assets).
FEWEST = {
    "advise": (5, 1),
    "alphas": (4, 1),
    "bayes_alpha_test": (28, 1),
    "beta_test": (29, 1),
    "bryzgalova_huang_julliard": (29, 2),
    "deflated_sharpe": (4, 1),
    "monotonicity_test": (5, 2),
    "romano_wolf": (12, 1),
    "compare_models": (3, 1),
    "csrt": (25, 4),
    "evaluate": (3, 1),
    "fama_macbeth": (4, 3),
    "fan_liao_yao": (8, 2),
    "feng_giglio_xiu": (20, 5),
    "four_split": (16, 5),
    "giglio_liao_xiu": (22, 20),
    "giglio_xiu": (20, 20),
    "grs": (28, 1),
    "harvey_liu": (15, 2),
    "hj_distance": (25, 4),
    "hj_distance_test": (25, 3),
    "hj_factor_selection": (25, 4),
    "huberman_kandel": (28, 1),
    "kan_zhou_f1": (28, 1),
    "kan_zhou_f2": (27, 1),
    "kempf_memmel": (28, 1),
    "kozak_nagel_santosh": (41, 1),
    "leave_out": (4, 4),
    "model_confidence_set": (4, 2),
    "omitted_factor_check": (60, 20),
    "out_of_sample": (6, 1),
    "pesaran_cd": (5, 2),
    "pesaran_yamagata": (8, 1),
    "premia_confidence_set": (27, 2),
    "premia_interval": (27, 2),
    "premia_test": (27, 2),
    "rank_test": (28, 3),
    "residual_factor_check": (4, 4),
    "rsquared_test": (3, 3),
    "rsquared_value_test": (4, 4),
    "sdf_gmm": (26, 4),
    "sharpe_model_test": (3, 0),
    "sharpe_ratio": (3, 1),
    "sharpe_test": (3, 1),
    "step_down": (28, 1),
    "supervised_pca": (30, 20),
    "traded_premia_test": (4, 3),
}


@pytest.mark.parametrize("name", NAMES)
def test_the_smallest_sample_a_function_takes(name: str) -> None:
    periods, assets = FEWEST[name]
    options = {"bootstrap": 99} if name in BOOTSTRAPS else {}
    options |= {k: v for k, v in (("rng", 0), ("draws", 200), ("traded", True)) if k in _choices(name)}
    if name == "hj_distance":  # its bootstrap needs more periods
        options["bootstrap"] = 0
    for t, n, enough in (
        (periods, 25, True),
        (periods - 1, 25, False),
        (120, assets, True),
        *([(120, assets - 1, False)] if assets else []),
    ):
        rng = np.random.default_rng([t, n, 2])
        f = 0.005 + 0.04 * rng.standard_normal((t, 2))
        r = 0.001 + f @ rng.uniform(0.5, 1.5, (2, n)) + 0.02 * rng.standard_normal((t, n))
        if enough:
            _call(name, r, f, options)
        else:
            with pytest.raises(ValueError):
                _call(name, r, f, options)
