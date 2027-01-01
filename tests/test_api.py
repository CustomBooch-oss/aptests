"""The public API follows the conventions in docs/conventions.md."""

from __future__ import annotations

import dataclasses
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

import aptests as apt

FUNCTIONS = {n: o for n in apt.__all__ if inspect.isfunction(o := getattr(apt, n))}
RESULTS = {n: o for n in apt.__all__ if inspect.isclass(o := getattr(apt, n)) and n != "TestResult"}

DATA = {
    "factors",
    "factors1",
    "factors2",
    "benchmarks",
    "test_assets",
    "returns",
    "returns1",
    "returns2",
    "pvalues",
    "risk_premia",
    "grid",
    "x",
    "weights",
    "path",
    "models",
    "controls",
    "characteristics",
    "losses",
    "characteristic",
    "n_trials",
    "nobs",
    "n_assets",
    "n_factors",
    "sharpe_ratio",
}
OPTIONS = {
    "intercept",
    "weighting",
    "robust",
    "confidence_level",
    "method",
    "risk_free",
    "prices",
    "lags",
    "dropna",
    "bootstrap",
    "rng",
    # method-specific options
    "threshold_p",
    "thresholding",
    "threshold_c",
    "small_sample",
    "n_missing",
    "proxy_weights",
    "null",
    "n_components",
    "n_selected",
    "sharpe_multiple",
    "k",
    "k0",
    "prior_null",
    "factor_means",
    "percent",
    "unbalanced",
    "groups",
    "fixed_b",
    "baseline",
    "market_values",
    "penalty",
    "folds",
    "window",
    "expanding",
    "traded",
    "choose",
    "repeats",
    "psi",
    "spike",
    "prior_inclusion",
    "draws",
    "kappa",
    "n_factors",
    "pcs",
    "date",
    "asset",
    "n_tests",
    "names",
    "alternative",
    "sharpe_variance",
    "factor_sharpe_ratio",
    "n_portfolios",
    "breakpoint_stocks",
    "increasing",
}
TAIL = ["lags", "fixed_b", "dropna", "bootstrap", "rng"]
ABBREVIATIONS = {"df", "cov", "nobs", "pvalue"}
DISTRIBUTIONS = re.compile(
    r"^(F|chi2|normal|fixed-b|(weighted|standardized) chi2|conditional|(wild|block) bootstrap, \d+ draws)$"
)


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_data_arguments_are_positional_and_options_keyword_only(name: str) -> None:
    params = inspect.signature(FUNCTIONS[name]).parameters.values()
    positional = [p.name for p in params if p.kind is p.POSITIONAL_OR_KEYWORD]
    keyword = [p.name for p in params if p.kind is p.KEYWORD_ONLY]
    assert set(positional) <= DATA, positional
    assert set(keyword) <= OPTIONS, keyword
    assert all(p.default is inspect.Parameter.empty for p in params if p.name in positional)
    tail = [k for k in keyword if k in TAIL]
    assert tail == [k for k in TAIL if k in keyword], "options end with lags, fixed_b, dropna, bootstrap, rng"
    assert keyword[len(keyword) - len(tail) :] == tail


def test_panels_come_in_the_conventional_order() -> None:
    for name, fn in FUNCTIONS.items():
        args = list(inspect.signature(fn).parameters)
        if "test_assets" in args:
            assert args[0] == "test_assets" and args[1] in ("factors", "benchmarks", "factors1", "models"), (
                name
            )


def test_shared_options_have_the_conventional_defaults() -> None:
    defaults = {
        "lags": 0,
        "dropna": False,
        "bootstrap": 0,
        "fixed_b": None,
        "rng": None,
        "confidence_level": 0.95,
        "intercept": True,
    }
    for name, fn in FUNCTIONS.items():
        for p in inspect.signature(fn).parameters.values():
            bootstrapped = (name, p.name) in {  # bootstrap procedures; losses are autocorrelated, so blocks
                ("harvey_liu", "bootstrap"),
                ("romano_wolf", "bootstrap"),
                ("monotonicity_test", "bootstrap"),
                ("model_confidence_set", "bootstrap"),
                ("model_confidence_set", "lags"),
                ("beta_test", "bootstrap"),  # None: tests whose p-value comes from the bootstrap by default
                ("rank_test", "bootstrap"),
                ("hj_distance", "bootstrap"),
                ("pesaran_cd", "bootstrap"),
                ("beta_test", "fixed_b"),  # an option for the test without the bootstrap
            }
            if p.name in defaults and not bootstrapped:
                assert p.default == defaults[p.name], (name, p.name)


@pytest.mark.parametrize("name", sorted(RESULTS))
def test_result_classes_are_frozen_dataclasses_with_a_summary(name: str) -> None:
    cls = RESULTS[name]
    if name in ("Recommendation", "BetaTests"):  # tuples: one line of an AdviceResult, the tests of beta_test
        return
    assert name.endswith("Result") or name == "Evaluation"
    assert dataclasses.is_dataclass(cls) and cls.__dataclass_params__.frozen  # type: ignore[attr-defined]
    assert callable(getattr(cls, "summary", None))
    for field in dataclasses.fields(cls):
        words = field.name.split("_")
        assert field.name == field.name.lower(), field.name
        if field.name in FUNCTIONS:  # holds that function's result
            continue
        short = [w for w in words if len(w) <= 2 and w not in {"k0", "k", "n", "to"}]
        assert set(short) <= ABBREVIATIONS, field.name


def _results() -> list[apt.TestResult]:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((240, 6))
    return [
        apt.grs(r, f),
        apt.grs(r, f, robust=True, lags=2),
        apt.csrt(r, f),
        apt.csrt(r, f, robust=True, lags=2),
        apt.pesaran_yamagata(r, f),
        apt.fan_liao_yao(r, f).test,
        apt.fan_liao_yao(r, f).wald,
        apt.pesaran_cd(r, f),
        apt.huberman_kandel(r, f),
        apt.kempf_memmel(r, f),
        *apt.step_down(r, f),
        *apt.beta_test(r, f),
        *apt.beta_test(r, f, robust=True),
        *apt.beta_test(r, f, null="equal"),
        *apt.beta_test(r, f, null="equal", robust=True),
        *apt.beta_test(r, f, robust=True, bootstrap=99, rng=0),
        apt.rank_test(r, f),
        apt.rank_test(r, f, bootstrap=99, rng=0),
        apt.premia_test(r, f, [0.005, 0.005]),
        *(
            apt.premia_test(r, f, [0.005, 0.005], method=m, factor_means="fixed")
            for m in ["grs_far", "gls_lm", "jgls", "fm_lm", "jfm"]
        ),
        apt.premia_test(r, f[:, :1], [0.005], method="clr", factor_means="fixed"),
        apt.hj_distance(1 + r, f).test,
        apt.hj_distance(1 + r, f, bootstrap=99, rng=0).test,
        apt.sdf_gmm(r, f).test,
        apt.sharpe_test(r[:, 0], r[:, 1]),
        apt.rsquared_value_test(r, f),
        apt.rsquared_value_test(r, f, null="zero"),
        apt.fama_macbeth(r, f).wald_test(),
        *apt.four_split(r, f, bootstrap=99, rng=0).traded_premia_test(),
        *apt.traded_premia_test(r, f),
    ]


def test_test_results_use_the_conventional_labels() -> None:
    for res in _results():
        assert DISTRIBUTIONS.match(res.distribution), res.distribution
        assert res.name[0].isupper(), res.name
        assert res.null and res.null.isascii(), res.null
        assert isinstance(res.statistic, float) and isinstance(res.pvalue, float)
        assert all(isinstance(d, int | float) for d in res.df)
        assert (res.df == ()) == (
            res.distribution in {"normal", "conditional"} or "bootstrap" in res.distribution
        )


@pytest.mark.parametrize(
    "name", sorted(n for n, f in FUNCTIONS.items() if "dropna" in str(inspect.signature(f)))
)
@pytest.mark.filterwarnings("ignore:lags='andrews' has no fixed-b")
def test_every_result_records_its_sample_and_lags(name: str) -> None:
    if name == "premia_confidence_set":  # returns an array
        return
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((250, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 24)) + 0.02 * rng.standard_normal((250, 24))
    data = {"test_assets": r, "factors": f, "benchmarks": f, "factors1": f[:, :1], "factors2": f[:, 1:]}
    data |= {"returns": r[:, :1], "returns1": r[:, :1], "returns2": r[:, 1:2], "risk_premia": [0.005, 0.005]}
    data["models"] = {"small": f[:, :1], "both": f}
    data["losses"] = r  # 24 models
    data["n_trials"] = 10
    if name == "monotonicity_test":
        data["returns"] = r[:, :2]
    if name == "premia_interval":
        data["factors"] = f[:, :1]
    if name == "feng_giglio_xiu":
        data["factors"], data["controls"] = f[:, :1], f[:, 1:]
    for x in (r, f):
        x[:10, 0] = x[10:13, 1] = np.nan
    if "hj" in name:
        data["test_assets"] = 1 + r
    params = inspect.signature(FUNCTIONS[name]).parameters
    args = [data[p.name] for p in params.values() if p.default is p.empty]
    robust = {"robust": True} if "robust" in params else {}
    lags = {"lags": 2} if "lags" in params else {}
    traded = {"traded": True} if "traded" in params else {}
    res = FUNCTIONS[name](*args, dropna=True, **robust, **lags, **traded)
    for x in res if isinstance(res, tuple) else [res]:
        dropped = (
            10 if name in ("sharpe_ratio", "deflated_sharpe", "kozak_nagel_santosh") else 13
        )  # one panel
        assert np.all(x.nobs == 250 - dropped) and np.all(x.n_dropped == dropped)
        if hasattr(x, "lags"):
            assert np.all(x.lags == lags.get("lags"))
        assert "dropped" in str(x) or name == "sharpe_ratio"
        test = getattr(x, "test", None)
        if test is not None and name != "omitted_factor_check":  # its test uses half the sample
            assert (test.nobs, test.n_dropped, test.lags) == (x.nobs, x.n_dropped, x.lags)
    if lags and name not in (
        "harvey_liu",
        "model_confidence_set",
        "monotonicity_test",
        "romano_wolf",
        "characteristic_premia",
        "giglio_liao_xiu",
    ):  # "auto" is replaced by the number it chose; these take lags as a block length or an order
        auto = FUNCTIONS[name](*args, dropna=True, **robust, lags="auto")
        for x in auto if isinstance(auto, tuple) else [auto]:
            several = name in ("compare_models", "evaluate", "hj_factor_selection")  # each fit its own
            assert x.lags == "auto" if several else np.all(np.asarray(x.lags) >= 0)
        andrews = FUNCTIONS[name](*args, dropna=True, **robust, lags="andrews")
        for x in andrews if isinstance(andrews, tuple) else [andrews]:
            assert x.lags == "andrews"


def test_every_public_name_is_documented_in_the_api_reference() -> None:
    api = (Path(__file__).parents[1] / "docs" / "api.md").read_text(encoding="utf-8")
    missing = [n for n in apt.__all__ if n != "SE_TYPES" and f"::: aptests.{n}\n" not in api + "\n"]
    assert not missing


def test_markdown_files_have_no_runs_of_blank_lines() -> None:
    root = Path(__file__).parents[1]
    for path in [*root.glob("*.md"), *(root / "docs").rglob("*.md")]:
        text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
        prose = re.sub(r"^```python\n.*?^```$", "code", text, flags=re.S | re.M)  # code has them
        assert "\n\n\n" not in prose and "\r" not in text, path.name


def test_dir_lists_the_public_names_only_and_submodules_can_still_be_reached() -> None:
    assert dir(apt) == sorted(apt.__all__)
    assert inspect.ismodule(apt.sharpe) and apt.__version__


def test_every_public_function_has_a_one_sentence_summary() -> None:
    for name, fn in FUNCTIONS.items():
        first = (fn.__doc__ or "").strip().splitlines()[0]
        assert first.endswith(".") and len(first) <= 110, name


def test_the_version_has_one_source_and_the_citation_file_matches_it() -> None:
    import tomllib

    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert apt.__version__ == version  # fails on a stale editable install too: reinstall
    assert f"version: {version}" in (root / "CITATION.cff").read_text(encoding="utf-8").splitlines()


def test_the_modules_import_only_from_layers_below_them() -> None:
    """No cycles, and none hidden in a function: each module can be read and tested on its own."""
    import ast
    from graphlib import TopologicalSorter

    graph: dict[str, set[str]] = {}
    for path in Path(apt.__file__).parent.glob("*.py"):
        nodes = [
            n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.ImportFrom)
        ]
        names = {n.module or a.name for n in nodes if n.level for a in n.names}
        graph[path.stem] = names - {"__version__"}
    TopologicalSorter(graph).prepare()  # raises CycleError


def test_results_cannot_be_written_to_and_do_not_share_the_package_s_own_arrays() -> None:
    """Writing to the grid of kozak_nagel_santosh changed the estimates of every later call."""
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((240, 8))
    kns, fm = apt.kozak_nagel_santosh(r), apt.fama_macbeth(r, f)
    for array in (kns.kappa_grid, fm.risk_premia, fm.cov["robust"]):
        with pytest.raises(ValueError, match="read-only"):
            array[:] = 0.0
    factors = f.copy()
    apt.compare_models(r, {"all": factors})
    factors[0] = 0.0  # the caller's own arrays stay theirs
    advice = apt.advise(r, f, traded=True)
    before = advice.run()["fama_macbeth"]
    r[:] = 0.0
    assert advice.run()["fama_macbeth"] == before and len(repr(advice)) < 4000
