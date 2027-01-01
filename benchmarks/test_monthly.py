"""The calls most analyses make, on 50 years of monthly returns of 25 portfolios and 3 factors.

Measured with CodSpeed's CPU simulation on every pull request:
``pytest benchmarks/test_monthly.py --codspeed``.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import aptests as apt

_spec = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).parents[1] / "scripts" / "benchmark.py"
)
assert _spec is not None and _spec.loader is not None
_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_script)

R, F = _script.panel(600, 25)
GROSS = 1 + R

CALLS: dict[str, Callable[[], Any]] = {
    "grs": lambda: apt.grs(R, F),
    "grs_robust": lambda: apt.grs(R, F, robust=True, lags=6),
    "kan_zhou_f1": lambda: apt.kan_zhou_f1(R, F),
    "huberman_kandel_robust": lambda: apt.huberman_kandel(R, F, robust=True),
    "pesaran_yamagata": lambda: apt.pesaran_yamagata(R, F),
    "alphas": lambda: apt.alphas(R, F),
    "fama_macbeth_every_std_error": lambda: [apt.fama_macbeth(R, F).std_errors(k) for k in apt.SE_TYPES],
    "giglio_xiu": lambda: apt.giglio_xiu(R, F),
    "sdf_gmm": lambda: apt.sdf_gmm(R, F),
    "hj_distance": lambda: apt.hj_distance(GROSS, F, rng=0),
    "beta_test": lambda: apt.beta_test(R, F),
    "rank_test": lambda: apt.rank_test(R, F),
    "compare_models": lambda: apt.compare_models(R, {"capm": F[:, :1], "three": F}),
    "romano_wolf": lambda: apt.romano_wolf(R, F, rng=0),
    "sharpe_test": lambda: apt.sharpe_test(R[:, 0], R[:, 1]),
    "check_data": lambda: apt.check_data(R, F),
    "evaluate": lambda: apt.evaluate(R, F),
}


@pytest.mark.parametrize("name", CALLS)
def test_monthly(benchmark: Any, name: str) -> None:
    assert benchmark(CALLS[name]) is not None
