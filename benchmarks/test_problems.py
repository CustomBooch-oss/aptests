"""The slow problems of scripts/benchmark.py, which take from a tenth of a second to a few seconds each.

Measured in wall time on a CodSpeed macro runner on every pull request:
``pytest benchmarks/test_problems.py --codspeed``. The data of each problem is made before the timing starts.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

_spec = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).parents[1] / "scripts" / "benchmark.py"
)
assert _spec is not None and _spec.loader is not None
_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_script)


# scripts/benchmark.py ignores warnings too: some problems use data on which a function warns.
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", _script.PROBLEMS)
def test_problem(benchmark: Any, name: str) -> None:
    call = _script.PROBLEMS[name]()
    assert benchmark(call) is not None
