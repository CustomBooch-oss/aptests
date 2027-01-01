from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "validation.py"
BENCHMARK = ROOT / "scripts" / "benchmark.py"
CHECKS = re.findall(r"^    (\w+),$", SCRIPT.read_text(encoding="utf-8").split("CHECKS = (")[1], re.M)
DOWNLOADS = {"four_split_rates", "french_portfolio_rates"}  # calibrated to Kenneth French's data
SLOW = {"jackknife_convergence", "gkr_selection"}  # no number of samples to turn down


@pytest.mark.parametrize("name", [c for c in CHECKS if c not in DOWNLOADS | SLOW])
def test_every_simulation_behind_the_published_figures_runs(name: str) -> None:
    env = os.environ | {"APTESTS_REPS": "2", "APTESTS_WORKERS": "1", "PYTHONWARNINGS": "ignore"}
    done = subprocess.run(
        [sys.executable, str(SCRIPT), name], env=env, capture_output=True, text=True, check=False, timeout=300
    )
    assert "Traceback" not in done.stderr and "checks" in done.stdout, done.stderr[-2000:]


def test_the_benchmark_judges_a_problem_and_logs_the_run(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "benchmark.jsonl"
    env = os.environ | {"APTESTS_BENCHMARK_LOG": str(log), "APTESTS_TIME_LIMIT": "1000"}
    for args, expected in (
        (["supervised_pca"], "Accepted"),
        (["--history"], "1 runs"),
        (["no_such"], "no problem"),
    ):
        done = subprocess.run(
            [sys.executable, str(BENCHMARK), *args], env=env, capture_output=True, text=True, check=False
        )
        assert expected in done.stdout + done.stderr, done.stderr[-2000:]
    (run,) = map(json.loads, log.read_text(encoding="utf-8").splitlines())
    assert run["problem"] == "supervised_pca" and run["seconds"] > 0 and run["memory"] > 0


def test_the_benchmark_has_a_standard_for_every_problem_and_a_verdict_for_every_fault() -> None:
    spec = importlib.util.spec_from_file_location("benchmark", BENCHMARK)
    assert spec is not None and spec.loader is not None
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    assert set(json.loads(benchmark.LIMITS.read_text(encoding="utf-8"))) == set(benchmark.PROBLEMS)
    kept = {"answer": 2.0, "time": 10.0, "memory": 100.0}
    for change, verdict in (
        ({}, "Accepted"),
        ({"answer": 2.001}, "Wrong Answer"),
        ({"time": 10 * benchmark.TIME + 1}, "Time Limit Exceeded"),
        ({"memory": 200.0}, "Memory Limit Exceeded"),
    ):
        assert benchmark.judge(kept | change, kept) == verdict


def test_the_weekly_workflow_runs_every_simulation() -> None:
    weekly = (ROOT / ".github" / "workflows" / "weekly.yml").read_text(encoding="utf-8")
    assert sorted(re.findall(r"^          - (\w+)$", weekly, re.M)) == sorted(CHECKS)


def test_the_docs_site_is_built_with_the_versions_in_pyproject() -> None:
    pinned = (ROOT / ".github" / "requirements" / "docs.txt").read_text(encoding="utf-8")
    group = re.search(r"^docs = \[(.*)\]$", (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    assert group is not None
    for name, version in re.findall(r'"([\w-]+)[^"=]*==([^"]+)"', group[1]):
        assert f"\n{name}=={version} " in pinned, f"{name}: write docs.txt again, as RELEASING.md says"


def test_every_module_belongs_to_one_component_on_codecov() -> None:
    root = Path(__file__).parents[1]
    listed = re.findall(r"src/aptests/(\w+\.py)", (root / "codecov.yml").read_text(encoding="utf-8"))
    modules = {p.name for p in (root / "src" / "aptests").glob("*.py")} - {"__init__.py", "__main__.py"}
    assert sorted(listed) == sorted(modules)
