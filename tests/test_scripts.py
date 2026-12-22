from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "validation.py"
CHECKS = re.findall(r"^    (\w+),$", SCRIPT.read_text(encoding="utf-8").split("CHECKS = (")[1], re.M)
DOWNLOADS = {"four_split_rates"}  # its design is calibrated to Kenneth French's data
SLOW = {"jackknife_convergence", "gkr_selection"}  # no number of samples to turn down


@pytest.mark.parametrize("name", [c for c in CHECKS if c not in DOWNLOADS | SLOW])
def test_every_simulation_behind_the_published_figures_runs(name: str) -> None:
    env = os.environ | {"APTESTS_REPS": "2", "APTESTS_WORKERS": "1", "PYTHONWARNINGS": "ignore"}
    done = subprocess.run(
        [sys.executable, str(SCRIPT), name], env=env, capture_output=True, text=True, check=False, timeout=300
    )
    assert "Traceback" not in done.stderr and "checks" in done.stdout, done.stderr[-2000:]


def test_the_weekly_workflow_runs_every_simulation() -> None:
    weekly = (ROOT / ".github" / "workflows" / "weekly.yml").read_text(encoding="utf-8")
    assert sorted(re.findall(r"^          - (\w+)$", weekly, re.M)) == sorted(CHECKS)
