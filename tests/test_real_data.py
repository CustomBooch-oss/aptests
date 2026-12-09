"""Every method on real data reproduces the stored results (downloads data: set APTESTS_REAL_DATA=1)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]

pytestmark = pytest.mark.skipif(
    os.environ.get("APTESTS_REAL_DATA") != "1", reason="downloads data; set APTESTS_REAL_DATA=1 to run"
)


def test_every_method_on_french_data_reproduces_the_stored_results() -> None:
    spec = importlib.util.spec_from_file_location("real_data", ROOT / "scripts" / "real_data.py")
    assert spec and spec.loader
    real_data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(real_data)
    stored = json.loads(real_data.RESULTS.read_text(encoding="utf-8"))
    data, _, digest = real_data.load()
    rtol, atol = (1e-9, 1e-12) if digest == stored["data_sha256"] else (0.05, 1e-3)
    assert real_data.compare(real_data.results(data), stored["results"], rtol, atol) == []
