"""Compare aptests with answers from outside the project, and write the comparisons as a table.

    python scripts/outside_checks.py    # prints the table; exit code 1 if a row does not match

1. NIST's certified regressions, downloaded and checked against their SHA-256. For one asset the GRS
   statistic is the squared t-statistic of the intercept. Each column is divided by its largest value,
   which does not change it.
2. The files that scripts/*_reference.R write, if those were run before, against the files in the
   repository.
3. The tests that compare aptests with R, linearmodels and statsmodels, with the difference that came
   closest to its limit in each.

.github/workflows/outside-checks.yml runs the R scripts and this one every week.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
import warnings
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import aptests as apt

ROOT = Path(__file__).parents[1]
NIST = "https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/"
# The SHA-256 of each file, and the relative difference allowed or why aptests refuses the data.
# The Wampler and Filip regressors are powers of one variable, made to be hard for a computer.
DATASETS: dict[str, tuple[str, float | str]] = {
    "Norris": ("5ab6906c68a9c4b2eb1661c0cd7d2a09f5a469a6d4e05b6b691f190f5f7b944f", 1e-10),
    "Pontius": ("de60baa5dc66fd804f9316f895bc5aa2b8f791c09d1ecc1ec39f8b199b8c15c7", 1e-10),
    "Longley": ("fc4b0c824f8f0b834eb8e7d1c4c7e0b3cebdd7987bcb085e8f5e1007582480ea", 1e-10),
    "Wampler1": ("8bcd6f00dbe8c307ebc5c971e12b950eb3cdb75afbc2b38573082b5fcb0d7fbc", "exact combination"),
    "Wampler2": ("01ba5f08b5b9f84431f3754216e006939a80264a1caa69fe08b3cbc543f9ee3e", "exact combination"),
    "Wampler3": ("c5b025f6ebf0365de92d80e478ad826b01a6dfdafb71964ea8bae7eec993ce53", 1e-7),
    "Wampler4": ("dcff32075a52ecf31af70dad340776237544b1a29b5034a40f8b3e6b607cf9c1", 1e-6),
    "Wampler5": ("c4e260a6638db61287bfea75a2dd3b324c86c5d40931ddc6d8fab0c0305ffa39", 1e-4),
    "Filip": ("403b34689e401d915cb28bd69311d3ca5c3007d88d3b670b00e3203042315072", "collinear"),
}
# The R scripts write numbers that can differ in the last digits between computers.
SAVED = 1e-8
TESTS = {
    "spantest": [
        "test_spanning.py::test_grs_matches_r_spantest",
        "test_spanning.py::test_pesaran_yamagata_matches_r_spantest",
    ],
    "plm": ["test_spanning.py::test_pesaran_cd_matches_r_plm"],
    "pwr": ["test_spanning.py::test_grs_power_matches_r_pwr"],
    "fixest": ["test_identification.py::test_rank_test_with_as_many_assets_as_factors_matches_r_fixest"],
    "sandwich": ["test_two_pass.py::test_long_run_covariances_with_automatic_lags_match_r_sandwich"],
    "sharpe": ["test_sharpe.py::test_sharpe_ratio_and_deflated_sharpe_match_r"],
    "linearmodels": [
        "test_two_pass.py::test_point_estimates_and_errors_match_linearmodels",
        "test_two_pass.py::test_unbalanced_fama_macbeth_matches_linearmodels",
        "test_two_pass.py::test_leave_out_matches_linearmodels_without_the_assets",
        "test_characteristics.py::test_characteristic_premia_equal_an_independent_version_and_linearmodels",
        "test_identification.py::test_premia_test_equals_a_wald_test_on_the_joint_covariance_of_linearmodels",
    ],
    "statsmodels": [
        "test_spanning.py::test_alphas_match_statsmodels_ols_and_hac_regressions_asset_by_asset",
        "test_spanning.py::test_spanning_tests_equal_the_regressions_of_statsmodels",
        "test_spanning.py::test_robust_huberman_kandel_matches_the_statsmodels_wald_test_for_one_asset",
        "test_identification.py::test_robust_beta_test_for_one_asset_matches_statsmodels_wald",
        "test_multiple.py::test_adjusted_pvalues_match_statsmodels",
    ],
}

Row = tuple[str, str, str, str, bool]  # what, against, largest difference, allowed, match


def nist(name: str) -> Row:
    sha, allowed = DATASETS[name]
    # NIST refuses the name that Python gives by default
    request = urllib.request.Request(f"{NIST}{name}.dat", headers={"User-Agent": "aptests-outside-checks"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        raw = reply.read()
    if hashlib.sha256(raw).hexdigest() != sha:
        return f"`grs`, {name}", "NIST", "the file has changed", "", False
    lines = raw.decode("ascii").splitlines()
    found = re.search(r"Data\s+\(lines\s+(\d+) to\s+(\d+)\)", "\n".join(lines[:12]))
    assert found is not None
    data = np.array([line.split() for line in lines[int(found[1]) - 1 : int(found[2])]], dtype=float)
    certified = np.array(
        [line.split()[1:3] for line in lines if re.match(r"\s+B\d+\s+\S", line)], dtype=float
    )
    y, x = data[:, :1], data[:, 1:]
    if x.shape[1] < len(certified) - 1:  # a polynomial in one variable
        x = x ** np.arange(1, len(certified))
    # the largest value is 0.1, as in returns
    y, x = (0.1 * a / np.abs(a).max(axis=0) for a in (y, x))
    what = f"`grs`, {name} ({len(y)} observations, slopes: {x.shape[1]})"
    try:
        statistic = apt.grs(y, x).statistic
    except ValueError as error:
        return what, "NIST", f"refused: {error}", "", isinstance(allowed, str) and allowed in str(error)
    if isinstance(allowed, str):
        return what, "NIST", "not refused", allowed, False
    expected = (certified[0, 0] / certified[0, 1]) ** 2
    difference = abs(statistic / expected - 1)
    return what, "NIST", f"{difference:.1e}", f"{allowed:.0e}", bool(difference <= allowed)


def numbers(value: Any) -> list[float]:
    if isinstance(value, dict):
        value = [v for k, v in value.items() if k != "_provenance"]
    return (
        [x for v in value for x in numbers(v)]
        if isinstance(value, list)
        else [value] * (not isinstance(value, str))
    )


def saved(name: str) -> tuple[str, Row]:
    """The source with its versions, and its results here against those in the repository."""
    path = f"tests/data/{name}_reference.json"
    now = json.loads((ROOT / path).read_text(encoding="utf-8"))
    show = ["git", "show", f"HEAD:{path}"]
    before = json.loads(subprocess.run(show, cwd=ROOT, capture_output=True, check=True, text=True).stdout)
    made = now["_provenance"]
    source = ", ".join(f"{k} {v}" for k, v in made.items() if k != "generated")
    if now == before:  # in the workflow that means that the R script did not run
        return source, (
            f"`scripts/{name}_reference.R`",
            "the repository",
            "not run",
            "",
            "CI" not in os.environ,
        )
    a, b = np.array(numbers(now)), np.array(numbers(before))
    what = f"`scripts/{name}_reference.R`, run on {made['generated']}"
    if a.shape != b.shape or not a.size:
        return source, (what, "the repository", f"{a.size} values, not {b.size}", "", False)
    worst = float((np.abs(a - b) / np.maximum(np.abs(b), 1e-12)).max())
    return source, (what, "the repository", f"{worst:.1e}", f"{SAVED:.0e}", worst <= SAVED)


class Recorder:
    """A pytest plugin that keeps, for each test, the comparison that came closest to its limit."""

    def __init__(self) -> None:
        self.test = ""
        self.closest: dict[str, tuple[float, float, float]] = {}  # share of the limit, difference, limit
        self.failed: set[str] = set()
        self.ran: set[str] = set()

    def pytest_runtest_setup(self, item: Any) -> None:
        self.test = item.nodeid.split("[")[0].split("/")[-1]

    def pytest_runtest_logreport(self, report: Any) -> None:
        test = report.nodeid.split("[")[0].split("/")[-1]
        if report.when == "call" and report.passed:
            self.ran.add(test)
        elif not report.passed:  # a skipped test compares nothing
            self.failed.add(test)

    def note(self, actual: Any, expected: Any, rel: float, absolute: float) -> None:
        a, b = np.broadcast_arrays(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float))
        limit = np.maximum(rel * np.abs(b), absolute)
        ok = np.isfinite(a) & np.isfinite(b) & (limit > 0)
        if ok.any():
            share = np.where(ok, np.abs(a - b) / np.where(ok, limit, 1), 0)
            i = int(share.argmax())
            scale = max(abs(float(b.flat[i])), 1e-300)
            new = (
                float(share.flat[i]),
                float(abs(a.flat[i] - b.flat[i])) / scale,
                float(limit.flat[i]) / scale,
            )
            self.closest[self.test] = max(new, self.closest.get(self.test, (-1.0, 0.0, 0.0)))

    def run(self, tests: list[str]) -> None:
        approx, allclose = pytest.approx, np.testing.assert_allclose

        def noted_approx(expected: Any, rel: Any = None, abs: Any = None, nan_ok: bool = False) -> Any:
            out = approx(expected, rel=rel, abs=abs, nan_ok=nan_ok)
            kind = type(out)

            def equal(this: Any, actual: Any) -> Any:
                given = 1e-6 if rel is None and abs is None else rel or 0.0
                self.note(actual, expected, given, 1e-12 if abs is None else abs)
                return kind.__eq__(this, actual)

            out.__class__ = type(kind.__name__, (kind,), {"__eq__": equal, "__hash__": None})
            return out

        def noted_allclose(
            actual: Any, desired: Any, rtol: float = 1e-7, atol: float = 0, **options: Any
        ) -> None:
            self.note(actual, desired, rtol, atol)
            allclose(actual, desired, rtol=rtol, atol=atol, **options)

        pytest.approx, np.testing.assert_allclose = noted_approx, noted_allclose
        try:
            with contextlib.redirect_stdout(sys.stderr):  # the table alone on the screen
                pytest.main(
                    ["-q", "-p", "no:cacheprovider", *(str(ROOT / "tests" / t) for t in tests)], [self]
                )
        finally:
            pytest.approx, np.testing.assert_allclose = approx, allclose


def verdict(row: Row) -> str:
    if not row[4]:
        return "**NO MATCH**"
    return "as expected" if row[2].startswith("refused") else "" if row[2] == "not run" else "match"


def main() -> int:
    warnings.simplefilter("ignore")
    rows = [nist(name) for name in DATASETS]
    sources = {name: f"{name} {version(name)}" for name in ("linearmodels", "statsmodels")}
    for name in TESTS:
        if name not in sources:
            sources[name], row = saved(name)
            rows.append(row)
    recorder = Recorder()
    recorder.run([test for tests in TESTS.values() for test in tests])
    for name, tests in TESTS.items():
        for test in tests:
            _, difference, limit = recorder.closest.get(test, (0.0, np.nan, np.nan))
            good = test in recorder.ran and test not in recorder.failed and np.isfinite(difference)
            words = test.split("::test_")[1].replace("_", " ")
            rows.append((words, sources[name], f"{difference:.1e}", f"{limit:.0e}", bool(good)))
    bad = sum(not row[-1] for row in rows)
    lines = [
        f"## aptests {version('aptests')} against outside answers: {len(rows) - bad} of {len(rows)} agree",
        "",
        f"Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {version('scipy')}, "
        f"commit {os.environ.get('GITHUB_SHA', 'not recorded')}. Differences are relative.",
        "",
        "| Comparison | Against | Difference | Allowed | |",
        "|---|---|---|---|---|",
        *(f"| {' | '.join(row[:4])} | {verdict(row)} |" for row in rows),
    ]
    text = "\n".join(lines) + "\n"
    print(text)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(text, encoding="utf-8")
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
