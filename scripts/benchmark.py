"""Speed and memory of the slower functions, each judged like a LeetCode problem.

    python scripts/benchmark.py                  every problem
    python scripts/benchmark.py advise lasso     the problems with one of these words in their name
    python scripts/benchmark.py --history        best and latest run of each problem, by version
    python scripts/benchmark.py --set-limits     take this run as the new standard

Verdicts: Wrong Answer (the number is not the one kept), Time Limit Exceeded (more than ``TIME`` times the
kept time, three times in a row), Memory Limit Exceeded (more than ``MEMORY`` times the kept peak), else
Accepted. The standard is in scripts/benchmark_limits.json. Every run is added to logs/benchmark.jsonl (not
in the repository). Times are judged in units of a fixed calculation timed beside each problem, so that a
slow or busy machine is not a failure.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time
import tracemalloc
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np

import aptests as apt
from aptests import _fixed_b

ROOT = Path(__file__).resolve().parents[1]
LIMITS = ROOT / "scripts" / "benchmark_limits.json"
LOG = Path(os.environ.get("APTESTS_BENCHMARK_LOG", ROOT / "logs" / "benchmark.jsonl"))
TIME = float(os.environ.get("APTESTS_TIME_LIMIT", "2"))
MEMORY = 1.25


def panel(t: int, n: int, k: int = 3, autocorrelation: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Made-up excess returns of ``n`` assets and ``k`` factors, always the same."""
    rng = np.random.default_rng(0)
    e = 0.03 * rng.standard_normal((t, n))
    for i in range(1, t if autocorrelation else 0):
        e[i] += autocorrelation * e[i - 1]
    f = 0.005 + 0.04 * rng.standard_normal((t, k))
    return f @ rng.uniform(0.3, 1.4, (k, n)) + e, f


# Each problem makes its data, which is not timed, and returns the call, whose result is one number.
def advise_daily() -> Callable[[], float]:
    r, f = panel(15_000, 25, autocorrelation=0.15)
    return lambda: float(len(apt.advise(r, f, traded=True).recommendations))


def beta_test_bootstrap_daily() -> Callable[[], float]:
    r, f = panel(15_000, 25)
    return lambda: apt.beta_test(r, f, robust=True, lags=5, bootstrap=199, rng=0)[0].statistic


def beta_test_bootstrap_200_assets() -> Callable[[], float]:
    r, f = panel(600, 200)
    return lambda: apt.beta_test(r, f, robust=True, bootstrap=199, rng=0)[0].statistic


def rank_test_bootstrap() -> Callable[[], float]:
    r, f = panel(600, 100)
    return lambda: apt.rank_test(r, f, bootstrap=199, rng=0).statistic


def fama_macbeth_bootstrap_daily() -> Callable[[], float]:
    r, f = panel(15_000, 25)
    return lambda: float(apt.fama_macbeth(r, f, lags=5, bootstrap=499, rng=0).std_errors("bootstrap")[1])


def leave_out() -> Callable[[], float]:
    r, f = panel(600, 100)
    return lambda: float(apt.leave_out(r, f).left_out["asset_99"].risk_premia[1])


def harvey_liu() -> Callable[[], float]:
    r, f = panel(600, 100, 12)
    return lambda: float(apt.harvey_liu(r, f, bootstrap=499, rng=0).pvalues[0])


def feng_giglio_xiu_lasso() -> Callable[[], float]:
    r, f = panel(480, 100, 31)
    return lambda: float(apt.feng_giglio_xiu(r, f[:, :1], f[:, 1:], repeats=5, rng=0).params[0])


def kozak_nagel_santosh_lasso() -> Callable[[], float]:
    r, _ = panel(600, 40)
    return lambda: apt.kozak_nagel_santosh(r, n_factors=5).rsquared


def supervised_pca() -> Callable[[], float]:
    r, f = panel(240, 500)
    return lambda: float(apt.supervised_pca(r, f).risk_premia[1])


def bayesian_factor_selection() -> Callable[[], float]:
    r, f = panel(600, 50)
    return lambda: float(apt.bryzgalova_huang_julliard(r, f, draws=2_000, rng=0).risk_prices[0])


def harvey_liu_daily() -> Callable[[], float]:
    r, f = panel(15_000, 25, 15)
    return lambda: float(apt.harvey_liu(r, f, bootstrap=199, rng=0).pvalues[0])


def feng_giglio_xiu_daily() -> Callable[[], float]:
    r, f = panel(15_000, 25, 13)
    return lambda: float(apt.feng_giglio_xiu(r, f[:, :1], f[:, 1:], rng=0).params[0])


def premia_interval_daily() -> Callable[[], float]:
    r, f = panel(15_000, 25, 1)
    return lambda: float(apt.premia_interval(r, f, lags="auto").intervals[0, 1])


def out_of_sample_daily() -> Callable[[], float]:
    r, f = panel(15_000, 25)
    return lambda: float(apt.out_of_sample(r, {"one": f[:, :1], "all": f}).sharpe_ratios[1])


def four_split_bootstrap_daily() -> Callable[[], float]:
    r, f = panel(15_000, 25)
    return lambda: float(apt.four_split(r, f, bootstrap=199, rng=0).std_errors("bootstrap")[0])


def simple_tests_daily() -> Callable[[], float]:
    r, f = panel(15_000, 25)
    return lambda: apt.grs(r, f).statistic + float(apt.fama_macbeth(r, f).risk_premia[1])


def fixed_b_first_call() -> Callable[[], float]:
    r, f = panel(600, 60)

    def call() -> float:
        _fixed_b._q.cache_clear()
        return apt.grs(r, f, robust=True, lags=6, fixed_b=True).pvalue

    return call


def romano_wolf_500_signals() -> Callable[[], float]:
    r, f = panel(600, 500)
    return lambda: float(apt.romano_wolf(r, f, rng=0).tstats[0])


def model_confidence_set_daily() -> Callable[[], float]:
    r, _ = panel(15_000, 6)
    return lambda: float(apt.model_confidence_set(r**2, rng=0).pvalues[0])


def characteristic_premia_1000_stocks() -> Callable[[], float]:
    r, _ = panel(360, 1_000)
    c = np.random.default_rng(1).standard_normal((360, 1_000, 5))
    return lambda: float(apt.characteristic_premia(r, c).premia[1])


def check_data_daily() -> Callable[[], float]:
    r, f = panel(15_000, 25)
    return lambda: float(apt.check_data(r, f).means[0])


def evaluate_daily() -> Callable[[], float]:
    r, f = panel(15_000, 25)
    return lambda: float(getattr(apt.evaluate(r, f).grs, "statistic", np.nan))


PROBLEMS = {
    f.__name__: f
    for f in (
        advise_daily,
        beta_test_bootstrap_daily,
        beta_test_bootstrap_200_assets,
        rank_test_bootstrap,
        fama_macbeth_bootstrap_daily,
        leave_out,
        harvey_liu,
        harvey_liu_daily,
        feng_giglio_xiu_lasso,
        feng_giglio_xiu_daily,
        premia_interval_daily,
        out_of_sample_daily,
        four_split_bootstrap_daily,
        simple_tests_daily,
        kozak_nagel_santosh_lasso,
        supervised_pca,
        bayesian_factor_selection,
        fixed_b_first_call,
        romano_wolf_500_signals,
        model_confidence_set_daily,
        characteristic_premia_1000_stocks,
        check_data_daily,
        evaluate_daily,
    )
}


def _yardstick() -> float:
    """Seconds for a fixed mix of what the package does: matrix products, small solves and Python steps."""
    a = np.random.default_rng(0).standard_normal((400, 400))
    small = a[:30, :30] + 30 * np.eye(30)
    start = time.perf_counter()
    for _ in range(4):
        a.T @ a
    for _ in range(1_500):
        np.linalg.solve(small, small[0])
    return time.perf_counter() - start


def measure(name: str) -> dict[str, float]:
    """The answer, seconds (the best of three runs or more), time in yardsticks and peak memory in MB."""
    warnings.simplefilter("ignore")
    call = PROBLEMS[name]()
    call()  # the first call also loads SciPy's modules
    seconds, yard, started = [], [_yardstick()], time.perf_counter()
    while len(seconds) < 3 or (time.perf_counter() - started < 1 and len(seconds) < 20):
        start = time.perf_counter()
        answer = call()
        seconds.append(time.perf_counter() - start)
        yard.append(_yardstick())
    tracemalloc.start()
    call()
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    return {"answer": answer, "seconds": min(seconds), "time": min(seconds) / min(yard), "memory": peak}


def judge(run: dict[str, float], kept: dict[str, float] | None) -> str:
    if kept is None:
        return "No limit yet"
    if not np.isclose(run["answer"], kept["answer"], rtol=1e-6, atol=1e-12):
        return "Wrong Answer"
    if run["time"] > TIME * kept["time"]:
        return "Time Limit Exceeded"
    if run["memory"] > MEMORY * kept["memory"] + 1:
        return "Memory Limit Exceeded"
    return "Accepted"


def attempt(name: str) -> dict[str, float]:
    """``measure`` in a process of its own, with one thread."""
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    done = subprocess.run(
        [sys.executable, __file__, "--one", name], env=env, capture_output=True, text=True, check=False
    )
    if done.returncode:
        raise RuntimeError(done.stderr.strip().splitlines()[-1])
    run: dict[str, float] = json.loads(done.stdout)
    return run


def _beats(value: float, earlier: list[float]) -> str:
    return f"beats {100 * np.mean([value < x for x in earlier]):.0f}%" if earlier else "first run"


def _log() -> list[dict]:
    return [json.loads(x) for x in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []


def _commit() -> str:
    source = Path(apt.__file__).parent
    done = subprocess.run(
        ["git", "describe", "--always", "--dirty"], cwd=source, capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


def history() -> None:
    runs = _log()
    for name in PROBLEMS:
        mine = [r for r in runs if r["problem"] == name]
        if not mine:
            continue
        print(f"\n{name}")
        for version in dict.fromkeys(r["version"] for r in mine):
            of = [r for r in mine if r["version"] == version]
            best, last = min(r["seconds"] for r in of), of[-1]
            print(
                f"  {version:12s} {len(of):3d} runs   best {best:8.3f} s   latest {last['seconds']:8.3f} s "
                f"{last['memory']:7.0f} MB   {last['verdict']}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Judge the speed and memory of aptests.")
    parser.add_argument("words", nargs="*", help="only problems whose name holds one of these")
    parser.add_argument("--history", action="store_true", help="show the logged runs by version")
    parser.add_argument("--set-limits", action="store_true", help="keep this run as the standard")
    parser.add_argument("--one", help=argparse.SUPPRESS)  # a problem on its own, in a process of its own
    args = parser.parse_args()
    if args.one:
        print(json.dumps(measure(args.one)))
        return 0
    if args.history:
        history()
        return 0
    limits = json.loads(LIMITS.read_text(encoding="utf-8")) if LIMITS.exists() else {}
    machine = f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores"
    earlier = [r for r in _log() if r["machine"] == machine]
    stamp = {
        "when": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "version": apt.__version__,
        "commit": _commit(),
        "machine": machine,
        "numpy": np.__version__,
    }
    names = [n for n in PROBLEMS if not args.words or any(w in n for w in args.words)]
    if not names:
        parser.error(
            f"no problem with {' or '.join(args.words)} in its name; there are {', '.join(PROBLEMS)}"
        )
    print(f"aptests {apt.__version__} ({stamp['commit']}), {machine}\n")
    failed = 0
    LOG.parent.mkdir(exist_ok=True)
    for name in names:
        try:
            run = attempt(name)
            for _ in range(2):  # another program can take the processor for a while
                if judge(run, limits.get(name)) == "Time Limit Exceeded":
                    run = min(run, attempt(name), key=lambda r: r["time"])
        except RuntimeError as err:
            print(f"{name:36s} Runtime Error\n{err}")
            failed += 1
            continue
        verdict = judge(run, limits.get(name))
        failed += verdict not in ("Accepted", "No limit yet")
        rank = _beats(run["time"], [r["time"] for r in earlier if r["problem"] == name])
        cost = f"{run['seconds']:7.3f} s ({rank})   {run['memory']:5.0f} MB"
        print(f"{name:36s} {verdict:22s} {cost}", flush=True)
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"problem": name, "verdict": verdict, **run, **stamp}) + "\n")
        if args.set_limits:
            limits[name] = {k: float(f"{run[k]:.10g}") for k in ("answer", "time", "memory")}
    if args.set_limits:
        LIMITS.write_text(json.dumps(limits, indent=1) + "\n", encoding="utf-8")
    print(f"\n{len(names) - failed} of {len(names)} accepted; logged in {LOG}")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
