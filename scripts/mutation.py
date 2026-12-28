"""Plants one small error at a time in a copy of the code and runs the tests that reach it.

    python scripts/mutation.py                       every module that computes something
    python scripts/mutation.py two_pass sharpe       these modules
    python scripts/mutation.py --sample 300          300 errors drawn at random
    python scripts/mutation.py --report              the errors no test noticed

An error swaps an operator or a comparison, drops a sign or a "not", fixes a condition to True or False or
changes a number. Each is run against the tests that execute its line, the fastest first, up to ``--budget``
seconds of them. One that no test notices is then tried on fresh random calls: if it moves a number, or
raises where the code did not, a test is missing. The others change nothing that these calls show, such as
which of two equal values is taken; they are worth a look, not a test each.

Everything is written to logs/mutation (not in the repository), and a run that is stopped goes on where it
was. After a change to the code or the tests, start with ``--fresh``. All modules take over two hours with 10
workers. Needs coverage besides the test requirements.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import pathlib
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, NamedTuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORK = ROOT / "logs" / "mutation"
# What prints, reads files or parses a command line has its own tests, in which few lines are arithmetic.
SKIP = {"__init__", "__main__", "_base", "_plot", "_results", "cli", "data", "report"}
MODULES = [p.stem for p in sorted((ROOT / "src" / "aptests").glob("*.py")) if p.stem not in SKIP]
TEXT = {"summary", "__str__", "_line", "_periods", "_table", "_text", "_label"}  # functions that only print
OPERATORS = {
    ast.Add: ("+", "-"),
    ast.Sub: ("-", "+"),
    ast.Mult: ("*", "/"),
    ast.Div: ("/", "*"),
    ast.Pow: ("**", "*"),
}
COMPARISONS = {
    ast.Lt: ("<", "<="),
    ast.LtE: ("<=", "<"),
    ast.Gt: (">", ">="),
    ast.GtE: (">=", ">"),
    ast.Eq: ("==", "!="),
    ast.NotEq: ("!=", "=="),
}


class Mutant(NamedTuple):
    module: str
    line: int
    start: int  # bytes into the file
    end: int
    old: str
    new: str

    @property
    def key(self) -> str:
        return f"{self.module}:{self.line}:{self.start} {self.old!r} -> {self.new!r}"


def mutants(module: str, code: bytes) -> list[Mutant]:
    """Every planted error in the source of a module."""
    begins = [0]
    for line in code.split(b"\n"):
        begins.append(begins[-1] + len(line) + 1)
    out: list[Mutant] = []

    def add(start: int, end: int, new: str) -> None:
        mutated = code[:start] + new.encode() + code[end:]
        try:
            ast.parse(mutated)
        except SyntaxError:
            return
        line = code[:start].count(b"\n") + 1
        out.append(Mutant(module, line, start, end, code[start:end].decode(), new))

    def start(node: ast.expr) -> int:
        return begins[node.lineno - 1] + node.col_offset

    def end(node: ast.expr) -> int:
        assert node.end_lineno is not None and node.end_col_offset is not None
        return begins[node.end_lineno - 1] + node.end_col_offset

    def between(left: ast.expr, right: ast.expr, old: str, new: str) -> None:
        at = code.index(old.encode(), end(left), start(right))
        add(at, at + len(old), new)

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Raise | ast.Assert | ast.JoinedStr):
            return  # messages
        if isinstance(node, ast.FunctionDef):
            if node.name not in TEXT and not node.name.endswith("_text"):
                for child in [*node.args.defaults, *node.args.kw_defaults, *node.body]:
                    if child is not None:
                        visit(child)
            return
        if isinstance(node, ast.AnnAssign):
            if node.value:
                visit(node.value)
            return
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            between(node.left, node.right, *OPERATORS[type(node.op)])
        elif isinstance(node, ast.AugAssign) and type(node.op) in OPERATORS:
            old, new = OPERATORS[type(node.op)]
            between(node.target, node.value, old + "=", new + "=")
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARISONS:
            between(node.left, node.comparators[0], *COMPARISONS[type(node.ops[0])])
        elif isinstance(node, ast.BoolOp):
            swap = ("and", "or") if isinstance(node.op, ast.And) else ("or", "and")
            between(node.values[0], node.values[1], *swap)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.Not):
            add(start(node), start(node.operand), "")
        elif isinstance(node, ast.If | ast.IfExp):
            add(start(node.test), end(node.test), "False")
            add(start(node.test), end(node.test), "True")
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value: Any = node.value
            changed = value + 1 if type(value) is int else value * 1.1 or 0.1
            add(start(node), end(node), repr(changed))
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(ast.parse(code))
    return out


# --- pytest plugin: the first run records which lines each test executes, the others run a list of tests ---
SECONDS: dict[str, float] = collections.defaultdict(float)


def pytest_configure(config: Any) -> None:
    if os.environ.get("MUTATION_COVER") and hasattr(config, "workerinput"):
        import coverage

        config.mutation = coverage.Coverage(
            data_file=str(WORK / "cover"), data_suffix=True, source_pkgs=["aptests"], config_file=False
        )
        config.mutation.start()


def pytest_collection_modifyitems(items: list[Any]) -> None:
    chosen = os.environ.get("MUTATION_TESTS")
    if chosen:
        rank = {test: i for i, test in enumerate(json.loads(pathlib.Path(chosen).read_text("utf-8")))}
        items[:] = sorted((i for i in items if i.nodeid in rank), key=lambda i: rank[i.nodeid])


def pytest_runtest_setup(item: Any) -> None:
    if hasattr(item.config, "mutation"):
        item.config.mutation.switch_context(item.nodeid)


def pytest_runtest_logreport(report: Any) -> None:
    SECONDS[report.nodeid] += report.duration


def pytest_sessionfinish(session: Any) -> None:
    if hasattr(session.config, "mutation"):
        session.config.mutation.stop()
        session.config.mutation.save()
    if os.environ.get("MUTATION_COVER") and not hasattr(session.config, "workerinput"):
        (WORK / "seconds.json").write_text(json.dumps(SECONDS), "utf-8")


# --- the runs -----------------------------------------------------------------------------------------------
def run(folder: pathlib.Path, *arguments: str, limit: float | None = None, **environment: str) -> str | None:
    """What python printed if it failed or took too long in a copy of the repository, else None."""
    paths = ["src", "tests", str(ROOT / "scripts"), os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", **environment}
    env["PYTHONPATH"] = os.pathsep.join(paths)
    try:
        done = subprocess.run(
            [sys.executable, *arguments],
            cwd=folder,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=limit,
        )
    except subprocess.TimeoutExpired:
        return "time limit"
    return done.stdout.decode("utf-8", "replace") if done.returncode else None


PYTEST = ("-m", "pytest", "-x", "-q", "-p", "mutation", "-p", "no:cacheprovider", "--tb=line")


def prepare(workers: int) -> None:
    """A copy of the repository, and the lines and seconds of every test in it."""
    import coverage

    shutil.rmtree(WORK, ignore_errors=True)
    skip = shutil.ignore_patterns(".git", "logs", "site", "dist", "__pycache__", ".*_cache", ".venv")
    shutil.copytree(ROOT, WORK / "copy", ignore=skip)
    print("the tests on the code as it is", flush=True)
    failed = run(WORK / "copy", *PYTEST, "-n", str(workers), MUTATION_COVER="1")
    if failed is not None:
        raise SystemExit(f"{failed[-3000:]}\nthe tests must pass before errors are planted")
    data = coverage.CoverageData(str(WORK / "cover"))
    for part in WORK.glob("cover.*"):
        one = coverage.CoverageData(str(part))
        one.read()
        data.update(one)
    lines = {
        pathlib.Path(file).stem: {n: tests for n, tests in data.contexts_by_lineno(file).items()}
        for file in data.measured_files()
    }
    (WORK / "lines.json").write_text(json.dumps(lines), "utf-8")
    failed = run(WORK / "copy", str(ROOT / "scripts" / "mutation.py"), "--calls", str(WORK / "calls.json"))
    if failed is not None:
        raise SystemExit(f"{failed[-3000:]}\nthe random calls failed on the code as it is")


def calls(path: pathlib.Path) -> bool:
    """Writes the numbers of fresh random calls, or says whether they are still those that were written."""
    import test_random_calls as t

    kept = json.loads(path.read_text("utf-8")) if path.exists() else None
    now: dict[str, Any] = {}
    for seed in range(100_000, 100_012):
        for name in t.NAMES:
            rng = t.np.random.default_rng([seed, *name.encode()])
            r, f = t._panel(rng)
            label = f"{name} {seed}"
            try:
                now[label] = t._digest(t._call(name, r, f, t._options(name, rng)))
            except ValueError:
                now[label] = {}
            if kept is not None:
                old, new = kept[label], now[label]
                if old.keys() != new.keys() or any(
                    abs(new[k][0] - v) > 1e-7 * size + 1e-12 for k, (v, size) in old.items()
                ):
                    return False
    if kept is None:
        path.write_text(json.dumps(now), "utf-8")
    return True


def plant(todo: list[Mutant], workers: int, budget: float) -> None:
    lines = json.loads((WORK / "lines.json").read_text("utf-8"))
    seconds = json.loads((WORK / "seconds.json").read_text("utf-8"))
    waiting: queue.Queue[Mutant] = queue.Queue()
    for mutant in todo:
        waiting.put(mutant)
    lock = threading.Lock()

    def work(number: int) -> None:
        folder = WORK / f"worker{number}"
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(WORK / "copy", folder)
        while True:
            try:
                m = waiting.get_nowait()
            except queue.Empty:
                return
            begun, file = time.time(), folder / "src" / "aptests" / f"{m.module}.py"
            code = file.read_bytes()
            file.write_bytes(code[: m.start] + m.new.encode() + code[m.end :])
            # a line that runs on import, before any test, can matter to all tests of the module
            reach = [t for t in lines[m.module].get(str(m.line), []) if t] or sorted(
                {t for tests in lines[m.module].values() for t in tests if t}
            )
            chosen, total = [], 0.0
            for test in sorted(reach, key=lambda t: seconds.get(t, 0.0)):
                total += seconds.get(test, 0.0)
                if chosen and total > budget:
                    break
                chosen.append(test)
            (folder / "chosen.json").write_text(json.dumps(chosen), "utf-8")
            files = sorted({t.split("::")[0] for t in chosen})
            tests = {"MUTATION_TESTS": str(folder / "chosen.json")}
            limit = 3 * budget + 60
            if run(folder, *PYTEST, "-p", "no:xdist", *files, limit=limit, **tests) is not None:
                result = "noticed"
            else:
                script = str(ROOT / "scripts" / "mutation.py")
                moved = run(folder, script, "--calls", str(WORK / "calls.json"), limit=600)
                result = "no difference" if moved is None else "MISSED"
            file.write_bytes(code)
            row = {"key": m.key, "result": result, "tests": len(chosen), "of": len(reach)}
            with lock, open(WORK / "results.jsonl", "a", encoding="utf-8") as out:
                out.write(json.dumps({**row, "seconds": round(time.time() - begun, 1)}) + "\n")

    threads = [threading.Thread(target=work, args=(i,)) for i in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def results() -> dict[str, str]:
    path = WORK / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()] if path.exists() else []
    return {row["key"]: row["result"] for row in rows}


def report() -> int:
    """Prints what the tests did not notice; the number of errors that moved a result."""
    found = results()
    for result in ("no difference", "MISSED"):
        for key in sorted(k for k, v in found.items() if v == result):
            print(f"{result:14}{key}")
    count = collections.Counter(found.values())
    print(f"\n{len(found)} errors planted: " + ", ".join(f"{n} {name}" for name, n in count.most_common()))
    return count["MISSED"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("modules", nargs="*", metavar="module", help="such as two_pass; all by default")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--budget", type=float, default=60, help="seconds of tests for one error")
    parser.add_argument("--sample", type=int, help="this many errors, drawn at random")
    parser.add_argument("--fresh", action="store_true", help="forget the earlier results")
    parser.add_argument("--report", action="store_true", help="only print the results so far")
    parser.add_argument("--calls", type=pathlib.Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.calls:
        return int(not calls(args.calls))
    if args.report:
        return int(report() > 0)
    unknown = set(args.modules) - set(MODULES)
    if unknown:
        parser.error(f"no such module: {', '.join(sorted(unknown))}; there are {', '.join(MODULES)}")
    if args.fresh or not (WORK / "calls.json").exists():
        prepare(args.workers)
    source = WORK / "copy" / "src" / "aptests"
    planted = [
        m for name in args.modules or MODULES for m in mutants(name, (source / f"{name}.py").read_bytes())
    ]
    random.Random(0).shuffle(planted)
    done = results()
    todo = [m for m in planted[: args.sample] if m.key not in done]
    print(f"{len(planted[: args.sample])} errors, {len(todo)} still to plant", flush=True)
    plant(todo, args.workers, args.budget)
    return int(report() > 0)


if __name__ == "__main__":
    sys.exit(main())
