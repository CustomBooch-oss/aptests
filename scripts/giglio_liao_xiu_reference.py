"""Giglio, Liao and Xiu's own Python code against ``giglio_liao_xiu``: the figures under "The authors' code"
for many alphas with hidden factors in docs/validation/many-assets.md.

Their code and settings are not part of aptests and are not redistributed. Download the replication files of
"Thousands of Alpha Tests" (Review of Financial Studies 34, 2021, supplementary data) and run

    python scripts/giglio_liao_xiu_reference.py <their folder JPythonNote>

It runs the functions in their notebook, so read them first. One thing is changed: their matrix completion
stops after 600 rounds, as it does not always reach its own tolerance.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

import aptests as apt

N, T = 1_000, 240


class _ArraysOnly(pickle.Unpickler):
    """Reads their settings; a pickle can run code, so anything but plain arrays is refused."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in (("numpy", "ndarray"), ("numpy", "dtype")):
            return getattr(np, name)
        if (module, name) == ("numpy.core.multiarray", "_reconstruct"):
            return np.empty(0).__reduce__()[0]
        raise pickle.UnpicklingError(f"{module}.{name} is not expected in hfparams.pkl")


def settings(folder: str) -> dict[str, np.ndarray]:
    with open(Path(folder) / "hfparams.pkl", "rb") as file:
        return _ArraysOnly(file, encoding="latin1").load()


def their_functions(folder: str) -> dict[str, Any]:
    """The functions defined in their notebook, without its simulation."""
    text = (Path(folder) / "simulation_alpha_test_main.ipynb").read_text(encoding="utf-8")
    cells = ["".join(c["source"]) for c in json.loads(text)["cells"]]
    names = ("estimations", "bootstrap", "matrix_completion", "BH_procedure", "calculate_FDP_FDN")
    out: dict[str, Any] = {}
    exec(
        "import numpy as np\nimport scipy.stats as stats\n"
        "from numpy import diag, sqrt, sort, argsort, log, isnan, var, std, nanmean\n"
        "from numpy.random import randn, choice, random\n"
        "from numpy.linalg import norm, inv, lstsq, svd, eig\n"
        "from numpy import tile\ndef repmat(a, m, n): return tile(np.atleast_2d(a), (m, n))",
        out,
    )
    for name in names:
        (cell,) = [c for c in cells if f"def {name} " in c or f"def {name}(" in c]
        if name == "matrix_completion":
            assert cell.count("while diff > 1e-9:") == 1
            cell = cell.replace(
                "while diff > 1e-9:", "rounds = 0\n    while diff > 1e-9 and (rounds := rounds + 1) < 600:"
            )
        exec(cell, out)
    return out


def sample(p: dict[str, np.ndarray], seed: int, bad: float, good: float) -> tuple[np.ndarray, ...]:
    """Returns, factors (the last one to be hidden), alphas and gaps, from their loadings, volatilities and
    pattern of missing returns."""
    rng = np.random.default_rng(seed)
    gaps = p["missing_patterns"].astype(int)[-T:].T
    funds = rng.choice(np.flatnonzero(gaps.sum(axis=1) < 0.7 * T - 6), N)
    gaps = gaps[funds].copy()
    gaps[rng.integers(N), gaps.sum(axis=0) == N] = 0
    beta, sd = p["beta"][funds], p["Ustd"].ravel()[funds]
    size, u = p["alpha"].std(), rng.random(N)
    alpha = np.where(u > 1 - good, size / 2 * rng.standard_normal(N) + size, 0.0)
    alpha += np.where(u <= bad, size / 2 * rng.standard_normal(N) - size, 0.0)
    w, q = np.linalg.eigh(p["factorscov"])
    f = rng.standard_normal((T, 5)) @ (q * np.sqrt(w) @ q.T)
    f = np.hstack([f[:, 1:], f[:, :1]])
    r = alpha + (beta @ p["meanfacret"]).ravel() + f @ beta.T + sd * rng.standard_normal((T, N))
    return r, f, alpha, gaps.T == 1


def _score(chosen: np.ndarray, alpha: np.ndarray) -> tuple[float, float]:
    """The share of the chosen funds without skill, and of the skilled funds that were chosen."""
    wrong = np.sum(chosen & (alpha <= 0))
    return wrong / max(chosen.sum(), 1), (chosen.sum() - wrong) / np.sum(alpha > 0)


def _same_sample(job: tuple[str, int]) -> list[float]:
    folder, seed = job
    r, f, alpha, _ = sample(settings(folder), seed, 0.1, 0.1)
    np.random.seed(seed)  # noqa: NPY002 (their matrix completion draws from numpy's global generator)
    variance = 0.2 * r.var(axis=0).reshape(-1, 1)
    _, chosen, _, a, se = their_functions(folder)["estimations"](
        r.T.copy(), f[:, :4], 1, variance, 0.05, False, 0
    )
    theirs, t = np.ravel(chosen) == 1, np.ravel(a) / np.ravel(se)
    ours = apt.giglio_liao_xiu(r, f[:, :4], n_components=1, traded=False)
    mine = ours.pvalues <= 0.05
    printed = apt.giglio_liao_xiu(r, f[:, :4], n_components=1, traded=False, small_sample=False)
    return [
        np.corrcoef(ours.tstats, t)[0, 1],
        float(np.median(ours.tstats / t)),
        theirs.sum(),
        mine.sum(),
        np.sum(theirs != mine),
        *_score(theirs, alpha),
        *_score(mine, alpha),
        float(np.abs(printed.alphas - np.ravel(a)).max() / np.ravel(a).std()),
        np.corrcoef(printed.tstats, t)[0, 1],
        float(np.median(printed.tstats / t)),
    ]


def _list(job: tuple[str, int, float, float]) -> list[float]:
    folder, seed, bad, good = job
    r, f, alpha, gaps = sample(settings(folder), seed, bad, good)
    full = apt.giglio_liao_xiu(r, f[:, :4], traded=False)
    r = np.where(gaps, np.nan, r)
    keep = (~gaps).sum(axis=1) >= 20
    part = apt.giglio_liao_xiu(r[keep], f[keep, :4], traded=False, unbalanced=True)
    return [*_score(full.pvalues <= 0.05, alpha), *_score(part.pvalues <= 0.05, alpha)]


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = sys.argv[1]
    workers = int(os.environ.get("APTESTS_WORKERS", os.cpu_count() or 1))
    with ProcessPoolExecutor(workers) as pool:
        x = np.mean(list(pool.map(_same_sample, [(folder, s) for s in range(40)])), axis=0)
        print(
            f"40 samples without gaps: t-statistics correlated {x[0]:.5f}, aptests' {x[1]:.4f} times theirs; "
            f"names {x[2]:.1f} (theirs) and {x[3]:.1f}, {x[4]:.1f} of them in one list only; wrong names / "
            f"skilled funds found {x[5]:.3f} / {x[6]:.3f} (theirs) and {x[7]:.3f} / {x[8]:.3f}\n"
            f"small_sample=False: alphas at most {x[9]:.1e} of their spread apart, t-statistics correlated "
            f"{x[10]:.5f}, {x[11]:.4f} times theirs",
            flush=True,
        )
        for bad, good in ((0.1, 0.1), (0.1, 0.3)):
            jobs = [(folder, s, bad, good) for s in range(5_000, 5_300)]
            x = 100 * np.mean(list(pool.map(_list, jobs)), axis=0)
            print(
                f"{bad:.0%} bad and {good:.0%} good funds, 300 samples, wrong names / skilled funds found: "
                f"no gaps {x[0]:.1f}% / {x[1]:.1f}%, gaps {x[2]:.1f}% / {x[3]:.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
