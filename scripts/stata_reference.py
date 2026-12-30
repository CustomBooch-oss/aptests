"""Reference values for rank_test and romano_wolf from Stata's ranktest and rwolf2 (from SSC), used only as an
outside check: no code of theirs is copied into aptests. Run from the repo root:

    python scripts/stata_reference.py <Stata executable>

after ``ssc install ranktest`` and ``ssc install rwolf2`` in Stata. ``ranktest11`` comes with ranktest.
Version 2 of ranktest itself swaps its two lists when the first is the longer, which regresses the factors on
the assets. rwolf2 draws its own resamples: the same seed gives them again, and they are kept as how often
each period is in each. The batch command here is that of Stata for Windows (``/e``)."""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))
from test_stata_reference import FILE, alpha_panel, rank_panel

DRAWS = 199
RANK = [  # seed, periods, assets, factors, strength of the last factor, intercept, lags
    (0, 60, 25, 1, 1.0, False, 0),
    (1, 120, 15, 2, 0.1, True, 0),
    (2, 300, 25, 4, 0.0, True, 0),
    (3, 600, 8, 3, 0.0, False, 0),
    (4, 120, 5, 4, 1.0, True, 0),
    (5, 120, 25, 3, 0.1, True, 1),
    (6, 300, 15, 1, 0.0, True, 1),
    (7, 600, 25, 2, 0.1, False, 1),
    (8, 60, 8, 2, 0.0, False, 4),
    (9, 120, 15, 3, 1.0, True, 4),
    (10, 300, 25, 4, 0.1, False, 4),
    (11, 600, 4, 3, 0.0, True, 4),
]
ALPHAS = [
    (0, 60, 5, 1, "two-sided"),
    (3, 120, 8, 2, "greater"),
    (4, 60, 12, 1, "greater"),
    (5, 60, 10, 3, "two-sided"),
    (6, 60, 12, 0, "greater"),  # no factors: means
    (7, 120, 8, 0, "two-sided"),
]


def _save(folder: Path, name: str, r: np.ndarray, f: np.ndarray) -> str:
    """Write the panel as csv and return the Stata command that reads it."""
    header = [f"r{i + 1}" for i in range(r.shape[1])] + [f"f{i + 1}" for i in range(f.shape[1])]
    np.savetxt(
        folder / f"{name}.csv",
        np.hstack([r, f]),
        delimiter=",",
        fmt="%.17g",
        header=",".join(header),
        comments="",
    )
    return f'import delimited using "{name}.csv", clear asdouble case(preserve)'


def _rank_commands(folder: Path) -> list[str]:
    out = ['file open h using "rank.txt", write']
    for seed, t, n, k, strength, intercept, lags in RANK:
        r, f = rank_panel(seed, t, n, k, strength)
        r = r[:, :-1] - r[:, -1:] if intercept else r
        cov = f"robust bw({lags + 1}) kernel(bartlett)" if lags else "robust"
        out += [
            _save(folder, f"rank{seed}", r, f),
            "gen time = _n",
            "tsset time",
            f"ranktest11 (r1-r{r.shape[1]}) (f1-f{k}), full wald {cov}",
            'file write h %24.0g (r(chi2)) " " %24.0g (r(df)) " " %24.0g (r(p)) _n',
        ]
    return [*out, "file close h"]


def _alpha_commands(folder: Path) -> list[str]:
    out = []
    for seed, t, n, k, alternative in ALPHAS:
        load = _save(folder, f"alpha{seed}", *alpha_panel(seed, t, n, k))
        factors = " ".join(f"f{i + 1}" for i in range(k))
        models = " ".join(f"(regress r{i + 1} one {factors}, noconstant)" for i in range(n))
        side = "onesided(negative)" if alternative == "greater" else ""  # the null: not above zero
        out += [
            load,
            "gen one = 1",
            f"rwolf2 {models}, indepvars({', '.join(['one'] * n)}) reps({DRAWS}) "
            f"seed({100 + seed}) nodots {side}",
            "matrix M = e(RW)",
            f'file open h using "p{seed}.txt", write',
            f"forvalues i = 1/{n} {{",
            "file write h %24.0g (M[`i',2]) \" \" %24.0g (M[`i',3]) _n",
            "}",
            "file close h",
            load,  # the same draws once more
            "gen id = _n",
            f"set seed {100 + seed}",
            f'file open h using "draws{seed}.txt", write',
            f"forvalues b = 1/{DRAWS} {{",
            "preserve",
            "bsample",
            "forvalues i = 1/`=_N' {",
            'file write h (id[`i\']) " "',
            "}",
            "file write h _n",
            "restore",
            "}",
            "file close h",
        ]
    return out


def main(stata: str) -> None:
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        commands = [*_rank_commands(folder), *_alpha_commands(folder)]
        commands += [
            'file open h using "version.txt", write',
            "file write h (c(stata_version))",
            "file close h",
        ]
        (folder / "run.do").write_text("\n".join(["set more off", "set type double", *commands, ""]))
        subprocess.run([stata, "/e", "do", "run.do"], cwd=folder, check=True, timeout=600)
        if not (folder / "version.txt").exists():
            sys.exit((folder / "run.log").read_text()[-2000:])
        names = ("seed", "t", "n", "k", "strength", "intercept", "lags")
        rank = [
            dict(zip(names, case, strict=True)) | {"statistic": s, "df": int(df), "pvalue": p}
            for case, (s, df, p) in zip(RANK, np.loadtxt(folder / "rank.txt").tolist(), strict=True)
        ]
        alphas = []
        for seed, t, n, k, alternative in ALPHAS:
            draws = np.loadtxt(folder / f"draws{seed}.txt", dtype=int) - 1
            counts = [np.bincount(row, minlength=t) for row in draws]
            assert np.max(counts) < 10  # one digit each
            single, p = np.loadtxt(folder / f"p{seed}.txt").T.tolist()
            case = {"seed": seed, "t": t, "n": n, "k": k, "alternative": alternative, "pvalues": p}
            alphas.append(case | {"single_pvalues": single, "counts": ["".join(map(str, c)) for c in counts]})
        about = {
            "generated": str(datetime.date.today()),
            "Stata": (folder / "version.txt").read_text().strip(),
            "ranktest11": "1.4.01 (with ranktest 2.0.04)",
            "rwolf2": "1.0.0",
        }
    FILE.write_text(json.dumps({"_provenance": about, "ranktest": rank, "rwolf2": alphas}, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
