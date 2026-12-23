"""Random files of returns with a known content: ``read_returns`` gives exactly that content, or it refuses.

Undamaged files must be read. A file damaged in one place (a row cut, without its date or with a field too
many, a note or a date in another style inside the table) must be refused, never read short or shifted.
APTESTS_RANDOM_CALLS and APTESTS_RANDOM_FIRST set the files, as in test_random_calls.py.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import aptests as apt

FILES = 10 * int(os.environ.get("APTESTS_RANDOM_CALLS", "40"))
FIRST = 10 * int(os.environ.get("APTESTS_RANDOM_FIRST", "0"))
STYLES = [
    *("%Y%m", "%Y%m%d", "%Y-%m-%d", "%Y-%m", "%Y-%m-%d 00:00:00", "%m/%d/%Y", "%d.%m.%Y", "%d/%m/%Y"),
    *("%b %Y", "%B %Y", "%d-%b-%Y", "%d%b%Y", '"%B %d, %Y"', "%a %d %b %Y"),
]
NOTES = [
    "Monthly returns",
    "This file was created using the 202412 CRSP database.",
    "Returns are in decimals; missing data are -99.99",
    '"Source: a database, monthly, value weighted"',
    "2024 data are preliminary",
]


def _file(rng: np.random.Generator) -> tuple[Any, ...]:
    """The lines above the rows, their number, the rows, the separator, the values, the dates and the
    lines below."""
    t, n = int(rng.choice([2, 3, 13, 60])), int(rng.choice([1, 2, 5]))
    dates = pd.date_range(f"{rng.integers(1926, 2020)}-01-31", periods=t, freq=pd.offsets.MonthEnd())
    x = rng.normal(0, 0.05, (t, n)).round(int(rng.choice([3, 6]))) + 0.0
    x[rng.random((t, n)) < 0.03] = np.nan
    x[np.isnan(x).all(axis=1), 0] = 0.01
    sep, mark = [(",", "."), (";", "."), (";", ","), ("\t", "."), ("\t", ",")][rng.integers(5)]
    style = STYLES[rng.integers(len(STYLES))]
    code = ["", "-99.99", "-999", "NA"][rng.integers(4)]
    cells = [[(code if np.isnan(v) else f"{v:.6f}").replace(".", mark) for v in row] for row in x]
    if rng.random() < 0.2:  # every cell in quotes
        cells = [[f'"{c}"' for c in row] for row in cells]
        style = style if '"' in style else f'"{style}"'
    rows = [sep.join([d, *c]) for d, c in zip(dates.strftime(style), cells, strict=True)]
    names = [f"P{j}" for j in range(n)]
    above = [NOTES[i] for i in rng.integers(len(NOTES), size=rng.integers(0, 5))]
    if rng.random() < 0.3:
        above = [a + sep * n for a in above]  # as a spreadsheet pads them
    above = [*above, "", sep.join([str(rng.choice(["", "Date"])), *names])]
    annual = [sep.join(["", *names]), *(sep.join([str(y), *["1"] * n]) for y in (1990, 1991))]
    below = [["", "Copyright 2024"], ["", "Annual", *annual], []]
    return above, t, rows, sep, x, dates, below[rng.integers(3)]


@pytest.mark.parametrize("block", range(FIRST // 100, (FIRST + FILES + 99) // 100))
def test_a_file_is_read_exactly_or_refused(block: int, tmp_path: Path) -> None:
    path = tmp_path / "r.csv"
    for seed in range(100 * block, 100 * block + 100):
        rng = np.random.default_rng([seed, 7])
        above, t, rows, sep, x, dates, below = _file(rng)
        path.write_text("\n".join([*above, *rows, *below]) + "\n", encoding="utf-8")
        res = apt.read_returns(path)
        assert (res.index.to_period("M") == dates.to_period("M")).all() and res.shape == x.shape, seed
        np.testing.assert_allclose(res.to_numpy(), x, atol=1e-12, err_msg=str(seed))

        i, bad = int(rng.integers(t)), list(rows)
        fields = bad[i].rsplit(sep, x.shape[1])
        kind = str(rng.choice(["cut", "cut inside", "no date", "extra", "note", "other style"]))
        if kind == "cut":
            bad[i] = sep.join(fields[:-1])
        elif kind == "cut inside" and i == t - 1 and not below:  # the end of the file
            bad[i] = bad[i][: int(rng.integers(1, len(fields[0]) + 1))]
        elif kind == "no date":
            bad[i] = sep.join(fields[1:])
        elif kind == "note":
            bad[i:i] = ["revised in May"] if i else ["revised", bad[0] + sep + "1"]
        elif kind == "other style":
            other = f"{dates[i]:%Y.%m.%d}"
            bad[i] = sep.join([other, *fields[1:]])
        else:
            bad[i] += sep + "0.5"
        path.write_text("\n".join([*above, *bad, *below]) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            print(seed, kind, i, apt.read_returns(path))
