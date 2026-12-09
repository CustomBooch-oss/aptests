"""Command line: ``aptests report test_assets.csv factors.csv`` prints or saves the ``evaluate`` report."""

from __future__ import annotations

import argparse
import importlib
import io
import sys
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from ._common import Lags
from .evaluate import evaluate


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aptests", description="Asset-pricing tests from the command line.")
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser(
        "report",
        help="evaluate a factor model on CSV files and print or save the report",
        description=(
            "Run aptests.evaluate on two CSV files whose first column is the date and whose other "
            "columns are returns, one per test asset or factor. Notes above the table and further "
            "tables below it (as in Kenneth French's files) are skipped; commas, semicolons (with "
            "decimal commas) and tabs all work; -99.99 and -999 are read as missing. Rows are "
            "matched by date (by month for monthly data), sorted, and only dates in both files are "
            "used. Returns are excess returns unless --total-returns is given."
        ),
    )
    rep.add_argument("test_assets", help="CSV file of test-asset returns")
    rep.add_argument("factors", help="CSV file of factor returns")
    rep.add_argument(
        "--factor-columns",
        help="comma-separated columns of the factors file to use (default: all but --risk-free)",
    )
    rep.add_argument(
        "--risk-free",
        metavar="COLUMN",
        help="column of the factors file holding the risk-free rate; enables the HJ distance",
    )
    rep.add_argument(
        "--total-returns",
        action="store_true",
        help="the test assets are total returns: subtract the --risk-free column first",
    )
    rep.add_argument("--percent", action="store_true", help="the files are in percent (as Kenneth French's)")
    rep.add_argument("--lags", default="0", help="Newey-West lags: an integer or 'auto' (default 0)")
    rep.add_argument("--dropna", action="store_true", help="drop dates with missing values")
    rep.add_argument("-o", "--output", help="write the report to this file (.html, .md or .txt)")
    rep.add_argument("--no-color", action="store_true", help="never highlight significant results")
    return parser


# Kenneth French's files code a missing return as -99.99 or -999; neither is a possible return.
MISSING_CODES = (-99.99, -999.0)


def _first_table(lines: list[str], sep: str) -> list[str]:
    """The header and rows of the first table: the first run of two or more non-blank lines with the
    same number (at least two) of fields. Notes above it and further tables below it (such as the
    annual table in French's files) are left out."""
    block: list[str] = []
    width = 0
    for line in lines:
        if not line.strip():  # blank lines, including the doubled line ends some Windows tools write
            continue
        n = line.count(sep) + 1
        if block and n == width:
            block.append(line)
            continue
        if len(block) > 1:
            break
        block, width = ([line], n) if n >= 2 else ([], 0)
    return block if len(block) > 1 else []


def _dates(pd: Any, index: Any, path: str) -> Any:
    """Parse the first column: YYYYMM, YYYYMMDD and YYYY as French writes them, else any date pandas reads."""
    text = pd.Index(index).astype(str).str.strip()
    formats = {r"\d{6}": "%Y%m", r"\d{8}": "%Y%m%d", r"\d{4}": "%Y"}
    fmt = next((f for pattern, f in formats.items() if text.str.fullmatch(pattern).all()), None)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pandas warns when it has to guess the format
            return pd.DatetimeIndex(pd.to_datetime(text, format=fmt))
    except (ValueError, TypeError):
        raise ValueError(
            f"{path}: cannot read the dates in the first column (first value {text[0]!r}); "
            "write them as YYYYMM, YYYY-MM-DD or similar"
        ) from None


def _read(pd: Any, path: str) -> tuple[Any, int]:
    """The first table of a CSV file as numbers indexed by date, and how many missing codes it held.

    The separator may be a comma, a semicolon (then the decimal mark is a comma, as in European
    spreadsheet exports) or a tab.
    """
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        lines = fh.read().splitlines()
    sample = "\n".join(lines[:200])
    sep = max([",", ";", "\t"], key=sample.count)
    table = _first_table(lines, sep)
    if not table:
        raise ValueError(f"{path}: no table found (a header line, then one line per date)")
    frame = pd.read_csv(
        io.StringIO("\n".join(table)),
        sep=sep,
        decimal="," if sep == ";" else ".",
        index_col=0,
        skipinitialspace=True,
        na_values=["", "NA", "NaN", "nan", ".", "-"],
    )
    frame.columns = [str(c).strip() for c in frame.columns]
    text = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
    if text:
        raise ValueError(
            f"{path}: column(s) {', '.join(map(repr, text))} are not numbers; the first column "
            "must hold the dates and every other column one return series"
        )
    frame.index = _dates(pd, frame.index, path)
    codes = frame.isin(MISSING_CODES)
    return frame.mask(codes), int(codes.to_numpy().sum())


def _align(pd: Any, assets: Any, factors: Any, paths: tuple[str, str]) -> tuple[Any, Any]:
    """Match rows by date: by month when every file has at most one row per month (so month-end
    and month-start dates match), otherwise by day. Rows are sorted by date."""
    monthly = all(f.index.to_period("M").is_unique for f in (assets, factors))
    frames = []
    for frame, path in zip((assets, factors), paths, strict=True):
        frame = frame.copy()
        frame.index = frame.index.to_period("M") if monthly else frame.index.normalize()
        dup = frame.index[frame.index.duplicated()]
        if len(dup):
            raise ValueError(f"{path}: date {str(dup[0]).split()[0]} appears more than once")
        frames.append(frame.sort_index())
    dates = frames[0].index.intersection(frames[1].index)
    if len(dates) == 0:
        raise ValueError(
            f"the two files share no dates: {paths[0]} runs {frames[0].index[0]} to {frames[0].index[-1]}, "
            f"{paths[1]} {frames[1].index[0]} to {frames[1].index[-1]}"
        )
    return frames[0].loc[dates], frames[1].loc[dates]


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        pd = importlib.import_module("pandas")
    except ImportError:
        parser.error("aptests report reads CSV files with pandas: pip install pandas")
    try:
        lags: Lags = "auto" if args.lags == "auto" else int(args.lags)
    except ValueError:
        parser.error(f"--lags must be an integer or 'auto'; got {args.lags!r}")
    paths = (args.test_assets, args.factors)
    try:
        (assets, codes_a), (factors, codes_f) = _read(pd, paths[0]), _read(pd, paths[1])
        rows = (len(assets), len(factors))
        assets, factors = _align(pd, assets, factors, paths)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    note = f"aptests: {len(assets)} dates in both files, {assets.index[0]} to {assets.index[-1]}"
    print(f"{note} ({paths[0]}: {rows[0]} rows, {paths[1]}: {rows[1]} rows)", file=sys.stderr)
    if codes_a + codes_f:
        print(
            f"aptests: read {codes_a + codes_f} values of -99.99 or -999 "
            "(French's code for missing) as missing",
            file=sys.stderr,
        )
    scale = 0.01 if args.percent else 1.0
    risk_free = None
    if args.risk_free is not None:
        if args.risk_free not in factors.columns:
            parser.error(f"--risk-free column {args.risk_free!r} is not in {args.factors}")
        risk_free = factors.pop(args.risk_free) * scale
    elif args.total_returns:
        parser.error("--total-returns needs --risk-free")
    if args.factor_columns:
        wanted = [c.strip() for c in args.factor_columns.split(",")]
        missing = [c for c in wanted if c not in factors.columns]
        if missing:
            parser.error(f"--factor-columns not in {args.factors}: {', '.join(missing)}")
        factors = factors[wanted]
    assets = assets * scale
    typical = float(np.nanmedian(np.abs(assets.to_numpy())))
    if typical > 0.2:
        print(
            f"aptests: warning: the median absolute test-asset return is {typical:.3g} per period; "
            "if the files are in percent, pass --percent",
            file=sys.stderr,
        )
    elif args.percent and typical < 0.001:
        print(
            f"aptests: warning: with --percent the median absolute test-asset return is {typical:.2g} "
            "per period; if the files are already decimals, leave out --percent",
            file=sys.stderr,
        )
    if args.total_returns:
        assets = assets.sub(risk_free, axis=0)
    try:
        result = evaluate(assets, factors * scale, risk_free=risk_free, lags=lags, dropna=args.dropna)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc).replace("pass dropna=True", "pass --dropna"))
    if args.output:
        result.save(args.output)
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        result.show(color=False if args.no_color else None)
    return 0
