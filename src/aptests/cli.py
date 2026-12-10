"""Command line: ``aptests report test_assets.csv factors.csv`` prints or saves the ``evaluate`` report."""

from __future__ import annotations

import argparse
import codecs
import csv
import importlib
import io
import os
import re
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
            "tables below it (as in Kenneth French's files) are skipped; commas, semicolons and "
            "tabs (with decimal commas or points) all work; -99.99 and -999 are read as missing. Rows are "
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
    rep.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        metavar="N",
        help="N bootstrap draws for the risk premia, the rank test and the HJ test (default 0: none)",
    )
    rep.add_argument("--seed", type=int, help="random seed for the bootstrap, for reproducible reports")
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
        if not line.strip(sep + " \t\r"):  # blank lines, and the empty rows spreadsheets add
            continue
        n = len(next(csv.reader([line], delimiter=sep)))  # a quoted name may hold the separator
        if block and n == width:
            block.append(line)
            continue
        first = line.split(sep)[0].strip()
        # A dated row shorter than the table is a broken row, not the start of another table.
        if block and n < width and re.fullmatch(r"[\d/.-]+", first):
            raise ValueError(
                f"the row for {first} has {n} fields but the header has {width}; "
                f"write a missing value as an empty field ({sep}{sep})"
            )
        if len(block) > 1:
            break
        block, width = ([line], n) if n >= 2 else ([], 0)
    return block if len(block) > 1 else []


def _dates(pd: Any, index: Any, path: str) -> Any:
    """Parse the first column: YYYYMM, YYYYMMDD and YYYY as French writes them, else any date pandas reads."""
    if index.isna().any():
        raise ValueError(f"{path}: the date is missing in data row {int(index.isna().argmax()) + 1}")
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

    The separator may be a comma, or a semicolon or a tab (the decimal mark is then a comma if any
    number has one, as in European spreadsheet exports).
    """
    if os.path.isdir(path):
        raise ValueError(f"{path} is a folder, not a CSV file")
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):  # Excel's "Unicode text"
        content = raw.decode("utf-16")
    else:
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:  # older Windows exports
            content = raw.decode("cp1252", errors="replace")
    if re.search(r"[\x00-\x08\x0e-\x1f]", content):
        raise ValueError(f"{path} is not a text CSV file (if it is a spreadsheet, save it as CSV)")
    lines = content.splitlines()
    sample = [line for line in lines[:200] if line.strip()]
    # Commas may be decimal marks or in a note, so a semicolon or tab on most lines is the separator.
    sep = next((s for s in (";", "\t") if sum(s in line for line in sample) > len(sample) / 2), ",")
    try:
        table = _first_table(lines, sep)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None
    if not table:
        raise ValueError(f"{path}: no table found (a header line, then one line per date)")
    if re.search(r"\d", table[0].split(sep)[0]):
        raise ValueError(f"{path}: the first line starts with a date, not column names; add a header line")
    frame = pd.read_csv(
        io.StringIO("\n".join(table)),
        sep=sep,
        decimal="," if sep != "," and re.search(r"\d,\d", "\n".join(table[1:])) else ".",
        index_col=0,
        skipinitialspace=True,
        na_values=["", "NA", "NaN", "nan", ".", "-"],
    )
    unnamed = [c for c in frame.columns if str(c).startswith("Unnamed: ") and frame[c].isna().all()]
    frame = frame.drop(columns=unnamed)  # from a separator at the end of every line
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
    gaps = [
        f.index.unique().sort_values().to_series().diff().median() / pd.Timedelta(days=1)
        for f in (assets, factors)
    ]
    if min(map(len, (assets, factors))) > 2 and max(gaps) > 1.5 * min(gaps):
        raise ValueError(
            f"the files have different frequencies: dates in {paths[0]} are typically {gaps[0]:.0f} "
            f"days apart, in {paths[1]} {gaps[1]:.0f} days; give both at the same frequency "
            "(if dates are day-first, such as 31/01/2000, write them as YYYY-MM-DD)"
        )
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
    for stream in (sys.stdout, sys.stderr):  # column names a Windows console cannot show must not crash
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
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
    if args.bootstrap < 0:
        parser.error("--bootstrap must be a non-negative number of draws")
    if args.bootstrap and lags == "auto":
        parser.error("--bootstrap needs an integer --lags (its block length), not 'auto'")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be a non-negative integer")
    paths = (args.test_assets, args.factors)
    try:
        (assets, codes_a), (factors, codes_f) = _read(pd, paths[0]), _read(pd, paths[1])
        rows = (len(assets), len(factors))
        assets, factors = _align(pd, assets, factors, paths)
    except OSError as exc:
        parser.error(f"cannot read {exc.filename}: {exc.strerror}")
    except ValueError as exc:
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
    if args.factor_columns is not None:
        wanted = [c.strip() for c in args.factor_columns.split(",")]
        if "" in wanted or len(set(wanted)) < len(wanted):
            parser.error(
                f"--factor-columns must name distinct columns, comma-separated; got {args.factor_columns!r}"
            )
        if args.risk_free in wanted:
            parser.error(f"--factor-columns includes the --risk-free column {args.risk_free!r}")
        missing = [c for c in wanted if c not in factors.columns]
        if missing:
            parser.error(f"--factor-columns not in {args.factors}: {', '.join(missing)}")
        factors = factors[wanted]
    elif args.risk_free is None:
        rf = [c for c in factors.columns if c.lower().replace("-", "_") in {"rf", "risk_free", "riskfree"}]
        if rf:
            parser.error(
                f"{args.factors} has a column {rf[0]!r}, which looks like the risk-free rate; pass "
                f"--risk-free {rf[0]}, or choose the factors with --factor-columns"
            )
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
        result = evaluate(
            assets,
            factors * scale,
            risk_free=risk_free,
            lags=lags,
            dropna=args.dropna,
            bootstrap=args.bootstrap,
            rng=args.seed,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc).replace("pass dropna=True", "pass --dropna"))
    if args.output:
        try:
            result.save(args.output)
        except OSError as exc:
            parser.error(f"cannot write {args.output}: {exc.strerror or exc}")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        result.show(color=False if args.no_color else None)
    return 0
