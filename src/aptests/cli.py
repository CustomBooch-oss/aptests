"""Command line: ``aptests report test_assets.csv factors.csv`` prints or saves the ``evaluate`` report,
and ``aptests check`` looks for problems in the files."""

from __future__ import annotations

import argparse
import csv
import importlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from ._base import Lags
from ._inputs import risk_free_column
from ._sample import named_risk_free
from .check import check_data
from .data import match_dates, read_table
from .evaluate import evaluate


def _add_file_options(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("test_assets", help="CSV file of test-asset returns")
    sub.add_argument("factors", help="CSV file of factor returns")
    sub.add_argument(
        "--factor-columns",
        help="comma-separated columns of the factors file to use (default: all but --risk-free)",
    )
    sub.add_argument(
        "--risk-free",
        metavar="COLUMN",
        help="column of the factors file holding the risk-free rate",
    )
    sub.add_argument(
        "--total-returns",
        action="store_true",
        help="the test assets are total returns: subtract the --risk-free column first",
    )
    sub.add_argument("--percent", action="store_true", help="the files are in percent (as Kenneth French's)")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aptests", description="Asset-pricing tests from the command line.")
    parser.add_argument("--version", action="version", version=f"aptests {__version__}")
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
    _add_file_options(rep)
    rep.add_argument(
        "--lags", default="0", help="Newey-West lags: an integer, 'auto', 'andrews' or 'llsw' (default 0)"
    )
    rep.add_argument("--dropna", action="store_true", help="drop dates with missing values")
    rep.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        metavar="N",
        help="N bootstrap draws for the risk premia, the rank test and the HJ test (if left out, 999 for the "
        "last two)",
    )
    rep.add_argument("--seed", type=int, help="random seed for the bootstrap, for reproducible reports")
    rep.add_argument("-o", "--output", help="write the report to this file (.html, .md or .txt)")
    rep.add_argument("--no-color", action="store_true", help="never highlight significant results")
    check = sub.add_parser(
        "check",
        help="look for problems in CSV files before running tests",
        description=(
            "Run aptests.check_data on two CSV files, read and matched by date as by 'aptests report': "
            "gaps in the dates, missing values, suspicious units, constant or collinear columns, and the "
            "functions that cannot run on the data. The exit code is 1 when there are issues."
        ),
    )
    _add_file_options(check)
    for one in (rep, check):  # errors print the subcommand's usage, with its options
        one.set_defaults(fail=one.error)
    return parser


def _report_lags(args: argparse.Namespace) -> Lags:
    """The options of ``report`` that argparse does not check; returns ``--lags``."""
    fail = args.fail
    lags: Lags = 0
    try:
        lags = args.lags if args.lags in ("auto", "andrews", "llsw") else int(args.lags)
    except ValueError:
        fail(f"--lags must be an integer, 'auto', 'andrews' or 'llsw'; got {args.lags!r}")
    for name in (args.test_assets, args.factors):
        if args.output and os.path.exists(args.output) and os.path.exists(name):
            if os.path.samefile(args.output, name):
                fail(f"--output {args.output} is one of the data files; give another name")
    if args.bootstrap < 0:
        fail("--bootstrap must be a non-negative number of draws")
    if 0 < args.bootstrap < 99:
        fail(f"--bootstrap needs at least 99 draws, or 0 for the default; got {args.bootstrap}")
    if args.bootstrap and lags in ("andrews", "llsw"):
        fail(f"--bootstrap needs an integer --lags or 'auto' (its block length), not {lags!r}")
    suffix = Path(args.output or "r.txt").suffix.lower()
    if not os.path.isdir(args.output or "") and suffix not in {".html", ".htm", ".md", ".txt"}:
        fail(f"--output {args.output}: use a name ending in .html, .md or .txt")
    if args.seed is not None and args.seed < 0:
        fail("--seed must be a non-negative integer")
    return lags


def _load(pd: Any, args: argparse.Namespace) -> tuple[Any, Any, Any]:
    """The test assets, factors and risk-free rate (or None) of the two files, in decimals, by date."""
    fail = args.fail
    paths = (args.test_assets, args.factors)
    try:
        (assets, codes_a), (factors, codes_f) = read_table(pd, paths[0]), read_table(pd, paths[1])
        rows = (len(assets), len(factors))
        assets, factors = match_dates(pd, (assets, factors), paths)
    except OSError as exc:
        fail(f"cannot read {exc.filename}: {exc.strerror}")
    except ValueError as exc:
        fail(str(exc))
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
            fail(f"--risk-free column {args.risk_free!r} is not in {args.factors}")
        risk_free = factors.pop(args.risk_free) * scale
    elif args.total_returns:
        fail("--total-returns needs --risk-free")
    if args.factor_columns is not None:
        names = next(
            csv.reader([args.factor_columns], skipinitialspace=True), []
        )  # a name with a comma can be quoted
        wanted = [c.strip() for c in names or [""]]
        if "" in wanted or len(set(wanted)) < len(wanted):
            fail(f"--factor-columns must name distinct columns, comma-separated; got {args.factor_columns!r}")
        if args.risk_free in wanted:
            fail(f"--factor-columns includes the --risk-free column {args.risk_free!r}")
        missing = [c for c in wanted if c not in factors.columns]
        if missing:
            fail(f"--factor-columns not in {args.factors}: {', '.join(missing)}")
        factors = factors[wanted]
    elif args.risk_free is None:
        rf = named_risk_free(factors.columns)
        if rf:
            fail(
                f"{args.factors} has a column {rf[0]!r}, which looks like the risk-free rate; pass "
                f"--risk-free {rf[0]} (for Kenneth French's files, whose returns are in percent and include "
                f"the risk-free rate: --percent --risk-free {rf[0]} --total-returns), or choose the factors "
                "with --factor-columns"
            )
    assets = assets * scale
    values = np.abs(assets.to_numpy())
    typical = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.0
    if typical > 0.4 and args.command == "report":  # the report gives alphas in percent of decimals
        fail(
            f"the median absolute test-asset return is {typical:.3g} per period, so the files look like "
            "percent: pass --percent"
        )
    elif typical > 0.2:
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
    return assets, factors * scale, risk_free


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # column names a Windows console cannot show must not crash
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = _parser()
    args = parser.parse_args(argv)
    fail = args.fail
    try:
        pd = importlib.import_module("pandas")
    except ImportError:
        fail("aptests reads CSV files with pandas: pip install pandas")
    lags = _report_lags(args) if args.command == "report" else 0
    assets, factors, risk_free = _load(pd, args)
    if risk_free is not None and not args.total_returns:
        print(
            "aptests: taking the test assets as excess returns; if they are total returns, as in Kenneth "
            "French's portfolio files, add --total-returns",
            file=sys.stderr,
        )
    try:
        if args.total_returns:
            if args.command == "report":
                risk_free_column(risk_free, assets, factors)  # a rate in percent must not pass as a return
            assets = assets.sub(risk_free, axis=0)
        if args.command == "check":
            checked = check_data(assets, factors)
            print(checked)
            return 0 if checked.ok else 1
        result = evaluate(
            assets,
            factors,
            risk_free=risk_free,
            lags=lags,
            dropna=args.dropna,
            bootstrap=args.bootstrap,
            rng=args.seed,
        )
    except (TypeError, ValueError) as exc:
        hint = "pass --percent"
        if str(exc).startswith("risk_free"):  # the rate is in the factor file
            hint = "are both files in the same units? If both are in percent, pass --percent"
        fail(
            str(exc)
            .replace("pass dropna=True", "pass --dropna")
            .replace("divide by 100 (basis points: by 10,000)", "divide by 100")
            .replace("divide by 100", "check that column" if args.percent else hint)
        )
    if args.output:
        try:
            result.save(args.output)
        except OSError as exc:
            fail(f"cannot write {args.output}: {exc.strerror or exc}")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        result.show(color=False if args.no_color else None)
    return 0
