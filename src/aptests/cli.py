"""Command line: ``aptests report test_assets.csv factors.csv`` prints or saves the ``evaluate`` report."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence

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
            "columns are returns, one per test asset or factor. Rows are matched by date and only "
            "dates in both files are used. Returns are excess returns unless --total-returns is given."
        ),
    )
    rep.add_argument("test_assets", help="CSV file of test-asset returns")
    rep.add_argument("factors", help="CSV file of factor returns")
    rep.add_argument("--columns", help="comma-separated factor columns to use (default: all but --risk-free)")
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
    try:
        assets = pd.read_csv(args.test_assets, index_col=0)
        factors = pd.read_csv(args.factors, index_col=0)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    dates = assets.index.intersection(factors.index)
    if len(dates) == 0:
        parser.error("the two files share no dates (first column)")
    assets, factors = assets.loc[dates], factors.loc[dates]
    scale = 0.01 if args.percent else 1.0
    risk_free = None
    if args.risk_free is not None:
        if args.risk_free not in factors.columns:
            parser.error(f"--risk-free column {args.risk_free!r} is not in {args.factors}")
        risk_free = factors.pop(args.risk_free) * scale
    elif args.total_returns:
        parser.error("--total-returns needs --risk-free")
    if args.columns:
        wanted = [c.strip() for c in args.columns.split(",")]
        missing = [c for c in wanted if c not in factors.columns]
        if missing:
            parser.error(f"--columns not in {args.factors}: {', '.join(missing)}")
        factors = factors[wanted]
    assets = assets * scale
    if args.total_returns:
        assets = assets.sub(risk_free, axis=0)
    try:
        result = evaluate(assets, factors * scale, risk_free=risk_free, lags=lags, dropna=args.dropna)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if args.output:
        result.save(args.output)
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        result.show(color=False if args.no_color else None)
    return 0
