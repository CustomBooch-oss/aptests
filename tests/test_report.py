from __future__ import annotations

import re

from aptests import report
from aptests._common import TestResult

RES = TestResult("GRS", 2.5, 0.003, "F", (5, 100), "alpha = 0")
TABLES = [
    report.results_table("Pricing <tests>", [("GRS", RES), ("Pesaran-Yamagata", "too few | periods")]),
    report.Table(
        "Premia",
        ("Name", "Estimate", "t robust"),
        [("mkt", "0.005", "2.10"), ("smb_long_name", "-0.001", "-0.30")],
    ),
    report.Table("Empty", notes=["nothing ran"]),
]


def test_text_report_right_aligns_numbers_and_lists_tests_that_did_not_run() -> None:
    text = report.to_text("Title", TABLES)
    lines = text.splitlines()
    premia = [line for line in lines if line.startswith(("mkt", "smb_long_name"))]
    assert len({len(line) for line in premia}) == 1  # numbers end in the same column
    assert "Pesaran-Yamagata not run: too few | periods" in text
    assert "GRS" in text and "F(5, 100)" in text and "0.0030" in text and "**" in text
    assert "nothing ran" in text and "\x1b" not in text


def test_text_report_highlights_significance_only_when_asked() -> None:
    plain = report.to_text("Title", TABLES)
    coloured = report.to_text("Title", TABLES, color=True)
    assert "\x1b[1;33m**\x1b[0m" in coloured
    assert re.sub(r"\x1b\[[0-9;]*m", "", coloured) == plain


def test_markdown_report_has_well_formed_tables_with_escaped_pipes() -> None:
    md = report.to_markdown("Title", TABLES)
    assert md.startswith("# Title\n") and "\n\n\n" not in md
    rows = [line for line in md.splitlines() if line.startswith("|")]
    # a cell's escaped pipe does not count as a column separator
    assert {len(re.findall(r"(?<!\\)\|", r)) for r in rows[:4]} == {7}
    assert "|:---|---:|:---|---:|:---|:---|" in md and "|:---|---:|---:|" in md
    piped = report.to_markdown("T", [report.Table("t", ("Name", "Estimate"), [("a|b", "1")])])
    assert "| a\\|b | 1 |" in piped


def test_html_report_is_standalone_and_escapes_text() -> None:
    page = report.to_html("Title & co", TABLES)
    assert page.startswith("<!DOCTYPE html>") and "http" not in page
    assert "Pricing &lt;tests&gt;" in page and "Title &amp; co" in page
    assert '<td class="sig">**</td>' in page and page.count("<table>") == 2


def test_pvalues_switch_to_scientific_notation_below_one_in_ten_thousand() -> None:
    assert report.pvalue(0.01234) == "0.0123"
    assert report.pvalue(3e-7) == "3.0e-07" and report.pvalue(0.0) == "< 1e-300"
    assert (report.stars(0.2), report.stars(0.03), report.stars(0.001)) == ("", "*", "**")
