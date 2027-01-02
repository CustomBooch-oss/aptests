from __future__ import annotations

import datetime
import re

import numpy as np

from aptests import report
from aptests._results import TestResult

GRS = TestResult("GRS", 2.5, 0.003, "F", (5, 100), "alpha = 0")
BETA_A = TestResult("Beta test, mkt", 40.0, 0.2, "F", (5, 100), "beta = 0")
BETA_B = TestResult("Beta test, smb", 3.0, 0.02, "F", (5, 100), "beta = 0")
TABLES = [
    report.results_table("Pricing <tests>", [("GRS", GRS), ("Pesaran-Yamagata", "too few | periods")]),
    report.Table(
        "Premia",
        ("", "Estimate", "FM", "Robust"),
        [("mkt", "0.0050", "(2.10)", "(2.00)"), ("smb_long_name", "-0.0010", "(-0.30)", "(-0.28)")],
        ["R^2 = 0.66."],
        group=("t-statistic", 2, 2),
    ),
    report.Table("Empty", notes=["Could not be computed: no data."]),
]


def test_tables_are_numbered_with_rules_and_notes_and_right_aligned_numbers() -> None:
    text = report.to_text("Title", TABLES, meta=["2 factors", "T = 120"])
    lines = text.splitlines()
    assert lines[:2] == ["Title", "2 factors; T = 120"]
    assert "Table 1. Pricing <tests>" in lines and "Table 2. Premia" in lines and "Table 3. Empty" in lines
    premia = [line for line in lines if line.startswith(("mkt", "smb_long_name"))]
    assert len({len(line) for line in premia}) == 1  # numbers end in the same column
    assert "Notes: Could not be computed: no data." in lines and "\x1b" not in text


def test_test_tables_state_each_null_once_and_explain_tests_that_did_not_run() -> None:
    t = report.results_table(
        "Identification", [("Beta test, mkt", BETA_A), ("Beta test, smb", BETA_B), ("GRS", GRS)]
    )
    assert t.notes == ["Null hypotheses: beta = 0 (Beta test); alpha = 0 (GRS)."]
    assert [r[1] for r in t.rows] == ["40.00  ", "3.00* ", "2.50**"]  # stars in a fixed slot
    text = report.to_text("Title", TABLES)
    assert "Pesaran-Yamagata could not be computed: too few | periods." in text


def test_text_notes_wrap_at_100_characters_and_markdown_escapes_stars_in_the_header() -> None:
    table = report.Table("Long", notes=["word-with-hyphens " * 30])
    meta = ["T = 120", report.STARS_NOTE]
    text = report.to_text("Title", [table], meta=meta)
    assert max(map(len, text.splitlines())) <= 100 and text.count("word-with-hyphens") == 30
    assert "T = 120; \\* p < 0.05, \\*\\* p < 0.01." in report.to_markdown("Title", [table], meta=meta)


def test_text_report_shows_significant_statistics_in_bold_only_when_asked() -> None:
    plain = report.to_text("Title", TABLES)
    bold = report.to_text("Title", TABLES, color=True)
    assert "\x1b[1m" in bold and re.sub(r"\x1b\[[0-9;]*m", "", bold) == plain


def test_markdown_report_numbers_tables_and_escapes_pipes_and_stars() -> None:
    md = report.to_markdown("Title", TABLES, meta=["2 factors"])
    assert md.startswith("# Title\n\n2 factors.\n") and "\n\n\n" not in md
    assert "**Table 1.** Pricing &lt;tests>" in md and "**Table 3.** Empty" in md
    assert "| GRS | 2.50\\*\\* | F(5, 100) | 0.0030 |" in md
    assert "*Notes:* Null hypotheses: alpha = 0 (GRS)." in md and "|:---|---:|---:|---:|" in md
    piped = report.to_markdown("T", [report.Table("t", ("Name", "Estimate"), [("a|b", "1")])])
    assert "| a\\|b | 1 |" in piped


def test_html_report_is_a_standalone_page_with_numbered_tables_and_figures() -> None:
    svg = "<svg></svg>"
    tables = [
        *TABLES[:2],
        report.Table("With figure", ("", "Estimate"), [("a", "1")], figure=svg, caption="cap"),
    ]
    page = report.to_html("Title & co", tables, meta=["2 factors"])
    assert page.startswith("<!DOCTYPE html>") and "http" not in page
    assert "<title>Title &amp; co</title>" in page and "Pricing &lt;tests&gt;" in page
    assert "<b>Table 1.</b>" in page and "<b>Table 3.</b>" in page
    assert '<td>2.50<sup class="stars">**</sup></td>' in page  # stars in a fixed slot
    assert '<th class="group" colspan="2">t-statistic</th>' in page and "R<sup>2</sup> = 0.66" in page
    assert f"<figure>{svg}<figcaption><b>Figure 1.</b> cap</figcaption></figure>" in page
    assert "<svg" not in report.to_text("T", tables) and "<svg" not in report.to_markdown("T", tables)


def test_markdown_and_html_end_with_the_version_and_date() -> None:
    today = datetime.date.today().isoformat()
    for page in [report.to_html("T", TABLES), report.to_markdown("T", TABLES)]:
        assert "Computed with aptests " in page and today in page


def test_chart_draws_every_asset_and_labels_the_largest_pricing_errors_without_overlap() -> None:
    fitted = np.array([0.005, 0.006, 0.007, 0.008, 0.009, 0.0091])
    realised = fitted + np.array([0.0, 0.0005, -0.004, 0.0001, 0.003, 0.0031])
    svg = report.scatter_svg(fitted, realised, ["a", "b", "c<1>", "d", "e", "f"])
    assert svg.count("<circle") == 6 and svg.count('class="lbl"') == 3
    labels = re.findall(r'class="lbl" x="([\d.]+)" y="([\d.]+)">([^<]+)<', svg)
    assert {n for *_, n in labels} == {"c&lt;1&gt;", "e", "f"}  # largest |error|, escaped
    ys = sorted(float(y) for _, y, _ in labels[1:])  # e and f sit almost on top of each other
    assert ys[1] - ys[0] >= 12


def test_pvalues_switch_to_scientific_notation_below_one_in_ten_thousand() -> None:
    assert report.pvalue(0.01234) == "0.0123"
    assert report.pvalue(3e-7) == "3.0e-07" and report.pvalue(0.0) == "<1e-300"
    assert (report.stars(0.2), report.stars(0.03), report.stars(0.001)) == ("", "*", "**")


def test_one_star_is_bold_like_two() -> None:
    table = report.results_table("Betas", [("smb", BETA_B), ("GRS", GRS)])
    text = report.to_text("Title", [table], color=True)
    assert text.count("\x1b[1m") == 2


def test_stars_in_names_are_not_taken_for_significance_stars_in_html() -> None:
    table = report.Table("Alphas", ("", "Estimate"), [("Big**", "0.0050**"), ("Mkt*RF", "0.0010")])
    page = report.to_html("T", [table])
    assert "<td>Big**</td>" in page and "Mkt*RF" in page and "0.0050<sup>**</sup>" in page


def test_markdown_shows_names_from_the_data_as_text_not_as_html_links_or_attributes() -> None:
    names = {
        "<img src=x onerror=alert(1)>": "&lt;img src=x onerror=alert(1)>",
        "[a](https://example.com)": "\\[a\\](https://example.com)",
        "\\[a](b)": "&#92;\\[a\\](b)",  # its own backslash must not undo the one before the bracket
        "a {: onclick=alert(1) }": "a \\{: onclick=alert(1) \\}",  # an attribute in Python-Markdown
        "`a`": "\\`a\\`",
        "&lt;b&gt;": "&amp;lt;b&amp;gt;",
        "S&P < 1": "S&P < 1",
    }
    for name, shown in names.items():
        table = report.Table(f"Of {name}", ("", "x"), [(name, "1")], notes=[f"With {name}."])
        md = report.to_markdown("t", [table], meta=[f"1 factor: {name}"]).splitlines()
        assert {f"| {shown} | 1 |", f"**Table 1.** Of {shown}", f"*Notes:* With {shown}."} <= set(md)
        assert f"1 factor: {shown}." in md


def test_markdown_indents_every_line_of_a_text_so_that_a_name_cannot_leave_the_code_block() -> None:
    text = "a\n```\n\x0b<img src=x>\n\n<b>"
    md = report.to_markdown("t", [], texts=[text])
    block = md[md.index("    a") : md.index("\n\n*Computed")]
    assert all(line.startswith("    ") for line in block.split("\n")) and "```" in block


def test_markdown_keeps_a_name_with_a_line_break_on_one_row() -> None:
    table = report.Table("T", ("", "x"), [("a\nb", "1")])
    assert "| a b | 1 |" in report.to_markdown("t", [table]).splitlines()
