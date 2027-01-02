"""Reports in the layout of a journal article: numbered tables with notes and a numbered figure,
rendered as plain text, Markdown or a standalone HTML page."""

from __future__ import annotations

import datetime
import html
import math
import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ._base import Array, visible
from ._fixed_b import LEAST
from ._results import TestResult

TEST_HEADERS = ("Test", "Statistic", "Distribution", "p-value")
STARS_NOTE = "* p < 0.05, ** p < 0.01"


@dataclass(frozen=True)
class Table:
    """A numbered table: caption, column headers, formatted cells and notes.

    ``group`` labels a run of columns, as ``(label, first column, number of columns)``.
    ``figure`` (SVG, HTML only) is drawn after the table as a numbered figure with ``caption``.
    """

    title: str
    headers: tuple[str, ...] = ()
    rows: list[tuple[str, ...]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    group: tuple[str, int, int] | None = None
    figure: str = ""
    caption: str = ""


def pvalue(p: float) -> str:
    if p == LEAST:  # of a simulated distribution
        return f"<{p:.0e}"
    return "<1e-300" if p == 0 else f"{p:.1e}" if p < 1e-4 else f"{p:.4f}"


def stars(p: float) -> str:
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def result_row(res: TestResult) -> tuple[str, ...]:
    dist = res.distribution + ("(" + ", ".join(f"{d:g}" for d in res.df) + ")" if res.df else "")
    return (res.name, f"{res.statistic:.2f}{stars(res.pvalue):<2}", dist, pvalue(res.pvalue))


def why_missing(reason: str) -> str:
    """The end of the sentence about a test the report has no result for."""
    return f"was {reason}." if reason.startswith("not chosen") else f"could not be computed: {reason}."


def results_table(title: str, results: list[tuple[str, TestResult | str]]) -> Table:
    """A table of tests. A test given as a string (why it did not run) is listed with a dash and the
    reason goes into the notes; the null hypotheses are stated in the notes, as in a paper."""
    rows: list[tuple[str, ...]] = []
    notes: list[str] = []
    nulls: dict[str, list[str]] = {}
    for name, res in results:
        if isinstance(res, str):
            rows.append((name, "-", "-", "-"))
            notes.append(f"{name} {why_missing(res)}")
        else:
            rows.append(result_row(res))
            test = res.name.split(",")[0]  # "Beta test, mkt" -> "Beta test"
            if test not in nulls.setdefault(res.null, []):
                nulls[res.null].append(test)
    if nulls:
        parts = [f"{null} ({', '.join(names)})" for null, names in nulls.items()]
        notes.insert(0, "Null hypotheses: " + "; ".join(parts) + ".")
    return Table(title, TEST_HEADERS, rows, notes)


def _right(i: int) -> bool:
    return i > 0  # the first column holds labels, the others numbers or distributions


def to_text(
    title: str,
    tables: list[Table],
    *,
    meta: Sequence[str] = (),
    texts: Sequence[str] = (),
    color: bool = False,
) -> str:
    """Aligned plain text, notes wrapped at 100 characters, then ``texts`` as they are; with ``color``,
    significance stars are shown in bold."""

    def wrap(text: str) -> str:
        return textwrap.fill(text, 100, break_long_words=False, break_on_hyphens=False)

    out = [title]
    if meta:
        out.append(wrap(visible("; ".join(meta))))
    for k, t in enumerate(tables, 1):
        caption = f"Table {k}. {t.title}"
        out += ["", caption]
        if t.rows:
            rows = [tuple(map(visible, r)) for r in t.rows]  # before the stars are made bold
            widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(t.headers)]
            rule = "-" * (sum(widths) + 2 * (len(widths) - 1))

            def line(cells: tuple[str, ...], widths: list[int] = widths) -> str:
                parts = []
                for i, (cell, w) in enumerate(zip(cells, widths, strict=True)):
                    text = cell.rjust(w) if _right(i) else cell.ljust(w)
                    if color and cell.rstrip().endswith("*"):  # one star is padded to the width of two
                        text = f"\x1b[1m{text}\x1b[0m"
                    parts.append(text)
                return "  ".join(parts).rstrip()

            out += [
                rule.replace("-", "="),
                line(t.headers),
                rule,
                *(line(r) for r in rows),
                rule.replace("-", "="),
            ]
        if t.notes:
            out.append(wrap(visible("Notes: " + " ".join(t.notes))))
    return "\n\n".join(["\n".join(out), *map(visible, texts)])


def _footer() -> str:
    from . import __version__  # lazy: __init__ imports this module before defining it

    return f"Computed with aptests {__version__} on {datetime.date.today().isoformat()}."


def _escape_markdown(text: str) -> str:
    """Text on one line that Markdown shows as it is: a name from the data must not become HTML, a link or an
    attribute. No backslash of the text stays, as it would undo the one put before the next character."""
    text = re.sub(r"&(?=#?\w+;)", "&amp;", " ".join(text.split())).replace("\\", "&#92;")
    return re.sub(r"([*`\[\]{}])", r"\\\1", re.sub(r"<(?=\S)", "&lt;", text))


def to_markdown(
    title: str, tables: list[Table], *, meta: Sequence[str] = (), texts: Sequence[str] = ()
) -> str:
    """Markdown: each table under a bold "Table k." caption, its notes in a paragraph below, then ``texts``
    as code blocks."""
    out = [f"# {title}"]
    if meta:
        out += ["", _escape_markdown("; ".join(meta)) + "."]
    for k, t in enumerate(tables, 1):
        out += ["", f"**Table {k}.** {_escape_markdown(t.title)}"]
        if t.rows:
            esc = [tuple(_escape_markdown(c).replace("|", "\\|") for c in r) for r in [t.headers, *t.rows]]
            out += ["", "| " + " | ".join(esc[0]) + " |"]
            out.append("|" + "|".join("---:" if _right(i) else ":---" for i in range(len(t.headers))) + "|")
            out += ["| " + " | ".join(r) + " |" for r in esc[1:]]
        if t.notes:
            out += ["", "*Notes:* " + _escape_markdown(" ".join(t.notes))]
    for text in texts:
        out += ["", textwrap.indent(text, "    ", lambda line: True)]  # a name could end a fence
    out += ["", f"*{_footer()}*"]
    return "\n".join(out) + "\n"


def _ticks(lo: float, hi: float) -> list[float]:
    raw = (hi - lo) / 5
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return [k * step for k in range(math.ceil(lo / step), math.floor(hi / step) + 1)]


def scatter_svg(fitted: Array, realised: Array, names: Sequence[str]) -> str:
    """Realised against fitted mean returns (in percent) with the 45-degree line, as an inline SVG
    in black and white; the three largest pricing errors are labelled."""
    x, y = 100 * np.asarray(fitted, dtype=float), 100 * np.asarray(realised, dtype=float)
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    pad = (hi - lo) * 0.08 or 0.1
    lo, hi = lo - pad, hi + pad
    size, left, bottom, top, right = 380, 58, 46, 10, 10

    def sx(v: float) -> float:
        return left + (v - lo) / (hi - lo) * (size - left - right)

    def sy(v: float) -> float:
        return size - bottom - (v - lo) / (hi - lo) * (size - bottom - top)

    e = html.escape
    x0, x1, y0, y1 = left, size - right, size - bottom, top
    parts = [
        f'<svg class="chart" viewBox="0 0 {size} {size}" role="img" '
        'aria-label="Realised against fitted mean excess returns">',
        f'<rect class="frame" x="{x0}" y="{y1}" width="{x1 - x0}" height="{y0 - y1}"/>',
    ]
    for t in _ticks(lo, hi):
        label = f"{t:.3g}"
        parts.append(f'<line class="tick" x1="{x0 - 4}" x2="{x0}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>')
        parts.append(f'<line class="tick" y1="{y0}" y2="{y0 + 4}" x1="{sx(t):.1f}" x2="{sx(t):.1f}"/>')
        parts.append(f'<text x="{x0 - 7}" y="{sy(t) + 4:.1f}" text-anchor="end">{label}</text>')
        parts.append(f'<text x="{sx(t):.1f}" y="{y0 + 17}" text-anchor="middle">{label}</text>')
    parts.append(
        f'<line class="diag" x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" y2="{sy(hi):.1f}"/>'
    )
    for a, b, n in zip(x, y, names, strict=True):
        parts.append(
            f'<circle class="pt" cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="3.2"><title>{e(n)}</title></circle>'
        )
    placed: list[tuple[float, float]] = []
    for i in np.argsort(-np.abs(y - x))[:3]:  # label the three largest pricing errors
        lx, ly = sx(x[i]) + 6, sy(y[i]) - 5
        while any(abs(ly - py) < 12 and abs(lx - px) < 70 for px, py in placed):
            ly += 12  # move down until it no longer overlaps an earlier label
        placed.append((lx, ly))
        parts.append(f'<text class="lbl" x="{lx:.1f}" y="{ly:.1f}">{e(names[i])}</text>')
    parts += [
        f'<text x="{(x0 + x1) / 2}" y="{size - 8}" text-anchor="middle">Fitted mean excess return (%)</text>',
        f'<text transform="translate(15 {(y0 + y1) / 2}) rotate(-90)" text-anchor="middle">'
        "Realised mean excess return (%)</text>",
        "</svg>",
    ]
    return "".join(parts)


_CSS = """
body{margin:0;background:#fff;color:#000;font:16px/1.45 "Times New Roman",Times,"Liberation Serif",serif}
main{max-width:46rem;margin:0 auto;padding:3rem 1.5rem}
h1{font-size:1.45rem;font-weight:bold;text-align:center;margin:0 0 .4rem}
.meta{text-align:center;margin:0 0 2.2rem}
.table{margin:0 0 2.2rem}
.caption{margin:0 0 .4rem}
.caption b{font-weight:bold}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
thead tr:first-child th{border-top:1.5px solid #000}
thead tr:last-child th{border-bottom:.75px solid #000}
tbody tr:last-child td{border-bottom:1.5px solid #000}
th{font-weight:normal;padding:.3rem .55rem;text-align:right}
th.group{text-align:center;border-bottom:.5px solid #000;padding-bottom:.15rem}
td{padding:.22rem .55rem;text-align:right;white-space:nowrap}
sup.stars{display:inline-block;width:1.1em;text-align:left}
th:first-child,td:first-child{text-align:left;padding-left:0}
th:last-child,td:last-child{padding-right:0}
.notes{font-size:.85rem;margin:.45rem 0 0;text-align:justify}
.notes i{font-style:italic}
figure{margin:0 0 2.2rem;text-align:center}
pre{font-size:.8rem;white-space:pre-wrap;margin:0 0 2.2rem}
figcaption{text-align:left;margin:.4rem 0 0}
.fignotes{font-size:.85rem;text-align:justify}
.chart{width:100%;max-width:380px;height:auto}
.chart text{font:12px "Times New Roman",Times,serif;fill:#000}
.chart .frame{fill:none;stroke:#000;stroke-width:.8}
.chart .tick{stroke:#000;stroke-width:.8}
.chart .diag{stroke:#000;stroke-width:.8;stroke-dasharray:4 3}
.chart .pt{fill:none;stroke:#000;stroke-width:1}
.chart .lbl{font-size:10.5px}
footer{font-size:.8rem;text-align:center;margin-top:2.5rem}
@media print{main{padding:0;max-width:none}.table,figure{break-inside:avoid}}
"""


def to_html(title: str, tables: list[Table], *, meta: Sequence[str] = (), texts: Sequence[str] = ()) -> str:
    """A standalone HTML page in the layout of a journal article: numbered tables with horizontal
    rules and notes, and a numbered figure, then ``texts`` as they are. It needs no outside resources and
    prints on A4."""

    def e(text: str) -> str:
        text = html.escape(text.rstrip()).replace("R^2", "R<sup>2</sup>")
        # significance stars after a number, or at the start of a note; not inside names such as Mkt*RF
        return re.sub(r"(?:(?<=[\d)])|^|(?<=\s))\*{1,2}(?=\s|$)", lambda m: f"<sup>{m.group()}</sup>", text)

    out = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{html.escape(title)}</title><style>{_CSS}</style></head><body><main>",
        f"<h1>{e(title)}</h1>",
    ]
    if meta:
        out.append(f'<p class="meta">{e("; ".join(meta))}</p>')
    figures = 0
    for k, t in enumerate(tables, 1):
        out.append(f'<div class="table"><p class="caption"><b>Table {k}.</b> {e(t.title)}</p>')
        if t.rows:
            out.append("<table><thead>")
            if t.group:
                label, first, span = t.group
                cells = ["<th></th>"] * first + [f'<th class="group" colspan="{span}">{e(label)}</th>']
                cells += ["<th></th>"] * (len(t.headers) - first - span)
                out.append("<tr>" + "".join(cells) + "</tr>")
            out.append("<tr>" + "".join(f"<th>{e(h)}</th>" for h in t.headers) + "</tr></thead><tbody>")
            stat = t.headers.index("Statistic") if "Statistic" in t.headers else -1
            for r in t.rows:
                cells = []
                for i, c in enumerate(r):
                    if i == stat:  # a fixed slot for the stars keeps the decimals aligned
                        num = c.rstrip().rstrip("*")
                        mark = c.rstrip()[len(num) :]
                        cells.append(f'<td>{html.escape(num)}<sup class="stars">{mark}</sup></td>')
                    else:
                        cells.append(f"<td>{e(c)}</td>")
                out.append("<tr>" + "".join(cells) + "</tr>")
            out.append("</tbody></table>")
        if t.notes:
            out.append(f'<p class="notes"><i>Notes:</i> {e(" ".join(t.notes))}</p>')
        out.append("</div>")
        if t.figure:
            figures += 1
            out.append(
                f"<figure>{t.figure}<figcaption><b>Figure {figures}.</b> {e(t.caption)}</figcaption></figure>"
            )
    out += [f"<pre>{html.escape(text)}</pre>" for text in texts]
    out.append(f"<footer>{e(_footer())}</footer></main></body></html>")
    return "\n".join(out) + "\n"
