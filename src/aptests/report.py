"""Tables for reports: one layout, rendered as aligned terminal text, Markdown or HTML."""

from __future__ import annotations

import html
from dataclasses import dataclass, field

from ._common import TestResult

TEST_HEADERS = ("Test", "Statistic", "Distribution", "p-value", "", "Null")
STARS_NOTE = "* p < 0.05, ** p < 0.01."


@dataclass(frozen=True)
class Table:
    """A titled table of formatted cells, with notes printed under it."""

    title: str
    headers: tuple[str, ...] = ()
    rows: list[tuple[str, ...]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def pvalue(p: float) -> str:
    return "< 1e-300" if p == 0 else f"{p:.1e}" if p < 1e-4 else f"{p:.4f}"


def stars(p: float) -> str:
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def result_row(res: TestResult) -> tuple[str, ...]:
    dist = res.distribution + ("(" + ", ".join(f"{d:g}" for d in res.df) + ")" if res.df else "")
    return (res.name, f"{res.statistic:.4g}", dist, pvalue(res.pvalue), stars(res.pvalue), res.null)


def results_table(title: str, results: list[tuple[str, TestResult | str]]) -> Table:
    """A table of tests; a test given as a string (why it did not run) becomes a note."""
    rows: list[tuple[str, ...]] = []
    notes: list[str] = []
    for name, res in results:
        if isinstance(res, str):
            rows.append((name, "-", "-", "-", "", "not run"))
            notes.append(f"{name} not run: {res}")
        else:
            rows.append(result_row(res))
    return Table(title, TEST_HEADERS, rows, [*notes, STARS_NOTE])


_NUMERIC = {"Statistic", "p-value", "Estimate", "Std. error"}


def _right(header: str) -> bool:
    return header in _NUMERIC or header.startswith("t ")


def to_text(title: str, tables: list[Table], *, color: bool = False) -> str:
    """Aligned plain text; with ``color``, ANSI bold yellow marks significant tests."""
    out = [title, "=" * len(title)]
    for t in tables:
        out += ["", t.title, "-" * len(t.title)]
        if t.rows:
            widths = [max(len(h) or 2, *(len(r[i]) for r in t.rows)) for i, h in enumerate(t.headers)]

            def line(
                cells: tuple[str, ...], widths: list[int] = widths, headers: tuple[str, ...] = t.headers
            ) -> str:
                parts = []
                for cell, w, h in zip(cells, widths, headers, strict=True):
                    text = cell.rjust(w) if _right(h) else cell.ljust(w)
                    if color and h == "" and cell:
                        text = f"\x1b[1;33m{text}\x1b[0m"
                    parts.append(text)
                return "  ".join(parts).rstrip()

            out.append(line(t.headers))
            out.append("  ".join("-" * w for w in widths))
            out += [line(r) for r in t.rows]
        out += t.notes
    return "\n".join(out)


def to_markdown(title: str, tables: list[Table]) -> str:
    """GitHub-flavoured Markdown, one ``##`` section per table."""
    out = [f"# {title}"]
    for t in tables:
        out += ["", f"## {t.title}"]
        if t.rows:
            esc = [tuple(c.replace("|", "\\|") for c in r) for r in [t.headers, *t.rows]]
            out += ["", "| " + " | ".join(esc[0]) + " |"]
            out.append("|" + "|".join("---:" if _right(h) else ":---" for h in t.headers) + "|")
            out += ["| " + " | ".join(r) + " |" for r in esc[1:]]
        if t.notes:
            out += ["", *(n + "  " for n in t.notes[:-1]), t.notes[-1]]
    return "\n".join(out) + "\n"


_CSS = (
    "body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#222}"
    "table{border-collapse:collapse;margin:.5rem 0}th,td{padding:.25rem .75rem;border-bottom:1px solid #ddd}"
    "th{text-align:left}.num{text-align:right;font-variant-numeric:tabular-nums}"
    "p.note{color:#555;margin:.2rem 0;font-size:.9rem}.sig{font-weight:bold;color:#b45309}"
)


def to_html(title: str, tables: list[Table]) -> str:
    """A standalone HTML page with no outside resources."""
    e = html.escape
    out = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>{e(title)}</title><style>{_CSS}</style></head><body>",
        f"<h1>{e(title)}</h1>",
    ]
    for t in tables:
        out.append(f"<h2>{e(t.title)}</h2>")
        if t.rows:
            out.append(
                "<table><thead><tr>" + "".join(f"<th>{e(h)}</th>" for h in t.headers) + "</tr></thead><tbody>"
            )
            for r in t.rows:
                cells = []
                for c, h in zip(r, t.headers, strict=True):
                    cls = "num" if _right(h) else "sig" if h == "" and c else ""
                    cells.append(f'<td class="{cls}">{e(c)}</td>' if cls else f"<td>{e(c)}</td>")
                out.append("<tr>" + "".join(cells) + "</tr>")
            out.append("</tbody></table>")
        out += [f'<p class="note">{e(n)}</p>' for n in t.notes]
    out.append("</body></html>")
    return "\n".join(out) + "\n"
