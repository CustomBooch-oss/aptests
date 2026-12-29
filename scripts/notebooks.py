"""Write notebooks/ from the pages in docs/how-to/: run this after editing one of them.

    python scripts/notebooks.py

The printed results are left out, since running the notebook shows them. tests/test_docs.py fails when a
notebook does not match its page.
"""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted((ROOT / "docs" / "how-to").glob("*.md"))
SITE = "https://custombooch-oss.github.io/aptests/"


def _absolute(link: re.Match[str]) -> str:
    """A link to another page of the docs, as an address on the site."""
    path, _, anchor = link[1].partition("#")
    path = path.removeprefix("../") if path.startswith("../") else f"how-to/{path}"
    return f"]({SITE}{path.removesuffix('.md')}/{'#' + anchor if anchor else ''})"


def _open(box: re.Match[str]) -> str:
    """A box of the site as a bold title and its text: notebooks do not know the box."""
    return f"**{box[1]}**\n\n{textwrap.dedent(box[2]).strip()}\n\n"


def notebook(page: Path) -> str:
    """The notebook of a page, as JSON."""
    text = re.sub(r"\[Open this page as a notebook.*\n", "", page.read_text(encoding="utf-8"))
    cells = [("code", "%pip install -q aptests pandas")]
    for i, part in enumerate(re.split(r"^```python\n(.*?)^```\n", text, flags=re.S | re.M)):
        if i % 2 == 0:
            part = re.sub(r"\]\(((?!https?:)[^)]+)\)", _absolute, part)
            part = re.sub(r"\\\((.+?)\\\)", r"$\1$", part)
            part = re.sub(r"\\\[(.+?)\\\]", r"$$\1$$", part)
            part = re.sub(r"^(?:\?\?\?|!!!) \w+ \"(.+)\"\n((?:(?: {4}.*)?\n)+)", _open, part, flags=re.M)
            part = re.sub(r"^On this website, .*\n", "", part, flags=re.M)
            if i:  # the output printed under a code block; the block at the top of the page stays
                part = re.sub(r"\A\n```\n.*?^```\n", "", part, flags=re.S | re.M)
        if part.strip():
            cells.append(("code" if i % 2 else "markdown", part.strip()))
    cells[0], cells[1] = cells[1], cells[0]  # the title first
    out = []
    for n, (kind, source) in enumerate(cells):
        cell = {"cell_type": kind, "id": f"cell-{n}", "metadata": {}, "source": source.splitlines(True)}
        out.append(cell | ({"execution_count": None, "outputs": []} if kind == "code" else {}))
    kernel = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    return json.dumps({"cells": out, "metadata": kernel, "nbformat": 4, "nbformat_minor": 5}, indent=1) + "\n"


if __name__ == "__main__":
    for page in PAGES:
        target = ROOT / "notebooks" / f"{page.stem}.ipynb"
        target.write_text(notebook(page), encoding="utf-8")
        print(target.relative_to(ROOT))
