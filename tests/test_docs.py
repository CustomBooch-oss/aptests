import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = sorted(p for p in DOCS.rglob("*.md") if "```python" in p.read_text(encoding="utf-8"))


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(DOCS).as_posix())
def test_every_python_example_in_the_docs_runs(page, capsys):
    blocks = re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S)
    namespace: dict = {}
    for block in blocks:  # blocks on one page build on each other
        exec(compile(block, str(page), "exec"), namespace)


@pytest.mark.skipif(not DOCS.exists(), reason="docs not in this distribution")
def test_mathjax_looks_for_the_delimiters_arithmatex_writes():
    # In a JS string "\(" is just "(", so the backslash must be doubled or no equation renders.
    config = (DOCS / "javascripts" / "mathjax.js").read_text(encoding="utf-8")
    for delimiter in ("\\\\(", "\\\\)", "\\\\[", "\\\\]"):
        assert f'"{delimiter}"' in config
