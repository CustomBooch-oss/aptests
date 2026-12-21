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


def test_sources_and_docs_hold_no_control_characters() -> None:
    # A lost backslash escape, such as the backslash of beta, turns into one and garbles the formula.
    root = Path(__file__).parents[1]
    for path in [*root.glob("src/**/*.py"), *root.glob("docs/**/*.md"), root / "README.md"]:
        bad = re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", path.read_text(encoding="utf-8"))
        assert not bad, f"{path.name}: {bad}"


@pytest.mark.skipif(not DOCS.exists(), reason="docs not in this distribution")
def test_every_public_function_has_a_grade_on_the_validation_page() -> None:
    import inspect

    import aptests as apt

    text = (DOCS / "validation.md").read_text(encoding="utf-8")
    table = text.split("## Strength of the evidence")[1].split("\n## ")[0]
    missing = [n for n in apt.__all__ if inspect.isfunction(getattr(apt, n)) and f"`{n}`" not in table]
    assert not missing, f"add these to the evidence table in docs/validation.md: {missing}"
