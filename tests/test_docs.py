import re
import runpy
import zipfile
from pathlib import Path

import numpy as np
import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = sorted(p for p in DOCS.rglob("*.md") if "```python" in p.read_text(encoding="utf-8"))


def _made_up_library(url: str, path: str) -> tuple[str, None]:
    """Stands in for urlretrieve: a file laid out as Kenneth French's, 1963-07 to 2023-12, in percent."""
    rng = np.random.default_rng(0)
    factors = 0.5 + 4 * rng.standard_normal((726, 3))
    if "Factors" in url:
        names, values = ["Mkt-RF", "SMB", "HML", "RF"], np.column_stack([factors, np.full(726, 0.3)])
    else:
        names = [f"P{j}" for j in range(25)]
        values = factors @ rng.uniform(0.5, 1.5, (3, 25)) + 2 * rng.standard_normal((726, 25))
    months = [f"{1963 + m // 12}{m % 12 + 1:02d}" for m in range(6, 732)]
    rows = [",".join([d, *(f"{v:.4f}" for v in row)]) for d, row in zip(months, values, strict=True)]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("table.csv", "\n".join(["Made up", "", "," + ",".join(names), *rows, ""]))
    return path, None


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(DOCS).as_posix())
def test_every_python_example_in_the_docs_runs(page, monkeypatch, tmp_path):
    monkeypatch.setattr("urllib.request.urlretrieve", _made_up_library)
    monkeypatch.chdir(tmp_path)  # some examples write files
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


def test_the_docs_load_no_script_from_another_site() -> None:
    config = (DOCS.parent / "mkdocs.yml").read_text(encoding="utf-8")
    scripts = re.findall(r"^  - (\S+\.js)\b", config.split("extra_javascript:")[1].split("plugins:")[0], re.M)
    assert len(scripts) == 2 and not any("//" in script for script in scripts)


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


def test_the_notebooks_are_those_of_the_how_to_pages() -> None:
    script = runpy.run_path(str(DOCS.parent / "scripts" / "notebooks.py"))
    folder = DOCS.parent / "notebooks"
    assert sorted(p.stem for p in folder.glob("*.ipynb")) == [p.stem for p in script["PAGES"]]
    for page in script["PAGES"]:
        text = (folder / f"{page.stem}.ipynb").read_text(encoding="utf-8")
        assert text == script["notebook"](page), "run python scripts/notebooks.py"
