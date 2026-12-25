"""The example in each function's docstring runs and prints what it shows."""

from __future__ import annotations

import doctest
import inspect
import pathlib
import re

import pytest

import aptests as apt

FUNCTIONS = [n for n in apt.__all__ if inspect.isfunction(getattr(apt, n))]


@pytest.mark.parametrize("name", FUNCTIONS)
def test_the_example_of_every_function_prints_what_it_shows(
    name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # that of read_returns writes a file
    blocks = re.findall(r"```pycon\n(.*?)```", inspect.getdoc(getattr(apt, name)) or "", re.S)
    assert blocks, "the docstring has no example"
    report: list[str] = []
    for block in blocks:
        example = doctest.DocTestParser().get_doctest(block, {}, name, None, 0)
        doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE).run(example, out=report.append)
    assert not report, "".join(report)
