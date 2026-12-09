from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import aptests as apt
from aptests.cli import main

pd = pytest.importorskip("pandas")


def _files(tmp_path: Path) -> tuple[Path, Path, np.ndarray, np.ndarray, np.ndarray]:
    """Monthly files in percent, as Kenneth French publishes them; the factor file has one extra date."""
    rng = np.random.default_rng(0)
    t = 300
    f = np.column_stack([0.6 + 4.5 * rng.standard_normal(t), 0.2 + 3 * rng.standard_normal(t)])
    rf = np.full(t, 0.3)
    r = f @ rng.uniform(0.5, 1.5, (2, 6)) + 2 * rng.standard_normal((t, 6)) + rf[:, None]  # total returns
    dates = pd.period_range("2000-01", periods=t + 1, freq="M").astype(str)
    assets = pd.DataFrame(r, index=dates[1:], columns=[f"p{i}" for i in range(6)])
    factors = pd.DataFrame(np.column_stack([f, rf]), index=dates[1:], columns=["Mkt-RF", "SMB", "RF"])
    factors = pd.concat([pd.DataFrame([[0.0, 0.0, 0.0]], index=[dates[0]], columns=factors.columns), factors])
    a, b = tmp_path / "assets.csv", tmp_path / "factors.csv"
    assets.to_csv(a)
    factors.to_csv(b)
    return a, b, r / 100, f / 100, rf / 100


def test_report_command_matches_evaluate_on_the_shared_dates_in_decimals(tmp_path: Path, capsys) -> None:
    a, b, r, f, rf = _files(tmp_path)
    assert (
        main(["report", str(a), str(b), "--risk-free", "RF", "--total-returns", "--percent", "--no-color"])
        == 0
    )
    out = capsys.readouterr().out
    expected = apt.evaluate(
        pd.DataFrame(r - rf[:, None], columns=[f"p{i}" for i in range(6)]),
        pd.DataFrame(f, columns=["Mkt-RF", "SMB"]),
        risk_free=rf,
    )
    assert out == expected.summary() + "\n"
    assert "300 periods" in out and "Beta test, Mkt-RF" in out and "RF" not in out.replace("Mkt-RF", "")


def test_report_command_writes_the_format_the_file_name_asks_for(tmp_path: Path) -> None:
    a, b, *_ = _files(tmp_path)
    for name, start in [
        ("r.html", "<!DOCTYPE html>"),
        ("r.md", "# Model evaluation"),
        ("r.txt", "Model evaluation"),
    ]:
        main(["report", str(a), str(b), "--columns", "Mkt-RF", "--lags", "auto", "-o", str(tmp_path / name)])
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert text.startswith(start) and "1 factors" in text


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--lags", "two"], "--lags must be an integer"),
        (["--risk-free", "Rf"], "--risk-free column 'Rf'"),
        (["--total-returns"], "--total-returns needs --risk-free"),
        (["--columns", "Mkt-RF,HML"], "--columns not in"),
    ],
)
def test_report_command_rejects_bad_options_with_a_message(tmp_path: Path, capsys, extra, message) -> None:
    a, b, *_ = _files(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["report", str(a), str(b), *extra])
    assert exc.value.code == 2 and message in capsys.readouterr().err


def test_report_command_reports_unreadable_files_disjoint_dates_and_bad_data(tmp_path: Path, capsys) -> None:
    a, b, *_ = _files(tmp_path)
    with pytest.raises(SystemExit):
        main(["report", str(tmp_path / "missing.csv"), str(b)])
    assert "missing.csv" in capsys.readouterr().err
    other = tmp_path / "other.csv"
    pd.DataFrame({"x": [1.0, 2.0]}, index=["1990-01", "1990-02"]).to_csv(other)
    with pytest.raises(SystemExit):
        main(["report", str(a), str(other)])
    assert "share no dates" in capsys.readouterr().err
    assets = pd.read_csv(a, index_col=0)
    assets.iloc[3, 0] = np.nan
    assets.to_csv(a)
    with pytest.raises(SystemExit):
        main(["report", str(a), str(b), "--risk-free", "RF"])
    assert "dropna" in capsys.readouterr().err
    assert main(["report", str(a), str(b), "--risk-free", "RF", "--dropna", "--no-color"]) == 0


def test_report_command_explains_that_it_needs_pandas(tmp_path: Path, capsys, monkeypatch) -> None:
    import importlib

    real = importlib.import_module

    def no_pandas(name: str, *args: object) -> object:
        if name == "pandas":
            raise ImportError(name)
        return real(name, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(importlib, "import_module", no_pandas)
    with pytest.raises(SystemExit):
        main(["report", "a.csv", "b.csv"])
    assert "pip install pandas" in capsys.readouterr().err


def test_python_dash_m_aptests_runs_the_command_line() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "aptests", "--help"], capture_output=True, text=True, check=True
    )
    assert "report" in done.stdout
