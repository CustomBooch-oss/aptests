from __future__ import annotations

import re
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
    assert "T = 300" in out and "Beta test, Mkt-RF" in out and "RF" not in out.replace("Mkt-RF", "")


def test_report_command_writes_the_format_the_file_name_asks_for(tmp_path: Path) -> None:
    a, b, *_ = _files(tmp_path)
    for name, start in [
        ("r.html", "<!DOCTYPE html>"),
        ("r.md", "# Evaluation of a linear factor model"),
        ("r.txt", "Evaluation of a linear factor model"),
    ]:
        main(
            [
                "report",
                "--percent",
                str(a),
                str(b),
                "--factor-columns",
                "Mkt-RF",
                "--lags",
                "auto",
                "-o",
                str(tmp_path / name),
            ]
        )
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert text.startswith(start) and "1 factor: Mkt-RF" in text


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--lags", "two"], "--lags must be an integer"),
        (["--bootstrap", "-5"], "--bootstrap must be a non-negative"),
        (["--bootstrap", "19"], "--bootstrap needs at least 99 draws"),
        (["--bootstrap", "99", "--lags", "llsw"], "--bootstrap needs an integer --lags"),
        (["--bootstrap", "99", "--lags", "andrews"], "--bootstrap needs an integer --lags"),
        (["--risk-free", "Rf"], "--risk-free column 'Rf'"),
        (["--total-returns"], "--total-returns needs --risk-free"),
        (["--factor-columns", "Mkt-RF,HML"], "--factor-columns not in"),
        ([], "column 'RF', which looks like the risk-free rate; pass --risk-free RF"),
        (["--factor-columns", ""], "must name distinct columns"),
        (["--factor-columns", "SMB,SMB"], "must name distinct columns"),
        (["--risk-free", "RF", "--factor-columns", "SMB,RF"], "includes the --risk-free column 'RF'"),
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
        main(["report", str(a), str(b), "--risk-free", "RF", "--percent"])
    assert "dropna" in capsys.readouterr().err
    assert main(["report", str(a), str(b), "--risk-free", "RF", "--percent", "--dropna", "--no-color"]) == 0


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


def _clean(tmp_path: Path) -> tuple[Path, Path, str]:
    """The clean files, and the summary the CLI prints for them."""
    a, b, *_ = _files(tmp_path)
    args = ["report", str(a), str(b), "--risk-free", "RF", "--total-returns", "--percent", "--no-color"]
    return a, b, _run(args)


def _run(args: list[str]) -> str:
    import contextlib
    import io

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main(args)
    return out.getvalue()


def _report(a: Path, b: Path, *extra: str) -> str:
    return _run(
        ["report", str(a), str(b), "--risk-free", "RF", "--total-returns", "--percent", "--no-color", *extra]
    )


def test_report_command_reads_french_files_as_downloaded(tmp_path: Path, capsys) -> None:
    a, b, expected = _clean(tmp_path)
    frame = pd.read_csv(b, index_col=0)
    body = frame.to_csv(lineterminator="\n").replace(",", ",   ")  # French pads values with spaces
    raw = tmp_path / "F-F_Research_Data_Factors.csv"
    raw.write_text(
        "This file was created by CMPT_ME_BEME_RETS using the 202610 CRSP database.\n"
        "The 1-month TBill rate data until 202405 are from Ibbotson and Associates, Inc.\n\n"
        + body.replace("\n", "\n\n")  # doubled line ends, as some Windows tools write
        + "\n Annual Factors: January-December \n"
        + frame.iloc[:3].to_csv(lineterminator="\n")
        + "\nCopyright 2026 Eugene F. Fama and Kenneth R. French\n",
        encoding="utf-8",
    )
    assert _report(a, raw) == expected
    assert "300 dates in both files" in capsys.readouterr().err


def test_report_command_matches_dates_written_in_different_ways_and_orders(tmp_path: Path) -> None:
    a, b, expected = _clean(tmp_path)
    assets = pd.read_csv(a, index_col=0)
    month = pd.PeriodIndex(assets.index, freq="M")
    for name, index in [
        ("end.csv", month.to_timestamp(how="end").strftime("%Y-%m-%d")),
        ("yyyymm.csv", month.strftime("%Y%m")),
        ("words.csv", month.strftime("%b %Y")),
    ]:
        other = assets.set_axis(index).iloc[::-1]  # also newest first
        other.to_csv(tmp_path / name)
        assert _report(tmp_path / name, b) == expected, name


def test_report_command_reads_semicolon_files_with_decimal_commas(tmp_path: Path) -> None:
    a, b, expected = _clean(tmp_path)
    euro = tmp_path / "euro.csv"
    pd.read_csv(a, index_col=0).to_csv(euro, sep=";", decimal=",")
    assert _report(euro, b) == expected


def test_report_command_reads_french_missing_codes_as_missing(tmp_path: Path, capsys) -> None:
    a, b, _ = _clean(tmp_path)
    assets = pd.read_csv(a, index_col=0)
    assets.iloc[10, 2], assets.iloc[20, 4] = -99.99, -999
    assets.to_csv(a)
    with pytest.raises(SystemExit):
        _report(a, b)
    err = capsys.readouterr().err
    assert "read 2 values of -99.99 or -999" in err and "pass --dropna" in err
    assert "T = 298" in _report(a, b, "--dropna")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.assign(note="x"), "column(s) 'note' are not numbers"),
        (
            lambda f: f.assign(p="1.5%"),
            "one return series; delete the % signs and give the returns as percent",
        ),
        (lambda f: f.assign(p="1,5"), "every other column one return series\n"),
        (lambda f: pd.concat([f, f.iloc[[7]]]), "date 2000-09-01 appears more than once"),
        (lambda f: f.set_axis([f"day {i}" for i in range(len(f))]), "cannot read the dates"),
        (
            lambda f: f.set_axis(pd.period_range("1950-01", periods=len(f), freq="M").astype(str)),
            "share no dates",
        ),
        (lambda f: f.iloc[::3], "different frequencies"),  # quarterly against monthly
        (  # day-first dates, which pandas would read month-first as days of January
            lambda f: f.set_axis(pd.PeriodIndex(f.index, freq="M").strftime("01/%m/%Y")),
            "read differently day-first and month-first",
        ),
    ],
)
def test_report_command_explains_what_is_wrong_with_a_file(tmp_path: Path, capsys, change, message) -> None:
    a, b, _ = _clean(tmp_path)
    change(pd.read_csv(a, index_col=0)).to_csv(a)
    with pytest.raises(SystemExit):
        _report(a, b)
    assert message in capsys.readouterr().err


def test_report_command_refuses_a_file_without_a_table(tmp_path: Path, capsys) -> None:
    a, b, _ = _clean(tmp_path)
    a.write_text("just a note\n\nand another\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        _report(a, b)
    assert "no table found" in capsys.readouterr().err


def test_report_command_warns_when_the_units_look_wrong(tmp_path: Path, capsys) -> None:
    a, b, _ = _clean(tmp_path)
    with pytest.raises(SystemExit):
        _run(["report", str(a), str(b), "--risk-free", "RF", "--total-returns", "--no-color"])
    assert "look like percent: pass --percent" in capsys.readouterr().err
    _run(["check", str(a), str(b), "--risk-free", "RF", "--total-returns"])
    assert "if the files are in percent, pass --percent" in capsys.readouterr().err
    decimals = tmp_path / "decimals.csv"
    (pd.read_csv(a, index_col=0) / 100).to_csv(decimals)
    _run(["report", str(decimals), str(b), "--percent", "--no-color", "--factor-columns", "Mkt-RF,SMB"])
    assert "leave out --percent" in capsys.readouterr().err


def test_report_command_refuses_folders_and_files_that_are_not_text(tmp_path: Path, capsys) -> None:
    _, b, _ = _clean(tmp_path)
    for bad, message in [
        (tmp_path, "is a folder, not a CSV file"),
        (tmp_path / "book.csv", "is not a text CSV file"),
    ]:
        (tmp_path / "book.csv").write_bytes(b"PK\x03\x04\x00\x00binary")
        with pytest.raises(SystemExit):
            _report(bad, b)
        assert message in capsys.readouterr().err


def test_report_command_reads_excel_unicode_text_files(tmp_path: Path) -> None:
    a, b, expected = _clean(tmp_path)
    unicode_text = tmp_path / "unicode.txt"
    pd.read_csv(a, index_col=0).to_csv(unicode_text, sep="\t", encoding="utf-16")
    assert _report(unicode_text, b) == expected


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (lambda t: t.split("\n", 1)[1], "the first line starts with a date, not column names"),
        (lambda t: re.sub(r"\n2001-03,[^\n]*", "\n2001-03,1.0", t), "the row for 2001-03 has 2 fields"),
    ],
)
def test_report_command_explains_a_missing_header_or_a_short_row(
    tmp_path: Path, capsys, text, message
) -> None:
    a, b, _ = _clean(tmp_path)
    a.write_text(text(a.read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(SystemExit):
        _report(a, b)
    assert message in capsys.readouterr().err


def test_report_command_explains_an_output_path_it_cannot_write(tmp_path: Path, capsys) -> None:
    a, b, _ = _clean(tmp_path)
    for out, message in [(tmp_path, "is a directory"), (tmp_path / "no" / "r.html", "cannot write")]:
        with pytest.raises(SystemExit):
            _report(a, b, "-o", str(out))
        assert message in capsys.readouterr().err


def test_report_command_adds_reproducible_bootstrap_results(tmp_path: Path) -> None:
    a, b, *_ = _files(tmp_path)
    texts = []
    for name in ("one.txt", "two.txt"):
        main(
            [
                "report",
                "--percent",
                str(a),
                str(b),
                "--risk-free",
                "RF",
                "--bootstrap",
                "99",
                "--seed",
                "3",
                "-o",
                str(tmp_path / name),
            ]
        )
        texts.append((tmp_path / name).read_text(encoding="utf-8"))
    assert texts[0] == texts[1]
    assert "Bootstrap" in texts[0] and "bootstrap, 99 draws" in texts[0]


def test_report_command_reads_semicolons_with_decimal_points_and_quoted_names(tmp_path: Path) -> None:
    a, b, expected = _clean(tmp_path)
    for path in (a, b):
        pd.read_csv(path, index_col=0).to_csv(path.with_suffix(".semi.csv"), sep=";")
    assert _report(a.with_suffix(".semi.csv"), b.with_suffix(".semi.csv")) == expected
    named = pd.read_csv(a, index_col=0)
    named.columns = ["small, low", *named.columns[1:]]
    named.to_csv(tmp_path / "named.csv")
    assert "small, low" in _report(tmp_path / "named.csv", b)


def test_report_command_names_the_row_without_a_date(tmp_path: Path, capsys) -> None:
    a, b, _ = _clean(tmp_path)
    lines = a.read_text(encoding="utf-8").splitlines()
    lines[4] = lines[4][lines[4].index(",") :]
    a.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["report", str(a), str(b)])
    assert "the date is missing in data row 4" in capsys.readouterr().err


def _european(text: str, sep: str) -> str:
    return text.replace(",", sep).replace(".", ",")


@pytest.mark.parametrize(
    "change",
    [
        lambda t: _european(t, "\t"),
        lambda t: (
            "Returns, by size, from 2000, in percent, before costs, A, B, C, D, E\n\n" + _european(t, ";")
        ),
        lambda t: t.replace("\n", ",\n"),  # a separator at the end of every line
        lambda t: t + ",,,,,,\n" * 3,  # the empty rows spreadsheets add
    ],
)
def test_report_command_reads_spreadsheet_exports(tmp_path: Path, change) -> None:
    a, b, expected = _clean(tmp_path)
    a.write_text(change(a.read_text(encoding="utf-8")), encoding="utf-8")
    assert _report(a, b) == expected


def test_report_command_takes_numbers_as_column_names(tmp_path: Path) -> None:
    a, b, _ = _clean(tmp_path)
    _, rows = a.read_text(encoding="utf-8").split("\n", 1)
    a.write_text(",1,2,3,4,5,6\n" + rows, encoding="utf-8")  # deciles
    assert "6 test assets; T = 300" in _report(a, b)


@pytest.mark.parametrize("sep", [",", ";"])
def test_report_command_never_takes_the_first_row_of_returns_for_the_header(
    tmp_path: Path, capsys, sep
) -> None:
    a, b, _ = _clean(tmp_path)
    rows = pd.read_csv(a, index_col=0).to_csv(header=False, float_format="%.6e", lineterminator="\n")
    a.write_text(rows if sep == "," else _european(rows, sep), encoding="utf-8")
    with pytest.raises(SystemExit):
        _report(a, b)
    assert "the first line starts with a date" in capsys.readouterr().err


def test_report_command_refuses_a_negative_seed(tmp_path: Path, capsys) -> None:
    a, b, _ = _clean(tmp_path)
    with pytest.raises(SystemExit):
        _report(a, b, "--bootstrap", "99", "--seed", "-1")
    assert "--seed must be a non-negative integer" in capsys.readouterr().err


def test_output_never_overwrites_a_data_file(tmp_path: Path, capsys) -> None:
    a, b, *_ = _files(tmp_path)
    before = a.read_bytes()
    with pytest.raises(SystemExit):
        main(["report", str(a), str(b), "--risk-free", "RF", "-o", str(tmp_path / "." / "assets.csv")])
    assert "is one of the data files" in capsys.readouterr().err
    assert a.read_bytes() == before


def test_report_command_refuses_an_output_format_it_cannot_write(tmp_path: Path, capsys) -> None:
    a, b, _ = _clean(tmp_path)
    with pytest.raises(SystemExit):
        _report(a, b, "-o", str(tmp_path / "report.pdf"))
    err = capsys.readouterr().err
    assert "use a name ending in .html, .md or .txt" in err and "usage: aptests report" in err
    assert not (tmp_path / "report.pdf").exists()


def test_a_risk_free_column_left_unnamed_is_explained_with_the_full_command_for_french_files(
    tmp_path: Path, capsys
) -> None:
    a, b, _ = _clean(tmp_path)
    with pytest.raises(SystemExit):
        main(["report", str(a), str(b)])
    assert "--percent --risk-free RF --total-returns" in capsys.readouterr().err


def test_check_gives_no_numpy_warning_when_every_test_asset_value_is_missing(tmp_path: Path) -> None:
    import warnings

    dates = [f"{2000 + m // 12}{m % 12 + 1:02d}" for m in range(24)]
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("date,x\n" + "".join(f"{d},-99.99\n" for d in dates), encoding="utf-8")
    b.write_text(
        "date,mkt\n" + "".join(f"{d},{0.01 * (i % 5)}\n" for i, d in enumerate(dates)), encoding="utf-8"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert main(["check", str(a), str(b)]) == 1


def test_lags_and_seed_reach_the_tests(tmp_path: Path) -> None:
    a, b, r, f, rf = _files(tmp_path)
    lagged = apt.evaluate(
        pd.DataFrame(r - rf[:, None], columns=[f"p{i}" for i in range(6)]),
        pd.DataFrame(f, columns=["Mkt-RF", "SMB"]),
        risk_free=rf,
        lags=4,
        bootstrap=99,
        rng=7,
    )
    assert _report(a, b, "--lags", "4", "--bootstrap", "99", "--seed", "7") == lagged.summary() + "\n"


def test_check_explains_a_file_without_factors_and_module_exit_codes_reach_the_shell(
    tmp_path: Path, capsys
) -> None:
    a, b, *_ = _files(tmp_path)
    only = tmp_path / "rf.csv"
    pd.read_csv(b, index_col=0)[["RF"]].to_csv(only)
    with pytest.raises(SystemExit) as exit_info:
        main(["check", str(a), str(only), "--percent", "--risk-free", "RF"])
    assert exit_info.value.code == 2 and "factors is empty" in capsys.readouterr().err
    run = [sys.executable, "-m", "aptests", "check", str(a), str(b), "--factor-columns", "SMB"]
    assert subprocess.run(run, capture_output=True, check=False).returncode == 1  # percent: an issue


def test_factor_names_with_a_comma_and_a_lower_case_risk_free_column(tmp_path: Path, capsys) -> None:
    a, b, *_ = _files(tmp_path)
    named = tmp_path / "named.csv"
    pd.read_csv(b, index_col=0).rename(columns={"SMB": "Small, Big", "RF": "risk_free"}).to_csv(named)
    out = _run(["report", str(a), str(named), "--percent", "--factor-columns", 'Mkt-RF, "Small, Big"'])
    assert "2 factors: Mkt-RF, Small, Big" in out
    with pytest.raises(SystemExit):
        main(["report", str(a), str(named), "--percent"])
    assert "'risk_free', which looks like the risk-free rate" in capsys.readouterr().err


def test_the_version_option_prints_the_version(capsys) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0 and capsys.readouterr().out == f"aptests {apt.__version__}\n"


def test_the_note_on_excess_returns_appears_only_with_a_risk_free_rate_and_no_total_returns(
    tmp_path: Path, capsys
) -> None:
    a, b, *_ = _files(tmp_path)
    note = "taking the test assets as excess returns"
    main(["report", str(a), str(b), "--percent", "--risk-free", "RF"])
    assert note in capsys.readouterr().err
    main(["report", str(a), str(b), "--percent", "--risk-free", "RF", "--total-returns"])
    assert note not in capsys.readouterr().err
    main(["report", str(a), str(b), "--percent", "--factor-columns", "Mkt-RF,SMB"])
    assert note not in capsys.readouterr().err
