"""The words of messages and reports that depend on the data: each names the right thing, and is left out
where it would be false."""

from __future__ import annotations

import dataclasses
import io
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import aptests as apt
from aptests import _inputs, _results
from aptests._dates import parse_dates
from aptests.cli import main

RNG = np.random.default_rng(0)
T = 240
F = 0.005 + 0.04 * RNG.standard_normal((T, 3))
R = F @ RNG.uniform(0.5, 1.5, (3, 10)) + 0.02 * RNG.standard_normal((T, 10))
NOISE = RNG.standard_normal((T, 10))
MONTHS = pd.date_range("2000-01-31", periods=24, freq=pd.offsets.MonthEnd())


def _with(x: np.ndarray, rows: Any, column: int, value: float) -> np.ndarray:
    out = x.copy()
    out[rows, column] = value
    return out


def _proportional() -> np.ndarray:
    """Assets with twice the beta on the second factor as on the first, exactly."""
    x = np.column_stack([np.ones(T), F[:, :2]])
    e = NOISE - x @ np.linalg.lstsq(x, NOISE, rcond=None)[0]
    b: np.ndarray = np.linspace(0.5, 1.5, 10)
    return np.outer(F[:, 0] + 2 * F[:, 1], b) + 0.02 * e


def _long(x: np.ndarray, name: str, dates: Any = MONTHS) -> pd.DataFrame:
    n = x.shape[1]
    return pd.DataFrame({"date": np.repeat(dates, n), "asset": np.tile(range(n), len(x)), name: x.ravel()})


def _coded_stocks() -> Any:
    c = _long(NOISE[:24], "value").assign(size=-99.99)
    return apt.characteristic_premia(_long(0.05 * NOISE[24:48], "ret"), c)


def _late_returns(dates: pd.DatetimeIndex) -> Any:
    """Characteristics on one date between those of the returns."""
    r, c = (_long(x, name, dates) for x, name in ((0.05 * NOISE[:24], "ret"), (NOISE[24:48], "size")))
    odd = c["date"] == dates[5]
    c.loc[odd, "date"] = dates[5] - pd.Timedelta(days=1)
    return apt.sort_portfolios(r, c, n_portfolios=2)


GRS = apt.grs(R, F)
SMALL, LARGE = "has values no larger than 1", "has values as large as 1e\\+09"


@pytest.mark.parametrize(
    ("call", "reason"),
    [
        (lambda: apt.sharpe_ratio(_with(R, 3, 1, 1e9)), f"returns column 1 {LARGE}"),
        (lambda: apt.sharpe_ratio(np.where(R > 0, 1e-12, -1e-12)), f"returns column 0 {SMALL}e-12"),
        (lambda: _inputs.check_regressors(R[:6, :8], "factors"), "8 columns are more than the number of"),
        (lambda: _inputs.check_regressors(F[:1], "factors"), "factors has 1 period; at least 2 are needed"),
        (
            lambda: apt.grs(
                _with(R, slice(0, 120), 0, np.nan), _with(F, slice(120, T), 0, np.nan), dropna=True
            ),
            "no period has complete data in both factors and test_assets",
        ),
        (lambda: apt.alphas(R, F, lags=2).pvalues("ols", fixed_b=True), r"'ols' is not one \(use 'robust'\)"),
        (lambda: parse_dates(pd, ["200001010000", "200001020000"], "x.csv"), "cannot read the dates"),
        (lambda: apt.monotonicity_test(R, bootstrap=0), "is a bootstrap test and needs at least 99 draws"),
        (_coded_stocks, "characteristic size has the value -99.99"),
        (lambda: _late_returns(MONTHS), "at the end of the month"),
        (
            lambda: _late_returns(pd.date_range("2000-01-07", periods=24, freq="7D")),
            "at the end of the period",
        ),
        (lambda: apt.beta_test(R[:13], F[:13]), r"needs T > N \+ K \+ 1; got T=13"),
        (lambda: apt.beta_test(R[:13], F[:13], null="equal"), r"needs T > N \+ K; got T=13"),
        (
            lambda: apt.beta_test(np.c_[F[:, 0], R], F),
            "test_assets column 0 is constant or an exact combination",
        ),
        (
            lambda: apt.beta_test(np.c_[R[:, 0] + F[:, 0], R], F, null="equal"),
            "differences of test_assets column '0 - 1' is constant or an exact combination",
        ),
        (lambda: apt.rank_test(R[:, :3], F), r"at least K test assets \(3\) plus one"),
        (lambda: apt.rank_test(R[:, :2], F, intercept=False), r"at least K test assets \(3\)$"),
        (lambda: apt.premia_test(R, F, F.mean(axis=0), method="zzz", lags=2), "method must be one of"),
        (lambda: apt.adjust_pvalues([GRS, GRS]), "for test results use tests_frame"),
        (lambda: apt.tests_frame(0.5), "and tuples of them$"),
        (lambda: apt.tests_frame(apt.alphas(R, F)), "this result has its own table"),
        (lambda: apt.fama_macbeth(_proportional(), F[:, :2]), "collinear with the intercept, so the risk"),
        (lambda: apt.fama_macbeth(_proportional(), F[:, :2], intercept=False), "betas are collinear, so the"),
        (lambda: apt.sdf_gmm(_proportional(), F[:, :2]), "factors are collinear with the intercept, so b"),
        (lambda: apt.sdf_gmm(_proportional(), F[:, :2], intercept=False), "the factors are collinear, so b"),
        (
            lambda: apt.fama_macbeth(R[:14], F[:14], weighting="gls", bootstrap=99, rng=0),
            "at least 11 are needed",
        ),
        (
            lambda: apt.four_split(R, np.c_[F[:, 0], np.r_[2 * F[:60, 0], F[60:, 1]]]),
            r"factors are collinear within block 1 of 4 \(periods 1 to 60\): factor_0, factor_1;",
        ),
        (
            lambda: apt.four_split(R, _with(F, slice(60, 120), 1, 0.01)),
            "constant within block 2 .*: factor_1;",
        ),
    ],
)
def test_a_refusal_names_its_own_reason(call: Callable[[], Any], reason: str) -> None:
    with pytest.raises((TypeError, ValueError), match=reason):
        call()


def test_equal_loadings_with_gaps_are_named_as_the_reason() -> None:
    r = 0.03 * RNG.standard_normal((200, 1)) + 1e-13 * RNG.standard_normal((200, 30))
    r[3:20, 2] = np.nan
    with pytest.raises(ValueError, match="the loadings are collinear with a constant"):
        apt.giglio_liao_xiu(r, F[:200, :1], n_components=1, unbalanced=True)


def test_lags_are_plain_integers_and_equal_results_are_equal() -> None:
    assert type(apt.sharpe_test(R[:, 0], R[:, 1], lags=np.int64(4)).lags) is int
    res = apt.characteristic_premia(0.05 * NOISE[:24], NOISE[24:48, :, None], lags=np.int64(2))
    assert type(res.lags) is int
    assert _results._same((float("nan"), 1.0), (float("nan"), 1.0)) and not _results._same(
        (np.nan, 1.0), (1.0, np.nan)
    )


def test_a_fixed_penalty_leaves_no_folds_to_report() -> None:
    res = apt.feng_giglio_xiu(R, F[:, :1], F[:, 1:], penalty=(1e-6, 1e-6, 1e-6))
    assert (res.folds, res.repeats) == (None, None)


def test_one_column_has_a_code_and_two_have() -> None:
    r = pd.DataFrame(100 * R[:60]).add_prefix("p")
    r.iloc[3, 0] = -99.0
    assert "column 'p0' has a value such as -99" in " ".join(apt.check_data(r, F[:60]).issues)
    r.iloc[4, 1] = -99.9
    assert "columns 'p0' and 'p1' have a value such as -99" in " ".join(apt.check_data(r, F[:60]).issues)


def test_the_advice_gives_the_reasons_that_hold() -> None:
    clean = apt.advise(R, F, traded=True).summary()
    assert "exact F with normal i.i.d. errors" in clean
    assert "fixed_b=True)" not in clean and "missing factor" not in clean
    r = np.hstack([R, R + 0.02 * NOISE]) + 0.02 * RNG.standard_normal((T, 1))
    shared = apt.advise(r, F, traded=True).summary()
    assert "(they share a component that stands out): a factor may be missing" in shared
    assert "biased if the missing factor is priced, so prefer giglio_xiu" in shared
    e = 0.02 * NOISE
    for i in range(1, T):
        e[i] += 0.5 * e[i - 1]
    auto = apt.advise(F @ np.ones((3, 10)) + e, F, traded=True).summary()
    assert "read the p-values with .pvalues('robust', fixed_b=True)" in auto
    assert "robust with fixed-b p-values" in auto and "exact F" not in auto


EVALUATED = apt.evaluate(R, F)


def _words(res: apt.EvaluationResult) -> str:
    return " ".join(res.summary().split())


def test_the_report_says_what_was_computed_and_how() -> None:
    plain = _words(EVALUATED)
    for part in (
        "; A|a_i|/A|r_i| = ",
        "corrected for sampling error = ",
        "Bayes factor for alpha = 0: ",
        "The beta tests assume errors i.i.d. over time.",
    ):
        assert part in plain
    for part in (
        "Bayesian test could not",
        "bootstrap (Burnside 2011)",
        "tests chosen by advise",
        "may not be",
    ):
        assert part not in plain
    drawn = _words(apt.evaluate(R, F, bootstrap=99, rng=0))
    assert "and bootstrap (Burnside 2011)" in drawn
    chosen = _words(apt.evaluate(R, F, choose=True))
    assert "tests chosen by advise; see the reasons below" in chosen
    assert "The beta tests assume errors i.i.d." not in chosen  # robust there
    auto = _words(apt.evaluate(R, F, lags="auto"))
    assert "Newey-West lags: auto (alphas " in auto and ", traded_premia_test " in auto


@pytest.mark.parametrize(
    ("betas", "rank", "sentence"),
    [
        ((), 0.0, None),
        ((), 0.5, "the rank test does"),
        ((1,), 0.0, "the beta test for factor_1 does"),
        ((1, 2), 0.5, "the beta test for factor_1, factor_2 and the rank test do"),
    ],
)
def test_the_report_names_the_tests_that_do_not_find_betas(
    betas: tuple[int, ...], rank: float, sentence: str | None
) -> None:
    assert isinstance(EVALUATED.beta_test, tuple) and isinstance(EVALUATED.rank_test, apt.TestResult)
    tests = tuple(
        dataclasses.replace(x, pvalue=0.5 if i in betas else 0.0) for i, x in enumerate(EVALUATED.beta_test)
    )
    ranked = dataclasses.replace(EVALUATED.rank_test, pvalue=rank)
    text = _words(dataclasses.replace(EVALUATED, beta_test=tests, rank_test=ranked))
    if sentence is None:
        assert "At the 5% level" not in text
    else:
        assert f"At the 5% level, {sentence} not reject: the risk premia may not be identified" in text


def test_a_test_that_failed_is_reported_with_its_reason_in_every_table() -> None:
    text = _words(dataclasses.replace(EVALUATED, rsquared_value_test="too short", bayes_alpha_test="too few"))
    for part in ("KRS R^2 = 1 could", "KRS R^2 = 0 could"):
        assert f"{part} not be computed: too short." in text
    assert "Barillas-Shanken Bayesian test could not be computed: too few." in text


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_the_command_line_uses_bold_and_hints_only_where_they_apply(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    dates = pd.period_range("2000-01", periods=T, freq="M").astype(str)
    a, b = str(tmp_path / "a.csv"), str(tmp_path / "b.csv")
    pd.DataFrame(R, dates).add_prefix("p").to_csv(a)
    pd.DataFrame(F, dates).add_prefix("f").assign(RF=30.0).to_csv(b)
    for extra, bold in (([], True), (["--no-color"], False)):
        with monkeypatch.context() as patch:
            patch.setattr("sys.stdout", out := _Terminal())
            assert main(["report", a, b, "--factor-columns", "f0,f1,f2", *extra]) == 0
        assert ("\x1b[1m" in out.getvalue()) == bold
    for extra, hint in (([], "pass --percent"), (["--percent"], "check that column")):
        with pytest.raises(SystemExit):
            main(["report", a, b, "--risk-free", "RF", *extra])
        assert hint in capsys.readouterr().err
