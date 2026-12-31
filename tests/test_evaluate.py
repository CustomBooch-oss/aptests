from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest

import aptests as apt


def _model(t: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    f = np.column_stack([0.006 + 0.045 * rng.standard_normal(t), 0.002 + 0.03 * rng.standard_normal(t)])
    return f, f @ rng.uniform(0.5, 1.5, (2, n)) + 0.02 * rng.standard_normal((t, n))


def test_evaluate_collects_the_same_results_as_the_individual_tests() -> None:
    f, r = _model(400, 8)
    rf = np.full(400, 0.003)
    ev = apt.evaluate(r, f, risk_free=rf, lags=2)
    assert ev.grs == apt.grs(r, f)
    assert not isinstance(ev.alphas, str)
    np.testing.assert_array_equal(
        ev.alphas.std_errors("robust"), apt.alphas(r, f, lags=2).std_errors("robust")
    )
    assert ev.pesaran_yamagata == apt.pesaran_yamagata(r, f)
    assert ev.beta_test == apt.beta_test(r, f)
    assert ev.rank_test == apt.rank_test(r, f, lags=2)
    assert ev.bayes_alpha_test == apt.bayes_alpha_test(r, f)
    assert not isinstance(ev.fama_macbeth, str)
    np.testing.assert_array_equal(ev.fama_macbeth.risk_premia, apt.fama_macbeth(r, f, lags=2).risk_premia)
    assert not isinstance(ev.hj_distance, str)
    assert ev.hj_distance.distance == apt.hj_distance(1 + r + rf[:, None], f, lags=2).distance
    assert (ev.nobs, ev.n_factors, ev.n_assets) == (400, 2, 8)
    text = " ".join(ev.summary().split())  # notes are wrapped
    for part in [
        "Newey-West lags: 2; * p < 0.05, ** p < 0.01",
        "all factor premia = 0 (Wald test of the risk premia)",
        "alpha is the common pricing error",
        "GRS",
        "Pesaran-Yamagata",
        "Barillas-Shanken",
        "Beta test",
        "Kleibergen-Paap",
        "misspecification-robust",
        "Jagannathan-Wang",
    ]:
        assert part in text


def test_evaluate_notes_when_the_premia_may_not_be_identified_and_when_the_rank_test_may_over_reject() -> (
    None
):
    f, r = _model(300, 6)
    useless = np.random.default_rng(1).standard_normal((300, 1))
    text = " ".join(apt.evaluate(r, np.hstack([f, useless])).summary().split())
    assert "the beta test for factor_2 and the rank test do not reject" in text
    assert "premia_test" in text
    assert "may not be identified" not in " ".join(apt.evaluate(r, f).summary().split())
    f, r = _model(300, 25)
    limits = " ".join(apt.evaluate(r, f, lags="andrews").summary().split())
    assert "over-rejects with many test assets" in limits and "The J test over-rejects" in limits
    usual = apt.evaluate(r, f)
    assert "over-rejects" not in usual.summary() and usual == apt.evaluate(r, f)


def test_evaluate_reports_why_a_test_could_not_run() -> None:
    f, r = _model(30, 40)
    ev = apt.evaluate(r, f)
    assert isinstance(ev.grs, str) and "T - K - N" in ev.grs
    assert not isinstance(ev.pesaran_yamagata, str)
    assert isinstance(ev.hj_distance, str)
    text = ev.summary()
    assert "GRS could not be computed: grs needs T - K - N" in text
    assert (
        "Table 7. Hansen-Jagannathan distance\nNotes: The distance could not be computed: pass risk_free"
        in text
    )


def test_evaluate_keeps_names_passes_the_bootstrap_on_and_checks_missing_values() -> None:
    pd = pytest.importorskip("pandas")
    f, r = _model(300, 6)
    factors = pd.DataFrame(f, columns=["mkt", "smb"])
    ev = apt.evaluate(r, factors, bootstrap=99, rng=1)
    assert "Beta test, mkt" in ev.summary()
    assert not isinstance(ev.rank_test, str) and "bootstrap" in ev.rank_test.distribution
    r[0, 0] = np.nan
    with pytest.raises(ValueError, match="dropna"):
        apt.evaluate(r, f)
    assert apt.evaluate(r, f, dropna=True).nobs == 299


def test_evaluate_runs_csrt_and_prints_highlights_only_on_a_terminal(capsys, monkeypatch) -> None:
    f, r = _model(400, 8)
    ev = apt.evaluate(r, f)
    assert ev.csrt == apt.csrt(r, f)
    ev.show()  # pytest's captured stdout is not a terminal
    plain = capsys.readouterr().out
    assert plain == ev.summary() + "\n" and "\x1b" not in plain
    ev.show(color=True)
    assert "\x1b[1m" in capsys.readouterr().out
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setenv("NO_COLOR", "1")
    ev.show()
    assert "\x1b" not in capsys.readouterr().out


def test_evaluate_saves_html_markdown_or_text_by_file_suffix(tmp_path) -> None:
    f, r = _model(300, 6)
    ev = apt.evaluate(r, f)
    for name, text in [("a.HTML", ev.to_html()), ("a.md", ev.to_markdown()), ("a.txt", ev.summary() + "\n")]:
        ev.save(tmp_path / name)
        assert (tmp_path / name).read_text(encoding="utf-8") == text
    with pytest.raises(IsADirectoryError, match="is a directory"):
        ev.save(tmp_path)
    with pytest.raises(ValueError, match="use a name ending in"):
        ev.save(tmp_path / "a.pdf")


def test_evaluate_and_compare_models_refuse_lags_and_seeds_up_front_rather_than_as_reasons() -> None:
    f, r = _model(120, 6)
    for lags in (120, 10**9):
        with pytest.raises(ValueError, match="lags must be less than the number of periods"):
            apt.evaluate(r, f, lags=lags)
        with pytest.raises(ValueError, match="lags must be less than the number of periods"):
            apt.compare_models(r, {"a": f}, lags=lags)
    with pytest.raises(ValueError):
        apt.evaluate(r, f, bootstrap=99, rng=-1)
    dates = (np.arange(120) // 12 + 2000) * 100 + np.arange(120) % 12 + 1
    with pytest.raises(ValueError, match=r"risk_free column .* looks like dates"):
        apt.evaluate(r, f, risk_free=dates)


def test_evaluate_uses_the_same_periods_for_every_test_when_the_risk_free_rate_is_missing() -> None:
    rng = np.random.default_rng(3)
    f = 0.005 + 0.04 * rng.standard_normal((150, 2))
    r = f @ rng.normal(1, 0.5, (2, 6)) + 0.03 * rng.standard_normal((150, 6))
    rf = np.full(150, 0.002)
    rf[5] = np.nan
    expected = str(apt.evaluate(*(np.delete(x, 5, 0) for x in (r, f)), risk_free=np.delete(rf, 5)))
    res = apt.evaluate(r, f, risk_free=rf, dropna=True)
    note = " (1 of 150 periods dropped)"
    assert note in str(res) and str(res).replace(note, "").split() == expected.split()
    assert (res.nobs, res.n_dropped, res.grs.n_dropped, res.hj_distance.test.n_dropped) == (149, 1, 1, 1)
    res = apt.evaluate(pd.DataFrame(r).add_prefix("p"), pd.DataFrame(f), risk_free=pd.Series(rf), dropna=True)
    assert res.nobs == 149 and res.alphas.names[0] == "p0"
    assert apt.evaluate(pl.DataFrame(r), pl.DataFrame(f), risk_free=rf, dropna=True).nobs == 149
    assert apt.evaluate(r, f, risk_free=rf).hj_distance == "risk_free contains NaN or infinite values"


def test_evaluate_refuses_a_risk_free_rate_on_other_dates_than_the_factors() -> None:
    f, r = _model(240, 6)
    dates = pd.period_range("2000-01", periods=240, freq="M")
    rate = pd.Series(np.full(240, 0.003), index=dates + 1)
    with pytest.raises(ValueError, match="factors and risk_free have different indexes"):
        apt.evaluate(r, pd.DataFrame(f, index=dates), risk_free=rate)


def test_with_automatic_lags_the_summary_gives_the_number_each_test_used() -> None:
    f, r = _model(240, 8)
    ev = apt.evaluate(r, f, lags="auto")
    header = " ".join(ev.summary().split())  # the line wraps
    assert f"Newey-West lags: auto (alphas {ev.alphas.lags}, " in header
    assert f"fama_macbeth {ev.fama_macbeth.lags}" in header
    assert "Newey-West lags: 3;" in " ".join(apt.evaluate(r, f, lags=3).summary().split())


def test_the_j_and_hj_tables_warn_of_over_rejection_with_many_assets_for_the_periods() -> None:
    f, r = _model(240, 25)
    many = " ".join(apt.evaluate(r, f, risk_free=np.full(240, 0.002), lags="andrews").summary().split())
    assert many.count("over-rejects unless T is many times N") == 2
    f, r = _model(240, 8)
    few = " ".join(apt.evaluate(r, f, risk_free=np.full(240, 0.002), lags="andrews").summary().split())
    assert "over-rejects unless T is many times N" not in few


def test_returns_in_percent_are_refused_as_the_report_assumes_decimals() -> None:
    rng = np.random.default_rng(0)
    f = 0.04 * rng.standard_normal((180, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 8)) + 0.02 * rng.standard_normal((180, 8))
    with pytest.raises(ValueError, match=r"test_assets column .* looks like returns in percent"):
        apt.evaluate(100 * r, 100 * f)
    with pytest.raises(ValueError, match="risk_free looks like a rate in percent"):
        apt.evaluate(r, f, risk_free=np.full(180, 0.3))


def test_annual_returns_in_decimals_are_not_taken_for_percent() -> None:
    rng = np.random.default_rng(0)
    f = 0.08 + 0.3 * rng.standard_normal((60, 1))
    r = f @ rng.uniform(0.8, 1.2, (1, 8)) + 0.2 * rng.standard_normal((60, 8))
    assert np.median(np.abs(r)) > 0.2
    assert apt.evaluate(r, f).nobs == apt.evaluate(r, f, choose=True).nobs == 60
    volatile = np.clip(0.1 + 0.6 * rng.standard_normal((50, 20)), -0.99, None)  # single stocks
    assert np.median(np.abs(volatile), axis=0).max() > 0.4
    assert apt.evaluate(volatile, f[:50]).nobs == 50
    daily = 0.6 * rng.standard_t(4, (500, 6)) / np.sqrt(2)  # in percent, typically 0.3
    mixed = np.hstack([0.04 * rng.standard_normal((500, 4)), 4 * rng.standard_normal((500, 2))])
    for x in (daily, mixed):
        assert np.median(np.abs(x)) < 0.4
        for choose in (False, True):
            with pytest.raises(ValueError, match="looks like returns in percent"):
                apt.evaluate(x, rng.standard_normal((500, 1)), choose=choose)


def test_the_header_names_every_factor_whatever_its_name() -> None:
    rng = np.random.default_rng(0)
    f = pd.DataFrame(0.005 + 0.04 * rng.standard_normal((120, 2)), columns=["Const", "Mkt"])
    r = f.to_numpy() @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((120, 6))
    assert "2 factors: Const, Mkt" in apt.evaluate(r, f).summary()


@pytest.mark.parametrize("choose", [False, True])
@pytest.mark.parametrize("name", ["const", "alpha"])
def test_evaluate_refuses_a_factor_named_as_an_intercept(name: str, choose: bool) -> None:
    rng = np.random.default_rng(0)
    f = pd.DataFrame(0.005 + 0.04 * rng.standard_normal((120, 2)), columns=[name, "Mkt"])
    r = f.to_numpy() @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((120, 6))
    with pytest.raises(ValueError, match=f"a column is named '{name}'"):
        apt.evaluate(r, f, choose=choose)


def test_evaluate_refuses_a_rate_in_percent_and_counts():
    rng = np.random.default_rng(4)
    f = rng.normal(0.006, 0.045, (240, 1))
    r = f @ np.ones((1, 4)) + 0.02 * rng.normal(size=(240, 4))
    rate = np.linspace(0.01, 0.45, 240)  # a typical rate of 0.23% a month, but also of 0.05% with this max
    for rf in (rate, rate**3 * 4):
        with pytest.raises(ValueError, match=r"risk_free .* in percent"):
            apt.evaluate(r, f, risk_free=rf)
    with pytest.raises(ValueError, match="column 3 looks like returns in percent"):
        apt.evaluate(np.column_stack([r[:, :3], rng.integers(3, 60, 240)]), f)
