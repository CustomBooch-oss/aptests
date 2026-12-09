from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest

import aptests as apt
import aptests._common as common


def _frames(seed: int = 0, t: int = 240) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    f = pd.DataFrame(0.005 + 0.04 * rng.standard_normal((t, 2)), columns=["Mkt-RF", "HML"])
    p = f.to_numpy() @ rng.uniform(0.5, 1.5, (2, 5)) + 0.02 * rng.standard_normal((t, 5))
    return f, pd.DataFrame(p, columns=[f"P{i}" for i in range(5)])


def test_results_use_the_column_names_of_pandas_input() -> None:
    f, p = _frames()
    res = apt.fama_macbeth(p, f)
    assert res.names == ["const", "Mkt-RF", "HML"]
    assert res.asset_names == ["P0", "P1", "P2", "P3", "P4"]
    assert [b.name for b in apt.beta_test(p, f)] == ["Beta test, Mkt-RF", "Beta test, HML"]
    assert apt.hj_distance(1 + p, f).names == ["const", "Mkt-RF", "HML"]


def test_results_use_the_column_names_of_polars_input() -> None:
    f, p = _frames()
    res = apt.fama_macbeth(pl.from_pandas(p), pl.from_pandas(f))
    assert res.names == ["const", "Mkt-RF", "HML"]
    assert res.asset_names[0] == "P0"


def test_a_named_series_names_its_factor_and_arrays_get_numbered_names() -> None:
    f, p = _frames()
    assert apt.fama_macbeth(p, f["HML"]).names == ["const", "HML"]
    res = apt.fama_macbeth(p.to_numpy(), f.to_numpy(), intercept=False)
    assert res.names == ["factor_0", "factor_1"]
    assert res.asset_names == [f"asset_{i}" for i in range(5)]


def test_dropna_drops_periods_missing_in_either_panel() -> None:
    f, p = _frames()
    f_gap, p_gap = f.copy(), p.copy()
    f_gap.iloc[3, 1] = np.nan
    p_gap.iloc[10, 4] = np.nan
    keep = [i for i in range(len(f)) if i not in (3, 10)]
    with_gaps = apt.grs(p_gap, f_gap, dropna=True)
    by_hand = apt.grs(p.iloc[keep], f.iloc[keep])
    assert with_gaps.statistic == pytest.approx(by_hand.statistic, rel=1e-12)
    assert with_gaps.df == by_hand.df


def test_missing_values_raise_unless_dropna_and_all_missing_raises_even_then() -> None:
    f, p = _frames()
    p.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="dropna=True"):
        apt.grs(p, f)
    with pytest.raises(ValueError, match="no period has complete data"):
        apt.grs(p * np.nan, f, dropna=True)


def test_a_test_result_prints_as_one_readable_line() -> None:
    res = apt.TestResult("GRS", 3.79, 2.57e-9, "F", (25, 698), "alpha = 0")
    assert str(res) == "GRS: 3.79 ~ F(25, 698), p = 2.57e-09 (null: alpha = 0)"
    assert str(apt.TestResult("PY", 1.5, 0.07, "normal", (), "alpha = 0")).startswith("PY: 1.5 ~ normal, p")


def test_to_frame_holds_estimates_standard_errors_and_t_statistics() -> None:
    f, p = _frames()
    res = apt.fama_macbeth(p, f)
    frame = res.to_frame()
    assert list(frame.index) == res.names
    assert frame.columns[0] == "risk_premia"
    np.testing.assert_allclose(frame["risk_premia"], res.risk_premia)
    for kind in ("fama_macbeth", "shanken", "robust", "misspecification_robust"):
        np.testing.assert_allclose(frame[f"std_errors_{kind}"], res.std_errors(kind))
        np.testing.assert_allclose(frame[f"tstats_{kind}"], res.tstats(kind))


def test_summaries_report_names_and_key_numbers() -> None:
    f, p = _frames()
    two_pass = apt.fama_macbeth(p, f)
    text = two_pass.summary()
    assert "Mkt-RF" in text and "N = 5" in text and f"{two_pass.rsquared:.3f}" in text
    hj = apt.hj_distance(1 + p, f)
    assert f"{hj.distance:.4f}" in hj.summary() and "HML" in hj.summary()
    bayes = apt.bayes_alpha_test(p, f)
    assert f"{bayes.posterior_null:.3f}" in bayes.summary()


def test_to_frame_explains_that_it_needs_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> None:
        raise ImportError(name)

    monkeypatch.setattr(common.importlib, "import_module", missing)
    with pytest.raises(ImportError, match="pip install pandas"):
        common.pandas_module()


def test_nearly_collinear_factors_are_refused_before_results_lose_accuracy() -> None:
    rng = np.random.default_rng(7)
    f1, z = 0.04 * rng.standard_normal((2, 240))
    r = np.outer(f1, np.ones(8)) + 0.02 * rng.standard_normal((240, 8))
    exact = apt.grs(r, np.column_stack([f1, z])).statistic
    # (f1, f1 + e z) spans the same space as (f1, z), so GRS is the same until the check refuses.
    assert np.isclose(apt.grs(r, np.column_stack([f1, f1 + 1e-4 * z])).statistic, exact, rtol=1e-6)
    with pytest.raises(ValueError, match="collinear"):
        apt.grs(r, np.column_stack([f1, f1 + 1e-7 * z]))


def test_date_and_text_columns_are_refused_rather_than_read_as_returns() -> None:
    import datetime as dt

    days = [dt.date(2000, 1, 1) + dt.timedelta(days=31 * i) for i in range(60)]
    rng = np.random.default_rng(8)
    f = rng.normal(0, 0.04, (60, 1))
    r = f @ np.ones((1, 4)) + rng.normal(0, 0.02, (60, 4))
    with pytest.raises(TypeError, match="not numbers: date"):
        apt.grs(pl.DataFrame({"date": days, **{f"a{i}": r[:, i] for i in range(4)}}), f)
    with pytest.raises(TypeError, match="not numbers: date, label"):
        frame = pd.DataFrame(r, columns=list("abcd")).assign(date=pd.to_datetime(days), label="x")
        apt.grs(frame, f)
    # Integer and boolean columns are numbers and still accepted.
    assert common.as_matrix(pl.DataFrame({"a": [1, 2], "b": [True, False]}), "x").shape == (2, 2)
