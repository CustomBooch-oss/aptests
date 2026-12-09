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
    res = apt.fama_macbeth(f, p)
    assert res.names == ["const", "Mkt-RF", "HML"]
    assert res.asset_names == ["P0", "P1", "P2", "P3", "P4"]
    assert [b.name for b in apt.beta_test(f, p)] == ["beta test, Mkt-RF", "beta test, HML"]
    assert apt.hj_distance(f, 1 + p).names == ["const", "Mkt-RF", "HML"]


def test_results_use_the_column_names_of_polars_input() -> None:
    f, p = _frames()
    res = apt.fama_macbeth(pl.from_pandas(f), pl.from_pandas(p))
    assert res.names == ["const", "Mkt-RF", "HML"]
    assert res.asset_names[0] == "P0"


def test_a_named_series_names_its_factor_and_arrays_get_numbered_names() -> None:
    f, p = _frames()
    assert apt.fama_macbeth(f["HML"], p).names == ["const", "HML"]
    res = apt.fama_macbeth(f.to_numpy(), p.to_numpy(), intercept=False)
    assert res.names == ["factor_0", "factor_1"]
    assert res.asset_names == [f"asset_{i}" for i in range(5)]


def test_dropna_drops_periods_missing_in_either_panel() -> None:
    f, p = _frames()
    f_gap, p_gap = f.copy(), p.copy()
    f_gap.iloc[3, 1] = np.nan
    p_gap.iloc[10, 4] = np.nan
    keep = [i for i in range(len(f)) if i not in (3, 10)]
    with_gaps = apt.grs(f_gap, p_gap, dropna=True)
    by_hand = apt.grs(f.iloc[keep], p.iloc[keep])
    assert with_gaps.statistic == pytest.approx(by_hand.statistic, rel=1e-12)
    assert with_gaps.df == by_hand.df


def test_missing_values_raise_unless_dropna_and_all_missing_raises_even_then() -> None:
    f, p = _frames()
    p.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="dropna=True"):
        apt.grs(f, p)
    with pytest.raises(ValueError, match="no period has complete data"):
        apt.grs(f, p * np.nan, dropna=True)


def test_a_test_result_prints_as_one_readable_line() -> None:
    res = apt.TestResult("GRS", 3.79, 2.57e-9, "F", (25, 698), "alpha = 0")
    assert str(res) == "GRS: 3.79 ~ F(25, 698), p = 2.57e-09 (null: alpha = 0)"
    assert str(apt.TestResult("PY", 1.5, 0.07, "N(0,1)", (), "alpha = 0")).startswith("PY: 1.5 ~ N(0,1), p")


def test_to_frame_holds_estimates_standard_errors_and_t_statistics() -> None:
    f, p = _frames()
    res = apt.fama_macbeth(f, p)
    frame = res.to_frame()
    assert list(frame.index) == res.names
    assert frame.columns[0] == "gamma"
    np.testing.assert_allclose(frame["gamma"], res.gamma)
    for kind in ("fama_macbeth", "shanken", "robust", "misspecification_robust"):
        np.testing.assert_allclose(frame[f"se_{kind}"], res.se(kind))
        np.testing.assert_allclose(frame[f"t_{kind}"], res.tstat(kind))


def test_summaries_report_names_and_key_numbers() -> None:
    f, p = _frames()
    two_pass = apt.fama_macbeth(f, p)
    text = two_pass.summary()
    assert "Mkt-RF" in text and "N = 5" in text and f"{two_pass.r2:.3f}" in text
    hj = apt.hj_distance(f, 1 + p)
    assert f"{hj.distance:.4f}" in hj.summary() and "HML" in hj.summary()
    bayes = apt.bayes_alpha_test(f, p)
    assert f"{bayes.posterior_null:.3f}" in bayes.summary()


def test_to_frame_explains_that_it_needs_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str) -> None:
        raise ImportError(name)

    monkeypatch.setattr(common.importlib, "import_module", missing)
    with pytest.raises(ImportError, match="pip install pandas"):
        common.pandas_module()
