from __future__ import annotations

import dataclasses
import re

import numpy as np
import pandas as pd
import polars as pl
import pytest

import aptests as apt
import aptests._base as base
import aptests._inputs as inputs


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

    monkeypatch.setattr(base.importlib, "import_module", missing)
    with pytest.raises(ImportError, match="pip install pandas"):
        base.pandas_module()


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
    with pytest.raises(TypeError, match="not numbers: date and label"):
        frame = pd.DataFrame(r, columns=list("abcd")).assign(date=pd.to_datetime(days), label="x")
        apt.grs(frame, f)
    # Integer and boolean columns are numbers and still accepted.
    assert inputs.as_matrix(pl.DataFrame({"a": [1, 2], "b": [True, False]}), "x").shape == (2, 2)


def test_every_result_prints_its_summary_and_keeps_the_dataclass_repr() -> None:
    for res in _all_results():
        assert str(res) == res.summary(), type(res).__name__
        assert repr(res).startswith(type(res).__name__ + "("), type(res).__name__


def test_a_notebook_shows_what_print_does() -> None:
    class Printer:  # the two methods of IPython's printer
        def __init__(self) -> None:
            self.shown = ""

        def text(self, text: str) -> None:
            self.shown += text

        def break_(self) -> None:
            self.shown += "\n"

    f, p = _frames()
    for res in [*_all_results(), apt.grs(p, f)]:
        # IPython uses the first class with a _repr_pretty_ or __repr__ of its own; dataclasses have one
        assert "_repr_pretty_" in vars(type(res)), type(res).__name__
        printer = Printer()
        res._repr_pretty_(printer, False)
        assert printer.shown == str(res), type(res).__name__


def test_estimates_have_frames_and_tables_labelled_by_name() -> None:
    by_type = {type(res).__name__: res for res in _all_results()}
    for name, label in [
        ("FengGiglioXiuResult", "params"),
        ("HJResult", "params"),
        ("SDFResult", "params"),
        ("SupervisedPCAResult", "risk_premia"),
        ("ThreePassResult", "risk_premia"),
        ("TwoPassResult", "risk_premia"),
    ]:
        res = by_type[name]
        frame = res.to_frame()
        kinds = [c for k in res.cov for c in (f"std_errors_{k}", f"tstats_{k}")]
        assert list(frame.index) == res.names and list(frame.columns) == [label, *kinds]
        np.testing.assert_array_equal(frame[label], getattr(res, label))
        np.testing.assert_array_equal(frame[f"tstats_{kinds[0][11:]}"], res.tstats(kinds[0][11:]))
        if name != "TwoPassResult":  # its table has one column of t-statistics per kind instead
            for i, row in enumerate(res._table().splitlines()[1:]):
                cells = row.split()
                assert cells[0] == res.names[i] and float(cells[4]) == float(f"{res.pvalues()[i]:.3g}")


def _wide() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((240, 2))
    return f @ rng.uniform(0.5, 1.5, (2, 20)) + 0.02 * rng.standard_normal((240, 20)), f


def _all_results() -> list:
    r, f = _wide()
    out = [
        apt.advise(r, f, traded=True),
        apt.alphas(r, f),
        apt.bayes_alpha_test(r, f),
        apt.bryzgalova_huang_julliard(r, f, draws=200, rng=0),
        apt.check_data(r, f),
        apt.compare_models(r, {"one": f[:, :1], "two": f}),
        apt.evaluate(r, f),
        apt.hj_factor_selection(1 + r, f),
        apt.hj_distance(1 + r, f, rng=0),
        apt.kozak_nagel_santosh(r),
        apt.out_of_sample(r, {"one": f[:, :1], "two": f}),
        apt.model_confidence_set(r[:, :3] ** 2, rng=0),
        apt.residual_factor_check(r, f),
        apt.fan_liao_yao(r, f),
        apt.four_split(r, f),
        apt.supervised_pca(r, f),
        apt.omitted_factor_check(r, f),
        apt.premia_interval(r, f[:, :1]),
        apt.sdf_gmm(r, f),
        apt.sharpe_ratio(f),
        apt.giglio_xiu(r, f),
        apt.giglio_liao_xiu(r, f),
        apt.fama_macbeth(r, f),
        apt.leave_out(r, f),
        apt.harvey_liu(r, f, bootstrap=99, rng=0),
        apt.romano_wolf(r, f, bootstrap=99, rng=0),
        apt.deflated_sharpe(f, 10),
        apt.characteristic_premia(r, r[:, :, None] ** 2),
        apt.feng_giglio_xiu(r, f[:, :1], f[:, 1:], repeats=1, rng=0),
    ]
    results = {n for n in apt.__all__ if n.endswith("Result") or n == "Evaluation"} - {"TestResult"}
    assert {type(res).__name__ for res in out} == results  # a new result class must be added here
    return out


def test_missing_values_of_masked_and_nullable_inputs_are_never_read_as_data() -> None:
    rng = np.random.default_rng(0)
    f, r = rng.standard_normal((80, 1)), rng.standard_normal((80, 3))
    masked = np.ma.masked_array(r, mask=np.zeros_like(r, dtype=bool))
    masked[3, 1] = np.ma.masked
    nullable = pd.DataFrame(r).astype("Float64")
    nullable.iloc[3, 1] = pd.NA
    expected = apt.grs(np.delete(r, 3, 0), np.delete(f, 3, 0)).statistic
    for x in (masked, nullable):
        with pytest.raises(ValueError, match="dropna"):
            apt.grs(x, f)
        assert apt.grs(x, f, dropna=True).statistic == pytest.approx(expected)
    with pytest.raises(TypeError, match="dates or times"):
        apt.grs(np.full((80, 2), "2000-01-01", dtype="M8[D]"), f)


def test_a_polars_series_of_dates_is_refused() -> None:
    dates = pl.Series("date", pd.date_range("2000-01-31", periods=240)).cast(pl.Date)
    with pytest.raises(TypeError, match="got dates or times"):
        apt.grs(_frames()[1], dates)


def test_results_compare_by_value_with_arrays_inside() -> None:
    import pickle

    first, second = _all_results(), _all_results()
    for a, b in zip(first, second, strict=True):
        assert a == b and a == pickle.loads(pickle.dumps(a)), type(a).__name__
        assert a != "text" and a != first[first.index(a) - 1]
    f, p = _frames()
    assert apt.fama_macbeth(p, f) != apt.fama_macbeth(p, f, lags=3)
    flat = p - p.mean() + 0.01  # R-squared NaN, which equals itself here
    assert apt.fama_macbeth(flat, f) == apt.fama_macbeth(flat, f)


def test_the_lag_chosen_automatically_is_recorded() -> None:
    from aptests._hac import nw_bandwidth

    rng = np.random.default_rng(5)
    e = rng.standard_normal((500, 2))
    for t in range(1, 500):
        e[t] += 0.8 * e[t - 1]
    x = 0.01 + 0.02 * e
    h = np.hstack([x[:, :1] - x[:, :1].mean(), x[:, :1] ** 2 - (x[:, :1] ** 2).mean()])
    res = apt.sharpe_ratio(x, lags="auto")
    assert res.lags is not None and res.lags[0] == nw_bandwidth(h) > 0
    by_hand = apt.sharpe_ratio(x[:, 0], lags=int(res.lags[0]))
    assert by_hand.std_errors()[0] == pytest.approx(res.std_errors()[0], rel=1e-14)
    test = apt.sharpe_test(x[:, 0], x[:, 1], lags="auto")
    assert test.lags is not None and test.lags > 0
    assert apt.sharpe_test(x[:, 0], x[:, 1], lags=test.lags).statistic == pytest.approx(
        test.statistic, rel=1e-14
    )


def test_llsw_lags_are_one_point_three_root_t_less_one_and_match_that_integer() -> None:
    rng = np.random.default_rng(6)
    f = 0.005 + 0.04 * rng.standard_normal((240, 1))
    r = f @ rng.uniform(0.5, 1.5, (1, 4)) + 0.02 * rng.standard_normal((240, 4))
    assert round(1.3 * np.sqrt(240)) - 1 == 19
    for run in (
        lambda lags: apt.grs(r, f, robust=True, lags=lags, fixed_b=True),
        lambda lags: apt.sharpe_test(r[:, 0], r[:, 1], lags=lags),
        lambda lags: apt.beta_test(r, f, robust=True, lags=lags, rng=0)[0],
        lambda lags: apt.fama_macbeth(r, f, lags=lags),
        lambda lags: apt.fama_macbeth(r, f, lags=lags, bootstrap=99, rng=0),
    ):
        res = run("llsw")
        assert res.lags == 19 and res == run(19)
    assert apt.sharpe_ratio(r, lags="llsw").lags.tolist() == [19] * 4
    assert apt.sharpe_ratio(r[:25], lags="llsw").lags.tolist() == [6] * 4  # 5.5: rounded after subtracting 1
    with pytest.raises(ValueError, match="integer number of lags"):
        apt.fama_macbeth(r, f, lags="andrews", bootstrap=99)


def test_a_test_result_says_how_many_periods_were_dropped() -> None:
    f, p = _frames()
    p.iloc[:40, 0] = np.nan
    res = apt.grs(p, f, dropna=True)
    assert (res.nobs, res.n_dropped, res.lags) == (200, 40, 0)
    assert str(res).endswith("(null: alpha = 0; 40 of 240 periods dropped)")
    assert "T = 200 (40 of 240 periods dropped)" in apt.alphas(p, f, dropna=True).summary()


def test_to_frame_with_a_kind_holds_the_inference_for_that_standard_error() -> None:
    f, p = _frames()
    columns = ["std_errors", "tstats", "pvalues", "lower", "upper"]
    for res, label, kind in [
        (apt.fama_macbeth(p, f), "risk_premia", "shanken"),
        (apt.alphas(p, f), "alphas", "robust"),
        (apt.hj_distance(1 + p, f), "params", "robust"),
        (apt.sharpe_ratio(p), "sharpe_ratio", "robust"),
        (apt.fama_macbeth(p, f, bootstrap=99, rng=0), "risk_premia", "bootstrap"),
    ]:
        frame = res.to_frame(kind, confidence_level=0.9)
        assert list(frame.columns) == [label, *columns] and list(frame.index) == res.names
        np.testing.assert_array_equal(frame[["lower", "upper"]], res.conf_int(kind, confidence_level=0.9))
        np.testing.assert_array_equal(frame["pvalues"], res.pvalues(kind))
        default = res.to_frame(confidence_level=0.95)
        np.testing.assert_array_equal(default["std_errors"], res.std_errors())
    with pytest.raises(ValueError, match="unknown standard-error type"):
        apt.alphas(p, f).to_frame("hac")
    with pytest.raises(TypeError, match=r"got 0\.9; give a confidence level as confidence_level="):
        apt.alphas(p, f).conf_int(0.9)


def test_a_pvalue_too_small_for_a_float_is_not_printed_as_zero() -> None:
    f, p = _frames()
    p = f @ np.arange(1, 11).reshape(2, 5) ** 2 + 1e-3 * p.to_numpy()
    test = apt.rank_test(p, f, bootstrap=0)
    assert test.pvalue == 0 and "p < 1e-300 (null" in str(test)
    simulated = dataclasses.replace(test, distribution="conditional")
    assert "p = 0 (null" in str(simulated)


def test_asset_frame_has_one_labelled_row_per_test_asset() -> None:
    f, p = _frames()
    for intercept in (True, False):
        res = apt.fama_macbeth(p, f, intercept=intercept)
        frame = res.asset_frame()
        assert list(frame.index) == list(p.columns)
        np.testing.assert_allclose(frame["mean_returns"], p.mean(), atol=1e-15)
        np.testing.assert_allclose(frame["fitted"] + frame["pricing_errors"], p.mean(), atol=1e-15)
        np.testing.assert_array_equal(frame["beta_HML"], res.betas[:, 1])
    for res, column in [
        (apt.sdf_gmm(p, f), "pricing_errors"),
        (apt.supervised_pca(*_wide()), "sdf_weights"),
        (apt.giglio_xiu(*_wide()), "pricing_errors"),
    ]:
        assert list(res.asset_frame().index) == res.asset_names
        np.testing.assert_array_equal(res.asset_frame()[column], getattr(res, column))


def test_the_size_limit_ignores_periods_that_dropna_drops() -> None:
    rng = np.random.default_rng(6)
    f = rng.standard_normal((100, 1))
    r = f @ rng.standard_normal((1, 5)) + rng.standard_normal((100, 5))
    r[10, 0], r[10, 1] = 1e9, np.nan  # a typo in a period dropped for its missing value
    assert apt.grs(r, f, dropna=True).nobs == 99
    with pytest.raises(ValueError, match="as large as 1e"):
        apt.grs(np.where(np.isnan(r), 0.0, r), f)


def test_a_transposed_panel_is_named_as_the_likely_cause_of_unequal_periods() -> None:
    rng = np.random.default_rng(7)
    f, r = rng.standard_normal((120, 2)), rng.standard_normal((120, 10))
    with pytest.raises(ValueError, match=r"120 != 10; periods go in rows.*transposed"):
        apt.fama_macbeth(r.T, f)
    with pytest.raises(ValueError, match=r"120 != 100$"):
        apt.fama_macbeth(r[:100], f)


def test_test_results_hold_plain_numbers() -> None:
    rng = np.random.default_rng(8)
    f = rng.standard_normal((120, 1))
    res = apt.grs(f @ rng.standard_normal((1, 5)) + rng.standard_normal((120, 5)), f)
    assert type(res.statistic) is float and type(res.pvalue) is float and type(res.nobs) is int
    assert "np.float64" not in repr(res)


def _model(t: int = 240, n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(9)
    f = 0.006 + 0.04 * rng.standard_normal((t, 2))
    return f @ rng.uniform(0.5, 1.5, (2, n)) + 0.02 * rng.standard_normal((t, n)), f


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda r, f: (1 + r, f), "test_assets column 0 looks like gross returns"),
        (lambda r, f: (100 * np.cumprod(1 + r, axis=0), f), "looks like prices or index levels"),
        (lambda r, f: (np.cumsum(r, axis=0), f), "moves like a level, a cumulative return or a log price"),
        (lambda r, f: (np.log(100 * np.cumprod(1 + r, axis=0)), f), "looks like prices|moves like a level"),
        (lambda r, f: (np.column_stack([np.arange(len(r)), r]), f), "column 0 looks like row numbers"),
        (
            lambda r, f: (
                r,
                np.column_stack([200001 + np.arange(len(r)) % 12 + 100 * (np.arange(len(r)) // 12), f]),
            ),
            "factors column 0 looks like dates",
        ),
        (
            lambda r, f: (np.where(np.arange(len(r))[:, None] == 5, -99.99, 100 * r), 100 * f),
            "a code for a missing return",
        ),
        (lambda r, f: (r, 1 + f), "factors column 0 looks like gross returns.*minus its mean"),
        (lambda r, f: (np.vstack([r, r]), np.vstack([f, f])), "periods 1 and 241 have the same values"),
    ],
)
def test_data_that_cannot_be_returns_is_refused_rather_than_tested(change, match: str) -> None:
    r, f = change(*_model())
    for fit in (apt.grs, apt.fama_macbeth, apt.fan_liao_yao, apt.four_split):
        with pytest.raises(ValueError, match=match):
            fit(r, f)


def test_returns_in_percent_and_non_traded_factor_levels_are_still_accepted() -> None:
    r, f = _model()
    level = np.column_stack([f, 20 + np.cumsum(0.5 * np.random.default_rng(0).standard_normal(len(f)))])
    assert apt.fama_macbeth(100 * r, level).risk_premia.shape == (4,)  # a level as a non-traded factor
    assert apt.grs(100 * r, 100 * f).pvalue == pytest.approx(apt.grs(r, f).pvalue)


def test_one_asset_in_percent_among_decimals_is_refused_by_name() -> None:
    r, f = _model()
    frame = pd.DataFrame(r).add_prefix("a")
    frame["a3"] *= 100
    for fit in (apt.grs, apt.fama_macbeth):
        with pytest.raises(
            ValueError, match="column 'a3' looks like returns in percent beside others in dec"
        ):
            fit(frame, f)
    frame.iloc[:5, :4] = np.nan  # gaps do not hide it
    with pytest.raises(ValueError, match="'a3' looks like returns in percent beside"):
        apt.grs(frame, f, dropna=True)


def test_a_volatile_stock_is_not_taken_for_one_in_percent() -> None:
    """Nor is a stock beside short bonds, all in percent, or a factor in another unit."""
    rng = np.random.default_rng(0)
    r, f = 0.01 * rng.standard_normal((240, 9)), 0.04 * rng.standard_normal((240, 1))
    wild = np.maximum(np.exp(0.6 * rng.standard_normal((240, 1))) - 1, -0.99)
    apt.fama_macbeth(np.hstack([r, wild]), f)
    apt.fama_macbeth(np.hstack([0.1 + 10 * r, 4.5 * rng.standard_normal((240, 1))]), f)
    apt.fama_macbeth(r, np.hstack([f, 100 * rng.standard_normal((240, 1)), f**2]))


def test_true_false_values_are_refused() -> None:
    r, f = _model()
    with pytest.raises(TypeError, match="true/false"):
        apt.grs(r > 0, f)
    with pytest.raises(TypeError, match="true/false"):
        apt.grs(pd.DataFrame(r > 0), f)


def test_the_hj_functions_take_gross_returns_and_refuse_percent_ones() -> None:
    r, f = _model()
    assert 0 <= apt.hj_distance(1 + r, f).test.pvalue <= 1
    with pytest.raises(ValueError, match=r"does not look like gross returns.*1 \+ r / 100"):
        apt.hj_distance(100 * r, f)
    with pytest.raises(ValueError, match="looks like gross returns"):
        apt.sharpe_ratio(1 + r)


def test_a_constant_test_asset_is_refused_by_the_two_pass_regression() -> None:
    r, f = _model()
    with pytest.raises(ValueError, match="test_assets column 12 is constant"):
        apt.fama_macbeth(np.column_stack([r, np.full(len(r), 0.01)]), f)


def test_two_panels_with_the_periods_in_columns_are_recognised() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=r"3 != 10; periods go in rows.*pass both transposed"):
        apt.grs(rng.standard_normal((10, 120)), rng.standard_normal((3, 120)))


@pytest.mark.parametrize("lags", ["auto", "andrews", 3])
@pytest.mark.filterwarnings("ignore:lags='andrews' has no fixed-b")
def test_automatic_lags_are_the_same_for_returns_in_percent(lags) -> None:
    rng = np.random.default_rng(5)
    f, e = 0.005 + 0.04 * rng.standard_normal((240, 2)), 0.02 * rng.standard_normal((240, 7))
    for i in range(1, 240):
        f[i], e[i] = f[i] + 0.4 * f[i - 1], e[i] + 0.4 * e[i - 1]
    r = 0.001 + f @ rng.uniform(0.5, 1.5, (2, 7)) + e

    def results(c: float) -> list[float]:
        ratio, gmm = apt.sharpe_ratio(c * r, lags=lags), apt.sdf_gmm(c * r, c * f, lags=lags)
        test = apt.sharpe_test(c * r[:, 0], c * f[:, 0], lags=lags)
        spanning = apt.huberman_kandel(c * r, c * f, robust=True, lags=lags)
        return [*ratio.std_errors(), *gmm.tstats(), gmm.test.pvalue, test.pvalue, spanning.statistic]

    np.testing.assert_allclose(results(100.0), results(1.0), rtol=1e-8)
    one = f * np.array([1.0, 100.0])  # one factor in percent
    for name in ("fama_macbeth", "sdf_gmm"):
        a, b = (getattr(apt, name)(r, x, lags=lags).tstats() for x in (f, one))
        np.testing.assert_allclose(a, b, rtol=1e-8)
    for name in ("beta_test", "traded_premia_test"):
        a, b = (
            getattr(apt, name)(r, x, lags=lags, **({"robust": True} if name == "beta_test" else {}))
            for x in (f, one)
        )
        np.testing.assert_allclose([x.pvalue for x in a], [x.pvalue for x in b], rtol=1e-6)


@pytest.mark.parametrize("code", [-9999, -999, -99.99, -99, -99.9, -88, -66, 99, 999, 9999, -0.9999, -9.99])
def test_codes_for_missing_values_are_refused_in_decimals(code):
    """One -9999 left in the data moved a t-statistic from 1.0 to -6.5 without a word."""
    rng = np.random.default_rng(3)
    f = rng.normal(0.006, 0.045, (240, 2))
    r = f @ rng.uniform(0.3, 1.2, (2, 5)) + 0.02 * rng.normal(size=(240, 5))
    r[17, 4] = code
    with pytest.raises(ValueError, match="column 4 has a value such as"):
        apt.fama_macbeth(r, f)


def test_values_that_only_look_like_codes_are_taken():
    """A stock can lose 99%, and in percent -99 is that; a count that is mostly zero can reach 99."""
    rng = np.random.default_rng(3)
    f = rng.normal(0.6, 4.5, (240, 2))
    r = f @ rng.uniform(0.3, 1.2, (2, 5)) + 2 * rng.normal(size=(240, 5))
    r[17, 4] = -99.0
    assert np.isfinite(apt.fama_macbeth(r, f).risk_premia).all()
    assert any("column 4 has a value such as -99" in issue for issue in apt.check_data(r, f).issues)
    count = np.where(rng.random(240) < 0.2, rng.integers(1, 90, 240), 0.0)
    count[5] = 99.0
    assert np.isfinite(apt.alphas(r, np.column_stack([f, count])).alphas).all()


def _bill(t: int, seed: int = 0) -> np.ndarray:
    """A monthly Treasury bill return: positive, small and as persistent as a price."""
    rng = np.random.default_rng(seed)
    x = np.empty(t)
    x[0] = 0.004
    for i in range(1, t):
        x[i] = 0.004 + 0.98 * (x[i - 1] - 0.004) + 0.0004 * rng.standard_normal()
    return np.abs(x)


@pytest.mark.parametrize("unit", [1, 100])
def test_a_treasury_bill_is_a_return_and_a_cumulative_return_is_not(unit: int) -> None:
    rng = np.random.default_rng(2)
    f = unit * 0.04 * rng.standard_normal((360, 2))
    r = f @ rng.uniform(0.3, 1.2, (2, 4)) + unit * 0.02 * rng.standard_normal((360, 4))
    bill = unit * _bill(360)
    assert np.corrcoef(bill[1:], bill[:-1])[0, 1] > 0.95
    assert np.isfinite(apt.grs(np.column_stack([r, bill]), f).statistic)
    assert np.isfinite(apt.huberman_kandel(r, np.column_stack([f, bill])).statistic)
    level = np.cumsum(r[:, 0])
    with pytest.raises(ValueError, match=r"column 4 (moves like a level|looks like prices)"):
        apt.grs(np.column_stack([r, level]), f)


def test_a_thinly_traded_stock_in_percent_can_lose_9_99_or_44_percent() -> None:
    rng = np.random.default_rng(3)
    f = rng.normal(0.0, 1.0, (500, 1))
    r = f + 2 * rng.standard_normal((500, 3))
    r[rng.random(500) < 0.7, 0] = 0.0  # seven days in ten without a trade
    r[7, 0], r[9, 0] = -9.99, -44.0
    assert np.isfinite(apt.alphas(r, f).alphas).all()
    in_decimals = r / 100
    in_decimals[7, 0] = -99.0
    with pytest.raises(ValueError, match="column 0 has a value such as"):
        apt.alphas(in_decimals, f / 100)


@pytest.mark.parametrize(("big", "kind"), [(0.4, []), (0.41, ["percent"])])
def test_a_median_size_of_exactly_the_limit_is_decimals(big: float, kind: list[str]) -> None:
    # 12 values of 0 and 12 of `big`: the median is half of `big`, 0.2 when `big` is 0.4
    rng = np.random.default_rng(0)
    x = rng.permutation(np.r_[np.zeros(12), np.full(12, big)]) * rng.choice([-1.0, 1.0], 24)
    assert inputs.column_kinds(x[:, None])["percent"] == ([0] if kind else [])


@pytest.mark.parametrize(("condition", "refused"), [(0.9e5, False), (1.1e5, True)])
def test_collinear_columns_are_found_by_a_condition_number_of_1e5(condition: float, refused: bool) -> None:
    q = np.linalg.qr(np.random.default_rng(1).standard_normal((300, 3)))[0]
    z = q * np.sqrt(300) * np.array([1.0, 1.0, 1 / condition])
    assert (inputs._collinear(z) is not None) is refused


def test_printed_results_write_out_control_characters_in_names_and_keep_the_names() -> None:
    f, p = _frames()
    name = "\x1b]0;title\x07\x9b31m\r"
    f, p = f.set_axis([name, "HML"], axis=1), p.set_axis([name, *"abcd"], axis=1)
    evaluation = apt.evaluate(p, f, choose=True)
    results = [
        apt.fama_macbeth(p, f),
        apt.beta_test(p, f),
        apt.beta_test(p, f)[0],
        apt.alphas(p, f),
        apt.sharpe_ratio(f),
        evaluation,
    ]
    for res in results:
        assert not re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", str(res))
        assert r"\x1b]0;title\x07\x9b31m\x0d" in str(res)
    assert results[0].names[1] == name and evaluation.summary() == str(evaluation)
