from __future__ import annotations

import html
import textwrap

import numpy as np
import pandas as pd
import polars as pl
import pytest

import aptests as apt


def _panel(
    t: int = 240, n: int = 12, rho: float = 0.0, useless: bool = False, missing: bool = False, seed: int = 0
):
    """Test assets priced by two traded factors; optionally AR(1) residuals, a useless third factor and a
    factor left out of the model."""
    rng = np.random.default_rng(seed)
    f = 0.005 + 0.04 * rng.standard_normal((t, 2))
    e = 0.02 * rng.standard_normal((t, n))
    for i in range(1, t):
        e[i] += rho * e[i - 1]
    r = f @ rng.uniform(0.5, 1.5, (2, n)) + e
    if missing:
        r += 0.03 * rng.standard_normal((t, 1)) @ rng.uniform(0.3, 1, (1, n))
    if useless:
        f = np.hstack([f, 0.04 * rng.standard_normal((t, 1))])
    return r, f


def _functions(advice: apt.AdviceResult) -> list[str]:
    return [rec.function for rec in advice.recommendations]


def test_clean_data_get_the_exact_grs_and_no_newey_west_lags() -> None:
    advice = apt.advise(*_panel(), traded=True)
    assert _functions(advice) == ["alphas", "grs", "beta_test", "fama_macbeth", "traded_premia_test"]
    options = {rec.function: rec.options for rec in advice.recommendations}
    assert options.pop("beta_test") == {"robust": True, "bootstrap": 199, "rng": 0}
    assert advice.chosen_lags == 0 and all(given == {} for given in options.values())


def test_autocorrelated_residuals_get_newey_west_and_fixed_b_with_the_llsw_bandwidth() -> None:
    advice = apt.advise(*_panel(rho=0.5), traded=True)
    options = {rec.function: rec.options for rec in advice.recommendations}
    assert advice.chosen_lags == "auto" and "residual autocorrelation: significant" in advice.summary()
    assert options["alphas"] == {"lags": "llsw"}
    assert advice.run()["alphas"].pvalues("robust", fixed_b=True).shape == (12,)
    assert options["grs"] == {"robust": True, "lags": "llsw", "fixed_b": True}
    assert options["beta_test"] == {"robust": True, "lags": "auto", "bootstrap": 199, "rng": 0}
    assert options["fama_macbeth"] == {"lags": "auto"}


def test_a_useless_factor_brings_the_rank_test_and_a_missing_one_the_omitted_factor_checks() -> None:
    weak = apt.advise(*_panel(useless=True), traded=True)
    assert "rank_test" in _functions(weak) and "factor_2" in weak.findings[-1]
    one = apt.advise(_panel()[0], _panel(useless=True)[1][:, 2:], traded=True)  # one useless factor alone
    assert "premia_interval" in _functions(one)
    missing = apt.advise(*_panel(n=20, missing=True), traded=True)
    assert {"omitted_factor_check", "giglio_xiu"} <= set(_functions(missing))
    few = apt.advise(*_panel(missing=True), traded=True)  # both need 20 test assets
    assert "giglio_xiu" not in _functions(few) and any("needs N >= 20" in x for x in few.findings)


def test_more_assets_than_periods_get_pesaran_yamagata_and_fan_liao_yao_with_enough_periods() -> None:
    assert "pesaran_yamagata" in _functions(apt.advise(*_panel(t=100, n=150), traded=True))
    many = _functions(apt.advise(*_panel(t=300, n=320), traded=True))
    assert "fan_liao_yao" in many and "grs" not in many


def test_run_gives_each_recommended_test_as_called_directly() -> None:
    r, f = _panel(rho=0.5)
    advice = apt.advise(r, f, traded=True)
    results = advice.run()
    assert list(results) == _functions(advice)
    assert results["grs"] == apt.grs(r, f, robust=True, lags="llsw", fixed_b=True)
    assert results["fama_macbeth"] == apt.fama_macbeth(r, f, lags="auto")


def test_dropna_drops_incomplete_periods_and_passes_dropna_to_every_test() -> None:
    r, f = _panel()
    r[[5, 9], 0] = np.nan
    advice = apt.advise(r, f, dropna=True, traded=True)
    assert (advice.nobs, advice.n_dropped) == (238, 2) and "2 periods with missing values" in advice.summary()
    assert all(rec.options.get("dropna") for rec in advice.recommendations)
    assert all(not isinstance(v, str) for v in advice.run().values())
    with pytest.raises(ValueError, match="dropna=True"):
        apt.advise(r, f, traded=True)


def test_evaluate_with_choose_runs_the_advised_tests_and_says_why(capsys) -> None:
    r, f = _panel(n=20, rho=0.5, missing=True)
    ev = apt.evaluate(r, f, choose=True)
    advice = apt.advise(r, f, traded=True)
    assert ev.advice == advice and ev.lags == "auto"
    assert ev.grs == apt.grs(r, f, robust=True, lags="llsw", fixed_b=True)
    assert ev.csrt == "not chosen by advise" and ev.sdf_gmm == "not chosen by advise"
    assert set(ev.chosen) == set(_functions(advice))
    text = ev.summary()
    assert "Recommended tests:" in text and "giglio_xiu:" in text
    three_pass = str(ev.chosen["giglio_xiu"])
    assert three_pass in text and textwrap.indent(three_pass, "    ") in ev.to_markdown()
    assert html.escape(three_pass) in ev.to_html() and html.escape(advice.summary()) in ev.to_html()
    ev.show(color=False)
    assert capsys.readouterr().out == text + "\n"
    with pytest.raises(ValueError, match="choose=True picks"):
        apt.evaluate(r, f, choose=True, lags=2)
    with pytest.raises(ValueError, match="leave out lags, bootstrap, rng"):
        apt.evaluate(r, f, choose=True, rng=1)
    with pytest.raises(ValueError, match=r"test_assets column .* looks like returns in percent"):
        apt.evaluate(100 * r, 100 * f, choose=True)
    assert "assume errors i.i.d." not in text and "bootstrap=999" not in text  # robust and bootstrap tests
    assert "Shanken CSRT was not chosen by advise." in " ".join(text.split())
    clean = " ".join(apt.evaluate(*_panel(), choose=True).summary().split())
    assert "Tests that assume errors i.i.d. over time: GRS." in clean


def test_evaluate_with_choose_checks_the_units_of_the_periods_it_uses() -> None:
    r, f = _panel()
    early, late = r.copy(), r.copy()
    early[:150] *= 100
    late[150:] *= 100
    f[:150] = np.nan
    assert apt.evaluate(early, f, choose=True, dropna=True).nobs == 90
    with pytest.raises(ValueError, match="looks like returns in percent"):
        apt.evaluate(late, f, choose=True, dropna=True)


def test_advise_leaves_out_the_check_of_dependence_that_needs_one_period_more() -> None:
    r, f = _panel()
    advice = apt.advise(r[:4, :3], f[:4], traded=True)
    assert "it needs 5 periods" in advice.summary() and "alphas" in _functions(advice)


def test_weak_factors_are_named_as_the_caller_named_them() -> None:
    r, f = _panel(useless=True)
    frame = pd.DataFrame(f, columns=["mkt", "smb", "noise"])
    assert apt.advise(r, frame, traded=True).findings[-1].endswith(": noise")


def test_a_useless_factor_is_found_when_factors_and_residuals_are_autocorrelated() -> None:
    rng = np.random.default_rng(0)  # 25 assets: the chi-square Wald test found betas here 82% of the time
    e, g = rng.standard_normal((400, 25)), rng.standard_normal((400, 2))
    for i in range(1, 400):
        e[i] += 0.5 * e[i - 1]
        g[i] += 0.5 * g[i - 1]
    r = 0.04 * g[:, :1] @ rng.uniform(0.5, 1.5, (1, 25)) + 0.02 * e
    advice = apt.advise(r, 0.04 * g, traded=True)
    assert "(beta_test p > 0.05): factor_1" in advice.summary() and "rank_test" in _functions(advice)


def test_one_test_asset_gets_advice_without_the_cross_sectional_dependence_check() -> None:
    r, f = _panel()
    advice = apt.advise(r[:, :1], f, traded=True)
    assert "not checked, it needs 2 test assets" in advice.summary() and "alphas" in _functions(advice)
    assert "fama_macbeth" not in _functions(advice)
    assert "need more test assets than factors" in advice.summary()
    assert "rank_test" not in _functions(apt.advise(r[:, :1], _panel(useless=True)[1][:, 2:], traded=True))
    assert all(not isinstance(result, str) for result in advice.run().values())


def test_a_constant_test_asset_and_a_flag_given_as_text_are_refused() -> None:
    r, f = _panel()
    r[:, 0] = 0.0
    with pytest.raises(ValueError, match="column 0 is constant"):
        apt.advise(r, f, traded=True)
    with pytest.raises(TypeError, match="traded must be True or False"):
        apt.advise(*_panel(), traded="no")  # type: ignore[arg-type]


@pytest.mark.parametrize(("rho", "pricing"), [(0.0, "csrt"), (0.5, "rsquared_value_test")])
def test_factors_that_are_not_traded_get_no_test_of_their_alphas(rho: float, pricing: str) -> None:
    advice = apt.advise(*_panel(n=20, rho=rho, missing=True), traded=False)
    assert _functions(advice) == [pricing, "giglio_xiu", "beta_test", "fama_macbeth"]
    assert all(not isinstance(result, str) for result in advice.run().values())


def test_with_autocorrelation_the_tests_that_need_independent_errors_are_left_out() -> None:
    wide = apt.advise(*_panel(t=300, n=320, rho=0.5), traded=True)
    assert not {"pesaran_yamagata", "fan_liao_yao", "grs"} & set(_functions(wide))
    assert "adjust_pvalues" in wide.summary()
    r, f = _panel(n=20, rho=0.95, useless=True)
    weak = apt.advise(r, f[:, 2:], traded=True)
    options = {rec.function: rec.options for rec in weak.recommendations}
    assert options["rank_test"] == {"lags": "auto", "bootstrap": 199, "rng": 0}
    assert "premia_interval" not in options and "premia_interval" in weak.summary()
    assert "(too small, as the residuals are autocorrelated)" in weak.summary()


@pytest.mark.parametrize(("t", "n"), [(6, 30), (15, 20), (40, 20), (240, 2), (240, 1)])
@pytest.mark.parametrize("traded", [True, False])
def test_every_recommended_test_runs_on_small_panels(t: int, n: int, traded: bool) -> None:
    r, f = _panel(t=t, n=n, missing=True, useless=True)
    for factors in (f[:, :1], f[:, 2:]):
        results = apt.advise(r, factors, traded=traded).run()
        assert {name: v for name, v in results.items() if isinstance(v, str)} == {}


def test_volatility_that_moves_in_common_does_not_hide_a_useless_factor() -> None:
    found = 0
    for seed in range(20):  # the F test found betas for the useless factor in about 37% of samples
        rng = np.random.default_rng(seed)
        h = rng.standard_normal(240)
        for i in range(1, 240):
            h[i] += 0.95 * h[i - 1]
        vol = np.exp(0.39 * h * np.sqrt(1 - 0.95**2))[:, None]
        f, g = 0.04 * vol * rng.standard_normal((240, 1)), 0.04 * vol * rng.standard_normal((240, 1))
        r = f @ rng.uniform(0.5, 1.5, (1, 12)) + 0.02 * vol * rng.standard_normal((240, 12))
        found += "factor_1" in apt.advise(r, np.hstack([f, g]), traded=True).summary()
    assert found >= 17


def test_results_that_hold_the_frames_given_can_be_compared() -> None:
    r, f = _panel(n=6)
    panels = pd.DataFrame(r, columns=[*"ABCDEF"]), pd.DataFrame(f, columns=["mkt", "smb"])
    for x, y in (panels, tuple(map(pl.from_pandas, panels))):
        assert apt.advise(x, y, traded=True) == apt.advise(x, y, traded=True)
        assert apt.advise(x, y, traded=True) != apt.advise(2 * x, y, traded=True)


def test_fan_liao_yao_is_recommended_only_in_long_samples_with_at_least_as_many_assets() -> None:
    rng = np.random.default_rng(0)
    for t, n, expected in ((119, 150, False), (120, 150, True), (301, 300, False)):
        f = 0.005 + 0.04 * rng.standard_normal((t, 1))
        r = f @ rng.uniform(0.5, 1.5, (1, n)) + 0.02 * rng.standard_normal((t, n))
        assert ("fan_liao_yao" in _functions(apt.advise(r, f, traded=True))) == expected


def test_grs_is_recommended_from_one_period_more_than_assets_and_factors_together() -> None:
    rng = np.random.default_rng(0)
    for t, expected in ((33, True), (32, False)):
        f = 0.005 + 0.04 * rng.standard_normal((t, 2))
        r = f @ rng.uniform(0.5, 1.5, (2, 30)) + 0.02 * rng.standard_normal((t, 30))
        assert ("grs" in _functions(apt.advise(r, f, traded=True))) == expected


def test_every_recommended_test_runs_in_the_smallest_panels() -> None:
    for t in range(6, 34, 3):
        for n in (1, 2, 3, 4, 6, 12, 30):
            for k in (1, 2, 3):
                rng = np.random.default_rng([t, n, k])
                f = 0.005 + 0.04 * rng.standard_normal((t, k))
                r = f @ rng.uniform(0.5, 1.5, (k, n)) + 0.02 * rng.standard_normal((t, n))
                advice = apt.advise(r, f, traded=True)
                refused = {name: res for name, res in advice.run().items() if isinstance(res, str)}
                assert not refused, (t, n, k, refused)


def test_pesaran_yamagata_is_recommended_from_five_residual_degrees_of_freedom() -> None:
    rng = np.random.default_rng(0)
    for t, expected in ((7, True), (6, False)):
        f = 0.005 + 0.04 * rng.standard_normal((t, 1))
        r = f @ rng.uniform(0.5, 1.5, (1, 12)) + 0.02 * rng.standard_normal((t, 12))
        assert ("pesaran_yamagata" in _functions(apt.advise(r, f, traded=True))) == expected


def test_the_betas_are_checked_from_the_first_sample_beta_test_takes() -> None:
    rng = np.random.default_rng(0)
    for t, checked in ((14, True), (13, False)):
        f = 0.005 + 0.04 * rng.standard_normal((t, 2))
        r = f @ rng.uniform(0.5, 1.5, (2, 10)) + 0.02 * rng.standard_normal((t, 10))
        assert (
            any("without significant betas" in x for x in apt.advise(r, f, traded=True).findings) == checked
        )


def test_a_missing_factor_with_loadings_of_both_signs_is_found_and_a_clean_panel_is_not_flagged() -> None:
    rng = np.random.default_rng(3)
    r, f = _panel(n=300)
    loadings = rng.normal(0, 0.5, 300)
    hidden = r + 0.03 * rng.standard_normal((240, 1)) @ (loadings - loadings.mean())[None]
    assert "no component stands out" in apt.advise(r, f, traded=True).summary()
    assert "fan_liao_yao" in _functions(apt.advise(r, f, traded=True))  # from 120 periods on
    assert apt.pesaran_cd(hidden, f, robust=True).pvalue > 0.05  # the loadings cancel
    advice = apt.advise(hidden, f, traded=True)
    assert "giglio_liao_xiu" in _functions(advice) and "giglio_liao_xiu" not in _functions(
        apt.advise(r, f, traded=True)
    )
    assert "one component stands out" in advice.summary() and "alpha may be its premium" in advice.summary()
    assert "giglio_xiu" in _functions(advice) and "fan_liao_yao" not in _functions(advice)


def test_with_autocorrelated_returns_the_alphas_are_tested_with_lags() -> None:
    rng = np.random.default_rng(3)
    r, f = _panel(n=300)
    e = 0.02 * rng.standard_normal(r.shape)
    for i in range(1, len(e)):
        e[i] += 0.5 * e[i - 1]
    r = r + e + 0.03 * rng.standard_normal((240, 1)) @ rng.normal(0, 0.5, (1, 300))
    advice = apt.advise(r, f, traded=True)
    assert [x.options for x in advice.recommendations if x.function == "giglio_liao_xiu"] == [{"lags": 4}]
