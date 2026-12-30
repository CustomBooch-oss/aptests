"""aptests against Julian Thimme's independent implementation (values from scripts/thimme_reference.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import aptests as apt

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from thimme_reference import PREMIA, panel, panel_gx, panel_weak

REF = json.loads((Path(__file__).parent / "data" / "thimme_reference.json").read_text(encoding="utf-8"))
PROVENANCE = REF.pop("_provenance")
FM_LM = REF.pop("fm_lm_intervals", {})


@pytest.mark.parametrize("seed", sorted(REF))
def test_two_pass_standard_errors_match_thimme(seed: str) -> None:
    r, f = panel(int(seed))
    ref = REF[seed]
    fm = apt.fama_macbeth(r, f, lags=3)
    np.testing.assert_allclose(fm.std_errors("fama_macbeth"), ref["se_fama_macbeth"], rtol=1e-12)
    np.testing.assert_allclose(fm.std_errors("shanken"), ref["se_shanken"], rtol=1e-12)
    np.testing.assert_allclose(fm.std_errors("robust"), ref["se_gmm_nw3"], rtol=1e-12)
    np.testing.assert_allclose(fm.std_errors("misspecification_robust"), ref["se_krs_nw3"], rtol=1e-12)
    assert fm.rsquared_std_error == pytest.approx(ref["se_rsquared_nw3"][0], rel=1e-12)


@pytest.mark.parametrize("seed", sorted(REF))
def test_grs_and_robust_beta_test_match_thimme(seed: str) -> None:
    r, f = panel(int(seed))
    ref = REF[seed]
    assert apt.grs(r, f).statistic == pytest.approx(ref["grs"][0], rel=1e-12)
    stats = [res.statistic for res in apt.beta_test(r, f, robust=True, lags=3)]
    np.testing.assert_allclose(stats, ref["beta_wald_nw3"], rtol=1e-12)
    stats = [res.statistic for res in apt.beta_test(r, f, null="equal", robust=True, lags=3)]
    np.testing.assert_allclose(stats, ref["equal_beta_wald_nw3"], rtol=1e-12)
    # The exact F version is (T - K - n) / n times his i.i.d. Wald statistic over T, n = N - 1.
    t, n, k = r.shape[0], r.shape[1] - 1, f.shape[1]
    stats = [res.statistic * n * t / (t - k - n) for res in apt.beta_test(r, f, null="equal")]
    np.testing.assert_allclose(stats, ref["equal_beta_wald_iid"], rtol=1e-12)


@pytest.mark.parametrize("seed", sorted(REF))
def test_csrt_and_robust_grs_match_thimme(seed: str) -> None:
    r, f = panel(int(seed))
    ref = REF[seed]
    t = r.shape[0]
    assert apt.csrt(r, f, robust=True, lags=3).statistic == pytest.approx(t * ref["csrt_q_nw3"][0], rel=1e-12)
    assert apt.csrt(r, f, robust=True).statistic == pytest.approx(t * ref["csrt_q_iid"][0], rel=1e-12)
    assert apt.grs(r, f, robust=True, lags=3).statistic == pytest.approx(ref["grs_wald_nw3"][0], rel=1e-12)


@pytest.mark.parametrize("seed", sorted(REF))
def test_kleibergen_premia_tests_match_thimme(seed: str) -> None:
    r, f = panel(int(seed))
    ref = REF[seed]
    for method, key in [("grs_far", "grs_far"), ("gls_lm", "gls_lm"), ("fm_lm", "fm_lm_f"), ("jfm", "jfm")]:
        res = apt.premia_test(r, f, PREMIA, method=method, factor_means="fixed", intercept=False)
        assert res.statistic == pytest.approx(ref[key][0], rel=1e-10), method
        assert res.pvalue == pytest.approx(ref[key + "_p"][0], rel=1e-8, abs=1e-12), method
    # JGLS: same statistic; Thimme's p-value uses one denominator degree of freedom fewer than Theorem 4
    # of Kleibergen, Kong and Zhan (2023) (T - m), which also scales the statistic.
    assert apt.premia_test(
        r, f, PREMIA, method="jgls", factor_means="fixed", intercept=False
    ).statistic == pytest.approx(ref["jgls_f"][0], rel=1e-10)


@pytest.mark.parametrize("seed", sorted(FM_LM))
def test_fm_lm_intervals_have_the_ends_found_with_the_code_of_thimme(seed: str) -> None:
    r, f = panel_weak(int(seed))
    from_minus_infinity, *ends = FM_LM[seed]
    options = {"method": "fm_lm", "factor_means": "fixed", "intercept": False}
    intervals = np.asarray(apt.premia_interval(r, f, **options).intervals)
    np.testing.assert_allclose(intervals[np.isfinite(intervals)], ends, rtol=1e-9)
    grid = np.r_[np.linspace(-1.0, 1.0, 81), np.linspace(-0.05, 0.05, 80)]
    inside = (np.searchsorted(ends, grid) % 2 == 1) != from_minus_infinity
    assert (np.isin(grid, apt.premia_confidence_set(r, f, grid, **options)) == inside).all()


@pytest.mark.parametrize("seed", sorted(REF))
def test_gmm_sdf_matches_thimme(seed: str) -> None:
    r, f = panel(int(seed))
    f = f[:, :1]
    ref = REF[seed]
    ols = apt.sdf_gmm(r, f)
    np.testing.assert_allclose(ols.params, ref["sdf_ols_b"], rtol=1e-12)
    np.testing.assert_allclose(ols.tstats("robust"), ref["sdf_ols_t"], rtol=1e-10)
    gls = apt.sdf_gmm(r, f, weighting="gls", intercept=False)
    np.testing.assert_allclose(gls.params, ref["sdf_gls_noint_b"], rtol=1e-12)
    np.testing.assert_allclose(gls.tstats("robust"), ref["sdf_gls_noint_t"], rtol=1e-10)
    np.testing.assert_allclose(gls.tstats(), ref["sdf_gls_noint_mis_t"], rtol=1e-10)
    # Without the common pricing error and with W = I only b is compared: Thimme's standard error
    # transposes one factor of the sandwich, (a'D)^-1 a'Sa (a'D)^-1, which matters with the mean block.
    np.testing.assert_allclose(apt.sdf_gmm(r, f, intercept=False).params, ref["sdf_ols_noint_b"], rtol=1e-12)


@pytest.mark.parametrize("seed", sorted(REF))
def test_krs_rsquared_tests_and_premia_wald_test_match_thimme(seed: str) -> None:
    r, f = panel(int(seed))
    ref = REF[seed]
    # His p-value routine fails on these inputs; his statistics and weights are compared instead.
    one = apt.rsquared_value_test(r, f, lags=3)
    assert one.statistic == pytest.approx(-ref["rsquared_one_stat_nw3"][0], rel=1e-12)
    weights = -np.array(ref["rsquared_one_weights_nw3"])
    assert one.pvalue == pytest.approx(apt.weighted_chi2_sf(one.statistic, weights), rel=1e-8)
    zero = apt.rsquared_value_test(r, f, null="zero", lags=3)
    assert zero.statistic == pytest.approx(ref["rsquared_zero_stat_nw3"][0], rel=1e-12)
    weights = np.array(ref["rsquared_zero_weights_nw3"])
    assert zero.pvalue == pytest.approx(apt.weighted_chi2_sf(zero.statistic, weights), rel=1e-8)
    wald = apt.fama_macbeth(r, f, lags=3).wald_test("robust")
    assert wald.statistic == pytest.approx(ref["wald_premia_robust_nw3"][0], rel=1e-12)


@pytest.mark.parametrize("seed", sorted(REF))
def test_giglio_xiu_matches_thimme(seed: str) -> None:
    r, g = panel_gx(int(seed))
    ref = REF[seed]
    for lags, key in [(3, "gx_nw3"), (0, "gx_nw0")]:
        res = apt.giglio_xiu(r, g, lags=lags)
        np.testing.assert_allclose(res.risk_premia, ref[key + "_premia"], rtol=1e-12)
        np.testing.assert_allclose(res.std_errors(), ref[key + "_se"], rtol=1e-12)
        assert res.rsquared == pytest.approx(ref[key + "_rsquared"][0], rel=1e-12)


def test_reference_files_record_the_code_and_versions_that_made_them() -> None:
    assert len(PROVENANCE["source_sha256"]["Omnibus.py"]) == 64
    assert {"generated", "python", "numpy", "scipy"} <= PROVENANCE.keys()
    span = json.loads((Path(__file__).parent / "data" / "spantest_reference.json").read_text())["_provenance"]
    assert {"generated", "spantest", "R"} <= span.keys()
