"""aptests against Julian Thimme's independent implementation (values from scripts/thimme_reference.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import aptests as apt

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from thimme_reference import panel

REF = json.loads((Path(__file__).parent / "data" / "thimme_reference.json").read_text(encoding="utf-8"))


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


@pytest.mark.parametrize("seed", sorted(REF))
def test_csrt_and_robust_grs_match_thimme(seed: str) -> None:
    r, f = panel(int(seed))
    ref = REF[seed]
    t, n, k = r.shape[0], r.shape[1], f.shape[1]
    assert apt.csrt(r, f, robust=True, lags=3).statistic == pytest.approx(t * ref["csrt_q_nw3"][0], rel=1e-12)
    finite = apt.csrt(r, f)
    assert finite.statistic == pytest.approx(ref["csrt_q_iid"][0] * (t - n + 1) / (n - k - 1), rel=1e-12)
    assert finite.pvalue == pytest.approx(ref["csrt_p_finite_iid"][0], rel=1e-4)  # his p is 1 - cdf
    assert apt.grs(r, f, robust=True, lags=3).statistic == pytest.approx(ref["grs_wald_nw3"][0], rel=1e-12)
