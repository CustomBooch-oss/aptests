"""aptests against Julian Thimme's independent implementation (values from scripts/thimme_reference.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import aptests as apt
from aptests.compare import _rsquared_influence
from aptests.two_pass import _long_run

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
    _, h = _rsquared_influence(f, r, "ols", True)
    se_r2 = np.sqrt(_long_run(h[:, None], 3)[0, 0] / len(r))
    assert se_r2 == pytest.approx(ref["se_rsquared_nw3"][0], rel=1e-12)


@pytest.mark.parametrize("seed", sorted(REF))
def test_grs_and_robust_beta_test_match_thimme(seed: str) -> None:
    r, f = panel(int(seed))
    ref = REF[seed]
    assert apt.grs(r, f).statistic == pytest.approx(ref["grs"][0], rel=1e-12)
    stats = [res.statistic for res in apt.beta_test(r, f, robust=True, lags=3)]
    np.testing.assert_allclose(stats, ref["beta_wald_nw3"], rtol=1e-12)
