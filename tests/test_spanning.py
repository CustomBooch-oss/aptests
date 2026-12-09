from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats

import aptests as apt

DATA = Path(__file__).parent / "data"
REFERENCE = json.loads((DATA / "spantest_reference.json").read_text())
CASES = ["small_null", "mid_null", "mid_alpha", "fat_tails", "wide"]


def _load(case: str) -> tuple[np.ndarray, np.ndarray]:
    r1 = np.loadtxt(DATA / f"{case}_r1.csv", delimiter=",", ndmin=2)
    r2 = np.loadtxt(DATA / f"{case}_r2.csv", delimiter=",", ndmin=2)
    return r1, r2


@pytest.mark.parametrize("case", CASES)
def test_grs_matches_r_spantest(case: str) -> None:
    ref = REFERENCE[f"{case}/span_grs"]
    out = apt.grs(*_load(case)[::-1])
    assert out.statistic == pytest.approx(ref["stat"], rel=1e-10)
    assert out.pvalue == pytest.approx(ref["pval"], rel=1e-8)


@pytest.mark.parametrize("case", [c for c in CASES if f"{c}/span_py" in REFERENCE])
def test_pesaran_yamagata_matches_r_spantest(case: str) -> None:
    ref = REFERENCE[f"{case}/span_py"]
    out = apt.pesaran_yamagata(*_load(case)[::-1])
    assert out.statistic == pytest.approx(ref["stat"], rel=1e-10)
    assert out.pvalue == pytest.approx(ref["pval"], rel=1e-8)


@pytest.mark.parametrize("case", CASES)
def test_kan_zhou_f1_equals_grs(case: str) -> None:
    r1, r2 = _load(case)
    assert apt.kan_zhou_f1(r2, r1).statistic == pytest.approx(apt.grs(r2, r1).statistic, rel=1e-10)


@pytest.mark.parametrize("case", CASES)
def test_huberman_kandel_is_product_of_step_down_ratios(case: str) -> None:
    r1, r2 = _load(case)
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    f1, f2 = apt.step_down(r2, r1)
    # |Sigma_R| / |Sigma| = (|Sigma_1| / |Sigma|)(|Sigma_R| / |Sigma_1|)
    inv_u = (1 + f1.statistic * n / (t - k - n)) * (1 + f2.statistic * n / (t - k - n + 1))
    hk = apt.huberman_kandel(r2, r1).statistic
    expected = (inv_u - 1) * (t - k - 1) / 2 if n == 1 else (np.sqrt(inv_u) - 1) * (t - k - n) / n
    assert hk == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("case", CASES)
def test_kempf_memmel_equals_single_regression_gmv_weight_test(case: str) -> None:
    r1, r2 = _load(case)
    t, k, n = r1.shape[0], r1.shape[1], r2.shape[1]
    allr = np.hstack([r1, r2])
    y = allr[:, 0]
    # Regression coefficients on y - r_j are the global minimum-variance weights of asset j.
    full = np.column_stack([np.ones(t)] + [y - allr[:, j] for j in range(1, k + n)])
    bench = full[:, :k]

    def ssr(x: np.ndarray) -> float:
        return float(np.sum((y - x @ np.linalg.lstsq(x, y, rcond=None)[0]) ** 2))

    f = ((ssr(bench) - ssr(full)) / n) / (ssr(full) / (t - k - n))
    assert apt.kempf_memmel(r2, r1).statistic == pytest.approx(f, rel=1e-9)


def test_exact_f_tests_have_uniform_pvalues_under_the_null() -> None:
    rng = np.random.default_rng(1)
    t, k, n = 20, 2, 3
    chol = np.linalg.cholesky(np.full((n, n), 0.3) + 0.7 * np.eye(n))
    p: dict[str, list[float]] = {"f1": [], "f2": [], "hk": [], "km": []}
    for _ in range(2000):
        f = 0.01 + 0.05 * rng.standard_normal((t, k))
        b = rng.uniform(-0.5, 1.5, (k - 1, n))
        beta = np.vstack([b, 1 - b.sum(axis=0)])  # delta = 0
        r = f @ beta + 0.03 * rng.standard_normal((t, n)) @ chol.T  # alpha = 0
        p["f1"].append(apt.kan_zhou_f1(r, f).pvalue)
        p["f2"].append(apt.kan_zhou_f2(r, f).pvalue)
        p["hk"].append(apt.huberman_kandel(r, f).pvalue)
        p["km"].append(apt.kempf_memmel(r, f).pvalue)
    for name, values in p.items():
        assert stats.kstest(values, "uniform").pvalue > 0.001, name


def test_tests_reject_when_the_null_is_false() -> None:
    r1, r2 = _load("mid_alpha")
    assert apt.grs(r2, r1).pvalue < 1e-6
    assert apt.huberman_kandel(r2, r1).pvalue < 1e-6


def test_step_down_returns_f1_then_f2() -> None:
    r1, r2 = _load("mid_null")
    f1, f2 = apt.step_down(r2, r1)
    assert (f1.name, f2.name) == ("Kan-Zhou F1", "Kan-Zhou F2")
    assert f2.df == (r2.shape[1], r1.shape[0] - r1.shape[1] - r2.shape[1] + 1)


def test_inputs_accept_lists_and_one_dimensional_arrays() -> None:
    r1, r2 = _load("small_null")
    a = apt.grs(r2[:, 0], r1[:, 0].tolist())
    b = apt.grs(r2, r1)
    assert a.statistic == pytest.approx(b.statistic)


def test_input_validation() -> None:
    r1, r2 = _load("mid_null")
    with pytest.raises(ValueError, match="same number of periods"):
        apt.grs(r2, r1[:-1])
    bad = r2.copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        apt.huberman_kandel(bad, r1)
    with pytest.raises(ValueError, match="T - K - N"):
        apt.grs(r2[:8], r1[:8])
    with pytest.raises(ValueError, match="T - K - 1 > 4"):
        apt.pesaran_yamagata(r2[:7], r1[:7])
    with pytest.raises(ValueError, match="2-D"):
        apt.grs(np.zeros((2, 2, 2)), r1)


@pytest.mark.parametrize("lags", [0, 3])
def test_robust_huberman_kandel_matches_the_statsmodels_wald_test_for_one_asset(lags: int) -> None:
    rng = np.random.default_rng(5)
    f = 0.005 + 0.04 * rng.standard_normal((600, 2))
    r = 0.001 + f @ np.array([0.6, 0.5]) + 0.02 * (1 + 5 * np.abs(f[:, 0])) * rng.standard_normal(600)
    kw = (
        {"cov_type": "HC0"}
        if lags == 0
        else {"cov_type": "HAC", "cov_kwds": {"maxlags": lags, "use_correction": False}}
    )
    ols = sm.OLS(r, sm.add_constant(f)).fit(**kw)
    wald = ols.wald_test((np.array([[1, 0, 0], [0, 1, 1]]), np.array([0, 1])), scalar=True).statistic
    res = apt.huberman_kandel(r, f, robust=True, lags=lags)
    assert res.statistic == pytest.approx(float(wald), rel=1e-10)
    assert (res.distribution, res.df) == ("chi2", (2.0,))
    with pytest.raises(ValueError, match="robust=True"):
        apt.huberman_kandel(r, f, lags=lags + 1)
