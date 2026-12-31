from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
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
    out = apt.pesaran_yamagata(*_load(case)[::-1], small_sample=False)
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


def test_step_down_returns_f1_then_f2() -> None:
    r1, r2 = _load("mid_null")
    f1, f2 = apt.step_down(r2, r1)
    assert (f1.name, f2.name) == ("Kan-Zhou F1", "Kan-Zhou F2")


def test_inputs_accept_lists_and_one_dimensional_arrays() -> None:
    r1, r2 = _load("small_null")
    a = apt.grs(r2[:, 0], r1[:, 0].tolist())
    b = apt.grs(r2, r1)
    assert a.statistic == pytest.approx(b.statistic)


def test_input_validation() -> None:
    r1, r2 = _load("mid_null")
    with pytest.raises(ValueError, match="T - K - N"):
        apt.grs(r2[:8], r1[:8])
    with pytest.raises(ValueError, match="T - K - 1 > 4"):
        apt.pesaran_yamagata(r2[:7], r1[:7])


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
    res = apt.huberman_kandel(r, f, robust=True, lags=lags, fixed_b=False)
    assert res.statistic == pytest.approx(float(wald), rel=1e-10)
    assert (res.distribution, res.df) == ("chi2", (2.0,))
    with pytest.raises(ValueError, match="robust=True"):
        apt.huberman_kandel(r, f, lags=lags + 1)


def _alpha_data(t: int = 300, n: int = 6, alpha: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    f = 0.005 + 0.04 * rng.standard_normal((t, 3))
    return alpha + f @ rng.uniform(0.5, 1.5, (3, n)) + 0.02 * rng.standard_normal((t, n)), f


def test_alphas_match_statsmodels_ols_and_hac_regressions_asset_by_asset() -> None:
    r, f = _alpha_data()
    res = apt.alphas(r, f, lags=3)
    x = sm.add_constant(f)
    for i in range(r.shape[1]):
        ols = sm.OLS(r[:, i], x).fit()
        hac = sm.OLS(r[:, i], x).fit(cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": False})
        assert res.alphas[i] == pytest.approx(ols.params[0], rel=1e-12)
        np.testing.assert_allclose(res.betas[i], ols.params[1:], rtol=1e-12)
        assert res.std_errors()[i] == pytest.approx(ols.bse[0], rel=1e-12)  # "ols" is the default
        assert res.std_errors("robust")[i] == pytest.approx(hac.bse[0], rel=1e-12)
        assert res.rsquared[i] == pytest.approx(ols.rsquared, rel=1e-12)
    assert res.tstats()[0] == pytest.approx(res.alphas[0] / res.std_errors("ols")[0])


def test_alphas_fama_french_statistics_follow_their_definitions() -> None:
    r, f = _alpha_data()
    res = apt.alphas(r, f)
    t = r.shape[0]
    dev_t = r - r.mean(axis=1, keepdims=True)
    dev = dev_t.mean(axis=0)
    assert res.mean_absolute_alpha == pytest.approx(np.abs(res.alphas).mean())
    assert res.relative_mean_absolute_alpha == pytest.approx(np.abs(res.alphas).mean() / np.abs(dev).mean())
    alpha2 = (res.alphas**2 - res.std_errors("ols") ** 2).mean()
    mu2 = (dev**2 - dev_t.var(axis=0, ddof=1) / t).mean()
    assert res.unexplained_share == pytest.approx(alpha2 / mu2)
    assert res.mean_rsquared == pytest.approx(res.rsquared.mean())


def test_unexplained_share_is_near_zero_for_a_true_model_and_near_one_for_irrelevant_factors() -> None:
    rng = np.random.default_rng(3)
    t, n = 20_000, 10
    f = 0.006 + 0.04 * rng.standard_normal((t, 1))
    beta = np.linspace(0.5, 1.5, n)
    priced = f @ beta[None, :] + 0.02 * rng.standard_normal((t, n))  # mean returns line up with betas
    assert abs(apt.alphas(priced, f).unexplained_share) < 0.05
    noise = 0.02 * rng.standard_normal((t, 1))
    centred = priced - priced.mean()  # grand mean zero, so the alphas are the deviations themselves
    assert apt.alphas(centred, noise).unexplained_share == pytest.approx(1.0, abs=0.05)


def test_alphas_relative_statistics_are_none_when_they_cannot_be_estimated() -> None:
    r, f = _alpha_data(n=1)
    res = apt.alphas(r, f)
    assert res.relative_mean_absolute_alpha is None and res.unexplained_share is None
    assert "n/a" in res.summary()
    r, f = _alpha_data(t=60, n=4, alpha=0.0)
    r = r - r.mean(axis=0) + 0.005  # equal mean returns: no dispersion to explain
    res = apt.alphas(r, f)
    assert res.unexplained_share is None and res.relative_mean_absolute_alpha is None


def test_alphas_keeps_names_and_tabulates_one_row_per_asset() -> None:
    r, f = _alpha_data()
    res = apt.alphas(pd.DataFrame(r, columns=list("abcdef")), pd.DataFrame(f, columns=["mkt", "smb", "hml"]))
    frame = res.to_frame()
    assert (
        list(frame.index) == list("abcdef")
        and "beta_smb" in frame.columns
        and "tstats_robust" in frame.columns
    )
    assert "A|a| =" in res.summary() and res.summary().splitlines()[2].startswith("a ")


def test_alphas_needs_more_periods_than_regressors() -> None:
    r, f = _alpha_data(t=4)
    with pytest.raises(ValueError, match="T > K"):
        apt.alphas(r, f)


def test_kan_zhou_f2_works_at_the_smallest_sample_it_allows() -> None:
    for seed in range(50):
        rng = np.random.default_rng(seed)
        f, r = rng.standard_normal((10, 2)), rng.standard_normal((10, 8))
        res = apt.kan_zhou_f2(r, f)
        assert res.df == (8, 1) and 0 < res.pvalue < 1


def test_a_constant_test_asset_is_refused_whatever_its_value() -> None:
    rng = np.random.default_rng(0)
    f, r = 0.04 * rng.standard_normal((241, 2)), 0.04 * rng.standard_normal((241, 3))
    for c in rng.uniform(-0.1, 0.1, 50):
        r[:, 1] = c
        with pytest.raises(ValueError, match="column 1 is constant"):
            apt.grs(r, f)


def test_robust_huberman_kandel_needs_more_periods_than_restrictions() -> None:
    rng = np.random.default_rng(0)
    f, r = 0.04 * rng.standard_normal((20, 1)), 0.04 * rng.standard_normal((20, 9))
    assert apt.huberman_kandel(r, f, robust=True).statistic > 0
    with pytest.raises(ValueError, match="needs T > 2N"):
        apt.huberman_kandel(r[:19], f[:19], robust=True)


PLM = json.loads((DATA / "plm_reference.json").read_text())


@pytest.mark.parametrize("case", [k for k in PLM if k != "_provenance"])
def test_pesaran_cd_matches_r_plm(case: str) -> None:
    f, r = (np.loadtxt(DATA / f"{case}_r{i}.csv", delimiter=",", ndmin=2) for i in (1, 2))
    res = apt.pesaran_cd(r, f, robust=False)
    assert res.statistic == pytest.approx(PLM[case]["stat"], rel=1e-12)
    assert res.pvalue == pytest.approx(PLM[case]["pval"], rel=1e-9)


def test_pesaran_cd_keeps_its_size_with_many_assets_and_finds_an_omitted_factor() -> None:
    rng = np.random.default_rng(12)
    t, n, reps = 120, 150, 400
    null = omitted = 0
    for _ in range(reps):
        f = rng.standard_normal((t, 2))
        e = rng.standard_normal((t, n))
        null += apt.pesaran_cd(f @ np.ones((2, n)) + e, f).pvalue < 0.05
        omitted += apt.pesaran_cd(f @ np.ones((2, n)) + e, f[:, :1]).pvalue < 0.05
    assert 0.02 < null / reps < 0.09 and omitted == reps
    with pytest.raises(ValueError, match="at least 2 test assets"):
        apt.pesaran_cd(e[:, :1], f)
    with pytest.raises(ValueError, match="needs T > K"):
        apt.pesaran_cd(e[:4], f[:4])


def _fly_by_hand(
    r: np.ndarray, f: np.ndarray, c: float, soft: bool
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Fan, Liao and Yao's J_wald, J0 and screened set written out as in their section 4."""
    t, n = r.shape
    fbar = f.mean(axis=0)
    w = np.linalg.solve(f.T @ f / t, fbar)
    a = 1 - fbar @ w
    alpha = (1 - f @ w) @ r / (t * a)  # their (4.2)
    x = np.column_stack([np.ones(t), f])
    u = r - x @ np.linalg.lstsq(x, r, rcond=None)[0]
    s = u.T @ u / t
    sigma = s.copy()
    for i in range(n):
        for j in range(n):
            if i != j:
                tau = c * np.sqrt(s[i, i] * s[j, j] * np.log(n) / t)
                sigma[i, j] = (
                    np.sign(s[i, j]) * max(abs(s[i, j]) - tau, 0) if soft else s[i, j] * (abs(s[i, j]) > tau)
                )
    jwald = (t * a * alpha @ np.linalg.inv(sigma) @ alpha - n) / np.sqrt(2 * n)
    v = np.diag(s) / (t * a)
    screened = [j for j in range(n) if abs(alpha[j]) > np.sqrt(v[j]) * np.log(np.log(t)) * np.sqrt(np.log(n))]
    return (
        jwald,
        np.sqrt(n) * sum(alpha[j] ** 2 / v[j] for j in screened),
        screened,
        alpha,
        alpha / np.sqrt(v),
    )


@pytest.mark.parametrize("thresholding", ["soft", "hard"])
@pytest.mark.parametrize("c", [0.5, 1.0, 3.0])
def test_fan_liao_yao_equals_its_formulas_written_out(thresholding: str, c: float) -> None:
    rng = np.random.default_rng(5)
    t, n = 80, 12
    f = 0.005 + 0.04 * rng.standard_normal((t, 2))
    common = rng.standard_normal((t, 1))
    r = (
        0.03 * (np.arange(n) < 2)
        + f @ rng.uniform(0.5, 1.5, (2, n))
        + 0.02 * (rng.standard_normal((t, n)) + 0.5 * common)
    )
    res = apt.fan_liao_yao(r, f, thresholding=thresholding, threshold_c=c, small_sample=False)
    jwald, j0, screened, alpha, tstats = _fly_by_hand(r, f, c, thresholding == "soft")
    np.testing.assert_allclose(res.alphas, alpha, rtol=1e-10)
    np.testing.assert_allclose(res.tstats, tstats, rtol=1e-10)
    assert res.screening_threshold == pytest.approx(np.log(np.log(t)) * np.sqrt(np.log(n)), rel=1e-12)
    assert res.wald.statistic == pytest.approx(jwald, rel=1e-10)
    assert res.screening == pytest.approx(j0, rel=1e-10)
    assert res.screened == [f"asset_{j}" for j in screened] and screened
    assert res.test.statistic == pytest.approx(jwald + j0, rel=1e-10)
    assert res.test.pvalue == pytest.approx(stats.norm.sf(jwald + j0), rel=1e-10)


def test_fan_liao_yao_rarely_rejects_a_true_model_in_short_samples() -> None:
    rejected = np.zeros(2)
    for seed in range(200):
        rng = np.random.default_rng(seed)
        f, r = rng.standard_normal((60, 3)), rng.standard_normal((60, 100))
        paper = apt.fan_liao_yao(r, f, threshold_c=1, small_sample=False)
        rejected += [apt.fan_liao_yao(r, f).test.pvalue < 0.05, paper.test.pvalue < 0.05]
    assert rejected[0] / 200 < 0.12 < 0.35 < rejected[1] / 200  # 7% and 48% in 10,000 samples


def test_fan_liao_yao_names_the_screened_assets_and_is_the_wald_test_when_none_pass() -> None:
    rng = np.random.default_rng(8)
    t, n = 300, 60
    f = 0.005 + 0.04 * rng.standard_normal((t, 3))
    r = f @ rng.uniform(0.5, 1.5, (3, n)) + 0.03 * rng.standard_normal((t, n))
    names = [f"stock {i}" for i in range(n)]
    null = apt.fan_liao_yao(pd.DataFrame(r, columns=names), f)
    assert null.screened == [] and null.screening == 0 and null.test.statistic == null.wald.statistic
    r[:, 7] += 0.009
    res = apt.fan_liao_yao(pd.DataFrame(r, columns=names), f)
    assert res.screened == ["stock 7"] and res.test.pvalue < 1e-6 < res.wald.pvalue
    assert "stock 7" in str(res) and "no alpha passed" in str(null)
    frame = res.to_frame()
    assert list(frame.columns) == ["alphas", "tstats", "screened"] and list(frame.index) == names
    assert list(frame.index[frame["screened"]]) == res.screened
    assert res.nobs == t and res.test.nobs == t


def test_fan_liao_yao_runs_with_more_assets_than_periods_and_refuses_a_singular_covariance() -> None:
    rng = np.random.default_rng(9)
    t, n = 60, 200
    f = 0.005 + 0.04 * rng.standard_normal((t, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, n)) + 0.03 * rng.standard_normal((t, n))
    res = apt.fan_liao_yao(r, f)
    assert np.isfinite(res.test.statistic) and 0 <= res.test.pvalue <= 1
    with pytest.raises(ValueError, match="needs T - K - 1 > 4"):
        apt.fan_liao_yao(r[:7], f[:7])
    with pytest.raises(ValueError, match="not positive definite with threshold_c = 0"):
        apt.fan_liao_yao(r, f, threshold_c=0)
    twin = np.hstack([r, r[:, :1]])  # hard thresholding keeps the correlation of 1: singular
    with pytest.raises(ValueError, match="repeats another"):
        apt.fan_liao_yao(twin, f, thresholding="hard")
    with pytest.raises(ValueError, match="at least 2 test assets"):
        apt.fan_liao_yao(r[:, :1], f)


def test_fan_liao_yao_refuses_repeated_test_asset_names() -> None:
    rng = np.random.default_rng(3)
    f = rng.standard_normal((200, 1))
    r = pd.DataFrame(f @ rng.standard_normal((1, 6)) + rng.standard_normal((200, 6)), columns=list("abcdea"))
    with pytest.raises(ValueError, match="test_assets has more than one 'a'"):
        apt.fan_liao_yao(r, f)


def test_the_robust_cd_test_keeps_its_size_when_volatility_moves_in_common_and_finds_a_factor() -> None:
    plain, robust, signs = [], [], []
    for seed in range(300):
        rng = np.random.default_rng(seed)
        h = rng.standard_normal((240, 1))
        for i in range(1, 240):
            h[i] = 0.95 * h[i - 1] + 0.312 * h[i]
        f, e = 0.04 * rng.standard_normal((240, 1)), np.exp(0.8 * h) * rng.standard_normal((240, 20))
        r = f @ rng.uniform(0.5, 1.5, (1, 20)) + 0.02 * e
        plain.append(apt.pesaran_cd(r, f, robust=False).pvalue < 0.05)
        robust.append(apt.pesaran_cd(r, f, bootstrap=0).pvalue < 0.05)
        signs.append(apt.pesaran_cd(r, f, bootstrap=199, rng=seed).pvalue < 0.05)
    assert np.mean(plain) > 0.2 and np.mean(robust) < 0.12 and 0.02 < np.mean(signs) < 0.09
    r += 0.02 * rng.standard_normal((240, 1))
    assert apt.pesaran_cd(r, f, bootstrap=0).pvalue < 1e-4
    assert apt.pesaran_cd(r, f, rng=0).pvalue == 0.001


def test_frames_refuse_repeated_factor_names_instead_of_losing_a_column() -> None:
    rng = np.random.default_rng(0)
    f = pd.DataFrame(0.04 * rng.standard_normal((120, 2)), columns=["Mkt", "Mkt"])
    r = f.to_numpy() @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((120, 6))
    for result in (apt.alphas(r, f), apt.leave_out(r, f)):
        with pytest.raises(ValueError, match="more than one 'Mkt'"):
            result.to_frame()


@pytest.mark.parametrize("n", [1, 5])
@pytest.mark.parametrize("robust", [False, True])
def test_huberman_kandel_when_the_benchmarks_do_span(n: int, robust: bool) -> None:
    rng = np.random.default_rng(3)
    x = 0.005 + 0.04 * rng.standard_normal((150, 3))
    b = rng.uniform(-0.5, 1.0, (3, n))
    b[2] = 1 - b[0] - b[1]
    r = x @ b + 0.02 * rng.standard_normal((150, n))
    res = apt.huberman_kandel(r, x, robust=robust)
    assert 0.001 < res.pvalue < 0.999
    if robust:
        left = 150 - 3 - 2 * n  # of the 150 - 3 - 1 degrees of freedom of the residuals
        hotelling = left / (150 * 2 * n) * res.statistic
        assert res.pvalue == pytest.approx(stats.f.sf(hotelling, 2 * n, left), rel=1e-12)
        limit = apt.huberman_kandel(r, x, robust=True, fixed_b=False)
        assert limit.pvalue == pytest.approx(stats.chi2.sf(res.statistic, 2 * n), rel=1e-12)
    else:
        assert res.df == ((2, 146) if n == 1 else (2 * n, 2 * (150 - 3 - n)))
        assert res.pvalue == pytest.approx(stats.f.sf(res.statistic, *res.df), rel=1e-12)


def test_tables_refuse_two_assets_of_the_same_name() -> None:
    rng = np.random.default_rng(0)
    f = 0.04 * rng.standard_normal((120, 2))
    r = f @ rng.uniform(0.5, 1.5, (2, 4)) + 0.02 * rng.standard_normal((120, 4))
    r = pd.DataFrame(r, columns=["Lo", "Hi", "Lo", "Hi"])
    for table in (apt.alphas(r, f).to_frame, apt.fama_macbeth(r, f).asset_frame):
        with pytest.raises(ValueError, match="test_assets has more than one 'Lo'"):
            table()


def test_grs_power_equals_the_rejection_rate_in_samples_with_the_same_noncentrality() -> None:
    """Factors with a fixed sample Sharpe ratio, so that the noncentral F is exact."""
    rng = np.random.default_rng(12)
    t, n = 60, 5
    f = rng.standard_normal((t, 1))
    f = 0.04 * ((f - f.mean()) / f.std() + 0.1)
    alpha = 0.02 * 0.18 * np.ones(n)  # alpha' Sigma^-1 alpha = 5 * 0.18^2
    p = [apt.grs(alpha + f + 0.02 * rng.standard_normal((t, n)), f).pvalue for _ in range(4000)]
    expected = apt.grs_power(t, n, 1, np.sqrt(0.01 + n * 0.18**2), factor_sharpe_ratio=0.1)
    assert np.mean(np.array(p) < 0.05) == pytest.approx(float(expected), abs=0.025)


def test_grs_power_matches_r_pwr() -> None:
    pwr = np.array(json.loads((DATA / "pwr_reference.json").read_text())["cases"])
    t, n, k, total, own, power = pwr.T
    np.testing.assert_allclose(apt.grs_power(t, n, k, total, factor_sharpe_ratio=own), power, atol=1e-8)


def test_grs_power_rises_with_the_sample_and_is_the_level_under_the_null() -> None:
    power = apt.grs_power([60, 120, 240, 600], 10, 3, 0.3, factor_sharpe_ratio=0.1)
    assert (np.diff(power) > 0).all() and power.shape == (4,)
    assert apt.grs_power(120, 10, 3, 0.1, factor_sharpe_ratio=0.1) == pytest.approx(0.05)
    assert apt.grs_power(120, 10, 3, 0.1 + 1e-9, factor_sharpe_ratio=0.1) == pytest.approx(0.05, abs=1e-6)
    with pytest.raises(ValueError, match="at least factor_sharpe_ratio"):
        apt.grs_power(120, 10, 3, 0.1, factor_sharpe_ratio=0.2)
    with pytest.raises(ValueError, match="T - N - K >= 1"):
        apt.grs_power(12, 10, 3, 0.1)
    with pytest.raises(ValueError, match="broadcast"):
        apt.grs_power([60, 120], [1, 2, 3], 3, 0.1)


def test_grs_power_runs_from_the_level_to_one_at_any_sharpe_ratio() -> None:
    ratios = np.array([0.0, 1e-300, 1e-200, 1e-160, 1e-12, 1e3, 1e5, 1e8, 1e160, 1e200, 1e308])
    with np.errstate(all="raise", under="ignore"):
        for n, t in ((5, 120), (1, 3)):  # one degree of freedom at worst
            power = apt.grs_power(t, n, 1, ratios)
            assert power == pytest.approx([0.05] * 5 + [1.0] * 6, abs=1e-12)
    # 3-4-5: with a huge factor Sharpe ratio only the relative gap counts
    assert apt.grs_power(120, 5, 2, 5e200, factor_sharpe_ratio=4e200) == pytest.approx(
        float(apt.grs_power(120, 5, 2, 5e9, factor_sharpe_ratio=4e9))
    )


@pytest.mark.parametrize("size", [(60, 5, 1), (40, 25, 3), (12, 1, 1), (7, 5, 1)])
def test_grs_power_is_the_integral_of_a_noncentral_chi_square_over_the_other(
    size: tuple[int, int, int],
) -> None:
    from scipy import integrate

    (t, n, k), total, own = size, 0.45, 0.3
    d2 = t - n - k
    share = stats.f.ppf(0.95, n, d2) * n / d2
    noncentrality = t * (total**2 - own**2) / (1 + own**2)
    expected = integrate.quad(
        lambda u: stats.ncx2.sf(share * u, n, noncentrality) * stats.chi2.pdf(u, d2), 0, np.inf, epsabs=1e-12
    )[0]
    assert apt.grs_power(t, n, k, total, factor_sharpe_ratio=own) == pytest.approx(expected, abs=1e-8)
    assert apt.grs_power(t, n, k, total) > apt.grs_power(t, n, k, total, factor_sharpe_ratio=own)
    assert apt.grs_power(t, n, k, 0.0) == pytest.approx(0.05)


@pytest.mark.parametrize("test", [apt.huberman_kandel, apt.kempf_memmel, apt.kan_zhou_f2, apt.step_down])
def test_percent_beside_decimals_is_refused_in_the_spanning_tests(test) -> None:
    """The test assets in percent alone took a true null from p = 0.14 to 3e-211."""
    rng = np.random.default_rng(0)
    f = 0.01 + 0.04 * rng.standard_normal((240, 2))
    r = f @ np.array([[0.3, 0.6], [0.7, 0.4]]) + 0.02 * rng.standard_normal((240, 2))
    first = test(r, f)
    both = test(100 * r, 100 * f)
    for a, b in zip(*(x if isinstance(x, tuple) else (x,) for x in (first, both)), strict=True):
        assert a.pvalue == pytest.approx(b.pvalue, rel=1e-6)
    for args in ((100 * r, f), (r, 100 * f)):
        with pytest.raises(ValueError, match="different units"):
            test(*args)
    bills = 0.003 + 0.0005 * rng.standard_normal((240, 1))  # small, but in decimals as well
    test(r, bills)


def test_quiet_assets_in_percent_beside_stocks_in_decimals_are_refused_and_bills_are_not() -> None:
    """Bond funds in percent are only 30 times as large as stocks in decimals: p went from 0.6 to 0."""
    rng = np.random.default_rng(4)
    stocks = 0.008 + 0.04 * rng.standard_normal((240, 1))
    bond = 0.003 + 0.012 * rng.standard_normal((240, 1))
    funds = bond + 0.004 * rng.standard_normal((240, 2))
    benchmarks = np.column_stack([stocks, bond])
    with pytest.raises(ValueError, match="different units"):
        apt.huberman_kandel(100 * funds, benchmarks)
    bills = 0.1 + 0.05 * rng.random((240, 1))  # in percent, as the stocks
    assert np.isfinite(apt.huberman_kandel(100 * stocks, bills).statistic)


def test_the_limits_of_mixed_units_between_benchmarks_and_assets() -> None:
    rng = np.random.default_rng(0)
    big, small = 5.0 * rng.standard_normal((120, 2)), rng.standard_normal((120, 2))
    small /= np.abs(small).max()
    for size, refused in ((0.45, True), (0.55, False)):  # decimals seldom exceed 0.5, quiet percent can
        for sign in (1, -1):
            pair = (20 * big, sign * size * small)
            if refused:
                with pytest.raises(ValueError, match="different units"):
                    apt.huberman_kandel(*pair)
            else:
                apt.huberman_kandel(*pair)
    apt.huberman_kandel(20 * big, 0.4 * np.abs(small))  # bills are never negative


@pytest.mark.parametrize("n", [1, 2, 12])
def test_spanning_tests_equal_the_regressions_of_statsmodels(n: int) -> None:
    """Wilks' lambda of a multivariate regression, and the F test of Kempf and Memmel's single regression."""
    from statsmodels.multivariate.multivariate_ols import _MultivariateOLS
    from statsmodels.regression.linear_model import OLS

    rng = np.random.default_rng(n)
    t, k = 90, 3
    r1 = 0.008 + 0.04 * rng.standard_normal((t, k))
    r2 = r1 @ rng.dirichlet(np.ones(k), n).T + 0.02 * rng.standard_normal((t, n))
    first, one = r1[:, :1], np.ones((t, 1))

    def wilks(x: np.ndarray, rows: list[int]) -> tuple[float, float, float]:
        restriction = np.eye(x.shape[1])[rows]
        if n == 1:
            f = OLS((r2 - first)[:, 0], x).fit().f_test(restriction)
            return float(f.fvalue), f.df_num, f.df_denom
        test = _MultivariateOLS(r2 - first, x).fit().mv_test([("null", restriction)])
        row = test.results["null"]["stat"].loc["Wilks' lambda"]
        return float(row["F Value"]), float(row["Num DF"]), float(row["Den DF"])

    # r2 - first = alpha - delta * first + ..., so alpha and delta are coefficients
    no_alpha = np.hstack([first, r1[:, 1:] - first])
    x = np.hstack([one, no_alpha])
    differences = first - np.hstack([r1[:, 1:], r2])
    gmv = OLS(r1[:, 0], np.hstack([one, differences])).fit().f_test(np.eye(k + n)[k:])
    f1, f2 = apt.step_down(r2, r1)
    for res, (stat, d1, d2) in (
        (apt.huberman_kandel(r2, r1), wilks(x, [0, 1])),
        (f1, wilks(x, [0])),
        (f2, wilks(no_alpha, [0])),
        (apt.kempf_memmel(r2, r1), (float(gmv.fvalue), gmv.df_num, gmv.df_denom)),
    ):
        assert res.df == (d1, d2)
        assert res.statistic == pytest.approx(stat, rel=1e-9)
