# aptests

[![PyPI](https://img.shields.io/pypi/v/aptests?cacheSeconds=3600)](https://pypi.org/project/aptests/) [![CI](https://github.com/CustomBooch-oss/aptests/actions/workflows/ci.yml/badge.svg)](https://github.com/CustomBooch-oss/aptests/actions/workflows/ci.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24988722.svg)](https://doi.org/10.5281/zenodo.24988722)

Asset-pricing tests in Python: the standard checks of a factor model, validated against R, published identities and simulation.

| Question | Function |
| :--- | :--- |
| All the standard checks of a model, in one report? | `evaluate`: alpha tests, identification, Fama-MacBeth with every standard error, HJ distance |
| What is each portfolio's alpha, and how much of the spread in average returns is left? | `alphas`: alphas with OLS and Newey-West t-statistics, and the Fama-French (2015) summary statistics |
| Do the factors price these portfolios (all alphas zero)? | `grs` (exact F, or robust Wald), `kan_zhou_f1`, `pesaran_yamagata` (many assets, `N` can exceed `T`) |
| Do the benchmark assets span the test assets' mean-variance frontier? | `huberman_kandel` (exact F, or GMM Wald robust to non-normality), `step_down` (`kan_zhou_f1` then `kan_zhou_f2`), `kempf_memmel` |
| What are the factor risk premia, with honest standard errors? | `fama_macbeth`: Fama-MacBeth, Shanken, robust and misspecification-robust (Kan-Robotti-Shanken) errors, OLS or GLS, and the standard error of the cross-sectional R-squared; `csrt`: Shanken's cross-sectional test that the pricing errors are zero |
| Do assets start late, end early or have gaps? Do a few assets drive the premia? | `fama_macbeth(unbalanced=True)` (every return is used; Fama-MacBeth standard errors), `leave_out` (the regression without each asset or group) |
| Are the model's residuals correlated across assets? | `pesaran_cd` (Pesaran's CD test; `N` can exceed `T`) |
| Is a factor useless, or are the premia not identified? | `beta_test` (zero or equal betas; exact F, or robust Wald), `rank_test` (Kleibergen-Paap rank test of `[1, B]`), `premia_test`, `premia_interval` and `premia_confidence_set` (Anderson-Rubin-type premia test, valid for weak factors, and Kleibergen's GLS-LM, FM-LM, J and CLR tests with exact small-sample versions) |
| How do several models compare on the same assets and periods? | `compare_models`: GRS, the Fama-French alpha statistics, Sharpe ratio, cross-sectional R-squared and HJ distance side by side |
| Which of two models prices the assets better? | `rsquared_test` (cross-sectional R-squared, Kan-Robotti-Shanken), `hj_distance_test` (HJ distance, Kan-Robotti), `sharpe_model_test` (maximum Sharpe ratio of traded factors, Barillas-Kan-Robotti-Shanken); nested or non-nested |
| What is a factor's premium if the model omits factors? | `giglio_xiu` (three-pass estimator, Giglio-Xiu), or `supervised_pca` when some factors are weak (Giglio-Xiu-Zhang), for many test assets |
| Does a model of traded factors miss a priced factor? | `omitted_factor_check`: out-of-sample Sharpe ratios of the model and of the latent factors behind the test assets (Giglio-Xiu-Zhang) |
| Is the cross-sectional R-squared 1, or 0? Are all premia zero? Does a traded factor price itself? | `rsquared_value_test` (Kan-Robotti-Shanken), `TwoPassResult.wald_test`, `traded_premia_test` (Lewellen-Nagel-Shanken) |
| How far is a linear SDF from pricing the assets? | `hj_distance`: Hansen-Jagannathan distance, the Jagannathan-Wang test, and misspecification-robust standard errors of the SDF coefficients |
| What are the SDF loadings b in m = 1 - b'(f - Ef)? | `sdf_gmm`: GMM on excess returns (Cochrane), with Burnside's common pricing error, OLS or GLS weights, misspecification-robust standard errors (Gospodinov-Kan-Robotti) and the J test |
| Is one Sharpe ratio higher than another, and how precise is each? | `sharpe_ratio` (robust confidence intervals), `sharpe_test` (Ledoit-Wolf test of a difference) |
| Which of many candidate factors does a model need? | `harvey_liu`: Harvey-Liu bootstrap selection, one factor at a time, with the multiple-testing adjustment for the number of candidates; individual stocks with missing returns allowed |
| Does a new factor add to a zoo of hundreds of existing ones? | `feng_giglio_xiu`: Feng-Giglio-Xiu double-selection LASSO estimate and t-test of the new factor's SDF loading, controlling for the factors that matter among many |
| Many factors or strategies tested at once? | `adjust_pvalues`: Bonferroni, Holm, Benjamini-Hochberg, Benjamini-Yekutieli |
| How strongly do the data favour the model, given a prior on mispricing? | `bayes_alpha_test`: Barillas-Shanken (2018) Bayes factor and posterior probability; also compares nested models |

**Documentation: [custombooch-oss.github.io/aptests](https://custombooch-oss.github.io/aptests/)**, with a guide to choosing a test, worked examples and the API reference.

Depends only on NumPy and SciPy. Inputs are anything `numpy.asarray` accepts (NumPy, pandas, Polars), with periods in rows.

## Known limitations

- Rows are paired by position: row t of the test assets goes with row t of the factors. pandas inputs must have equal indexes, or aptests raises an error; NumPy arrays and Polars frames have no index, so they must already be in the same order. `align` matches panels by date, and `check_data` looks for problems before any test is run. Date and text columns are refused, not read as returns.
- Asymptotic versions of some tests over-reject in short samples or with many test assets (for example the rank test's chi-square p-values: 10% to 17% at the 5% level with 25 assets and T = 720, and 68% at T = 120). The guides give the figures, and the affected tests offer exact or bootstrap p-values.
- By default the i.i.d. methods of `premia_test` (all but `"ar"`) treat the factors as fixed, as the papers behind them do; for traded factors they then over-reject a true premium (up to 25% at the 5% level in simulations). `factor_means="estimated"` corrects GRS-FAR, GLS-LM, JGLS and FM-LM (sizes 4.3% to 5.6% in simulations); JFM and CLR have no correction. The identification guide gives the figures.
- Some results are checked against one outside implementation only, or (the CLR test, `rsquared_test`) against an independent calculation in the tests rather than another package; the [validation page](https://custombooch-oss.github.io/aptests/validation/) lists every check.

## Install

```bash
pip install aptests
pip install "aptests[plot]"  # with matplotlib, for the .plot() figures
```

## Examples

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(0)
factors = 0.005 + 0.04 * rng.standard_normal((240, 3))  # T x K excess returns
portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))

apt.grs(portfolios, factors)
# TestResult(name='GRS', statistic=..., pvalue=..., distribution='F', df=(10, 227), null='alpha = 0')

f1, f2 = apt.step_down(
    portfolios, factors
)  # which part of spanning fails: means (F1) or the GMV portfolio (F2)

res = apt.fama_macbeth(portfolios, factors, weighting="gls")
res.names, res.risk_premia
res.std_errors("shanken"), res.std_errors("misspecification_robust"), res.rsquared

apt.bayes_alpha_test(portfolios, factors, sharpe_multiple=1.25).posterior_null

apt.hj_distance(1.0 + portfolios, factors).test  # gross returns, prices 1

apt.evaluate(portfolios, factors).show()  # every standard check in one report; .save("report.html")
```

Or from the terminal, on CSV files (Kenneth French's are in percent):

```bash
aptests report portfolios.csv factors.csv --percent --risk-free RF --total-returns -o report.html
```

## The classic test, on real data

[`examples/fama_french_25.py`](examples/fama_french_25.py) asks whether the Fama-French three-factor model prices the 25 size/book-to-market portfolios. It downloads the data from Kenneth French's data library when run; none of it is stored here. On the library's data for July 1963 to December 2023 (726 months):

```
GRS, CAPM: F =  4.343  p = 2.31e-11  df = (25, 700)
GRS, FF3 : F =  3.790  p = 2.57e-09  df = (25, 698)
Pesaran-Yamagata, FF3: J = 7.683  p = 7.78e-15

Fama-MacBeth risk premia, FF3 (monthly %); t-statistics by standard-error type
         risk_premia            fama_macbeth                 shanken                  robust misspecification_robust
const    1.231                    4.73                    4.64                    4.70                    4.38
Mkt-RF  -0.641                   -2.07                   -2.05                   -2.04                   -1.92
SMB      0.124                    1.08                    1.07                    1.08                    1.08
HML      0.329                    2.91                    2.91                    2.92                    2.92
cross-sectional R^2 = 0.63

Are the premia identified? (useless factors and reduced-rank betas)
beta test, Mkt-RF: F =    3174.2  p = 0.00e+00
beta test, SMB   : F =    3154.2  p = 0.00e+00
beta test, HML   : F =    1615.4  p = 0.00e+00
rank test, null [1, B] reduced rank: KP = 275.2  p = 1.24e-45  df = (22,)

HJ distance, FF3 linear SDF: 0.2941  (Jagannathan-Wang p = 6.81e-06)
```

These are the familiar results: GRS rejects both models, and the cross-section gives a large intercept and a negative market premium. Once the model is allowed to be wrong, the market premium is no longer significant at 5% (t = -1.92). French revises the data from time to time, so later downloads give slightly different numbers.

## Which standard errors?

`fama_macbeth` returns four covariance matrices for the same estimates:

- `fama_macbeth`: ignores that the betas are estimated. Too small.
- `shanken`: Shanken's (1992) errors-in-variables correction, assuming i.i.d. homoskedastic residuals and a correct model.
- `robust`: accounts for estimated betas (and an estimated GLS weight matrix) under heteroskedasticity and, with `lags`, autocorrelation, still assuming the model is correct.
- `misspecification_robust`: also valid when the model misprices the assets, which is the usual case in practice (Kan, Robotti and Shanken 2013). With GLS weights and real mispricing, the errors that assume a correct model can be far too small: in the jackknife check below they were 6% to 59% smaller.

## How it is checked

Fast versions of these checks run in `tests/` on every commit. The full-size simulations that produced the figures below are in `scripts/validation.py`.

- **Independent implementation.** The Fama-MacBeth, Shanken, GMM (Newey-West) and Kan-Robotti-Shanken standard errors of `fama_macbeth`, the standard error of its cross-sectional R-squared, `grs` and the robust `beta_test` equal the values from Julian Thimme's code for "A Skeptical Appraisal of Robust Asset Pricing Tests" (Python version) to about `1e-15`, as do `csrt` (both versions) and `grs(robust=True)` (`scripts/thimme_reference.py` regenerates them from a local copy of that code, which aptests does not include).

- **Automatic lags.** `lags="auto"` gives the same long-run variance as R's `sandwich::lrvar(x, type = "Newey-West", prewhite = FALSE)` to `1e-12`, and `lags="andrews"` the same as `lrvar(x, type = "Andrews", adjust = FALSE)` to `1e-11` (`scripts/sandwich_reference.R`).

- **R reference.** `grs` and `pesaran_yamagata` match the CRAN package spantest 1.1.3 to about `1e-12` on five datasets (`scripts/spantest_reference.R` regenerates the values; no spantest code is used).
- **Exact null distributions.** With i.i.d. normal residuals and `T = 20`, the p-values of `kan_zhou_f1`, `kan_zhou_f2`, `huberman_kandel` and `kempf_memmel` are uniform under the null (Kolmogorov-Smirnov), as exact F tests must be.
- **Identities.** `kan_zhou_f1` equals `grs`. `huberman_kandel` equals the product of the two step-down likelihood ratios. `kempf_memmel` equals the F test on the global minimum-variance weights from Kempf and Memmel's single regression.
- **Two-pass errors.** The point estimates equal linearmodels' `LinearFactorModel`. Its GMM standard errors equal `misspecification_robust` up to its `T / (T - K - 1)` degrees-of-freedom factor. The misspecification-robust variance matches the leave-one-out jackknife variance, and the gap closes at rate `1/T`: 2.0% at T=500, 0.5% at 2000 and 0.17% at 6000 for GLS.
- **Bayesian alpha test.** `bayes_alpha_test` reproduces Barillas and Shanken's CAPM-versus-FF3 example (Bayes factor 0.13, posterior 11.6%). For one asset its closed form matches numerical integration of the stated priors to `1e-6`.
- **Useless factors and identification.** For one asset, `beta_test` equals the squared OLS t-statistic and its robust version equals statsmodels' HC0 and HAC Wald statistics. The exact F test has uniform p-values under the null. `rank_test` with one factor equals the robust beta test, is unchanged by rescaling or combining factors and (with `intercept=True`) by which asset comes last, and in simulations rejects identified models and accepts useless and level factors. Its robust version over-rejects with many assets (about 10% to 17% at the 5% level with N = 25, T = 720). `premia_test` at zero, for one asset, equals the squared t-statistic of the mean, does not depend on which asset comes last, and in simulations keeps its size (5% to 7% at 5%) whether the factor's betas are strong, weak or zero.
- **Model comparison.** The standard error of the non-nested `rsquared_test` matches the leave-one-out jackknife (within 1% at T=500, 0.3% at 2000, OLS and GLS). In simulations the nested test rejects 4.5% to 5.8% of true nulls at the 5% level; the non-nested test 5.6% to 6.4% with GLS, but with OLS up to 11% when the R-squared are very imprecise (12 assets, T=600).

- **Sharpe-ratio and HJ comparisons.** The non-nested standard errors of `sharpe_model_test` and `hj_distance_test` match the jackknife within 0.5%; the nested Sharpe test equals statsmodels' HC0 and HAC Wald tests of the extra alpha to `1e-12`. Simulated sizes at T = 3000: 4.5% to 5.5% at the 5% level (conservative with small Sharpe ratios at T = 600).

- **Robust spanning.** For one test asset, `huberman_kandel(robust=True)` equals statsmodels' HC0 and HAC Wald tests of the two spanning restrictions to `1e-12`; its size was 5.4% with heteroskedastic errors (N = 4, T = 600).

- **HJ distance.** The distance matches direct numerical minimisation. The Imhof p-values match the exact chi-square and simulated weighted sums. The misspecification-robust standard errors of the SDF coefficients match the jackknife within 0.3% at `T = 2000`. The Jagannathan-Wang test's size is 5.2% at the 5% level at `T = 3000`; it over-rejects slightly in small samples, as reported in the literature.
- **GMM SDF.** `sdf_gmm` equals Thimme's code (methods 6.01 to 6.04) with one factor to about `1e-12`, except where that code has a transposition in one sandwich and an element-wise matrix square root (see the validation page). Its covariances equal the textbook GMM formulas and the numerically differentiated influence functions.
- **Bootstrap.** In simulations with N = 25 and T = 720, the wild-bootstrap p-values of the robust beta test and the rank test rejected a true null 3.5% to 4.3% of the time at the 5% level, against 10% to 17% for the chi-square p-values, with the same power against identified models. The block bootstrap of the HJ test rejected 3.6% of the time at T = 300 (asymptotic: 5.6%).
- **Sharpe ratios.** With `lags=0`, `sharpe_test` equals R's PeerPerformance 2.4.1 `sharpeTesting(x, y, control = list(hac = FALSE, ttype = 1))` up to its `T - 1` divisor (to `1e-12`). The standard error of `sharpe_ratio` matches the textbook `sqrt((1 + SR^2/2) / T)` for normal returns, the 95% interval covers the true ratio 92% to 98% of the time for t(5) returns, and `sharpe_test` keeps its size for correlated fat-tailed series with equal ratios.
- **Multiple testing.** `adjust_pvalues` matches statsmodels' `multipletests` (Bonferroni, Holm, `fdr_bh`, `fdr_by`) to `1e-12`.

### Differences from spantest

spantest's `span_f1` does not equal its own `span_grs`, although the two statistics are algebraically identical. Its `span_f2` and `span_hk` differ from the exact Wilks-lambda forms here by 0.003% to 2%. Its `span_km` fails to reject on data where adding the test assets cuts the minimum-variance portfolio's variance by 75%. aptests follows Kan and Zhou (2012) and Kempf and Memmel (2006), and the exact-size simulations above check those forms.

## Citing

If you use aptests in research, please cite it: DOI [10.5281/zenodo.24988722](https://doi.org/10.5281/zenodo.24988722) (all versions; each release also has its own DOI on Zenodo). GitHub's "Cite this repository" button gives the full reference from [`CITATION.cff`](CITATION.cff).

## References

- Gibbons, Ross and Shanken (1989), A test of the efficiency of a given portfolio, *Econometrica*.
- Huberman and Kandel (1987), Mean-variance spanning, *Journal of Finance*.
- Kan and Zhou (2012), Tests of mean-variance spanning, *Annals of Economics and Finance*.
- Kempf and Memmel (2006), Estimating the global minimum variance portfolio, *Schmalenbach Business Review*.
- Pesaran and Yamagata (2024), Testing for alpha in linear factor pricing models with a large number of securities, *Journal of Financial Econometrics*.
- Fama and French (2015), A five-factor asset pricing model, *Journal of Financial Economics*.
- Fama and MacBeth (1973), Risk, return, and equilibrium: empirical tests, *Journal of Political Economy*.
- Shanken (1992), On the estimation of beta-pricing models, *Review of Financial Studies*.
- Giglio and Xiu (2021), Asset pricing with omitted factors, *Journal of Political Economy*.
- Giglio, Xiu and Zhang (2025), Test assets and weak factors, *Journal of Finance*.
- Lewellen, Nagel and Shanken (2010), A skeptical appraisal of asset pricing tests, *Journal of Financial Economics*.
- Kan, Robotti and Shanken (2013), Pricing model performance and the two-pass cross-sectional regression methodology, *Journal of Finance*.
- Burnside (2016), Identification and inference in linear stochastic discount factor models with excess returns, *Journal of Financial Econometrics*.
- Ruben (1962), Probability content of regions under spherical normal distributions, IV: the distribution of homogeneous and non-homogeneous quadratic functions of normal variables, *Annals of Mathematical Statistics*.
- Cochrane (2005), *Asset Pricing*, revised edition, Princeton University Press.
- Burnside (2011), The cross section of foreign currency risk premia and consumption growth risk: comment, *American Economic Review*.
- Hansen and Jagannathan (1997), Assessing specification errors in stochastic discount factor models, *Journal of Finance*.
- Jagannathan and Wang (1996), The conditional CAPM and the cross-section of expected returns, *Journal of Finance*.
- Barillas and Shanken (2018), Comparing asset pricing models, *Journal of Finance*.
- Chib, Zeng and Zhao (2020), On comparing asset pricing models, *Journal of Finance*.
- Kan and Zhang (1999), Two-pass tests of asset pricing models with useless factors, *Journal of Finance*.
- Kleibergen and Paap (2006), Generalized reduced rank tests using the singular value decomposition, *Journal of Econometrics*.
- Cragg and Donald (1997), Inferring the rank of a matrix, *Journal of Econometrics*.
- Gospodinov, Kan and Robotti (2014), Misspecification-robust inference in linear asset-pricing models with irrelevant risk factors, *Review of Financial Studies*.
- Gospodinov, Kan and Robotti (2017), Spurious inference in reduced-rank asset-pricing models, *Econometrica*.
- Anderson and Rubin (1949), Estimation of the parameters of a single equation in a complete system of stochastic equations, *Annals of Mathematical Statistics*.
- Kleibergen (2009), Tests of risk premia in linear factor models, *Journal of Econometrics*.
- Kleibergen and Zhan (2020), Robust inference for consumption-based asset pricing, *Journal of Finance*.
- Kleibergen, Kong and Zhan (2023), Identification robust testing of risk premia in finite samples, *Journal of Financial Econometrics*.
- Hall and Horowitz (1996), Bootstrap critical values for tests based on generalized-method-of-moments estimators, *Econometrica*.
- Lo (2002), The statistics of Sharpe ratios, *Financial Analysts Journal*.
- Jobson and Korkie (1981), Performance hypothesis testing with the Sharpe and Treynor measures, *Journal of Finance*.
- Memmel (2003), Performance hypothesis testing with the Sharpe ratio, *Finance Letters*.
- Ledoit and Wolf (2008), Robust performance hypothesis testing with the Sharpe ratio, *Journal of Empirical Finance*.
- Holm (1979), A simple sequentially rejective multiple test procedure, *Scandinavian Journal of Statistics*.
- Benjamini and Hochberg (1995), Controlling the false discovery rate: a practical and powerful approach to multiple testing, *Journal of the Royal Statistical Society B*.
- Benjamini and Yekutieli (2001), The control of the false discovery rate in multiple testing under dependency, *Annals of Statistics*.
- Harvey and Liu (2021), Lucky factors, *Journal of Financial Economics*.
- Feng, Giglio and Xiu (2020), Taming the factor zoo: a test of new factors, *Journal of Finance*.
- Belloni, Chernozhukov and Hansen (2014), Inference on treatment effects after selection among high-dimensional controls, *Review of Economic Studies*.
- Efron, Hastie, Johnstone and Tibshirani (2004), Least angle regression, *Annals of Statistics*.
- White (2000), A reality check for data snooping, *Econometrica*.
- Harvey, Liu and Zhu (2016), ... and the cross-section of expected returns, *Review of Financial Studies*.
- Imhof (1961), Computing the distribution of quadratic forms in normal variables, *Biometrika*.

## Status

Stable: from 1.0 the public API follows semantic versioning (see [Stability](https://custombooch-oss.github.io/aptests/stability/)). Planned next: diagnostic plots and the Burnside bootstrap. The posterior probabilities across many non-nested models in Section 3 of Barillas and Shanken (2018) are deliberately left out: Chib, Zeng and Zhao (2020) show that under these priors they are not well defined.

MIT licensed.
