# How it is validated

Every method is checked against something outside aptests itself: another implementation, a closed form, a published result or a simulation where the truth is known. Fast versions of these checks run in `tests/` on every commit. A planted-mistake check backs these tests: changing one operator, comparison or constant at a time (3,023 changes) in the statistical modules, every change that moved a result on fresh random calls is caught by a test, apart from ties. The full-size simulations are in [`scripts/validation.py`](https://github.com/CustomBooch-oss/aptests/blob/main/scripts/validation.py), under the function names given below, with fixed seeds.

Three kinds of tests guard every function, beside the checks listed by function below:

- **Written twice.** `tests/independent.py` holds second versions of some thirty methods, written from the papers' formulas without reading aptests' code, many by another route (the delta method on sample moments with numerical derivatives). They agree with aptests to between five and nine digits on panels with normal, heteroskedastic, autocorrelated and fat-tailed errors.
- **Random calls.** `tests/test_random_calls.py` calls every function that takes returns with random data and options: a few times on each commit, 1,000 times each week. Each call must give a finite result that is the same to the last digit for arrays and data frames and on a second call, or a clear refusal.
- **30-digit arithmetic.** `tests/test_high_precision.py` compares the results where rounding matters most with mpmath: p-values down to 1e-99, conditional and fixed-b p-values, and nearly collinear data.

The chapters follow the kinds of methods. Each gives the checks against outside references first and then the simulations: the design, the null hypothesis, the number of samples and the rejection rates. "Size" is the rejection rate of a true null and should be near 5% at the 5% level; "power" is the rejection rate of a false one. With 10,000 samples the Monte Carlo standard error of a 5% rate is 0.2 points, and of any rate at most 0.5 points.

What the simulations say about use:

- The exact F tests (`grs`, `beta_test`, the spanning tests) keep their size in every sample size tried. The F of `csrt` is an approximation: it rejects too rarely when T is close to N (1.2% with T = 27, N = 25) and a little too often with several factors in short samples (6.0% with T = 60, N = 25 and three factors; `csrt_short_samples`).
- The robust, large-sample versions over-reject when N is not small relative to T, some of them badly. Use them with long samples, or with the bootstrap where it is offered.
- The other methods that need care are named in each chapter.

## Strength of the evidence, function by function

The checks differ in strength. Each function is placed by the strongest kind of evidence that covers the method as a whole, not one special case of it:

- **A**: equals an independent implementation that was run (an R or Python package, or the authors' or another researcher's code), and is checked in simulations where the truth is known.
- **B**: reproduces published results, or equals the authors' code transcribed line by line but not run, and is checked in simulations.
- **C**: equals closed forms, identities, numerical derivatives or the jackknife, and is checked in simulations; there is no outside implementation to compare with.
- **D**: simulations only, or less.

A grade describes the evidence, not the method: a C function is not known to be wrong, and an A function can still be the wrong test for the data (the chapters below give the sizes). No function is at D.

| Function | Grade | Strongest evidence |
|---|---|---|
| `grs` | A | spantest (R) and Thimme's code; exact size |
| `kan_zhou_f1` | A | equals `grs` |
| `pesaran_yamagata` | A | spantest (R) |
| `alphas` | A | statsmodels OLS and HAC |
| `pesaran_cd` | A | plm (R) |
| `adjust_pvalues` | A | statsmodels |
| `sharpe_test` | A | PeerPerformance (R), without lags |
| `fama_macbeth` | A | Thimme's code and linearmodels; `unbalanced=True` linearmodels; `bootstrap` C |
| `csrt` | A | Thimme's code |
| `beta_test` | A | Thimme's code and statsmodels |
| `rsquared_value_test` | A | Thimme's code (statistics and weights) |
| `premia_test` | A | Thimme's code for the five Kleibergen methods; `"ar"`, `"clr"` and `factor_means="estimated"` C |
| `sdf_gmm` | A | Thimme's code with one factor; GMM formulas and numerical derivatives |
| `giglio_xiu` | A | Thimme's code |
| `sharpe_model_test` | A / C | nested: statsmodels; non-nested: jackknife |
| `bayes_alpha_test` | B | Barillas and Shanken's published example; numerical integration |
| `bryzgalova_huang_julliard` | A | the authors' R code (BayesianFactorZoo), run; new in 2.0 |
| `supervised_pca` | B | authors' MATLAB, transcribed; the paper's simulation |
| `fan_liao_yao` | B | the paper's formulas and simulation design; authors' code read |
| `four_split` | B | the paper's formulas and calibrated design |
| `residual_factor_check` | B | Kleibergen and Zhan's published simulation and data figures |
| `hj_factor_selection` | B | Gospodinov, Kan and Robotti's Table 4 design |
| `huberman_kandel` | C | identity with the step-down tests; exact size; robust version equals statsmodels for one asset |
| `kan_zhou_f2`, `step_down`, `kempf_memmel` | C | identities; exact size |
| `characteristic_premia` | A | linearmodels' `FamaMacBeth`; new in 2.0 |
| `romano_wolf` | C | a version with a regression per resample; family-wise size; new in 2.0 |
| `deflated_sharpe` | B | the paper's example (0.1132 and 0.9004); new in 2.0 |
| `monotonicity_test` | B | the published p-values for size and book-to-market portfolios, from an independent version it equals; size; new in 2.0 |
| `grs_power` | C | rejection rates in samples with the same noncentrality; new in 2.0 |
| `sharpe_ratio` | C | closed form; coverage |
| `rank_test` | C | equals the robust `beta_test` with one factor; invariances; bootstrap size |
| `premia_interval`, `premia_confidence_set` | C | exact ends of the GRS-FAR set; every point checked against `premia_test` |
| `traded_premia_test` | C | numerical influence functions |
| `rsquared_test` | C | independent delta-method calculation; jackknife |
| `hj_distance`, `hj_distance_test` | C | numerical minimisation; jackknife; Imhof against exact and simulated values |
| `weighted_chi2_sf` | C | exact for equal weights; Ruben's series against Imhof's integral |
| `leave_out` | C | equals `fama_macbeth` without the assets |
| `omitted_factor_check` | C | the portfolios by hand |
| `harvey_liu` (new in 1.5) | C | each asset's own regression; the null exactly; no code from the authors |
| `feng_giglio_xiu` (new in 1.5) | C | LASSO path equals scikit-learn's; Theorem 2's standard error by hand; the paper's simulation design |
| `advise` (new in 2.0) | C | each rule by unit tests; how often each diagnostic fires, in simulations |
| `model_confidence_set` (new in 2.0) | A | arch's `MCS` (circular bootstrap), run: equal p-values given the same draws; simulations |
| `out_of_sample` (new in 2.0) | C | each measure by hand, period by period; simulations |
| `kozak_nagel_santosh` (new in 2.0) | C | the gradients of the paper's objectives; the sparse estimator equals scikit-learn's elastic net; cross-validation by hand; simulations of the paper's prior |

`evaluate`, `compare_models` and `tests_frame` run and tabulate the functions above. `read_returns`, `align`, `characteristic_portfolios`, `sort_portfolios` and `check_data` handle data and are covered by unit tests (`characteristic_portfolios` against the weights of Kozak, Nagel and Santosh 2020, eqs. 31-32, computed stock by stock). `fixed_b=True` p-values come from a simulated limit, checked against more draws and in simulations (C).

## Classical tests

- **R reference.** `grs` and `pesaran_yamagata` match the CRAN package spantest 1.1.3 on five datasets (`pesaran_yamagata` on four, as it needs two assets), the statistics to about `1e-12` and the p-values to `1e-8` (`scripts/spantest_reference.R` regenerates the values; no spantest code is used).
- **Time-series alphas.** `alphas`, its OLS and Newey-West standard errors and the R-squared equal statsmodels' OLS (nonrobust and HAC) asset by asset to `1e-12`. The Fama-French (2015) statistics follow their definitions, and in simulations the unexplained share is near 0 for a model that prices the assets and near 1 for an irrelevant factor. On Fama and French's own sample the statistics are close to their Table 5, with the gap of the same size as the gap in GRS that comes from revisions of French's data (see the [alpha tests guide](guide/alpha-tests.md#each-assets-alpha-alphas)).
- **Exact null distributions.** With i.i.d. normal residuals and `T = 20`, the p-values of `kan_zhou_f1`, `kan_zhou_f2`, `huberman_kandel` and `kempf_memmel` are uniform under the null (Kolmogorov-Smirnov, 20,000 samples), as exact F tests must be. At 5% they reject 4.8%, 5.4%, 5.0% and 5.3% of the time (standard error 0.2 points).
- **Identities.** `kan_zhou_f1` equals `grs`. `huberman_kandel` equals the product of the two step-down likelihood ratios. `kempf_memmel` equals the F test on the global minimum-variance weights from Kempf and Memmel's single regression.
- **Bayesian alpha test.** `bayes_alpha_test` reproduces Barillas and Shanken's CAPM-versus-FF3 example (Bayes factor 0.13, posterior 11.6%). For one asset its closed form matches numerical integration of the stated priors to `1e-6`.
- **Bayesian factor selection.** `bryzgalova_huang_julliard` was compared with the authors' own R code, `continuous_ss_sdf` of BayesianFactorZoo 0.0.0.3 (run in R; the package is archived on CRAN), on a panel of three factors that price 25 assets and three useless ones, T = 600, with OLS and GLS weighting and `psi` 1 and 5, 20,000 draws each. With `rng` 3, 4 and 5 the posterior probabilities differed by at most 0.056 and the prices of risk by at most 0.0015, within the spread of this chain across seeds (0.06 and 0.003). The authors' code caps the inclusion odds at 1000 and draws \(\sigma^2\) with the previous draw's \(\gamma\); aptests follows the paper (their Proposition 3) on both, which moves the results by less than the Monte Carlo error. `tests/test_authors_reference.py` holds the R output.

    In simulations (`bhj_selection_rates`, 10,000 samples of a 2,000-draw chain each), two factors with Sharpe ratio 0.3 per period price 25 assets and three more are useless:

    | T | `psi` | mean probability, true factors | mean probability, useless | true above 1/2 | useless above 1/2 | useless 95% interval excludes 0 |
    |---|---|---|---|---|---|---|
    | 240 | 20 | 0.637 | 0.503 | 76.9% | 51.8% | 0.0% |
    | 600 | 20 | 0.880 | 0.501 | 98.9% | 50.6% | 0.0% |
    | 1200 | 20 | 0.970 | 0.500 | 100% | 49.8% | 0.0% |
    | 600 | 1 | 0.619 | 0.500 | 86.4% | 50.2% | 0.0% |

    A useless factor keeps its prior probability of 1/2, and its price of risk is shrunk to zero: its interval never excluded zero. Read the probabilities against the prior, not against 1/2.
- **Shrinkage SDF.** `kozak_nagel_santosh` was checked against the paper's formulas: its L2 coefficients zero the gradients of both penalised objectives (eqs. 26 and 27) to `1e-10`, its sparse coefficients equal scikit-learn's `ElasticNet` at the same L1 and L2 penalties to `1e-8`, and its cross-validated R-squared equals a by-hand loop over the blocks (eq. 30). No code from the authors was run (theirs is MATLAB). In simulations (`kns_shrinkage_rates`, 10,000 samples), 25 portfolios with decaying principal-component variances have SDF coefficients drawn from the paper's prior with root expected maximum squared Sharpe ratio \(\kappa\) per period. The out-of-sample R-squared of the means, scored on the population moments, was:

    | T | true \(\kappa\) | \(\kappa\) by 3-fold cross-validation | true \(\kappa\) given | no shrinkage | median chosen / true \(\kappa\) |
    |---|---|---|---|---|---|
    | 240 | 0.3 | 0.520 | 0.580 | 0.057 | 0.56 |
    | 600 | 0.3 | 0.725 | 0.793 | 0.694 | 0.61 |
    | 600 | 0.1 | 0.082 | 0.126 | -1.607 | 0.50 |

    Shrinkage helps most when the sample is short or the Sharpe ratios small; at T = 600 and \(\kappa = 0.3\) the gain over no shrinkage is 0.031 (standard error 0.004). Cross-validation on three consecutive blocks chooses about half the true \(\kappa\), so it shrinks somewhat more than the prior would, at a cost of 0.04 to 0.07 in R-squared.
- **Model confidence set.** `model_confidence_set` gives the same p-values as `MCS` of the arch package (9.0.0, `bootstrap="circular"`) to `1e-12` given the same seed, for both statistics and block lengths 1, 4 and 10 (arch draws its blocks the same way; `tests/test_authors_reference.py` holds arch's output). In simulations (`mcs_rates`, 10,000 samples, 999 draws each, T = 250, automatic blocks), five models' losses share a common shock; three are equally good. With independent losses the 90% set left out one of the three 7.6% (`range`) and 6.5% (`max`) of the time, below the 10% the theory allows. With losses of autocorrelation 0.4 it left them out 10% to 15%, and arch's MCS did the same (15% to 25% in a check of 1,000 samples with its own bootstraps): the procedure, not the code. A model worse by 0.1 (losses of standard deviation about 0.5) was dropped in 99.9% of samples.
- **Out-of-sample evaluation.** `out_of_sample` equals a period-by-period loop of regressions, means and tangency weights to `1e-10`, for rolling and expanding windows. In simulations (`mcs_rates`, 10,000 samples), ten assets are priced by two traded factors, T = 480 with a rolling window of 240. The true model's out-of-sample Sharpe ratio was 0.162 against 0.110 for the CAPM; its predictive R-squared was 0.023 (the CAPM 0.020; mean returns are small against monthly noise). The true model was in the 90% model confidence set in 96.8% of samples; the CAPM was dropped in only 4.2%, so out of sample the set separates such models only over long samples.
- **Advice.** `advise` rests on 5% tests: residual and factor autocorrelation (Bonferroni over all of them), the bootstrap `beta_test` for each factor and the robust `pesaran_cd`. In simulations (`advise_rates`, 10,000 samples, two traded factors and 12 assets, T = 240), on clean data the autocorrelation check fired 5.0% of the time and the missing-factor check 5.5%, and no real factor was taken for useless. AR(1) residuals of 0.3 and a missing factor were found in every sample and a useless third factor in 94.7%. With the autocorrelated residuals the missing-factor check fired 7.7% of the time. At N = 25, T = 120 and AR(1) 0.5 the bootstrap `beta_test` still finds betas for a useless factor 23% of the time (600 samples). With autocorrelated data `advise` leaves out tests that then reject far too often, and takes the bootstrap p-values of others. Rejection rates of a true null at 5%, with one traded factor that prices the assets exactly, a useless factor, and AR(1) factors and errors (`autocorrelated_sizes`, 10,000 samples):

    | Test | N = 25, T = 400, AR 0.5 | N = 25, T = 240, AR 0.5 | N = 12, T = 240, AR 0.5 | N = 25, T = 400, AR 0.2 |
    |---|---|---|---|---|
    | recommended: `rsquared_value_test`, `lags="llsw"` (factors not traded) | 4.4% | 4.5% | 6.9% | 3.2% |
    | recommended: `beta_test`, bootstrap | 8.7% | 12.6% | 7.9% | 5.9% |
    | recommended: `rank_test`, bootstrap | 7.8% | 10.8% | 7.6% | 5.8% |
    | recommended, with a warning: robust `grs`, `lags="llsw"`, fixed-b | 26.5% | 46.9% | 15.7% | 10.1% |
    | left out: `pesaran_yamagata` | 98.6% | 98.2% | 86.8% | 49.0% |
    | left out: `csrt`, robust | 74.7% | 91.4% | 38.4% | 41.8% |
    | left out: `premia_interval` (`premia_test`, `"ar"`) | 77.9% | 92.4% | 43.5% | 45.7% |
    | not used: `beta_test`, robust chi-square | 75.9% | 90.4% | 46.6% | 52.3% |
    | not used: `rank_test`, chi-square | 70.2% | 86.2% | 37.9% | 46.7% |
- **Sharpe ratios.** With `lags=0`, `sharpe_test` equals R's PeerPerformance 2.4.1 `sharpeTesting(x, y, control = list(hac = FALSE, ttype = 1))` up to its `T - 1` divisor (to `1e-12`). The standard error of `sharpe_ratio` matches the textbook `sqrt((1 + SR^2/2) / T)` for normal returns, the 95% interval covers the true ratio 92% to 98% of the time for t(5) returns, and `sharpe_test` keeps its size for correlated fat-tailed series with equal ratios.
- **Multiple testing.** `adjust_pvalues` matches statsmodels' `multipletests` (Bonferroni, Holm, `fdr_bh`, `fdr_by`) to `1e-12`.

### Simulation: size and power of the alpha tests

Design: three traded factors (means 0.6%, 0.2% and 0.3% a month, standard deviations 4.5%, 3% and 3%), normal errors with standard deviation 2% and correlation 0.2 between all assets, betas drawn once. Null: the factors price the assets. Alternative: alphas with standard deviation 0.2% a month. 10,000 samples, rejection rates at 5% (`alpha_and_beta_rates`):

| Test | T = 120, N = 10: size | power | T = 120, N = 25: size | power | T = 600, N = 25: size | power |
|---|---|---|---|---|---|---|
| `grs` | 4.8% | 64% | 4.8% | 70% | 5.0% | 100% |
| `grs(robust=True)` | 12.0% | 78% | 35.1% | 96% | 8.3% | 100% |
| `pesaran_yamagata` | 7.1% | 57% | 7.9% | 59% | 6.4% | 100% |

The power of a test that over-rejects is not comparable with that of one that does not.

### Simulation: size and power of `pesaran_cd`

`pesaran_cd` equals the CD statistic of `pcdtest` in the R package plm (2.6.7) to `1e-12` on four panels (`scripts/plm_reference.R`). In simulations the assets load on K factors. Size: independent residuals. Power: a missing factor, as volatile as the residuals, with loadings between 0 and 0.4, or with loadings that average zero, between about -0.4 and 0.4. 10,000 samples, rejection rates at 5% (`pesaran_cd_rates`):

| T | N | K | size | missing factor, positive loadings | missing factor, loadings average zero |
|---|---|---|---|---|---|
| 60 | 25 | 1 | 5.1% | 93.0% | 4.4% |
| 60 | 25 | 5 | 6.2% | 92.5% | 5.3% |
| 240 | 25 | 3 | 4.6% | 99.9% | 6.6% |
| 120 | 200 | 3 | 5.3% | 100.0% | 5.8% |
| 600 | 25 | 3 | 5.0% | 100.0% | 12.1% |

The test adds correlations with their signs, so it has almost no power against a factor on which the loadings average zero, as Pesaran (2021) states.

## Two-pass regressions and covariances

- **Independent implementation.** The Fama-MacBeth, Shanken, GMM (Newey-West) and Kan-Robotti-Shanken standard errors of `fama_macbeth`, the standard error of its cross-sectional R-squared, `grs` and the robust `beta_test` equal the values from Julian Thimme's code for "A Skeptical Appraisal of Robust Asset Pricing Tests" (Python version) to about `1e-15`, as do `csrt` (both versions), `grs(robust=True)` and, to about `1e-11` with one and two factors, the Kleibergen statistics of `premia_test` (`grs_far`, `gls_lm`, `jgls`, `fm_lm`, `jfm`) and their p-values; the one exception is the JGLS p-value, where that code uses one denominator degree of freedom fewer than Theorem 4 of Kleibergen, Kong and Zhan (2023), which aptests follows (T - m with m test assets after differencing, the same number the statistic is scaled by; the p-values differ in the fourth digit) (`scripts/thimme_reference.py` regenerates them from a local copy of that code, which aptests does not include). `grs_far` and `gls_lm` also equal, to `1e-9` with one to three factors, the formulas in the MATLAB code that Kleibergen and Zhan published ("Double Robust Inference for Continuous Updating GMM", [10.5281/zenodo.14025673](https://doi.org/10.5281/zenodo.14025673)), after the change of scale described in tests/test_authors_reference.py; those formulas were transcribed to Python line by line, not run in MATLAB.
- **Two-pass errors.** The point estimates equal linearmodels' `LinearFactorModel`. Its GMM standard errors equal `misspecification_robust` up to its `T / (T - K - 1)` degrees-of-freedom factor. The misspecification-robust variance matches the leave-one-out jackknife variance, and the gap closes at rate `1/T`: 2.0% at T=500, 0.5% at 2000 and 0.17% at 6000 for GLS.
- **Equal betas, R-squared and Wald tests.** `beta_test(null="equal")` equals Thimme's equal-beta Wald tests (methods 1.04 and 1.05, i.i.d. and Newey-West) to about `1e-14`, after rescaling the exact F; its p-values are uniform under the null with T = 30. `rsquared_value_test` equals the statistics and weights of his Kan-Robotti-Shanken R-squared tests (methods 5.11 and 5.12) to about `1e-13`. His own p-value routine fails on those inputs, so the p-values are compared with `weighted_chi2_sf` applied to his weights. In 10,000 simulations `rsquared_value_test` rejects a true null 4.3% to 5.0% of the time at 5% (`rsquared_value_size`). `TwoPassResult.wald_test("robust")` equals his Wald test of zero premia (method 5.16) to `1e-14`. `weighted_chi2_sf` is exact for equal weights and uses Ruben's (1962) series in the lower tail, where Imhof's integral converges slowly; the two agree to about `1e-11` where both apply.
- **Traded-factor premia.** The statistic of `traded_premia_test` equals the one built from the numerically differentiated influence functions of \(\hat\gamma_k - \bar f_k\) to `1e-4`, for OLS and GLS with and without an intercept, and in simulations with two traded factors and ten assets the test rejected a true null 5.3% (OLS) and 6.1% (GLS) of the time at T = 120, and 5.1% and 5.2% at T = 600 (`traded_premia_sizes`).
- **Bootstrap premia.** `fama_macbeth(bootstrap=...)` re-estimates on resampled periods, as Burnside (2011) and Thimme's methods 2.10 and 3.10 do; the draws are reproducible from `rng`, their standard errors are on average 0.99 and 1.00 times the misspecification-robust ones at T = 120 and 600 (`traded_premia_sizes`), and the 95% percentile intervals covered the true premium 95.6% of the time at T = 120 and 94.5% at T = 600 (`bootstrap_coverage`, 10,000 samples). Thimme's draws come from his own random-number scheme, so they are not compared one by one.

### Simulation: size and power of the cross-sectional regression test

The design, null and alternative of the alpha tests above, 10,000 samples, rejection rates at 5% (`alpha_and_beta_rates`):

| Test | T = 120, N = 10: size | power | T = 120, N = 25: size | power | T = 600, N = 25: size | power |
|---|---|---|---|---|---|---|
| `csrt` | 4.9% | 50% | 5.7% | 75% | 4.8% | 100% |
| `csrt(robust=True)` | 7.7% | 59% | 24.8% | 94% | 7.2% | 100% |

## Autocorrelation and unbalanced panels

- **Lags.** `lags="auto"` equals R's `sandwich::lrvar(x, type = "Newey-West", prewhite = FALSE, adjust = FALSE)` and `lags="andrews"` equals `lrvar(x, type = "Andrews", adjust = FALSE)` (sandwich 3.1.3) to `1e-11`, with each column of `x` first divided by its root mean square so that units do not matter, in 15 cases each: five panels of 1 to 25 series, as they are, with autocorrelation 0.6 added, and one series at a time (`scripts/sandwich_reference.R`).
- **Unbalanced Fama-MacBeth.** With missing returns, the premia and the covariance of `fama_macbeth(unbalanced=True)` equal those of linearmodels' `FamaMacBeth` given the same betas to `1e-9`, with and without an intercept and with 0 and 3 Newey-West lags, and the same periods are left out. Each beta equals the regression on the asset's own periods. Without missing returns the results equal the ordinary ones.
- **Leave-out.** Every regression in `leave_out` equals `fama_macbeth` on the data without those assets.

### Simulation: t-tests of alphas with autocorrelated residuals

One traded factor (autocorrelation 0.3) prices the assets exactly, and the residuals are AR(1), independent across assets. 10,000 samples, rejection rates at 5% (`lag_choice_size`): the t-tests of `alphas`, averaged over the assets, and the joint test `grs(robust=True)`.

| AR(1) | T | N | alphas: `0` | `4` | `"auto"` | `"andrews"` | GRS: `0` | `4` | `"auto"` | `"andrews"` |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 120 | 10 | 5.3% | 6.4% | 6.8% | 6.1% | 10.1% | 27.1% | 31.5% | 23.6% |
| 0.5 | 120 | 10 | 26.4% | 11.3% | 11.7% | 7.3% | 86.3% | 59.6% | 63.7% | 48.9% |
| 0.5 | 600 | 10 | 25.8% | 9.6% | 7.5% | 5.5% | 81.6% | 26.7% | 22.4% | 11.7% |
| 0.5 | 600 | 25 | 25.9% | 9.7% | 7.6% | 5.6% | 98.6% | 61.0% | 65.9% | 35.8% |
| 0.8 | 600 | 10 | 51.3% | 22.2% | 10.8% | 6.7% | 99.7% | 77.2% | 46.4% | 27.1% |

With strong autocorrelation only `"andrews"` comes near 5% for a single alpha. The joint robust test over-rejects with every choice, as in the other chapters: it needs many more periods than assets.

### Simulation: fixed-b p-values

Five assets, one traded factor, T = 240, 10,000 samples, rejection rates at 5% of the alpha t-tests (average over the assets) and of `grs(robust=True)`, with the usual p-values and with `fixed_b=True` (`fixed_b_rates`):

| `lags` | 0 | 4 | 12 | 24 | 60 | 120 | `"auto"` | `"llsw"` (19) | GRS 4 | GRS 24 |
|---|---|---|---|---|---|---|---|---|---|---|
| independent, usual | 5.1% | 5.6% | 6.5% | 8.1% | 13.1% | 21.0% | 5.7% | 7.4% | 8.2% | 26.1% |
| independent, fixed-b | 5.0% | 5.0% | 4.9% | 4.9% | 4.8% | 4.8% | 5.0% | 4.9% | 5.0% | 5.1% |
| AR(1) 0.5, usual | 26.0% | 10.1% | 8.4% | 9.4% | 14.0% | 21.9% | 9.2% | 8.8% | 22.3% | 32.1% |
| AR(1) 0.5, fixed-b | 25.8% | 9.3% | 6.4% | 5.7% | 5.4% | 5.3% | 7.9% | 5.9% | 16.1% | 8.3% |
| power (alphas 0.3%), usual | 58.7% | 38.0% | 33.6% | 34.5% | 40.6% | 49.8% | 35.7% | 33.8% | 83.2% | 85.0% |
| power (alphas 0.3%), fixed-b | 58.3% | 36.2% | 29.0% | 26.3% | 22.8% | 20.8% | 32.9% | 27.1% | 77.6% | 52.2% |

In the AR(1) design the factor has autocorrelation 0.3. Fixed-b corrects for many lags, not for too few. The fixed-b distribution is drawn once per number of restrictions and bandwidth, 10,000 draws (fewer above 50 restrictions, down to 1,000) from the eigenvalues of the Bartlett matrix: of the T x T matrix up to 1,000 periods; beyond that of a grid of 1,000 points, or with a bandwidth of at most 2% of T from the kernel's Fourier transform at all T periods. Without lags the p-values are exact (Hotelling's F test). Against 1,500 to 6,000 draws from every eigenvalue of the T x T matrix, the p-value at the 5% critical value was 0.047 to 0.057 for 25 to 100 restrictions, T = 1,500 and 3,000 and 3 to 150 lags (Monte Carlo standard error 0.001 to 0.002).

### Simulation: unbalanced Fama-MacBeth

Returns on one traded factor with betas between 0.2 and 1.8. Half of the assets start in the middle of the sample and 5% of the returns are missing at random. 10,000 samples (`unbalanced_premia`): how often the true premium is rejected at 5%, and the root mean squared error of the premium in percent a month, beside the regression on the assets with full histories alone (without their random gaps).

| T | N | size | bias | RMSE | full histories only: size | RMSE |
|---|---|---|---|---|---|---|
| 120 | 25 | 4.7% | -0.02% | 0.45% | 4.8% | 0.46% |
| 240 | 25 | 4.5% | -0.01% | 0.32% | 4.8% | 0.33% |
| 600 | 25 | 5.0% | 0.00% | 0.20% | 5.0% | 0.21% |
| 240 | 100 | 4.2% | -0.01% | 0.29% | 4.3% | 0.29% |

## Weak identification

- **Useless factors and identification.** For one asset, `beta_test` equals the squared OLS t-statistic and its robust version equals statsmodels' HC0 and HAC Wald statistics. The exact F test has uniform p-values under the null. `rank_test` with one factor equals the robust beta test, is unchanged by rescaling or combining factors and (with `intercept=True`) by which asset comes last, and in simulations rejects identified models and accepts useless and level factors. Its robust version over-rejects with many assets (12% at the 5% level with N = 25, T = 720). `premia_test` at zero, for one asset, equals the squared t-statistic of the mean, does not depend on which asset comes last, and in simulations keeps its size (5% to 7% at 5%) whether the factor's betas are strong, weak or zero. Its Kleibergen variants add up as they must (GLS-LM + JGLS = FM-LM + JFM = FAR), the invariant ones (GRS-FAR, GLS-LM, JGLS, CLR) do not depend on which asset comes last, and the exact F versions keep their size (3.5% to 6.5% at 5%) with T = 40 and N = 20, where the chi-square versions over-reject. CLR has no outside implementation. Its conditional p-value, computed by numerical integration, equals a Monte Carlo simulation of Kleibergen's (2009) limiting distribution given the rank statistic (400,000 draws, p-values from 0.003 to 0.90, within Monte Carlo error); it also equals the chi-square limits at the two ends (no identification, and strong identification), and in simulations it rejects a true premium 6% to 7% of the time at 5% with N = 10, T = 240, about as often as the other chi-square tests.
- **Bootstrap.** In simulations with N = 25 (`many_assets_sizes`, 10,000 samples, 199 draws), the wild-bootstrap p-values of the robust beta test and the rank test rejected a true null 4.5% and 4.4% of the time at the 5% level at T = 720, and 5.6% at T = 120, against 12% and 67% to 71% for the chi-square p-values; both found a factor with betas in every sample. The bootstrap of the HJ test rejected a correct SDF 4.5% of the time at T = 300 (asymptotic: 6.0%) and one with pricing errors of 0.4% a period 91% (92%) of the time (`hj_bootstrap_size`).
- **Kleibergen, Kong and Zhan (2023), section 3.1.** Their size simulation (one factor, T = 55, 31 assets, factors fixed as in their Assumption 2) is reproduced: the exact GRS-FAR, JGLS and FM-LM reject a true premium 5.0%, 5.3% and 4.9% of the time in 10,000 samples, the chi-square FAR and JGLS 86% and 83%, and the chi-square FM-LM 5.4%, as their Figure 1 and Theorem 6 state. Their empirical results are p-value plots and Fama-MacBeth t-statistics (their Table 3) on data whose licence is unclear, so no published Kleibergen statistic is compared directly. Two findings beyond the paper are in the [identification guide](guide/identification.md#more-power-and-small-samples-method): with random factors, the i.i.d. methods over-reject a traded factor's true premium (GLS-LM 25% at the 5% level), because they treat the factors as fixed; and the robust `"ar"` over-rejects when N is large relative to T (9.6% with 31 assets at T = 500). `scripts/validation.py` (`premia_size`, `ar_size_and_lm_power`) produces these figures.
- **Confidence intervals for a premium.** For `method="grs_far"` with fixed factors the confidence set of `premia_interval` solves a quadratic inequality, so its ends are known exactly. In 600 simulated panels (T = 60 to 5,000, 2 to 12 assets, factor volatilities from 0.001 to 100; `premia_interval_shapes`) the two sets had the same shape every time, bounded 190 times, the whole line 142, outside an interval 141 and empty 127, and their ends agreed to `3e-8`. For the other methods, 600 sets were compared with `premia_test` at 100 random premia each: every premium inside a set was accepted and every one outside rejected. tests/test_identification.py holds smaller versions of both checks.
- **Estimated factor means.** `premia_test(..., factor_means="estimated")` was checked in 10,000 simulated samples for each of 10 designs: T = 120, 240 or 600; 10 or 25 assets; one to three factors drawn afresh in each sample, either traded (premium equal to the factor mean) or not (premium 0.002, mean 0.005); normal errors with a random covariance. At the true premia GRS-FAR, GLS-LM, JGLS and FM-LM rejected 4.3% to 5.6% of the time at the 5% level, where `factor_means="fixed"` (the default before 2.0) gives GLS-LM 25% in the traded design of the identification guide. Applying chi-square limits instead of the fixed-factor F scalings over-rejected (FAR and JGLS up to 24% at T = 120 with 25 assets), so the F distributions are kept as approximations. The corrected statistics equal a direct computation of \(T e'\Omega^{-1} e\) and its LM parts in tests/test_identification.py. No published code for these corrected tests was found, so GRS-FAR and GLS-LM are also compared with the general GMM of statsmodels, given only the moments of the returns and factors with the factor means as parameters: with 40,000 periods, one and two factors, the statistics agree within 5%, while the fixed-factor ones are more than 20% larger. `scripts/validation.py` (`factor_means_size`) produces the figures of the table. Rejection rates of the true premia at 5% (standard error 0.2 points):

    | T | N | Factors | GRS-FAR | GLS-LM | JGLS | FM-LM |
    |---|---|---|---|---|---|---|
    | 120 | 10 | 1 traded | 4.7% | 5.4% | 5.1% | 5.0% |
    | 120 | 10 | 1 not traded | 5.0% | 5.2% | 5.4% | 4.6% |
    | 120 | 25 | 1 traded | 4.7% | 5.6% | 5.3% | 4.9% |
    | 120 | 25 | 1 not traded | 4.7% | 5.5% | 5.1% | 5.1% |
    | 240 | 25 | 2 traded | 4.5% | 5.5% | 5.1% | 4.7% |
    | 240 | 25 | 2 not traded | 4.3% | 5.6% | 5.1% | 4.7% |
    | 600 | 25 | 1 traded | 4.7% | 5.1% | 4.8% | 4.9% |
    | 600 | 25 | 1 not traded | 4.6% | 5.2% | 4.7% | 4.9% |
    | 600 | 25 | 3 traded | 4.6% | 5.1% | 4.9% | 4.6% |
    | 600 | 25 | 3 not traded | 4.9% | 4.9% | 5.1% | 4.6% |

### Simulation: a useless factor

Assets as in the alpha tests above and one factor independent of them. Null: all its betas are zero (`beta_test`), so the premia are not identified (`rank_test`). 10,000 samples, rejection rates at 5% (`alpha_and_beta_rates`):

| Test | T = 120, N = 10 | T = 120, N = 25 | T = 600, N = 25 |
|---|---|---|---|
| `beta_test` | 4.9% | 4.8% | 4.8% |
| `beta_test(robust=True)` | 20.8% | 71.3% | 14.0% |
| `rank_test` | 18.3% | 67.8% | 13.2% |

With ten years of monthly data and 25 assets, the chi-square p-values of the last two say little. Pass `bootstrap=999`, or use the exact `beta_test`.

### Simulation: the bootstrap of `beta_test` with autocorrelated data

One factor and the residuals of 10 assets are AR(1) with autocorrelation 0.5, T = 240. Size: the factor is useless. Power: its betas are random with standard deviation 0.06. `beta_test(robust=True)` with chi-square p-values and with 199 bootstrap draws in blocks of `lags + 1` periods, 10,000 samples, rejection rates at 5% (`beta_bootstrap_rates`):

| `lags` | chi-square: size | bootstrap: size | bootstrap: power |
|---|---|---|---|
| 0 | 48.2% | 31.5% | not comparable |
| 3 | 34.6% | 7.5% | 90.3% |
| 6 | 39.0% | 6.3% | 86.0% |
| 11 | 50.2% | 7.1% | 81.1% |
| `"auto"` | 37.0% | 7.2% | 81.7% |

Without lags the bootstrap breaks the autocorrelation and over-rejects. The blocks bring the size close to 5%, not quite to it. With `"auto"` the chi-square test takes the Newey-West (1994) lags and the bootstrap the Politis-White ones, 11.7 on average; the bootstrap then does as well as the best fixed choice.

### Simulation: a traded factor tested at its true premium

One traded factor (mean 0.5%, standard deviation 4.5%), T = 600, N = 25, betas between 0.8 and 1.3, independent errors. Null: the premium equals the factor's mean, which is true. 10,000 samples (standard error 0.2 points at 5%, 0.4 at 25%), rejection rates at 5% (`premia_size`):

| `method` | Factor drawn afresh | Factor's sample mean held at the true mean |
|---|---|---|
| `"ar"` | 7.4% | 6.4% |
| `"grs_far"` | 9.0% | 5.2% |
| `"gls_lm"` | 24.8% | 6.0% |
| `"jgls"` | 4.9% | 5.0% |
| `"fm_lm"` | 19.0% | 4.9% |
| `"jfm"` | 8.9% | 7.5% |
| `"clr"` | 24.8% | 5.9% |

A longer sample does not help: GLS-LM rejects 23.4% of the time at T = 4000 (10,000 samples; 5.4% with the factor's sample mean held at the true mean). The default `factor_means="estimated"` (since 2.0) corrects this for every method but JFM and CLR. The figures of FM-LM and JFM also depend on which asset comes last.

## Misspecification and useless factors

- **HJ distance.** The distance matches direct numerical minimisation. The Imhof p-values match the exact chi-square and simulated weighted sums. With a correct linear SDF and 8 assets, the Jagannathan-Wang test rejects 5.3% of the time at T = 600 and 5.1% at T = 3000 at the 5% level (10,000 samples, standard error 0.2 points; `hj_size`).
- **GMM SDF.** With one factor, `sdf_gmm` equals Thimme's code (methods 6.01 to 6.04) to about `1e-12`: the estimates in all four variants, and the t-statistics with the common pricing error (OLS weights) and with GLS weights (both kinds). Two differences come from that code. Without the common pricing error and with OLS weights, its standard error transposes one factor of the GMM sandwich, \((a'D)^{-1} a'Sa\,(a'D)^{-1}\) instead of \((a'D)^{-1} a'Sa\,(a'D)^{-1\prime}\), which matters because \(D\) includes the estimation of the factor means (t of 2.130 against 2.110 in one example). With two or more factors, its GLS t-statistics take an element-wise square root of the covariance matrix rather than of its diagonal. Reproducing either step reproduces its number exactly. Its J test also treats the factor means as known; aptests accounts for their estimation. Independently of that code, the `robust` covariance and the J test equal the textbook GMM formulas (Cochrane 2005, ch. 11 and 13) to `1e-10`. The `misspecification_robust` covariance equals the variance of the influence functions obtained by numerically differentiating the estimator, to `1e-4`, for both weightings with and without the common pricing error. In 10,000 simulations with T = 600, N = 8 and one factor, the J test rejected a correct SDF 5.1% to 5.4% of the time at the 5% level, and the t-test of the true b 4.9% to 5.0% (`sdf_gmm_size`). With 25 test assets priced exactly by one traded factor the J test and the HJ test over-reject: 27.0% and 24.6% at T = 120, 13.7% and 12.8% at T = 240, 7.6% and 7.5% at T = 600, where the exact GRS test on the same samples rejected 5.0% to 5.2% (`gmm_many_assets_size`, 10,000 samples). `evaluate` notes it under both tables when T is less than 25 times N.
- **Model comparison.** The non-nested `rsquared_test` statistic equals an independent delta-method calculation to `1e-7` (OLS and GLS, with 0 and 3 Newey-West lags): both cross-sectional R-squared written as functions of the sample moments of returns and factors, numerical gradients, and the moments' covariance. It shares no code or algebra with aptests' influence functions. The nested test, of the extra factors' prices of covariance risk, equals the Wald test of their coefficients in `sdf_gmm`, whose covariance is derived on its own, to `1e-9`; with an extra factor correlated 0.8 with the other, it rejects a true null in 4.2% of 10,000 samples at the 5% level (`nested_rsquared_size`), where the test of the premia in earlier releases rejected it in 95.8%.
- **Residual factor check.** `residual_factor_check` equals the top-eigenvalue share of the residual covariance computed directly with NumPy. In 10,000 simulations in the design of Kleibergen and Zhan (2015), Panels 1 and 2 (25 assets, T = 141, three priced factors with flat market betas), the median residual share of the three largest components was 0.769, 0.573 and 0.353 with one, two and three true factors (theirs: about 0.81, 0.58 and 0.38, from a calibration to real data), and 0.942, equal to the returns' share, with one to three useless factors (theirs: 0.95). The median OLS R-squared with three useless factors (0.426) exceeded that with one true factor (0.045), as in their Figure 2. On French's 25 portfolios the shares are 0.79 (market) and 0.43 (three factors), near their 0.82 and 0.38.

## Many test assets

- **Giglio-Xiu.** `giglio_xiu` equals Thimme's implementation of the three-pass estimator (method 3.06) to about `1e-14` on two panels of 30 assets, at 0 and 3 lags: the premia, their standard errors, the cross-sectional R-squared and the chosen number of latent factors. His code needs one run-time fix under NumPy 2 (a length-1 array stored in a scalar slot). In simulations with omitted factors its intervals cover the true premium.
- **Supervised PCA.** `supervised_pca` equals a direct implementation of the paper's Algorithm 3 (full singular value decompositions) and of the covariance of its Theorem 2 to `1e-9`, and with every asset selected it extracts the ordinary principal components. The premia, their variances and the SDF weights also equal, to `1e-8`, those of the authors' own MATLAB code (`SPCA_cv.m`), on five simulated panels with one to three factors, N above and below T, and with and without Newey-West lags. That code was transcribed to Python line by line, not run in MATLAB, and aptests does not include it. The simulations use scenario (f) of Giglio, Xiu and Zhang (2025): N = 1,000, T = 240, a market, size and value factor and a weak factor V, true premia 53.7, 21.7, 25.4 and 40.0 basis points, errors with autocorrelation 0.8. The paper does not state the size of the measurement error; here its standard deviation is half the factor's. With four components from 100 assets each, in 10,000 samples the bias was -0.2, -0.1, -4.8 and -4.6 basis points and the RMSE 26.2, 19.8, 20.9 and 14.7 (theirs, with cross-validation: bias 0.7, 0.2, -3.3 and -3.4, RMSE 29.7, 20.1, 19.7 and 14.6). `giglio_xiu` with four components had a bias of -35.0 and -34.3 on value and V (their PCA: -36.3 and -35.5). At the 5% level the t-tests rejected the true premia 4.9%, 5.5%, 7.0% and 9.1% of the time (Monte Carlo standard error 0.2 to 0.3 points); without autocorrelation, 4.9%, 5.1%, 5.1% and 5.5%. With both settings chosen by cross-validation, also in 10,000 samples, 4.56 components were chosen on average, the bias was -0.2, 0.0, -3.3 and -3.0 basis points, the RMSE 26.3, 20.0, 21.0 and 14.9, and the rejection rates 5.0%, 5.6%, 7.1% and 8.8%.
- **Fan-Liao-Yao.** `fan_liao_yao` equals the paper's section 4 formulas written out (OLS alphas, the screen, \(J_0\), the residual correlations thresholded soft and hard, \(J_{wald}\)) to `1e-10`, at `threshold_c` 0.5, 1 and 3. Its section 6.1 design: the paper's Table 1 calibration of the three Fama-French factors, a block-diagonal residual covariance as the paper describes it (blocks of 4, equicorrelation drawn from U[0, 0.5]), the null, a sparse alternative (alpha 0.3 for the first N/T assets) and a weak one (\(\sqrt{\log N / T}\) for the first \(N^{0.4}\)). Rejection rates at 5% over 10,000 samples (Monte Carlo standard error at most 0.5 points), with `pesaran_yamagata` on the same samples (`fan_liao_yao_rates`):

    | T | N | Size: J | Size: \(J_{wald}\) | Size: `pesaran_yamagata` | Sparse: J | Sparse: \(J_{wald}\) | Sparse: `pesaran_yamagata` | Sparse: nothing screened | Weak: J | Weak: \(J_{wald}\) | Weak: `pesaran_yamagata` |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | 300 | 500 | 4.5% | 3.7% | 5.5% | 81.5% | 20.4% | 18.9% | 20.9% | 60.5% | 49.4% | 61.8% |
    | 300 | 1000 | 4.0% | 3.2% | 5.3% | 92.3% | 29.6% | 45.7% | 9.1% | 49.4% | 32.2% | 62.5% |
    | 500 | 500 | 3.2% | 2.8% | 5.5% | 98.3% | 39.4% | 34.9% | 2.0% | 49.9% | 42.3% | 62.4% |
    | 500 | 1000 | 2.2% | 2.0% | 5.1% | 99.2% | 47.6% | 52.6% | 0.9% | 35.5% | 23.3% | 61.1% |

    Under the null an alpha passed the screen in at most 1% of samples. With a few large alphas the screen adds the power that the quadratic tests lack; with many small ones `pesaran_yamagata` has more. With T = 120, N = 300 and uncorrelated residuals, J rejected a true null 26.6% of the time and \(J_{wald}\) 20.3% (`pesaran_yamagata` 5.3%): dividing the residual variances by T, as the paper does, needs T of several hundred.

    The paper's Table 2 (2,000 samples) has sizes of 4.6% to 5.4% at both T and, in the sparse alternative, 97.6% to 100% power with at most 2.6% of samples screening nothing. The authors' replication files (Econometrica supplement; MATLAB, read, not run) account for part of the difference. Their sparse alternative has max(round(N/T), 1) nonzero alphas, so two at T = 300 and N = 500 where the text gives one; with two, J rejected 92.5% and 9.3% of samples screened nothing (10,000 samples). Their formulas also differ from the paper's: the residual covariance is divided by T − 4, the correlations are thresholded at \(1.5 (1/\sqrt{N} + \sqrt{\log N / T})\), \(J_{wald}\) is centred and scaled with Pesaran and Yamagata's finite-sample mean and variance (with their average squared correlation), and \(J_0\) has no factor \(\sqrt N\). The function that their script calls to draw the residuals is not in the files. On the same samples (10,000 each), their formulas rejected a true null 1.8% of the time at T = 300, N = 500, 1.1% at T = 500, N = 500 and 9.3% at T = 120, N = 300 with uncorrelated residuals (the paper's formulas: 4.7%, 3.1% and 27.6%), and had less power under every alternative (sparse, T = 300, N = 500: 72.2% against 81.8%), so aptests keeps the paper's. Neither keeps its size when T is short: at T = 60, N = 200, J rejected 52.0% with the paper's formulas and 27.6% with the code's, `pesaran_yamagata` 6.6%.
- **Assumptions that real returns break.** `unstated_assumptions` (2,000 samples) measures what the docstrings of `pesaran_cd`, `four_split`, `fan_liao_yao` and `fama_macbeth` say about volatility that moves in common, a missing factor with a premium, a missing factor without one, and a factor measured with noise.
- **Four-split estimator.** `four_split` equals the paper's section 5.2 written out step by step (betas by OLS in each block, two-stage least squares through the projection matrix, and the covariance of step 5) to `1e-9`, with one to three factors, zero to two missing factors and 0 or 3 lags. Its section 7.1 design is calibrated, as theirs, to Kenneth French's 100 size and book-to-market portfolios, the three Fama-French factors and momentum, downloaded at run time; the paper does not give its sample, so the 504 months from January 1975 to December 2016 are used, whose four principal components have strengths 2,641, 228, 106 and 46 (theirs: 2,816, 239, 113 and 50). For the momentum premium, over 100 draws of the factors times 100 of the loadings at each strength of the missing factor (`four_split_rates`):

    | Strength of the missing factor | Two-pass absolute bias | Four-split absolute bias | Two-pass standard deviation | Four-split standard deviation | Two-pass coverage | Four-split coverage |
    |---|---|---|---|---|---|---|
    | 0 | 0.160 | 0.162 | 0.211 | 0.221 | 95.8% | 95.4% |
    | 46 | 0.162 | 0.162 | 0.213 | 0.222 | 96.2% | 95.6% |
    | 185 | 0.178 | 0.161 | 0.234 | 0.226 | 97.0% | 95.4% |
    | 417 | 0.225 | 0.162 | 0.294 | 0.234 | 97.1% | 95.1% |
    | 742 | 0.292 | 0.165 | 0.385 | 0.243 | 97.2% | 94.4% |
    | 1,159 | 0.373 | 0.170 | 0.489 | 0.250 | 97.0% | 93.9% |

    As in their Figure 1, the two-pass estimate's absolute bias and spread grow with the missing factor while the four-split's stay nearly flat, and the four-split intervals keep their coverage. Unlike their figure, the two-pass intervals here also kept theirs (95.8% to 97.2% over all strengths), so the paper's loss of two-pass coverage, to about 60% at the strength of SMB, was not reproduced from the design as described. It appears in the setting of their Corollary 3: a weak factor (betas of standard deviation 0.05, premium 0.5) and a strong missing factor whose loadings are related to its betas, T = 480, N = 200. There, in 10,000 samples, the Fama-MacBeth intervals with Shanken errors covered the true premium 42.4% of the time and the four-split intervals 93.1% (`four_split_coverage`).

    `giglio_xiu` on the same samples, with its default number of latent factors, had an absolute bias of 0.19 and coverage of 89.2% to 89.7% at every strength: the missing factor is one of the latent factors it estimates, so its estimate does not move with it, but it is biased by -0.16 throughout. With 5, 6 or 8 latent factors fixed, on the same 10,000 samples, the bias was the same (-0.159 to -0.162), so it does not come from the number of factors chosen. Its absolute bias is below the two-pass one from strength 417 on and above the four-split one at every strength.

    The paper's test that traded factors' premia equal their means (end of their section 6) divides by the first term of \(\hat\Sigma_{4S}\) alone. On the 10,000 samples at each strength, with every factor's premium equal to its mean, it rejected 50% to 62% of the time at the 5% level, rising with the missing factor; `traded_premia_test` with 199 bootstrap draws, factor by factor, rejected 2.5% to 4.5% of the time, averaged over the four factors. The paper's test was therefore left out. The cause is the variance: the first term treats the assets' pricing errors as independent, and the common part the proxy does not absorb made the spread of the premia minus the means two to four times its estimate.

    A second design (`four_split_traded_rates`, 10,000 samples): three traded factors, T = 504, N = 100, betas drawn once, errors with standard deviation 2%, and in the third row a missing factor in the errors, unpriced, whose loadings are related to the first beta. Size is averaged over the three factors; power is for the first factor's premium 0.2% a month above its mean. Rejection rates at 5%:

    | Design | `traded_premia_test` size | `traded_premia_test` power | Paper's test size |
    |---|---|---|---|
    | Nothing missing, `n_missing=0` | 5.2% | 100% | 7.8% |
    | Nothing missing, `n_missing=1` | 3.7% | 100% | 4.4% |
    | Missing factor, `n_missing=1` | 2.1% | 93.6% | 23.9% |
- **Omitted-factor check.** `omitted_factor_check` equals the two portfolios computed by hand from the first half of the sample. Rates over 10,000 samples in the same design with traded factors (N = 300, T = 480, so 240 periods for each half; Monte Carlo standard error at most 0.5 points), one-sided at 5%:

    | Model | Errors | `lags` | Latent factors' ratio significantly higher | Model's ratio significantly higher |
    |---|---|---|---|---|
    | All four factors (right) | independent | 0 | 0.9% | 26.8% |
    | V missing | independent | 0 | 42.1% | 0.5% |
    | Market only | independent | 0 | 24.7% | 4.6% |
    | All four, no asset loads on V | independent | 0 | 0.2% | 59.3% |
    | All four factors (right) | autocorrelation 0.8 | 0 | 14.3% | 43.2% |
    | All four factors (right) | autocorrelation 0.8 | 12 | 4.8% | 23.1% |
    | V missing | autocorrelation 0.8 | 12 | 22.9% | 4.5% |

    A higher ratio for the latent factors is therefore evidence of a missing factor, with `lags` when the errors are autocorrelated. A higher ratio for the model is weak evidence about the test assets. `scripts/validation.py` (`spca_premia`, `omitted_factor_rates`) produces the figures of both entries.

### Simulation: more assets than periods

The three-factor design above with T = 60 and N = 200, 10,000 samples, rejection rates of `pesaran_yamagata` at 5% (`alpha_and_beta_rates`):

| Correlation of the errors | Size | Power |
|---|---|---|
| 0.5 to the power of the distance between assets (local) | 7.1% | 99.7% |
| 0.2 between all assets | 16.9% | 97.1% |

The test assumes that the errors are only weakly correlated. A correlation common to all assets is in effect a factor that the model leaves out, and the test then rejects too often.

## Factor selection

- **Factor selection.** `hj_factor_selection` equals a by-hand loop of `hj_distance` fits and Bonferroni drops. In 10,000 simulations in a design like Gospodinov, Kan and Robotti (2014), Table 4 (gross returns, N = 25, f1 and f2 priced, f3 correlated with the returns but with SDF coefficient 0, f4 independent noise; population moments exact, f3's pseudo-true coefficient set to 0 under misspecification), the share of samples that kept each factor was (standard error at most 0.5 points):

    | Model | T | f1 | f2 | f3 (unpriced) | f4 (useless) | f4 with the usual t-statistics | f4 with them in the paper |
    |---|---|---|---|---|---|---|---|
    | right | 200 | 23.0% | 18.2% | 1.1% | 0.1% | 1.3% | |
    | right | 600 | 74.5% | 61.9% | 1.1% | 0.1% | 1.1% | |
    | right | 1000 | 94.1% | 87.5% | 1.2% | 0.1% | 0.8% | |
    | misspecified | 200 | 20.5% | 5.0% | 1.1% | 0.9% | 19.7% | 10.8% |
    | misspecified | 600 | 63.5% | 15.5% | 1.0% | 1.3% | 40.4% | 20.6% |
    | misspecified | 1000 | 83.0% | 27.6% | 1.1% | 1.2% | 52.2% | 29.5% |

    The misspecified model has an HJ distance of 0.63. With the misspecification-robust t-statistics the paper's f4 survives 0.8% to 0.9% of the time. `scripts/validation.py` (`gkr_selection`) produces the figures.

- **Romano-Wolf step-down.** The t-statistics and both kinds of p-value in `romano_wolf` equal those of two versions that run a regression in every resample, one of them written without sight of this one, on 60 random panels with the same draws.

    ### Simulation: `romano_wolf`

    50 test assets whose errors have correlation 0.5, three factors, T = 240, 399 draws, 10,000 samples, at 5% (`romano_wolf_rates`). A false rejection is one or more true nulls rejected; five assets have an alpha of 0.7% a month in the second and fourth rows:

    | Errors | Alphas | False rejection, `romano_wolf` | Holm | Alphas found, `romano_wolf` | Holm |
    |---|---|---:|---:|---:|---:|
    | normal | none | 4.8% | 3.6% | | |
    | normal | five | 4.7% | 3.5% | 63.0% | 59.1% |
    | t(4), common volatility | none | 4.4% | 3.5% | | |
    | t(4), common volatility | five | 4.2% | 3.3% | 63.9% | 61.0% |

- **Deflated Sharpe ratio.** `deflated_sharpe` gives the paper's example: an expected best of 0.1132 a day among 100 trials, and a probability of 0.9004 for an annual ratio of 2.5 over 1,250 days with skewness -3 and kurtosis 10.
- **Monotonicity test.** Rejection rates of both versions, for true and false nulls, are in the [guide](guide/sorts.md#do-mean-returns-rise-at-every-step-monotonicity_test) (`monotonicity_rates`, 10,000 samples). An independent version gives p-values of 0.25 for size portfolios and 0.002 for book-to-market ones on July 1963 to December 2006 of today's French data, where Patton and Timmermann published 0.274 and 0.000.
- **Harvey-Liu selection.** The intercepts and standard errors in `harvey_liu` equal each asset's own least-squares regression to `1e-14` and `1e-10`, with and without missing returns, and a candidate replaced by the paper's pseudo-factor has a statistic of 0 to `1e-12`. With missing returns (`unbalanced=True`) the pseudo-factor is built for each asset over its own periods. Bootstrap draws are reproducible with `rng`, and the multiple-test p-value is never below the single one. No code from the authors is available.

    ### Simulation: `harvey_liu`

    25 assets priced by a market factor (the baseline), T = 240, three candidates, 199 draws, 10,000 samples, at 5% (`harvey_liu_rates`):

    | Candidates | Any selected | Single test of the first | First selected |
    |---|---|---|---|
    | useless, mean 0 | 2.7% | 3.0% | 0.9% |
    | useless, mean 0.5% a month | 20.5% | 14.0% | 6.9% |
    | first priced (0.4% a month), others useless | 58.4% | 58.4% | 58.4% |
    | useless, mean 0, 20% of returns missing | 2.8% | 2.7% | 0.8% |

    The test is conservative when the useless candidates have mean 0, as in the paper's own size checks, and rejects too often when their means are far from 0: the null replaces each candidate by its demeaned part, which leaves out how the noise in each asset's loading on the candidate, times the candidate's mean, spreads the intercepts. Factors such as long-short portfolios with a positive mean that price nothing are therefore selected more often than the nominal level.

- **Feng-Giglio-Xiu.** The LASSO path of `feng_giglio_xiu` (least angle regression) equals scikit-learn's `lars_path` to `1e-9` at every penalty on a grid, on four panels from 30 x 30 to 200 x 150, one with more controls than rows. With negligible penalties every control is kept and the estimate equals the full OLS regression; with large ones none is kept, and the standard error equals Theorem 2's formula computed by hand. Cross-validated selections are reproducible with `rng`. No code from the authors is available. Theorem 2 lets the number of test assets grow; its standard error is too small with few of them when their betas differ little: a true loading of zero was rejected 7.2%, 5.1% and 5.0% of the time with 25, 100 and 200 assets and betas with a standard deviation of 0.3 across assets, and 20.0%, 7.4% and 5.3% with one of 0.1 (`feng_giglio_xiu_few_assets`, 5,000 samples, T = 480, 5 controls).

    ### Simulation: `feng_giglio_xiu`

    The design of their Internet Appendix A.1, steps 1 to 7, with a sparse structure: four priced controls, the others tracking them, the tested factor correlated with two controls, an intercept of 0.4% a month in mean returns, t(5) errors. The tested factor is redundant (SDF loading 0, its covariances spanned by the controls'), useless (loading 0, unrelated covariances) or useful (loading 4). One cross-validation split per sample (`repeats=1`), 10,000 samples, rejections of the true loading at 5%, double selection against the first selection alone, bias, spread of the estimate and mean standard error (`feng_giglio_xiu_rates`):

    | T | N | Controls | Factor | Double: size | Single: size | Double: bias | Single: bias | Spread | Mean standard error |
    |---|---|---|---|---|---|---|---|---|---|
    | 480 | 200 | 50 | redundant | 6.1% | 5.2% | -0.07 | +0.34 | 2.43 | 2.30 |
    | 480 | 200 | 50 | useless | 4.9% | 3.6% | -0.04 | +0.10 | 2.28 | 2.27 |
    | 480 | 200 | 50 | useful | 6.2% | 6.9% | +0.04 | -1.04 | 2.46 | 2.33 |
    | 240 | 100 | 50 | redundant | 8.3% | 4.2% | +0.11 | +0.86 | 3.96 | 3.43 |
    | 240 | 100 | 50 | useless | 5.0% | 3.2% | +0.16 | +0.37 | 3.40 | 3.36 |
    | 240 | 100 | 50 | useful | 8.7% | 4.0% | +0.27 | -0.52 | 4.03 | 3.47 |
    | 480 | 100 | 100 | redundant | 13.2% | 8.6% | -0.16 | +0.41 | 3.12 | 2.38 |
    | 480 | 100 | 100 | useless | 6.7% | 4.3% | -0.24 | -0.06 | 2.50 | 2.32 |
    | 480 | 100 | 100 | useful | 13.3% | 11.0% | -0.23 | -1.10 | 3.16 | 2.40 |

    As in the paper, the first selection alone biases the estimate of a useful factor (by a quarter of its loading here) and double selection removes the bias. The standard error, which accounts for the time-series sampling of the covariances only, understates the spread as the number of controls approaches the number of assets: with 100 of each the test rejected 13% of the time. Over-rejection there did not depend on how many controls were selected (10% to 23% across samples selecting under 10 to over 40, 700 samples).

## Numerical stability and provenance

- **Stress tests.** Every public function was run with warnings and floating-point errors raised on returns and factors scaled by 1e-8 to 1e8 (statistics, p-values and t-statistics unchanged to 1e-7 where the test is scale-free), on factors shifted by up to 1e6 (tests that depend only on the betas unchanged to 1e-6), on factor pairs (f1, f1 + e z), which span the same space as (f1, z) (tests invariant to recombining the factors matched the (f1, z) values to 1e-3 until they refused the data as nearly collinear), on test assets spanned by the factors up to noise of 1e-14, at the shortest sample each function accepts, and on float32, integer and polars inputs. Each call either returned finite results or raised a `ValueError`. tests/test_common.py, tests/test_identification.py and tests/test_sdf.py keep the cases that found the three fixes in the 1.1 changelog.
- **Limits on size.** In a sweep of every public function over data scaled from 1e-300 to 1e300, least squares dropped the intercept or a factor without a warning from about 1e12 and 1e-14 (`grs` gave p = 1 at 1e20), and squares overflowed from about 1e80. Every function therefore refuses a column whose largest value is above 1e8 or below 1e-10 in size, and the spanning tests refuse benchmarks and test assets a million times apart in size (they lost the alphas at 1e8). Inside these limits every function ran without warnings with the returns and the factors scaled separately by 1e-8 to 1e6, scale-free results unchanged to 1e-6. tests/test_degenerate.py keeps the cases.
- **Provenance.** Each reference file records what produced it: `tests/data/thimme_reference.json` the SHA-256 of every file of Thimme's code that was run, with the Python, NumPy and SciPy versions and the date; `tests/data/authors_reference.json` the source and SHA-256 of each MATLAB file that was transcribed, the Python and NumPy versions and the date; `tests/data/spantest_reference.json`, `tests/data/sandwich_reference.json` and `tests/data/plm_reference.json` the versions of the R package and of R and the date; and `tests/data/real_data_results.json` (checked weekly on Kenneth French's data by `scripts/real_data.py`) the SHA-256 of the data and the aptests, Python, NumPy and SciPy versions. A later copy of the outside code can be compared with the hashes before its values are trusted to stand in for these.

## Differences from spantest

spantest's `span_f1` does not equal its own `span_grs`, although the two statistics are algebraically identical. Its `span_f2` and `span_hk` differ from the exact Wilks-lambda forms here by 0.003% to 2%. Its `span_km` fails to reject on data where adding the test assets cuts the minimum-variance portfolio's variance by 75%. aptests follows Kan and Zhou (2012) and Kempf and Memmel (2006), and the exact-size simulations above check those forms.
