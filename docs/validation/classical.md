# Classical tests

## Checks against references and theory

### R reference

`grs` and `pesaran_yamagata` match the R package spantest.

??? note "Details: datasets and precision"
    The reference is the CRAN package spantest 1.1.3, on five datasets. `pesaran_yamagata` uses four of them, as it needs two assets.

    The statistics agree to about `1e-12` and the p-values to `1e-8`. `scripts/spantest_reference.R` regenerates the values; aptests uses no spantest code.

`grs_power` matches the R package pwr.

??? note "Details: the comparison"
    The reference is `pwr.f2.test` in pwr 1.3.0, on 108 combinations of 60 to 600 periods, 1 to 25 assets, one or five factors and Sharpe ratios up to 1. The powers, from 6% to 100%, agree to `1e-8`. `scripts/pwr_reference.R` regenerates the values; aptests uses no pwr code.

### Time-series alphas

`alphas`, its standard errors and the R-squared equal statsmodels' OLS asset by asset.

??? note "Details: precision, definitions and Fama and French's sample"
    The alphas, OLS and Newey-West standard errors (statsmodels nonrobust and HAC), and R-squared all agree to `1e-12`.

    The Fama-French (2015) statistics follow their definitions. In simulations the unexplained share is near 0 for a model that prices the assets and near 1 for an irrelevant factor.

    On Fama and French's own sample the statistics are close to their Table 5. The gap is the same size as the gap in GRS that comes from revisions of French's data (see the [alpha tests guide](../guide/alpha-tests.md#each-assets-alpha-alphas)).

### Exact null distributions

With i.i.d. normal residuals and `T = 20`, the four exact F tests below gave uniform p-values under the null.

??? note "Details: design and rejection rates"
    Design: i.i.d. normal residuals, `T = 20`, 20,000 samples, Kolmogorov-Smirnov test of uniformity. Rejections at 5% (standard error 0.2 points):

    | Test | Rejection rate |
    |---|---|
    | `kan_zhou_f1` | 4.8% |
    | `kan_zhou_f2` | 5.4% |
    | `huberman_kandel` | 5.0% |
    | `kempf_memmel` | 5.3% |

### Spanning tests as regressions

The spanning tests equal the same F statistics computed from statsmodels regressions.

??? note "Details: which statistics, and on what panels"
    `huberman_kandel`, `kan_zhou_f1`, `kan_zhou_f2` and `step_down` equal the F statistic of Wilks' lambda from statsmodels' multivariate regression.

    `kempf_memmel` equals the F test in its single regression.

    The degrees of freedom are the same and the statistics agree to `1e-11`, on 45 panels with 1 to 25 test assets.

### Identities

The spanning tests satisfy their known identities.

??? note "Details: the three identities"
    - `kan_zhou_f1` equals `grs`.
    - `huberman_kandel` equals the product of the two step-down likelihood ratios.
    - `kempf_memmel` equals the F test on the global minimum-variance weights from Kempf and Memmel's single regression.

### Bayesian alpha test

`bayes_alpha_test` reproduces Barillas and Shanken's CAPM-versus-FF3 example.

??? note "Details: figures"
    The example gives a Bayes factor of 0.13 and a posterior of 11.6%. For one asset the closed form matches numerical integration of the stated priors to `1e-6`.

### Bayesian factor selection

`bryzgalova_huang_julliard` agrees with the authors' own R code within the spread of the chain across seeds.

??? note "Details: comparison with the authors' code"
    The reference is `continuous_ss_sdf` of BayesianFactorZoo 0.0.0.3, run in R (the package is archived on CRAN).

    Design: three factors that price 25 assets and three useless ones, T = 600, OLS and GLS weighting, `psi` 1 and 5, 20,000 draws each.

    With `rng` 3, 4 and 5 the largest differences were:

    | Quantity | Largest difference | Spread of this chain across seeds |
    |---|---|---|
    | posterior probabilities | 0.056 | 0.06 |
    | prices of risk | 0.0015 | 0.003 |

    The authors' code caps the inclusion odds at 1000 and draws \(\sigma^2\) with the previous draw's \(\gamma\). aptests follows the authors' paper (their Proposition 3) on both, which moves the results by less than the Monte Carlo error.

    `tests/test_authors_reference.py` holds the R output.

In these simulations, a useless factor's posterior inclusion probability stays near its prior of 1/2. Compare posterior probabilities with the prior, not with a fixed cutoff of 1/2.

??? note "Details: selection rates in simulations"
    Two factors with Sharpe ratio 0.3 per period price 25 assets and three more are useless. 10,000 samples of a 2,000-draw chain each (`bhj_selection_rates`):

    | T | `psi` | mean probability, true factors | mean probability, useless | true above 1/2 | useless above 1/2 | useless 95% interval excludes 0 |
    |---|---|---|---|---|---|---|
    | 240 | 20 | 0.637 | 0.503 | 76.9% | 51.8% | 0.0% |
    | 600 | 20 | 0.880 | 0.501 | 98.9% | 50.6% | 0.0% |
    | 1200 | 20 | 0.970 | 0.500 | 100% | 49.8% | 0.0% |
    | 600 | 1 | 0.619 | 0.500 | 86.4% | 50.2% | 0.0% |

    A useless factor's price of risk is shrunk to zero: its interval never excluded zero.

### Shrinkage SDF

`kozak_nagel_santosh` matches the authors' formulas and their MATLAB code, apart from one covariance step that aptests leaves out.

??? note "Details: formulas and reference code"
    Checks against the authors' paper and other code:

    - The L2 coefficients zero the gradients of both penalised objectives (eqs. 26 and 27) to `1e-10`.
    - The sparse coefficients equal scikit-learn's `ElasticNet` at the same L1 and L2 penalties to `1e-8`.
    - The cross-validated R-squared equals a by-hand loop over the blocks (eq. 30).

    The coefficients, their standard errors, the cross-validated R-squared and the sparse coefficients also equal those of Kozak's own MATLAB code ([SCS](https://github.com/serhiykozak/SCS)), to `1e-12` on 40 panels. The code ran in MATLAB R2026b and is not included in aptests.

    Kozak's code also shrinks the covariance matrix slightly towards a multiple of the identity (`regcov.m`). aptests does not, so the comparison left that step out.

In simulations, shrinkage helps most when the sample is short or the Sharpe ratios are small, and cross-validation shrinks somewhat more than the prior would.

??? note "Details: out-of-sample R-squared in simulations"
    25 portfolios with decaying principal-component variances have SDF coefficients drawn from the authors' prior, with root expected maximum squared Sharpe ratio \(\kappa\) per period. 10,000 samples (`kns_shrinkage_rates`).

    The out-of-sample R-squared of the means, scored on the population moments:

    | T | true \(\kappa\) | \(\kappa\) by 3-fold cross-validation | true \(\kappa\) given | no shrinkage | median chosen / true \(\kappa\) |
    |---|---|---|---|---|---|
    | 240 | 0.3 | 0.520 | 0.580 | 0.057 | 0.56 |
    | 600 | 0.3 | 0.725 | 0.793 | 0.694 | 0.61 |
    | 600 | 0.1 | 0.082 | 0.126 | -1.607 | 0.50 |

    At T = 600 and \(\kappa = 0.3\) the gain over no shrinkage is 0.031 (standard error 0.004).

    Cross-validation on three consecutive blocks chooses about half the true \(\kappa\), at a cost of 0.04 to 0.07 in R-squared.

### Model confidence set

`model_confidence_set` matches arch's `MCS` with circular bootstraps and the same seed. In simulations with loss autocorrelation of 0.4, both could leave an equally good model out of the 90% set more often than the allowed 10%.

??? note "Details: agreement with arch"
    The reference is `MCS` of the arch package (9.0.0, `bootstrap="circular"`). Given the same seed, the p-values agree to `1e-12` for both statistics and block lengths 1, 4 and 10.

    arch draws its blocks the same way. `tests/test_authors_reference.py` holds arch's output.

??? note "Details: size and power in simulations"
    Five models' losses share a common shock; three are equally good. 10,000 samples, 999 draws each, T = 250, automatic blocks (`mcs_rates`).

    How often the 90% set left out one of the three equally good models:

    | Losses | Left out |
    |---|---|
    | independent, `range` | 7.6% |
    | independent, `max` | 6.5% |
    | autocorrelation 0.4 | 10% to 15% |

    With independent losses both rates are below the 10% the theory allows.

    With autocorrelation 0.4, arch's MCS did the same (15% to 25% of the time in a check of 1,000 samples with its own bootstraps). The cause is the procedure, not the code.

    A model worse by 0.1 (losses of standard deviation about 0.5) was dropped in 99.9% of samples.

### Out-of-sample evaluation

`out_of_sample` matches a period-by-period loop, Lettau and Pelger's MATLAB code for the Sharpe ratio and statsmodels' rolling regressions for the rest. In the simulation, the model confidence set rarely dropped the CAPM, even though the two-factor model was true.

??? note "Details: agreement and simulation"
    The loop runs regressions, means and tangency weights period by period. Results agree to `1e-10`, for rolling and expanding windows.

    Simulation: ten assets priced by two traded factors, T = 480 with a rolling window of 240, 10,000 samples (`mcs_rates`).

    | Out of sample | True model | CAPM |
    |---|---|---|
    | Sharpe ratio | 0.162 | 0.110 |
    | predictive R-squared | 0.023 | 0.020 |

    The predictive R-squared is small because mean returns are small against monthly noise.

    The true model was in the 90% model confidence set in 96.8% of samples. The CAPM was dropped in only 4.2%.

### Advice

In simulations the autocorrelation and missing-factor checks each flagged clean data 5.0% of the time. `advise` finds the planted problems, but with autocorrelated data some tests it keeps still reject too often.

??? note "Details: what the checks are"
    `advise` rests on 5% tests:

    - residual and factor autocorrelation (Bonferroni over all of them);
    - the bootstrap `beta_test` for each factor;
    - the robust `pesaran_cd`, together with the search for a component of the residuals that stands out ([validation](many-assets.md)).

??? note "Details: how often the checks fire"
    Two traded factors and 12 assets, T = 240, 10,000 samples (`advise_rates`).

    | Data | Check | Fired |
    |---|---|---|
    | clean | autocorrelation | 5.0% |
    | clean | missing factor | 5.0% |
    | useless third factor | useless factor | 94.7% |
    | AR(1) residuals of 0.3 | missing factor | 6.8% |

    On clean data no real factor was taken for useless. AR(1) residuals of 0.3 and a missing factor were found in every sample.

    At N = 25, T = 120 and AR(1) 0.5 the bootstrap `beta_test` still finds betas for a useless factor 23% of the time (600 samples).

??? note "Details: tests with autocorrelated data"
    With autocorrelated data `advise` leaves out tests that then reject far too often, and takes the bootstrap p-values of others.

    Rejection rates of a true null at 5%: one traded factor that prices the assets exactly, a useless factor, and AR(1) factors and errors (`autocorrelated_sizes`, 10,000 samples).

    | Test | N = 25, T = 400, AR 0.5 | N = 25, T = 240, AR 0.5 | N = 12, T = 240, AR 0.5 | N = 25, T = 400, AR 0.2 |
    |---|---|---|---|---|
    | recommended: `rsquared_value_test`, `lags="llsw"` (factors not traded) | 4.4% | 4.5% | 6.9% | 3.2% |
    | recommended: `beta_test`, bootstrap | 8.5% | 12.8% | 7.9% | 6.0% |
    | recommended: `rank_test`, bootstrap | 8.1% | 11.7% | 7.8% | 6.0% |
    | recommended, with a warning: robust `grs`, `lags="llsw"`, fixed-b | 26.5% | 46.9% | 15.7% | 10.1% |
    | left out: `pesaran_yamagata` | 98.6% | 98.2% | 86.8% | 49.0% |
    | left out: `csrt`, robust | 74.7% | 91.4% | 38.4% | 41.8% |
    | left out: `premia_interval` (`premia_test`, `"ar"`) | 77.9% | 92.4% | 43.8% | 45.7% |
    | not used: `beta_test`, robust chi-square | 75.9% | 90.4% | 46.6% | 52.3% |
    | not used: `rank_test`, chi-square | 70.2% | 86.2% | 37.5% | 46.3% |

### Sharpe ratios

`sharpe_test` agrees with R's PeerPerformance when `lags=0`, up to the reference's `T - 1` divisor. `sharpe_ratio` agrees with R's SharpeR, and `sharpe_test` keeps its size for correlated fat-tailed returns with equal Sharpe ratios.

??? note "Details: comparisons"
    The reference is PeerPerformance 2.4.1, `sharpeTesting(x, y, control = list(hac = FALSE, ttype = 1))`. The two agree to `1e-12`, up to its `T - 1` divisor.

    - The Sharpe ratios and standard errors of `sharpe_ratio` equal those of `sr_vcov` in SharpeR 1.4.0, with the covariances of sandwich 3.1.3, to about 12 digits. The comparison has 200 skewed and fat-tailed series of 24 to 600 periods, with 0, 1, 3 or 6 lags. Nine more series are in the test suite, and `scripts/sharpe_reference.R` regenerates them. With the lags that sandwich chooses, the standard errors agree to about 14 digits for `lags="auto"` and to `1e-8` for `lags="andrews"`, on the same series.
    - The standard error of `sharpe_ratio` matches the textbook `sqrt((1 + SR^2/2) / T)` for normal returns.
    - The 95% interval covers the true ratio 92% to 98% of the time for t(5) returns.
    - `sharpe_test` keeps its size for correlated fat-tailed series with equal ratios.

### Multiple testing

`adjust_pvalues` matches statsmodels.

??? note "Details: methods"
    The reference is `multipletests` (Bonferroni, Holm, `fdr_bh`, `fdr_by`), to `1e-12`.

## Simulation: size and power of the alpha tests

`grs` keeps its size, `grs(robust=True)` over-rejects and `pesaran_yamagata` over-rejects somewhat.

??? note "Details: design and rejection rates"
    Three traded factors (means 0.6%, 0.2% and 0.3% a month, standard deviations 4.5%, 3% and 3%). Normal errors with standard deviation 2% and correlation 0.2 between all assets, betas drawn once.

    Null: the factors price the assets. Alternative: alphas with standard deviation 0.2% a month. 10,000 samples, rejection rates at 5% (`alpha_and_beta_rates`):

    | Test | T = 120, N = 10: size | power | T = 120, N = 25: size | power | T = 600, N = 25: size | power |
    |---|---|---|---|---|---|---|
    | `grs` | 4.8% | 64% | 4.8% | 70% | 5.0% | 100% |
    | `grs(robust=True)` | 12.0% | 78% | 35.1% | 96% | 8.3% | 100% |
    | `pesaran_yamagata` | 7.1% | 57% | 7.9% | 59% | 6.4% | 100% |

    The power of a test that over-rejects is not comparable with that of one that does not.

## Simulation: size and power of `pesaran_cd`

`pesaran_cd` has almost no power against a missing factor whose loadings average zero, as Pesaran (2021) states.

??? note "Details: reference, design and rejection rates"
    `pesaran_cd` equals the CD statistic of `pcdtest` in the R package plm (2.6.7) to `1e-12` on four panels (`scripts/plm_reference.R`).

    In simulations the assets load on K factors. Size: independent residuals.

    Power: a missing factor, as volatile as the residuals, with loadings between 0 and 0.4, or with loadings that average zero, between about -0.4 and 0.4.

    10,000 samples, rejection rates at 5% (`pesaran_cd_rates`):

    | T | N | K | size | missing factor, positive loadings | missing factor, loadings average zero |
    |---|---|---|---|---|---|
    | 60 | 25 | 1 | 5.1% | 93.0% | 4.4% |
    | 60 | 25 | 5 | 6.2% | 92.5% | 5.3% |
    | 240 | 25 | 3 | 4.6% | 99.9% | 6.6% |
    | 120 | 200 | 3 | 5.3% | 100.0% | 5.8% |
    | 600 | 25 | 3 | 5.0% | 100.0% | 12.1% |

    The test adds correlations with their signs, hence the low power when loadings average zero.
