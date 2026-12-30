# Weak identification

## Checks against references and theory

### Useless factors and identification: `beta_test` and `rank_test`

`beta_test` and `rank_test` agree with their special cases, but the robust `rank_test` over-rejects with many assets.

??? note "Details: checks and figures"
    - For one asset, `beta_test` equals the squared OLS t-statistic. Its robust version equals statsmodels' HC0 and HAC Wald statistics.
    - The exact F test has uniform p-values under the null.
    - `rank_test` with one factor equals the robust beta test.
    - With two to four factors and as many assets (one more with an intercept), with and without lags, the statistic and chi-square p-value of `rank_test` equal the Kleibergen-Paap test of the R package fixest. Its robust version takes no other shape. The function is from fixest's development version: that of release 0.14.2 is wrong with two or more factors.
    - With up to 25 assets and four factors, with and without lags, the statistic and chi-square p-value of `rank_test` equal those of `ranktest11` in Stata 19.5 (from the package ranktest, with `full wald robust`), to about 13 digits on 40 panels; twelve more are in the test suite. Version 2 of `ranktest` itself regresses the factors on the assets when there are more assets than factors, which gives another statistic.
    - The bootstrap p-value (the default) was rebuilt in parts with other packages, since no program runs the same bootstrap. rrpack 0.1.14 in R fits the betas of reduced rank, and `ranktest11` gives the statistic of the data and of each of 199 samples. On four panels, one with lags, every statistic agrees to about 13 digits and the p-values are equal. Only the random signs come from aptests. `scripts/bootstrap_reference.py` regenerates the values in the test suite.
    - `rank_test` is unchanged by rescaling or combining factors and (with `intercept=True`) by which asset comes last.
    - In simulations `rank_test` rejects identified models and accepts useless and level factors.

    The robust version of `rank_test` over-rejects with many assets: 12% at the 5% level with N = 25, T = 720.

### Premium tests: `premia_test`

In simulations the exact F versions of `premia_test` keep their size where the chi-square versions over-reject.

??? note "Details: checks against theory"
    For one asset, `premia_test` at zero equals the squared t-statistic of the mean. The test at zero does not depend on which asset comes last.

    The Kleibergen variants add up as they must: GLS-LM + JGLS = FM-LM + JFM = FAR.

    The invariant ones (GRS-FAR, GLS-LM, JGLS, CLR) do not depend on which asset comes last.

??? note "Details: size in simulations"
    In simulations, the test at zero rejects 5% to 7% of the time at the 5% level whether the factor's betas are strong, weak or zero.

    With T = 40 and N = 20, the exact F versions reject 3.5% to 6.5% of the time at the 5% level, and the chi-square versions over-reject.

??? note "Details: FM-LM confidence sets"
    With `factor_means="fixed"`, the ends of the FM-LM intervals are where the p-value of Thimme's code crosses 5%, to about 11 digits. The comparison has 128 ends on 40 panels of 60 to 600 periods and 5 to 25 assets, with strong, weak and useless factors. The sets on a grid of 161 premia per panel are the same. Four more panels are in the test suite.

### CLR p-value

The CLR statistic, p-value and confidence sets equal those of the MATLAB code of Kleibergen, Kong and Zhan (2023), up to its simulation noise.

??? note "Details: checks"
    Kleibergen, Kong and Zhan's code has the CLR test in lines that are commented out. They were run with one repair: the rank statistic was multiplied by T, which they leave out and the 2025 code of Kleibergen and Zhan has. On 24 panels with strong, weak and useless factors, the statistics agree to about 12 digits and the p-values within 0.001, the noise of a million draws. At the 36 ends of the intervals their p-value is 5% within noise, and 240 premia on a grid are in the same sets. Four more panels are in the test suite.

    The 2025 code of Kleibergen and Zhan gives the same statistic. Its simulated p-value can differ by up to 0.02.

    The p-value is computed by numerical integration. It equals a Monte Carlo simulation of Kleibergen's (2009) limiting distribution given the rank statistic, within Monte Carlo error (400,000 draws, p-values from 0.003 to 0.90).

    It also equals the chi-square limits at the two ends (no identification, and strong identification).

    In simulations CLR rejects a true premium 6% to 7% of the time at 5% with N = 10, T = 240, about as often as the other chi-square tests.

### Bootstrap

In simulations with 25 assets, the wild-bootstrap p-values stay near the 5% level where the chi-square p-values over-reject.

??? note "Details: beta test and rank test"
    N = 25, 10,000 samples, 199 draws (`many_assets_sizes`). Rejections of a true null at the 5% level by the robust beta test and the rank test:

    | T | Wild bootstrap | Chi-square |
    |---|---|---|
    | 720 | 4.5% and 4.4% | 12% |
    | 120 | 5.6% | 68% to 71% |

    Both found a factor with betas in every sample.

    The bootstrap `rank_test` with a priced and a useless factor, 5,000 samples (`rank_test_wide_sizes`): 5.3% with N = 25, 6.4% with N = 50 and 11.7% with N = 100 at T = 120, and 6.1% with N = 100 at T = 240.

??? note "Details: HJ test"
    T = 300 (`hj_bootstrap_size`). Rejection rates:

    | SDF | Bootstrap | Asymptotic |
    |---|---|---|
    | correct | 4.5% | 6.0% |
    | pricing errors of 0.4% a period | 91% | 92% |

### Kleibergen, Kong and Zhan (2023), section 3.1

Their size simulation is reproduced, but no published Kleibergen statistic is compared directly.

??? note "Details: the reproduced simulation"
    One factor, T = 55, 31 assets, factors fixed as in their Assumption 2, 10,000 samples. Rejections of a true premium:

    | Test | Exact | Chi-square |
    |---|---|---|
    | GRS-FAR (chi-square: FAR) | 5.0% | 86% |
    | JGLS | 5.3% | 83% |
    | FM-LM | 4.9% | 5.4% |

    These agree with their Figure 1 and Theorem 6.

    Their empirical results are p-value plots and Fama-MacBeth t-statistics (their Table 3) on data whose licence is unclear.

Two findings go beyond Kleibergen, Kong and Zhan: with random factors the i.i.d. methods over-reject a traded factor's true premium, and the robust `"ar"` over-rejects when N is large relative to T.

??? note "Details: the two findings"
    Both are in the [identification guide](../guide/identification.md#more-power-and-small-samples-method).

    - GLS-LM rejects 25% of the time at the 5% level, because the i.i.d. methods treat the factors as fixed.
    - `"ar"` rejects 9.6% of the time with 31 assets at T = 500.

    `scripts/validation.py` (`premia_size`, `ar_size_and_lm_power`) produces these figures.

### Confidence intervals for a premium

In simulations, `premia_interval` agrees with the exact solution for `method="grs_far"` with fixed factors. For the other methods, it agrees with `premia_test` at the premia checked.

??? note "Details: the checks"
    For `method="grs_far"` with fixed factors the confidence set solves a quadratic inequality, so its ends are known exactly.

    600 simulated panels: T = 60 to 5,000, 2 to 12 assets, factor volatilities from 0.001 to 100 (`premia_interval_shapes`). The two sets had the same shape every time, and their ends agreed to `3e-8`.

    | Shape of the set | Panels |
    |---|---|
    | bounded | 190 |
    | the whole line | 142 |
    | outside an interval | 141 |
    | empty | 127 |

    For the other methods, 600 sets were compared with `premia_test` at 100 random premia each. Every premium inside a set was accepted and every one outside rejected.

    tests/test_identification.py holds smaller versions of both checks.

### Estimated factor means

In simulations `premia_test(..., factor_means="estimated")` rejects the true premia at close to the 5% level for GRS-FAR, GLS-LM, JGLS and FM-LM. JGLS is the same number with fixed and with estimated factor means, because it tests the model at any premia.

In long samples FM-LM equals a Wald test on the premia of linearmodels, whose covariance counts the error in the factor means.

??? note "Details: FM-LM and linearmodels"
    The comparison uses linearmodels' `LinearFactorModel` on the return differences, with 4 to 10 assets, one to three factors, and premia three standard errors from the estimate. The two use other betas, so they agree only as T grows: over 16 samples in each design the statistics differ by 0.5% or less on average with T = 40,000, and by up to 31% in a single sample with T = 600. With fixed factor means the statistic is 1.9 to 3 times as large on average.

??? note "Details: design and rejection rates"
    10,000 simulated samples for each of 10 designs: T = 120, 240 or 600; 10 or 25 assets; one to three factors drawn afresh in each sample.

    The factors are either traded (premium equal to the factor mean) or not (premium 0.002, mean 0.005). Normal errors with a random covariance.

    At the true premia GRS-FAR, GLS-LM, JGLS and FM-LM rejected 4.3% to 5.6% of the time at the 5% level. `scripts/validation.py` (`factor_means_size`) produces the figures.

    Rejection rates of the true premia at 5% (standard error 0.2 points):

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

??? note "Details: comparison with fixed factor means and chi-square limits"
    `factor_means="fixed"` (the default before 2.0) gives GLS-LM 25% in the traded design of the identification guide.

    Chi-square limits instead of the fixed-factor F scalings over-rejected (FAR and JGLS up to 24% at T = 120 with 25 assets). The F distributions are therefore kept as approximations.

??? note "Details: independent computations"
    The corrected statistics equal a direct computation of \(T e'\Omega^{-1} e\) and its LM parts in tests/test_identification.py.

    No published code for these corrected tests was found. GRS-FAR and GLS-LM are therefore also compared with the general GMM of statsmodels, given only the moments of the returns and factors, with the factor means as parameters.

    GMM is weighted here for errors with a constant covariance, as these tests assume. With 40,000 periods, one and two factors, the statistics agree within 0.1%. The fixed-factor statistics are more than 20% larger.

    The two estimate the covariances at different betas, so they differ in short samples: with 120 periods, typically by 3% for GRS-FAR and 16% for GLS-LM.

## Simulation: a useless factor

With ten years of monthly data and 25 assets, the chi-square p-values of the robust beta test and the rank test say little.

Pass `bootstrap=999`, or use the exact `beta_test`.

??? note "Details: design and rejection rates"
    Assets as in the alpha tests simulation and one factor independent of them. Null: all its betas are zero (`beta_test`), so the premia are not identified (`rank_test`).

    10,000 samples, rejection rates at 5% (`alpha_and_beta_rates`):

    | Test | T = 120, N = 10 | T = 120, N = 25 | T = 600, N = 25 |
    |---|---|---|---|
    | `beta_test` | 4.9% | 4.8% | 4.8% |
    | `beta_test(robust=True)` | 20.8% | 71.3% | 14.0% |
    | `rank_test` | 18.3% | 67.8% | 13.2% |

## Simulation: the bootstrap of `beta_test` with autocorrelated data

In this simulation with autocorrelated data, resampling blocks of `lags + 1` periods brings the bootstrap rejection rate under the null close to 5%, but not all the way.

??? note "Details: design and rejection rates"
    One factor and the residuals of 10 assets are AR(1) with autocorrelation 0.5, T = 240. Size: the factor is useless. Power: its betas are random with standard deviation 0.06.

    `beta_test(robust=True)` with chi-square p-values and with 199 bootstrap draws in blocks of `lags + 1` periods, 10,000 samples, rejection rates at 5% (`beta_bootstrap_rates`):

    | `lags` | chi-square: size | bootstrap: size | bootstrap: power |
    |---|---|---|---|
    | 0 | 48.2% | 31.5% | not comparable |
    | 3 | 34.6% | 7.5% | 90.3% |
    | 6 | 39.0% | 6.3% | 86.0% |
    | 11 | 50.2% | 7.1% | 81.1% |
    | `"auto"` | 37.0% | 7.2% | 81.7% |

    Without lags the bootstrap breaks the autocorrelation and over-rejects.

    With `"auto"` the chi-square test takes the Newey-West (1994) lags and the bootstrap the Politis-White ones, 11.7 on average. The bootstrap then does as well as the best fixed choice.

## Simulation: a traded factor tested at its true premium

With the factor drawn afresh, several methods reject a true premium too often. GLS-LM still over-rejects at T = 4000.

The default `factor_means="estimated"` (since 2.0) corrects this for every method but JFM and CLR.

??? note "Details: design and rejection rates"
    One traded factor (mean 0.5%, standard deviation 4.5%), T = 600, N = 25, betas between 0.8 and 1.3, independent errors. Null: the premium equals the factor's mean, which is true.

    10,000 samples (standard error 0.2 points at 5%, 0.4 at 25%), rejection rates at 5% (`premia_size`):

    | `method` | Factor drawn afresh | Factor's sample mean held at the true mean |
    |---|---|---|
    | `"ar"` | 7.4% | 6.4% |
    | `"grs_far"` | 9.0% | 5.2% |
    | `"gls_lm"` | 24.8% | 6.0% |
    | `"jgls"` | 4.9% | 5.0% |
    | `"fm_lm"` | 19.0% | 4.9% |
    | `"jfm"` | 8.9% | 7.5% |
    | `"clr"` | 24.8% | 5.9% |

    GLS-LM rejects 23.4% of the time at T = 4000 (10,000 samples; 5.4% with the factor's sample mean held at the true mean).

    The figures of FM-LM and JFM also depend on which asset comes last.
