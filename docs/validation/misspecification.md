# Misspecification and useless factors

## HJ distance

### Distance and p-values

The distance, its Imhof p-values and `weighted_chi2_sf` match independent calculations.

??? note "Details: the comparisons"
    - The distance matches direct numerical minimisation.
    - The distance, its p-values and the t-statistics match Gospodinov, Kan and Robotti's MATLAB code, once its pricing errors are centred in their covariance.
    - The Imhof p-values match the exact chi-square and simulated weighted sums.
    - `weighted_chi2_sf` equals the R package CompQuadForm 1.4.4 on 200 random sets of 1 to 25 weights.
    - In the 187 sets where its `davies` or `farebrother` reports convergence, agreement is to `1e-9`.
    - In the others, agreement with its `imhof` is to `1e-7`.

### Size of the Jagannathan-Wang test

With a correct linear SDF and 8 assets, the test rejects close to 5% of the time at the 5% level.

??? note "Details: rejection rates"
    There are 10,000 samples, with standard error 0.2 points (`hj_size`).

    | T | Rejections |
    |---|---|
    | 600 | 5.3% |
    | 3000 | 5.1% |

## GMM SDF

### Comparison with Thimme's code

With one factor, `sdf_gmm` matches Thimme's estimates in all four variants and its t-statistics in three. The standard-error differences depend on the weighting and the number of factors. The J test differs in how it treats the factor means.

??? note "Details: what matches"
    Agreement with methods 6.01 to 6.04 is to about `1e-12`:

    - the estimates in all four variants;
    - the t-statistics with the common pricing error (OLS weights);
    - the t-statistics with GLS weights (both kinds).

??? note "Details: the two differences"
    Both come from Thimme's code. Reproducing either step reproduces its number exactly.

    Without the common pricing error and with OLS weights, its standard error transposes one factor of the GMM sandwich: \((a'D)^{-1} a'Sa\,(a'D)^{-1}\) instead of \((a'D)^{-1} a'Sa\,(a'D)^{-1\prime}\).

    This matters because \(D\) includes the estimation of the factor means (t of 2.130 against 2.110 in one example).

    With two or more factors, its GLS t-statistics take an element-wise square root of the covariance matrix rather than of its diagonal.

??? note "Details: the J test and factor means"
    The J test in Thimme's code also treats the factor means as known. aptests accounts for their estimation.

### Textbook and numerical checks

The covariances and the J test also pass checks independent of Thimme's code.

??? note "Details: formulas and influence functions"
    - The `robust` covariance and the J test equal the textbook GMM formulas (Cochrane 2005, ch. 11 and 13) to `1e-10`.
    - The `misspecification_robust` covariance equals the variance of the influence functions obtained by numerically differentiating the estimator, to `1e-4`. This holds for both weightings, with and without the common pricing error.

### Size in small cross-sections

With a correct one-factor SDF, 8 assets and T = 600, the J test and the t-test of the true SDF coefficient b both reject close to 5% at the 5% level.

??? note "Details: rejection rates"
    The design has 10,000 simulations, T = 600, N = 8 and one factor, at the 5% level (`sdf_gmm_size`). The J test rejected a correct SDF 5.1% to 5.4% of the time. The t-test of the true b rejected 4.9% to 5.0%.

### Size with many assets

!!! warning
    When one traded factor prices 25 test assets exactly, the J test and the HJ test over-reject in the simulations, especially in short samples.

??? note "Details: rejection rates with 25 assets"
    One traded factor prices the assets exactly. There are 10,000 samples (`gmm_many_assets_size`).

    | T | J test | HJ test |
    |---|---|---|
    | 120 | 27.0% | 24.6% |
    | 240 | 13.7% | 12.8% |
    | 600 | 7.6% | 7.5% |

    The exact GRS test on the same samples rejected 5.0% to 5.2%.

    `evaluate` notes the over-rejection under both tables when T is less than 25 times N.

## Model comparison

### Non-nested models

The non-nested `rsquared_test` statistic equals an independent delta-method calculation. Both versions, nested and non-nested, equal Kan, Robotti and Shanken's MATLAB code without its small-sample factors. With OLS it rejects a true null too often: 10% to 13% at the 5% level with 60 to 240 periods.

??? note "Details: the delta-method calculation"
    Agreement is to `1e-7`, for OLS and GLS, with 0 and 3 Newey-West lags.

    Both cross-sectional R-squared are written as functions of the sample moments of returns and factors, with numerical gradients and the moments' covariance. The calculation shares no code or algebra with aptests' influence functions.

??? note "Details: false alarms"
    Rejections of a true null at the 5% level over 10,000 samples with 12 assets (`nonnested_rsquared_size`). The two one-factor models are mirror images, so both are misspecified and have the same R-squared.

    | T | OLS | GLS |
    |---|---|---|
    | 60 | 10.3% | 1.2% |
    | 120 | 12.7% | 2.3% |
    | 240 | 12.2% | 3.6% |
    | 600 | 9.0% | 4.8% |
    | 1,200 | 7.0% | 5.1% |

### Nested models

The nested test equals a separately derived Wald test. With an extra factor correlated 0.8 with the other factor, it rejects a true null in 4.2% of simulated samples at the 5% level.

??? note "Details: the nested test"
    The test is of the extra factors' prices of covariance risk. It equals the Wald test of their coefficients in `sdf_gmm`, whose covariance is derived on its own, to `1e-9`.

    The rejection rate is at the 5% level over 10,000 samples, with an extra factor correlated 0.8 with the other (`nested_rsquared_size`). The test of the premia in earlier releases rejected the same null in 95.8%.

## Residual factor check

The `residual_factor_check` share for the largest residual eigenvalue matches NumPy. The residual shares for the three largest components come close to the figures of Kleibergen and Zhan (2015).

??? note "Details: simulations"
    The top-eigenvalue share of the residual covariance equals the same share computed directly with NumPy.

    The design is Panels 1 and 2 of Kleibergen and Zhan (2015): 25 assets, T = 141, three priced factors with flat market betas, 10,000 simulations. Median share of the three largest components:

    | Factors | Residual share | Theirs |
    |---|---|---|
    | one true | 0.769 | about 0.81 |
    | two true | 0.573 | about 0.58 |
    | three true | 0.353 | about 0.38 |
    | one to three useless | 0.942, equal to the returns' share | 0.95 |

    The figures from Kleibergen and Zhan come from a calibration to real data.

    The median OLS R-squared with three useless factors (0.426) exceeded that with one true factor (0.045), as in their Figure 2.

??? note "Details: French's 25 portfolios"
    | Model | Share | Theirs |
    |---|---|---|
    | market | 0.79 | near 0.82 |
    | three factors | 0.43 | near 0.38 |
