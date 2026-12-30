# Factor selection

## Checks against references and theory

### Factor selection with the HJ distance

`hj_factor_selection` matches a by-hand loop. With misspecification-robust t-statistics, it rarely keeps the unpriced factor f3 or the noise factor f4 in this design.

??? note "Details: agreement and design"
    The loop repeats `hj_distance` fits and Bonferroni drops.

    10,000 simulations in a design like Gospodinov, Kan and Robotti (2014), Table 4: gross returns, N = 25. f1 and f2 are priced, f3 is correlated with the returns but has SDF coefficient 0, f4 is independent noise.

    Population moments are exact, and f3's pseudo-true coefficient is set to 0 under misspecification.

??? note "Details: share of samples that kept each factor"
    Standard error at most 0.5 points.

    | Model | T | f1 | f2 | f3 (unpriced) | f4 (useless) | f4 with the usual t-statistics | f4 with them in the paper |
    |---|---|---|---|---|---|---|---|
    | right | 200 | 23.0% | 18.2% | 1.1% | 0.1% | 1.3% | |
    | right | 600 | 74.5% | 61.9% | 1.1% | 0.1% | 1.1% | |
    | right | 1000 | 94.1% | 87.5% | 1.2% | 0.1% | 0.8% | |
    | misspecified | 200 | 20.5% | 5.0% | 1.1% | 0.9% | 19.7% | 10.8% |
    | misspecified | 600 | 63.5% | 15.5% | 1.0% | 1.3% | 40.4% | 20.6% |
    | misspecified | 1000 | 83.0% | 27.6% | 1.1% | 1.2% | 52.2% | 29.5% |

    The misspecified model has an HJ distance of 0.63. With the misspecification-robust t-statistics, Gospodinov, Kan and Robotti's f4 survives 0.8% to 0.9% of the time.

    `scripts/validation.py` (`gkr_selection`) produces the figures.

### Romano-Wolf step-down

`romano_wolf` gives the same t-statistics and both kinds of p-value as two versions that run a regression in every resample.

??? note "Details: the comparison"
    The t-statistics and both kinds of p-value agree on 60 random panels with the same draws. One of the two comparison versions was written without seeing the `romano_wolf` implementation.

The p-values also equal those of the Stata command rwolf2, given the draws it made.

??? note "Details: the Stata comparison"
    rwolf2 1.0.0 was run in Stata 19.5 on six panels of 5 to 20 assets and one to four factors, two-sided and one-sided, with 199 draws. Its draws were recorded and given to `romano_wolf`. Every step-down and single p-value was the same, for 61 alphas in all. On four more panels, `factors=None` gave the same p-values as regressions on a constant alone. The test suite has six panels, two of them without factors, which `scripts/stata_reference.py` regenerates.

    rwolf2 resamples single periods, so the comparison does not cover blocks (`lags`).

With `lags`, the p-values equal those rebuilt in parts with other packages.

??? note "Details: blocks of periods"
    From the same seed, arch 9.0.0 draws the same circular blocks. On five panels of 60 to 240 periods, with blocks of 2 to 12 periods and 199 draws, regressions by statsmodels on each resample give the same single p-values. StepwiseTest 1.0 in R then makes the same step-down decisions at every level tried. It does not count the sample itself among the draws, as `romano_wolf` does, and the comparison allows for that. Four panels are in the test suite, and `scripts/bootstrap_reference.py` regenerates them.

    The block length that `lags="auto"` chooses equals that of `b.star` in the R package np, on 35 series in the test suite and 300 more of 24 to 1,500 periods. arch's own choice differs on 10 of the 300, because it judges the autocorrelations by a slightly different rule.

## Simulation: `romano_wolf`

In these simulations, `romano_wolf` rejects at least one true null in no more than 5% of samples and finds more alphas than Holm when five are present.

??? note "Details: design and rejection rates"
    50 test assets whose errors have correlation 0.5, three factors, T = 240, 399 draws, 10,000 samples, at 5% (`romano_wolf_rates`).

    A false rejection is one or more true nulls rejected. Five assets have an alpha of 0.7% a month in the second and fourth rows.

    | Errors | Alphas | False rejection, `romano_wolf` | Holm | Alphas found, `romano_wolf` | Holm |
    |---|---|---:|---:|---:|---:|
    | normal | none | 4.8% | 3.6% | | |
    | normal | five | 4.7% | 3.5% | 63.0% | 59.1% |
    | t(4), common volatility | none | 4.4% | 3.5% | | |
    | t(4), common volatility | five | 4.2% | 3.3% | 63.9% | 61.0% |

### Deflated Sharpe ratio

`deflated_sharpe` reproduces the authors' example and agrees with two R packages.

??? note "Details: the example"
    The expected best daily Sharpe ratio among 100 trials is 0.1132. The deflated Sharpe probability is 0.9004 for an annual Sharpe ratio of 2.5 over 1,250 days with skewness -3 and kurtosis 10.

??? note "Details: agreement with R"
    With 2 to 1,000 trials, the probabilities equal those of quantstrat's formula to `1e-11` on 150 series of 24 to 600 periods. With one trial, that formula has no value. There the probabilities equal those of `ProbSharpeRatio` in PerformanceAnalytics 2.1.0 on 100 series with a positive Sharpe ratio; it refuses negative ones. All were given the same skewness and kurtosis. Nine more series are in the test suite, and `scripts/sharpe_reference.R` regenerates them.

### Monotonicity test

With the same resamples and variances, `method="patton_timmermann"` matches the p-value from `monoRelation` in the R package monotonicity. An independent version is also compared with Patton and Timmermann's published p-values.

??? note "Details: agreement with the R package"
    Given the same resamples and variances, the p-value equals that of `monoRelation` in monotonicity 1.3.1, a port of Patton and Timmermann's MATLAB code, on 24 panels (five are in the test suite).

    The package does not have the default method, whose statistic is the same. Rejection rates of both versions, for true and false nulls, are in the [guide](../guide/sorts.md#do-mean-returns-rise-at-every-step-monotonicity_test) (`monotonicity_rates`, 10,000 samples).

??? note "Details: published p-values"
    July 1963 to December 2006 of today's French data:

    | Portfolios | Independent version | Patton and Timmermann |
    |---|---|---|
    | size | 0.25 | 0.274 |
    | book-to-market | 0.002 | 0.000 |

### Harvey-Liu selection

The intercepts and standard errors from `harvey_liu` match those from each asset's own least-squares regression. Given the same draws, the p-values equal those of the authors' MATLAB code, with and without missing returns.

??? note "Details: the checks"
    - Intercepts and standard errors equal the regressions to `1e-14` and `1e-10`, with and without missing returns.
    - A candidate replaced by Harvey and Liu's pseudo-factor has a statistic of 0 to `1e-12`.
    - The authors' code ran after one repair: a variable it never defines. `tests/test_authors_reference.py` holds its output for five panels, for the mean and the median.
    - With missing returns (`unbalanced=True`) the pseudo-factor is the same for all assets, as in the authors' code. Up to 2.1.0 it was built for each asset over its own periods.
    - Bootstrap draws are reproducible with `rng`.
    - The multiple-test p-value is never below the single one.

## Simulation: `harvey_liu`

`harvey_liu` is conservative for useless candidates with mean 0, but factors such as long-short portfolios with a positive mean that price nothing are selected more often than the nominal level.

??? note "Details: design and selection rates"
    25 assets priced by a market factor (the baseline), T = 240, three candidates, 199 draws, 10,000 samples, at 5% (`harvey_liu_rates`):

    | Candidates | Any selected | Single test of the first | First selected |
    |---|---|---|---|
    | useless, mean 0 | 2.7% | 3.0% | 0.9% |
    | useless, mean 0.5% a month | 20.5% | 14.0% | 6.9% |
    | first priced (0.4% a month), others useless | 58.4% | 58.4% | 58.4% |
    | useless, mean 0, 20% of returns missing | 2.3% | 1.9% | 0.6% |

??? note "Details: why a mean far from 0 matters"
    The test is conservative when the useless candidates have mean 0, as in Harvey and Liu's own size checks. It rejects too often when their means are far from 0.

    The null replaces each candidate by its demeaned part. This leaves out how the noise in each asset's loading on the candidate, times the candidate's mean, spreads the intercepts.

### Feng-Giglio-Xiu

The LASSO path and limiting cases of `feng_giglio_xiu` check out, but it can select other controls than the authors' code.

??? note "Details: the authors' code"
    The authors' MATLAB code does not standardise the covariances before the LASSO, and its penalty weights are inverse to the mean squared beta of each control. aptests standardises, with weights inverse to the norm of the betas, as in the text of the paper.

    Given the same controls, the estimates equal those of the authors' code, apart from its covariances with \(T - 1\) and its centring. The authors' selections with their penalties, repeated in R (glmnet), give the 15 published premia to four decimals.

    With its own penalties, aptests selects other controls on the authors' data. Its t-statistics for the 15 factors have a correlation of 0.24 and 0.31 with the published ones, in two runs of 20 random splits; with the weights of the authors' code it is 0.41 and 0.42. Between the two runs, 3 of the 15 verdicts at the 5% level changed.

    In 12 simulated designs of 400 samples each, the three sets of weights (aptests, the paper's text and the authors' code) gave about the same errors and rejection rates.

??? note "Details: the checks"
    The LASSO path (least angle regression) equals scikit-learn's `lars_path` to `1e-9` at every penalty on a grid. It was tested on four panels from 30 x 30 to 200 x 150, one with more controls than rows.

    With negligible penalties every control is kept and the estimate equals the full OLS regression. With large ones none is kept, and the standard error equals Theorem 2's formula computed by hand.

    Cross-validated selections are reproducible with `rng`.

Theorem 2's standard error is too small with few test assets; the default adds the missing noise.

??? note "Details: rejections by the number of assets"
    Theorem 2 lets the number of test assets grow and leaves out the noise of their own returns. For a factor of pure noise, Theorem 2's standard error is too small by a factor of about \(\sqrt{1 + T/N}\).

    The default adds that noise; `small_sample=False` gives Theorem 2.

    Rejections of a true loading of zero at 5% (`feng_giglio_xiu_few_assets`, 5,000 samples, T = 480, 5 controls):

    | The tested factor | Theorem 2: N = 25 | 100 | 200 | Default: N = 25 | 100 | 200 |
    |---|---|---|---|---|---|---|
    | betas with a standard deviation of 0.3 across assets | 7.2% | 5.1% | 5.0% | 5.1% | 4.7% | 4.7% |
    | betas with one of 0.1 | 20.0% | 7.4% | 5.3% | 4.5% | 4.3% | 4.0% |
    | pure noise, which no asset moves with | 70.2% | 39.7% | 22.5% | 2.4% | 3.1% | 2.3% |

## Simulation: `feng_giglio_xiu`

In these simulations, double selection removes the first-selection bias for a useful factor. The default test is cautious, while the test using Theorem 2's standard error rejects too often when the number of controls approaches the number of test assets.

??? note "Details: design"
    The design of the authors' Internet Appendix A.1, steps 1 to 7, with a sparse structure:

    - four priced controls, the others tracking them;
    - the tested factor correlated with two controls;
    - an intercept of 0.4% a month in mean returns, t(5) errors.

    The tested factor is redundant (SDF loading 0, its covariances spanned by the controls'), useless (loading 0, unrelated covariances) or useful (loading 4).

??? note "Details: rejection rates, bias and standard errors"
    One cross-validation split per sample (`repeats=1`), 10,000 samples, rejections of the true loading at 5%.

    The table sets double selection against the first selection alone, and shows bias, spread of the estimate and mean standard error (`feng_giglio_xiu_rates`):

    | T | N | Controls | Factor | Double: size | with Theorem 2 | Single: size | Double: bias | Single: bias | Spread | Mean standard error | of Theorem 2 |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | 480 | 200 | 50 | redundant | 4.4% | 6.3% | 4.4% | -0.08 | +0.53 | 2.44 | 2.50 | 2.30 |
    | 480 | 200 | 50 | useless | 2.4% | 5.1% | 1.7% | -0.02 | +0.14 | 2.29 | 2.65 | 2.26 |
    | 480 | 200 | 50 | useful | 4.3% | 6.5% | 4.6% | +0.03 | -0.81 | 2.46 | 2.52 | 2.32 |
    | 240 | 100 | 50 | redundant | 3.4% | 9.0% | 2.2% | +0.12 | +1.09 | 3.99 | 4.23 | 3.42 |
    | 240 | 100 | 50 | useless | 2.0% | 5.6% | 1.1% | +0.20 | +0.44 | 3.46 | 4.11 | 3.33 |
    | 240 | 100 | 50 | useful | 3.8% | 9.0% | 1.6% | +0.27 | -0.17 | 4.06 | 4.27 | 3.45 |
    | 480 | 100 | 100 | redundant | 3.1% | 13.6% | 2.9% | -0.17 | +0.57 | 3.14 | 3.42 | 2.37 |
    | 480 | 100 | 100 | useless | 1.9% | 7.4% | 1.3% | -0.22 | +0.00 | 2.55 | 3.04 | 2.31 |
    | 480 | 100 | 100 | useful | 3.0% | 13.7% | 2.2% | -0.24 | -0.82 | 3.18 | 3.44 | 2.39 |

??? note "Details: reading the table"
    As in the authors' paper, the first selection alone biases the estimate of a useful factor (by a fifth of its loading here with T = 480). Double selection removes the bias.

    The standard error of Theorem 2 accounts for the time-series sampling of the covariances only. It understates the spread as the number of controls approaches the number of assets: with 100 of each the test rejected 14% of the time.

    The default standard error is slightly larger than the spread and the test cautious: 2% to 4% in every row.
