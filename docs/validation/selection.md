# Factor selection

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

    ## Simulation: `romano_wolf`

    50 test assets whose errors have correlation 0.5, three factors, T = 240, 399 draws, 10,000 samples, at 5% (`romano_wolf_rates`). A false rejection is one or more true nulls rejected; five assets have an alpha of 0.7% a month in the second and fourth rows:

    | Errors | Alphas | False rejection, `romano_wolf` | Holm | Alphas found, `romano_wolf` | Holm |
    |---|---|---:|---:|---:|---:|
    | normal | none | 4.8% | 3.6% | | |
    | normal | five | 4.7% | 3.5% | 63.0% | 59.1% |
    | t(4), common volatility | none | 4.4% | 3.5% | | |
    | t(4), common volatility | five | 4.2% | 3.3% | 63.9% | 61.0% |

- **Deflated Sharpe ratio.** `deflated_sharpe` gives the paper's example: an expected best of 0.1132 a day among 100 trials, and a probability of 0.9004 for an annual ratio of 2.5 over 1,250 days with skewness -3 and kurtosis 10.
- **Monotonicity test.** Given the same resamples and variances, `method="patton_timmermann"` gives the p-value of `monoRelation` in the R package monotonicity 1.3.1, a port of Patton and Timmermann's MATLAB code, on 24 panels (five are in the test suite). The package does not have the default method, whose statistic is the same. Rejection rates of both versions, for true and false nulls, are in the [guide](../guide/sorts.md#do-mean-returns-rise-at-every-step-monotonicity_test) (`monotonicity_rates`, 10,000 samples). An independent version gives p-values of 0.25 for size portfolios and 0.002 for book-to-market ones on July 1963 to December 2006 of today's French data, where Patton and Timmermann published 0.274 and 0.000.
- **Harvey-Liu selection.** The intercepts and standard errors in `harvey_liu` equal each asset's own least-squares regression to `1e-14` and `1e-10`, with and without missing returns, and a candidate replaced by the paper's pseudo-factor has a statistic of 0 to `1e-12`. With missing returns (`unbalanced=True`) the pseudo-factor is built for each asset over its own periods. Bootstrap draws are reproducible with `rng`, and the multiple-test p-value is never below the single one. No code from the authors is available.

    ## Simulation: `harvey_liu`

    25 assets priced by a market factor (the baseline), T = 240, three candidates, 199 draws, 10,000 samples, at 5% (`harvey_liu_rates`):

    | Candidates | Any selected | Single test of the first | First selected |
    |---|---|---|---|
    | useless, mean 0 | 2.7% | 3.0% | 0.9% |
    | useless, mean 0.5% a month | 20.5% | 14.0% | 6.9% |
    | first priced (0.4% a month), others useless | 58.4% | 58.4% | 58.4% |
    | useless, mean 0, 20% of returns missing | 2.8% | 2.7% | 0.8% |

    The test is conservative when the useless candidates have mean 0, as in the paper's own size checks, and rejects too often when their means are far from 0: the null replaces each candidate by its demeaned part, which leaves out how the noise in each asset's loading on the candidate, times the candidate's mean, spreads the intercepts. Factors such as long-short portfolios with a positive mean that price nothing are therefore selected more often than the nominal level.

- **Feng-Giglio-Xiu.** The LASSO path of `feng_giglio_xiu` (least angle regression) equals scikit-learn's `lars_path` to `1e-9` at every penalty on a grid, on four panels from 30 x 30 to 200 x 150, one with more controls than rows. With negligible penalties every control is kept and the estimate equals the full OLS regression; with large ones none is kept, and the standard error equals Theorem 2's formula computed by hand. Cross-validated selections are reproducible with `rng`. No code from the authors is available. Theorem 2 lets the number of test assets grow and leaves out the noise of their own returns, which makes its standard error too small with few of them, for a factor of pure noise by about \(\sqrt{1 + T/N}\). The default adds that noise; `small_sample=False` gives Theorem 2. Rejections of a true loading of zero at 5%, by the number of assets (`feng_giglio_xiu_few_assets`, 5,000 samples, T = 480, 5 controls):

    | The tested factor | Theorem 2: N = 25 | 100 | 200 | Default: N = 25 | 100 | 200 |
    |---|---|---|---|---|---|---|
    | betas with a standard deviation of 0.3 across assets | 7.2% | 5.1% | 5.0% | 5.1% | 4.7% | 4.7% |
    | betas with one of 0.1 | 20.0% | 7.4% | 5.3% | 4.5% | 4.3% | 4.0% |
    | pure noise, which no asset moves with | 70.2% | 39.7% | 22.5% | 2.4% | 3.1% | 2.3% |

    ## Simulation: `feng_giglio_xiu`

    The design of their Internet Appendix A.1, steps 1 to 7, with a sparse structure: four priced controls, the others tracking them, the tested factor correlated with two controls, an intercept of 0.4% a month in mean returns, t(5) errors. The tested factor is redundant (SDF loading 0, its covariances spanned by the controls'), useless (loading 0, unrelated covariances) or useful (loading 4). One cross-validation split per sample (`repeats=1`), 10,000 samples, rejections of the true loading at 5%, double selection against the first selection alone, bias, spread of the estimate and mean standard error (`feng_giglio_xiu_rates`):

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

    As in the paper, the first selection alone biases the estimate of a useful factor (by a fifth of its loading here with T = 480) and double selection removes the bias. The standard error of Theorem 2, which accounts for the time-series sampling of the covariances only, understates the spread as the number of controls approaches the number of assets: with 100 of each the test rejected 14% of the time. The default is slightly larger than the spread and the test cautious: 2% to 4% in every row.
