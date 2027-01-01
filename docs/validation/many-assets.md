# Many test assets

### Giglio-Xiu

`giglio_xiu` equals Thimme's implementation of the three-pass estimator, and its intervals cover the true premium in simulations with omitted factors.

??? note "Details: agreement with Thimme's code"

    - Method 3.06, on two panels of 30 assets, at 0 and 3 lags.
    - Agreement to about `1e-14` on the premia, their standard errors, the cross-sectional R-squared and the chosen number of latent factors.
    - His code needs one run-time fix under NumPy 2 (a length-1 array stored in a scalar slot).

### Supervised PCA

**Direct implementation.** `supervised_pca` equals a direct implementation of the paper's Algorithm 3 and of the covariance of its Theorem 2.

??? note "Details: Algorithm 3 and Theorem 2"

    Agreement with the written-out algorithm and covariance is to `1e-9`. The written-out Algorithm 3 uses full singular value decompositions. With every asset selected, `supervised_pca` extracts the ordinary principal components.

**Authors' MATLAB code.** With the same numbers of components and selected assets, the premia, their variances and the SDF weights agree with the authors' code.

??? note "Details: panels and settings compared"

    The code is `SPCA_cv.m`, run in MATLAB R2026b. Agreement is to `1e-9` of the largest value, given the same numbers of components and selected assets:

    - 65 simulated panels (1 to 5 factors, 20 to 1,000 assets, 40 to 600 months, 0 to 12 Newey-West lags);
    - 27 settings on Kenneth French's 100 and 25 portfolios and 49 industries with his five factors.

    Their code selects one asset more than its tuning parameter says. Five of the panels are in the test suite; aptests does not include the code.

    The cross-validation that chooses the two settings differs from theirs on purpose and is not part of this check. It takes consecutive instead of random blocks, and the fewest components within one standard error of the best.

**Simulated premia.** In the Giglio, Xiu and Zhang (2025) design `supervised_pca` had little bias, while `giglio_xiu` with four components was biased on value and on the weak factor.

??? note "Details: design and figures"

    Scenario (f): N = 1,000, T = 240, a market, size and value factor and a weak factor V, true premia 53.7, 21.7, 25.4 and 40.0 basis points, errors with autocorrelation 0.8. The paper does not state the size of the measurement error; here its standard deviation is half the factor's.

    Bias and RMSE in basis points, 10,000 samples, factors in the order above. The first row has four components from 100 assets each. The cross-validated row chooses both settings, also in 10,000 samples.

    | Estimator | Bias | RMSE |
    |---|---|---|
    | `supervised_pca`, four components | -0.2, -0.1, -4.8, -4.6 | 26.2, 19.8, 20.9, 14.7 |
    | the paper's, cross-validation | 0.7, 0.2, -3.3, -3.4 | 29.7, 20.1, 19.7, 14.6 |
    | `supervised_pca`, cross-validation | -0.2, 0.0, -3.3, -3.0 | 26.3, 20.0, 21.0, 14.9 |

    With cross-validation, 4.56 components were chosen on average.

    With four components, `giglio_xiu` had a bias of -35.0 and -34.3 on value and V (the paper's PCA: -36.3 and -35.5).

    Rejections of the true premia by the t-tests at the 5% level:

    | Setting | Rejections |
    |---|---|
    | four components | 4.9%, 5.5%, 7.0%, 9.1% |
    | four components, errors without autocorrelation | 4.9%, 5.1%, 5.1%, 5.5% |
    | both settings by cross-validation | 5.0%, 5.6%, 7.1%, 8.8% |

    The Monte Carlo standard error of the first row is 0.2 to 0.3 points.

### Fan-Liao-Yao

**Formulas.** With `small_sample=False`, `fan_liao_yao` agrees with the paper's section 4 formulas written out. The default agrees with the package's own corrected formulas written out.

??? note "Details: what was compared"

    With `small_sample=False`, the comparison covers OLS alphas, the screen, \(J_0\), the residual correlations thresholded soft and hard, and \(J_{wald}\). Agreement is to `1e-10`, at `threshold_c` 0.5, 1 and 3.

    The default is corrected for the sample size.

**The authors' code.** It departs from the paper in five ways; with these undone, aptests and the code agree.

??? note "Details: the five departures"

    The replication files (Econometrica supplement, `sim_nondiag.m`) were run in MATLAB R2026b on 160 panels shared with aptests.

    - The residual covariance is divided by T − 4.
    - The correlations are thresholded at \(1.5 (1/\sqrt{N} + \sqrt{\log N / T})\), and not at all with few assets.
    - \(J_{wald}\) is centred and scaled with Pesaran and Yamagata's finite-sample mean and variance (with their average squared correlation).
    - The screen is multiplied by 1.06 and leaves out the paper's \(a\).
    - \(J_0\) has no factor \(\sqrt N\).

    With these five undone, agreement is to `1e-10` on every panel. Three panels are in the test suite; the code is not included.

    The script also simulates another design than the paper describes. Its residuals are in blocks of five assets with weak correlations (each depends on the three before it with coefficients N(0, 0.1²)). The paper has blocks of four with one correlation from U[0, 0.5].

**Published sizes.** The published sizes are those of the corrected code in its own design, not of the printed formulas.

??? note "Details: code against printed formulas"

    In the script's design at T = 300, N = 500, the authors' code rejects a true null 5.3% (\(J_{wald}\)) and 5.6% (J) of the time in 2,000 samples. The paper's Table II (Econometrica 2015; the arXiv version has other figures) has 5.0% and 5.2%.

    Rejections on the same 4,000 samples of that design:

    | Version | \(J_{wald}\), J |
    |---|---|
    | the authors' code | 5.4% and 5.7% |
    | the paper's formulas | 10.2% and 11.1% |

    In the design that the paper describes, the formulas reject 3.6% and 4.9% (table in the box on size in the paper's design). `scripts/fan_liao_yao_reference.py` repeats all of this with your own copy of their files.

**The correction in aptests.** The default is neither the paper's formulas nor the authors' code, and is corrected for the sample size.

??? note "Details: what the default changes"

    - The residual covariance is divided by \(T - K - 1\).
    - \(J_{wald}\) is centred and scaled with the mean and variance of squared t-statistics.
    - The correlations are thresholded at \(1.5 \sqrt{\log N / T}\).
    - The screen is raised where \(\log(\log T)\sqrt{\log N}\) would let more than 1% of true models through.

    The p-value of \(J_{wald}\) is from a chi-square distribution scaled to the same mean and variance.

    The authors' J rejected a true null 27% of the time in 4,000 samples of their design at T = 60, N = 200. The version here rejects 6% in the paper's design (next box).

??? note "Details: size in the paper's design"

    Rejection rates at 5% of a true null, 4,000 samples (standard error at most 0.8 points). The design is that of the paper's section 6.1, with its Table 1 calibration of the three Fama-French factors. Residuals are correlated in blocks of 4 (equicorrelation drawn from U[0, 0.5]) or uncorrelated (`fan_liao_yao_rates`):

    | T | N | Residuals | J | \(J_{wald}\) | J, the paper's formulas | \(J_{wald}\), the paper's formulas | `pesaran_yamagata` |
    |---|---|---|---|---|---|---|---|
    | 60 | 200 | blocks | 6.2% | 5.5% | 51.0% | 27.2% | 6.8% |
    | 120 | 300 | blocks | 4.8% | 3.7% | 18.2% | 11.2% | 6.0% |
    | 300 | 500 | blocks | 2.4% | 1.2% | 4.9% | 3.6% | 5.0% |
    | 300 | 1000 | blocks | 1.3% | 0.7% | 4.2% | 3.6% | 5.8% |
    | 500 | 500 | blocks | 1.6% | 1.3% | 2.9% | 2.6% | 5.3% |
    | 500 | 1000 | blocks | 0.8% | 0.6% | 2.2% | 2.0% | 5.2% |
    | 60 | 200 | uncorrelated | 5.6% | 4.8% | 57.7% | 36.7% | 5.4% |
    | 120 | 300 | uncorrelated | 6.3% | 5.4% | 26.1% | 19.8% | 5.7% |
    | 300 | 500 | uncorrelated | 5.6% | 4.6% | 12.0% | 11.2% | 5.2% |
    | 500 | 500 | uncorrelated | 5.2% | 4.9% | 8.8% | 8.5% | 5.5% |
    | 500 | 1000 | uncorrelated | 5.0% | 4.9% | 10.0% | 9.9% | 5.0% |

**Power.** The correction costs power: the screen helps with a few large alphas, and `pesaran_yamagata` has more with many small ones.

??? note "Details: sparse and weak alternatives"

    Part of the loss arises because the paper's formulas owe some of their power to rejecting too often. Residuals are in blocks. The sparse alternative is alpha 0.3 for the first N/T assets. The weak one is \(\sqrt{\log N / T}\) for the first \(N^{0.4}\).

    | T | N | Sparse: J | the paper's J | `pesaran_yamagata` | nothing screened | Weak: J | the paper's J | `pesaran_yamagata` |
    |---|---|---|---|---|---|---|---|---|
    | 300 | 500 | 79.4% | 81.5% | 18.5% | 21.5% | 51.6% | 60.6% | 63.5% |
    | 300 | 1000 | 90.9% | 92.2% | 45.3% | 9.5% | 39.7% | 48.8% | 61.7% |
    | 500 | 500 | 98.5% | 98.8% | 34.2% | 1.7% | 43.8% | 50.6% | 62.5% |
    | 500 | 1000 | 99.2% | 99.4% | 53.7% | 0.9% | 26.7% | 34.7% | 62.5% |

    With a few large alphas the screen adds the power that the quadratic tests lack. Under the null an alpha passed the screen in 0.1% to 1.2% of samples.

**Returns that are not normal.** J stayed near 5% with fat tails or common volatility. With residuals resampled from French's portfolios it over-rejected at 60 months; at longer lengths the rates ranged from 3.7% to 8.3%.

??? note "Details: fat tails and resampled months"

    With t-distributed errors (4 or 5 degrees of freedom) or volatility that moves in common, J rejected a true null 4.2% to 5.8% of the time. That run had T = 60, 120 and 300 with 100, 300 and 500 assets (2,000 to 4,000 samples).

    The other run drew factors and residuals separately from the months of Kenneth French's data. It used his 25 size and book-to-market with 17 industry portfolios, and his 96 size and book-to-market portfolios without gaps. There were three and five factors, 2,000 samples each.

    | T | J | `pesaran_yamagata` |
    |---|---|---|
    | 60 | 9.0% to 11.2% | 9.0% to 10.8% |
    | 120, 300 and 600 | 3.7% to 8.3% | 6.4% to 9.7% |

    These residuals are correlated across many pairs of portfolios, against the assumption of both tests.

**Returns like French's portfolios.** The robust tests over-reject badly when N is close to T; where `grs` can run it is the one to use.

!!! warning

    With turbulent months, 95 portfolios and 120 months, the defaults of the robust tests reject a true model 12% to 26% of the time at the 5% level. Their correction for the number of periods falls short.

??? note "Details: all tests on French-like returns"

    The returns resemble French's 25 and 100 size and book-to-market portfolios from July 1963 to December 2025 (95 of the 100 have no gaps). They have the portfolios' betas and residual covariance, French's months of factors, residuals with fat tails and volatility that moves in common, and alphas of zero.

    There are 5,000 samples each, and the ranges are over the three- and the five-factor model (`french_portfolio_rates`). Rejections at 5%, the defaults unless stated:

    | N | T | `grs` | `pesaran_yamagata` | as in the paper | `fan_liao_yao` | as in the paper | `grs(robust=True)` | as published | `sdf_gmm` | as published |
    |---|---|---|---|---|---|---|---|---|---|---|
    | 25 | 60 | 4% to 5% | 7% to 8% | 8% to 9% | 6% to 7% | 32% to 37% | 10% to 16% | 80% to 88% | 8% to 9% | 62% to 63% |
    | 25 | 120 | 5% | 6% | 7% to 8% | 5% to 6% | 16% to 19% | 7% to 10% | 37% to 47% | 6% to 7% | 26% to 28% |
    | 25 | 750 | 6% | 5% to 6% | 7% | 4% to 5% | 6% to 7% | 6% | 8% to 9% | 5% to 6% | 7% |
    | 95 | 60 | cannot run | 10% to 12% | 11% to 12% | 10% to 12% | 43% to 52% | cannot run | cannot run | cannot run | cannot run |
    | 95 | 120 | 5% to 6% | 8% to 10% | 9% to 11% | 8% to 9% | 19% to 25% | 13% to 26% | 100% | 12% to 17% | 100% |
    | 95 | 750 | 5% to 6% | 6% | 6% to 7% | 3% to 4% | 5% to 6% | 7% to 11% | 36% to 43% | 7% to 9% | 31% to 35% |

### Many alphas with hidden factors

**Written-out version.** `giglio_liao_xiu` equals a version written out asset by asset, and, without hidden factors, the published algorithms.

??? note "Details: what was compared"

    The asset-by-asset version (`tests/independent.py`) has weighted regressions, hidden factors from the eigenvectors of a weighted covariance, and the variance of each alpha from its derivative with respect to each return. Agreement is to `1e-7`, with 0, 1 and 3 hidden factors, traded and not.

    Without hidden factors it equals the algorithms of Giglio, Liao and Xiu (2021), also written out, to `1e-8`. These are Algorithms 5, 7 and 2, with the variance of their equation 18 and T - K - p - 1 degrees of freedom.

    With hidden factors it departs from the paper by its weights and by the correction for noise in the loadings. With 3,000 months and equal volatilities, the alphas and t-statistics of the two have correlations above 0.999.

    `small_sample=False` gives the test as the paper prints it, with the standard errors of its equation 20 and the normal distribution. It equals that version, also written out, to `1e-7`.

**The authors' code.** Without missing returns, the t-statistics are almost perfectly correlated with those of the authors' Python code.

??? note "Details: simulation code and false discovery rates"

    The authors' supplement has the Python code and settings of the simulations. They were run here and are not part of aptests.

    - Without missing returns, in 40 samples of 1,000 funds, the t-statistics have a correlation of 0.9998 with aptests', which are 1.5% smaller.
    - The two lists of about 65 funds differ by 3 names on average.
    - With `small_sample=False` the alphas equal theirs to `1e-13` of their spread. The t-statistics have the same correlation and are 1.3% larger, as their code adds the second term of equation 18 and assumes a constant volatility.

    The code screens out alphas below a third of the bound that the paper states. aptests keeps the bound of the paper, which finds a little less and names fewer wrong funds.

    With the authors' own factors, loadings, alphas and gaps (T = 240, N = 1,000, one hidden factor, about half of the returns missing in the second part), false discovery rate / power:

    | Bad, good funds | No gaps: aptests | Paper, column (e) | Gaps: aptests | Paper, (f) formula | Paper, (g) bootstrap |
    |---|---|---|---|---|---|
    | 10%, 10% | 4.5% / 62.8% | 5.6% / 65.5% | 4.7% / 44.9% | 8.4% / 49.9% | 5.6% / 42.7% |
    | 10%, 30% | 3.3% / 69.5% | 3.9% / 72.0% | 3.4% / 53.0% | 5.2% / 57.5% | 4.6% / 55.5% |

    There are 300 samples; months in which fewer than 20 of the funds had a return were left out. `scripts/giglio_liao_xiu_reference.py` repeats both comparisons with your own copy of their files.

**The same design with simulated factors.** With one factor hidden, 3.2% to 4.3% of the names were wrong, against 25% to 45% when the hidden factor was ignored.

??? note "Details: design and figures"

    T = 240, N = 1,000, five factors of which one may be hidden, alphas a mixture of zero, N(-2s, s²) and N(2s, s²). Two things differ from the paper:

    - The paper takes factors and loadings from hedge fund data; here they are normal.
    - s is chosen here so that the power with 10% bad and 10% good funds and all factors known is the paper's. The other figures are then a comparison.

    False discovery rate / power, 500 samples here and 1,000 in the paper (`giglio_liao_xiu_rates`):

    | Bad, good funds | All factors known | Paper, column (a) | One hidden | Paper, column (e) |
    |---|---|---|---|---|
    | 10%, 10% | 4.4% / 65.4% | 5.2% / 64.8% | 4.3% / 65.0% | 5.6% / 65.5% |
    | 10%, 30% | 3.2% / 73.8% | 3.7% / 71.3% | 3.2% / 73.3% | 3.9% / 72.0% |
    | 30%, 10% | 3.6% / 63.4% | 3.9% / 62.1% | 3.6% / 62.8% | 5.0% / 63.7% |

    With the hidden factor ignored, 25% to 45% of the names were wrong here and 5% to 8% in the paper, column (b): the hidden factor here has a larger premium. The figures here are also a little lower because of the degrees of freedom and the second variance term.

**Other designs.** `giglio_liao_xiu` kept wrong names at 4% to 6%, against up to 76% when hidden factors were ignored.

??? note "Details: six sample sizes"

    10% bad and 10% good funds, 1,000 samples; T = 60, 120, 240 and 600 with N = 200, and 120 and 240 with N = 50. Range of the share of wrong names over the six sizes:

    | Residuals and hidden factors | Hidden factors ignored | `giglio_liao_xiu` |
    |---|---|---|
    | nothing hidden | 4% to 5% | 4% to 5% |
    | one hidden factor | 13% to 73% | 4% to 5% |
    | two | 15% to 76% | 4% to 5% |
    | one a third as volatile | 7% to 32% | 4% to 6% |
    | one, with t(5) residuals and volatility that moves in common | 13% to 73% | 4% |

    The number of hidden factors was right in every sample with one or two, and for the weak one in 62% to 100%.

    One hidden factor too many changed the share of wrong names by at most 1.5 points. It cost 1 to 2 points of power with 200 funds and 2 to 5 with 50.

    In one sample the share can be far from its average: with N = 200 its standard deviation is about 6 points, and with N = 50 about 12.

**Autocorrelated returns, `lags=4`.** The aptests correction kept the share of wrong names near 5% in most designs. At 60 months it rose to 8.7% when half the funds had autocorrelation of 0.8.

??? note "Details: one hidden factor, N = 200"

    The correction is tested harder because it is aptests' own. It equals a version written fund by fund, with the variance of each sum as a quadratic form (`tests/independent.py`), to `1e-8`.

    Wrong names with one hidden factor and N = 200 (500 samples each, `smoothed_funds_rates`); "open and close" has funds that live for any 36 months or more:

    | Residuals | No lags | `lags=4`, T = 240 | T = 120 | T = 60 | Open and close, T = 240 | T = 120 |
    |---|---|---|---|---|---|---|
    | not autocorrelated | 4% to 5% | 4.1% | 4.1% | 4.2% | 3.9% | 4.3% |
    | autocorrelation 0.1 | 8% | 4.3% | 4.1% | 4.4% | 4.2% | 4.4% |
    | 0.2 | 13% to 14% | 4.4% | 4.5% | 4.7% | 4.5% | 4.4% |
    | 0.4 | 28% to 32% | 4.6% | 4.8% | 5.4% | 4.6% | 4.8% |
    | 0.6 | 47% to 51% | 4.8% | 5.4% | 7.1% | 4.9% | 5.8% |
    | between 0 and 0.6, by fund | 24% to 28% | 4.8% | 4.7% | 6.3% | 4.7% | 5.5% |
    | half the funds a moving average, weights 0.5, 0.3, 0.2 | 21% to 24% | 4.2% | 3.8% | 4.5% | 4.2% | 4.1% |
    | half white noise, half with 0.8 | 52% to 55% | 5.1% | 5.8% | **8.7%** | 5.5% | 6.5% |

    A test that knows every factor and the true variance ratio had 3% to 5% in these designs. With N = 1,000 and T = 240 the shares were 3.9% to 4.9%. Without autocorrelation `lags=4` changed the share of skilled funds found by less than 1 point.

    Ordinary Newey-West errors with 4 lags, one fund at a time, left 8% to 15% wrong at autocorrelations of 0.2 and 0.4 and T of 120 or more. Fixed-b p-values left 6% to 12% (200 samples or fewer).

**Smoothed whole returns.** When funds report a moving average of their whole returns, lags alone do not suffice.

??? note "Details: adding lagged factors"

    Half of the funds report a moving average of their whole returns, with weights 0.5, 0.3 and 0.2. Last month's factors then move this month's returns. Wrong names, by T and gaps:

    | T, gaps | No lags | `lags=4` | and the factors of the last two months |
    |---|---|---|---|
    | 240 | 28.5% | 10.2% | 4.6% |
    | 120 | 25.9% | 7.7% | 6.7% |
    | 60 | 23.4% | 7.7% | 8.8% |
    | 240, open and close | 32.8% | 10.2% | 7.5% |
    | 120, open and close | 26.6% | 7.6% | 8.1% |

**Weak hidden factors and unequal volatilities.** `giglio_liao_xiu` kept wrong names low in the unequal-volatility designs, but it usually missed the weak hidden factor in the last three designs.

??? note "Details: design and wrong names"

    The hidden factors are held by 5% or 20% of the funds each, with loadings N(0.5, 0.2²); Sharpe ratios are yearly (1,000 samples, `hard_funds_rates`). "As the paper prints it" is `small_sample=False`. Wrong names:

    | Hidden factors, volatility a month, Sharpe ratio | Funds | Every factor known | As the paper prints it | `giglio_liao_xiu` | Right number of hidden factors given |
    |---|---|---|---|---|---|
    | one, 2%, 0.5 | volatilities from 0.3% to 6%, T = 120, N = 500 | 4% | 11% | 5% | 5% |
    | one, 2%, 1.0 | the same | 4% | 20% | 5% | 5% |
    | three, 2%, 0.7 | the same | 5% | 29% | 5% | 5% |
    | one, 2%, 0.5 | volatility moves together, T = 120, N = 500 | 4% | 9% | 3% | 3% |
    | one, 2%, 1.0 | the same | 4% | 15% | 3% | 3% |
    | three, 2%, 0.7 | the same | 4% | 16% | 4% | 3% |
    | one held by 5%, 1.5%, 0.7 | ordinary, T = 240, N = 200 | 4% | 10% | **9%** | 5% |
    | one held by 5%, 1.5%, 1.4 | the same | 4% | 24% | **23%** | 10% |
    | one held by 20%, 1%, 1.4 | the same | 4% | 21% | **17%** | 7% |

    The better list costs 3 to 7 points of the skilled funds found in the first six rows and 1 to 3 in the others.

    With nothing unusual in the data (the six-size designs with N = 200) the test as printed named 9% to 10% wrong with 60 months, 6% to 7% with 120 and 5% to 6% with 240 or more (`giglio_liao_xiu_rates`).

    In the last three rows the factor is too weak to stand out and is mostly not counted. One more hidden factor than the default helps; an index of the style helps most.

**Skill that goes with a style.** Skill that goes with a hidden style's loadings is taken for premium, and no number of hidden factors changes that.

??? note "Details: wrong names and skilled funds found"

    400 funds, T = 240, a hidden style with loadings N(0, 0.4²), on which the skilled funds load by more (1,000 samples, `hard_funds_rates`). Wrong names / skilled funds found:

    | Skilled funds | Their loading on the style | Style among the factors | `giglio_liao_xiu` without it |
    |---|---|---|---|
    | 10% | as the others | 5% / 96% | 5% / 96% |
    | 10% | 0.4 more | 5% / 96% | 8% / 89% |
    | 10% | 0.8 more | 5% / 96% | **15% / 63%** |
    | 30% | as the others | 4% / 99% | 4% / 99% |
    | 30% | 0.4 more | 4% / 99% | **11% / 84%** |
    | 30% | 0.8 more | 4% / 99% | **21% / 46%** |

    The premium is estimated from the funds' own mean returns. Using the paper's estimates gave similar shares of wrong names and skilled funds found, within 1 or 2 points.

**Where else it fails.** Betas that change a lot over time, or many difficulties at once, can leave many wrong names.

!!! warning

    In one design with everything wrong at once (120 months, unequal and fat-tailed returns, hidden factors missed), 46% of the names were wrong. Do not trust the list when the data look like that.

??? note "Details: 120 other designs"

    These are single runs that `scripts/validation.py` does not repeat. The 120 designs (100 to 400 samples each) had t(3) returns, skewed alphas, clusters of related funds, share classes of one fund, 25 to 2,000 funds, up to 30 factors, daily data and funds that close after losses.

    The share of wrong names was that of the test given every factor, within sampling error, unless a hidden factor was too weak to be counted.

    Exceptions:

    - Betas that change much over time: 11%, and 10% given every factor.
    - Everything at once: 120 months, volatilities from 0.3% to 6% that also move together and by fund, t(5) returns, clusters, option-like payoffs and three hidden factors of which one was found. There 46% of the names were wrong, and 16% given every factor.

**Missing returns, `unbalanced=True`.** Given the hidden factors, the result agrees with one regression per fund on its own periods. The share of wrong names stayed low in the gap designs below.

??? note "Details: gaps and missing returns"

    The equality (`tests/independent.py`) is to `1e-8`, given the hidden factors; those are the same when they are estimated again, period by period, from their loadings. With one gap the t-statistics move by less than 0.002, and without any the result is the ordinary one.

    Wrong names with N = 200, one and two hidden factors, T = 120 and 240 (500 samples each):

    | Missing returns | Hidden factors ignored | `unbalanced=True` | One hidden factor too many |
    |---|---|---|---|
    | 30% at random | 20% to 41% | 4% | 4% |
    | funds open and close at any time, 24% to 30% | 21% to 42% | 4% to 5% | 4% to 5% |
    | half of the funds may close after a bad year, 10% to 19% | 22% to 44% | 4% | 4% |
    | four in five funds open halfway, 40% | 17% to 35% | 4% to 5% | 5% |

    The number of hidden factors was right in every sample. When most funds close after a bad year and 59% of the returns are missing, the default gave 3% to 4% and one hidden factor too many 4% (100 samples).

    A hidden factor a third as volatile was found in 72% to 100% of the samples with N = 200. It was found in 27% when few funds had returns in both halves of 120 months; 4% to 7% of the names were wrong.

**When the test refuses.** With fewer than 20 funds that have returns in both early and late periods, the test refuses.

??? note "Details: linking periods and odd panels"

    The hidden factors of the early and the late periods are linked by the funds that have returns in both. Before the refusal existed, 9% to 16% of the names were wrong with six such funds in 60.

    In 4,000 random panels with odd gaps, funds with very little noise and up to four hidden factors too many, every result was finite with t-statistics below 8, or the call was refused (`tests/test_multiple.py` has two such designs).

### A missing factor in the residuals

**The rule.** `fama_macbeth(...).missing_factor` and `advise` flag a missing factor with a conservative rule, not a 5% test.

??? note "Details: the rule and how often it fires"

    Both look at the eigenvalues of the residuals' correlation matrix, after dividing each period by its size. A factor is called missing when two things hold:

    - the largest eigenvalue is significant at 5% (Johnstone 2001, with the gamma approximation of the Tracy-Widom distribution of Chiani 2014);
    - one of the largest is over 1.5 times the next.

    The rule is aptests' own and combines published parts.

    How often it fired in 2,000 samples (500 for N = 500), with three factors in the model and residual standard deviations of 1% to 3% (`missing_factor_rates`), at T = 60 / 120 / 240 / 600. The last column is the robust `pesaran_cd` over the same T (lowest and highest over N):

    | Residuals | N = 10 | N = 25 | N = 100 | N = 500 | `pesaran_cd` |
    |---|---|---|---|---|---|
    | independent | 0% | 0% | 0% | 0% | 4% to 6% |
    | t(5), volatility that moves in common | 0% | 0% | 0% | 0% | 4% to 7% |
    | autocorrelated, 0.5 | 1.5 / 0.2 / 0 / 0% | 0.4 / 0 / 0 / 0% | 0% | 0% | 10% to 15% |
    | a missing factor, loadings N(0, 0.5²) | 53 / 68 / 79 / 87% | 96 / 100 / 100 / 100% | 100% | 100% | 15% to 64% |
    | a weak one, loadings N(0, 0.25²) | 2 / 4 / 6 / 9% | 14 / 31 / 57 / 83% | 85 / 100 / 100 / 100% | 100% | 6% to 24% |

**A priced missing factor.** The rule fired every time, while `fama_macbeth` was badly biased and `giglio_xiu` was not.

??? note "Details: estimates and coverage"

    The missing factor is priced (0.5% a month) and its loadings are related to the betas of the factor in the model (true premium 0.20%, N = 100, T = 600).

    | Estimator | Average estimate | 95% interval holds the true premium |
    |---|---|---|
    | `fama_macbeth` | 0.50% | 61% (misspecification-robust interval) |
    | `giglio_xiu` | 0.21% | 94.9% |

### Assumptions that real returns break

`unstated_assumptions` (2,000 samples) measures what some docstrings say about assumptions that real returns break.

??? note "Details: what is measured"

    The docstrings are those of `pesaran_cd`, `four_split`, `fan_liao_yao` and `fama_macbeth`. The cases are volatility that moves in common, a missing factor with a premium, a missing factor without one, and a factor measured with noise.

### Four-split estimator

**Written-out version.** `four_split` equals the paper's section 5.2 written out step by step.

??? note "Details: what was compared"

    The steps are betas by OLS in each block, two-stage least squares through the projection matrix, and the covariance of step 5. Agreement is to `1e-9`, with one to three factors, zero to two missing factors and 0 or 3 lags.

**Missing factor of growing strength.** The four-split's absolute bias and spread stay nearly flat and its intervals keep their coverage, while the two-pass absolute bias and spread grow.

??? note "Details: the section 7.1 design"

    The design is calibrated, as theirs, to Kenneth French's 100 size and book-to-market portfolios, the three Fama-French factors and momentum, downloaded at run time. The paper does not give its sample, so the 504 months from January 1975 to December 2016 are used.

    In this 504-month sample the four principal components have strengths 2,641, 228, 106 and 46; the paper reports 2,816, 239, 113 and 50. For the momentum premium, over 100 draws of the factors times 100 of the loadings at each strength of the missing factor (`four_split_rates`):

    | Strength of the missing factor | Two-pass absolute bias | Four-split absolute bias | Two-pass standard deviation | Four-split standard deviation | Two-pass coverage | Four-split coverage |
    |---|---|---|---|---|---|---|
    | 0 | 0.160 | 0.162 | 0.211 | 0.221 | 95.8% | 95.4% |
    | 46 | 0.162 | 0.162 | 0.213 | 0.222 | 96.2% | 95.6% |
    | 185 | 0.178 | 0.161 | 0.234 | 0.226 | 97.0% | 95.4% |
    | 417 | 0.225 | 0.162 | 0.294 | 0.234 | 97.1% | 95.1% |
    | 742 | 0.292 | 0.165 | 0.385 | 0.243 | 97.2% | 94.4% |
    | 1,159 | 0.373 | 0.170 | 0.489 | 0.250 | 97.0% | 93.9% |

    This matches their Figure 1 for bias and spread.

**Two-pass coverage.** The paper's loss of two-pass coverage was not reproduced from the design as described, but appears under their Corollary 3.

??? note "Details: both settings"

    Unlike their figure, the two-pass intervals here also kept their coverage (95.8% to 97.2% over all strengths). The paper has it fall to about 60% at the strength of SMB.

    The setting of their Corollary 3 is a weak factor (betas of standard deviation 0.05, premium 0.5) and a strong missing factor whose loadings are related to its betas, T = 480, N = 200. In 10,000 samples (`four_split_coverage`):

    | Intervals | Cover the true premium |
    |---|---|
    | Fama-MacBeth, Shanken errors | 42.4% |
    | four-split | 93.1% |

**`giglio_xiu` in the growing-strength simulation.** Its estimate does not move with the missing factor, but it is biased throughout.

??? note "Details: bias and number of factors"

    With its default number of latent factors, `giglio_xiu` had an absolute bias of 0.19 and coverage of 89.2% to 89.7% at every strength. The missing factor is one of the latent factors it estimates, so its estimate does not move with it, but it is biased by -0.16 throughout.

    With 5, 6 or 8 latent factors fixed, on the same 10,000 samples, the bias was the same (-0.159 to -0.162), so it does not come from the number of factors chosen.

    Its absolute bias is below the two-pass one from strength 417 on and above the four-split one at every strength.

**The paper's traded-premia test.** The test rejects far too often when traded factors' premia equal their means, so it was left out.

??? note "Details: the paper's test against `traded_premia_test`"

    The test (end of their section 6) asks whether traded factors' premia equal their means. It divides by the first term of \(\hat\Sigma_{4S}\) alone.

    On the 10,000 samples at each strength, with every factor's premium equal to its mean, at the 5% level:

    - The paper's test rejected 50% to 62% of the time, rising with the missing factor.
    - `traded_premia_test` with 199 bootstrap draws, factor by factor, rejected 2.5% to 4.5% of the time, averaged over the four factors.

    The cause is the variance. The first term treats the assets' pricing errors as independent. The common part the proxy does not absorb made the spread of the premia minus the means two to four times its estimate.

    A second design (`four_split_traded_rates`, 10,000 samples) has three traded factors, T = 504, N = 100, betas drawn once and errors with standard deviation 2%. The third row adds a missing factor in the errors, unpriced, whose loadings are related to the first beta.

    Size is averaged over the three factors; power is for the first factor's premium 0.2% a month above its mean. Rejection rates at 5%:

    | Design | `traded_premia_test` size | `traded_premia_test` power | Paper's test size |
    |---|---|---|---|
    | Nothing missing, `n_missing=0` | 5.2% | 100% | 7.8% |
    | Nothing missing, `n_missing=1` | 3.7% | 100% | 4.4% |
    | Missing factor, `n_missing=1` | 2.1% | 93.6% | 23.9% |

### Omitted-factor check

**Computation.** `omitted_factor_check` equals the two portfolios computed by hand from the first half of the sample. The portfolio of latent factors also equals the one from the authors' MATLAB code.

**Rates.** A significantly higher Sharpe ratio for the latent-factor portfolio is evidence of a missing factor. A significantly higher Sharpe ratio for the model-factor portfolio is only weak evidence about the test assets.

!!! warning

    Set `lags` when the errors are autocorrelated.

??? note "Details: rejection rates"

    10,000 samples in the design of the supervised PCA simulation, with traded factors (N = 300, T = 480, so 240 periods for each half). The Monte Carlo standard error is at most 0.5 points. Tests are one-sided at 5%:

    | Model | Errors | `lags` | Latent factors' ratio significantly higher | Model's ratio significantly higher |
    |---|---|---|---|---|
    | All four factors (right) | independent | 0 | 0.9% | 26.8% |
    | V missing | independent | 0 | 42.1% | 0.5% |
    | Market only | independent | 0 | 24.7% | 4.6% |
    | All four, no asset loads on V | independent | 0 | 0.2% | 59.3% |
    | All four factors (right) | autocorrelation 0.8 | 0 | 14.3% | 43.2% |
    | All four factors (right) | autocorrelation 0.8 | 12 | 4.8% | 23.1% |
    | V missing | autocorrelation 0.8 | 12 | 22.9% | 4.5% |

    `scripts/validation.py` (`spca_premia`, `omitted_factor_rates`) produces the figures of the Supervised PCA simulation and of this check.

## Simulation: more assets than periods

`pesaran_yamagata` assumes weakly correlated errors and rejects too often when a correlation is common to all assets.

??? note "Details: size and power"

    Rejection rates of `pesaran_yamagata` at 5% in a three-factor design with T = 60 and N = 200, 10,000 samples (`alpha_and_beta_rates`):

    | Correlation of the errors | Size | Power |
    |---|---|---|
    | 0.5 to the power of the distance between assets (local) | 7.1% | 99.7% |
    | 0.2 between all assets | 16.9% | 97.1% |

    A correlation common to all assets is in effect a factor that the model leaves out.

## Published tests and the defaults

Most tests here rest on limits for long samples. By default aptests takes their p-values from distributions made for short ones: the fixed-b distribution (without lags, Hotelling's \(T^2\)) or a bootstrap.

The table shows how often each version rejects a true null at the 5% level, published / default.

??? note "Details: design of the table"

    5,000 samples of normal returns that are independent over time, with one factor (`small_sample_defaults`). `rank_test` and `beta_test` are given a useless factor, and the bootstraps make 199 draws. In the column with 3 lags the tests allow for autocorrelation that is not there.

| Function | N = 25, T = 120 | T = 240 | T = 600 | T = 240, 3 lags | N = 95, T = 120 | T = 240 |
|---|---|---|---|---|---|---|
| `grs(robust=True)` | 31% / 5.9% | 15% / 5.9% | 7.8% / 5.1% | 39% / 6.0% | 100% / 8.1% | 95% / 7.5% |
| `csrt(robust=True)` | 26% / 5.5% | 13% / 5.7% | 7.3% / 5.1% | 33% / 5.4% | 100% / 3.2% | 94% / 6.2% |
| `sdf_gmm` | 27% / 6.0% | 14% / 5.8% | 7.4% / 5.1% | 33% / 5.6% | 100% / 8.4% | 94% / 7.7% |
| `premia_test(method="ar")` | 26% / 5.7% | 14% / 5.7% | 7.4% / 5.0% | 35% / 5.6% | 100% / 6.6% | 94% / 7.1% |
| `rank_test` | 68% / 5.4% | 34% / 4.6% | 15% / 4.8% | 57% / 5.3% | 100% / 12.3% | 100% / 6.0% |
| `beta_test(robust=True)` | 71% / 5.7% | 36% / 4.8% | 15% / 4.9% | 61% / 5.5% | 100% / 12.7% | 100% / 6.2% |
| `hj_distance` | 25% / 1.9% | 13% / 3.9% | 7.4% / 4.3% | 11% / 3.2% | refused | 92% / 0.0% |

### Several factors

The table above is for one factor. With several factors and few months, the robust tests reject a true null more often, also by default. The F tests and `csrt` do not.

| Months | Factors | `grs` | `csrt` | `grs(robust=True)` | `csrt(robust=True)` | `sdf_gmm` | `huberman_kandel` | `huberman_kandel(robust=True)` |
|---|---|---|---|---|---|---|---|---|
| 60 | 1 | 5.1% | 5.0% | 7.4% | 5.6% | 7.0% | 5.3% | 19.0% |
| 60 | 6 | 5.3% | 5.1% | 21.0% | 6.4% | 14.5% | 5.1% | 0.3% |
| 80 | 6 | 4.9% | 5.0% | 15.3% | 7.0% | 11.1% | 5.1% | 20.1% |
| 120 | 6 | 4.8% | 5.2% | 11.0% | 7.0% | 9.1% | 5.2% | 22.4% |
| 240 | 6 | 5.1% | 4.4% | 6.9% | 5.2% | 5.8% | 4.9% | 13.5% |

The robust `huberman_kandel` needs more than 2N + K months. Just above that limit, as with 60 months and six factors, it hardly ever rejects.

??? note "Details: design and power"

    10,000 samples of normal returns that are independent over time, 25 assets, tests at the 5% level (`several_factors_size`).

    When the alphas of the funds had a standard deviation of 1% a month, `huberman_kandel(robust=True)` rejected 44% of the time with 60 months and six factors, and the F test always.

### Limits

Two limits remain:

- `hj_distance` is cautious with many assets and has little power there.
- Real months are not like these. On returns resembling French's portfolios, `grs(robust=True)` and `sdf_gmm` still reject far too often when N is close to T.

??? note "Details: rates on French-like returns"

    Volatility in these returns moves in common (see the Fan-Liao-Yao box on French-like returns). `grs(robust=True)` and `sdf_gmm` rejected:

    | Portfolios | Months | Rejections |
    |---|---|---|
    | 25 | 120 | 6% to 10% |
    | 95 | 120 | 12% to 26% |
