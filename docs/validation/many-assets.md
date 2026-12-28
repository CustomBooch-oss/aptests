# Many test assets

- **Giglio-Xiu.** `giglio_xiu` equals Thimme's implementation of the three-pass estimator (method 3.06) to about `1e-14` on two panels of 30 assets, at 0 and 3 lags: the premia, their standard errors, the cross-sectional R-squared and the chosen number of latent factors. His code needs one run-time fix under NumPy 2 (a length-1 array stored in a scalar slot). In simulations with omitted factors its intervals cover the true premium.
- **Supervised PCA.** `supervised_pca` equals a direct implementation of the paper's Algorithm 3 (full singular value decompositions) and of the covariance of its Theorem 2 to `1e-9`, and with every asset selected it extracts the ordinary principal components. The premia, their variances and the SDF weights also equal, to `1e-9` of the largest, those of the authors' own MATLAB code (`SPCA_cv.m`, run in MATLAB R2026b) on 65 simulated panels (1 to 5 factors, 20 to 1,000 assets, 40 to 600 months, 0 to 12 Newey-West lags) and in 27 settings on Kenneth French's 100 and 25 portfolios and 49 industries with his five factors, given the same numbers of components and selected assets; their code selects one asset more than its tuning parameter says. Five of the panels are in the test suite; aptests does not include the code. The cross-validation that chooses the two settings differs from theirs on purpose (consecutive instead of random blocks, and the fewest components within one standard error of the best) and is not part of this check. The simulations use scenario (f) of Giglio, Xiu and Zhang (2025): N = 1,000, T = 240, a market, size and value factor and a weak factor V, true premia 53.7, 21.7, 25.4 and 40.0 basis points, errors with autocorrelation 0.8. The paper does not state the size of the measurement error; here its standard deviation is half the factor's. With four components from 100 assets each, in 10,000 samples the bias was -0.2, -0.1, -4.8 and -4.6 basis points and the RMSE 26.2, 19.8, 20.9 and 14.7 (theirs, with cross-validation: bias 0.7, 0.2, -3.3 and -3.4, RMSE 29.7, 20.1, 19.7 and 14.6). `giglio_xiu` with four components had a bias of -35.0 and -34.3 on value and V (their PCA: -36.3 and -35.5). At the 5% level the t-tests rejected the true premia 4.9%, 5.5%, 7.0% and 9.1% of the time (Monte Carlo standard error 0.2 to 0.3 points); without autocorrelation, 4.9%, 5.1%, 5.1% and 5.5%. With both settings chosen by cross-validation, also in 10,000 samples, 4.56 components were chosen on average, the bias was -0.2, 0.0, -3.3 and -3.0 basis points, the RMSE 26.3, 20.0, 21.0 and 14.9, and the rejection rates 5.0%, 5.6%, 7.1% and 8.8%.
- **Fan-Liao-Yao.** With `small_sample=False`, `fan_liao_yao` equals the paper's section 4 formulas written out (OLS alphas, the screen, \(J_0\), the residual correlations thresholded soft and hard, \(J_{wald}\)) to `1e-10`, at `threshold_c` 0.5, 1 and 3; the default, corrected for the sample size, equals its own formulas written out.

    **The authors' code.** Their replication files (Econometrica supplement, `sim_nondiag.m`) were run in MATLAB R2026b on 160 panels shared with aptests. The code departs from the paper in five ways: the residual covariance is divided by T − 4; the correlations are thresholded at \(1.5 (1/\sqrt{N} + \sqrt{\log N / T})\), and not at all with few assets; \(J_{wald}\) is centred and scaled with Pesaran and Yamagata's finite-sample mean and variance (with their average squared correlation); the screen is multiplied by 1.06 and leaves out the paper's \(a\); and \(J_0\) has no factor \(\sqrt N\). With these five undone, aptests and the code agree to `1e-10` on every panel (three are in the test suite; the code is not included). The script also simulates another design than the paper describes: residuals in blocks of five assets with weak correlations (each depends on the three before it with coefficients N(0, 0.1²)), instead of blocks of four with one correlation from U[0, 0.5].

    In the script's design at T = 300, N = 500, it rejects a true null 5.3% (\(J_{wald}\)) and 5.6% (J) of the time in 2,000 samples, close to the 5.0% and 5.2% of the paper's Table II (Econometrica 2015; the arXiv version has other figures). On the same 4,000 samples of that design the code rejects 5.4% and 5.7% and the paper's formulas 10.2% and 11.1%. The published sizes are therefore those of the corrected code in its own design, not of the printed formulas; in the design that the paper describes the formulas reject 3.6% and 4.9% (table below). `scripts/fan_liao_yao_reference.py` repeats all of this with your own copy of their files.

    **The correction in aptests.** By default the residual covariance is divided by \(T - K - 1\), \(J_{wald}\) is centred and scaled with the mean and variance of squared t-statistics, the correlations are thresholded at \(1.5 \sqrt{\log N / T}\), and the screen is raised where \(\log(\log T)\sqrt{\log N}\) would let more than 1% of true models through. The p-value of \(J_{wald}\) is from a chi-square distribution scaled to the same mean and variance. It is not the authors' code either, whose J rejected a true null 27% of the time in 4,000 samples of their design at T = 60, N = 200; the version here rejects 6% in the design below.

    Rejection rates at 5% in 4,000 samples (standard error at most 0.8 points) of the design in the paper's section 6.1, with the paper's Table 1 calibration of the three Fama-French factors, for a true null. The residuals are correlated in blocks of 4 (equicorrelation drawn from U[0, 0.5]) or uncorrelated (`fan_liao_yao_rates`):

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

    The correction costs power, in part because the paper's formulas owe some of theirs to rejecting too often. With residuals in blocks, a sparse alternative (alpha 0.3 for the first N/T assets) and a weak one (\(\sqrt{\log N / T}\) for the first \(N^{0.4}\)):

    | T | N | Sparse: J | the paper's J | `pesaran_yamagata` | nothing screened | Weak: J | the paper's J | `pesaran_yamagata` |
    |---|---|---|---|---|---|---|---|---|
    | 300 | 500 | 79.4% | 81.5% | 18.5% | 21.5% | 51.6% | 60.6% | 63.5% |
    | 300 | 1000 | 90.9% | 92.2% | 45.3% | 9.5% | 39.7% | 48.8% | 61.7% |
    | 500 | 500 | 98.5% | 98.8% | 34.2% | 1.7% | 43.8% | 50.6% | 62.5% |
    | 500 | 1000 | 99.2% | 99.4% | 53.7% | 0.9% | 26.7% | 34.7% | 62.5% |

    With a few large alphas the screen adds the power that the quadratic tests lack; with many small ones `pesaran_yamagata` has more. Under the null an alpha passed the screen in 0.1% to 1.2% of samples.

    **Returns that are not normal.** With t-distributed errors (4 or 5 degrees of freedom) or volatility that moves in common, J rejected a true null 4.2% to 5.8% of the time for T = 60, 120 and 300 with 100, 300 and 500 assets (2,000 to 4,000 samples). With factors and residuals drawn separately from the months of Kenneth French's data (his 25 size and book-to-market with 17 industry portfolios, and his 96 size and book-to-market portfolios without gaps; three and five factors, 2,000 samples each), it rejected 9.0% to 11.2% at T = 60 and 3.7% to 8.3% at T = 120, 300 and 600; `pesaran_yamagata` rejected 9.0% to 10.8% and 6.4% to 9.7%. These residuals are correlated across many pairs of portfolios, against the assumption of both tests.

    The next table is for returns made to resemble his 25 and 100 size and book-to-market portfolios from July 1963 to December 2025 (95 of the 100 have no gaps): their betas and residual covariance, his months of factors, residuals with fat tails and volatility that moves in common, and alphas of zero (5,000 samples each; the ranges are over the three- and the five-factor model; `french_portfolio_rates`). Rejections at 5%, the defaults unless stated:

    | N | T | `grs` | `pesaran_yamagata` | as in the paper | `fan_liao_yao` | as in the paper | `grs(robust=True)` | as published | `sdf_gmm` | as published |
    |---|---|---|---|---|---|---|---|---|---|---|
    | 25 | 60 | 4% to 5% | 7% to 8% | 8% to 9% | 6% to 7% | 32% to 37% | 15% to 28% | 80% to 88% | 12% to 17% | 62% to 63% |
    | 25 | 120 | 5% | 6% | 7% to 8% | 5% to 6% | 16% to 19% | 9% to 14% | 37% to 47% | 8% to 9% | 26% to 28% |
    | 25 | 750 | 6% | 5% to 6% | 7% | 4% to 5% | 6% to 7% | 6% to 7% | 8% to 9% | 5% to 6% | 7% |
    | 95 | 60 | cannot run | 10% to 12% | 11% to 12% | 10% to 12% | 43% to 52% | cannot run | cannot run | cannot run | cannot run |
    | 95 | 120 | 5% to 6% | 8% to 10% | 9% to 11% | 8% to 9% | 19% to 25% | 25% to 52% | 100% | 21% to 37% | 100% |
    | 95 | 750 | 5% to 6% | 6% | 6% to 7% | 3% to 4% | 5% to 6% | 8% to 12% | 36% to 43% | 7% to 10% | 31% to 35% |

    The defaults of the robust tests are corrected for the number of periods, but with turbulent months and N close to T the correction falls well short: with 95 portfolios and 120 months they reject a true model 21% to 52% of the time. Where `grs` can run it is the one to use here.
- **Many alphas with hidden factors.** `giglio_liao_xiu` equals a version written out asset by asset (`tests/independent.py`: weighted regressions, the hidden factors from the eigenvectors of a weighted covariance, the variance of each alpha from its derivative with respect to each return) to `1e-7`, with 0, 1 and 3 hidden factors, traded and not. Without hidden factors it equals the algorithms of Giglio, Liao and Xiu (2021), also written out (Algorithms 5, 7 and 2, with the variance of their equation 18 and T - K - p - 1 degrees of freedom), to `1e-8`. With them it departs from the paper by its weights and by the correction for noise in the loadings; with 3,000 months and equal volatilities the alphas and t-statistics of the two have correlations above 0.999. `small_sample=False` gives the test as the paper prints it, with the standard errors of its equation 20 and the normal distribution, and equals that version, also written out, to `1e-7`.

    **The authors' code.** Their supplement has the Python code and settings of the simulations. They were run here and are not part of aptests. Without missing returns, in 40 samples of 1,000 funds, the t-statistics have a correlation of 0.9998 with aptests', which are 1.5% smaller; the two lists of about 65 funds differ by 3 names on average. With `small_sample=False` the alphas equal theirs to `1e-13` of their spread and the t-statistics have the same correlation, 1.3% larger, as their code adds the second term of equation 18 and assumes a constant volatility. The code screens out alphas below a third of the bound that the paper states. aptests keeps the bound of the paper, which finds a little less and names fewer wrong funds. With the authors' own factors, loadings, alphas and gaps (T = 240, N = 1,000, one hidden factor, about half of the returns missing in the second part), false discovery rate / power:

    | Bad, good funds | No gaps: aptests | Paper, column (e) | Gaps: aptests | Paper, (f) formula | Paper, (g) bootstrap |
    |---|---|---|---|---|---|
    | 10%, 10% | 4.5% / 62.8% | 5.6% / 65.5% | 4.7% / 44.9% | 8.4% / 49.9% | 5.6% / 42.7% |
    | 10%, 30% | 3.3% / 69.5% | 3.9% / 72.0% | 3.4% / 53.0% | 5.2% / 57.5% | 4.6% / 55.5% |

    With 300 samples; months in which fewer than 20 of the funds had a return were left out. `scripts/giglio_liao_xiu_reference.py` repeats both comparisons with your own copy of their files.

    **The same design with simulated factors.** T = 240, N = 1,000, five factors of which one may be hidden, alphas a mixture of zero, N(-2s, s²) and N(2s, s²). Two things differ: the paper takes factors and loadings from hedge fund data, here they are normal; and s is chosen here so that the power with 10% bad and 10% good funds and all factors known is the paper's. The other figures are then a comparison. False discovery rate / power, 500 samples here and 1,000 there (`giglio_liao_xiu_rates`):

    | Bad, good funds | All factors known | Paper, column (a) | One hidden | Paper, column (e) |
    |---|---|---|---|---|
    | 10%, 10% | 4.4% / 65.4% | 5.2% / 64.8% | 4.3% / 65.0% | 5.6% / 65.5% |
    | 10%, 30% | 3.2% / 73.8% | 3.7% / 71.3% | 3.2% / 73.3% | 3.9% / 72.0% |
    | 30%, 10% | 3.6% / 63.4% | 3.9% / 62.1% | 3.6% / 62.8% | 5.0% / 63.7% |

    With the hidden factor ignored, 25% to 45% of the names were wrong here and 5% to 8% in the paper, column (b): the hidden factor here has a larger premium. The figures here are also a little lower because of the degrees of freedom and the second variance term.

    **Other designs** (10% bad and 10% good funds, 1,000 samples; T = 60, 120, 240 and 600 with N = 200, and 120 and 240 with N = 50). Range of the share of wrong names over the six sizes:

    | Residuals and hidden factors | Hidden factors ignored | `giglio_liao_xiu` |
    |---|---|---|
    | nothing hidden | 4% to 5% | 4% to 5% |
    | one hidden factor | 13% to 73% | 4% to 5% |
    | two | 15% to 76% | 4% to 5% |
    | one a third as volatile | 7% to 32% | 4% to 6% |
    | one, with t(5) residuals and volatility that moves in common | 13% to 73% | 4% |

    The number of hidden factors was right in every sample with one or two, and for the weak one in 62% to 100%. One hidden factor too many changed the share of wrong names by at most 1.5 points and cost 1 to 2 points of power with 200 funds and 2 to 5 with 50. In one sample the share can be far from its average: with N = 200 its standard deviation is about 6 points, and with N = 50 about 12.

    **Autocorrelated returns, `lags=4`.** The correction is aptests' own, so it is tested harder. It equals a version written fund by fund, with the variance of each sum as a quadratic form (`tests/independent.py`), to `1e-8`. Wrong names with one hidden factor and N = 200 (500 samples each, `smoothed_funds_rates`); "open and close" has funds that live for any 36 months or more:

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

    A test that knows every factor and the true variance ratio had 3% to 5% in these designs. With N = 1,000 and T = 240 the shares were 3.9% to 4.9%. Without autocorrelation `lags=4` changed the share of skilled funds found by less than 1 point. Ordinary Newey-West errors with 4 lags, one fund at a time, left 8% to 15% wrong at autocorrelations of 0.2 and 0.4 and T of 120 or more, and fixed-b p-values 6% to 12% (200 samples or fewer).

    When half of the funds report such a moving average of their whole returns, lags alone do not suffice, because last month's factors move this month's returns. Wrong names, by T and gaps:

    | T, gaps | No lags | `lags=4` | and the factors of the last two months |
    |---|---|---|---|
    | 240 | 28.5% | 10.2% | 4.6% |
    | 120 | 25.9% | 7.7% | 6.7% |
    | 60 | 23.4% | 7.7% | 8.8% |
    | 240, open and close | 32.8% | 10.2% | 7.5% |
    | 120, open and close | 26.6% | 7.6% | 8.1% |

    **Volatilities that differ, and hidden factors that are hard to see.** The hidden factors are held by 5% or 20% of the funds each, with loadings N(0.5, 0.2²); Sharpe ratios are yearly (1,000 samples, `hard_funds_rates`). "As the paper prints it" is `small_sample=False`. Wrong names:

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

    The better list costs 3 to 7 points of the skilled funds found in the first six rows and 1 to 3 in the others. With nothing unusual in the data (the designs above with N = 200) the test as printed named 9% to 10% wrong with 60 months, 6% to 7% with 120 and 5% to 6% with 240 or more (`giglio_liao_xiu_rates`). In the last three rows the factor is too weak to stand out and is mostly not counted: one more hidden factor than the default helps, an index of the style helps most.

    **Skill that goes with a style.** 400 funds, T = 240, a hidden style with loadings N(0, 0.4²), on which the skilled funds load by more (1,000 samples, `hard_funds_rates`). Wrong names / skilled funds found:

    | Skilled funds | Their loading on the style | Style among the factors | `giglio_liao_xiu` without it |
    |---|---|---|---|
    | 10% | as the others | 5% / 96% | 5% / 96% |
    | 10% | 0.4 more | 5% / 96% | 8% / 89% |
    | 10% | 0.8 more | 5% / 96% | **15% / 63%** |
    | 30% | as the others | 4% / 99% | 4% / 99% |
    | 30% | 0.4 more | 4% / 99% | **11% / 84%** |
    | 30% | 0.8 more | 4% / 99% | **21% / 46%** |

    The premium is estimated from the funds' own mean returns, so skill that goes with the loadings is taken for premium. No number of hidden factors changes that, and neither did the paper's estimates (within 1 or 2 points).

    **Where else it fails.** These are single runs that `scripts/validation.py` does not repeat. In 120 other designs (100 to 400 samples each) with t(3) returns, skewed alphas, clusters of related funds, share classes of one fund, 25 to 2,000 funds, up to 30 factors, daily data and funds that close after losses, the share of wrong names was that of the test given every factor, within sampling error, unless a hidden factor was too weak to be counted. Exceptions: betas that change much over time (11%, and 10% given every factor), and everything at once: 120 months, volatilities from 0.3% to 6% that also move together and by fund, t(5) returns, clusters, option-like payoffs and three hidden factors of which one was found. There 46% of the names were wrong, and 16% given every factor. Do not trust the list when the data look like that.

    **Missing returns, `unbalanced=True`.** The result equals one regression per fund on its own periods (`tests/independent.py`) to `1e-8`, given the hidden factors; those are the same when they are estimated again, period by period, from their loadings. With one gap the t-statistics move by less than 0.002, and without any the result is the ordinary one. Wrong names with N = 200, one and two hidden factors, T = 120 and 240 (500 samples each):

    | Missing returns | Hidden factors ignored | `unbalanced=True` | One hidden factor too many |
    |---|---|---|---|
    | 30% at random | 20% to 41% | 4% | 4% |
    | funds open and close at any time, 24% to 30% | 21% to 42% | 4% to 5% | 4% to 5% |
    | half of the funds may close after a bad year, 10% to 19% | 22% to 44% | 4% | 4% |
    | four in five funds open halfway, 40% | 17% to 35% | 4% to 5% | 5% |

    The number of hidden factors was right in every sample. When most funds close after a bad year and 59% of the returns are missing, the default gave 3% to 4% and one hidden factor too many 4% (100 samples). A hidden factor a third as volatile was found in 72% to 100% of the samples with N = 200, and in 27% when few funds had returns in both halves of 120 months; 4% to 7% of the names were wrong. The hidden factors of the early and the late periods are linked by the funds that have returns in both. With fewer than 20 of those the test refuses: before it did, 9% to 16% of the names were wrong with six in 60 funds. In 4,000 random panels with odd gaps, funds with very little noise and up to four hidden factors too many, every result was finite with t-statistics below 8, or the call was refused (`tests/test_multiple.py` has two such designs).
- **A missing factor in the residuals.** `fama_macbeth(...).missing_factor` and `advise` look at the eigenvalues of the residuals' correlation matrix, after dividing each period by its size. They say that a factor is missing when the largest is significant at 5% (Johnstone 2001, with the gamma approximation of the Tracy-Widom distribution of Chiani 2014) and one of the largest is over 1.5 times the next. The rule is aptests' own and combines published parts; it is conservative, not a 5% test. How often it fired in 2,000 samples (500 for N = 500) with three factors in the model and residual standard deviations of 1% to 3% (`missing_factor_rates`), at T = 60 / 120 / 240 / 600, with the robust `pesaran_cd` over the same T in the last column (lowest and highest over N):

    | Residuals | N = 10 | N = 25 | N = 100 | N = 500 | `pesaran_cd` |
    |---|---|---|---|---|---|
    | independent | 0% | 0% | 0% | 0% | 4% to 7% |
    | t(5), volatility that moves in common | 0% | 0% | 0% | 0% | 4% to 7% |
    | autocorrelated, 0.5 | 1.5 / 0.2 / 0 / 0% | 0.4 / 0 / 0 / 0% | 0% | 0% | 10% to 14% |
    | a missing factor, loadings N(0, 0.5²) | 53 / 68 / 79 / 87% | 96 / 100 / 100 / 100% | 100% | 100% | 15% to 63% |
    | a weak one, loadings N(0, 0.25²) | 2 / 4 / 6 / 9% | 14 / 31 / 57 / 83% | 85 / 100 / 100 / 100% | 100% | 6% to 23% |

    When the missing factor is priced (0.5% a month) and its loadings are related to the betas of the factor in the model (true premium 0.20%, N = 100, T = 600), the rule fired in every sample. `fama_macbeth` gave 0.50% on average, and its misspecification-robust 95% interval held the true premium 61% of the time; `giglio_xiu` gave 0.21% and 94.9%.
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

## Simulation: more assets than periods

The three-factor design above with T = 60 and N = 200, 10,000 samples, rejection rates of `pesaran_yamagata` at 5% (`alpha_and_beta_rates`):

| Correlation of the errors | Size | Power |
|---|---|---|
| 0.5 to the power of the distance between assets (local) | 7.1% | 99.7% |
| 0.2 between all assets | 16.9% | 97.1% |

The test assumes that the errors are only weakly correlated. A correlation common to all assets is in effect a factor that the model leaves out, and the test then rejects too often.

## Published tests and the defaults

Most tests here rest on limits for long samples. By default aptests takes their p-values from distributions made for short ones: the fixed-b distribution (without lags, Hotelling's \(T^2\)) or a bootstrap. How often each version rejects a true null at the 5% level, published and default, in 5,000 samples of normal returns that are independent over time, with one factor (`small_sample_defaults`; `rank_test` and `beta_test` are given a useless factor, the bootstraps make 199 draws, and in the column with 3 lags the tests allow for autocorrelation that is not there):

| Function | N = 25, T = 120 | T = 240 | T = 600 | T = 240, 3 lags | N = 95, T = 120 | T = 240 |
|---|---|---|---|---|---|---|
| `grs(robust=True)` | 31% / 6.4% | 15% / 6.3% | 7.8% / 5.2% | 39% / 6.2% | 100% / 10.7% | 95% / 8.2% |
| `csrt(robust=True)` | 26% / 5.9% | 13% / 5.8% | 7.3% / 5.2% | 33% / 5.7% | 100% / 4.4% | 94% / 6.8% |
| `sdf_gmm` | 27% / 6.5% | 14% / 5.9% | 7.4% / 5.2% | 33% / 5.8% | 100% / 10.8% | 94% / 8.4% |
| `premia_test(method="ar")` | 26% / 5.7% | 14% / 5.7% | 7.4% / 5.0% | 35% / 5.6% | 100% / 6.6% | 94% / 7.1% |
| `rank_test` | 68% / 5.4% | 34% / 4.6% | 15% / 4.8% | 57% / 5.3% | 100% / 12.3% | 100% / 6.0% |
| `beta_test(robust=True)` | 71% / 5.7% | 36% / 4.8% | 15% / 4.9% | 61% / 5.5% | 100% / 12.7% | 100% / 6.2% |
| `hj_distance` | 25% / 1.9% | 13% / 3.9% | 7.4% / 4.3% | 11% / 3.2% | refused | 92% / 0.0% |

Two limits remain. `hj_distance` is cautious with many assets and has little power there. And real months are not like these: on returns that resemble French's portfolios, whose volatility moves in common, `grs(robust=True)` and `sdf_gmm` still reject far too often when N is close to T (the table under Fan-Liao-Yao above). With 25 portfolios and 120 months they reject 8% to 14% of the time, with 95 portfolios and 120 months 21% to 52%.
