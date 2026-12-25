# Many test assets

- **Giglio-Xiu.** `giglio_xiu` equals Thimme's implementation of the three-pass estimator (method 3.06) to about `1e-14` on two panels of 30 assets, at 0 and 3 lags: the premia, their standard errors, the cross-sectional R-squared and the chosen number of latent factors. His code needs one run-time fix under NumPy 2 (a length-1 array stored in a scalar slot). In simulations with omitted factors its intervals cover the true premium.
- **Supervised PCA.** `supervised_pca` equals a direct implementation of the paper's Algorithm 3 (full singular value decompositions) and of the covariance of its Theorem 2 to `1e-9`, and with every asset selected it extracts the ordinary principal components. The premia, their variances and the SDF weights also equal, to `1e-9` of the largest, those of the authors' own MATLAB code (`SPCA_cv.m`, run in MATLAB R2026b) on 65 simulated panels (1 to 5 factors, 20 to 1,000 assets, 40 to 600 months, 0 to 12 Newey-West lags) and in 27 settings on Kenneth French's 100 and 25 portfolios and 49 industries with his five factors, given the same numbers of components and selected assets; their code selects one asset more than its tuning parameter says. Five of the panels are in the test suite; aptests does not include the code. The cross-validation that chooses the two settings differs from theirs on purpose (consecutive instead of random blocks, and the fewest components within one standard error of the best) and is not part of this check. The simulations use scenario (f) of Giglio, Xiu and Zhang (2025): N = 1,000, T = 240, a market, size and value factor and a weak factor V, true premia 53.7, 21.7, 25.4 and 40.0 basis points, errors with autocorrelation 0.8. The paper does not state the size of the measurement error; here its standard deviation is half the factor's. With four components from 100 assets each, in 10,000 samples the bias was -0.2, -0.1, -4.8 and -4.6 basis points and the RMSE 26.2, 19.8, 20.9 and 14.7 (theirs, with cross-validation: bias 0.7, 0.2, -3.3 and -3.4, RMSE 29.7, 20.1, 19.7 and 14.6). `giglio_xiu` with four components had a bias of -35.0 and -34.3 on value and V (their PCA: -36.3 and -35.5). At the 5% level the t-tests rejected the true premia 4.9%, 5.5%, 7.0% and 9.1% of the time (Monte Carlo standard error 0.2 to 0.3 points); without autocorrelation, 4.9%, 5.1%, 5.1% and 5.5%. With both settings chosen by cross-validation, also in 10,000 samples, 4.56 components were chosen on average, the bias was -0.2, 0.0, -3.3 and -3.0 basis points, the RMSE 26.3, 20.0, 21.0 and 14.9, and the rejection rates 5.0%, 5.6%, 7.1% and 8.8%.
- **Fan-Liao-Yao.** `fan_liao_yao` equals the paper's section 4 formulas written out (OLS alphas, the screen, \(J_0\), the residual correlations thresholded soft and hard, \(J_{wald}\)) to `1e-10`, at `threshold_c` 0.5, 1 and 3. Its section 6.1 design: the paper's Table 1 calibration of the three Fama-French factors, a block-diagonal residual covariance as the paper describes it (blocks of 4, equicorrelation drawn from U[0, 0.5]), the null, a sparse alternative (alpha 0.3 for the first N/T assets) and a weak one (\(\sqrt{\log N / T}\) for the first \(N^{0.4}\)). Rejection rates at 5% over 10,000 samples (Monte Carlo standard error at most 0.5 points), with `pesaran_yamagata` on the same samples (`fan_liao_yao_rates`):

    | T | N | Size: J | Size: \(J_{wald}\) | Size: `pesaran_yamagata` | Sparse: J | Sparse: \(J_{wald}\) | Sparse: `pesaran_yamagata` | Sparse: nothing screened | Weak: J | Weak: \(J_{wald}\) | Weak: `pesaran_yamagata` |
    |---|---|---|---|---|---|---|---|---|---|---|---|
    | 300 | 500 | 4.5% | 3.7% | 5.5% | 81.5% | 20.4% | 18.9% | 20.9% | 60.5% | 49.4% | 61.8% |
    | 300 | 1000 | 4.0% | 3.2% | 5.3% | 92.3% | 29.6% | 45.7% | 9.1% | 49.4% | 32.2% | 62.5% |
    | 500 | 500 | 3.2% | 2.8% | 5.5% | 98.3% | 39.4% | 34.9% | 2.0% | 49.9% | 42.3% | 62.4% |
    | 500 | 1000 | 2.2% | 2.0% | 5.1% | 99.2% | 47.6% | 52.6% | 0.9% | 35.5% | 23.3% | 61.1% |

    Under the null an alpha passed the screen in at most 1% of samples. With a few large alphas the screen adds the power that the quadratic tests lack; with many small ones `pesaran_yamagata` has more. With T = 120, N = 300 and uncorrelated residuals, J rejected a true null 26.6% of the time and \(J_{wald}\) 20.3% (`pesaran_yamagata` 5.3%): dividing the residual variances by T, as the paper does, needs T of several hundred.

    The paper's Table 2 (2,000 samples) has sizes of 4.6% to 5.4% at both T and, in the sparse alternative, 97.6% to 100% power with at most 2.6% of samples screening nothing. The authors' replication files (Econometrica supplement; MATLAB, read, not run) account for part of the difference. Their sparse alternative has max(round(N/T), 1) nonzero alphas, so two at T = 300 and N = 500 where the text gives one; with two, J rejected 92.5% and 9.3% of samples screened nothing (10,000 samples). Their formulas also differ from the paper's: the residual covariance is divided by T − 4, the correlations are thresholded at \(1.5 (1/\sqrt{N} + \sqrt{\log N / T})\), \(J_{wald}\) is centred and scaled with Pesaran and Yamagata's finite-sample mean and variance (with their average squared correlation), and \(J_0\) has no factor \(\sqrt N\). The function that their script calls to draw the residuals is not in the files. On the same samples (10,000 each), their formulas rejected a true null 1.8% of the time at T = 300, N = 500, 1.1% at T = 500, N = 500 and 9.3% at T = 120, N = 300 with uncorrelated residuals (the paper's formulas on these samples, which are not those of the table: 4.7%, 3.1% and 27.6%), and had less power under every alternative (sparse, T = 300, N = 500: 72.2% against 81.8%), so aptests keeps the paper's. Neither keeps its size when T is short: at T = 60, N = 200, J rejected 52.0% with the paper's formulas and 27.6% with the code's, `pesaran_yamagata` 6.6%.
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
