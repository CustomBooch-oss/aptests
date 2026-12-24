# Weak identification

- **Useless factors and identification.** For one asset, `beta_test` equals the squared OLS t-statistic and its robust version equals statsmodels' HC0 and HAC Wald statistics. The exact F test has uniform p-values under the null. `rank_test` with one factor equals the robust beta test, is unchanged by rescaling or combining factors and (with `intercept=True`) by which asset comes last, and in simulations rejects identified models and accepts useless and level factors. Its robust version over-rejects with many assets (12% at the 5% level with N = 25, T = 720). `premia_test` at zero, for one asset, equals the squared t-statistic of the mean, does not depend on which asset comes last, and in simulations keeps its size (5% to 7% at 5%) whether the factor's betas are strong, weak or zero. Its Kleibergen variants add up as they must (GLS-LM + JGLS = FM-LM + JFM = FAR), the invariant ones (GRS-FAR, GLS-LM, JGLS, CLR) do not depend on which asset comes last, and the exact F versions keep their size (3.5% to 6.5% at 5%) with T = 40 and N = 20, where the chi-square versions over-reject. CLR has no outside implementation. Its conditional p-value, computed by numerical integration, equals a Monte Carlo simulation of Kleibergen's (2009) limiting distribution given the rank statistic (400,000 draws, p-values from 0.003 to 0.90, within Monte Carlo error); it also equals the chi-square limits at the two ends (no identification, and strong identification), and in simulations it rejects a true premium 6% to 7% of the time at 5% with N = 10, T = 240, about as often as the other chi-square tests.
- **Bootstrap.** In simulations with N = 25 (`many_assets_sizes`, 10,000 samples, 199 draws), the wild-bootstrap p-values of the robust beta test and the rank test rejected a true null 4.5% and 4.4% of the time at the 5% level at T = 720, and 5.6% at T = 120, against 12% and 68% to 71% for the chi-square p-values; both found a factor with betas in every sample. The bootstrap of the HJ test rejected a correct SDF 4.5% of the time at T = 300 (asymptotic: 6.0%) and one with pricing errors of 0.4% a period 91% (92%) of the time (`hj_bootstrap_size`).
- **Kleibergen, Kong and Zhan (2023), section 3.1.** Their size simulation (one factor, T = 55, 31 assets, factors fixed as in their Assumption 2) is reproduced: the exact GRS-FAR, JGLS and FM-LM reject a true premium 5.0%, 5.3% and 4.9% of the time in 10,000 samples, the chi-square FAR and JGLS 86% and 83%, and the chi-square FM-LM 5.4%, as their Figure 1 and Theorem 6 state. Their empirical results are p-value plots and Fama-MacBeth t-statistics (their Table 3) on data whose licence is unclear, so no published Kleibergen statistic is compared directly. Two findings beyond the paper are in the [identification guide](../guide/identification.md#more-power-and-small-samples-method): with random factors, the i.i.d. methods over-reject a traded factor's true premium (GLS-LM 25% at the 5% level), because they treat the factors as fixed; and the robust `"ar"` over-rejects when N is large relative to T (9.6% with 31 assets at T = 500). `scripts/validation.py` (`premia_size`, `ar_size_and_lm_power`) produces these figures.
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

## Simulation: a useless factor

Assets as in the alpha tests above and one factor independent of them. Null: all its betas are zero (`beta_test`), so the premia are not identified (`rank_test`). 10,000 samples, rejection rates at 5% (`alpha_and_beta_rates`):

| Test | T = 120, N = 10 | T = 120, N = 25 | T = 600, N = 25 |
|---|---|---|---|
| `beta_test` | 4.9% | 4.8% | 4.8% |
| `beta_test(robust=True)` | 20.8% | 71.3% | 14.0% |
| `rank_test` | 18.3% | 67.8% | 13.2% |

With ten years of monthly data and 25 assets, the chi-square p-values of the last two say little. Pass `bootstrap=999`, or use the exact `beta_test`.

## Simulation: the bootstrap of `beta_test` with autocorrelated data

One factor and the residuals of 10 assets are AR(1) with autocorrelation 0.5, T = 240. Size: the factor is useless. Power: its betas are random with standard deviation 0.06. `beta_test(robust=True)` with chi-square p-values and with 199 bootstrap draws in blocks of `lags + 1` periods, 10,000 samples, rejection rates at 5% (`beta_bootstrap_rates`):

| `lags` | chi-square: size | bootstrap: size | bootstrap: power |
|---|---|---|---|
| 0 | 48.2% | 31.5% | not comparable |
| 3 | 34.6% | 7.5% | 90.3% |
| 6 | 39.0% | 6.3% | 86.0% |
| 11 | 50.2% | 7.1% | 81.1% |
| `"auto"` | 37.0% | 7.2% | 81.7% |

Without lags the bootstrap breaks the autocorrelation and over-rejects. The blocks bring the size close to 5%, not quite to it. With `"auto"` the chi-square test takes the Newey-West (1994) lags and the bootstrap the Politis-White ones, 11.7 on average; the bootstrap then does as well as the best fixed choice.

## Simulation: a traded factor tested at its true premium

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
