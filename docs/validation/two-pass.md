# Two-pass regressions and covariances

### Independent implementation

The main standard errors and tests match Julian Thimme's code, except for the JGLS p-value.

??? note "Details: what matches Thimme's code"
    The code is that for "A Skeptical Appraisal of Robust Asset Pricing Tests" (Python version). `scripts/thimme_reference.py` regenerates the values from a local copy, which aptests does not include.

    Equal to about `1e-15`:

    - the Fama-MacBeth, Shanken, GMM (Newey-West) and Kan-Robotti-Shanken standard errors of `fama_macbeth`;
    - the standard error of its cross-sectional R-squared;
    - `grs`, the robust `beta_test`, `csrt(robust=True)` and `grs(robust=True)`.

    With one and two factors, the Kleibergen statistics of `premia_test` (`grs_far`, `gls_lm`, `jgls`, `fm_lm`, `jfm`) and their p-values agree to about `1e-11`, except for the JGLS p-value.

??? note "Details: the JGLS exception"
    For the JGLS p-value, Thimme's code uses one denominator degree of freedom fewer than Theorem 4 of Kleibergen, Kong and Zhan (2023). aptests follows the theorem, and its p-values equal those of the authors' own MATLAB code. Thimme's differ in the fourth digit.

    The degrees of freedom in aptests are T - m, with m test assets after differencing. The statistic is scaled by the same number.

### The authors' MATLAB code

`grs_far`, `gls_lm` and, with one factor, the `clr` statistic also match the code of Kleibergen and Zhan.

??? note "Details: the MATLAB comparison"
    The code was published with "Double Robust Inference for Continuous Updating GMM" ([10.5281/zenodo.14025673](https://doi.org/10.5281/zenodo.14025673)). It was run in MATLAB R2026b on 62 panels with one to three factors.

    - Agreement is to `1e-12`, after the change of scale described in tests/test_authors_reference.py.
    - The smallest `grs_far` over all premia equals the eigenvalue that their code computes.
    - Their `clr` p-values are simulated and agree within 0.003 on these panels. On others the two can differ by up to 0.02: their code draws the distribution of the statistic in another way.
    - Five panels are in the test suite.

    The ends of `premia_interval` equal those found with their statistics for `grs_far` and `gls_lm` (60 panels, `factor_means="fixed"`), to about 11 digits, and `premia_confidence_set` keeps the same points of a grid of 282. In ten more panels, in the test suite, MATLAB found the ends on its own; they cover sets that are bounded, unbounded, empty and the whole line.

### The default premium test and linearmodels

`premia_test` with `"ar"`, the default, equals a Wald test on linearmodels' joint covariance, and `premia_interval` has the same ends.

??? note "Details: the linearmodels comparison"
    linearmodels' `SUR` gives the joint robust or Newey-West covariance of the regressions and the factor means. The delta method then gives the covariance of the mean returns less betas times the premia. The statistic agrees to `1e-14` on 40 panels, with one and two factors, with and without lags and an intercept. The ends of `premia_interval` agree to `1e-12` on 60 panels.

    The comparison is with `fixed_b=False`. The default p-values use the fixed-b distribution, whose evidence is C ([grades](../validation.md#strength-of-the-evidence-function-by-function)).

### Stata

On the data of two Stata manual entries, `grs`, the alphas and `fama_macbeth` give every figure compared.

??? note "Details: the Stata comparison"
    The entries are those for `finregress capm` and `finregress fmb`. `grs` is compared exact and robust, and `fama_macbeth` with one and two factors. All the digits printed there agree.

    The manual's output was used; Stata was not run. The code is on [coming from R or Stata](../coming-from-r-or-stata.md#stata-the-numbers-in-its-manual).

### Two-pass errors

The point estimates equal linearmodels' `LinearFactorModel`, and the misspecification-robust variance matches the jackknife.

??? note "Details: standard errors and the jackknife"
    linearmodels' GMM standard errors equal `misspecification_robust` up to its `T / (T - K - 1)` degrees-of-freedom factor.

    The comparison is with the leave-one-out jackknife variance. The gap closes at rate `1/T`. For GLS:

    | T | Gap |
    |---|---|
    | 500 | 2.0% |
    | 2000 | 0.5% |
    | 6000 | 0.17% |

### Equal betas, R-squared and Wald tests

The equal-beta and zero-premia Wald tests match Thimme's. The R-squared statistics and weights match his, but the p-values are checked against `weighted_chi2_sf` using his weights.

??? note "Details: tolerances and p-values"
    - `beta_test(null="equal")` equals Thimme's equal-beta Wald tests (methods 1.04 and 1.05, i.i.d. and Newey-West) to about `1e-14`, after rescaling the exact F. Its p-values are uniform under the null with T = 30.
    - `rsquared_value_test` equals the statistics and weights of Thimme's Kan-Robotti-Shanken R-squared tests (methods 5.11 and 5.12) to about `1e-13`.
    - Thimme's own p-value routine fails on those inputs. The p-values are therefore compared with `weighted_chi2_sf` applied to Thimme's weights.
    - In 10,000 simulations, `rsquared_value_test` rejects a true null 4.3% to 5.0% of the time at 5% (`rsquared_value_size`).
    - `TwoPassResult.wald_test("robust")` equals Thimme's Wald test of zero premia (method 5.16) to `1e-14`.

??? note "Details: the weighted chi-square tail"
    `weighted_chi2_sf` is exact for equal weights. In the lower tail it uses Ruben's (1962) series, because Imhof's integral converges slowly there. The two agree to about `1e-11` where both apply.

### Traded-factor premia

The `traded_premia_test` statistic matches a numerical version, and Kan, Robotti and Shanken's MATLAB code with one line added for the factor's mean. In simulations with two traded factors and ten assets, the test rejected a true null 5.1% to 6.1% of the time.

??? note "Details: numerical check and size"
    The comparison statistic is built from the numerically differentiated influence functions of \(\hat\gamma_k - \bar f_k\). Agreement is to `1e-4`, for OLS and GLS, with and without an intercept.

    Rejections of a true null in simulations with two traded factors and ten assets (`traded_premia_sizes`):

    | T | OLS | GLS |
    |---|---|---|
    | 120 | 5.3% | 6.1% |
    | 600 | 5.1% | 5.2% |

### Bootstrap premia

In the simulations, bootstrap standard errors were close on average to the misspecification-robust ones, and 95% percentile intervals covered the true premium about 95% of the time.

??? note "Details: resampling, standard errors and coverage"
    `fama_macbeth(bootstrap=...)` re-estimates on resampled periods, as Burnside (2011) and Thimme's methods 2.10 and 3.10 do. The draws are reproducible from `rng`.

    | T | Standard errors, relative to misspecification-robust (average) | Coverage of the true premium by 95% percentile intervals |
    |---|---|---|
    | 120 | 0.99 | 95.6% |
    | 600 | 1.00 | 94.5% |

    The standard-error ratios are from `traded_premia_sizes`, and the coverage is from `bootstrap_coverage` (10,000 samples).

    Thimme's draws come from a separate random-number scheme, so they are not compared one by one.

## Simulation: size and power of the cross-sectional regression test

`csrt(robust=True)` over-rejects at T = 120, most with 25 assets (24.8% at the 5% level).

??? note "Details: size and power"
    See the alpha-test simulation (`alpha_and_beta_rates`) for the design, null and alternative. The table gives rejection rates at the 5% level in 10,000 samples.

    | Test | T = 120, N = 10: size | power | T = 120, N = 25: size | power | T = 600, N = 25: size | power |
    |---|---|---|---|---|---|---|
    | `csrt` | 4.3% | 50% | 5.2% | 74% | 5.1% | 100% |
    | `csrt(robust=True)` | 7.7% | 59% | 24.8% | 94% | 7.2% | 100% |
