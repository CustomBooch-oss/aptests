# How it is validated

![The distribution of a test statistic, with its tail shaded](images/ideas/size-of-a-test.svg){ .idea }

Every method is checked against something outside aptests itself: another implementation, a closed form, a published result or a simulation with known truth. Fast versions of these checks run in `tests/` on every commit.

**Planted mistakes**

The tests caught every planted change that moved a result on fresh random calls, apart from one starting value of a sampler.

??? note "Details: the mutation check and the full simulations"

    `scripts/mutation.py` changes one operator, comparison, condition or constant at a time: 7,801 changes in the statistical modules.

    The full-size simulations are in [`scripts/validation.py`](https://github.com/CustomBooch-oss/aptests/blob/main/scripts/validation.py), with fixed seeds, under the function names given in each chapter.

Seven kinds of checks also guard the functions, beside the checks listed by function below.

**Written twice**

Second versions of some thirty methods agree with aptests to between five and nine digits.

??? note "Details: design"

    `tests/independent.py` holds the second versions. They were written from the papers' formulas without reading aptests' code, many by another route (the delta method on sample moments with numerical derivatives).

    The panels have normal, heteroskedastic, autocorrelated and fat-tailed errors.

**Random calls**

Each random call must give a finite, repeatable result or a clear refusal.

??? note "Details: design"

    `tests/test_random_calls.py` calls every function that takes returns with random data and options: a few times on each commit, 1,000 times each week.

    A finite result must be the same to the last digit for arrays and data frames, and on a second call.

**Properties**

Hypothesis looks for data that break statements which must hold for any data.

??? note "Details: design"

    `tests/test_properties.py` states the properties, such as that a GRS test does not change when the assets are combined into other portfolios. Hypothesis cuts data that break one down to the smallest example.

    It uses 25 examples of each on each commit and 1,000 new ones each week.

**Computer algebra**

A separate symbolic derivation agrees with the misspecification-robust standard errors to ten digits (`hj_distance` to seven).

??? note "Details: design"

    `tests/test_symbolic.py` derives again the standard errors of `fama_macbeth` (with its R-squared), `sdf_gmm` and `hj_distance`. SymPy differentiates the estimates in exact fractions.

**Realistic data, both ways**

Realistic panels must not be refused, and common mistakes must be.

??? note "Details: design"

    `tests/test_realistic_data.py` crosses ten asset classes (from microcaps to short bonds) with four frequencies and both units, with Treasury bills among the assets and benchmarks. Nothing may be refused.

    Twenty-two common mistakes, such as codes for missing values, prices, and percent beside decimals, must be refused.

**Outside answers, in public**

Each week GitHub's servers compare aptests with certified values of the US National Institute of Standards and Technology (NIST), with R packages that run there, and with linearmodels and statsmodels. The [page of each run](https://github.com/CustomBooch-oss/aptests/actions/workflows/outside-checks.yml) has the table.

??? note "Details: what is compared"

    `scripts/outside_checks.py` makes the table. The versions of R and of the packages are fixed in the workflow, and a fork can run it again.

    - **NIST:** the statistic of `grs` for one asset is the squared t-statistic of the intercept. It agrees with NIST's certified regressions to 11 digits or more on ordinary data, and to 6 or more on three sets made to be hard for a computer. aptests refuses three more: two fit exactly, and one has nearly collinear columns.
    - **R:** the results of spantest, plm, pwr, fixest, sandwich, SharpeR, PerformanceAnalytics and quantstrat are made again and compared with aptests and with the saved ones.

    NIST's values check the regression under a test, not the test itself. Comparisons with Stata, MATLAB and the authors' own code use saved results.

**30-digit arithmetic**

Results where rounding matters most are compared with mpmath.

??? note "Details: cases"

    `tests/test_high_precision.py` covers p-values below 1e-100, conditional and fixed-b p-values, and nearly collinear data.

The chapters follow the kinds of methods. Each gives the checks against outside references first, then the simulations.

- **Size** is the rejection rate of a true null. It should be near 5% at the 5% level.
- **Power** is the rejection rate of a false null.

??? note "Details: what each simulation reports"

    Each simulation gives the design, the null hypothesis, the number of samples and the rejection rates. With 10,000 samples the Monte Carlo standard error of a 5% rate is 0.2 points, and of any rate at most 0.5 points.

What the simulations say about use:

- The exact F tests (`grs`, `beta_test`, the spanning tests) keep their size in every sample size tried, with normal errors independent over time, as they assume.
- The robust, large-sample tests as published over-reject when N is not small relative to T, some badly.
- The defaults correct most of this ([table](validation/many-assets.md#published-tests-and-the-defaults)), not all of it when N is close to T.

Each chapter names the other methods that need care. Unless a line says otherwise, chapter simulations use the published versions.

??? note "Details: the F of `csrt`"

    The F of `csrt` is an approximation. It rejected a true model 4.7% to 5.8% of the time with 12 to 60 periods and 10 or 25 assets (`csrt_short_samples`).

## Error or noise: how a difference is judged

Two figures that should agree seldom agree to every digit. What counts as an error depends on where the figures come from.

**Calculations have no noise**

A comparison with another implementation or a formula has a fixed tolerance, often `1e-9`: room for rounding and nothing else.

??? note "Details: larger differences"

    The same data must give the same statistic. The chapters state the tolerances. A larger difference is an error in one of the two, or a difference in definition, such as dividing by T or by T - 1, explained in the text.

**Simulations have noise of a known size**

A rejection rate \(p\) from \(n\) independent samples has a standard error of \(\sqrt{p(1-p)/n}\).

??? note "Details: standard errors"

    | Samples | Standard error of a 5% rate | Three standard errors |
    |---|---|---|
    | 1,000 | 0.69 points | 2.1 points |
    | 2,000 | 0.49 points | 1.5 points |
    | 10,000 | 0.22 points | 0.7 points |

**Rules for a figure computed again**

With the same number of samples, a rerun must match the printed figure exactly. With a different number, up to three standard errors is noise if the samples are independent.

??? note "Details: the three rules"

    1. **Same number of samples: no difference is allowed.** The seeds are fixed, so the figure must be the same as printed. If it is not, the calculation has changed, however small the difference, or a new version of a library draws other random numbers.
    2. **Another number of samples: up to three standard errors is noise.** The standard error is that of the smaller run. Chance alone goes past three about once in 370 figures, so with hundreds of figures a few will.
    3. **Past three standard errors, or in doubt: run it in full.** The check is repeated with the number of samples behind the printed figure, and rule 1 decides.

    No figure is changed before the cause is known. If the code is wrong, the code is corrected and gets a test. If the figure is out of date, the figure is corrected.

??? note "Details: why three, and two examples"

    Three is a convention, not a law. Two would raise a false alarm for one figure in 22, and a much higher limit would miss real errors. Rule 3 settles the doubtful cases, so the limit decides only when to look closer.

    Where samples share random draws, as in `four_split_rates`, the noise is larger than the formula says, and only the full run counts.

    An example of each, from December 2026:

    | Function and samples | Rate found | Table said | Full run | Verdict |
    |---|---|---|---|---|
    | `four_split_rates`, 2,025 | coverage 97.0% | 95.8% | 95.8% | noise |
    | `feng_giglio_xiu_rates`, 1,000 | rejected 7.3% | 4.2% (almost five standard errors away) | 6.0% | table out of date |

    The `feng_giglio_xiu_rates` table was made before a correction to how rounding could let a control into the selection. The code was right, and the table was replaced.

**A rate far from 5% is not an error in the code**

Many tests are approximations that reject too often in short samples, and a correct program shows it.

??? note "Details: two separate questions"

    The reference comparisons and simulation rerun checks above judge whether the program is right. The size of a test judges whether the test suits the data.

## Strength of the evidence, function by function

The checks differ in strength. Each function is graded by the strongest evidence covering the method as a whole, not one special case.

- **A**: equals an independent implementation that was run (an R or Python package, or the authors' or another researcher's code), and is checked in simulations where the truth is known.
- **B**: reproduces published results, or equals the authors' code transcribed line by line but not run, and is checked in simulations.
- **C**: equals closed forms, identities, numerical derivatives or the jackknife, and is checked in simulations; there is no outside implementation to compare with.
- **D**: simulations only, or less.

A grade describes the evidence, not the method. A C function is not known to be wrong, and an A function can still be the wrong test for the data (the chapters give the sizes). No function is at D.

| Function | Grade | Strongest evidence |
|---|---|---|
| `grs` | A | spantest (R) and Thimme's code; exact size |
| `kan_zhou_f1` | A | equals `grs` |
| `pesaran_yamagata` | A | spantest (R) |
| `alphas` | A | statsmodels OLS and HAC |
| `pesaran_cd` | A | plm (R) |
| `adjust_pvalues` | A | statsmodels |
| `sharpe_test` | A | PeerPerformance (R), without lags |
| `fama_macbeth` | A | Thimme's code and linearmodels; `unbalanced=True` linearmodels; `bootstrap` Kroencke's MATLAB code, run: equal premia in every draw |
| `csrt` | A | Thimme's code (`robust=True`); the default B, Shanken's formula written separately |
| `beta_test` | A | Thimme's code and statsmodels |
| `rsquared_value_test` | A | Thimme's code (statistics and weights) |
| `premia_test` | A | Thimme's code for the five Kleibergen methods; Kleibergen and Zhan's MATLAB code, run, for `"grs_far"` and `"gls_lm"`, and Kleibergen, Kong and Zhan's for `"jgls"` and `"clr"`; linearmodels for `"ar"`; `factor_means="estimated"` B: statsmodels' GMM for `"grs_far"` and `"gls_lm"`, and linearmodels' premia for `"fm_lm"`, equal only in long samples; `"jgls"` with it A, the same number as with fixed means |
| `sdf_gmm` | A | Thimme's code with one factor; GMM formulas and numerical derivatives |
| `giglio_xiu` | A | Thimme's code |
| `sharpe_model_test` | A | nested: statsmodels; non-nested: Barillas, Kan, Robotti and Shanken's MATLAB code, run, without its small-sample correction |
| `bayes_alpha_test` | B | Barillas and Shanken's published example; numerical integration |
| `bryzgalova_huang_julliard` | A | the authors' R code (BayesianFactorZoo), run; new in 2.0 |
| `supervised_pca` | A | the authors' MATLAB code, run with the settings given (the cross-validation differs from theirs); the paper's simulation |
| `fan_liao_yao` | A | the authors' MATLAB code, run, equals the paper's formulas here once its five departures are undone; the small-sample correction, the default, is aptests' own and checked in simulations |
| `four_split` | B | the paper's formulas and calibrated design |
| `residual_factor_check` | B | Kleibergen and Zhan's published simulation and data figures |
| `hj_factor_selection` | B | Gospodinov, Kan and Robotti's Table 4 design |
| `huberman_kandel` | A | statsmodels' multivariate regression (Wilks' lambda); exact size; robust version equals statsmodels for one asset |
| `kan_zhou_f2`, `step_down`, `kempf_memmel` | A | statsmodels regressions; exact size |
| `characteristic_premia` | A | linearmodels' `FamaMacBeth`; new in 2.0 |
| `giglio_liao_xiu` (new in 2.1) | B | the authors' code, run: t-statistics with a correlation of 0.9998 without gaps; the paper's Table 1 with its own settings |
| `romano_wolf` | A | rwolf2 (Stata), run: equal p-values given the same draws; with `lags`, rebuilt in parts with arch, statsmodels and StepwiseTest (R), and np (R) for the block length of `lags="auto"`; family-wise size; new in 2.0 |
| `deflated_sharpe` | A | quantstrat (R) and, with one trial, PerformanceAnalytics (R), both run; the paper's example (0.1132 and 0.9004); new in 2.0 |
| `monotonicity_test` | A / B | `method="patton_timmermann"`: the R package monotonicity, given the same resamples and variances; the default method: the same statistic, and the published p-values for size and book-to-market portfolios from an independent version; size; new in 2.0 |
| `grs_power` | A | pwr (R), 108 cases; rejection rates in samples with the same noncentrality; new in 2.0 |
| `sharpe_ratio` | A | SharpeR with sandwich (R), run, with and without `lags`, also chosen automatically; closed form; coverage |
| `rank_test` | A | ranktest (Stata), run, up to 25 assets and four factors: the statistic and chi-square p-value; the bootstrap p-value, the default, rebuilt in parts with rrpack (R) and ranktest, given the random signs; fixest (R) with as many assets as factors; equals the robust `beta_test` with one factor (`null="equal"` with an intercept); invariances; bootstrap size |
| `premia_interval`, `premia_confidence_set` | A | linearmodels for `"ar"`; Kleibergen and Zhan's MATLAB code, run, for `"grs_far"` and `"gls_lm"`; Thimme's code, run, for `"fm_lm"`; and Kleibergen, Kong and Zhan's MATLAB code, run with one repair, for `"clr"`, with fixed factor means; exact ends of the GRS-FAR set in simulations. `factor_means="estimated"` B as in `premia_test` |
| `traded_premia_test` | B | Kan, Robotti and Shanken's MATLAB code, run, without its small-sample factors and with one line added for the factor's mean; numerical influence functions |
| `rsquared_test` | A | Kan, Robotti and Shanken's MATLAB code, run, without its small-sample factors; independent delta-method calculation; jackknife |
| `hj_distance`, `hj_distance_test` | A | Gospodinov, Kan and Robotti's MATLAB code, run, with the pricing errors centred: the distance, its p-values (the bootstrap given the same draws), the t-statistics and both comparisons of models; numerical minimisation; jackknife |
| `weighted_chi2_sf` | A | CompQuadForm (R); exact for equal weights; Ruben's series against Imhof's integral |
| `leave_out` | A | linearmodels without the assets: premia, standard errors and R-squared |
| `omitted_factor_check` | A | Giglio, Xiu and Zhang's MATLAB code, run, for the portfolio of latent factors with the settings given; the portfolios by hand |
| `harvey_liu` (new in 1.5) | A | the authors' MATLAB code, run with one repair: equal p-values given the same draws, with and without missing returns; each asset's own regression |
| `feng_giglio_xiu` (new in 1.5) | C | LASSO path equals scikit-learn's; Theorem 2's standard error by hand; the paper's simulation design; it can select other controls than the authors' code |
| `advise` (new in 2.0) | C | each rule by unit tests; how often each diagnostic fires, in simulations |
| `model_confidence_set` (new in 2.0) | A | arch's `MCS` (circular bootstrap), run: equal p-values given the same draws; simulations |
| `out_of_sample` (new in 2.0) | A | Lettau and Pelger's MATLAB code, run, for the Sharpe ratio, and statsmodels' rolling regressions for the other measures; simulations |
| `kozak_nagel_santosh` (new in 2.0) | A | Kozak's MATLAB code, run without its adjustment of the covariance; the gradients of the paper's objectives; simulations of the paper's prior |

`evaluate`, `compare_models` and `tests_frame` run and tabulate these functions. Unit tests cover the data functions, and `fixed_b=True` p-values have grade B evidence.

??? note "Details: data functions and `fixed_b`"

    `read_returns`, `align`, `characteristic_portfolios`, `sort_portfolios` and `check_data` handle data. `characteristic_portfolios` is checked against the weights of Kozak, Nagel and Santosh 2020, eqs. 31-32, computed stock by stock.

    `fixed_b=True` p-values come from a simulated limit. It reproduces Kiefer and Vogelsang's table of critical values and is checked against more draws and in simulations (B).

## Where aptests departs from the published method

A function named after a paper follows the paper. The exceptions are here, with the option that gives the published version.

The rates are of a true null rejected at the 5% level or, for `giglio_liao_xiu`, of wrong names at a false discovery rate of 5%.

| Function | What differs | Published version | aptests | The published version |
|---|---|---|---|---|
| `fan_liao_yao` | corrected for the sample size, by default | 48% with 60 months and 100 assets | 5.8% | `small_sample=False, threshold_c=1` |
| `giglio_liao_xiu` | t-distribution and the second variance term; volatile funds and turbulent months count less; noise in the loadings is taken out; by default | 9% to 10% with 60 months; 11% to 29% when volatilities differ widely | 5% | `small_sample=False` |
| `giglio_liao_xiu(lags=...)` | allows for autocorrelated returns, on request | 28% to 32% with an autocorrelation of 0.4 | 5% | `lags=0`, the default |
| `giglio_liao_xiu(unbalanced=True)` | least squares in place of matrix completion for missing returns, on request | | 4% to 5% | not available |
| `premia_test` and its confidence sets | allows for the estimated means of the factors, by default where possible | up to 25% with a traded factor | 4% to 6% | `factor_means="fixed"` |
| `grs(robust=True)`, `csrt(robust=True)`, `sdf_gmm`, `premia_test(method="ar")` and other tests with `fixed_b` | p-value from the fixed-b distribution, by default | 26% to 31% with 120 months, 25 assets and one factor | 6%; `grs` 8% with three factors and 10% with five | `fixed_b=False` |
| `huberman_kandel(robust=True)` | the same; it tests two restrictions for each asset | 95% with 120 months and 25 assets, 58% with 240 | 23% and 14%, still too often; 8% with 600 months or with five assets (`robust_wald_size`) | `fixed_b=False` |
| `rank_test`, `beta_test(robust=True)` | p-value from the wild bootstrap, by default | 68% to 71%, the same sample | 5% to 6% | `bootstrap=0` |
| `hj_distance` | p-value from a bootstrap of the periods, by default | 25%, the same sample | 2% | `bootstrap=0` |
| `pesaran_cd` | the sum of correlations is scaled by its own variation over the periods and compared with random signs, by default | 15% to 28% with common volatility | 5% to 7% | `robust=False` |
| `pesaran_yamagata` | p-value from a chi-square of the same variance, by default | 7% | 5% to 6% | `small_sample=False` |
| `feng_giglio_xiu` | the covariances are standardised before the LASSO, so it can select other controls | 2% to 6% (400 samples) | 2% to 6% (400 samples) | not available |
| `feng_giglio_xiu` | the standard error counts the noise of the assets' own returns, by default | up to 70% for a factor of pure noise | 2% to 3% | `small_sample=False` |
| `supervised_pca` | cross-validation over consecutive blocks, with the fewest components close to the best | | | give `n_components` and `n_selected` |

For the `lags` row, the published-version figure is `giglio_liao_xiu` without lags.

??? note "Details: why the changes, and aptests' own rules"

    In each case the published version rests on long samples or on an assumption that monthly returns often break. The change was tested in simulations; no paper covers it.

    Two rules are aptests' own and not from a paper:

    - `advise`;
    - deciding when the residuals share a component that stands out (`missing_factor` of `fama_macbeth`, the default `n_components` of `giglio_liao_xiu`).

## The checks, chapter by chapter

- [Classical tests](validation/classical.md)
- [Two-pass regressions and covariances](validation/two-pass.md)
- [Autocorrelation and unbalanced panels](validation/autocorrelation.md)
- [Weak identification](validation/identification.md)
- [Misspecification and useless factors](validation/misspecification.md)
- [Many test assets](validation/many-assets.md)
- [Factor selection](validation/selection.md)
- [Numerical stability and provenance](validation/numerics.md)
- [Differences from spantest](validation/spantest.md)
