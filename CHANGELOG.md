# Changelog

A summary of each version. The [full changelog](https://custombooch-oss.github.io/aptests/changelog/) on the documentation site has every change in the published versions, with rates and details.

## 2.1.1 (2027-01-02)

Fixes only. The issues and pull requests are in the [2.1.1 milestone](https://github.com/CustomBooch-oss/aptests/milestone/1?closed=1).

**Releases will come less often from here.** More tests and features are planned, at a slower pace than before. Until then, serious bugs and security problems are still fixed as they come up, so please keep [reporting](https://github.com/CustomBooch-oss/aptests/issues) what you find. Every bug reported so far is fixed in this version. Since 2.1.0, 14 more functions have been checked against separate code that was run and moved up to grade A, which 40 of the 49 graded functions now have in full ([grades](https://custombooch-oss.github.io/aptests/validation/#strength-of-the-evidence-function-by-function)).

**Results that change**

| Function | When | What changes |
|---|---|---|
| `grs`, `huberman_kandel` and `csrt` with `robust=True`, `sdf_gmm`; `alphas` and `beta_test` with `fixed_b=True` | always | larger p-values, which allow for the number of factors: with 60 months, six factors and 10 assets, robust `grs` rejects a true model 9% of the time at the 5% level, 14% before |
| `huberman_kandel(robust=True)` | 2N + K periods or fewer | refused; it needed more than 2N before |
| `rank_test`, `premia_test`, `premia_interval`, `premia_confidence_set` with an intercept, and `beta_test(null="equal", robust=True)` | `lags="auto"` | the lags no longer depend on the order of the assets; pass the old result's `lags` as a number to get it again |
| `sort_portfolios` | a stock is exactly on a breakpoint | it goes to the portfolio below, as the docs say |
| `harvey_liu(unbalanced=True)` | returns are missing | the factor that stands for the null is the same for all assets, as in the authors' code |
| `feng_giglio_xiu` | `lags="auto"` | the standard errors use one number of lags, the one in `lags` of the result; before, each of their two parts had its own |
| `leave_out` | `lags="auto"` | every regression uses the number of lags chosen with all the assets; before, each chose its own |
| functions with `lags="llsw"` | exactly 25, 225, 625, ... periods | the lags change by one |

**Wrong without a warning before, now right or refused**

- Units: a column in percent among others in decimals, percent data in `evaluate(choose=True, dropna=True)`, and `aptests report --total-returns` with files in different units
- `evaluate(dropna=True)` when the whole risk-free rate is missing, `characteristic_premia` with two periods, and `supervised_pca` with a factor that does not move in a fold of the cross-validation
- Dates: two dates in one month written as numbers, such as 20000131, in the functions for characteristics, and times in a time zone beside dates without one in `align`
- `feng_giglio_xiu` with four or five periods, when cross-validation cannot compare the penalties
- `monotonicity_test` with codes for missing returns such as -99.99
- `fama_macbeth` and `four_split` with betas that are almost collinear
- `giglio_xiu` when loadings differ by less than about 0.000001
- `harvey_liu` and `kozak_nagel_santosh` when the mean returns are all zero
- `SharpeResult.to_frame(kind)` with a `confidence_level` other than 0.95
- `four_split` with `proxy_weights` in a Series whose factors are in another order
- `leave_out(...).to_frame()` with a factor named like another column

**Also fixed**

- Errors or meaningless numbers with extreme values or very few periods in `advise`, `characteristic_premia`, `fama_macbeth`, `grs_power` and `weighted_chi2_sf`
- Security: Markdown reports show names of assets and factors as text; HTML or links in a name are not passed on
- `compare_models` and `hj_factor_selection` report `lags` as `"auto"` when it chose several numbers, not the largest
- Three error messages gave advice that could not work
- `read_returns` refuses a file with a date twice, and says when a second table or header is in the way
- `dir(aptests)` and completion with Tab list only the public functions and classes
- `evaluate(choose=True)` shows the advice in every format, and simulated p-values below 1e-10 are given as `p < 1e-10`
- `weighted_chi2_sf` refuses weights given as text and an `x` that is not one number
- `read_returns` and the command line no longer take long over some small files, such as one with a long run of tabs, and name the file when a field is too long
- `read_returns` refuses two columns of one name, and a factor may not be named `const` or `alpha` where the intercept is
- `sharpe_model_test` compares factors that differ by a constant, and `align` reads dates such as 202001 in Polars
- Printed results and reports write out control characters in names, such as `\x1b`, so that a terminal does not act on them
- The docs explain the `penalties` of `feng_giglio_xiu` with several factors
- The docs say how often more tests reject a true null, and [how the functions compare with their authors' code](https://custombooch-oss.github.io/aptests/validation/#strength-of-the-evidence-function-by-function)

Thanks to @ashokgaire, @hexaforge-ai, @ishansutwala, @sleekvoid and @Yheo-Nr1.

## 2.1.0 (2026-12-29)

**Results that change: p-values are corrected for short samples by default.** As published, many tests reject a true null far too often with many assets. Most p-values are now larger. The rates are for 25 assets and 120 months at the 5% level ([more sizes](https://custombooch-oss.github.io/aptests/validation/many-assets/#published-tests-and-the-defaults)).

| Function | Before | Now | For the old p-value |
|---|---|---|---|
| `grs(robust=True)` | 31% | 6.4%; 10% with three factors | `fixed_b=False` |
| `huberman_kandel(robust=True)` | 95% | 25% to 32%, still too often | `fixed_b=False` |
| `csrt(robust=True)`, `sdf_gmm` | 26%, 27% | 5.9%, 6.5% | `fixed_b=False` |
| `premia_test`, `premia_interval` and `premia_confidence_set` with `method="ar"` | 26% | 5.7% | `fixed_b=False` |
| `traded_premia_test`, `sharpe_test`, `sharpe_model_test`, `rsquared_test`, `hj_distance_test` | | small changes without lags | `fixed_b=False` |
| `omitted_factor_check` | | small changes without lags | not available |
| `rank_test`, `beta_test(robust=True)`, `hj_distance` | 68%, 71%, 25% | 5.4%, 5.7%, 1.9% | `bootstrap=0` |
| `pesaran_cd` | 15% to 28% with common volatility | 5% to 7% | `robust=False` |
| `pesaran_yamagata` | 7% | 5% to 6% | `small_sample=False` |
| `fan_liao_yao` | 48% with 60 months and 100 assets | 5.8% | `small_sample=False, threshold_c=1` |
| `feng_giglio_xiu` | up to 70% for a factor of pure noise | 2% to 3% | `small_sample=False` |

These bootstraps draw at random: pass `rng=0` for the same p-value each time. With `lags="auto"`, `rank_test`, `beta_test(robust=True)` and `hj_distance` also choose their lags by another rule.

**Wrong before, now right or refused**

- `csrt` was not exactly Shanken's (1985) test, and rejected too rarely in short samples
- `sdf_gmm`: the J test left out assets when others had returns about a million times larger, and had too many degrees of freedom with fewer periods than assets
- `giglio_xiu` took one latent factor where two or more were better, if its criterion was lowest at none
- `fama_macbeth(weighting="gls", bootstrap=...)` and `harvey_liu` when a factor is constant in a bootstrap sample
- `rank_test(intercept=True)` with exactly N + K + 1 periods, and `traded_premia_test` when the only asset is the factor plus a constant
- fixed-b p-values with lags and more than T / (lags + 1) restrictions in more than 1,000 periods
- `feng_giglio_xiu` with controls that are exactly tied
- `four_split`, `harvey_liu`, `feng_giglio_xiu`, `compare_models` and `out_of_sample` with columns in another order, or panels with different dates
- `premia_interval` and `premia_confidence_set` ignored `fixed_b=True` where it does not apply
- gross returns in percent, true/false columns, and characteristics with two names that read the same, such as 1 and "1"

**Added**

- `giglio_liao_xiu`: which of many alphas are positive, such as which funds have skill (Giglio, Liao and Xiu 2021)
- `fama_macbeth` and `advise` warn of a factor that the model leaves out, and `check_data` finds more mistakes in the data
- `lags="llsw"` works with `bootstrap`

**Also changed**

- `beta_test` returns a `BetaTests`, still a tuple of one result per factor
- `advise` warns without `traded`, and `premia_test` with `method="jfm"` or `"clr"` without `factor_means="fixed"`
- most functions are faster and use less memory, above all the bootstraps on daily data

## 2.0.0 (2026-12-24)

[Upgrading to 2.0](https://custombooch-oss.github.io/aptests/upgrading/) says what to change.

**Results that change**

- `premia_test`, `premia_confidence_set` and `premia_interval` with `"grs_far"`, `"gls_lm"` or `"fm_lm"` allow for the sampling error of the factor means. Without it they rejected the true premium of a traded factor up to 25% of the time at the 5% level. `factor_means="fixed"` gives the old results
- `feng_giglio_xiu`: standard errors of a priced factor were too large, most of all with `lags`
- `supervised_pca`: some latent factors have the opposite sign; the premia do not change

**Wrong before, now refused**

- frames whose dates are not in order of time, which changed results with lags or a bootstrap
- one panel in percent beside the other in decimals in the spanning tests

**Added**

- `advise`: which tests suit the data, and why; `evaluate(choose=True)` runs them
- `romano_wolf`, `deflated_sharpe`, `model_confidence_set`, `out_of_sample` and `grs_power`
- `bryzgalova_huang_julliard` and `kozak_nagel_santosh`: SDFs from many factors or portfolios
- `sort_portfolios`, `characteristic_portfolios`, `characteristic_premia` and `monotonicity_test`: from stocks and their characteristics
- `lags="auto"` with `bootstrap`, `lags="llsw"`, `pesaran_cd(robust=True)` and `adjust_pvalues(n_tests=...)`
- pages and notebooks with code to copy

**Also changed**

- arrays in results cannot be written to, and `conf_int` takes `confidence_level` as a keyword only

## 1.5.4 (2026-12-23)

**Wrong without a warning in earlier versions**

- `rsquared_test` with nested models tested the premia of the extra factors, not their prices of covariance risk. With correlated factors it rejected a true null in up to 96% of samples. **Rerun any nested comparison made with an earlier version**
- `lags="auto"` and `"andrews"` depended on the units of the data; results with them change in every function with `lags`
- codes for missing data such as -9999, or -99 in decimals, counted as returns
- `feng_giglio_xiu`: a control could come back into the LASSO path with the wrong sign
- `hj_distance` and `weighted_chi2_sf` with about 500 or more assets or weights gave p-values of 0, 0.5 or 1
- `premia_interval` with `"gls_lm"` could leave out part of the set
- `compare_models` and `evaluate` with a risk-free rate in percent beside returns in decimals
- dates that appear twice, panels in different time zones, and files with broken rows or dates written in several ways
- `leave_out` and `harvey_liu(baseline=...)` with columns named by numbers, and `harvey_liu` and `hj_factor_selection` with columns in another order
- `four_split`, `fama_macbeth(unbalanced=True)` and `harvey_liu` with a factor that is constant over a block or an asset's own periods
- `traded_premia_test` where a premium equals the factor's mean by construction, `sdf_gmm` with a copy of a test asset, and `giglio_xiu` with more components than the assets allow
- `harvey_liu` with a constant test asset, or a p-value of exactly 0.1 at `confidence_level=0.9`
- factors whose level is about a million times their variation lost digits
- `to_frame()` and `asset_frame()` kept one of two columns with the same name

## 1.5.3 (2026-12-22)

**Wrong without a warning in earlier versions**

- `fixed_b=True` in joint tests: p-values were too small with many restrictions and more than 200 periods, such as 0.036 for 0.05 with 25 restrictions and 300 periods
- `csrt(robust=True)` and `rsquared_value_test(null="one")` with `lags="auto"` or `"andrews"` depended on the order of the assets
- dates with two-digit years, and `2000.10`, were read as other dates
- `read_returns` stopped at some interrupted rows and used only the rows above
- `feng_giglio_xiu` could differ between an array and a data frame of the same data
- `lags="andrews"` now needs more than twice as many periods as moments

**Also fixed:** `evaluate` and `aptests report` take annual returns in decimals.

## 1.5.2 (2026-12-22)

**Fixed**

- returns or a risk-free rate in percent are refused in `evaluate` and `aptests report`; alphas were 100 times too large
- `feng_giglio_xiu` with duplicated candidate factors
- two faults of 1.5.1: ISO dates were refused, and so was a factor among the test assets in `beta_test(null="equal")`

## 1.5.1 (2026-12-21)

Not on PyPI.

**Results that change:** `lags="auto"` chooses one number of lags per call in `fama_macbeth`, `sdf_gmm`, `hj_distance` and the functions built on them. Fixed-b p-values did not match their statistic before.

**Wrong before, now right or refused**

- `feng_giglio_xiu` with exactly tied or duplicated columns
- dates that read differently day-first and month-first, such as `01.02.2000`
- `giglio_xiu` with more than N - 2 components, and infinite returns in `fama_macbeth(unbalanced=True)`

**Also fixed**

- `rsquared_test` and `hj_distance_test` take `dropna=True` with different missing periods, and `csrt` runs with T = N
- the docs say that the J test of `sdf_gmm` and the HJ test reject too often with many assets

## 1.5.0 (2026-12-21)

**Added**

- `fixed_b=True`: p-values and confidence intervals that stay valid with many Newey-West lags (Kiefer and Vogelsang 2005)
- `harvey_liu`: selects factors from many candidates with a bootstrap (Harvey and Liu 2021)
- `feng_giglio_xiu`: whether a new factor adds to many existing ones (Feng, Giglio and Xiu 2020)
- the validation page grades the evidence for every function

## 1.4.0 (2026-12-20)

**Added**

- `fan_liao_yao`: a test of zero alphas for many assets, which names the mispriced ones (Fan, Liao and Yao 2015)
- `four_split`: risk premia with weak factors and a missing factor (Anatolyev and Mikusheva 2022)

**Wrong without a warning before, now refused**

- data that cannot be returns: codes for missing values, dates, prices, gross returns and repeated periods
- net returns in the HJ functions, which need gross returns
- columns with values above 1e8 or below 1e-10 in size
- a bootstrap with fewer than 99 draws

**Also fixed:** `conf_int("bootstrap")` gives percentile intervals for `four_split` too.

## 1.3.0 (2026-12-19)

**Added**

- `align`, `read_returns` and `check_data` (`aptests check`): match, read and check the data
- `compare_models`, `leave_out`, `premia_interval` and `pesaran_cd`
- `lags="andrews"`, and `fama_macbeth(unbalanced=True)` for assets with gaps
- `tests_frame`, `asset_frame()` and `to_frame(kind)`: results as tables

**Wrong before, now refused**

- `lags` of T or more, which gave standard errors close to zero
- text for a true/false option, such as `robust="False"`, which counted as true
- a pandas Series with its names in another order in `premia_test` and `hj_distance(prices=...)`
- `aptests report -o FILE` when `FILE` is one of the data files, which it overwrote

## 1.2.0 (2026-12-10)

**Added**

- `hj_factor_selection` (Gospodinov, Kan and Robotti 2014) and `residual_factor_check` (Kleibergen and Zhan 2015)
- `supervised_pca` and `omitted_factor_check` (Giglio, Xiu and Zhang 2025)
- `to_frame()` on more results, and a shorter printed text

**Wrong before, now right or refused**

- `weighted_chi2_sf`, and with it `hj_distance` and `rsquared_value_test`: very small p-values depended on the units
- masked values in NumPy arrays counted as data
- `premia_test` with fewer return differences than factors, or with assets that the factors span
- bootstraps of `hj_distance` and GLS `fama_macbeth` with N close to T, and `huberman_kandel(robust=True)` with 2N periods or fewer
- `sharpe_model_test`, `rsquared_test` and `hj_distance_test` with the same factors in other units
- `evaluate(dropna=True)` with a missing risk-free rate, and `evaluate` with a risk-free rate of other dates
- series that are constant up to rounding, and R-squared when mean returns do not differ
- `aptests report` lost the first row of some files without a header

**Also fixed:** `giglio_xiu` takes at least as many test assets as periods.

## 1.1.0 (2026-12-09)

**Added**

- `sdf_gmm`, `giglio_xiu`, `traded_premia_test` and `rsquared_value_test`
- `premia_test(method=...)`: Kleibergen's (2009) tests, with `factor_means="estimated"` for traded factors
- `beta_test(null="equal")`, `fama_macbeth(bootstrap=...)` and `TwoPassResult.wald_test()`
- `.plot()` on three results, with `pip install "aptests[plot]"`

**Wrong before, now right or refused**

- date columns of Polars frames were read as returns
- `beta_test` and the spanning tests lost digits when a factor's mean was large beside its variation
- factors, assets or returns that are nearly collinear

**Also changed:** Python 3.11 or newer.

## 1.0.0 (2026-12-09)

The first stable release: from here the public API follows semantic versioning ([Stability](https://custombooch-oss.github.io/aptests/stability/)).

**Added**

- `evaluate` and the `aptests report` command: the main tests in one report
- `alphas`, `csrt`, `beta_test`, `rank_test`, `premia_test` and `premia_confidence_set`
- `rsquared_test`, `sharpe_model_test`, `hj_distance_test`, `sharpe_ratio`, `sharpe_test` and `adjust_pvalues`
- `robust=True` in `grs` and `huberman_kandel`, `lags="auto"`, bootstrap p-values, `dropna=True`, and names from pandas and Polars

**Changed (breaking)**

- every function takes the test assets first, and every option is keyword-only: `fama_macbeth(f, r, "gls")` is now `fama_macbeth(r, f, weighting="gls")`
- `seed` is `rng`, `level` is `confidence_level`, `returns` in `hj_distance` is `test_assets`, and fields of results have new names, such as `HJResult.params` for `lambdas` and `BayesAlphaResult.max_sharpe` for `sh_max`

**Wrong before, now refused**

- constant, collinear or duplicated columns, and pandas inputs with different indexes
- negative weights in `weighted_chi2_sf`, and complex numbers

## 0.2.0 (2026-12-09)

- `bayes_alpha_test`: Bayesian test of zero alphas (Barillas and Shanken 2018)
- the [documentation site](https://custombooch-oss.github.io/aptests/)

## 0.1.1 (2026-12-08)

- an example on the 25 size/book-to-market portfolios, and `CITATION.cff`

## 0.1.0 (2026-12-08)

First release: alpha and spanning tests, `fama_macbeth`, `hj_distance` and `weighted_chi2_sf`.
