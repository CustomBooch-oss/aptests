# Changelog

## 2.0.0 (unreleased)

Added:

- `lags="auto"` with `bootstrap`: the block length comes from the series the bootstrap resamples, by the rule of Politis and White (2004) as corrected by Patton, Politis and White (2009), the longest over the series; the same lags enter the statistic and the result's `lags` holds the number. It equals `b.star(round = TRUE)` of the R package np on 35 series. In `beta_test`, `rank_test`, `fama_macbeth`, `four_split`, `hj_distance` and `harvey_liu`, which refused `"auto"` with `bootstrap` before. With AR(1) residuals of 0.5 the bootstrap beta test rejected a useless factor 7.2% of the time at 5% (validation page, `beta_bootstrap_rates`).
- `lags="llsw"`: Newey-West with the truncation \(1.3\sqrt T\) that Lazarus, Lewis, Stock and Watson (2018) recommend with fixed-b critical values (`fixed_b=True`); 19 lags at T = 240.
- `bryzgalova_huang_julliard` and `BryzgalovaHuangJulliardResult`: Bryzgalova, Huang and Julliard's (2023) Bayesian selection of SDF factors with the continuous spike-and-slab prior (their Propositions 3 and 4, OLS or GLS): each factor's posterior probability of belonging in the SDF, model-averaged prices of risk with intervals, and the model-averaged SDF. A weak or useless factor's price of risk is shrunk to zero. It agrees with the authors' R code (BayesianFactorZoo) within Monte Carlo error; in simulations a factor that prices the assets reached probability 0.97 with T = 1200, while useless ones stayed at their prior 0.5 and their intervals never excluded zero (validation page, `bhj_selection_rates`). New option name `draws`, the length of the chain.
- `characteristic_portfolios`: one long-short portfolio per characteristic from stock returns and characteristics, weighted by cross-sectional ranks as in Kozak, Nagel and Santosh (2020), long and short half a unit each, missing characteristics weighing zero; from arrays (periods x stocks, and periods x stocks x characteristics) or from long pandas or Polars frames matched by date and asset. New data name `characteristics` and option names `date` and `asset`.
- `kozak_nagel_santosh` and `KozakNagelSantoshResult`: Kozak, Nagel and Santosh's (2020) shrinkage SDF on many portfolios, \(\hat b = (\Sigma + \gamma I)^{-1}\bar\mu\) with the prior's root expected maximum squared Sharpe ratio `kappa` chosen by K-fold cross-validation on consecutive blocks (their eq. 30), posterior standard errors; with `n_factors`, the elastic net of their eq. 28 at the L1 penalty that keeps that many coefficients, optionally on principal components (`pcs=True`), solved by the LARS of `feng_giglio_xiu`, so it needs no new dependency. New guide page, Characteristics and the shrinkage SDF.
- `out_of_sample` and `OutOfSampleResult`: each model re-estimated on a rolling or expanding window and judged on the next period: the out-of-sample Sharpe ratio of its tangency portfolio, the root mean square of its alphas (Lettau and Pelger 2020), and the total and predictive R-squared (Kelly, Pruitt and Su 2019); the per-period losses go to the model confidence set (`.model_confidence_set()` keeps the models' names). New option names `window` and `expanding`.
- `model_confidence_set` and `ModelConfidenceSetResult`: Hansen, Lunde and Nason's (2011) model confidence set, with the range or max statistic and a circular block bootstrap (blocks by Politis and White with `lags="auto"`). It gives the same p-values as arch's `MCS` given the same draws. With autocorrelated losses it leaves out an equally good model more often than the level allows (10% to 15% at 90% in simulations, arch's as well; validation page). New data name `losses`.
- `advise` and `AdviceResult`: diagnoses a panel (T against N, autocorrelation, factors without betas, correlated residuals, each by a 5% test) and recommends the tests to run (each a `Recommendation`) with their options and the reasons; `run()` runs them. It leaves out tests that reject far too often on the data at hand (`pesaran_yamagata`, `fan_liao_yao`, `csrt` and `premia_interval` with autocorrelation), judges betas and rank by the bootstrap, and for factors that are not traded recommends `csrt` or `rsquared_value_test` instead of alpha tests. `evaluate(choose=True)` reports the advised tests, with the advice and every advised result (`advice`, `chosen`). New option names `traded` and `choose`.
- `romano_wolf` and `RomanoWolfResult`: which of many alphas (or means) differ from zero with a family-wise error rate near the level, by Romano and Wolf's (2005, 2016) studentised step-down bootstrap, two-sided or for positive alphas only. It uses the correlation between the series, so it finds more than Holm's adjustment
- `deflated_sharpe` and `DeflatedSharpeResult`: Bailey and López de Prado's (2014) deflated Sharpe ratio, the probability that a strategy is better than the best of `n_trials` tried by luck, with the length of sample needed for 95%; with one trial it is their probabilistic Sharpe ratio
- `sort_portfolios`: returns of portfolios sorted on a stock characteristic, equal- or value-weighted, with breakpoints from all stocks or from those marked (NYSE); from arrays or long pandas and Polars frames, with the date and the stock in columns or index levels
- `monotonicity_test`: whether mean returns rise at every step across sorted portfolios, by Romano and Wolf's (2013) conservative test or Patton and Timmermann's (2010), which rejects a true null 61% of the time at 5% when one of four steps is flat and the others are steep
- `characteristic_premia` and `CharacteristicPremiaResult`: Fama-MacBeth regressions of stock returns on characteristics of the period before, for unbalanced panels, with Newey-West, Andrews or fixed-b inference. It equals linearmodels' `FamaMacBeth`
- `grs_power`: the power of the GRS test for a given missing Sharpe ratio (noncentral F), over arrays of sample sizes and numbers of assets
- `adjust_pvalues(n_tests=...)`: adjusts the best few p-values for all the tests that were run; `tests_frame(names=...)` labels the rows
- the summaries of `alphas`, `sharpe_ratio`, `deflated_sharpe` and `romano_wolf` print the 20 assets with the largest t-statistics when there are more than 40
- `pesaran_cd(robust=True)`: valid when volatility moves in common, where the published statistic rejects a true null 15% to 28% of the time at 5%. `advise` uses it. The docstrings of `four_split`, `fan_liao_yao` and `fama_macbeth` now say what a priced missing factor, any missing factor and a noisily measured factor do to them, with rates (`unstated_assumptions`)
- a p-value too small for a float prints as `p < 1e-300`, not `p = 0`; the table of `leave_out` shows factor names in full (two with the same first 18 characters looked alike); `conf_int(0.9)` says to use `confidence_level`
- figures drawn by `.plot()` no longer cut off axis labels and asset names, and can be seen in a dark style
- `read_returns` names the index `date` when the file has no name for it (it was `Unnamed: 0`), and says what to do with cells such as `1.5%`
- docs: four pages with code to copy, on real data: the GRS test, Fama-MacBeth regression, useless factors, and coming from R or Stata, with the numbers R and Stata's manual give; three are also notebooks (`notebooks/`, written by `scripts/notebooks.py`). The validation page says how error is told from simulation noise

Changed (`scripts/changes_in_2_0.py` prints the before-and-after figures quoted here and below, with either version installed):

- `premia_test`, `premia_confidence_set` and `premia_interval`: `factor_means` defaults to `None`, which is `"estimated"` for `"grs_far"`, `"gls_lm"`, `"jgls"` and `"fm_lm"`, and `"fixed"` for `"jfm"` and `"clr"`, which have no correction. With a traded factor the old default over-rejected a true premium (GLS-LM and CLR 25% at the 5% level, validation page); the new one rejects 4.3% to 5.6% with the methods it covers (`"clr"` still over-rejects). Results of `"grs_far"`, `"gls_lm"` and `"fm_lm"` change unless `factor_means="fixed"` is passed, which gives the 1.x results; `"ar"`, `"jgls"`, `"jfm"` and `"clr"` are unchanged.
- `feng_giglio_xiu`: the terms of the variance are centred at their mean, as in the paper's proof of Theorem 1 (Theorem 2 is printed without it). With `lags`, each lag added \(\hat\lambda_g\hat\lambda_g'\), so the standard error of a priced factor was too large: 1.86 against an actual spread of 1.38 with 12 lags and a loading of 8 (T = 480), now 1.29. The test of a zero loading is unaffected
- arrays in results cannot be written to (copy one to change it), and `AdviceResult` keeps its own copy of the data. Writing to `kappa_grid` of `kozak_nagel_santosh` changed the grid of every later call
- `conf_int` takes `confidence_level` as a keyword only, as every other option: `conf_int("robust", confidence_level=0.9)`
- `fama_macbeth(bootstrap=...)` with OLS weights, `out_of_sample` and `feng_giglio_xiu` are 4 to 8 times as fast with hundreds of test assets, with the same results
- the modules import only from layers below them (date parsing, long-run covariances, the LASSO path, input checks and results each have their own); names are imported from `aptests` as before

Fixed (besides every fix of 1.5.1 to 1.5.4, below):

- `evaluate` with `lags="auto"`, `"llsw"` or `choose=True` gives in its header the number of lags each test used, not just `auto`
- `kozak_nagel_santosh(n_factors=...)` uses the LASSO path of 1.5.2 (see there)
- `lags="auto"` no longer fails on 7 or fewer periods
- `kozak_nagel_santosh` refuses folds of one period (it returned the smallest kappa with warnings)
- `model_confidence_set` refuses negative lags and samples too short for its bootstrap; `out_of_sample` names the model and window whose factors are collinear within the window (a numpy error before), and its default window fits the widest model; true-or-false options of `out_of_sample` and `model_confidence_set` are checked
- `traded_premia_test` gives a statistic of 0 (p = 1) where a factor's premium equals its mean by construction (GLS without an intercept and with the factor among the test assets); the p-value was made of rounding error and rejected 43% of the time
- `four_split` and `fama_macbeth(unbalanced=True)` refuse a factor that is constant over a block or an asset's own periods at any level; at most levels other than 0 rounding error passed for variation and gave betas such as -4e14
- `wald_test(fixed_b=True)` after `lags="andrews"` says that fixed-b needs a number of lags; `asset_frame()` refuses repeated factor names, of which it kept one; `residual_factor_check` refuses factors that fit the test assets exactly
- `align` and the command line match Polars dates with a time zone by local time instead of UTC, and refuse two rows in one month of otherwise monthly data, which made them match by day and drop months
- `characteristic_portfolios` with frames orders text dates (`02/2001`) by time instead of alphabetically, which paired returns with later characteristics, and so returns them as dates and refuses labels that are not dates (`t001`); refuses frames without a common asset, whose portfolios were all zero, and -99.99 and -999 among the returns; takes nullable columns and characteristics that start before the returns
- `check_data` takes frames whose rows were filtered (their row numbers were read as dates); `aptests check` explains a file without factors instead of a traceback; `--factor-columns` takes a quoted name with a comma; a first header with a digit (`date1`) is read
- `bryzgalova_huang_julliard` draws the covariance from the generator itself: scipy's inverse-Wishart draws differ between its versions, so the same `rng` gave other draws with another scipy. Results with a given `rng` change once. The result holds `spike`, `prior_inclusion` and `intercept`, and that of `feng_giglio_xiu` `folds` and `repeats`
- `weighted_chi2_sf`, and so the p-values of `hj_distance` and `rsquared_value_test`, keep about ten correct digits however small they are; below 1e-13 they were rounding error or 0
- `lags="andrews"` needs more than twice as many periods as moments: with fewer their covariance cannot be inverted, and `rank_test` could give a statistic of -1e17 with p = 1
- `supervised_pca` gives its latent factors the same signs in every order of the test assets, and `feng_giglio_xiu` takes the largest of equally good penalties and no control that enters exactly at the chosen one; rounding error decided both, so the same data as an array and as a data frame could give other controls and estimates. Arrays and data frames now give the same results to the last digit
- `out_of_sample` refuses a model whose factors do not move out of sample (its Sharpe ratio was NaN); results that hold data frames (`advise`, `evaluate(choose=True)`) can be compared; `to_markdown` keeps a column name with a line break on one row
- `harvey_liu`: refuses a constant test asset, whose rounding error took over the statistic, and with `unbalanced=True` factors that are constant or collinear over an asset's own periods (a numpy error or a wrong number before); leaves out assets that the model fits exactly; refuses `market_values` with the columns in another order; `baseline` takes one name (`"mkt"` was read letter by letter)
- `hj_factor_selection` refuses `prices` in another order than the test assets, as `hj_distance` does; it paired them by position
- `harvey_liu` and `model_confidence_set` select at a p-value of exactly 0.1 or 0.2 with `confidence_level` 0.9 or 0.8, which rounding error decided
- `sdf_gmm` refuses a copy of a test asset, which counted in the degrees of freedom of its J test
- returns that were refused and are taken: Treasury bills, as persistent as a price level, among test assets and benchmarks, and in percent near 1 as about 1980; options that expire worthless in `hj_distance` (a gross return of 0) and baskets of them that do on the same days; whole-number factors such as 205,000 claims, which passed for dates
- `giglio_xiu` never uses more components than the test assets allow, not counting copies and portfolios of others (with copied assets the zero-beta rate's standard error was 0, or numpy raised an error)
- `model_confidence_set` refuses models whose losses differ by rounding error only, such as one model with its factors in percent
- `premia_interval` gives no warning when the factor is one of the test assets; `kozak_nagel_santosh(pcs=True)` runs with one portfolio; `feng_giglio_xiu` names a tested factor that is also a control
- `evaluate` and the `report` command take annual returns in decimals, whose typical size can exceed 0.2 (up to 0.4 in `report`): a column counts as percent only if it also holds a value below -1.5, a loss that returns in decimals cannot have (1.5.2 refused any column with a typical size above 0.2); the message names the column
- `evaluate`'s notes on which tests assume independent errors name only the tests in the table, and the HJ test's note gives that test's own rejection rates
- `bryzgalova_huang_julliard` and `feng_giglio_xiu` take numpy numbers as options; `adjust_pvalues` raises a TypeError for text
- `bryzgalova_huang_julliard` gives no warnings when an inclusion weight is drawn at 0 or 1 (a small `prior_inclusion`) and refuses a `prior_inclusion` that is not two finite positive numbers; `characteristic_portfolios` with frames ignores characteristics dated after the last return
- `rsquared_test` with nested models tested the risk premia of the extra factors, which says whether the R-squared are equal only if the factors are uncorrelated; it now tests their prices of covariance risk \(V_f^{-1}\gamma\), as in Kan, Robotti and Shanken (2013). With an extra factor whose correlation with the other is 0.8 it rejected a true null in 96% of samples at the 5% level (now 4%; `scripts/validation.py nested_rsquared_size`). All earlier releases are affected
- `lags="auto"` and `"andrews"` do not depend on units any more: the rules add up moments that can be in different units (a premium and an intercept, two factors, a mean and a square), so `sharpe_ratio`, `sharpe_test`, `sdf_gmm` and `huberman_kandel(robust=True)` gave other results for returns in percent than in decimals, and the other tests of several factors when one factor was rescaled. Each moment is now first divided by its root mean square, and a Sharpe ratio uses its own influence function. The number of lags `"auto"` chooses can differ from 1.5
- `leave_out` and `harvey_liu(baseline=...)` take a number as a column's name only, not as its position, when the columns are named by numbers: `[0, 1]` left out one column of two; `evaluate`'s report says that the intercepts test a model of traded factors only
- regressions on factors whose level is very large beside their variation (from about a million times) keep their digits, as the factors are centred first; `harvey_liu` and `huberman_kandel(robust=True)` refuse such factors
- frames in which a date appears more than once are refused: two downloads joined with an overlap counted its periods twice
- frames whose dates are not in order of time are refused: `out_of_sample` predicted the past from the future on frames with the newest period first, and shuffled rows changed results with lags or a bootstrap (dates as text or as numbers such as 200001 count too); `read_returns` returns the rows in order of time
- `feng_giglio_xiu` refuses controls that share a name: `selection_frequency` kept one of them
- the LASSO path of `feng_giglio_xiu` and `kozak_nagel_santosh(n_factors=...)`: a control that had just left the path could come back at once through rounding, with the wrong sign, and every smaller penalty was then wrong. It happened in one of ten paths with correlated controls, mostly at penalties too small to be chosen
- `feng_giglio_xiu` with controls that are exact combinations of others (a full set of month dummies): cross-validation leaves out the penalties so small that the LASSO is not defined, and a given `penalty` as small is refused; it used the last selection it had reached
- the p-values of `hj_distance` with about 500 or more test assets, and `weighted_chi2_sf` with as many weights, could be 0, 0.5 or 1 whatever the statistic: a product over the weights overflowed
- `premia_interval` with `"gls_lm"` could leave out the narrow part of the set around the premium that fits worst, when some test assets track the factor closely (index and leveraged funds); the zeros of the statistic are now found exactly
- `bryzgalova_huang_julliard` with no more test assets than coefficients started from a variance that was rounding error, so the same `rng` gave other draws on another machine
- `kozak_nagel_santosh(pcs=True)` gives the principal components the same signs on every machine (loadings with a positive sum); LAPACK's signs differ between libraries, and so did the signs of the coefficients
- `read_returns` and the command line: a broken row or a note inside the table is refused in every date style, such as `Fri 31 Dec 1999` or `1999 Dec`, where reading stopped there and used the rows above; a last row that is cut off or lacks its date, and a column of dates written in several ways, which pandas guesses one by one (`200901` beside `2010-07-31` became September 2001), are refused; French's daily factors are read again (two of his notes have as many commas as each other); `2000.1` is refused when nothing in the file says whether it is January or October, and decimal years (`1995.25`) are, which were read as January; a second table that goes on after the end of the first is refused, not left out; `1980-1` to `1980-4` in every year is refused, as it can be quarters or months; months written `2000m1`, `2000M01` or `2000-M01` are read; month names that start in May, notes that a spreadsheet padded with empty cells and dates stamped UTC are read; `6307` is refused, not read as the year 6307
- `huberman_kandel`, `kempf_memmel`, `kan_zhou_f2` and `step_down` refuse one panel in percent beside the other in decimals, which took a true null from p = 0.14 to 3e-211
- `characteristic_portfolios` refuses codes for missing characteristics such as -999, whose stocks ranked lowest
- `characteristic_portfolios` with frames refuses a date that only a few stocks have between dates with many, such as a delisting return dated within the month: it counted as a period, and the month's own return became zero
- `align` and `check_data` refuse panels in different time zones, which they matched by each panel's local day, so that rows could be paired a day apart; `characteristic_portfolios` refuses a missing asset name, whose rows it dropped without a word; dates written `102010` or `10312010` are refused, not read as the year 1020
- codes for missing data other than Kenneth French's are refused among returns and factors too: -9999 in any unit, and in decimals -99, -99.9, CRSP's -44 to -88, 99, 999 and hundredths such as -9.99. One -9999 left in 240 months moved a t-statistic from 1.0 to -6.5. In percent, where a stock can lose 99%, `check_data` reports a -99 instead
- `evaluate` and `compare_models` refuse a risk-free rate beside returns in decimals that exceeds 0.3 in any period (a rate in percent whose typical value is below 0.2 passed for decimals), unless the returns are as large, as yearly ones with high inflation, and `evaluate` refuses test assets whose typical size is above 1 (counts, volumes)
- `align` matches quarters dated at their start with quarters dated at their end
- long samples of rounded or thinly traded returns are no longer refused as repeated data because two periods agree by chance
- `alphas().to_frame()` and `leave_out().to_frame()` refuse repeated factor names, of which they kept one column; the summary of `model_confidence_set` prints a level of 0.975 as 97.5%, not 98%; `evaluate`'s header also names the tests for which `lags="auto"` chose 0
- `lags="andrews"` in `sdf_gmm`: the moments of its J test are combinations of one another, and what rounding left of them was fitted on some machines (macOS), which then refused the data
- `weighted_chi2_sf` returns 0 far beyond the range of floats instead of a SciPy error, and 1 far below the mean, where it could return 0.5 for weights that differ by a factor of millions

## 1.5.4 (2026-12-23)

Fixed. These gave wrong results without a word, and are in earlier releases too:

- `rsquared_test` with nested models tested the risk premia of the extra factors, which says whether the R-squared are equal only if the factors are uncorrelated; it now tests their prices of covariance risk \(V_f^{-1}\gamma\), as in Kan, Robotti and Shanken (2013). With an extra factor whose correlation with the other is 0.8 it rejected a true null in 96% of samples at the 5% level (now 4%). **Rerun any nested comparison made with an earlier version**
- `lags="auto"` and `"andrews"` depended on units: the rules add up moments that can be in different units (a premium and an intercept, two factors, a mean and a square), so `sharpe_ratio`, `sharpe_test`, `sdf_gmm` and `huberman_kandel(robust=True)` gave other results for returns in percent than in decimals, and the other tests with `lags` when one factor was rescaled. Each moment is now divided by its root mean square first. Results with these two options change in every function with `lags`; those with a number of lags do not. `"andrews"` in `sdf_gmm` no longer fails on some data as not stationary
- codes for missing data other than Kenneth French's are refused among returns and factors: -9999 in any unit, and in decimals -99, -99.9, CRSP's -44 to -88, 99, 999 and hundredths such as -9.99. One -9999 left in 240 months moved a t-statistic from 1.0 to -6.5. In percent, where a stock can lose 99%, `check_data` reports a -99 instead
- `feng_giglio_xiu`: in the LASSO path a control that had just left could come back at once through rounding, with the wrong sign, and every smaller penalty was then wrong (one of ten paths with correlated controls, mostly at penalties too small to be chosen). With controls that are exact combinations of others (a full set of month dummies) cross-validation leaves out the penalties so small that the LASSO is not defined, and a given `penalty` as small is refused. Controls that share a name are refused, as `selection_frequency` kept one of them
- the p-values of `hj_distance` with about 500 or more test assets, and `weighted_chi2_sf` with as many weights, could be 0, 0.5 or 1 whatever the statistic: a product over the weights overflowed
- `premia_interval` with `"gls_lm"` could leave out the narrow part of the set around the premium that fits worst, when some test assets track the factor closely (index and leveraged funds)
- `evaluate` and `compare_models` refuse a risk-free rate in percent beside returns in decimals also when its typical value is below 0.2; `compare_models` did not check, and its HJ distance was wrong. `evaluate` takes a high yearly rate in decimals beside returns as large, and refuses test assets whose typical size is above 1 (counts, volumes)
- frames in which a date appears more than once are refused: two downloads joined with an overlap counted its periods twice
- `read_returns` and the command line: a broken row or a note inside the table is refused in every date style, where reading stopped there and used the rows above; a last row that is cut off or lacks its date, a column of dates written in several ways (`200901` beside `2010-07-31` became September 2001), dates written `102010`, and quotes that are not closed are refused. `read_returns` returns the rows in order of time
- `align` and `check_data` refuse panels in different time zones, which they matched by each panel's local day, so that rows could be paired a day apart; `align` matches quarters dated at their start with quarters dated at their end, and dates them as quarters; `read_returns` drops the time zone of dates such as `2000-01-31T00:00Z`
- `leave_out` and `harvey_liu(baseline=...)` take a number as a column's name when the columns are named by numbers that could be positions too, such as 1 to 25: `[0, 1]` left out one column of two
- `harvey_liu` selects at a p-value of exactly 0.1 with `confidence_level=0.9`, which rounding error decided
- `traded_premia_test` gives a statistic of 0 (p = 1) where a factor's premium equals its mean by construction; the p-value was made of rounding error
- `four_split` and `fama_macbeth(unbalanced=True)` refuse a factor that is constant over a block or an asset's own periods; at most levels other than 0 rounding error passed for variation and gave betas such as -4e14
- `harvey_liu` refuses a constant test asset, whose rounding error took over the statistic, factors constant or collinear over an asset's own periods, and `market_values` with the columns in another order; `hj_factor_selection` refuses `prices` in another order than the test assets, which it paired by position
- `sdf_gmm` refuses a copy of a test asset, which counted in the degrees of freedom of its J test
- `giglio_xiu` never uses more components than the test assets allow, not counting copies and portfolios of others
- regressions on factors whose level is very large beside their variation (from about a million times) keep their digits
- `alphas().to_frame()`, `asset_frame()` and `leave_out().to_frame()` refuse repeated names, of which they kept one column

Also: Treasury bill returns among test assets or benchmarks are no longer refused as a price level; `residual_factor_check` refuses factors that fit the test assets exactly, and `harvey_liu` and `huberman_kandel(robust=True)` factors that vary by less than a hundred thousandth of their size; `weighted_chi2_sf` keeps about ten digits however small the p-value is; long samples of rounded returns are no longer refused as repeated data because two periods agree by chance; `harvey_liu` takes one name as `baseline`.

## 1.5.3 (2026-12-22)

Fixed. All four gave wrong results without a word and are in earlier releases too:

- `fixed_b=True` in joint tests (`grs`, `beta_test`, `premia_test`, the Wald tests): p-values were too small with many restrictions and more than 200 periods, because only the 200 largest eigenvalues of the reference distribution were drawn. A test whose exact p-value is 0.05 got 0.036 with 25 restrictions and T = 300, and 0.0007 with 100. They are now exact without lags (Hotelling's test) and use every eigenvalue with lags; with 200 periods or fewer nothing changes beyond simulation error, and t-tests change within it. The first call with 100 restrictions takes some seconds, and up to a minute with thousands of periods
- `csrt(robust=True)` and `rsquared_value_test(null="one")` with `lags="auto"` or `"andrews"`: the result depended on the order of the test assets, as the lags were chosen in an arbitrary basis of the portfolios orthogonal to the betas. Over 30 orders of the same 25 assets the lags ran from 0 to 12 and the p-value from 0.48 to 0.69. Other values of `lags` are unaffected
- `read_returns`, `align`, `check_data` and the command line refuse dates with two-digit years (`Jul-63`, `1/31/65`): pandas puts the year 63 in 2063 or reads it as a day, so months were dropped or put out of order. `2000.10` is read as October; it became January, as pandas reads the column as numbers
- `read_returns` and the command line refuse a table interrupted by a dated row with too many fields, a quoted date or a month's name, or by comment lines: they stopped reading there and used the rows above

## 1.5.2 (2026-12-22)

Fixed (the first three came in with 1.5.1, which never reached PyPI):

- `read_returns`, `align` and the command line read ISO dates again: 1.5.1 refused daily dates (`2000-01-03`, "cannot read the dates") and month-start dates (`2000-02-01`, "read differently day-first and month-first"), as written by `DataFrame.to_csv`. The day-first check now applies only to dates that do not start with the year, and a day above 12 settles the order either way, so `01/05/2000, 01/13/2000` reads month-first and `01/02/2000, 13/02/2000` day-first; one row in another format (`Jan 2000`) no longer switches the check off
- `beta_test(null="equal")` takes a factor among the test assets again: 1.5.1 checked the test assets instead of their differences, on which the test runs, for being spanned by the factors. Errors now name the differences (`'a - e'`)
- The LASSO path inside `feng_giglio_xiu` no longer lets the copy of a column that has just left the path enter in its place, which gave a solution that is not the LASSO's (for duplicated candidate factors only). Checked against the optimality conditions on several thousand small designs: exact with duplicated columns, orthogonal ties and continuous data; with exactly tied columns in discrete data (small integers) a few designs in a thousand still give a path slightly off the LASSO's, as in 1.5.1 (1.5.0: about 2%)
- `evaluate` and the `report` command refuse test assets or a risk-free rate in percent (a typical value above 0.2 per period), which gave alphas 100 times too large and a gross return of 1 + r for the HJ distance that is not one; the command line already converts with `--percent`, and now refuses percent files without it instead of warning (`check` still warns)

Tests and CI: the exact-ties test of the LASSO path uses columns that are tied bit for bit, against the closed-form solution (scikit-learn's own path is wrong there); CI tests Python 3.11 with the newest versions as well as the oldest; the docs workflow grants Pages permissions only to its deploy job, and the publish workflow does not keep the checkout token.

## 1.5.1 (2026-12-21)

Fixed:

- `lags="auto"` chooses one number of lags per call and uses it for every covariance: in `fama_macbeth` (and so `traded_premia_test`, `rsquared_test` and `leave_out`) and `sdf_gmm` from the moments of the misspecification-robust covariance, in `hj_distance` from the moments of its test. Each covariance chose its own before, while `lags` reported the largest and fixed-b p-values used it, so they did not match their statistic (by up to 0.05 at T = 120). Standard errors with `lags="auto"` change accordingly; integer lags are unaffected. `hj_distance_test` takes its lags only where a covariance is used. A test that would still choose two lags refuses `fixed_b=True`
- The LASSO path inside `feng_giglio_xiu` is exact with exactly tied or duplicated columns, as scikit-learn's; it used to leave out tied columns or stop at a duplicate
- `read_returns` and the command line refuse dates that read differently day-first and month-first (`01.02.2000`), which were read month-first, and read dates saved from a float column (`200001.0`), which became times on 1 January of year 1. `align` and the command line match annual data by year, so `2000` matches `2000-12-31`
- `giglio_xiu` refuses `n_components` above N - 2, where the zero-beta rate and premia fit the mean returns exactly (standard errors near 0 and an R-squared above 1)
- `lags="auto"` no longer fails on `fama_macbeth` when the mean returns do not differ
- `fama_macbeth(unbalanced=True)` refuses infinite returns, which it took as missing
- `rsquared_test` and `hj_distance_test` with `dropna=True` drop the periods missing in either model, as `compare_models` does; they refused before
- `csrt`: the finite-sample test runs with T = N, as its F distribution allows; the robust one needs T > N and says so (both were refused as collinear)
- `evaluate` with `lags="auto"` gives in its header the number of lags each test used
- `feng_giglio_xiu` takes numpy numbers as penalties; `adjust_pvalues` raises a TypeError for text
- `beta_test(null="equal")` names the collinear test assets as given; `rank_test` and `premia_test` with `intercept=True` state their minimum periods in the user's N
- A non-traded factor near 1 is still refused as gross returns, but the message says it can be passed minus its mean, which changes no beta, premium or SDF
- The HTML report no longer marks stars inside names (`Mkt*RF`) as significance stars; `aptests check` gives no numpy warning when every test-asset value is missing
- Building from source needs hatchling 1.27, not 1.24 as stated: 1.24 and 1.25 refuse the `license-files` list, and 1.26 leaves the licence out of the metadata. The published 1.5.0 wheel was built with hatchling 1.33 and is unaffected

Docs:

- The J test of `sdf_gmm` and the HJ test of `hj_distance` over-reject when N is not small relative to T: with 25 test assets priced exactly by one factor, 27% and 25% at the 5% level with T = 120, 14% and 13% with T = 240, 8% with T = 600, where the exact GRS test kept 5% (10,000 samples). Their docstrings, guides and the validation page say so, a weekly check (`gmm_many_assets_size`) measures it, and `evaluate` notes it under both tables when T < 25 N

## 1.5.0 (2026-12-21)

Added:

- `fixed_b=True`: p-values and confidence intervals from the fixed-b distribution of Kiefer and Vogelsang (2005) for the Newey-West lags used, which keep their size when `lags` is not small relative to T (the chi-square and normal ones reject a true null 21% of the time at the 5% level with 120 lags in 240 months). It is an option of `grs` and `huberman_kandel` (with `robust=True`), `beta_test` (with `robust=True`, without `bootstrap`), `premia_test` (`method="ar"`), `sharpe_test`, `traded_premia_test`, `rsquared_test`, `sharpe_model_test` and `hj_distance_test`, and of `pvalues`, `conf_int` and `wald_test` on the results whose covariance is a Newey-West one alone. The reference distribution is simulated once per number of restrictions and bandwidth, and its critical values agree with Kiefer and Vogelsang's within 1%. The tests report it as `fixed-b` with `df = (p, b)`, `b = (lags + 1) / T`. In simulations with T = 240 the fixed-b t-tests of alphas rejected 4.8% to 5.0% at every number of lags from 0 to 120 (the usual ones 5.1% to 21.0%); fixed-b does not repair too few lags for autocorrelated residuals (validation page, `fixed_b_rates`, `fixed_b_truncation`).
- `harvey_liu` and `HarveyLiuResult`: Harvey and Liu's (2021) bootstrap selection of factors from many candidates. Each step adds the candidate that most shrinks the test assets' scaled intercepts, if the bootstrap distribution of the best of all candidates under the null (each candidate replaced by its part explained by the factors already selected) says it is significant. Mean or median statistics, value weights (`market_values`), blocks of periods (`lags`), and individual stocks with missing returns (`unbalanced=True`, where the null is imposed asset by asset so that it holds over each asset's own periods). In simulations it selected a useless candidate 2.7% of the time at 5% when the candidates have mean 0, but 20.5% when their means are 0.5% a month, because the null demeans them; the docstring, guide and validation page say so (`harvey_liu_rates`).
- `feng_giglio_xiu` and `FengGiglioXiuResult`: Feng, Giglio and Xiu's (2020) test of whether a new factor adds to a zoo of existing ones. A double-selection LASSO (Belloni, Chernozhukov and Hansen 2014) picks the controls that explain mean returns and those whose exposures track the new factor's; the new factor's SDF loading then comes from the regression on both, with the paper's standard errors. Penalties by cross-validation over random folds of periods, averaged over repeated splits as in the paper, or given; `selection_frequency` shows how stable the selection is; the single-selection estimate is kept for comparison. The LASSO path is computed by least angle regression (Efron, Hastie, Johnstone and Tibshirani 2004), so NumPy and SciPy remain the only dependencies; it matches scikit-learn's to 1e-9. In the paper's simulation design the t-test rejected a true loading 5% to 6% of the time at 5% with 50 controls and 200 assets, and double selection removed the bias of the single selection; with as many controls as test assets (100 each) it rejected 13% (`feng_giglio_xiu_rates`).

Docs:

- The validation page grades the evidence for every public function: A (equals an independent implementation that was run, and simulations), B (published results or the authors' code transcribed, and simulations), C (identities, numerical derivatives and simulations) or D (simulations only; none). A test keeps every public function in the table.
- The README is shorter and starts from what the package is for: what it offers, a quick start, a table of questions and functions, and how the results are checked. The list of checks it repeated is on the validation page, and the references moved to a new References page, which adds seven papers that methods already followed (Fan, Liao and Yao 2015; Anatolyev and Mikusheva 2022; Kiefer and Vogelsang 2005; Sun 2014; Pesaran 2021; Ferson and Foerster 1994; Kleibergen and Zhan 2015).
- Every simulation figure in the docs comes from 10,000 samples, from `scripts/validation.py`, where some had 500 to 2,500. Nine checks are new (`lag_size`, `grs_robust_size`, `gls_coverage`, `fan_liao_yao_short_samples`, `bootstrap_coverage`, `rsquared_value_size`, `giglio_xiu_coverage`, `four_split_coverage`, `sdf_gmm_size`), and all run weekly. Figures that moved beyond rounding: 95% bootstrap intervals from `fama_macbeth` with 9, 19 and 49 draws cover 77%, 87% and 91% (1.4.0 said 79%, 88% and 93%; 93% with 99 draws, 95% with 999); `grs(robust=True)` with 25 assets at T = 240 rejects 14.4% (15.6%); GLS `fama_macbeth` intervals at T = 30 cover 84% to 86% (85% to 87%); a 5% t-test with 120 lags at T = 240 rejects 21% (22%); `fan_liao_yao` at T = 120, N = 300 rejects 27% (26%). The comparison of `fan_liao_yao` with the authors' replication formulas is also from 10,000 samples (1,000 before): at T = 60, N = 200 the paper's J rejects 52% (48%). `scripts/validation.py` runs its samples in parallel with `APTESTS_WORKERS`.

## 1.4.0 (2026-12-20)

Added:

- `fan_liao_yao` and `PowerEnhancementResult`: Fan, Liao and Yao's (2015) power-enhanced test of alpha = 0 for many test assets, which, with several hundred periods, keeps its size and rejects when only a few assets are mispriced, and names them; `to_frame()` gives each asset's alpha, t-statistic and screen result. Validated in the paper's simulation design (validation page).
- `four_split` and `FourSplitResult`: Anatolyev and Mikusheva's (2022) four-split estimator of the risk premia, consistent with weak factors and a factor missing from the model, with their standard errors. `bootstrap` adds a bootstrap covariance and `traded_premia_test()`, a test, factor by factor, that traded factors' premia equal their means. The paper's own test of that, with the first term of their covariance, is left out: it rejected true premia 21% to 59% of the time at the 5% level in simulations with a missing factor (validation page).

Changed:

- Every test refuses data that cannot be returns, which before gave confident and wrong results without a sign of a mistake: Kenneth French's missing-value codes (-99.99, -999) left in, a date or row-number column, prices, index levels, cumulative returns or log prices among the test assets, gross returns (except in the HJ functions, which require them), true/false values, and periods repeated exactly (data stacked twice). Factors may still be levels, as non-traded factors can be. Returns in percent are still accepted. On simulated data where the model holds, French's -99.99 codes made `grs` reject at p = 0.002, gross test assets at p = 0, and a date column among the factors gave a premium of -44.
- `fama_macbeth` with OLS weights refuses a constant test asset, as GLS and the alpha tests already did.
- A bootstrap needs at least 99 draws (0 for none), in every function and in `aptests report --bootstrap`. With fewer, a 1% test can never reject, and in simulations 95% intervals from `fama_macbeth` with 9, 19 and 49 draws covered the true premia 79%, 88% and 93% of the time (94% with 99).
- Repeated periods are also refused in a single series or two (`sharpe_ratio`, `sharpe_test`), where runs of periods holding at least 12 different values are compared, and in `fama_macbeth(unbalanced=True)`.
- `compare_models` checks every model's factors as the other functions do: gross factors gave a maximum Sharpe ratio of 52 beside "n/a" for every test. The risk-free rate of `evaluate` and `compare_models` is checked for missing-value codes, dates and row numbers.
- `evaluate` and `compare_models` refuse `lags` of T or more, and `evaluate` a seed numpy refuses, before running anything; they gave a report of "n/a" cells. `Evaluation.save` refuses names that do not end in .html, .htm, .md or .txt, as the command line does (it wrote text to a .pdf).
- `premia_test` refuses premia, and `premia_confidence_set` grid values, above 1e8 in size (they overflowed to p = nan with a warning), and `bayes_alpha_test` a `sharpe_multiple` so large that the prior overflows.
- Docs: measured sizes for `grs(robust=True)` by number of test assets (5.0% with 1, 15.6% with 25 at T = 240; Ferson and Foerster 1994), coverage of GLS `fama_macbeth` intervals by T (85% to 87% at T = 30 with 25 assets), the sizes of `fan_liao_yao` for T between 60 and 300, how p-values degrade as `lags` grows towards T (a 5% t-test rejects 22% of the time with 120 lags at T = 240; Kiefer and Vogelsang 2005), and a list in getting-started of mistakes no check can catch.
- The HJ functions refuse test assets that do not look like gross returns (positive, with a median between 0.5 and 2) when `prices` is left out: net returns gave a distance of about 20 and returns in percent p = 5e-17, with no sign of a mistake. Pass `1 + r`.
- The spanning tests (`huberman_kandel`, `kan_zhou_f2`, `kempf_memmel`, `step_down`) say in their docstrings that they need total returns: with excess returns a model that prices the assets is rejected (p = 2e-196 in a simulation).
- `tests_frame` given a list says to pass the results as separate arguments.
- `adjust_pvalues` given test results points to `tests_frame(..., method=...)`, and names NaN p-values. Unequal numbers of periods that look like a transposed panel say so. `TestResult` holds plain floats, so its repr no longer shows `np.float64(...)`.
- `aptests report` refuses an `--output` that does not end in .html, .md or .txt (it wrote text to any name), prints the subcommand's usage with its errors, and, when the factors file has a risk-free column, gives the full flags for Kenneth French's files.
- Docs: "Which test do I need?" lists `kan_zhou_f1`, `rsquared_value_test`, `residual_factor_check`, `premia_confidence_set`, `hj_factor_selection` and the four-split traded test; the multiple-testing guide shows `tests_frame(..., method=...)`; getting-started says how to see wide tables and print tuples of results; the API page lists `SE_TYPES`.
- The weekly simulations run one job per check, since together they take longer than GitHub's six-hour limit; `scripts/validation.py` runs the checks named on the command line.

Fixed:

- Every function refuses a column whose largest value is above 1e8 or below 1e-10 in size (zero columns aside), with a message to rescale it. Data scaled by 1e20 or more, or 1e-20 or less, gave wrong results without a warning (least squares dropped the intercept or a factor; `grs` returned p = 1), and squares overflowed from about 1e80. The spanning tests also refuse benchmarks and test assets a million times apart in size, where they lost the alphas.
- A bootstrap resample that leaves the data degenerate (a factor non-zero in only a few periods, say) now raises one `ValueError` that says so, in `fama_macbeth`, `four_split` and `hj_distance`; `fama_macbeth` let NumPy's `LinAlgError` escape. When the resamples hold too few distinct periods, the message says to use more periods (it said fewer test assets).
- `conf_int("bootstrap")` gives percentile intervals for every result with bootstrap draws, `four_split` included (it gave normal ones). A wrong `confidence_level` is named in the error (it said "level"), and a non-number raises `TypeError`.
- The size limit is checked after `dropna` drops periods, so a wrong value in a dropped period no longer stops the run, and its message speaks of values, not returns, since it also covers prices and the risk-free rate.
- `four_split` names the factor and the block (with its periods) where a factor is constant or collinear; `fan_liao_yao` refuses repeated test-asset names; `threshold_c` and `threshold_p` of the wrong type raise `TypeError` naming them.
- `fama_macbeth` and the functions built on it judge whether the betas are collinear with each column scaled to length 1, so betas of very different sizes (returns 1e14 times larger than the factors) are no longer refused as collinear.

## 1.3.0 (2026-12-10)

Added:

- `align`: matches two or more panels by date, pandas objects with a date index or Polars frames with a date column. Monthly data are matched by month, so month-start and month-end dates match.
- `read_returns`: reads a CSV file of returns, such as Kenneth French's as downloaded, with the reader of `aptests report`.
- `check_data` and `DataCheckResult`: gaps in the dates, missing values and the periods `dropna=True` would cost, columns that look like percent, gross returns, prices or dates, leftover -99.99 and -999 codes, constant and collinear columns, and the functions that cannot run on the data, with the reason. `aptests check` does the same on CSV files.
- Every result records `nobs`, `n_dropped` (the periods `dropna=True` left out, also in the printed text) and, where the function takes `lags`, the number of lags used, so also the one `lags="auto"` chose.
- `to_frame(kind, confidence_level=...)`: estimates, standard errors, t-statistics, p-values and confidence bounds for one type of standard error. `to_frame()` is unchanged.
- `asset_frame()` on the results of `fama_macbeth`, `sdf_gmm`, `giglio_xiu` and `supervised_pca`: pricing errors, and for `fama_macbeth` mean returns, fitted means and betas, labelled by test asset.
- `tests_frame`: several test results as one table, with p-values adjusted for multiple testing if asked.
- `compare_models` and `ModelComparisonResult`: several factor models side by side on the same test assets and periods (GRS, the Fama-French alpha statistics, the factors' Sharpe ratio, cross-sectional R-squared and, with the risk-free rate, the HJ distance).
- `premia_interval` and `PremiaIntervalResult`: the confidence set of a one-factor model's premium as intervals, without a grid. For `"grs_far"` it equals the exact solution of the test's quadratic inequality (validation page).
- `lags="andrews"` in every function with `lags`, and `--lags andrews` on the command line: the quadratic-spectral kernel with Andrews' (1991) automatic bandwidth after VAR(1) prewhitening (Andrews and Monahan 1992), equal to R's `sandwich::lrvar(type = "Andrews", adjust = FALSE)`. With autocorrelated returns it keeps the size of t-tests much better than Newey-West lags (validation page). Like `"auto"`, it does not work with `bootstrap`, which needs a block length.
- `fama_macbeth(..., unbalanced=True)`: test assets that start late, end early or have gaps. Betas come from each asset's own periods and each cross-section uses the assets present. Estimates and standard errors equal those of linearmodels' `FamaMacBeth` given the same betas.
- `leave_out` and `LeaveOutResult`: `fama_macbeth` repeated without each test asset or each named group of them.
- `pesaran_cd`: Pesaran's test that the residuals are not correlated across assets, equal to `pcdtest` of the R package plm.
- Results can be compared with `==`, which used to raise an error for those that hold arrays.

Changed (error messages only):

- Errors about missing values, constant columns and collinear columns name the columns, by their names where the input has them.

Fixed:

- `sdf_gmm` on test assets that are all zero gave a NumPy warning and NaN; it now refuses them like the other functions.
- `aptests report -o FILE` overwrote a data file when `FILE` was one of the two; it now refuses.
- `lags` of T or more were cut to T - 1, where Newey-West errors are close to zero and t-statistics meaningless, and a bootstrap with `lags` that long gave a standard error of zero. `lags` must now be less than T, and a bootstrap needs at least two blocks of `lags + 1` periods.
- Text given for a true/false option counted as true, so `robust="False"` and `dropna="no"` did the opposite of what they say. Only `True` and `False` (or 1 and 0) are accepted.
- `premia_test` and `hj_distance(prices=...)` paired a pandas Series with the columns by position, also when its index had the same names in another order; they now refuse that.
- Complex numbers and dates were read as numbers in `adjust_pvalues`, `weighted_chi2_sf`, `premia_test` and `premia_confidence_set`, infinite settings of `bayes_alpha_test` gave a warning, and a Polars LazyFrame or an impossible number of `bootstrap` draws an unclear error. All are refused with a clear one.

## 1.2.0 (2026-12-10)

Added:

- `hj_factor_selection` and `FactorSelectionResult`: Gospodinov, Kan and Robotti's (2014) sequential factor selection with the HJ distance: drop the least significant factor by its misspecification-robust t-statistic until every remaining factor passes a Bonferroni test. In 10,000 simulations of a misspecified model it kept a useless factor about 1% of the time, against 20% to 52% with the usual t-statistics (validation page).
- `residual_factor_check` and `ResidualFactorResult`: Kleibergen and Zhan's (2015) check for factor structure left in the first-pass residuals, the share of the residual variation in the largest principal components, beside the same share for the returns. A share near the returns' warns that a high cross-sectional R-squared says little (validation page).
- `supervised_pca` and `SupervisedPCAResult`: Giglio, Xiu and Zhang's (2025) supervised principal components, the premia of observable factors when some factors are weak, with omitted factors and measurement error allowed. The numbers of components and of selected assets are chosen by cross-validation without random numbers, or set with `n_components` and `n_selected`. In 10,000 simulations in the paper's design the bias of a weak factor's premium was -5 basis points, against -34 with ordinary principal components (validation page).
- `omitted_factor_check` and `OmittedFactorResult`: the same paper's check whether a model of traded factors misses a priced factor, out-of-sample Sharpe ratios of the model and of the latent factors behind the test assets, with the Ledoit-Wolf test of their difference.
- `to_frame()` on `HJResult`, `SDFResult` and `ThreePassResult`: the estimates, standard errors and t-statistics as a pandas DataFrame labelled by name, as `TwoPassResult` already had.
- `Evaluation.lags`, the `lags` the report was run with.
- The validation page is now organised in chapters by kind of method, with tables of size and power from 10,000 simulated samples, including new ones for the alpha tests, `csrt`, `beta_test`, `rank_test` and `pesaran_yamagata` (`alpha_and_beta_rates` in scripts/validation.py).
- New outside checks: `supervised_pca` equals the MATLAB code of Giglio, Xiu and Zhang, and the `"grs_far"` and `"gls_lm"` methods of `premia_test` that of Kleibergen and Zhan (Zenodo 14025673), both transcribed to Python line by line; with `factor_means="estimated"` those two methods agree with the general GMM of statsmodels in large samples (validation page).

Changed (printed text only; no number changes):

- `print(result)` shows the summary for every result class, not the raw dataclass, which `repr(result)` still gives.
- The summaries of `hj_distance`, `sdf_gmm` and `giglio_xiu` share one coefficient table, with p-values, and the `fama_macbeth` table is narrower.
- The `evaluate` report states its Newey-West lags and which tests assume errors i.i.d. over time or ignore the lags. Its notes are shorter and wrapped at 100 characters, the significance stars are explained once, and the tables use the results' own names `const` and `alpha`.
- `TestResult.null` is in words for the Wald test of the risk premia (`"all factor premia = 0"`, was `"gamma_1 = 0"`) and the Hansen-Jagannathan test (`"HJ distance = 0"`, was `"delta = 0"`), and `premia_test` writes several premia as one vector, `"gamma_1 = (0.005, 0.002)"`.

Fixed:

- `giglio_xiu` refused panels with at least as many test assets as periods ("test_assets are collinear"), although the estimator is made for many assets. It now takes them.
- `weighted_chi2_sf`, and through it the p-values of `hj_distance` and `rsquared_value_test`, depended on the units of the weights when the p-value was very small: with weights near a million (excess returns passed to `hj_distance` as if they were gross) it could return 1 for a p-value of 1e-11. P-values of gross returns are unchanged to nine digits on the real-data results.
- `premia_test` with fewer test-asset return differences than factors: `"gls_lm"` and `"fm_lm"`, which are not defined there, stopped with "Singular matrix" or returned a p-value with the wrong degrees of freedom, and now say what is wrong; `"grs_far"`, which is defined, now works.
- The i.i.d. methods of `premia_test` (all but `"ar"`) on test assets that the factors span, such as two or more of the factors among the test assets, stopped with "Singular matrix" or returned a huge statistic with p = 0. They now say what is wrong; `"ar"` is valid there.
- `kan_zhou_f2` could stop with "not positive definite" at the smallest sample it allows, T = K + N.
- `fama_macbeth(bootstrap=1)` returned NaN standard errors; it now asks for at least 2 draws.
- Masked NumPy arrays were read without their mask, so masked values counted as data; they are now missing values. Nullable pandas columns with missing values raised "float() argument must be...", also with `dropna=True`, and now work like NaN. NumPy arrays of dates are refused.
- `evaluate(..., dropna=True)` with a missing risk-free rate computed the HJ distance on fewer periods than the other tests; those periods are now dropped from every test.
- `aptests report` reads semicolon files with decimal points and quoted column names that hold the separator, and names the row of a missing date.
- `sharpe_ratio`, `sharpe_test` and `omitted_factor_check` accepted most constant series, whose sample variance is rounding error, and returned Sharpe ratios in the millions; the alpha, beta and spanning tests could accept a constant test asset, and `beta_test(null="equal")` two assets that differ by a constant, for the same reason. All are refused now.
- The bootstraps of `hj_distance` and `fama_macbeth(weighting="gls")` with N close to T inverted singular covariances of the resamples, so they returned meaningless p-values and standard errors or stopped with "Singular matrix". They now refuse when a resample has too few different periods. `wald_test("bootstrap")` says when it needs more draws.
- `sharpe_model_test`, `rsquared_test` and `hj_distance_test` took a model whose factors are combinations of the other's, or the same factors in other units (percent against decimals), for non-nested and returned a p-value that is not valid. They now say to give the shared factors as identical columns.
- The cross-sectional R-squared of test assets whose mean returns do not differ (such as demeaned returns) was rounding error, at times negative with a huge statistic: `fama_macbeth` and `giglio_xiu` now give NaN and `rsquared_value_test` and `rsquared_test` say why they cannot run.
- `hj_distance` lost accuracy, or stopped with "Singular matrix", for a factor whose mean is more than about 1e5 times its standard deviation.
- `huberman_kandel(robust=True)` with T <= 2N inverted a singular covariance and returned a meaningless statistic, at times hugely negative with p = 1; it now says that it needs T > 2N.
- `evaluate` did not compare the dates of `risk_free` with those of `factors` when the test assets had none.
- `Evaluation.show()` in a terminal left statistics significant at 5% but not at 1% out of the bold ones.
- A Polars Series of dates was read as numbers of days, and `bayes_alpha_test` took NaN as a prior; both are refused.
- `aptests report` lost the first row of a file without a header line when its numbers were in scientific notation or had decimal commas; it now asks for a header. It also reads tab-separated files with decimal commas, semicolon files with commas in the notes, files with a separator at the end of every line or empty rows at the end, and numbers as column names, and refuses a negative `--seed`.
- Two formulas in the documentation had lost a backslash (the equal-beta null of `beta_test` and a symbol in the `sdf_gmm` guide).

## 1.1.0 (2026-12-09)

Added:

- `premia_test(..., factor_means="estimated")` and `premia_confidence_set(..., factor_means="estimated")`: GRS-FAR, GLS-LM, JGLS and FM-LM with the sampling error of the factor means added to the covariance of the pricing errors, for the unconditional premia, as traded factors need. The default `"fixed"` keeps the fixed-factor tests of the papers (unchanged results). Sizes 4.3% to 5.6% at the 5% level in 10,000 samples for each of 10 designs (validation page); JFM and CLR refuse it, and `"ar"` is unaffected.
- `premia_test(..., method=)` and `premia_confidence_set(..., method=)`: Kleibergen's (2009) tests of the risk premia besides the default Anderson-Rubin-type test: GLS-LM and FM-LM (K degrees of freedom, so more power with many assets), JGLS and JFM (whether the model prices the assets at the given premia) and, for one factor, the conditional likelihood ratio test (CLR, with a conditional p-value computed by numerical integration). They assume i.i.d. errors and use the exact distributions under normality of Kleibergen, Kong and Zhan (2023) where they exist: `"grs_far"` (exact F version of the factor AR test, Kleibergen and Zhan 2020), JGLS and FM-LM. Checked against Julian Thimme's code to 1e-11; see the validation page.
- `sdf_gmm` and `SDFResult`: GMM estimate of the linear SDF m = 1 - b'(f - Ef) on excess returns (Cochrane 2005, ch. 13), with Burnside's (2011) common pricing error (`intercept=True`, the default), OLS or GLS weights (W = I or the inverse return covariance, Gospodinov, Kan and Robotti 2014), `"robust"` and `"misspecification_robust"` standard errors, the implied risk premia and the J test. Checked against Thimme's code and the textbook GMM formulas; see the validation page.
- `beta_test(..., null="equal")`: test that every asset has the same beta on a factor (Burnside 2016), exact F or robust Wald, with the bootstrap.
- `rsquared_value_test`: Kan, Robotti and Shanken's (2013) tests that the OLS cross-sectional R-squared is 1 or 0.
- `TwoPassResult.wald_test(kind)`: Wald test that all factor risk premia are zero.
- `giglio_xiu` and `ThreePassResult`: the three-pass estimator of Giglio and Xiu (2021), risk premia robust to omitted factors and measurement error, with the number of latent factors chosen by their criterion.
- `traded_premia_test`: test that a traded factor's premium equals its mean excess return (Lewellen, Nagel and Shanken 2010).
- `fama_macbeth(..., bootstrap=, rng=)`: Burnside's (2011) bootstrap of the risk premia, resampling periods; adds the `"bootstrap"` standard errors, percentile intervals from `conf_int("bootstrap")`, and `TwoPassResult.bootstrap_draws`.
- Figures: `TwoPassResult.plot()` (realised against fitted mean returns), `AlphaResult.plot()` (alphas with confidence intervals) and `SDFResult.plot()` (pricing errors), black and white, returning the matplotlib Axes; matplotlib is an optional extra, `pip install "aptests[plot]"`. `SDFResult.asset_names` labels the pricing errors.
- `evaluate` and its report add the equal-beta tests, the KRS R-squared tests, a table of tests of the risk premia (Wald and traded-factor tests) and a GMM SDF table; `bootstrap` now also gives bootstrap premia. New `Evaluation` fields: `equal_beta_test`, `rsquared_value_test`, `traded_premia_test`, `sdf_gmm`. The HJ tables move from Tables 5-6 to 7-8.
- The `evaluate` report says in the notes to the identification table when a beta test or the rank test does not reject at 5% (the premia may not be identified; `premia_test` stays valid), and when the rank test's chi-square p-value is used with 25 or more assets, where it over-rejects. These are report notes, not Python warnings.
- The reference values record their provenance: the SHA-256 of Thimme's code and the Python, NumPy and SciPy versions in `thimme_reference.json`, the spantest and R versions in `spantest_reference.json`, and the package versions next to the data hash in `real_data_results.json`.
- `aptests report --bootstrap N --seed S`.
- `TestResult.distribution` can be `"conditional"`.

Changed:

- `aptests.__version__` is read from the installed package metadata, so the version is set only in pyproject.toml; a test checks that CITATION.cff matches it, and the PyPI publish workflow runs the test suite before it builds.
- Faster, with the same results (the stored real-data results are unchanged): the robust `beta_test` bootstrap about 10x without lags (an exact formula for the bootstrap statistics, no regression per draw) and 2x with lags, the `rank_test` bootstrap about 1.5x and the `fama_macbeth` bootstrap about 3x (each draw now computes only the long-run covariance blocks or the premia it needs), and the CLR p-value about 6x (`premia_confidence_set(..., method="clr")` over 101 points: 0.29 s to 0.05 s).
- Python 3.11 or newer: Python 3.10 reached its end of life in October 2026 (see the stability policy). Python 3.15 is now tested.

Fixed:

- New outside checks: the non-nested `rsquared_test` equals an independent delta-method calculation on sample moments (to 1e-7, OLS and GLS, with and without Newey-West lags), and the CLR conditional p-value equals a Monte Carlo simulation of its limiting distribution.
- Documented that the i.i.d. methods of `premia_test` and `premia_confidence_set` treat the factors as fixed (Kleibergen, Kong and Zhan 2023, Assumption 2), so they over-reject a traded factor's true premium (GLS-LM and CLR 24%, JFM 10%, GRS-FAR 9% at the 5% level in simulations), and that the default `"ar"` over-rejects when N is large relative to T. The default statistics are unchanged (`factor_means="estimated"`, under Added, corrects them); `scripts/validation.py` reproduces the figures and the size simulation of that paper.
- Date and text columns of Polars and pandas frames raise a `TypeError` naming them. Before, Polars turned a date column into a number of days and it was read as a return series. The docs and the README (new Known limitations section) say that rows are paired by position.
- The exact `beta_test` (zero and equal betas) and the likelihood-ratio spanning tests lost accuracy when a regressor's mean was large relative to its variation (the statistic changed by 92% with factors shifted by 1e6): the regressors are now centred, which leaves the residuals unchanged.
- Nearly collinear factors, test assets or returns are refused once their condition number exceeds 1e5 (a correlation of about 1 - 5e-11 between two series). Before, they were accepted up to machine precision, and results lost three or more digits beyond a condition number of about 1e6.
- `sdf_gmm` refuses samples with T <= N - P, where its J test's covariance cannot have the rank its degrees of freedom assume.
- `weighted_chi2_sf` (and so the Jagannathan-Wang and other weighted chi-square p-values) no longer emits an `IntegrationWarning` for very small statistics: it is exact for equal weights and uses Ruben's (1962) series in the lower tail.

## 1.0.0 (2026-12-09)

The first stable release. From 1.0 the public API follows semantic versioning; see [Stability](https://custombooch-oss.github.io/aptests/stability/).

Highlights: identification tests for useless and weak factors, model comparison tests, `evaluate()` reports laid out as journal tables, an `aptests report` command for CSV files, and a consistent API across every function.

### Added

Reports and command line:

- `evaluate`: runs the alpha tests, the identification tests, Fama-MacBeth and (given `risk_free`) the HJ distance, and reports them in one `summary()`; a test that cannot run on the data is reported with the reason.
- Reports: `evaluate()` results are laid out like a journal article's tables: numbered tables with notes stating the nulls and standard errors, t-statistics in parentheses, significance stars. `show()` prints them (stars in bold on a terminal unless `NO_COLOR` is set); `save(path)`, `to_html()` and `to_markdown()` export them, and the HTML page adds a figure of realised against fitted mean returns. `evaluate` now also runs `csrt`.
- Command line: `aptests report test_assets.csv factors.csv` (also `python -m aptests`) runs `evaluate` on CSV files and prints or saves the report. It reads Kenneth French's files as downloaded (notes and later tables skipped, `-99.99`/`-999` read as missing), commas, tabs or semicolons with decimal commas, and dates in most formats, matched by month for monthly data. It warns when the units look like percent or decimals by mistake, and handles a risk-free column and total returns.

Tests:

- `alphas`: each test asset's alpha from its time-series regression, with OLS and Newey-West standard errors, betas, R-squared and the Fama and French (2015) summary statistics (mean absolute alpha, its ratio to the spread of mean returns, the share of the cross-sectional variance of expected returns left unexplained, corrected for sampling error). `evaluate` reports it as its first table.
- `csrt`: Shanken's (1985) cross-sectional regression test that the pricing errors are zero, finite-sample F or robust chi-square (Kan-Robotti-Shanken 2013).
- `grs(robust=True, lags=...)`: GMM Wald test of the alphas, robust to non-normality and heteroskedasticity.
- `huberman_kandel(robust=True, lags=...)`: Kan-Zhou (2012) GMM Wald spanning test, robust to non-normality, heteroskedasticity and (with `lags`) autocorrelation.
- `beta_test`: per-factor test that all betas are zero (useless factor), exact F by default or robust Wald with `robust=True`.
- `rank_test`: Kleibergen-Paap test that `[1, B]` (or `B`) has reduced rank, so the risk premia are not identified.
- `premia_test` and `premia_confidence_set`: Anderson-Rubin-type test of the risk premia (Kleibergen 2009), valid for weak and useless factors; the confidence set inverts it for one factor.
- `rsquared_test`: Kan-Robotti-Shanken (2013) test that two models have the same cross-sectional R-squared; Wald test of the extra premia for nested models, influence-function z test for non-nested ones.
- `sharpe_model_test`: Barillas-Kan-Robotti-Shanken (2020) comparison of two models of traded factors by their maximum squared Sharpe ratio (robust Wald test of the extra alphas when nested, z test otherwise).
- `hj_distance_test`: Kan-Robotti (2009) comparison of two linear SDFs by their HJ distances (Wald test of the extra SDF coefficients when nested, z test otherwise).
- `sharpe_ratio` (delta-method standard errors and confidence intervals, Lo 2002) and `sharpe_test` (Ledoit-Wolf 2008 test that two Sharpe ratios are equal), both with optional Newey-West `lags`.
- `adjust_pvalues`: Bonferroni, Holm, Benjamini-Hochberg and Benjamini-Yekutieli adjustments for testing many factors or strategies.

Standard errors and options:

- `TwoPassResult.rsquared_std_error`: standard error of the cross-sectional R-squared (Kan-Robotti-Shanken 2013).
- `HJResult.cov` with `std_errors(kind)`, `tstats`, `pvalues` and `conf_int`: robust and misspecification-robust standard errors of the SDF coefficients (Kan-Robotti 2009; Gospodinov-Kan-Robotti 2014). `summary()` shows them.
- `lags="auto"` everywhere: the Newey-West (1994) automatic lag (matches R's sandwich).
- Bootstrap p-values (`bootstrap=` draws, `rng=`): wild bootstrap for `beta_test(robust=True)` and `rank_test`, block bootstrap for `hj_distance`.
- `dropna=True` on every test drops periods with missing values instead of raising.

Results:

- Column names of pandas and Polars inputs (and named Series) are carried into the results; `summary()` on `TwoPassResult`, `HJResult`, `BayesAlphaResult` and `SharpeResult`; `TwoPassResult.to_frame()` returns a pandas DataFrame; `str(TestResult)` is one readable line.
- `SE_TYPES` is exported; `SharpeResult.to_frame()`.

Validation and documentation:

- Testing: two-pass standard errors, the R-squared standard error, GRS and the robust beta test are checked against Julian Thimme's independent implementation (to 1e-15).
- Testing: results on Kenneth French's data stored and compared on every change (`scripts/real_data.py`, data hashed, never stored); every function's results checked to be unchanged when assets or periods are reordered; CI on macOS and on the oldest supported numpy, scipy and pandas; a weekly job runs the full simulations, which now fail outside their bands.
- `CONTRIBUTING.md` with the naming and API conventions, enforced by `tests/test_api.py` and `tests/test_degenerate.py`.
- Docs: guides to useless factors and identification, Sharpe ratios, and multiple testing; a tutorial on testing a new factor; the Fama-French example reports the identification tests.

### Changed (breaking)

So that the API can stay stable from 1.0 (see the conventions in `CONTRIBUTING.md`):

- Names follow statsmodels, linearmodels and scipy: every function takes the test assets first, `fn(test_assets, factors)` (`fn(test_assets, benchmarks)` for spanning tests); `seed` is `rng` (an integer or a NumPy `Generator`); `level` is `confidence_level`; `TwoPassResult` has `risk_premia`, `rsquared`, `std_errors(kind)`, `tstats(kind)` and new `pvalues(kind)` and `conf_int(kind)`; `HJResult.lambdas` is `params`; `SharpeResult` has `sharpe_ratios` and, like the other estimates, `std_errors()`, `tstats()`, `pvalues()` and `conf_int()`; `premia_test`'s third argument is `risk_premia`.
- Every option is keyword-only: data (`factors`, `test_assets`, `gamma`, `grid`, ...) are the only positional arguments. For example `fama_macbeth(f, r, "gls")` is now `fama_macbeth(r, f, weighting="gls")`, and `adjust_pvalues(p, "by")` is `adjust_pvalues(p, method="by")`.
- `hj_distance(factors, returns, ...)`: `returns` is renamed `test_assets`, like every other function.
- `BayesAlphaResult.sh_max` is renamed `max_sharpe`.
- `pesaran_yamagata` reports its distribution as `"normal"` (was `"N(0,1)"`), and the beta tests are named `"Beta test, <factor>"` and `"Robust beta test, <factor>"`.

### Fixed

Fixes found by stress-testing every function on degenerate data:

- Constant or collinear factors, and test assets that are constant, duplicated or exactly spanned by the factors, now raise a `ValueError` that names the problem. Before, the spanning tests returned numbers for a constant benchmark, `kan_zhou_f1` returned a negative F when a test asset equalled a factor, and `grs` returned 6.6e31 for a constant test asset. Other functions raised a bare "Singular matrix" error.
- `fama_macbeth` refuses betas that are exactly collinear with the intercept, and GLS weights when T <= N.
- Pandas inputs with different indexes raise instead of being paired by position.
- `weighted_chi2_sf` refuses negative weights, which it silently dropped; `hj_distance` refuses all-zero prices and singular second-moment matrices; `bayes_alpha_test` no longer overflows for very large Bayes factors.
- Non-integer `lags` or `bootstrap` raise a `TypeError` with a clear message; `std_errors(kind)` raises a `ValueError` naming the valid types for an unknown one; `pesaran_yamagata` checks `threshold_p`.
- Complex input raises a `TypeError` instead of silently dropping the imaginary part, and `Evaluation.save` to a directory says so.
- `aptests report` refuses, with a message, input it used to misread: files of different frequencies (quarterly against monthly, or day-first dates such as 01/02/2000 read as days), a row with fewer fields than the header, a first line of numbers instead of column names, a factors column named like the risk-free rate without `--risk-free`, and an empty or repeated `--factor-columns`. It reads Excel's "Unicode text" (UTF-16) files, says when a file is a folder or not text, and reports an output path it cannot write instead of a traceback.

## 0.2.0 (2026-12-09)

- Documentation site at https://custombooch-oss.github.io/aptests/: getting started, choosing a test, a guide per method, the Fama-French example, validation and the API reference. Its code examples run in the test suite.
- `bayes_alpha_test`: Barillas and Shanken (2018) Bayesian test of zero alphas (Bayes factor, posterior probability, approximate null via `k0`), which also compares nested models. Their many-model posterior probabilities are left out (Chib, Zeng and Zhao 2020).

## 0.1.1 (2026-12-08)

- `examples/fama_french_25.py`: GRS, Pesaran-Yamagata, Fama-MacBeth and the HJ distance for the Fama-French three-factor model on the 25 size/book-to-market portfolios (downloads the data when run).
- `CITATION.cff`, so GitHub and Zenodo can produce a citation.

## 0.1.0 (2026-12-08)

First release.

- Alpha and spanning tests: `grs`, `kan_zhou_f1`, `kan_zhou_f2`, `step_down`, `huberman_kandel`, `kempf_memmel`, `pesaran_yamagata`.
- Two-pass cross-sectional regressions: `fama_macbeth`, with OLS or GLS weights and Fama-MacBeth, Shanken, robust and misspecification-robust covariances.
- Hansen-Jagannathan distance with the Jagannathan-Wang test (`hj_distance`), and `weighted_chi2_sf` (Imhof).
