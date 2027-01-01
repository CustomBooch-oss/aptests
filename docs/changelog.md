# Changelog

Every change in each published version, with the reasons and the rates. For a short version see [CHANGELOG.md on GitHub](https://github.com/CustomBooch-oss/aptests/blob/main/CHANGELOG.md).

## 2.1.1 (2027-01-02)

**Releases will come less often from here.** More tests and features are planned, at a slower pace than before. Until then, serious bugs and security problems are still fixed as they come up, so please keep [reporting](https://github.com/CustomBooch-oss/aptests/issues) what you find. Every bug reported so far is fixed in this version. Since 2.1.0, 14 more functions have been checked against separate code that was run and moved up to grade A, which 40 of the 49 graded functions now have in full ([grades](https://custombooch-oss.github.io/aptests/validation/#strength-of-the-evidence-function-by-function)).

- **Security:** Markdown reports of `evaluate` and `aptests report` show the names of assets and factors as text. Before, HTML or a link in a name became part of a page made from the report (GHSA-3j2q-w82c-cgh4). HTML reports were not affected. No results change.
- `fama_macbeth` and `evaluate`: the Shanken t-statistic of the constant could be NaN, with a warning, when the returns are an exact combination of a few series (simulated returns without noise). Other results are the same up to the last digits. Reported by @ishansutwala, fixed by @hexaforge-ai.
- `fama_macbeth` and `four_split` refuse betas that are collinear up to about 1 part in 10 million, with their message about collinear betas. Before, such betas gave wrong premia without a warning, or NumPy's `LinAlgError`. Real data are far from this limit. Reported by @sleekvoid.
- `weighted_chi2_sf` gives 1 where the point is hundreds of digits below the largest weight. Before, it raised an error. Other results are the same. Fixed by @Yheo-Nr1.
- `SharpeResult.to_frame("robust")` gives the bounds at the `confidence_level` of the result. Before, they were those of 95% whatever the level.
- `align` reads dates written as numbers, such as 202001 or 20200131, or as text, such as 2020-01, in a column of a Polars frame. Before, it said that the frame has no dates.
- `align` refuses times in a time zone, such as 15:00 UTC, beside a panel whose dates have no zone. Before, they could match the wrong day or month without a message. Dates at midnight in a zone match as before, and one zone under two names, such as UTC and Etc/UTC, is accepted.
- `characteristic_premia`, `sort_portfolios` and `characteristic_portfolios` refuse two dates in the same month of monthly data also when the dates are numbers such as 20000131. Before, such a month counted as two periods without a message, and the results were wrong. Dates of a date type or text were always refused. If your dates are such numbers, run the function again.
- `characteristic_premia`: the docs say how to move characteristics back one month when the dates are not periods.
- `monotonicity_test` refuses codes for missing returns such as -99.99, price levels, a column in percent among others in decimals, and repeated rows, as the other functions do. Before, one -99.99 could decide the p-value without a warning.
- `sharpe_model_test` compares two models whose factors differ by a constant, such as a fund before and after a fixed fee. Before, it refused them and said that their Sharpe ratios are the same.
- **Robust p-values change** in `grs(robust=True)`, `huberman_kandel(robust=True)`, `csrt(robust=True)`, `sdf_gmm`, and `alphas` and `beta_test` with `fixed_b=True`. They now allow for the number of factors, so they are larger, above all with many factors and few periods. Before, robust `grs` rejected a true model 14% of the time at the 5% level with 60 months, six factors and 10 assets; now it does so 9% of the time without lags and 5% with four. The statistics are the same. `huberman_kandel(robust=True)` needs more than 2N + K periods.
- Fixed-b p-values below 1e-10 are given as `p < 1e-10` when there are lags. Such a p-value is simulated, and the simulation does not reach further. Before, it was printed as 0 or as a number such as 1e-245.
- `harvey_liu` refuses test assets whose mean returns are all zero, and `kozak_nagel_santosh` a held-out block in which they are. Before, the statistics were NaN or rounding error, and `harvey_liu` could select every factor.
- The docs of `traded_premia_test` say that a test asset almost equal to the factor counts as the factor.
- `grs_power` gives the test's level for Sharpe ratios near zero, such as 1e-200, and 1 for huge ones. Before, it gave a negative power or NaN, or crashed Python with SciPy 1.9. Other results are the same up to the last digits.
- `evaluate(choose=True)`: the HTML and Markdown reports and `show()` hold the advice and every recommended result, as `summary()` did. With `dropna=True` it looks for returns in percent among the periods it uses only; before, it could accept percent and report alphas 100 times too large.
- `advise` works with K + 2 periods; it says that the dependence of the residuals was not checked. Before, it stopped with an error.
- `kozak_nagel_santosh`: the summary counts the coefficients that are not zero, which can be fewer than `n_factors`. `characteristic_portfolios`: the error about a characteristic that is the same for every stock names the period of the characteristic, not the next one.
- `characteristic_premia` refuses returns and characteristics beyond about 1e100, or all below 1e-100, and says so. Before, it called such characteristics constant or collinear, and such returns gave t-statistics of 0 or infinity.
- A factor or characteristic named `const` (`alpha` in `sdf_gmm`) is refused where the results have an intercept of that name. Before, two results had the same name.
- `read_returns` refuses a file in which two columns have the same name. Before, the second became `name.1`.
- `aptests report --total-returns` refuses returns in decimals beside a risk-free rate in percent, as it does without the option. Before, it subtracted the rate and gave alphas of about -30% a month without a warning.
- Functions that take test assets refuse a column in percent among others in decimals, and name it. Before, `fama_macbeth`, `rsquared_test` and others gave wrong results without a warning. Panels wholly in percent are accepted as before. Reported by @ashokgaire.
- The docs of `rsquared_test` and `rank_test` say how often they reject a true null. With OLS and two non-nested models, `rsquared_test` does so 10% to 13% of the time at the 5% level with 60 to 240 periods. No results change. Reported by @ashokgaire.
- **Results with `lags="auto"` change** in `rank_test`, `premia_test`, `premia_interval`, `premia_confidence_set` (all with an intercept, the default) and `beta_test(null="equal", robust=True)`, and so in `evaluate` where it runs them. The lags were chosen from differences to the last or first asset, so the p-value depended on the order of the assets. They are now chosen from the assets less their average, the same in every order; with two assets nothing changes. Results with a fixed number of lags are the same as before: pass the old number, in the old result's `lags`, to get an old result again. Reported and fixed by @ashokgaire.
- **Results of `sort_portfolios` can change** when a breakpoint falls exactly on a stock, as the 70% breakpoint of 91 stocks does. Rounding could put that stock in the portfolio above the breakpoint, not in the one below it as the docs say; usually this moved one stock. Other results are the same. If your sorts have such dates, run them again. Reported and fixed by @ashokgaire.
- **Results of `harvey_liu(unbalanced=True)` change** when returns are missing. The factor that stands for the null is now the same for all assets, as in the code of Harvey and Liu. Before, each asset had its own, over its own periods. In simulations with stocks that enter late, it selected a factor that the baseline explains 8% of the time at the 5% level, 12% before, and a priced factor 34% of the time, 38% before. Results without missing returns are the same.
- Nine functions were compared with code from the papers' authors, run in MATLAB; the [grades](https://custombooch-oss.github.io/aptests/validation/#strength-of-the-evidence-function-by-function) say how. No other results change.
- `leave_out` was compared with linearmodels, `premia_test(method="jgls", factor_means="estimated")` with the version for fixed means and a general GMM, `method="fm_lm"` with it with linearmodels, and the `fixed_b=True` p-values with the published critical values of Kiefer and Vogelsang. No results change.
- The docs of `feng_giglio_xiu` say how its selection of controls differs from the authors' code. No results change.
- The docs of `premia_test`, `romano_wolf`, `pesaran_yamagata` and `fan_liao_yao` say how often they reject a true null when residuals are autocorrelated, and what to use then. No results change.
- The docs say that `rsquared_std_error` is too small when the true R-squared is close to 1, which series `lags="auto"` uses in `romano_wolf` and `harvey_liu`, and give the formulas of the penalty weights of `feng_giglio_xiu`, of `prior_sharpe` and of the betas in the correction for estimated factor means. No results change.
- `lags="llsw"` rounds after subtracting 1, as the docs say. The lags change by one with exactly 25, 225, 625, 1225, ... periods, where 1.3 times the square root of T ends in .5, and results change a little there.
- `evaluate(dropna=True)` refuses a risk-free rate that is missing in every period. Before, it left the rate out without a message.
- `characteristic_premia` needs at least three periods. Before, two periods gave a single slope, whose standard error is not defined. Its docs advise `fixed_b=True` with fewer than about 25 periods.
- `supervised_pca` and `omitted_factor_check` refuse to choose the number of components or of assets when a factor stays at its mean of the other periods throughout a fold of the cross-validation, and ask for `n_components` and `n_selected`. Before, the choice came from an undefined score.
- `giglio_xiu` keeps its premia when the loadings of the assets hardly differ: they lost digits when loadings differed by less than about 0.000001. It refuses assets whose loadings are the same. Other results are the same up to the last digits.
- `leave_out(...).to_frame()` refuses a factor named like another column, such as `rsquared`. Before, one replaced the other.
- Three error messages gave advice that could not work: those about repeated periods, about the draws of `model_confidence_set`, and about returns that do not vary in `out_of_sample`.
- The docs of `feng_giglio_xiu` say that with several new factors the second and third `penalties` are averages, so passing them back can select other controls. No results change.
- **Standard errors of `feng_giglio_xiu(lags="auto")` change.** Both parts of the covariance use one number of lags, the one in the result's `lags`, so giving that number back repeats the result. Before, each part chose its own. Loadings, and results with a fixed number of lags, are the same.
- `feng_giglio_xiu` refuses to choose a penalty when cross-validation cannot compare any, which needs four or five periods. Before, it took the largest penalty.
- `four_split` refuses `proxy_weights` in a pandas Series with the factors in another order, as it did in a frame. Before, it used them by position. The docs say that the default depends on the order of the factors.
- `read_returns` and the command line read files with a long run of tabs or thousands of columns much faster. A field of more than 131,072 characters gives an error that names the file, and a long cell that is not a number is cut in the message.
- Printed results and text reports write out control characters in names, such as `\x1b`, so that a terminal does not act on them. The names in the results are unchanged.
- `dir(aptests)`, and completion with Tab, list only the public functions and classes.
- The docs say how often the robust tests reject a true null with several factors: with 25 assets, six factors and 60 months, robust `grs` 21% of the time at the 5% level, `sdf_gmm` 15% and robust `huberman_kandel` 0.3%. No results change.
- **Standard errors of `leave_out(lags="auto")` change a little.** Every regression uses the number of lags chosen with all the assets, so that only the assets differ. Before, each regression chose its own, and the result gave the largest.
- `compare_models` and `hj_factor_selection` report `lags` as `"auto"` when that option chose different numbers for the models. Before, they gave the largest. Each fit in `compare_models` still holds its own number.
- `read_returns` refuses a file with a date twice, and names the file and the date. Before, it read the file, and only the tests refused the data. Its message says when a second table or header is in the way.
- `weighted_chi2_sf` refuses weights given as text and an `x` that is not one number. Results for numbers are the same.
- The docs of the spanning tests ask for returns in decimals that include the risk-free rate (0.01, not 1.01), and say that `kan_zhou_f1`, `kan_zhou_f2` and `step_down` depend on the level of the returns. No results change.

## 2.1.0 (2026-12-29)

**Changed results: p-values are corrected for short samples by default.** As published, many tests rely on limits for long samples and reject a true null far too often with many assets. The estimates and statistics are the same as before, except in `csrt`, `pesaran_cd` and `fan_liao_yao`, with `lags="auto"` in the functions named below the table, and where a fault was fixed; the p-values are not, and most are larger. The last column gives the old ones. The rates are for 25 assets and 120 months of simulated data at the 5% level (`small_sample_defaults`; how much is left with more assets or turbulent months: [table](https://custombooch-oss.github.io/aptests/validation/many-assets/#published-tests-and-the-defaults)):

| Function | p-value now from | Before | Now | For the old p-value |
|---|---|---|---|---|
| `grs(robust=True)` | the fixed-b distribution (Hotelling's without lags) | 31% | 6.4%; 10% with three factors | `fixed_b=False` |
| `huberman_kandel(robust=True)` | the same | 95% | 25% to 32%, still too often; 8.5% with five assets | `fixed_b=False` |
| `csrt(robust=True)` | the same | 26% | 5.9% | `fixed_b=False` (new option) |
| `sdf_gmm` | the same | 27% | 6.5% | `fixed_b=False` (new option) |
| `premia_test`, `premia_interval`, `premia_confidence_set` with `method="ar"` | the same | 26% | 5.7% | `fixed_b=False` |
| `traded_premia_test`, `sharpe_test`, `sharpe_model_test`, `rsquared_test`, `hj_distance_test` | the same; changes are small without lags | | | `fixed_b=False` |
| `omitted_factor_check` | the same, through `sharpe_model_test` | | | not available |
| `rank_test` | the wild bootstrap, 999 draws | 68% | 5.4% | `bootstrap=0` |
| `beta_test(robust=True)` | the same | 71% | 5.7% | `bootstrap=0` |
| `hj_distance` | a bootstrap of the periods, 999 draws | 25% | 1.9% | `bootstrap=0` |
| `pesaran_cd` | the robust statistic and 999 random signs | 15% to 28% with common volatility | 5% to 7% | `robust=False` |
| `pesaran_yamagata` | a chi-square of the same variance in place of the normal | 7% | 5% to 6% | `small_sample=False` |
| `fan_liao_yao` | formulas corrected for the sample size, and such a chi-square | 48% with 60 months and 100 assets | 5.8% | `small_sample=False, threshold_c=1` |
| `feng_giglio_xiu` | a standard error that counts the assets' own noise | up to 70% for a factor of pure noise | 2% to 3% | `small_sample=False` (new option) |

- The bootstrap draws at random: pass `rng=0` (any number) for the same p-value each time. `evaluate`, `compare_models` and `advise` do so themselves
- `lags="andrews"` has no number of lags, so those tests keep the published p-values
- `hj_distance` refuses samples in which a resample holds too few different periods, about N above half of T; `bootstrap=0` gives the old test, which rejects nearly every true model there
- with `lags="auto"`, `rank_test`, `beta_test(robust=True)` and `hj_distance` choose the lags by the rule for bootstrap blocks (Politis and White), so the statistics of the first two and the standard errors of `hj_distance` can differ too
- `.pvalues()`, `.conf_int()` and `.wald_test()` of a result are unchanged; they take `fixed_b=True`

Also changed:

- `beta_test` returns a `BetaTests`: still a tuple of one result per factor, which now prints one line for each and has `names`, `statistics`, `pvalues` and `to_frame()`
- `advise` warns if `traded` is not given, as its advice depends on whether the factors are returns; it goes on with `traded=True`. A later version will require it
- `premia_test` and its confidence sets warn with `method="jfm"` or `"clr"` unless you pass `factor_means="fixed"`: these methods reject the true premium of a traded factor up to 25% of the time
- `lags="llsw"` works with `bootstrap`, as blocks of one period more than its lags (not in `harvey_liu`, `model_confidence_set` or on the command line)
- `read_returns` is typed as returning a pandas DataFrame, for editors and type checkers

Added:

- `giglio_liao_xiu` and `GiglioLiaoXiuResult`: which of many alphas are positive, for example which funds have skill, when the model may leave out factors (Giglio, Liao and Xiu 2021). It finds the hidden factors in the residuals, takes out their premia, drops the clearly negative alphas and controls the false discovery rate. It allows for funds of very different volatility and for turbulent months, beyond the paper. In simulations 3% to 5% of the names on its list were wrong where 13% to 76% were without it. `unbalanced=True` allows funds that open late, close early or have gaps, and `lags=4` autocorrelated monthly returns. `small_sample=False` gives the test as the paper prints it
- docs: a list of [where aptests departs from the published method](https://custombooch-oss.github.io/aptests/validation/#where-aptests-departs-from-the-published-method), with the option for the published version
- a page and Colab notebook that go through every step on real data or your own files: [from returns to an answer](https://custombooch-oss.github.io/aptests/how-to/start-to-finish/)

Faster, and mostly in less memory, with the same results up to rounding (eight digits or more; the same selections, random draws and refusals). Seconds for 15,000 days and 25 assets unless stated:

- every function checks its data in a fraction of the time, so that simple tests such as `grs`, `fama_macbeth` and `sharpe_ratio` are 2 to 4 times as fast, also in small samples
- `harvey_liu`: 0.9 instead of about 70 with 15 candidates and 199 draws; 2.3 instead of 64 for 600 months, 200 assets, 20 candidates and 999 draws
- `feng_giglio_xiu`: 0.8 instead of 6.7 with 12 controls; about twice as fast for 600 months
- `rank_test(bootstrap=...)` without lags, `leave_out`, `supervised_pca`, `kozak_nagel_santosh(n_factors=...)` and, with 200 assets, `bryzgalova_huang_julliard`: 1.5 to 6 times as fast
- the bootstrap of `beta_test(robust=True)` with `lags` works on blocks of periods instead of rerunning the regressions: with 15,000 days and 25 assets 0.2 seconds instead of 6, and `advise` on autocorrelated daily data 1.2 seconds instead of 13. The bootstraps that resample periods are faster on daily data and take a fifth of the memory or less (`model_confidence_set` 3 MB instead of 300): `model_confidence_set` and `monotonicity_test` more than 10 times as fast, `fama_macbeth` 6 times, `romano_wolf` 3 times, `hj_distance` twice
- `premia_interval` and `premia_confidence_set` go through the periods once instead of once for every premium: with 15,000 days and 25 assets 0.1 seconds instead of 6, and 0.4 instead of 17 with 20 lags
- `out_of_sample` updates its moving windows instead of starting each from its first period: with 15,000 days 0.2 seconds instead of 8. A window in which the factors are nearly collinear, or vary far less than before, is still computed from its own periods

Fixed and changed:

- a bootstrap draw equal to the statistic, which happens in samples of a few periods or with a statistic of exactly 0, counts as at least as large on every machine; rounding could decide (`model_confidence_set` leaves such draws out, as `arch` does, now also on every machine)
- `giglio_xiu` no longer stops with numpy's "SVD did not converge" on rare ordinary data, a fault of the OpenBLAS in recent NumPy versions
- `rank_test` with `intercept=True` refuses test assets that are combinations of each other in a sample of exactly T = N + K + 1 periods too, where it gave a meaningless p-value
- `bryzgalova_huang_julliard` says that a test asset is nearly a combination of the others instead of raising numpy's "Matrix is not positive definite"
- `sdf_gmm` needs more periods than test assets. With fewer its J test had too many degrees of freedom
- `sdf_gmm`: its J test left out some assets when the returns of others were about a million times larger, and could then miss a model that fails (J = 4.5 in place of 59.8 in an example). It is now the same in any units
- `csrt` is now exactly Shanken's (1985) test. It used his F distribution with a covariance that allows for heteroskedasticity, which is not his statistic, and rejected too rarely in short samples (1.2% of true models at the 5% level with 27 periods and 25 assets, now 5.1%). Without an intercept the F has T - N degrees of freedom in place of T - N + 1. `csrt(robust=True)` still allows for heteroskedasticity
- `lags="andrews"` in a joint test of a short sample warns that the p-value has no fixed-b correction, unless `fixed_b=False` is given
- `fama_macbeth` says in its printed result when the fit is exact because there are as many test assets as premia, and errors about `.pvalue`, `"bootstrap"` standard errors and premia given as a dict say what to use
- docs: the guide to comparing models gives the p-values of the present defaults on French's portfolios, and the coverage of `fama_macbeth` beside `four_split` names the standard errors
- the advice on lags separates t-tests, for which `"andrews"` is good, from joint tests, for which it rejects too often
- `fama_macbeth(weighting="gls", bootstrap=...)` and `harvey_liu` refuse data in which a factor is constant in a bootstrap sample, such as an event that happens in a few periods. If the factor's usual value was not zero, they could return bootstrap standard errors many times too large, or p-values from meaningless draws
- `lags="auto"` in `fama_macbeth`, `sdf_gmm` and the tests of betas no longer depends on the units of factors that differ in size by a factor of 10^12 or more
- `premia_interval` and `premia_confidence_set` refuse `fixed_b=True` where it does not apply, as `premia_test` does; they ignored it
- `traded_premia_test` refuses a premium that differs from the factor's mean by a fixed amount, as when the only test asset is the factor plus a constant; it gave a p-value of 1
- `giglio_xiu` chooses the best number of latent factors among those from 1 on. If its criterion was lowest at none it took 1 even where 2 or more were better
- `romano_wolf` counts draws equal to the statistic whatever the rounding, and `rsquared_value_test` keeps its digits when the fit is nearly perfect
- `characteristic_portfolios` and the other functions for long frames take characteristics named by numbers, and refuse two names that read the same, such as 1 and "1", which gave one column twice
- `out_of_sample` refuses test assets that are zero in every out-of-sample period; its R-squared were minus infinity
- a test warns when a column of its factors is named like the risk-free rate (`RF`, `risk_free`), which it would use as a factor; the spanning tests do not, as bills can be a benchmark
- `check_data` ends with a reminder that it cannot see whether the test assets are excess returns, and `read_returns` says to unzip a zip file
- `omitted_factor_check` no longer says that a higher ratio of the latent factors proves a missing factor; the guides say where p-values are approximate and what a test that does not reject leaves open
- a result at the end of a notebook cell shows the text that `print` gives instead of its raw arrays; `repr()` is unchanged
- every function has an example in its docstring and on the API page, with its output, which the test suite runs
- clearer messages for common mistakes: a file name, column names, a dict, `None` or a single number in place of the data, too many test assets, a web address in `read_returns`, a list in `align`
- `read_returns` names the first cell that is not a number and its row, refuses columns of true/false values and says when two names differ only in spaces, which raised an `AttributeError`
- gross returns in percent (such as 101.3) and true/false columns are refused as test assets, and so are cumulative returns when every column is one; they gave p-values of practically zero
- `check_data` also reports columns that change units within the sample (percent in one part, decimals in the rest), values below -100% or above 1000%, and values that stand still for 12 periods or more (and 5% of the sample). None of Kenneth French's portfolios tried, monthly or daily, is reported
- `fama_macbeth` warns, in the printed result and in the new field `missing_factor`, when the residuals share a factor that the model leaves out. If that factor is priced the premia are biased, and the misspecification-robust standard errors do not repair that; `giglio_xiu` does
- `advise` finds a missing factor whose loadings have both signs, which `pesaran_cd` overlooked in 35% to 81% of simulated samples, says that alphas and premia may then be that factor's, and leaves `fan_liao_yao` out. It recommends `fan_liao_yao` from 120 periods on instead of 300, as the test is now corrected for the sample size
- `check_data` reports a column named `RF` (or `risk_free`) among the factors or test assets. Kenneth French's factor files include one, and every test would silently use it as a factor
- `check_data` reports a value over 60 times as far from the column's median as usual, such as 412 typed for 4.12, with its row
- new in the guides: which funds have skill, betas that change over time, before and after a date, and how to pass characteristics that are already matched with the next return
- **Changed results:** `fan_liao_yao` also corrects its formulas for the sample size by default. The paper's formulas, which it used before, rejected a true model far too often in short samples: at the 5% level 48% of the time with 60 months and 100 assets and 11% with 300 of each, now 5.8%. The new default also has somewhat less power, and `threshold_c` is now 1.5. `fan_liao_yao(..., threshold_c=1, small_sample=False)` gives the results of 2.0.0
- more functions are compared with outside code that was run, all in agreement: `supervised_pca` (Giglio, Xiu and Zhang), `fan_liao_yao` (Fan, Liao and Yao; their code departs from their paper in five ways, listed on the validation page), `premia_test` (Kleibergen and Zhan) and `kozak_nagel_santosh` (Kozak) with the authors' MATLAB code, the spanning tests with statsmodels, `weighted_chi2_sf` with CompQuadForm and `monotonicity_test(method="patton_timmermann")` with monotonicity in R (validation page)
- `feng_giglio_xiu`, `harvey_liu` with `market_values`, `compare_models` and `out_of_sample` refuse panels with different dates also when another panel is a NumPy array; the dates of `controls`, `market_values` or the models were then not compared
- `four_split` refuses `proxy_weights` whose columns are the factors in another order, which were used by position; `harvey_liu` also does so for `market_values` when columns named by numbers are read as 101.0 in one frame and 101 in the other
- `premia_interval` and `premia_confidence_set` with `lags="andrews"` take a single test asset given as a series, which raised an `IndexError`
- `giglio_liao_xiu(unbalanced=True)` with `lags` of 2 or more refuses reporting schedules with too few assets that have enough pairs at every distance up to the lag, where it could raise a `ZeroDivisionError`
- `fixed_b` p-values with Newey-West lags use exact eigenvalues when there are more than T / (lags + 1) restrictions in more than 1,000 periods (up to 5,000). They were too large there: with 1,008 periods and 17 lags 7.2% for 5% with 500 restrictions, and always 1 with 1,000
- `feng_giglio_xiu` selects the right controls when several are exactly tied; one could enter with the wrong sign. Results without exact ties are the same

## 2.0.0 (2026-12-24)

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
- docs: five pages with code to copy, on real data: the GRS test, Fama-MacBeth regression, useless factors, comparing two Sharpe ratios, and coming from R or Stata, with the numbers R and Stata's manual give; four are also notebooks (`notebooks/`, written by `scripts/notebooks.py`). The validation page says how error is told from simulation noise

Changed (`scripts/changes_in_2_0.py` prints the before-and-after figures quoted here and below, with either version installed):

- `premia_test`, `premia_confidence_set` and `premia_interval`: `factor_means` defaults to `None`, which is `"estimated"` for `"grs_far"`, `"gls_lm"`, `"jgls"` and `"fm_lm"`, and `"fixed"` for `"jfm"` and `"clr"`, which have no correction. With a traded factor the old default over-rejected a true premium (GLS-LM and CLR 25% at the 5% level, validation page); the new one rejects 4.3% to 5.6% with the methods it covers (`"clr"` still over-rejects). Results of `"grs_far"`, `"gls_lm"` and `"fm_lm"` change unless `factor_means="fixed"` is passed, which gives the 1.x results; `"ar"`, `"jgls"`, `"jfm"` and `"clr"` are unchanged.
- `feng_giglio_xiu`: the terms of the variance are centred at their mean, as in the paper's proof of Theorem 1 (Theorem 2 is printed without it). With `lags`, each lag added \(\hat\lambda_g\hat\lambda_g'\), so the standard error of a priced factor was too large: 1.86 against an actual spread of 1.38 with 12 lags and a loading of 8 (T = 480), now 1.29. Without `lags` it falls too, by less. The test of a zero loading is unaffected
- arrays in results cannot be written to (copy one to change it), and `AdviceResult` keeps its own copy of the data. Writing to `kappa_grid` of `kozak_nagel_santosh` changed the grid of every later call
- `conf_int` takes `confidence_level` as a keyword only, as every other option: `conf_int("robust", confidence_level=0.9)`
- `fama_macbeth(bootstrap=...)` with OLS weights, `out_of_sample` and `feng_giglio_xiu` are 4 to 8 times as fast with hundreds of test assets, with the same results
- `beta_test(robust=True, bootstrap=...)`, and so `advise`, takes far less memory with hundreds of test assets: under 100 MB instead of 1.3 GB with 200 assets and 999 draws
- the modules import only from layers below them (date parsing, long-run covariances, the LASSO path, input checks and results each have their own); names are imported from `aptests` as before

Fixed since 1.5.4 (the fixes of 1.5.1 to 1.5.4 are under those versions):

- frames whose dates are not in order of time are refused: shuffled rows, or the newest period first, changed results with lags or a bootstrap (dates as text or as numbers such as 200001 count too)
- `huberman_kandel`, `kempf_memmel`, `kan_zhou_f1`, `kan_zhou_f2` and `step_down` refuse one panel in percent beside the other in decimals, which took a true null from p = 0.14 to 3e-211
- data that were refused and are taken: options that expire worthless in `hj_distance` (a gross return of 0) and baskets of them that do on the same days; whole-number factors such as 205,000 claims, which passed for dates
- `supervised_pca` gives its latent factors the same signs in every order of the test assets, so some have the opposite sign to 1.5.4; the premia of the observed factors do not change
- `evaluate`: the header gives the number of lags each test used, 0 included; the notes name only tests in the table, give the HJ test's own rejection rates, and say that the intercepts test a model of traded factors only; `to_markdown` keeps a column name with a line break on one row
- the result of `feng_giglio_xiu` holds `folds` and `repeats`; `--factor-columns` takes a quoted name with a comma
- a p-value of an F, normal or chi-square statistic that is too small for a float prints as `p < 1e-300`, not `p = 0`; the table of `leave_out` shows factor names in full (two with the same first 18 characters looked alike); `conf_int(0.9)` says to use `confidence_level`
- figures drawn by `.plot()` no longer cut off axis labels and asset names, and can be seen in a dark style
- `read_returns` names the index `date` when the file has no name for it (it was `Unnamed: 0`), and says what to do with cells such as `1.5%`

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

Fixed. All but the last gave wrong results without a word, and all are in earlier releases too:

- `fixed_b=True` in joint tests (`grs`, `beta_test`, `premia_test`, the Wald tests): p-values were too small with many restrictions and more than 200 periods, because only the 200 largest eigenvalues of the reference distribution were drawn. A test whose exact p-value is 0.05 got 0.036 with 25 restrictions and T = 300, and 0.0007 with 100. They are now exact without lags (Hotelling's test) and use every eigenvalue with lags; with 200 periods or fewer nothing changes beyond simulation error, and t-tests change within it. The first call with 100 restrictions takes some seconds, and up to a minute with thousands of periods
- `csrt(robust=True)` and `rsquared_value_test(null="one")` with `lags="auto"` or `"andrews"`: the result depended on the order of the test assets, as the lags were chosen in an arbitrary basis of the portfolios orthogonal to the betas. Over 30 orders of the same 25 assets the lags ran from 0 to 12 and the p-value from 0.48 to 0.69. Other values of `lags` are unaffected
- `read_returns`, `align`, `check_data` and the command line refuse dates with two-digit years (`Jul-63`, `1/31/65`): pandas puts the year 63 in 2063 or reads it as a day, so months were dropped or put out of order. `2000.10` is read as October; it became January, as pandas reads the column as numbers
- `read_returns` and the command line refuse a table interrupted by a dated row with too many fields, a quoted date or a month's name, or by comment lines: they stopped reading there and used the rows above
- `feng_giglio_xiu`: the same data as an array and as a data frame could give other controls and estimates, as rounding error decided between equally good penalties and whether a control that enters exactly at the chosen one is in. Arrays and data frames now give the same digits in every function
- `lags="andrews"` needs more than twice as many periods as moments: with fewer their covariance cannot be inverted, and `rank_test` could give a statistic of -1e17 with p = 1
- `evaluate` and the `report` command take annual returns in decimals: a column counts as percent only if it also holds a value below -1.5, which no return in decimals can have (1.5.2 refused any column with a typical size above 0.2). The message names the column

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

## 1.3.0 (2026-12-19)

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
