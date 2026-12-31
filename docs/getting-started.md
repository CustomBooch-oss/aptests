# Getting started

The main path has three steps: install aptests, give a test two panels of returns, and read the result. `evaluate` runs the standard checks in one call.

## Install

```bash
pip install aptests
```

aptests needs Python 3.11 or newer, NumPy and SciPy. The `.plot()` figures also need matplotlib: `pip install "aptests[plot]"`.

## What the functions expect

Every function takes **two return panels**: tables of returns with periods in rows. The test assets are the returns to be priced, and the factors are what should explain them.

| Argument | Shape | Typically |
|---|---|---|
| `test_assets` (or `returns`) | `T x N` | portfolios or stocks to be priced |
| `factors` (or `benchmarks`) | `T x K` | factor returns, e.g. Mkt-RF, SMB, HML |

- Both panels must cover the same `T` periods, in the same order. aptests pairs rows by position; `align` matches panels by date.
- Missing values raise an error. Pass `dropna=True` to drop those periods.
- Decimals (0.01 for 1%) are the safe default. Give both panels in the same units.

**Which returns to give:**

- **Excess returns** (returns minus the risk-free rate) for the alpha tests, the Bayesian test and `fama_macbeth`. With traded factors, "all alphas are zero" means the model prices the assets.
- **Returns** (not excess returns) for the spanning tests `huberman_kandel`, `step_down`, `kan_zhou_f2` and `kempf_memmel`. They concern portfolios with weights summing to one, for an investor without a riskless asset.
- **Gross returns** (1 + return) for `hj_distance`, whose default prices are 1.

!!! warning "Valid-looking mistakes give confident, wrong answers"

    No check can catch these, so check them yourself:

    - **Arguments in the wrong order.** Test assets come first, factors second. Swapped, they are still returns.
    - **Total returns with excess-return factors.** The two differ only by the risk-free rate. In a simulation where the model held, `grs` rejected it at p = 3e-15.
    - **Missing values filled with zeros.** A zero is a valid return. Leave them as NaN and pass `dropna=True`, or use `fama_macbeth(..., unbalanced=True)`.

??? note "Details: more mistakes that no check can catch"

    **A panel with periods in columns.** When it has as many columns as rows, the shapes still fit. Periods go in rows.

    **A spanning test where an alpha test is meant.** `huberman_kandel` rejects at practically zero on excess returns that a factor model prices exactly, because an asset's betas need not sum to one. With a riskless asset, ask whether the alphas are zero: use `grs`.

    **Robust joint tests with almost as many assets as periods.** `grs(robust=True)`, `sdf_gmm` and the like are corrected for short samples. With turbulent months and N close to T, that is not enough:

    - With 95 portfolios and 120 months they still rejected a true model 12% to 26% of the time at the 5% level ([figures](validation/many-assets.md#published-tests-and-the-defaults)).
    - `grs` without `robust` kept its 5%.
    - GLS `fama_macbeth` also needs many more periods than test assets.

    **A yearly risk-free rate beside monthly returns.** `risk_free` is per period. FRED's rates are yearly and in percent, so divide by 1,200 for months. A rate in percent is refused where it exceeds 0.3, a yearly one in decimals is not.

    **Quiet returns in percent given to `evaluate`.** `evaluate` needs decimals and refuses returns that look like percent. Daily bond returns in percent can pass the check because they look like decimal returns, and their alphas then come out 100 times too large.

    **Quiet returns in other units than the factors.** Money-market or Treasury bill returns in percent are as small as stock returns in decimals. The spanning tests cannot see the mix, and their p-values are then wrong.

    **Many Newey-West lags.** P-values are too small when `lags` is not small relative to T, even without autocorrelation; see [choosing the lags](guide/fama-macbeth.md#choosing-the-lags).

??? note "Details: input types, column names and missing values"

    - Anything `numpy.asarray` accepts works: NumPy arrays, pandas DataFrames, Polars DataFrames and lists. A single series (1-D) is one column.
    - Results carry the column names of pandas and Polars frames, and the name of a pandas Series. Plain arrays get `factor_0`, `factor_1`, ... and `asset_0`, ....
    - pandas inputs must have equal indexes, or aptests raises an error. NumPy arrays and Polars frames have no index, so they must already be in the same order.
    - Date and text columns are refused, not read as returns.
    - `dropna=True` works with any test or estimator of test assets and factors. It drops the periods where either panel has a missing value. You can also clean the panels yourself first.
    - The missing-value error names the columns at fault. `check_data` says how many periods `dropna=True` would cost.

??? note "Details: units and refused data"

    Give growth rates as **net growth** (0.005, not 1.005), for example consumption growth as a factor. A factor around 1 is refused as gross returns.

    Returns may be in **decimals or percent**, but `evaluate` takes decimals only. These are refused:

    - A column whose largest value is above 1e8 or below 1e-10 in size, since least squares then loses digits or whole columns.
    - In the spanning tests, one panel in percent or basis points beside another in decimals, where the sizes show it.

    Two quiet panels in percent, such as money-market funds beside stocks, can look like that: give them in decimals.

    Data that cannot be returns is refused with a message saying what it looks like:

    - missing-value codes (-99.99, -999, -9999 and, in decimals, -99 and others);
    - date or row-number columns;
    - prices, index levels or cumulative returns among the test assets;
    - gross returns outside the HJ functions;
    - periods repeated exactly.

    `check_data` points out returns that look like percent or gross returns. The alpha and spanning test statistics do not depend on the units when both panels have the same ones. Risk premia, standard errors and the HJ distance do. The HJ functions take gross returns (1 + r).

## Preparing the data

Use these three functions to take files or panels from different sources to data that the tests accept. They need pandas (`check_data` only when the panels have dates).

```python
import numpy as np
import pandas as pd
import aptests as apt

rng = np.random.default_rng(1)
month_ends = pd.date_range("2000-01-31", periods=180, freq=pd.offsets.MonthEnd())
month_starts = pd.date_range("2000-01-01", periods=180, freq="MS")
factors = pd.DataFrame(0.005 + 0.04 * rng.standard_normal((180, 2)), month_starts, ["mkt", "hml"])
portfolios = factors.to_numpy() @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((180, 6))
portfolios = pd.DataFrame(portfolios, month_ends, list("ABCDEF"))
portfolios.iloc[:60, 2] = np.nan  # C starts five years late

portfolios, factors = apt.align(portfolios.iloc[12:], factors)
print(apt.check_data(portfolios, factors))
```

- **`read_returns(path, percent=False)`** reads a CSV file into a DataFrame indexed by date.
- **`align(portfolios, factors, ...)`** keeps the dates that every panel has, in order.
- **`check_data(portfolios, factors)`** reports problems in the data and the functions that cannot run, with the reason.

In the example, `check_data` reports that `dropna=True` would keep 120 of 168 periods, and all 168 without column `C`. [From raw files to a checked result](from-raw-files.md) follows one example from these steps to the tests and tables.

??? note "Details: what each function handles"

    `read_returns(path, percent=False)` reads Kenneth French's files as downloaded (pass `percent=True`) and most spreadsheet exports. The [command-line page](command-line.md) says what it accepts.

    `align` matches annual data by year and monthly data by month, so dates at the start and at the end of a year or month match. It takes pandas objects with the dates in the index and Polars frames with a date column (dates, numbers such as 202001 or text such as 2020-01), and returns pandas objects.

    `check_data` looks for:

    - gaps in the dates and missing values;
    - suspicious units, and constant or collinear columns;
    - a risk-free rate (`RF`) left among the factors or test assets.

    `result.issues` holds the findings, and `result.to_frame()` the mean, volatility and missing values of each column.

## Your first test

`grs` tests whether all alphas are zero. With excess returns and traded factors, this tests whether the factors price the test assets.

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(0)
T = 240
factors = 0.005 + 0.04 * rng.standard_normal((T, 3))
portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((T, 10))

result = apt.grs(portfolios, factors)
print(result)
```

Every test returns a `TestResult`. `pvalue` is the p-value calculated under `null`, the hypothesis being tested.

| Field | Meaning |
|---|---|
| `name` | which test, e.g. `"GRS"` |
| `statistic` | the test statistic |
| `pvalue` | p-value under the null |
| `distribution` | the reference distribution (`"F"`, `"chi2"`, `"normal"`, `"weighted chi2"`, `"standardized chi2"`, `"fixed-b"`, or a bootstrap such as `"wild bootstrap, 999 draws"`) |
| `df` | its degrees of freedom; for `fixed-b(25, 0.05)` the 25 restrictions and (lags + 1) / T, the part of the sample that the lags span (see [choosing the lags](guide/fama-macbeth.md#choosing-the-lags)) |
| `null` | the null hypothesis in words, e.g. `"alpha = 0"` |
| `nobs`, `n_dropped` | the periods used, and those that `dropna=True` left out |
| `lags` | the Newey-West lags used (the number chosen with `lags="auto"` or `"llsw"`; the word `"andrews"` with that option, whose bandwidth is not a whole number; `None` for a function without that option) |

`fama_macbeth`, `hj_distance` and `bayes_alpha_test` return richer result objects, described in their guides. `print(result)` shows a readable report, as does a notebook cell ending in the result.

??? note "Details: richer result objects"

    `result.summary()` gives the report as text. These objects also record `nobs`, `n_dropped` and, where the function takes them, `lags`.

**Results as tables.** These return pandas DataFrames with labelled rows:

- `result.to_frame()`: estimates, standard errors and t-statistics.
- `result.asset_frame()`: one row per test asset.
- `apt.tests_frame(grs_result, beta_results, ...)`: many tests in one table.

??? note "Details: table options and printing"

    - `result.to_frame()` covers every type of standard error. `result.to_frame("shanken")` gives one type in full, with p-values and confidence bounds (`confidence_level=0.9` changes the level).
    - For `fama_macbeth`, `result.asset_frame()` has the mean return, the fitted mean, the pricing error and the betas.
    - For a table of many tests, `method="holm"` (or another method of `adjust_pvalues`) adds p-values adjusted for testing all of them.
    - `std_errors()`, `tstats()`, `pvalues()` and `conf_int()` return plain arrays in the order of `result.names`.
    - pandas shortens wide frames in the console (`[4 rows x 9 columns]` with `...`). `pd.set_option("display.width", 200)` or `print(frame.T)` shows every column.
    - Functions with one test per factor, such as `beta_test` and `traded_premia_test`, return a tuple of results. `print(*results, sep="\n")` prints one per line.

## Every check at once

To check a model in one call, use `evaluate`. It estimates the alphas, runs the standard tests and prints one report.

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(0)
factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))

report = apt.evaluate(portfolios, factors, risk_free=np.full(240, 0.002))
report.show()
report.grs.pvalue  # each result is also an attribute
```

The report has eight numbered tables, with notes under each. Stars mark significance at the 5% (`*`) and 1% (`**`) levels. A test that cannot run on the data (GRS with more assets than periods, for example) is listed with the reason.

!!! warning "Risk premia may not be identified"

    The notes say when a result limits what the others show. When a beta test or the rank test does not reject, read the identification-robust `premia_test`.

??? note "Details: what the report contains"

    `evaluate` runs:

    - the tests that all alphas are zero (GRS, Pesaran-Yamagata, CSRT, Barillas-Shanken);
    - the identification tests;
    - Fama-MacBeth with every standard error, and the tests of the premia;
    - the GMM estimate of the SDF (stochastic discount factor);
    - given the risk-free rate, the HJ (Hansen-Jagannathan) distance.

    The layout is like the tables of a journal article. The tables show the alphas, tests of zero pricing errors, tests of identification, Fama-MacBeth risk premia with t-statistics for each type of standard error, tests of the premia, the GMM estimate of the SDF, and the Hansen-Jagannathan distance with its SDF coefficients.

    Notes under each table state the null hypotheses, the standard errors used and any test that could not be computed. On a terminal `show()` prints the starred statistics in bold unless the `NO_COLOR` environment variable is set. `show(color=False)` never does.

### Letting the data choose the tests: `advise` and `choose=True`

Which tests suit your panel? `advise` looks at the data first and says which tests to run, with which options and why.

```python
advice = apt.advise(portfolios, factors, traded=True)
print(advice)  # what it found, then each recommended call with its reason
results = advice.run()  # {function name: result}
report = apt.evaluate(portfolios, factors, choose=True)  # the report, with the advised tests only
```

- `advise` recommends; it does not replace reading the results.
- The advice comes from the same returns as the tests, and their p-values do not allow for that.
- For factors that are not traded returns, pass `traded=False`. `evaluate(choose=True)` takes the factors as traded.

??? note "Details: the four checks"

    Each check is a test at the 5% level.

    | Check | What follows |
    |---|---|
    | Is T large enough against N for `grs`? | otherwise `pesaran_yamagata`, and `fan_liao_yao` with at least as many assets as periods and T of 120 or more |
    | Are the residuals or factors autocorrelated? | Newey-West lags, and no tests that reject far too often on such data |
    | Does every factor have betas (`beta_test`)? | otherwise `rank_test` |
    | Do the residuals still move together (`pesaran_cd` and a search for a component that stands out)? | `giglio_liao_xiu`, `omitted_factor_check` and `giglio_xiu` |

    With autocorrelation, the alpha t-tests use the bandwidth of Lazarus, Lewis, Stock and Watson 2018. Get the alpha t-test p-values with `advice.run()["alphas"].pvalues("robust", fixed_b=True)`.

    With `traded=False`, the alphas say nothing about the model, so `advise` recommends `csrt` or `rsquared_value_test` instead.

??? note "Details: how often the checks fire"

    - On clean simulated data the autocorrelation and missing-factor checks fired about 5% of the time, as a 5% test should.
    - On clean simulated data no factor with betas was taken for useless.
    - On data with the problem each check fired 95% to 100% of the time in the designs of the validation page.
    - A weak missing factor with few assets is often overlooked.

### Saving the report

You can write the report to a file; the file extension picks the format.

| File | Format |
|---|---|
| `report.save("report.html")` | standalone HTML page |
| `report.save("report.md")` | Markdown, for a README or a pull request |
| `report.save("report.txt")` | plain text |

`to_html()`, `to_markdown()` and `summary()` return the same reports as strings. The [command line](command-line.md) writes the same reports from CSV files.

??? note "Details: the HTML page"

    The page has the same layout, with a figure of realised against fitted mean returns. It uses no outside resources, so it can be attached, archived or printed.

## With pandas

With pandas inputs, the column names label the results.

```python
import numpy as np
import pandas as pd
import aptests as apt

rng = np.random.default_rng(1)
dates = pd.period_range("2000-01", periods=180, freq="M")
factors = pd.DataFrame(0.005 + 0.04 * rng.standard_normal((180, 2)), index=dates, columns=["mkt", "hml"])
portfolios = pd.DataFrame(
    factors.to_numpy() @ rng.uniform(0.5, 1.5, (2, 6)) + 0.02 * rng.standard_normal((180, 6)), index=dates
)

res = apt.fama_macbeth(portfolios, factors)
print(res.summary())  # rows are labelled const, mkt, hml
```
