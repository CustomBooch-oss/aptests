# Getting started

## Install

```bash
pip install aptests
```

It needs Python 3.11 or newer, NumPy and SciPy. The `.plot()` figures also need matplotlib: `pip install "aptests[plot]"`.

## What the functions expect

Every function takes **two return panels with periods in rows**:

| Argument | Shape | Typically |
|---|---|---|
| `test_assets` (or `returns`) | `T x N` | portfolios or stocks to be priced |
| `factors` (or `benchmarks`) | `T x K` | factor returns, e.g. Mkt-RF, SMB, HML |

Both must cover the same `T` periods, in the same order.

**Input types.** Anything `numpy.asarray` accepts: NumPy arrays, pandas DataFrames, Polars DataFrames and lists. A single series (1-D) is treated as one column. Column names of pandas and Polars frames (and the name of a pandas Series) are carried through to the results; plain arrays get `factor_0`, `factor_1`, ... and `asset_0`, .... Rows are paired by position: row t of the test assets goes with row t of the factors. pandas inputs must have equal indexes, or aptests raises an error; NumPy arrays and Polars frames have no index, so they must already be in the same order. `align` matches panels by date. Date and text columns are refused, not read as returns.

**Missing values** raise an error rather than being silently dropped. Pass `dropna=True` to any function to drop the periods where either panel has a missing value, or clean the panels yourself first. The error names the columns at fault, and `check_data` says how many periods `dropna=True` would cost.

**Units.**

- Use **excess returns** (returns minus the risk-free rate) for the alpha tests, the Bayesian test and `fama_macbeth`. With excess returns and traded factors, "all alphas are zero" means the model prices the assets.
- Use **returns** (not excess returns) for the spanning tests `huberman_kandel`, `step_down`, `kan_zhou_f2` and `kempf_memmel`. Their minimum-variance part is about portfolios whose weights sum to one, which needs raw returns.
- Use **gross returns** (1 + return) for `hj_distance`, whose default prices are 1.
- Give returns in **decimals or percent** (`evaluate` takes decimals only). A column whose largest value is above 1e8 or below 1e-10 in size is refused, since least squares then loses digits or whole columns, and the spanning tests refuse benchmarks and test assets whose sizes differ by a factor of a million or more.
- Data that cannot be returns is refused with a message saying what it looks like: missing-value codes (-99.99, -999, -9999 and, in decimals, -99 and others), date or row-number columns, prices, index levels or cumulative returns among the test assets, gross returns outside the HJ functions, and periods repeated exactly.
- Decimals (0.01 for 1%) are the safe default; `check_data` points out returns that look like percent or gross returns. The alpha and spanning test statistics do not depend on the units, but risk premia, standard errors and the HJ distance do, so give the test assets and the factors in the same units. The HJ functions take gross returns (1 + r).

Some mistakes look like valid data, so no check can catch them, and the tests then give confident, wrong answers. Check these yourself:

- **Arguments in the wrong order.** Test assets come first, factors second. Swapped, they are still returns.
- **A panel with periods in columns.** When it has as many columns as rows, the shapes still fit. Periods go in rows.
- **Total returns with excess-return factors.** The two differ only by the risk-free rate. In a simulation where the model held, `grs` rejected it at p = 3e-15.
- **Missing values filled with zeros.** A zero is a valid return. Leave them as NaN and pass `dropna=True`, or use `fama_macbeth(..., unbalanced=True)`.
- **Excess returns given to the spanning tests.** They need total returns (see above). In a simulation, `huberman_kandel` rejected a model that spans the assets at p = 2e-196.
- **Asymptotic tests in short samples.** The robust joint tests (`grs(robust=True)`, `csrt(robust=True)`, `premia_test` `"ar"`), `fan_liao_yao` and GLS `fama_macbeth` need many more periods than test assets. Their docstrings give the sizes measured in simulations.
- **Many Newey-West lags.** P-values are too small when `lags` is not small relative to T, even without autocorrelation; see [choosing the lags](guide/fama-macbeth.md#choosing-the-lags).

## Preparing the data

Three functions take files or panels from different sources to data that the tests accept. They need pandas (`check_data` only when the panels have dates).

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

- **`read_returns(path, percent=False)`** reads a CSV file into a DataFrame indexed by date: Kenneth French's files as downloaded (pass `percent=True`) and most spreadsheet exports. The list [below](#from-the-command-line) says what it accepts.
- **`align(portfolios, factors, ...)`** keeps the dates that every panel has, in order. Annual data are matched by year and monthly data by month, so dates at the start and at the end of a year or month match. It takes pandas objects with the dates in the index and Polars frames with a date column, and returns pandas objects.
- **`check_data(portfolios, factors)`** looks for gaps in the dates, missing values, suspicious units and constant or collinear columns, and lists the functions that cannot run on the data, with the reason. In the example it reports that `dropna=True` would keep 120 of 168 periods, and all 168 without column `C`. `result.issues` holds the findings, and `result.to_frame()` the mean, volatility and missing values of each column.

[From raw files to a checked result](from-raw-files.md) goes through these steps, the tests and the tables on one example.

## Your first test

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

Every test returns a `TestResult` with the same fields:

| Field | Meaning |
|---|---|
| `name` | which test, e.g. `"GRS"` |
| `statistic` | the test statistic |
| `pvalue` | p-value under the null |
| `distribution` | the reference distribution (`"F"`, `"chi2"`, `"normal"`, `"weighted chi2"`, or a bootstrap such as `"wild bootstrap, 999 draws"`) |
| `df` | its degrees of freedom |
| `null` | the null hypothesis in words, e.g. `"alpha = 0"` |
| `nobs`, `n_dropped` | the periods used, and those that `dropna=True` left out |
| `lags` | the Newey-West lags used (the number chosen with `lags="auto"`, or `"andrews"`; `None` for a test without lags) |

`fama_macbeth`, `hj_distance` and `bayes_alpha_test` return richer result objects, described in their guides. Each prints a readable report (`print(result)`, or `result.summary()` for the text). They also record `nobs`, `n_dropped` and `lags`.

**Results as tables.** These return pandas DataFrames with labelled rows:

- `result.to_frame()`: the estimates, standard errors and t-statistics of every type. `result.to_frame("shanken")` gives one type in full, with p-values and confidence bounds (`confidence_level=0.9` changes the level).
- `result.asset_frame()`: one row per test asset, for `fama_macbeth` with the mean return, the fitted mean, the pricing error and the betas.
- `apt.tests_frame(grs_result, beta_results, ...)`: many tests in one table. `method="holm"` (or another method of `adjust_pvalues`) adds p-values adjusted for testing all of them.

`std_errors()`, `tstats()`, `pvalues()` and `conf_int()` return plain arrays in the order of `result.names`. pandas shortens wide frames in the console (`[4 rows x 9 columns]` with `...`): `pd.set_option("display.width", 200)` or `print(frame.T)` shows every column. Functions with one test per factor, such as `beta_test` and `traded_premia_test`, return a tuple of results: `print(*results, sep="\n")` prints one per line.

## Every check at once

`evaluate` runs the alpha tests (GRS, Pesaran-Yamagata, Shanken's CSRT, Barillas-Shanken), the identification tests, Fama-MacBeth with every standard error and, given the risk-free rate, the HJ distance, and prints one report laid out like the tables of a journal article. A test that cannot run on the data (GRS with more assets than periods, for example) is listed with the reason. The notes to the tables also say when a result limits what the others show: when a beta test or the rank test does not reject, the risk premia may not be identified, and the identification-robust `premia_test` is the one to read.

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

The report has numbered tables: tests of zero pricing errors, tests of identification, Fama-MacBeth risk premia with t-statistics for each type of standard error, and the Hansen-Jagannathan distance with the SDF coefficients. Notes under each table state the null hypotheses, the standard errors used and any test that could not be computed. Stars mark significance at the 5% (`*`) and 1% (`**`) levels; on a terminal `show()` prints those statistics in bold unless the `NO_COLOR` environment variable is set, and `show(color=False)` never does.

### Letting the data choose the tests: `advise` and `choose=True`

`advise` looks at the panel first and says which tests suit it, with which options and why:

```python
advice = apt.advise(portfolios, factors)
print(advice)  # what it found, then each recommended call with its reason
results = advice.run()  # {function name: result}
report = apt.evaluate(portfolios, factors, choose=True)  # the report, with the advised tests only
```

It checks four things, each by a test at the 5% level: whether T is large enough against N for `grs` (otherwise `pesaran_yamagata`, and `fan_liao_yao` for many assets), whether the residuals or factors are autocorrelated (then Newey-West lags, no tests that reject far too often on such data, and for the alpha t-tests the bandwidth of Lazarus, Lewis, Stock and Watson 2018, whose p-values are `advice.run()["alphas"].pvalues("robust", fixed_b=True)`), whether every factor has betas (`beta_test`; otherwise `rank_test`), and whether the residuals still move together (`pesaran_cd`; then `omitted_factor_check` and `giglio_xiu`). On clean simulated data the autocorrelation and missing-factor checks fired about 5% of the time, as a 5% test should, and no factor with betas was taken for useless; on data with the problem each check fired 95% to 100% of the time (validation page). For factors that are not traded returns pass `traded=False`: their alphas say nothing about the model, so it recommends `csrt` or `rsquared_value_test` instead. `evaluate(choose=True)` takes the factors as traded. It recommends; it does not replace reading the results.

### Saving the report

`report.save("report.html")` writes a standalone HTML page in the same layout, with a figure of realised against fitted mean returns (no outside resources, so it can be attached, archived or printed), `report.save("report.md")` Markdown for a README or a pull request, and any other name plain text. `to_html()`, `to_markdown()` and `summary()` return the same reports as strings.

### From the command line

With pandas installed, `aptests report` runs `evaluate` on two CSV files whose first column is the date and whose other columns are returns. Kenneth French's files work as downloaded. They are in percent, the portfolio files hold total returns, and the factor file holds the risk-free rate:

```bash
aptests report portfolios.csv factors.csv --percent --risk-free RF --total-returns
aptests report portfolios.csv factors.csv --percent --risk-free RF --total-returns --factor-columns Mkt-RF,SMB,HML -o ff3.html
```

`aptests check portfolios.csv factors.csv --percent --risk-free RF --total-returns` reads the same files and prints what `check_data` finds, without running the report. Its exit code is 1 when there are issues.

`--lags` takes an integer, `auto`, `andrews` or `llsw`, `--dropna` drops dates with missing values, `--bootstrap 999 --seed 1` adds bootstrap results (premia, rank test, HJ test) that are the same on every run, and `aptests report --help` lists every option. `python -m aptests` is the same command.

What the command accepts, and what it refuses:

- **The first table in the file.** Notes above it and further tables below it are skipped, so for French's files the command reads the first table: monthly, value-weighted returns. Blank lines are ignored.
- **Nothing in between.** A comment inside the table, or a dated row with too few or too many fields, is refused.
- **Separators.** Commas, tabs, or semicolons with decimal commas (European spreadsheet exports).
- **Dates.** `199001`, `19900131`, `1990`, `1990-01-31`, `Jan 1990` and most other ways of writing a date, with four-digit years, in any order. Annual files are matched by year (`1990` matches `1990-12-31`) and monthly files by month, so a month-end date matches `199001`; other files are matched by day. Dates such as `01.02.1990`, which read differently day-first and month-first, are refused: write them as `1990-02-01`. Only dates in both files are used, and the command prints how many and which. A date that appears twice is an error.
- **Missing values.** Blank cells, `NA`, and French's codes `-99.99` and `-999` are missing. Then the command stops unless `--dropna` is given.
- **Units.** If the returns look like percent without `--percent` (a typical absolute return above 0.4 per period, or above 0.2 with a loss of more than 150%), `report` refuses them; it warns above 0.2 otherwise, as annual returns can be that large, and `check` only warns; if they look like decimals with it, both warn.
- **Text columns** are refused, with the column's name.

## With pandas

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
