# Conventions

How functions, arguments, results and errors are named and behave in aptests. As a user, you can rely on them: an option means the same thing in every function. If you add a function, follow them; `tests/test_api.py` enforces most of them. To set up and send a change, see [CONTRIBUTING.md](https://github.com/CustomBooch-oss/aptests/blob/main/CONTRIBUTING.md).

## Function names

| Kind | Named after | Examples |
| :--- | :--- | :--- |
| A test known by its authors | the authors | `grs`, `kan_zhou_f1`, `huberman_kandel`, `pesaran_yamagata`, `fama_macbeth` |
| Any other test | what it tests, ending in `_test` | `beta_test`, `rank_test`, `premia_test`, `sharpe_test`, `bayes_alpha_test` |
| An estimator | the quantity it returns | `hj_distance`, `sharpe_ratio`, `premia_confidence_set` |
| A helper | a verb | `adjust_pvalues`, `align`, `check_data`, `evaluate` |

## Arguments

- **Data first, by position:** `test_assets`, then `factors`, then any other data the method cannot run without (`risk_premia`, `grid`). The order is that of statsmodels (`OLS(endog, exog)`) and linearmodels (`LinearFactorModel(portfolios, factors)`).
- **Everything else by keyword only,** after `*`, so options can be added or reordered without breaking calls.
- **Units:** returns are decimals per period (0.01 = 1%). They are excess returns unless the argument says gross (`hj_distance` takes gross returns).
- **pandas** inputs are paired by position and must have equal indexes. Column names are carried into the results.

??? note "Details: the data arguments of other functions"

    | Function | Data arguments |
    | :--- | :--- |
    | Spanning tests | `benchmarks` in place of `factors`, as any assets can play the role |
    | One panel | `returns` |
    | Two series | `returns1, returns2` |
    | A comparison of two models | `test_assets, factors1, factors2` |
    | `adjust_pvalues` | `pvalues` |
    | `characteristic_portfolios` | `returns, characteristics` |
    | `align` | any number of panels |
    | `read_returns` | a `path` |

### Shared options

The same name always means the same thing.

| Name | Meaning | Default |
| :--- | :--- | :--- |
| `intercept` | fit a zero-beta rate (`gamma_0`) | `True` |
| `weighting` | `"ols"` or `"gls"` | `"ols"` |
| `robust` | heteroskedasticity-robust version of a test | `False` (`True` in `pesaran_cd`) |
| `confidence_level` | confidence level, between 0 and 1 (as in scipy) | `0.95` |
| `method` | which variant of a procedure | depends on the function |
| `risk_free`, `prices` | the risk-free rate per period; asset prices | `None` |
| `lags` | Newey-West lags: an integer (0 = none), `"auto"`, `"llsw"` or `"andrews"` | `0`, with exceptions |
| `fixed_b` | p-values from the fixed-b distribution for the lags used (Kiefer and Vogelsang 2005); without lags, Hotelling's | `None`: wherever it applies |
| `dropna` | drop periods with missing values instead of raising | `False` |
| `bootstrap` | number of bootstrap draws (integer, 0 = no bootstrap) | depends on its purpose |
| `draws` | length of a Markov chain (Gibbs sampler) | depends on the function (`10_000` in `bryzgalova_huang_julliard`) |
| `date`, `asset` | the columns of a long frame (one row per stock and date) that hold the date and the stock | `"date"`, `"asset"` |
| `rng` | an integer seed or a NumPy `Generator` for the bootstrap (SPEC 7, as in scipy) | `None` |

**Order:** options specific to the method first, then `lags`, `fixed_b`, `dropna`, `bootstrap`, `rng`.

??? note "Details: defaults of `lags`, `fixed_b` and `bootstrap`"

    **`lags`** is `"auto"` in `model_confidence_set`, which uses a block bootstrap. In `giglio_liao_xiu` it is an integer, the order of an autoregression.

    **`fixed_b=False`** gives the usual limit. It is also the default in `beta_test`, but there the p-value with `robust=True` comes from the bootstrap: the limit needs `bootstrap=0`.

    **`bootstrap`** depends on what the draws are for:

    | Purpose | Default | Functions |
    | :--- | :--- | :--- |
    | Optional standard errors | `0` | `fama_macbeth`, `four_split`, `evaluate` |
    | The test is a bootstrap | `999` | `harvey_liu`, `romano_wolf`, `monotonicity_test`, `model_confidence_set` |
    | It corrects the p-value for short samples | `None`: `999` when that applies | `rank_test`, `beta_test`, `hj_distance`, `pesaran_cd` |

## Results

| A function that returns | Gives |
| :--- | :--- |
| one hypothesis test | a `TestResult` |
| one test per factor | a tuple of them (`beta_test` a `BetaTests`, which also prints and has `pvalues` and `to_frame()`) |
| anything richer | a frozen dataclass named `<Thing>Result`, with a `summary()` method |

- **Classes.** Result classes derive from `Result` (`print` shows the summary) or, with estimates and standard errors, from `Estimates` (`std_errors()`, `conf_int()`, `to_frame()`).
- **Sample information.** The decorator `with_sample` (in `_sample.py`) goes on every public function that returns results. It fills in `nobs`, `n_dropped` and `lags`, so a `return` does not pass them on.

### Field names

Field names are full words in snake_case. They follow linearmodels and statsmodels where those have one: `risk_premia`, `params`, `std_errors`, `tstats`, `pvalues`, `rsquared`, `conf_int()`, `nobs`.

- The only abbreviations are `df`, `cov`, `nobs` and `pvalue`.
- `names` labels the estimates, the rows of `to_frame()`. `asset_names` and `factor_names` label the test assets and the factors where they are something else.
- Counts are `n_<things>` or `nobs`.
- A field that holds another function's result is named after that function, as in `Evaluation.hj_distance`.

### Fields of `TestResult`

| Field | Holds | Examples |
| :--- | :--- | :--- |
| `name` | the authors and the test if it is known by them, otherwise a description in sentence case, with the factor after a comma when there is one per factor | `"Kleibergen-Paap rank test"`, `"Ledoit-Wolf Sharpe ratio test"`, `"Beta test, mkt"` |
| `null` | the null in ASCII, in the paper's notation, or in words where the notation is not well known | `"alpha = 0"`, `"rank([1, B]) = K"`, `"all factor premia = 0"` |
| `distribution` | one of `"F"`, `"chi2"`, `"normal"`, `"weighted chi2"`, `"fixed-b"`, `"conditional"` (a p-value conditional on another statistic, as for the CLR test) or `"<kind> bootstrap, <B> draws"` | |
| `df` | the degrees of freedom of the distribution | `()` when there are none |

## Errors

- **Type:** `ValueError` for bad values or degenerate data, `TypeError` for a wrong type.
- **Message:** it names the argument (`"lags must be non-negative"`), the column at fault (pass the caller's panel to the checks in `_inputs.py`), or the function (`"grs needs T - K - N >= 1; got ..."`). Where it can, it says what to do.
- **Bad input** never escapes as `LinAlgError`, `FloatingPointError` or `KeyError`.
- **Valid input** never returns NaN or emits a warning.

Every function checks its data before using it, and `tests/test_degenerate.py` checks that every function does:

- shapes, and the same number of periods (and index) in every panel;
- finite values, unless `dropna=True`;
- factors that are constant or collinear;
- test assets that would make a matrix singular: constant, collinear, or exactly spanned by the factors.

## Docstrings and tests

- **Docstrings** are raw strings (`r"""..."""`) with LaTeX in `\( \)` and `\[ \]`. The first line is one sentence.
- **Papers** are cited as "Author (year)" and listed in the [references](references.md), checked on Crossref.
- **Evidence:** every public function has a grade in the [table on the validation page](validation.md#strength-of-the-evidence-function-by-function). A test checks that it is there.
- **Tests:** one file per module. Names are sentences that state the behaviour, such as `test_rank_test_with_intercept_does_not_depend_on_which_asset_comes_last`. `tests/test_random_calls.py` calls a new function with random data and options without a change there.
- **Python blocks** in `docs/` all run in the test suite and are formatted by `ruff format`.
