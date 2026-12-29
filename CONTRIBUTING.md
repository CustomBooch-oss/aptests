# Contributing

Issues and pull requests are welcome. Every new method needs a check against an outside reference (another package, a published example, an exact identity or a simulation of its size) before it is merged. The validation page lists the checks for the existing ones.

Run the checks that CI runs:

```bash
pip install -e ".[test]" --group lint --group docs
ruff check . && ruff format --check . && mypy src && pytest -n auto && mkdocs build --strict
```

After a change to a function that takes seconds, run `python scripts/benchmark.py`: it judges the answer, speed and memory of the slower functions against a kept standard, and logs every run in `logs/`.

With uv, `uv sync` sets up the same environment (the `dev` group). `pre-commit install` runs the formatter and the linter before each commit, if you like. `tests/test_api.py` enforces most of the conventions below, `tests/test_random_calls.py` calls a new function with random data and options without a change there, and a new method also gets a second version, written from the paper, in `tests/independent.py`.

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md). [RELEASING.md](RELEASING.md) describes how a version is published.

## Conventions

### Function names

- A test known by its authors is named after them: `grs`, `kan_zhou_f1`, `huberman_kandel`, `pesaran_yamagata`, `fama_macbeth`.
- Any other test ends in `_test` and names what it tests: `beta_test`, `rank_test`, `premia_test`, `sharpe_test`, `bayes_alpha_test`.
- An estimator is named after the quantity it returns: `hj_distance`, `sharpe_ratio`, `premia_confidence_set`. A helper is a verb: `adjust_pvalues`, `align`, `check_data`, `evaluate`.

### Arguments

- **Data first, positional.** The data come first, in this order, as in statsmodels (`OLS(endog, exog)`) and linearmodels (`LinearFactorModel(portfolios, factors)`):
  1. `test_assets`;
  2. `factors` (`benchmarks` in the spanning tests, where any assets can play the role);
  3. any other data the method cannot run without (`risk_premia`, `grid`).

  `align` takes any number of panels, and `read_returns` a `path`. A function of one panel takes `returns`, one of two series takes `returns1, returns2`, a comparison of two models takes `test_assets, factors1, factors2`, `adjust_pvalues` takes `pvalues`, and `characteristic_portfolios` takes `returns, characteristics`.
- **Everything else is keyword-only**, after `*`, so options can be added or reordered without breaking calls.
- **Option names are shared**: the same name always means the same thing.

  | Name | Meaning | Default |
  | :--- | :--- | :--- |
  | `intercept` | fit a zero-beta rate (`gamma_0`) | `True` |
  | `weighting` | `"ols"` or `"gls"` | `"ols"` |
  | `robust` | heteroskedasticity-robust version of a test | `False` (`True` in `pesaran_cd`) |
  | `confidence_level` | confidence level, between 0 and 1 (as in scipy) | `0.95` |
  | `method` | which variant of a procedure | function-specific |
  | `risk_free`, `prices` | the risk-free rate per period; asset prices | `None` |
  | `lags` | Newey-West lags (an integer, 0 = none, `"auto"` or `"llsw"`), or `"andrews"` | `0` (`"auto"` in `model_confidence_set`, a block bootstrap; in `giglio_liao_xiu` an integer, the order of an autoregression) |
  | `fixed_b` | p-values from the fixed-b distribution for the lags used (Kiefer and Vogelsang 2005); without lags, Hotelling's | `None`: used wherever it applies, and `False` gives the usual limit (`False` in `beta_test`, which has the bootstrap) |
  | `dropna` | drop periods with missing values instead of raising | `False` |
  | `bootstrap` | number of bootstrap draws (integer, 0 = no bootstrap) | `0` for optional standard errors (`fama_macbeth`, `four_split`, `evaluate`); `999` in the bootstrap tests (`harvey_liu`, `romano_wolf`, `monotonicity_test`, `model_confidence_set`); `None` where it corrects the p-value for short samples: `999` when that applies (`rank_test`, `beta_test`, `hj_distance`, `pesaran_cd`) |
  | `draws` | length of a Markov chain (Gibbs sampler) | function-specific (`10_000` in `bryzgalova_huang_julliard`) |
  | `date`, `asset` | the columns of a long frame (one row per stock and date) that hold the date and the stock | `"date"`, `"asset"` |
  | `rng` | an integer seed or a NumPy `Generator` for the bootstrap (SPEC 7, as in scipy) | `None` |

- **Option order**: options specific to the method first, then `lags`, `fixed_b`, `dropna`, `bootstrap`, `rng`.
- **Units**: returns are decimals per period (0.01 = 1%). They are excess returns unless the argument says gross (`hj_distance` takes gross returns).
- **Pandas** inputs are paired by position and must have equal indexes. Column names are carried into the results.

### Results

- A single hypothesis test returns a `TestResult`, and a test run once per factor returns a tuple of them (`beta_test` a `BetaTests`, a tuple that also prints and has `pvalues` and `to_frame()`). Anything richer returns a frozen dataclass named `<Thing>Result` with a `summary()` method. Result classes derive from `Result` (`print` shows the summary) or, with estimates and standard errors, from `Estimates` (`std_errors()`, `conf_int()`, `to_frame()`).
- **Sample information.** The decorator `with_sample` (in `_sample.py`) goes on every public function that returns results. It fills in `nobs`, `n_dropped` and `lags` from what `paired` and the automatic lag selection saw, so a `return` does not pass them on.
- **Field names** are full words in snake_case and follow linearmodels and statsmodels where they have one: `risk_premia`, `params`, `std_errors`, `tstats`, `pvalues`, `rsquared`, `conf_int()`, `nobs`. The only abbreviations are `df`, `cov`, `nobs` and `pvalue`. `names` labels the estimates, the rows of `to_frame()`; `asset_names` and `factor_names` label the test assets and the factors where they are something else. Counts are `n_<things>` or `nobs`. A field that holds another function's result is named after that function, as in `Evaluation.hj_distance`.
- **`TestResult.name`**: the authors' names and the test for a test known by its authors (`"Kleibergen-Paap rank test"`, `"Ledoit-Wolf Sharpe ratio test"`). Otherwise use a sentence-case description, with the factor after a comma when there is one per factor (`"Beta test, mkt"`).
- **`TestResult.distribution`** is one of `"F"`, `"chi2"`, `"normal"`, `"weighted chi2"`, `"fixed-b"`, `"conditional"` (a p-value conditional on another statistic, as for the CLR test) or `"<kind> bootstrap, <B> draws"`. `df` holds its degrees of freedom: `()` when there are none.
- **`TestResult.null`** states the null in ASCII, in the paper's notation (`"alpha = 0"`, `"rank([1, B]) = K"`) or in words where the notation is not well known (`"all factor premia = 0"`).

### Errors

- Raise `ValueError` for bad values or degenerate data and `TypeError` for a wrong type. The message names the argument (`"lags must be non-negative"`), the column where one is at fault (pass the caller's panel to the checks in `_inputs.py`), or the function (`"grs needs T - K - N >= 1; got ..."`) and, where it can, says what to do.
- Bad input never escapes as `LinAlgError`, `FloatingPointError` or `KeyError`. Valid input never returns NaN or emits a warning.
- Every function checks its data before using it:
  - shapes, and the same number of periods (and index) in every panel;
  - finite values, unless `dropna=True`;
  - factors that are constant or collinear;
  - test assets that would make a matrix singular: constant, collinear, or exactly spanned by the factors.

  `tests/test_degenerate.py` checks this for every function.

### Docstrings and tests

- Docstrings are raw strings (`r"""..."""`) with LaTeX in `\( \)` and `\[ \]`. The first line is one sentence. Cite papers as "Author (year)", and add them to docs/references.md (checked on Crossref). Give every new public function a grade in the evidence table of docs/validation.md (a test checks that it is there).
- There is one test file per module. Test names are sentences that state the behaviour (`test_rank_test_with_intercept_does_not_depend_on_which_asset_comes_last`).
- Every python block in `docs/` runs in the test suite and is formatted by `ruff format`.
