<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/CustomBooch-oss/aptests/7995eaaa90554c5314428e770917c24f74c33957/docs/images/header-dark.svg">
  <img alt="aptests: asset-pricing tests in Python" src="https://raw.githubusercontent.com/CustomBooch-oss/aptests/7995eaaa90554c5314428e770917c24f74c33957/docs/images/header-light.svg" width="640">
</picture>

[![PyPI](https://img.shields.io/pypi/v/aptests?cacheSeconds=3600)](https://pypi.org/project/aptests/) [![Python versions](https://img.shields.io/pypi/pyversions/aptests?cacheSeconds=3600)](https://pypi.org/project/aptests/) [![CI](https://github.com/CustomBooch-oss/aptests/actions/workflows/ci.yml/badge.svg)](https://github.com/CustomBooch-oss/aptests/actions/workflows/ci.yml) [![Coverage](https://codecov.io/gh/CustomBooch-oss/aptests/branch/main/graph/badge.svg)](https://app.codecov.io/gh/CustomBooch-oss/aptests) [![Docs](https://github.com/CustomBooch-oss/aptests/actions/workflows/docs.yml/badge.svg)](https://custombooch-oss.github.io/aptests/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24988722.svg)](https://doi.org/10.5281/zenodo.24988722)

**Asset-pricing tests in Python.** Give it the excess returns of test assets and factors. It tests whether the factors price the assets, estimates risk premia with standard errors that allow for a model that is wrong, finds useless and weak factors, compares models, and says which of many signals survive multiple testing.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/start-to-finish.ipynb)

The button opens a notebook that goes [from returns to an answer, start to finish](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/start-to-finish.ipynb): read the data, check them, test the model, estimate the premia, compare models and save a table. It runs in the browser on 60 years of real returns, with nothing to install, and one setting puts your own files in their place. Four more go deeper into one test each:

- [GRS test](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/grs-test-python.ipynb): do the CAPM and the three-factor model price 25 portfolios, and which portfolios do they miss?
- [Fama-MacBeth regression](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/fama-macbeth-python.ipynb): factor risk premia with four kinds of standard errors side by side
- [Is my factor useless?](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/useless-factor.ipynb): random numbers get a t-statistic of 4.2, and a one-line test finds them out
- [Compare two Sharpe ratios](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/sharpe-ratio-test-python.ipynb): is one strategy really better than another, or lucky?

The [validation page](https://custombooch-oss.github.io/aptests/validation/) shows how often the tests reject a true null in realistic samples, measured by simulation, and the documentation says where a published test rejects too often.

[Documentation](https://custombooch-oss.github.io/aptests/) · [Which test do I need?](https://custombooch-oss.github.io/aptests/choosing-a-test/) · [Overview in one page (gist)](https://gist.github.com/CustomBooch/6222b8adccfe5eedfc9d7473191753aa) · [Changelog](https://github.com/CustomBooch-oss/aptests/blob/main/CHANGELOG.md)

## Install

```bash
pip install aptests
```

Python 3.11 or later. It needs NumPy and SciPy only; pandas and Polars frames work if you have them, and the command line, the CSV reader and long frames of stocks need pandas. For the development version: `pip install git+https://github.com/CustomBooch-oss/aptests`.

## Quick start

Returns are excess returns in decimals, one row per period: test assets (T x N) and factors (T x K).

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(0)
factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))
portfolios[:, 0] += 0.01  # one portfolio is mispriced by 1% a month

print(apt.grs(portfolios, factors))  # are all alphas zero?
print(apt.fama_macbeth(portfolios, factors))  # risk premia
```

```
GRS: 5.176 ~ F(10, 227), p = 7.88e-07 (null: alpha = 0)
Two-pass cross-sectional regression (OLS weights), T = 240, N = 10, cross-sectional R^2 = 0.574 (se 0.193)
t-statistics by standard-error type:
              estimate  fama_macbeth  shanken  robust  misspecification_robust
const         0.002218          1.05     1.02    1.02                     1.02
factor_0      0.006399          2.15     2.14    2.13                     2.11
factor_1      -0.00144         -0.46    -0.46   -0.45                    -0.45
factor_2      0.005907          2.11     2.10    2.11                     2.08
```

The estimates are premia per period, in the units of the returns: 0.0064 is 0.64% a month. The other columns are t-statistics; read the last one unless you are sure that the model is right. None holds if the betas do not identify the premia: check that with `beta_test` and `rank_test`.

`apt.evaluate(portfolios, factors).show()` runs every standard check and prints one report, and `apt.advise(portfolios, factors, traded=True)` says which tests suit the data, with which options, and why. The same report from the terminal, on Kenneth French's files as downloaded (in percent, with the risk-free rate in the factor file):

```bash
aptests report portfolios.csv factors.csv --percent --risk-free RF --total-returns -o report.html
```

`read_returns`, `align` and `check_data` read your own files, match them by date and look for problems. Run `check_data` first. It cannot see whether the risk-free rate was subtracted from the test assets: check that yourself. See [from raw files to a checked result](https://custombooch-oss.github.io/aptests/from-raw-files/).

Every step on one page: [from returns to an answer](https://custombooch-oss.github.io/aptests/how-to/start-to-finish/). Short answers with code to copy, on real data and as notebooks that run in the browser: [GRS test in Python](https://custombooch-oss.github.io/aptests/how-to/grs-test-python/), [Fama-MacBeth regression in Python](https://custombooch-oss.github.io/aptests/how-to/fama-macbeth-python/), [is my factor useless?](https://custombooch-oss.github.io/aptests/how-to/useless-factor/), [comparing two Sharpe ratios](https://custombooch-oss.github.io/aptests/how-to/sharpe-ratio-test-python/) and [coming from R or Stata](https://custombooch-oss.github.io/aptests/coming-from-r-or-stata/).

## Know before you use it

- **Rows are paired by position.** Frames from pandas must have equal indexes, or aptests raises an error; arrays and Polars frames must already be in the same order. `align` matches panels by date.
- **P-values are corrected for short samples.** As published, many of these tests reject a true null far too often with many assets: the rank test 68% of the time at the 5% level with 25 assets and T = 120. By default aptests uses an exact, fixed-b or bootstrap version, so its p-values can differ from other software; `fixed_b=False`, `bootstrap=0` or `small_sample=False` gives the published one. [What is left](https://custombooch-oss.github.io/aptests/validation/many-assets/#published-tests-and-the-defaults) after the correction, above all when N is close to T, is in the documentation.
- **Traded factors in `premia_test`.** The `"jfm"` and `"clr"` methods treat the factors as fixed and then reject a true premium up to 25% of the time at the 5% level, so they warn. The other methods account for the estimated factor means.

## What it covers

| Question | Start with |
| :--- | :--- |
| Do the factors price the assets (all alphas zero)? | `grs`, `alphas`; with more assets than periods `pesaran_yamagata`, `fan_liao_yao`; Bayesian `bayes_alpha_test` |
| What are the risk premia? | `fama_macbeth`, `sdf_gmm`; if factors may be missing, `giglio_xiu` |
| Is a factor useless, or are the premia not identified? | `beta_test`, `rank_test`, `premia_test`, `premia_interval` |
| What if the model leaves out factors (which biases the premia) or some are weak? | `giglio_xiu`, `supervised_pca`, `four_split`, `omitted_factor_check` |
| Which of two models prices the assets better? | `rsquared_test`, `hj_distance_test`, `sharpe_model_test`, `compare_models` |
| Which of many signals have an alpha, allowing for all the tests? | `romano_wolf`; with the best one only `deflated_sharpe`, `adjust_pvalues(n_tests=...)` |
| Which of many funds have skill, if factors may be missing? | `giglio_liao_xiu` |
| Which of many candidate factors price the assets? | `harvey_liu`, `feng_giglio_xiu`, `bryzgalova_huang_julliard` |
| Does a stock characteristic predict returns? | `sort_portfolios`, `monotonicity_test`, `characteristic_premia` |
| Is the sample long enough to tell? | `grs_power` |
| Which models do best out of sample, allowing for noise? | `out_of_sample`, `model_confidence_set` |
| One SDF from many stock characteristics? | `characteristic_portfolios`, `kozak_nagel_santosh` |
| Do some assets improve on others, or one Sharpe ratio on another? | `huberman_kandel`, `step_down`, `kempf_memmel`, `sharpe_test` |

[Which test do I need?](https://custombooch-oss.github.io/aptests/choosing-a-test/) covers every test, and the guides explain each family with examples.

## How the results are checked

The [validation page](https://custombooch-oss.github.io/aptests/validation/) grades the evidence for each function. No function rests on simulation alone:

- **A**: equals an independent implementation that was run (spantest, plm, sandwich, PeerPerformance and BayesianFactorZoo in R; statsmodels, linearmodels and arch; Julian Thimme's replication code).
- **B**: reproduces published results or the authors' code.
- **C**: rests on exact identities, numerical derivatives and simulation.

Where a published test goes wrong in samples of the usual size, a few functions correct it by default; [the list](https://custombooch-oss.github.io/aptests/validation/#where-aptests-departs-from-the-published-method) gives each change and the option for the published version.

Fast versions of the checks run on every commit and the simulations every week, the longest one with fewer samples. The [scripts](https://github.com/CustomBooch-oss/aptests/blob/main/scripts/validation.py) have fixed seeds, and random procedures take an `rng`, so results can be repeated.

## Related packages

[linearmodels](https://bashtage.github.io/linearmodels/) estimates linear factor models by time-series regression, two-step regression and GMM (two-step and continuously updated), beside panel and instrumental-variable models. aptests agrees with it where they overlap, and adds misspecification-robust standard errors, tests for useless and weak factors, model comparison, spanning tests and factor selection. In R, [spantest](https://cran.r-project.org/package=spantest) covers spanning and alpha tests.

## On real data

[`examples/fama_french_25.py`](https://github.com/CustomBooch-oss/aptests/blob/main/examples/fama_french_25.py) asks whether the Fama-French three-factor model prices the 25 size and book-to-market portfolios, July 1963 to December 2023. It downloads the data from Kenneth French's library when run. GRS rejects the model (F = 3.79, p = 2.6e-09), the premia are identified, and the market premium is negative and no longer significant once the model may be wrong (t = -1.92 against -2.07 with Fama-MacBeth errors). The [example page](https://custombooch-oss.github.io/aptests/fama-french/) shows the full output.

[Did the famous stock market anomalies survive being published?](https://github.com/CustomBooch/anomalies-after-publication) is a study made with aptests. The average return of twelve anomalies was 82% lower after publication (95% interval 36% to 124%), but the data are too noisy to say which of them survived. The rules were fixed before the results, and the notebook runs in the browser.

## Help and contributing

Questions, bug reports and pull requests are welcome on the [issue tracker](https://github.com/CustomBooch-oss/aptests/issues). [CONTRIBUTING.md](https://github.com/CustomBooch-oss/aptests/blob/main/CONTRIBUTING.md) explains the conventions and how to run the checks. Please report security problems privately, as [SECURITY.md](https://github.com/CustomBooch-oss/aptests/blob/main/SECURITY.md) describes.

## Citing

If you use aptests in research, please cite it: DOI [10.5281/zenodo.24988722](https://doi.org/10.5281/zenodo.24988722) covers all versions, and GitHub's "Cite this repository" button gives the full reference. Please cite the papers behind the methods too; the [references](https://custombooch-oss.github.io/aptests/references/) list them.

MIT licensed. The public API follows semantic versioning ([stability](https://custombooch-oss.github.io/aptests/stability/)).
