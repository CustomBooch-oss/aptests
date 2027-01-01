<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/CustomBooch-oss/aptests/7995eaaa90554c5314428e770917c24f74c33957/docs/images/header-dark.svg">
  <img alt="aptests: asset-pricing tests in Python" src="https://raw.githubusercontent.com/CustomBooch-oss/aptests/7995eaaa90554c5314428e770917c24f74c33957/docs/images/header-light.svg" width="640">
</picture>

[![PyPI](https://img.shields.io/pypi/v/aptests?cacheSeconds=3600)](https://pypi.org/project/aptests/) [![Python versions](https://img.shields.io/pypi/pyversions/aptests?cacheSeconds=3600)](https://pypi.org/project/aptests/) [![CI](https://github.com/CustomBooch-oss/aptests/actions/workflows/ci.yml/badge.svg)](https://github.com/CustomBooch-oss/aptests/actions/workflows/ci.yml) [![Coverage](https://codecov.io/gh/CustomBooch-oss/aptests/branch/main/graph/badge.svg)](https://app.codecov.io/gh/CustomBooch-oss/aptests) [![Docs](https://github.com/CustomBooch-oss/aptests/actions/workflows/docs.yml/badge.svg)](https://custombooch-oss.github.io/aptests/) [![CodSpeed](https://img.shields.io/endpoint?url=https://codspeed.io/badge.json)](https://app.codspeed.io/CustomBooch-oss/aptests?utm_source=badge) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24988722.svg)](https://doi.org/10.5281/zenodo.24988722)

**Asset-pricing tests in Python.** Give it the excess returns of test assets and factors. It tests whether the factors price the assets, estimates risk premia with standard errors that allow for a model that is wrong, finds useless and weak factors, compares models, and says which of many signals survive multiple testing.

[Documentation](https://custombooch-oss.github.io/aptests/) · [Which test do I need?](https://custombooch-oss.github.io/aptests/choosing-a-test/) · [Overview in one page (gist)](https://gist.github.com/CustomBooch/6222b8adccfe5eedfc9d7473191753aa) · [Changelog](https://github.com/CustomBooch-oss/aptests/blob/main/CHANGELOG.md)

## Try it in the browser

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/start-to-finish.ipynb)

The button opens a whole analysis on 60 years of real returns, with nothing to install. One setting puts your own files in their place.

| Guide | Read | Run |
| :--- | :--- | :--- |
| **From returns to an answer:** a whole analysis, start to finish | [page](https://custombooch-oss.github.io/aptests/how-to/start-to-finish/) | [notebook](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/start-to-finish.ipynb) |
| **GRS test:** do the CAPM and the three-factor model price 25 portfolios? | [page](https://custombooch-oss.github.io/aptests/how-to/grs-test-python/) | [notebook](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/grs-test-python.ipynb) |
| **Fama-MacBeth regression:** risk premia with four kinds of standard errors | [page](https://custombooch-oss.github.io/aptests/how-to/fama-macbeth-python/) | [notebook](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/fama-macbeth-python.ipynb) |
| **Is my factor useless?** Random numbers get a t-statistic of 4.2, and a one-line test finds them out | [page](https://custombooch-oss.github.io/aptests/how-to/useless-factor/) | [notebook](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/useless-factor.ipynb) |
| **Compare two Sharpe ratios:** is one strategy really better, or lucky? | [page](https://custombooch-oss.github.io/aptests/how-to/sharpe-ratio-test-python/) | [notebook](https://colab.research.google.com/github/CustomBooch-oss/aptests/blob/main/notebooks/sharpe-ratio-test-python.ipynb) |

Used to other software? See [coming from R or Stata](https://custombooch-oss.github.io/aptests/coming-from-r-or-stata/).

## Install

```bash
pip install aptests
```

Python 3.11 or later, with NumPy and SciPy only. pandas and Polars frames work if you have them; the command line, the CSV reader and long frames of stocks need pandas.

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

- **The estimates** are premia per period, in the units of the returns: 0.0064 is 0.64% a month.
- **The other columns** are t-statistics. Read the last one unless you are sure that the model is right.
- **None holds if the betas do not identify the premia.** Check that with `beta_test` and `rank_test`.

`apt.evaluate(portfolios, factors).show()` runs every standard check and prints one report. `apt.advise(portfolios, factors, traded=True)` says which tests suit the data, with which options, and why.

The same report from the terminal, on Kenneth French's files as downloaded (in percent, with the risk-free rate in the factor file):

```bash
aptests report portfolios.csv factors.csv --percent --risk-free RF --total-returns -o report.html
```

For your own files, `read_returns` reads them, `align` matches them by date and `check_data` looks for problems: [from raw files to a checked result](https://custombooch-oss.github.io/aptests/from-raw-files/).

## Know before you use it

- **Subtract the risk-free rate yourself.** `check_data` cannot see whether it was subtracted from the test assets.
- **Rows are paired by position.** Frames from pandas must have equal indexes, or aptests raises an error. Arrays and Polars frames must already be in the same order.
- **P-values are corrected for short samples,** so they can differ from other software. As published, many of these tests reject a true null far too often with many assets: the rank test 68% of the time at the 5% level with 25 assets and T = 120. `fixed_b=False`, `bootstrap=0` or `small_sample=False` gives the published version.
- **Some tests still reject too often** after the correction, above all when N is close to T: [the figures](https://custombooch-oss.github.io/aptests/validation/many-assets/#published-tests-and-the-defaults).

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

[Which test do I need?](https://custombooch-oss.github.io/aptests/choosing-a-test/) covers every test.

## How the results are checked

The [validation page](https://custombooch-oss.github.io/aptests/validation/) grades the evidence for each function, and shows how often the tests reject a true null in realistic samples. No function rests on simulation alone: each one equals an independent implementation in R or Python, reproduces published results or the authors' code, or rests on exact identities and numerical derivatives as well.

A few functions correct a published test by default; [the list](https://custombooch-oss.github.io/aptests/validation/#where-aptests-departs-from-the-published-method) gives each change and the option for the published version. Fast checks run on every commit and the [simulations](https://github.com/CustomBooch-oss/aptests/blob/main/scripts/validation.py) every week, the longest one with fewer samples.

## On real data

- [**Do the three Fama-French factors price the 25 size and book-to-market portfolios?**](https://custombooch-oss.github.io/aptests/fama-french/) From July 1963 to December 2023, GRS rejects the model (F = 3.79, p = 2.6e-09). The market premium is negative, and no longer significant once the model may be wrong (t = -1.92 against -2.07 with Fama-MacBeth errors). [Code](https://github.com/CustomBooch-oss/aptests/blob/main/examples/fama_french_25.py).
- [**Did the famous stock market anomalies survive being published?**](https://github.com/CustomBooch/anomalies-after-publication) The average return of twelve anomalies was 82% lower after publication (95% interval 36% to 124%), but the data are too noisy to say which of them survived. The rules were fixed before the results.

## Related packages

[linearmodels](https://bashtage.github.io/linearmodels/) estimates linear factor models, beside panel and instrumental-variable models. aptests agrees with it where they overlap, and adds the tests listed here. In R, [spantest](https://cran.r-project.org/package=spantest) covers spanning and alpha tests.

## Help, contributing and citing

Questions and bug reports are welcome on the [issue tracker](https://github.com/CustomBooch-oss/aptests/issues); [CONTRIBUTING.md](https://github.com/CustomBooch-oss/aptests/blob/main/CONTRIBUTING.md) explains how to contribute a change: please open an issue before a pull request. Report security problems privately, as [SECURITY.md](https://github.com/CustomBooch-oss/aptests/blob/main/SECURITY.md) describes.

If you use aptests in research, please cite DOI [10.5281/zenodo.24988722](https://doi.org/10.5281/zenodo.24988722) and the papers behind the methods, which the [references](https://custombooch-oss.github.io/aptests/references/) list. GitHub's "Cite this repository" button gives the full reference.

MIT licensed. The public API follows semantic versioning ([stability](https://custombooch-oss.github.io/aptests/stability/)).
