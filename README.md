# aptests

[![PyPI](https://img.shields.io/pypi/v/aptests?cacheSeconds=3600)](https://pypi.org/project/aptests/) [![CI](https://github.com/CustomBooch-oss/aptests/actions/workflows/ci.yml/badge.svg)](https://github.com/CustomBooch-oss/aptests/actions/workflows/ci.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24988722.svg)](https://doi.org/10.5281/zenodo.24988722)

Asset-pricing tests in Python: does a factor model price the test assets, what are its risk premia with standard errors that survive misspecification and weak factors, and which of two models is better. Every function is checked against R packages, the authors' code, published results or simulation, and the [validation page](https://custombooch-oss.github.io/aptests/validation/) grades the evidence for each one.

```bash
pip install aptests
```

## What it offers that is hard to find elsewhere

- **The standard errors referees ask for, in one place.** Fama-MacBeth with Shanken, robust and misspecification-robust (Kan-Robotti-Shanken) errors; GMM SDF estimates with Gospodinov-Kan-Robotti errors; fixed-b p-values when many Newey-West lags are used.
- **Tests that stay valid when a factor is weak or useless.** Kleibergen's identification-robust premia tests with exact small-sample versions and confidence sets, rank tests, and the four-split and supervised-PCA estimators for omitted and weak factors.
- **Measured behaviour, not only formulas.** The guides report how often each test rejects a true null in realistic samples, and where the large-sample versions fail (for example robust Wald tests with many assets).

## Quick start

Returns are arrays or data frames with periods in rows: test assets (T x N) and factors (T x K), as excess returns.

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(0)
factors = 0.005 + 0.04 * rng.standard_normal((240, 3))
portfolios = factors @ rng.uniform(0.5, 1.5, (3, 10)) + 0.02 * rng.standard_normal((240, 10))

apt.evaluate(portfolios, factors).show()  # every standard check in one report
print(apt.advise(portfolios, factors))  # which tests suit these data, with which options, and why

apt.grs(portfolios, factors)  # are all alphas zero?
res = apt.fama_macbeth(portfolios, factors)  # risk premia
res.risk_premia, res.std_errors("misspecification_robust")
```

With your own files, `read_returns`, `align` and `check_data` read, match and check them first ([from raw files to a checked result](https://custombooch-oss.github.io/aptests/from-raw-files/)). From the terminal, on CSV files (Kenneth French's are in percent):

```bash
aptests report portfolios.csv factors.csv --percent --risk-free RF --total-returns -o report.html
```

## Which function do I need?

| Question | Start with |
| :--- | :--- |
| Do the factors price the assets (all alphas zero)? | `grs`, `pesaran_yamagata` (N can exceed T), `fan_liao_yao` (a few mispriced among many) |
| What are the risk premia, with honest standard errors? | `fama_macbeth`, `sdf_gmm` |
| Is a factor useless, or are the premia not identified? | `beta_test`, `rank_test`, `premia_test`, `premia_confidence_set` |
| Which of two models prices the assets better? | `rsquared_test`, `hj_distance_test`, `sharpe_model_test`, `compare_models` |
| What if the model omits factors or some are weak? | `four_split`, `supervised_pca`, `giglio_xiu`, `omitted_factor_check` |
| Do some assets add to others' frontier? | `huberman_kandel`, `step_down` |
| Which of many candidate factors does a model need, or does a new one add to the zoo? | `harvey_liu`, `feng_giglio_xiu`, `bryzgalova_huang_julliard`, `adjust_pvalues` |
| Which models do best out of sample, allowing for noise? | `out_of_sample`, `model_confidence_set` |
| One SDF from many stock characteristics? | `characteristic_portfolios`, `kozak_nagel_santosh` |
| Is one Sharpe ratio higher than another? | `sharpe_ratio`, `sharpe_test` |

[Which test do I need?](https://custombooch-oss.github.io/aptests/choosing-a-test/) covers every function, and the [guides](https://custombooch-oss.github.io/aptests/) explain each family with examples. Depends on NumPy and SciPy only.

## How do I know the results are right?

Fast versions of every check run on each commit, and the full simulations run weekly. Each function is graded on the [validation page](https://custombooch-oss.github.io/aptests/validation/): **A** where it equals an independent implementation that was run (spantest, plm, sandwich and PeerPerformance in R; statsmodels and linearmodels; Julian Thimme's code for Lewellen, Nagel and Shanken), **B** where it reproduces published results or the authors' code, **C** where it rests on identities, numerical derivatives and simulation. Reference values record the versions and file hashes that produced them.

## Known limitations

- Rows are paired by position: row t of the test assets goes with row t of the factors. pandas inputs must have equal indexes, or aptests raises an error; NumPy arrays and Polars frames have no index, so they must already be in the same order. `align` matches panels by date, and `check_data` looks for problems before any test is run. Date and text columns are refused, not read as returns.
- Asymptotic versions of some tests over-reject in short samples or with many test assets (for example the rank test's chi-square p-values: 10% to 17% at the 5% level with 25 assets and T = 720, and 68% at T = 120). The guides give the figures, and the affected tests offer exact or bootstrap p-values.
- The i.i.d. methods of `premia_test` account for the estimation of the factor means by default since 2.0 (GRS-FAR, GLS-LM, JGLS and FM-LM; sizes 4.3% to 5.6% in simulations). JFM and CLR have no such correction and treat the factors as fixed, as the papers do; with traded factors they over-reject a true premium (up to 25% at the 5% level). The identification guide gives the figures.
- Some results are checked against one outside implementation only, or (the CLR test, `rsquared_test`) against an independent calculation in the tests rather than another package; the [validation page](https://custombooch-oss.github.io/aptests/validation/) lists every check.

## The classic test, on real data

[`examples/fama_french_25.py`](examples/fama_french_25.py) asks whether the Fama-French three-factor model prices the 25 size/book-to-market portfolios. It downloads the data from Kenneth French's data library when run; none of it is stored here. On the library's data for July 1963 to December 2023 (726 months):

```
GRS, CAPM: F =  4.343  p = 2.31e-11  df = (25, 700)
GRS, FF3 : F =  3.790  p = 2.57e-09  df = (25, 698)
Pesaran-Yamagata, FF3: J = 7.683  p = 7.78e-15

Fama-MacBeth risk premia, FF3 (monthly %); t-statistics by standard-error type
         risk_premia            fama_macbeth                 shanken                  robust misspecification_robust
const    1.231                    4.73                    4.64                    4.70                    4.38
Mkt-RF  -0.641                   -2.07                   -2.05                   -2.04                   -1.92
SMB      0.124                    1.08                    1.07                    1.08                    1.08
HML      0.329                    2.91                    2.91                    2.92                    2.92
cross-sectional R^2 = 0.63

Are the premia identified? (useless factors and reduced-rank betas)
beta test, Mkt-RF: F =    3174.2  p = 0.00e+00
beta test, SMB   : F =    3154.2  p = 0.00e+00
beta test, HML   : F =    1615.4  p = 0.00e+00
rank test, null [1, B] reduced rank: KP = 275.2  p = 1.24e-45  df = (22,)

HJ distance, FF3 linear SDF: 0.2941  (Jagannathan-Wang p = 6.81e-06)
```

These are the familiar results: GRS rejects both models, and the cross-section gives a large intercept and a negative market premium. Once the model is allowed to be wrong, the market premium is no longer significant at 5% (t = -1.92). French revises the data from time to time, so later downloads give slightly different numbers.

## Citing

If you use aptests in research, please cite it: DOI [10.5281/zenodo.24988722](https://doi.org/10.5281/zenodo.24988722) (all versions; each release also has its own DOI on Zenodo). GitHub's "Cite this repository" button gives the full reference from [`CITATION.cff`](CITATION.cff). The papers behind each method are listed in the [references](https://custombooch-oss.github.io/aptests/references/).

## Status

Stable: from 1.0 the public API follows semantic versioning, and anything public is deprecated for at least one minor release before it is removed ([Stability](https://custombooch-oss.github.io/aptests/stability/)). Changes are in the [changelog](CHANGELOG.md). MIT licensed.
